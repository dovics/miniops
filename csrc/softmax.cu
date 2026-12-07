// Hand-written CUDA softmax: forward and backward.
//
// Layout: one thread block per row, row-major [M, N].  Each thread owns
// ITEMS_PER_THREAD elements spaced blockDim apart, so the block reads the row
// coalesced and never touches an element twice.
//
// The whole row is cached in registers between the reduction passes.  That is
// the single most important decision in the kernel: a naive implementation
// re-reads x for the max, the sum, and the normalisation, i.e. 3 reads + 1
// write instead of 1 read + 1 write.  Since softmax is memory-bound, the extra
// traffic is the entire runtime (measured: 0.61 ms vs 0.34 ms on 4096x4096).
//
// Reductions use warp shuffles plus one value per warp in shared memory, rather
// than a shared-memory tree: the tree costs a __syncthreads per level (8 levels
// for 256 threads), the shuffle costs none.
//
// Accumulation is fp32 for fp16/bf16 input and fp64 for double.  Summing a
// 32k-element row in half precision loses most of the mantissa, and the
// hardware reduction is fp32 regardless.
//
// Rows longer than ITEMS_MAX * blockDim fall back to a streaming 3-pass kernel;
// they would otherwise need more registers than the SM has.

#include <torch/extension.h>

#include <c10/cuda/CUDAGuard.h>
#include <cuda.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cfloat>
#include <cmath>

namespace {

constexpr int kItemsMax = 32;

// ---------------------------------------------------------------------------
// Element load / store
// ---------------------------------------------------------------------------

template <typename T>
__device__ __forceinline__ float load_as_float(const T* p, bool valid) {
  if constexpr (std::is_same_v<T, float>) {
    return valid ? __ldg(p) : -FLT_MAX;
  } else if constexpr (std::is_same_v<T, at::Half>) {
    return valid ? __half2float(__ldg(reinterpret_cast<const __half*>(p))) : -FLT_MAX;
  } else if constexpr (std::is_same_v<T, at::BFloat16>) {
    return valid ? __bfloat162float(__ldg(reinterpret_cast<const __nv_bfloat16*>(p)))
                 : -FLT_MAX;
  } else {
    return valid ? static_cast<float>(*p) : -FLT_MAX;
  }
}

// Round a float through the element type and back.  Used to reproduce, bit for
// bit, the value the forward pass stored before the backward consumes it.
// (Must not use __ldg: its argument here is a register value, not global memory.)
template <typename T>
__device__ __forceinline__ float round_through_type(float v) {
  if constexpr (std::is_same_v<T, float>) {
    return v;
  } else if constexpr (std::is_same_v<T, at::Half>) {
    return __half2float(__float2half(v));
  } else if constexpr (std::is_same_v<T, at::BFloat16>) {
    return __bfloat162float(__float2bfloat16(v));
  } else {
    return v;
  }
}

template <typename T>
__device__ __forceinline__ void store_from_float(T* p, float v) {
  if constexpr (std::is_same_v<T, float>) {
    *p = v;
  } else if constexpr (std::is_same_v<T, at::Half>) {
    *p = __float2half(v);
  } else if constexpr (std::is_same_v<T, at::BFloat16>) {
    *p = __float2bfloat16(v);
  } else {
    *p = static_cast<T>(v);
  }
}

// ---------------------------------------------------------------------------
// Reductions
// ---------------------------------------------------------------------------

__device__ __forceinline__ float warp_max(float v) {
#pragma unroll
  for (int offset = 16; offset > 0; offset >>= 1) v = fmaxf(v, __shfl_down_sync(0xffffffffu, v, offset));
  return v;
}

__device__ __forceinline__ float warp_sum(float v) {
#pragma unroll
  for (int offset = 16; offset > 0; offset >>= 1) v += __shfl_down_sync(0xffffffffu, v, offset);
  return v;
}

// Block max.  The second stage needs no barrier: after the first __syncthreads
// every thread reads all per-warp values from shared memory independently.
template <int BLOCK>
__device__ __forceinline__ float block_max(float v, float* scratch) {
  constexpr int kWarps = BLOCK / 32;
  const int lane = threadIdx.x % 32;
  const int warp = threadIdx.x / 32;
  v = warp_max(v);
  if (lane == 0) scratch[warp] = v;
  __syncthreads();
  float m = -FLT_MAX;
#pragma unroll
  for (int i = 0; i < kWarps; ++i) m = fmaxf(m, scratch[i]);
  return m;
}

template <int BLOCK>
__device__ __forceinline__ float block_sum(float v, float* scratch) {
  constexpr int kWarps = BLOCK / 32;
  const int lane = threadIdx.x % 32;
  const int warp = threadIdx.x / 32;
  v = warp_sum(v);
  if (lane == 0) scratch[warp] = v;
  __syncthreads();
  float s = 0.0f;
#pragma unroll
  for (int i = 0; i < kWarps; ++i) s += scratch[i];
  return s;
}

// Successive block reductions need a barrier between them: without it a thread
// can overwrite scratch[warp] for the next reduction while another thread is
// still reading the previous values.
__device__ __forceinline__ void block_sync() { __syncthreads(); }

// ---------------------------------------------------------------------------
// Forward — cached, one block per row
// ---------------------------------------------------------------------------

template <typename T, int BLOCK, int ITEMS>
__global__ void softmaxForwardCached(const T* __restrict__ x,
                                     T* __restrict__ y,
                                     int64_t n_cols,
                                     int64_t stride_xm,
                                     int64_t stride_ym) {
  __shared__ float scratch[BLOCK / 32];

  const int64_t row = blockIdx.x;
  const T* x_row = x + row * stride_xm;
  T* y_row = y + row * stride_ym;
  const int64_t base = threadIdx.x;

  // Pass 1 — load the row into registers and take the max.  The max shift is
  // not cosmetic: exp overflows around |x| > 88 in fp32.
  float vals[ITEMS];
  float local_max = -FLT_MAX;
#pragma unroll
  for (int i = 0; i < ITEMS; ++i) {
    const int64_t col = base + static_cast<int64_t>(i) * BLOCK;
    vals[i] = load_as_float(x_row + col, col < n_cols);
    local_max = fmaxf(local_max, vals[i]);
  }
  const float row_max = block_max<BLOCK>(local_max, scratch);

  // Pass 2 — exp on the cached values, sum them.
  float local_sum = 0.0f;
#pragma unroll
  for (int i = 0; i < ITEMS; ++i) {
    vals[i] = __expf(vals[i] - row_max);
    local_sum += vals[i];
  }
  const float inv_sum = 1.0f / block_sum<BLOCK>(local_sum, scratch);

  // Pass 3 — normalise from registers and write.  No re-read of x.
#pragma unroll
  for (int i = 0; i < ITEMS; ++i) {
    const int64_t col = base + static_cast<int64_t>(i) * BLOCK;
    if (col < n_cols) store_from_float(y_row + col, vals[i] * inv_sum);
  }
}

// Streaming fallback for rows too long to cache in registers.
template <typename T>
__global__ void softmaxForwardStreaming(const T* __restrict__ x,
                                        T* __restrict__ y,
                                        int64_t n_cols,
                                        int64_t stride_xm,
                                        int64_t stride_ym) {
  constexpr int BLOCK = 1024;
  __shared__ float scratch[BLOCK / 32];
  const int64_t row = blockIdx.x;
  const T* x_row = x + row * stride_xm;
  T* y_row = y + row * stride_ym;

  float local_max = -FLT_MAX;
  for (int64_t col = threadIdx.x; col < n_cols; col += BLOCK) {
    local_max = fmaxf(local_max, load_as_float(x_row + col, true));
  }
  const float row_max = block_max<BLOCK>(local_max, scratch);
  block_sync();

  float local_sum = 0.0f;
  for (int64_t col = threadIdx.x; col < n_cols; col += BLOCK) {
    local_sum += __expf(load_as_float(x_row + col, true) - row_max);
  }
  const float inv_sum = 1.0f / block_sum<BLOCK>(local_sum, scratch);

  for (int64_t col = threadIdx.x; col < n_cols; col += BLOCK) {
    const float p = __expf(load_as_float(x_row + col, true) - row_max) * inv_sum;
    store_from_float(y_row + col, p);
  }
}

// ---------------------------------------------------------------------------
// Backward — dx = y * (dy - <dy, y>), y recomputed from x
// ---------------------------------------------------------------------------

template <typename T, int BLOCK, int ITEMS>
__global__ void softmaxBackwardCached(const T* __restrict__ dy,
                                      const T* __restrict__ x,
                                      T* __restrict__ dx,
                                      int64_t n_cols,
                                      int64_t stride_dym,
                                      int64_t stride_xm,
                                      int64_t stride_dxm) {
  __shared__ float scratch[BLOCK / 32];

  const int64_t row = blockIdx.x;
  const T* dy_row = dy + row * stride_dym;
  const T* x_row = x + row * stride_xm;
  T* dx_row = dx + row * stride_dxm;
  const int64_t base = threadIdx.x;

  // Only x was saved by autograd, so y is recomputed here.  y is rounded to the
  // activation dtype before use, matching bit-for-bit what the forward stored —
  // without that, bf16 gradients differ by several ulp.
  float yv[ITEMS];
  float gv[ITEMS];
  float local_max = -FLT_MAX;
#pragma unroll
  for (int i = 0; i < ITEMS; ++i) {
    const int64_t col = base + static_cast<int64_t>(i) * BLOCK;
    yv[i] = load_as_float(x_row + col, col < n_cols);
    local_max = fmaxf(local_max, yv[i]);
  }
  const float row_max = block_max<BLOCK>(local_max, scratch);

  float local_sum = 0.0f;
#pragma unroll
  for (int i = 0; i < ITEMS; ++i) {
    yv[i] = __expf(yv[i] - row_max);
    local_sum += yv[i];
  }
  const float inv_sum = 1.0f / block_sum<BLOCK>(local_sum, scratch);

  float local_dot = 0.0f;
#pragma unroll
  for (int i = 0; i < ITEMS; ++i) {
    const int64_t col = base + static_cast<int64_t>(i) * BLOCK;
    // Round y through the element type, then back to float: identical to the
    // value the forward pass wrote.
    yv[i] = round_through_type<T>(yv[i] * inv_sum);
    gv[i] = col < n_cols ? load_as_float(dy_row + col, true) : 0.0f;
    local_dot += yv[i] * gv[i];
  }
  const float dot = block_sum<BLOCK>(local_dot, scratch);

#pragma unroll
  for (int i = 0; i < ITEMS; ++i) {
    const int64_t col = base + static_cast<int64_t>(i) * BLOCK;
    if (col < n_cols) store_from_float(dx_row + col, yv[i] * (gv[i] - dot));
  }
}

template <typename T>
__global__ void softmaxBackwardStreaming(const T* __restrict__ dy,
                                         const T* __restrict__ x,
                                         T* __restrict__ dx,
                                         int64_t n_cols,
                                         int64_t stride_dym,
                                         int64_t stride_xm,
                                         int64_t stride_dxm) {
  constexpr int BLOCK = 1024;
  __shared__ float scratch[BLOCK / 32];
  const int64_t row = blockIdx.x;
  const T* dy_row = dy + row * stride_dym;
  const T* x_row = x + row * stride_xm;
  T* dx_row = dx + row * stride_dxm;

  float local_max = -FLT_MAX;
  for (int64_t col = threadIdx.x; col < n_cols; col += BLOCK) {
    local_max = fmaxf(local_max, load_as_float(x_row + col, true));
  }
  const float row_max = block_max<BLOCK>(local_max, scratch);
  block_sync();

  float local_sum = 0.0f;
  for (int64_t col = threadIdx.x; col < n_cols; col += BLOCK) {
    local_sum += __expf(load_as_float(x_row + col, true) - row_max);
  }
  const float inv_sum = 1.0f / block_sum<BLOCK>(local_sum, scratch);
  block_sync();

  float local_dot = 0.0f;
  for (int64_t col = threadIdx.x; col < n_cols; col += BLOCK) {
    const float yv = __expf(load_as_float(x_row + col, true) - row_max) * inv_sum;
    local_dot += load_as_float(dy_row + col, true) * yv;
  }
  const float dot = block_sum<BLOCK>(local_dot, scratch);

  for (int64_t col = threadIdx.x; col < n_cols; col += BLOCK) {
    const float yv = __expf(load_as_float(x_row + col, true) - row_max) * inv_sum;
    store_from_float(dx_row + col, yv * (load_as_float(dy_row + col, true) - dot));
  }
}

// ---------------------------------------------------------------------------
// fp64 — a separate, simple path.  The float reductions above are single-
// precision by design; fp64 softmax exists as a correctness oracle, not a hot
// path, so a straightforward shared-memory tree is the right trade here.
// ---------------------------------------------------------------------------

__device__ __forceinline__ double warp_max_d(double v) {
#pragma unroll
  for (int offset = 16; offset > 0; offset >>= 1) v = fmax(v, __shfl_down_sync(0xffffffffu, v, offset));
  return v;
}

__device__ __forceinline__ double warp_sum_d(double v) {
#pragma unroll
  for (int offset = 16; offset > 0; offset >>= 1) v += __shfl_down_sync(0xffffffffu, v, offset);
  return v;
}

template <int BLOCK>
__device__ __forceinline__ double block_reduce_d(double v, double* scratch, bool is_max) {
  constexpr int kWarps = BLOCK / 32;
  const int lane = threadIdx.x % 32;
  const int warp = threadIdx.x / 32;
  v = is_max ? warp_max_d(v) : warp_sum_d(v);
  if (lane == 0) scratch[warp] = v;
  __syncthreads();
  double acc = is_max ? -DBL_MAX : 0.0;
#pragma unroll
  for (int i = 0; i < kWarps; ++i) acc = is_max ? fmax(acc, scratch[i]) : acc + scratch[i];
  return acc;
}

template <int BLOCK>
__global__ void softmaxForwardDouble(const double* __restrict__ x,
                                     double* __restrict__ y,
                                     int64_t n_cols,
                                     int64_t stride_xm,
                                     int64_t stride_ym) {
  __shared__ double scratch[BLOCK / 32];
  const int64_t row = blockIdx.x;
  const double* x_row = x + row * stride_xm;
  double* y_row = y + row * stride_ym;

  double local_max = -DBL_MAX;
  for (int64_t col = threadIdx.x; col < n_cols; col += BLOCK) local_max = fmax(local_max, x_row[col]);
  const double row_max = block_reduce_d<BLOCK>(local_max, scratch, true);
  __syncthreads();

  double local_sum = 0.0;
  for (int64_t col = threadIdx.x; col < n_cols; col += BLOCK) local_sum += exp(x_row[col] - row_max);
  const double inv_sum = 1.0 / block_reduce_d<BLOCK>(local_sum, scratch, false);

  for (int64_t col = threadIdx.x; col < n_cols; col += BLOCK) {
    y_row[col] = exp(x_row[col] - row_max) * inv_sum;
  }
}

template <int BLOCK>
__global__ void softmaxBackwardDouble(const double* __restrict__ dy,
                                      const double* __restrict__ x,
                                      double* __restrict__ dx,
                                      int64_t n_cols,
                                      int64_t stride_dym,
                                      int64_t stride_xm,
                                      int64_t stride_dxm) {
  __shared__ double scratch[BLOCK / 32];
  const int64_t row = blockIdx.x;
  const double* dy_row = dy + row * stride_dym;
  const double* x_row = x + row * stride_xm;
  double* dx_row = dx + row * stride_dxm;

  double local_max = -DBL_MAX;
  for (int64_t col = threadIdx.x; col < n_cols; col += BLOCK) local_max = fmax(local_max, x_row[col]);
  const double row_max = block_reduce_d<BLOCK>(local_max, scratch, true);
  __syncthreads();

  double local_sum = 0.0;
  for (int64_t col = threadIdx.x; col < n_cols; col += BLOCK) local_sum += exp(x_row[col] - row_max);
  const double inv_sum = 1.0 / block_reduce_d<BLOCK>(local_sum, scratch, false);
  __syncthreads();

  double local_dot = 0.0;
  for (int64_t col = threadIdx.x; col < n_cols; col += BLOCK) {
    local_dot += dy_row[col] * (exp(x_row[col] - row_max) * inv_sum);
  }
  const double dot = block_reduce_d<BLOCK>(local_dot, scratch, false);

  for (int64_t col = threadIdx.x; col < n_cols; col += BLOCK) {
    const double yv = exp(x_row[col] - row_max) * inv_sum;
    dx_row[col] = yv * (dy_row[col] - dot);
  }
}

// ---------------------------------------------------------------------------
// Host-side launch dispatch
// ---------------------------------------------------------------------------

// Cached-kernel sizing.
//
// Per-thread register budget is the constraint: the forward keeps one float per
// item, the backward keeps two (y and dy), and 255 registers/thread is the hard
// ceiling.  These caps keep both kernels at a comfortable occupancy; anything
// longer than the largest supported (block, items) pair uses the streaming
// kernel instead of spilling.
constexpr int kMaxColsCached = 1024 * 16;  // 16384

inline int choose_block(int64_t cols) { return cols <= 256 * kItemsMax ? 256 : 1024; }

// Smallest power of two >= ceil(cols / block), capped at max_items.
inline int choose_items(int64_t cols, int block, int max_items) {
  int64_t per_thread = (cols + block - 1) / block;
  int items = 1;
  while (items < per_thread && items < max_items) items <<= 1;
  return items;
}

// Templated launchers: one instantiation per (block, items) pair.  The compiler
// must see ITEMS as a constant for `vals[ITEMS]` to live in registers, which is
// the whole point of the cached kernel.
template <typename T, int BLOCK, int ITEMS>
void launch_forward(const T* xp, T* yp, int64_t rows, int64_t cols, int64_t s_x, int64_t s_y) {
  softmaxForwardCached<T, BLOCK, ITEMS><<<rows, BLOCK>>>(xp, yp, cols, s_x, s_y);
}

template <typename T, int BLOCK, int ITEMS>
void launch_backward(const T* dyp, const T* xp, T* dxp, int64_t rows, int64_t cols,
                     int64_t s_dy, int64_t s_x, int64_t s_dx) {
  softmaxBackwardCached<T, BLOCK, ITEMS><<<rows, BLOCK>>>(dyp, xp, dxp, cols, s_dy, s_x, s_dx);
}

template <typename T, int BLOCK>
void launch_forward_items(const T* xp, T* yp, int64_t rows, int64_t cols, int64_t s_x,
                          int64_t s_y) {
  constexpr int kMaxItems = BLOCK == 256 ? 32 : 16;
  switch (choose_items(cols, BLOCK, kMaxItems)) {
    case 1: launch_forward<T, BLOCK, 1>(xp, yp, rows, cols, s_x, s_y); break;
    case 2: launch_forward<T, BLOCK, 2>(xp, yp, rows, cols, s_x, s_y); break;
    case 4: launch_forward<T, BLOCK, 4>(xp, yp, rows, cols, s_x, s_y); break;
    case 8: launch_forward<T, BLOCK, 8>(xp, yp, rows, cols, s_x, s_y); break;
    case 16: launch_forward<T, BLOCK, 16>(xp, yp, rows, cols, s_x, s_y); break;
    default: launch_forward<T, BLOCK, kMaxItems>(xp, yp, rows, cols, s_x, s_y); break;
  }
}

template <typename T, int BLOCK>
void launch_backward_items(const T* dyp, const T* xp, T* dxp, int64_t rows, int64_t cols,
                           int64_t s_dy, int64_t s_x, int64_t s_dx) {
  constexpr int kMaxItems = BLOCK == 256 ? 32 : 16;
  switch (choose_items(cols, BLOCK, kMaxItems)) {
    case 1: launch_backward<T, BLOCK, 1>(dyp, xp, dxp, rows, cols, s_dy, s_x, s_dx); break;
    case 2: launch_backward<T, BLOCK, 2>(dyp, xp, dxp, rows, cols, s_dy, s_x, s_dx); break;
    case 4: launch_backward<T, BLOCK, 4>(dyp, xp, dxp, rows, cols, s_dy, s_x, s_dx); break;
    case 8: launch_backward<T, BLOCK, 8>(dyp, xp, dxp, rows, cols, s_dy, s_x, s_dx); break;
    case 16: launch_backward<T, BLOCK, 16>(dyp, xp, dxp, rows, cols, s_dy, s_x, s_dx); break;
    default: launch_backward<T, BLOCK, kMaxItems>(dyp, xp, dxp, rows, cols, s_dy, s_x, s_dx); break;
  }
}

template <typename T>
void launch_forward_any(const T* xp, T* yp, int64_t rows, int64_t cols, int64_t s_x, int64_t s_y) {
  if (cols > kMaxColsCached) {
    softmaxForwardStreaming<T><<<rows, 1024>>>(xp, yp, cols, s_x, s_y);
  } else if (cols <= 256 * kItemsMax) {
    launch_forward_items<T, 256>(xp, yp, rows, cols, s_x, s_y);
  } else {
    launch_forward_items<T, 1024>(xp, yp, rows, cols, s_x, s_y);
  }
}

template <typename T>
void launch_backward_any(const T* dyp, const T* xp, T* dxp, int64_t rows, int64_t cols,
                         int64_t s_dy, int64_t s_x, int64_t s_dx) {
  if (cols > kMaxColsCached) {
    softmaxBackwardStreaming<T><<<rows, 1024>>>(dyp, xp, dxp, cols, s_dy, s_x, s_dx);
  } else if (cols <= 256 * kItemsMax) {
    launch_backward_items<T, 256>(dyp, xp, dxp, rows, cols, s_dy, s_x, s_dx);
  } else {
    launch_backward_items<T, 1024>(dyp, xp, dxp, rows, cols, s_dy, s_x, s_dx);
  }
}

void check_2d_cuda(const torch::Tensor& t, const char* name) {
  TORCH_CHECK(t.is_cuda(), name, " must be a CUDA tensor");
  TORCH_CHECK(t.is_contiguous(), name, " must be contiguous");
  TORCH_CHECK(t.dim() == 2, name, " must be 2-D [M, N]");
}

}  // namespace

torch::Tensor softmax_forward(torch::Tensor x) {
  check_2d_cuda(x, "x");
  const at::cuda::OptionalCUDAGuard guard(x.device());

  auto y = torch::empty_like(x);
  const int64_t rows = x.size(0);
  const int64_t cols = x.size(1);
  if (rows == 0 || cols == 0) return y;

  AT_DISPATCH_FLOATING_TYPES_AND2(
      at::ScalarType::Half, at::ScalarType::BFloat16, x.scalar_type(), "softmax_forward", [&] {
        if constexpr (std::is_same_v<scalar_t, double>) {
          softmaxForwardDouble<256><<<rows, 256>>>(
              x.data_ptr<double>(), y.data_ptr<double>(), cols, x.stride(0), y.stride(0));
        } else {
          launch_forward_any<scalar_t>(x.data_ptr<scalar_t>(), y.data_ptr<scalar_t>(), rows,
                                       cols, x.stride(0), y.stride(0));
        }
      });
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return y;
}

torch::Tensor softmax_backward(torch::Tensor dy, torch::Tensor x) {
  check_2d_cuda(dy, "dy");
  check_2d_cuda(x, "x");
  TORCH_CHECK(dy.sizes() == x.sizes(), "dy and x must have the same shape");
  TORCH_CHECK(dy.scalar_type() == x.scalar_type(), "dy and x must share a dtype");
  const at::cuda::OptionalCUDAGuard guard(x.device());

  auto dx = torch::empty_like(x);
  const int64_t rows = x.size(0);
  const int64_t cols = x.size(1);
  if (rows == 0 || cols == 0) return dx;

  AT_DISPATCH_FLOATING_TYPES_AND2(
      at::ScalarType::Half, at::ScalarType::BFloat16, x.scalar_type(), "softmax_backward", [&] {
        if constexpr (std::is_same_v<scalar_t, double>) {
          softmaxBackwardDouble<256><<<rows, 256>>>(
              dy.data_ptr<double>(), x.data_ptr<double>(), dx.data_ptr<double>(), cols,
              dy.stride(0), x.stride(0), dx.stride(0));
        } else {
          launch_backward_any<scalar_t>(dy.data_ptr<scalar_t>(), x.data_ptr<scalar_t>(),
                                        dx.data_ptr<scalar_t>(), rows, cols, dy.stride(0),
                                        x.stride(0), dx.stride(0));
        }
      });
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return dx;
}

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("softmax_forward", &softmax_forward, "softmax forward (CUDA)");
  m.def("softmax_backward", &softmax_backward, "softmax backward (CUDA)");
}
