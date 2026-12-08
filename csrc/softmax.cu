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

#include "common.cuh"
#include <cuda.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cfloat>
#include <cmath>

namespace {

using miniops::load_as;
using miniops::store_from;
using miniops::round_through_type;
using miniops::block_sum;
using miniops::warp_sum;
using miniops::block_max;
using miniops::block_sync;
using miniops::exp_of;
using miniops::lowest;
using miniops::max_of;
using miniops::check_2d_cuda;
using miniops::choose_block;
using miniops::choose_items;
using miniops::kMaxColsCached;

constexpr int kItemsMax = 32;

// ---------------------------------------------------------------------------
// Forward — cached, one block per row
// ---------------------------------------------------------------------------

// ACC is float for every half/integral type and double for fp64 input.  One
// kernel for both instead of a second copy: the arithmetic is identical, only
// the shared-memory scratch type and the reduction type follow ACC.
template <typename T, typename ACC, int BLOCK, int ITEMS>
__global__ void softmaxForwardCached(const T* __restrict__ x,
                                     T* __restrict__ y,
                                     int64_t n_cols,
                                     int64_t stride_xm,
                                     int64_t stride_ym) {
  __shared__ ACC scratch[BLOCK / 32];

  const int64_t row = blockIdx.x;
  const T* x_row = x + row * stride_xm;
  T* y_row = y + row * stride_ym;
  const int64_t base = threadIdx.x;

  // Pass 1 — load the row into registers and take the max.  The max shift is
  // not cosmetic: exp overflows around |x| > 88 in fp32.
  ACC vals[ITEMS];
  ACC local_max = lowest<ACC>();
#pragma unroll
  for (int i = 0; i < ITEMS; ++i) {
    const int64_t col = base + static_cast<int64_t>(i) * BLOCK;
    vals[i] = col < n_cols ? load_as<T, ACC>(x_row + col) : lowest<ACC>();
    local_max = max_of(local_max, vals[i]);
  }
  const ACC row_max = block_max<ACC, BLOCK>(local_max, scratch);

  // Pass 2 — exp on the cached values, sum them.
  ACC local_sum = ACC(0);
#pragma unroll
  for (int i = 0; i < ITEMS; ++i) {
    vals[i] = exp_of(vals[i] - row_max);
    local_sum += vals[i];
  }
  const ACC inv_sum = ACC(1) / block_sum<ACC, BLOCK>(local_sum, scratch);

  // Pass 3 — normalise from registers and write.  No re-read of x.
#pragma unroll
  for (int i = 0; i < ITEMS; ++i) {
    const int64_t col = base + static_cast<int64_t>(i) * BLOCK;
    if (col < n_cols) store_from<T, ACC>(y_row + col, vals[i] * inv_sum);
  }
}

// Streaming fallback for rows too long to cache in registers.
template <typename T, typename ACC>
__global__ void softmaxForwardStreaming(const T* __restrict__ x,
                                        T* __restrict__ y,
                                        int64_t n_cols,
                                        int64_t stride_xm,
                                        int64_t stride_ym) {
  constexpr int BLOCK = 1024;
  __shared__ ACC scratch[BLOCK / 32];
  const int64_t row = blockIdx.x;
  const T* x_row = x + row * stride_xm;
  T* y_row = y + row * stride_ym;

  ACC local_max = lowest<ACC>();
  for (int64_t col = threadIdx.x; col < n_cols; col += BLOCK) {
    local_max = max_of(local_max, load_as<T, ACC>(x_row + col));
  }
  const ACC row_max = block_max<ACC, BLOCK>(local_max, scratch);
  block_sync();

  ACC local_sum = ACC(0);
  for (int64_t col = threadIdx.x; col < n_cols; col += BLOCK) {
    local_sum += exp_of(load_as<T, ACC>(x_row + col) - row_max);
  }
  const ACC inv_sum = ACC(1) / block_sum<ACC, BLOCK>(local_sum, scratch);

  for (int64_t col = threadIdx.x; col < n_cols; col += BLOCK) {
    const ACC p = exp_of(load_as<T, ACC>(x_row + col) - row_max) * inv_sum;
    store_from<T, ACC>(y_row + col, p);
  }
}

// ---------------------------------------------------------------------------
// Backward — dx = y * (dy - <dy, y>), y recomputed from x
// ---------------------------------------------------------------------------

template <typename T, typename ACC, int BLOCK, int ITEMS>
__global__ void softmaxBackwardCached(const T* __restrict__ dy,
                                      const T* __restrict__ x,
                                      T* __restrict__ dx,
                                      int64_t n_cols,
                                      int64_t stride_dym,
                                      int64_t stride_xm,
                                      int64_t stride_dxm) {
  __shared__ ACC scratch[BLOCK / 32];

  const int64_t row = blockIdx.x;
  const T* dy_row = dy + row * stride_dym;
  const T* x_row = x + row * stride_xm;
  T* dx_row = dx + row * stride_dxm;
  const int64_t base = threadIdx.x;

  // Only x was saved by autograd, so y is recomputed here.  y is rounded to the
  // activation dtype before use, matching bit-for-bit what the forward stored —
  // without that, bf16 gradients differ by several ulp.
  ACC yv[ITEMS];
  ACC gv[ITEMS];
  ACC local_max = lowest<ACC>();
#pragma unroll
  for (int i = 0; i < ITEMS; ++i) {
    const int64_t col = base + static_cast<int64_t>(i) * BLOCK;
    yv[i] = col < n_cols ? load_as<T, ACC>(x_row + col) : lowest<ACC>();
    local_max = max_of(local_max, yv[i]);
  }
  const ACC row_max = block_max<ACC, BLOCK>(local_max, scratch);

  ACC local_sum = ACC(0);
#pragma unroll
  for (int i = 0; i < ITEMS; ++i) {
    yv[i] = exp_of(yv[i] - row_max);
    local_sum += yv[i];
  }
  const ACC inv_sum = ACC(1) / block_sum<ACC, BLOCK>(local_sum, scratch);

  ACC local_dot = ACC(0);
#pragma unroll
  for (int i = 0; i < ITEMS; ++i) {
    const int64_t col = base + static_cast<int64_t>(i) * BLOCK;
    // Round y through the element type, then back to the accumulation type:
    // identical to the value the forward pass wrote.
    yv[i] = round_through_type<T, ACC>(yv[i] * inv_sum);
    gv[i] = col < n_cols ? load_as<T, ACC>(dy_row + col) : ACC(0);
    local_dot += yv[i] * gv[i];
  }
  const ACC dot = block_sum<ACC, BLOCK>(local_dot, scratch);

#pragma unroll
  for (int i = 0; i < ITEMS; ++i) {
    const int64_t col = base + static_cast<int64_t>(i) * BLOCK;
    if (col < n_cols) store_from<T, ACC>(dx_row + col, yv[i] * (gv[i] - dot));
  }
}

template <typename T, typename ACC>
__global__ void softmaxBackwardStreaming(const T* __restrict__ dy,
                                         const T* __restrict__ x,
                                         T* __restrict__ dx,
                                         int64_t n_cols,
                                         int64_t stride_dym,
                                         int64_t stride_xm,
                                         int64_t stride_dxm) {
  constexpr int BLOCK = 1024;
  __shared__ ACC scratch[BLOCK / 32];
  const int64_t row = blockIdx.x;
  const T* dy_row = dy + row * stride_dym;
  const T* x_row = x + row * stride_xm;
  T* dx_row = dx + row * stride_dxm;

  ACC local_max = lowest<ACC>();
  for (int64_t col = threadIdx.x; col < n_cols; col += BLOCK) {
    local_max = max_of(local_max, load_as<T, ACC>(x_row + col));
  }
  const ACC row_max = block_max<ACC, BLOCK>(local_max, scratch);
  block_sync();

  ACC local_sum = ACC(0);
  for (int64_t col = threadIdx.x; col < n_cols; col += BLOCK) {
    local_sum += exp_of(load_as<T, ACC>(x_row + col) - row_max);
  }
  const ACC inv_sum = ACC(1) / block_sum<ACC, BLOCK>(local_sum, scratch);
  block_sync();

  ACC local_dot = ACC(0);
  for (int64_t col = threadIdx.x; col < n_cols; col += BLOCK) {
    const ACC yv = exp_of(load_as<T, ACC>(x_row + col) - row_max) * inv_sum;
    local_dot += load_as<T, ACC>(dy_row + col) * yv;
  }
  const ACC dot = block_sum<ACC, BLOCK>(local_dot, scratch);

  for (int64_t col = threadIdx.x; col < n_cols; col += BLOCK) {
    const ACC yv = exp_of(load_as<T, ACC>(x_row + col) - row_max) * inv_sum;
    store_from<T, ACC>(dx_row + col, yv * (load_as<T, ACC>(dy_row + col) - dot));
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
// Templated launchers: one instantiation per (block, items) pair.  The compiler
// must see ITEMS as a constant for `vals[ITEMS]` to live in registers, which is
// the whole point of the cached kernel.
template <typename T, typename ACC, int BLOCK, int ITEMS>
void launch_forward(const T* xp, T* yp, int64_t rows, int64_t cols, int64_t s_x, int64_t s_y) {
  softmaxForwardCached<T, ACC, BLOCK, ITEMS><<<rows, BLOCK>>>(xp, yp, cols, s_x, s_y);
}

template <typename T, typename ACC, int BLOCK, int ITEMS>
void launch_backward(const T* dyp, const T* xp, T* dxp, int64_t rows, int64_t cols,
                     int64_t s_dy, int64_t s_x, int64_t s_dx) {
  softmaxBackwardCached<T, ACC, BLOCK, ITEMS><<<rows, BLOCK>>>(dyp, xp, dxp, cols, s_dy, s_x, s_dx);
}

template <typename T, typename ACC, int BLOCK>
void launch_forward_items(const T* xp, T* yp, int64_t rows, int64_t cols, int64_t s_x,
                          int64_t s_y) {
  constexpr int kMaxItems = BLOCK == 256 ? 32 : 16;
  switch (choose_items(cols, BLOCK, kMaxItems)) {
    case 1: launch_forward<T, ACC, BLOCK, 1>(xp, yp, rows, cols, s_x, s_y); break;
    case 2: launch_forward<T, ACC, BLOCK, 2>(xp, yp, rows, cols, s_x, s_y); break;
    case 4: launch_forward<T, ACC, BLOCK, 4>(xp, yp, rows, cols, s_x, s_y); break;
    case 8: launch_forward<T, ACC, BLOCK, 8>(xp, yp, rows, cols, s_x, s_y); break;
    case 16: launch_forward<T, ACC, BLOCK, 16>(xp, yp, rows, cols, s_x, s_y); break;
    default: launch_forward<T, ACC, BLOCK, kMaxItems>(xp, yp, rows, cols, s_x, s_y); break;
  }
}

template <typename T, typename ACC, int BLOCK>
void launch_backward_items(const T* dyp, const T* xp, T* dxp, int64_t rows, int64_t cols,
                           int64_t s_dy, int64_t s_x, int64_t s_dx) {
  constexpr int kMaxItems = BLOCK == 256 ? 32 : 16;
  switch (choose_items(cols, BLOCK, kMaxItems)) {
    case 1: launch_backward<T, ACC, BLOCK, 1>(dyp, xp, dxp, rows, cols, s_dy, s_x, s_dx); break;
    case 2: launch_backward<T, ACC, BLOCK, 2>(dyp, xp, dxp, rows, cols, s_dy, s_x, s_dx); break;
    case 4: launch_backward<T, ACC, BLOCK, 4>(dyp, xp, dxp, rows, cols, s_dy, s_x, s_dx); break;
    case 8: launch_backward<T, ACC, BLOCK, 8>(dyp, xp, dxp, rows, cols, s_dy, s_x, s_dx); break;
    case 16: launch_backward<T, ACC, BLOCK, 16>(dyp, xp, dxp, rows, cols, s_dy, s_x, s_dx); break;
    default: launch_backward<T, ACC, BLOCK, kMaxItems>(dyp, xp, dxp, rows, cols, s_dy, s_x, s_dx); break;
  }
}

template <typename T, typename ACC>
void launch_forward_any(const T* xp, T* yp, int64_t rows, int64_t cols, int64_t s_x, int64_t s_y) {
  if (cols > kMaxColsCached) {
    softmaxForwardStreaming<T, ACC><<<rows, 1024>>>(xp, yp, cols, s_x, s_y);
  } else if (cols <= 256 * kItemsMax) {
    launch_forward_items<T, ACC, 256>(xp, yp, rows, cols, s_x, s_y);
  } else {
    launch_forward_items<T, ACC, 1024>(xp, yp, rows, cols, s_x, s_y);
  }
}

template <typename T, typename ACC>
void launch_backward_any(const T* dyp, const T* xp, T* dxp, int64_t rows, int64_t cols,
                         int64_t s_dy, int64_t s_x, int64_t s_dx) {
  if (cols > kMaxColsCached) {
    softmaxBackwardStreaming<T, ACC><<<rows, 1024>>>(dyp, xp, dxp, cols, s_dy, s_x, s_dx);
  } else if (cols <= 256 * kItemsMax) {
    launch_backward_items<T, ACC, 256>(dyp, xp, dxp, rows, cols, s_dy, s_x, s_dx);
  } else {
    launch_backward_items<T, ACC, 1024>(dyp, xp, dxp, rows, cols, s_dy, s_x, s_dx);
  }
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
        // fp64 accumulates in fp64; everything else in fp32.  That choice is
        // the only thing that differs now — there is no second kernel.
        using acc_t = std::conditional_t<std::is_same_v<scalar_t, double>, double, float>;
        launch_forward_any<scalar_t, acc_t>(x.data_ptr<scalar_t>(), y.data_ptr<scalar_t>(),
                                            rows, cols, x.stride(0), y.stride(0));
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
        using acc_t = std::conditional_t<std::is_same_v<scalar_t, double>, double, float>;
        launch_backward_any<scalar_t, acc_t>(dy.data_ptr<scalar_t>(), x.data_ptr<scalar_t>(),
                                             dx.data_ptr<scalar_t>(), rows, cols, dy.stride(0),
                                             x.stride(0), dx.stride(0));
      });
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return dx;
}

// The module itself lives in module.cu; each operator only contributes its own
// binding function, so no operator file has to know about the others.
void bind_softmax(pybind11::module& m) {
  m.def("softmax_forward", &softmax_forward, "softmax forward (CUDA)");
  m.def("softmax_backward", &softmax_backward, "softmax backward (CUDA)");
}
