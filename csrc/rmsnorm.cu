// Hand-written CUDA RMSNorm: forward, dx, and dw.
//
// Layout: one thread block per row, row-major [M, N].  Each thread owns ITEMS
// elements spaced blockDim apart, so the block reads the row coalesced and never
// touches an element twice.  The row is cached in registers between the sum-of-
// squares pass and the normalisation pass — unlike softmax there is only one
// reduction, so the cached kernel needs a single `__syncthreads`.
//
// Precision: half and bfloat16 input is converted to float on load, everything
// (the sum of squares, the reciprocal square root, the weight multiply) runs in
// float, and the result is rounded to the output dtype on store.  That is
// exactly what MiniMind's eager `(weight * norm(x.float())).type_as(x)` does.
// fp64 input runs the whole thing in double.
//
// The weight is read in *its own* dtype and converted to the accumulation type:
// MiniMind keeps an fp32 Parameter and calls the norm from inside bf16 autocast,
// so the multiply is fp32 and only the product is rounded.  Loading the weight
// as bf16 would round the scale first and change the result by up to 2^-8
// relative — visible at one-ulp granularity, which is the correctness bar here.
//
// The output is written in the target dtype directly, so no Python-side
// `.to(x.dtype)` device copy is needed.  In eager that copy is 33 launches per
// MiniMind step (~2.5 ms measured) and is most of what the fused kernel saves.
//
// dw reduces over rows, not columns, so it is a separate pair of kernels:
// a tiled partial sum (grid over row tiles) followed by a reduction over the
// tiles.  Two stages rather than atomicAdd keeps the result deterministic —
// repeated runs are bit-identical, which is what makes the gradient tests
// meaningful.

#include <torch/extension.h>

#include <c10/cuda/CUDAGuard.h>

#include "common.cuh"

namespace {

using miniops::block_sum;
using miniops::check_2d_cuda;
using miniops::choose_block;
using miniops::choose_items;
using miniops::kItemsMax;
using miniops::kMaxColsCached;
using miniops::load_as;
using miniops::store_from;
using miniops::warp_sum;

// ---------------------------------------------------------------------------
// Forward — y = w * x * rsqrt(mean(x^2) + eps), rstd saved for the backward
// ---------------------------------------------------------------------------

template <typename T, typename WT, typename ACC, int BLOCK, int ITEMS>
__global__ void rmsnormForwardCached(const T* __restrict__ x,
                                     const WT* __restrict__ w,
                                     T* __restrict__ y,
                                     ACC* __restrict__ rstd,
                                     int64_t n_cols,
                                     int64_t stride_xm,
                                     int64_t stride_ym,
                                     ACC eps) {
  __shared__ ACC scratch[BLOCK / 32];

  const int64_t row = blockIdx.x;
  const T* x_row = x + row * stride_xm;
  T* y_row = y + row * stride_ym;

  ACC vals[ITEMS];
  ACC local_ss = ACC(0);
#pragma unroll
  for (int i = 0; i < ITEMS; ++i) {
    const int64_t col = threadIdx.x + static_cast<int64_t>(i) * BLOCK;
    vals[i] = col < n_cols ? load_as<T, ACC>(x_row + col) : ACC(0);
    local_ss += vals[i] * vals[i];
  }
  const ACC ss = block_sum<ACC, BLOCK>(local_ss, scratch);
  const ACC r = ACC(1) / sqrt(ss / static_cast<ACC>(n_cols) + eps);

  // Only thread 0 writes it, but any thread has the same value.
  if (threadIdx.x == 0) rstd[row] = r;

#pragma unroll
  for (int i = 0; i < ITEMS; ++i) {
    const int64_t col = threadIdx.x + static_cast<int64_t>(i) * BLOCK;
    if (col < n_cols) {
      const ACC wi = load_as<WT, ACC>(w + col);
      store_from<T, ACC>(y_row + col, wi * (vals[i] * r));
    }
  }
}

// Warp-per-row path for narrow rows (head_dim 96 is the real one).
//
// One 256-thread block per row leaves 160 of its 256 threads idle when the row
// is 96 wide, and a row's whole lifetime is one launch's worth of work — at
// 5440x96 that was 2.4x slower than torch's fused kernel.  Packing 8 rows into
// one block, one warp each, fills every lane: the reduction is a warp shuffle
// with no shared memory and no barrier at all.
//
// Requires ROWS_PER_BLOCK * 32 >= n_cols, i.e. n_cols <= 256, and ITEMS * 32 >=
// n_cols for the register cache.
template <typename T, typename WT, typename ACC, int ITEMS>
__global__ void rmsnormForwardWarpRows(const T* __restrict__ x,
                                       const WT* __restrict__ w,
                                       T* __restrict__ y,
                                       ACC* __restrict__ rstd,
                                       int64_t n_rows,
                                       int64_t n_cols,
                                       int64_t stride_xm,
                                       int64_t stride_ym,
                                       ACC eps) {
  constexpr int kWarps = 8;
  const int lane = threadIdx.x % 32;
  const int warp = threadIdx.x / 32;
  const int64_t row = static_cast<int64_t>(blockIdx.x) * kWarps + warp;
  if (row >= n_rows) return;

  const T* x_row = x + row * stride_xm;
  T* y_row = y + row * stride_ym;

  ACC vals[ITEMS];
  ACC local_ss = ACC(0);
#pragma unroll
  for (int i = 0; i < ITEMS; ++i) {
    const int64_t col = lane + static_cast<int64_t>(i) * 32;
    vals[i] = col < n_cols ? load_as<T, ACC>(x_row + col) : ACC(0);
    local_ss += vals[i] * vals[i];
  }
  // Warp-only reduction: __shfl_down_sync breadth 16..1, no __syncthreads and
  // no shared memory, because the whole row lives inside one warp.
  local_ss = warp_sum(local_ss);
  const ACC ss = __shfl_sync(0xffffffffu, local_ss, 0);
  const ACC r = ACC(1) / sqrt(ss / static_cast<ACC>(n_cols) + eps);
  if (lane == 0) rstd[row] = r;

#pragma unroll
  for (int i = 0; i < ITEMS; ++i) {
    const int64_t col = lane + static_cast<int64_t>(i) * 32;
    if (col < n_cols) store_from<T, ACC>(y_row + col, load_as<WT, ACC>(w + col) * (vals[i] * r));
  }
}

// dx, same warp-per-row packing: dx = r*dz - (r^3/N)*x*dot(dz, x).
template <typename T, typename WT, typename ACC, int ITEMS>
__global__ void rmsnormBackwardDxWarpRows(const T* __restrict__ x,
                                          const WT* __restrict__ w,
                                          const T* __restrict__ dy,
                                          T* __restrict__ dx,
                                          const ACC* __restrict__ rstd,
                                          int64_t n_rows,
                                          int64_t n_cols,
                                          int64_t stride_xm,
                                          int64_t stride_dym,
                                          int64_t stride_dxm) {
  constexpr int kWarps = 8;
  const int lane = threadIdx.x % 32;
  const int warp = threadIdx.x / 32;
  const int64_t row = static_cast<int64_t>(blockIdx.x) * kWarps + warp;
  if (row >= n_rows) return;

  const T* x_row = x + row * stride_xm;
  const T* dy_row = dy + row * stride_dym;
  T* dx_row = dx + row * stride_dxm;
  const ACC r = rstd[row];

  ACC xv[ITEMS];
  ACC zv[ITEMS];
  ACC local_dot = ACC(0);
#pragma unroll
  for (int i = 0; i < ITEMS; ++i) {
    const int64_t col = lane + static_cast<int64_t>(i) * 32;
    if (col < n_cols) {
      xv[i] = load_as<T, ACC>(x_row + col);
      zv[i] = load_as<T, ACC>(dy_row + col) * load_as<WT, ACC>(w + col);
    } else {
      xv[i] = ACC(0);
      zv[i] = ACC(0);
    }
    local_dot += zv[i] * xv[i];
  }
  local_dot = warp_sum(local_dot);
  const ACC dot = __shfl_sync(0xffffffffu, local_dot, 0);
  const ACC c = (r * r * r) / static_cast<ACC>(n_cols) * dot;

#pragma unroll
  for (int i = 0; i < ITEMS; ++i) {
    const int64_t col = lane + static_cast<int64_t>(i) * 32;
    if (col < n_cols) store_from<T, ACC>(dx_row + col, r * zv[i] - c * xv[i]);
  }
}

// Streaming fallback for rows too long to cache in registers.
template <typename T, typename WT, typename ACC>
__global__ void rmsnormForwardStreaming(const T* __restrict__ x,
                                        const WT* __restrict__ w,
                                        T* __restrict__ y,
                                        ACC* __restrict__ rstd,
                                        int64_t n_cols,
                                        int64_t stride_xm,
                                        int64_t stride_ym,
                                        ACC eps) {
  constexpr int BLOCK = 1024;
  __shared__ ACC scratch[BLOCK / 32];
  const int64_t row = blockIdx.x;
  const T* x_row = x + row * stride_xm;
  T* y_row = y + row * stride_ym;

  ACC local_ss = ACC(0);
  for (int64_t col = threadIdx.x; col < n_cols; col += BLOCK) {
    const ACC v = load_as<T, ACC>(x_row + col);
    local_ss += v * v;
  }
  const ACC ss = block_sum<ACC, BLOCK>(local_ss, scratch);
  const ACC r = ACC(1) / sqrt(ss / static_cast<ACC>(n_cols) + eps);
  if (threadIdx.x == 0) rstd[row] = r;

  for (int64_t col = threadIdx.x; col < n_cols; col += BLOCK) {
    const ACC xi = load_as<T, ACC>(x_row + col);
    const ACC wi = load_as<WT, ACC>(w + col);
    store_from<T, ACC>(y_row + col, wi * (xi * r));
  }
}

// ---------------------------------------------------------------------------
// dx = r*dz - (r^3/N) * x * dot(dz, x),  dz = dy * w
// ---------------------------------------------------------------------------

template <typename T, typename WT, typename ACC, int BLOCK, int ITEMS>
__global__ void rmsnormBackwardDxCached(const T* __restrict__ x,
                                        const WT* __restrict__ w,
                                        const T* __restrict__ dy,
                                        T* __restrict__ dx,
                                        const ACC* __restrict__ rstd,
                                        int64_t n_cols,
                                        int64_t stride_xm,
                                        int64_t stride_dym,
                                        int64_t stride_dxm) {
  __shared__ ACC scratch[BLOCK / 32];

  const int64_t row = blockIdx.x;
  const T* x_row = x + row * stride_xm;
  const T* dy_row = dy + row * stride_dym;
  T* dx_row = dx + row * stride_dxm;
  const ACC r = rstd[row];

  ACC xv[ITEMS];
  ACC zv[ITEMS];
  ACC local_dot = ACC(0);
#pragma unroll
  for (int i = 0; i < ITEMS; ++i) {
    const int64_t col = threadIdx.x + static_cast<int64_t>(i) * BLOCK;
    if (col < n_cols) {
      xv[i] = load_as<T, ACC>(x_row + col);
      zv[i] = load_as<T, ACC>(dy_row + col) * load_as<WT, ACC>(w + col);
    } else {
      xv[i] = ACC(0);
      zv[i] = ACC(0);
    }
    local_dot += zv[i] * xv[i];
  }
  const ACC dot = block_sum<ACC, BLOCK>(local_dot, scratch);
  const ACC c = (r * r * r) / static_cast<ACC>(n_cols) * dot;

#pragma unroll
  for (int i = 0; i < ITEMS; ++i) {
    const int64_t col = threadIdx.x + static_cast<int64_t>(i) * BLOCK;
    if (col < n_cols) store_from<T, ACC>(dx_row + col, r * zv[i] - c * xv[i]);
  }
}

template <typename T, typename WT, typename ACC>
__global__ void rmsnormBackwardDxStreaming(const T* __restrict__ x,
                                           const WT* __restrict__ w,
                                           const T* __restrict__ dy,
                                           T* __restrict__ dx,
                                           const ACC* __restrict__ rstd,
                                           int64_t n_cols,
                                           int64_t stride_xm,
                                           int64_t stride_dym,
                                           int64_t stride_dxm) {
  constexpr int BLOCK = 1024;
  __shared__ ACC scratch[BLOCK / 32];
  const int64_t row = blockIdx.x;
  const T* x_row = x + row * stride_xm;
  const T* dy_row = dy + row * stride_dym;
  T* dx_row = dx + row * stride_dxm;
  const ACC r = rstd[row];

  ACC local_dot = ACC(0);
  for (int64_t col = threadIdx.x; col < n_cols; col += BLOCK) {
    local_dot += (load_as<T, ACC>(dy_row + col) * load_as<WT, ACC>(w + col)) * load_as<T, ACC>(x_row + col);
  }
  const ACC dot = block_sum<ACC, BLOCK>(local_dot, scratch);
  const ACC c = (r * r * r) / static_cast<ACC>(n_cols) * dot;

  for (int64_t col = threadIdx.x; col < n_cols; col += BLOCK) {
    const ACC xi = load_as<T, ACC>(x_row + col);
    const ACC zi = load_as<T, ACC>(dy_row + col) * load_as<WT, ACC>(w + col);
    store_from<T, ACC>(dx_row + col, r * zi - c * xi);
  }
}

// ---------------------------------------------------------------------------
// dw = sum_rows(dy * x * rstd) — two deterministic stages
// ---------------------------------------------------------------------------

// Stage 1: grid = (column blocks, row tiles).  Each block owns 256 columns and
// one contiguous slab of rows, and writes one partial row into
// ``partial[row_tile, col]``.
//
// The row index is the *outer* loop on purpose.  Every thread in the block then
// walks the same row at the same time, one element per column apart, which is
// one coalesced transaction per row.  Thread-major (a whole column per thread)
// reads at stride `n_cols` instead and costs an order of magnitude more
// transactions: measured 89 us against 4 us at 5440x768 on this card.
template <typename T, typename ACC, int ITEMS>
__global__ void rmsnormBackwardDwPartial(const T* __restrict__ x,
                                         const T* __restrict__ dy,
                                         const ACC* __restrict__ rstd,
                                         ACC* __restrict__ partial,
                                         int64_t rows,
                                         int64_t n_cols,
                                         int64_t stride_xm,
                                         int64_t stride_dym,
                                         int64_t row_tiles) {
  const int64_t row_tile = blockIdx.y;
  const int64_t start = row_tile * rows / row_tiles;
  const int64_t end = (row_tile + 1) * rows / row_tiles;

  // One row per loop iteration, ITEMS columns per thread at stride `blockDim`.
  // A block of 32 threads covers 96 columns with ITEMS=4, so the block still
  // spans a whole cache line pair; with one column per thread and a 32-wide
  // block only a third of each transaction was useful (measured 53 us against
  // 6 us at 5440x96 fp32).
  const int64_t base =
      static_cast<int64_t>(blockIdx.x) * blockDim.x * ITEMS + threadIdx.x;

  ACC acc[ITEMS];
#pragma unroll
  for (int i = 0; i < ITEMS; ++i) acc[i] = ACC(0);

  for (int64_t row = start; row < end; ++row) {
    const ACC r = rstd[row];
    const T* xr = x + row * stride_xm;
    const T* dyr = dy + row * stride_dym;
#pragma unroll
    for (int i = 0; i < ITEMS; ++i) {
      const int64_t col = base + static_cast<int64_t>(i) * blockDim.x;
      if (col < n_cols) {
        acc[i] += load_as<T, ACC>(dyr + col) * load_as<T, ACC>(xr + col) * r;
      }
    }
  }

  // Row-major partial: the store and stage 2's read are then both coalesced.
  // Column-major looked natural (one column per thread) and made stage 2 read
  // with stride `row_tiles`: measured 40 us against 5 us.
  ACC* out = partial + blockIdx.y * n_cols;
#pragma unroll
  for (int i = 0; i < ITEMS; ++i) {
    const int64_t col = base + static_cast<int64_t>(i) * blockDim.x;
    if (col < n_cols) out[col] = acc[i];
  }
}

// Stage 2: sum the row tiles for each column.  One thread per column, tiles
// summed in index order, so the result does not depend on scheduling.
template <typename WT, typename ACC>
__global__ void rmsnormBackwardDwReduce(const ACC* __restrict__ partial,
                                        WT* __restrict__ dw,
                                        int64_t n_cols,
                                        int64_t row_tiles) {
  for (int64_t col = blockIdx.x * blockDim.x + threadIdx.x; col < n_cols;
       col += blockDim.x * gridDim.x) {
    ACC s = ACC(0);
    for (int64_t t = 0; t < row_tiles; ++t) s += partial[t * n_cols + col];
    store_from<WT, ACC>(dw + col, s);
  }
}

// ---------------------------------------------------------------------------
// Host-side launch dispatch
// ---------------------------------------------------------------------------

// Row tiles for the dw two-stage reduction: one block per SM at 768 columns,
// 48 x 8 = 384 warps in flight.  The partial buffer stays at 48 x 768 floats.
constexpr int kDwRowTiles = 48;

template <typename T, typename WT, typename ACC, int BLOCK>
void launch_forward_items(const T* xp, const WT* wp, T* yp, ACC* rp, int64_t rows,
                          int64_t cols, int64_t s_x, int64_t s_y, ACC eps) {
  constexpr int kMaxItems = BLOCK == 256 ? 32 : 16;
  const int items = choose_items(cols, BLOCK, kMaxItems);
#define MINIOPS_RMSNORM_FWD(ITEMS)                                                   \
  rmsnormForwardCached<T, WT, ACC, BLOCK, ITEMS>                                     \
      <<<rows, BLOCK>>>(xp, wp, yp, rp, cols, s_x, s_y, eps)
  switch (items) {
    case 1: MINIOPS_RMSNORM_FWD(1); break;
    case 2: MINIOPS_RMSNORM_FWD(2); break;
    case 4: MINIOPS_RMSNORM_FWD(4); break;
    case 8: MINIOPS_RMSNORM_FWD(8); break;
    case 16: MINIOPS_RMSNORM_FWD(16); break;
    default: MINIOPS_RMSNORM_FWD(kMaxItems); break;
  }
#undef MINIOPS_RMSNORM_FWD
}

template <typename T, typename WT, typename ACC, int BLOCK>
void launch_dx_items(const T* xp, const WT* wp, const T* dyp, T* dxp, const ACC* rp,
                     int64_t rows, int64_t cols, int64_t s_x, int64_t s_dy, int64_t s_dx) {
  constexpr int kMaxItems = BLOCK == 256 ? 32 : 16;
  const int items = choose_items(cols, BLOCK, kMaxItems);
#define MINIOPS_RMSNORM_DX(ITEMS)                                                    \
  rmsnormBackwardDxCached<T, WT, ACC, BLOCK, ITEMS>                                  \
      <<<rows, BLOCK>>>(xp, wp, dyp, dxp, rp, cols, s_x, s_dy, s_dx)
  switch (items) {
    case 1: MINIOPS_RMSNORM_DX(1); break;
    case 2: MINIOPS_RMSNORM_DX(2); break;
    case 4: MINIOPS_RMSNORM_DX(4); break;
    case 8: MINIOPS_RMSNORM_DX(8); break;
    case 16: MINIOPS_RMSNORM_DX(16); break;
    default: MINIOPS_RMSNORM_DX(kMaxItems); break;
  }
#undef MINIOPS_RMSNORM_DX
}

template <typename T, typename ACC>
void launch_dw_partial(const T* xp, const T* dyp, const ACC* rp, ACC* partialp, int64_t rows,
                       int64_t cols, int64_t s_x, int64_t s_dy, int64_t row_tiles) {
  // Full 256-thread blocks: this kernel is latency-bound (one dependent load
  // chain per thread), so the thing that matters is how many warps are in
  // flight, not how wide each block's transaction is.  A 32-thread block gave
  // 24 warps in total and measured 1100 us at 5440x768 fp32.
  constexpr int kThreads = 256;
  const int64_t tiles = std::min<int64_t>(rows, row_tiles);
  const int items = choose_items(cols, kThreads, 8);
  // A block covers `items` strides of `kThreads` columns, not just kThreads.
  const int col_blocks = static_cast<int>((cols + kThreads * items - 1) / (kThreads * items));
#define MINIOPS_RMSNORM_DW_PARTIAL(ITEMS)                                            \
  rmsnormBackwardDwPartial<T, ACC, ITEMS>                                            \
      <<<dim3(col_blocks, tiles), kThreads>>>(xp, dyp, rp, partialp, rows, cols, s_x, \
                                              s_dy, tiles)
  switch (items) {
    case 1: MINIOPS_RMSNORM_DW_PARTIAL(1); break;
    case 2: MINIOPS_RMSNORM_DW_PARTIAL(2); break;
    case 4: MINIOPS_RMSNORM_DW_PARTIAL(4); break;
    default: MINIOPS_RMSNORM_DW_PARTIAL(8); break;
  }
#undef MINIOPS_RMSNORM_DW_PARTIAL
}

// Narrow rows (n_cols <= 256) go down the warp-per-row path: 8 rows per block,
// one warp each, no shared memory and no barrier.  See rmsnormForwardWarpRows.
inline bool use_warp_rows(int64_t cols) { return cols <= 256; }

// Values per lane: enough stride-32 slots to cover a 256-wide row, rounded up
// to a power of two so the register array size is a compile-time constant.
// Deliberately capped at 8 (256 columns): at 768 a warp needs 24 values per lane
// and the register file spills, measured 45 us against 40 us for the block path.
inline int choose_warp_items(int64_t cols) {
  int items = 1;
  while (items < 8 && static_cast<int64_t>(items) * 32 < cols) items <<= 1;
  return items;
}

template <typename T, typename WT, typename ACC>
void dispatch_forward(const T* xp, const WT* wp, T* yp, ACC* rp, int64_t rows, int64_t cols,
                      int64_t s_x, int64_t s_y, ACC eps) {
  if (cols > kMaxColsCached) {
    rmsnormForwardStreaming<T, WT, ACC><<<rows, 1024>>>(xp, wp, yp, rp, cols, s_x, s_y, eps);
  } else if (use_warp_rows(cols)) {
    const int64_t blocks = (rows + 7) / 8;
    switch (choose_warp_items(cols)) {
#define MINIOPS_RMSNORM_FWD_WARP(ITEMS)                                              \
      rmsnormForwardWarpRows<T, WT, ACC, ITEMS>                                      \
          <<<blocks, 256>>>(xp, wp, yp, rp, rows, cols, s_x, s_y, eps); break
      case 1: MINIOPS_RMSNORM_FWD_WARP(1);
      case 2: MINIOPS_RMSNORM_FWD_WARP(2);
      case 4: MINIOPS_RMSNORM_FWD_WARP(4);
      case 8: MINIOPS_RMSNORM_FWD_WARP(8);
      case 16: MINIOPS_RMSNORM_FWD_WARP(16);
      default: MINIOPS_RMSNORM_FWD_WARP(32);
#undef MINIOPS_RMSNORM_FWD_WARP
    }
  } else if (choose_block(cols) == 256) {
    launch_forward_items<T, WT, ACC, 256>(xp, wp, yp, rp, rows, cols, s_x, s_y, eps);
  } else {
    launch_forward_items<T, WT, ACC, 1024>(xp, wp, yp, rp, rows, cols, s_x, s_y, eps);
  }
}

template <typename T, typename WT, typename ACC>
void dispatch_dx(const T* xp, const WT* wp, const T* dyp, T* dxp, const ACC* rp, int64_t rows,
                 int64_t cols, int64_t s_x, int64_t s_dy, int64_t s_dx) {
  if (cols > kMaxColsCached) {
    rmsnormBackwardDxStreaming<T, WT, ACC>
        <<<rows, 1024>>>(xp, wp, dyp, dxp, rp, cols, s_x, s_dy, s_dx);
  } else if (use_warp_rows(cols)) {
    const int64_t blocks = (rows + 7) / 8;
    switch (choose_warp_items(cols)) {
#define MINIOPS_RMSNORM_DX_WARP(ITEMS)                                               \
      rmsnormBackwardDxWarpRows<T, WT, ACC, ITEMS>                                   \
          <<<blocks, 256>>>(xp, wp, dyp, dxp, rp, rows, cols, s_x, s_dy, s_dx); break
      case 1: MINIOPS_RMSNORM_DX_WARP(1);
      case 2: MINIOPS_RMSNORM_DX_WARP(2);
      case 4: MINIOPS_RMSNORM_DX_WARP(4);
      case 8: MINIOPS_RMSNORM_DX_WARP(8);
      case 16: MINIOPS_RMSNORM_DX_WARP(16);
      default: MINIOPS_RMSNORM_DX_WARP(32);
#undef MINIOPS_RMSNORM_DX_WARP
    }
  } else if (choose_block(cols) == 256) {
    launch_dx_items<T, WT, ACC, 256>(xp, wp, dyp, dxp, rp, rows, cols, s_x, s_dy, s_dx);
  } else {
    launch_dx_items<T, WT, ACC, 1024>(xp, wp, dyp, dxp, rp, rows, cols, s_x, s_dy, s_dx);
  }
}

// The extendable set of (input dtype, weight dtype) pairs.  Half and bf16 may
// carry an fp32 weight (the autocast case); everything else matches itself.
#define MINIOPS_RMSNORM_DISPATCH(x, w, name, ...)                                       \
  do {                                                                                  \
    const auto x_dtype = (x).scalar_type();                                             \
    if (x_dtype == at::kFloat && (w).scalar_type() == at::kFloat) {                      \
      using T = float; using WT = float; using ACC = float; __VA_ARGS__;                 \
    } else if (x_dtype == at::kDouble && (w).scalar_type() == at::kDouble) {             \
      using T = double; using WT = double; using ACC = double; __VA_ARGS__;              \
    } else if (x_dtype == at::kHalf) {                                                   \
      using T = at::Half; using ACC = float;                                             \
      if ((w).scalar_type() == at::kHalf) { using WT = at::Half; __VA_ARGS__; }           \
      else if ((w).scalar_type() == at::kFloat) { using WT = float; __VA_ARGS__; }        \
      else TORCH_CHECK(false, name ": unsupported weight dtype ", (w).scalar_type());     \
    } else if (x_dtype == at::kBFloat16) {                                               \
      using T = at::BFloat16; using ACC = float;                                          \
      if ((w).scalar_type() == at::kBFloat16) { using WT = at::BFloat16; __VA_ARGS__; }   \
      else if ((w).scalar_type() == at::kFloat) { using WT = float; __VA_ARGS__; }        \
      else TORCH_CHECK(false, name ": unsupported weight dtype ", (w).scalar_type());     \
    } else {                                                                              \
      TORCH_CHECK(false, name ": unsupported input dtype ", x_dtype);                     \
    }                                                                                     \
  } while (0)

}  // namespace

void rmsnorm_forward_out(torch::Tensor x, torch::Tensor w, torch::Tensor y,
                         torch::Tensor rstd, double eps) {
  check_2d_cuda(x, "x");
  check_2d_cuda(y, "y");
  TORCH_CHECK(w.is_cuda() && w.is_contiguous() && w.dim() == 1, "w must be contiguous 1-D CUDA");
  TORCH_CHECK(rstd.is_cuda() && rstd.is_contiguous() && rstd.dim() == 1, "rstd must be 1-D CUDA");
  const at::cuda::OptionalCUDAGuard guard(x.device());

  const int64_t rows = x.size(0);
  const int64_t cols = x.size(1);
  TORCH_CHECK(w.size(0) == cols, "w has ", w.size(0), " elements, x has ", cols, " columns");
  TORCH_CHECK(rstd.size(0) == rows, "rstd has ", rstd.size(0), " elements, x has ", rows, " rows");
  TORCH_CHECK(y.sizes() == x.sizes(), "y must match x");
  TORCH_CHECK(y.scalar_type() == x.scalar_type(), "y must share x's dtype");
  if (rows == 0 || cols == 0) return;

  MINIOPS_RMSNORM_DISPATCH(x, w, "rmsnorm_forward", {
    dispatch_forward<T, WT, ACC>(x.data_ptr<T>(), w.data_ptr<WT>(), y.data_ptr<T>(),
                                 rstd.data_ptr<ACC>(), rows, cols, x.stride(0), y.stride(0),
                                 static_cast<ACC>(eps));
  });
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void rmsnorm_backward_dx_out(torch::Tensor x, torch::Tensor w, torch::Tensor dy,
                             torch::Tensor dx, torch::Tensor rstd) {
  check_2d_cuda(x, "x");
  check_2d_cuda(dy, "dy");
  check_2d_cuda(dx, "dx");
  TORCH_CHECK(dy.sizes() == x.sizes(), "dy and x must have the same shape");
  TORCH_CHECK(dy.scalar_type() == x.scalar_type(), "dy and x must share a dtype");
  const at::cuda::OptionalCUDAGuard guard(x.device());

  const int64_t rows = x.size(0);
  const int64_t cols = x.size(1);
  if (rows == 0 || cols == 0) return;

  MINIOPS_RMSNORM_DISPATCH(x, w, "rmsnorm_backward_dx", {
    dispatch_dx<T, WT, ACC>(x.data_ptr<T>(), w.data_ptr<WT>(), dy.data_ptr<T>(), dx.data_ptr<T>(),
                            rstd.data_ptr<ACC>(), rows, cols, x.stride(0), dy.stride(0),
                            dx.stride(0));
  });
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

void rmsnorm_backward_dw_out(torch::Tensor x, torch::Tensor dy, torch::Tensor rstd,
                             torch::Tensor dw) {
  check_2d_cuda(x, "x");
  check_2d_cuda(dy, "dy");
  TORCH_CHECK(dw.is_cuda() && dw.is_contiguous() && dw.dim() == 1, "dw must be contiguous 1-D CUDA");
  const at::cuda::OptionalCUDAGuard guard(x.device());

  const int64_t rows = x.size(0);
  const int64_t cols = x.size(1);
  TORCH_CHECK(dw.size(0) == cols, "dw has ", dw.size(0), " elements, x has ", cols, " columns");
  if (rows == 0 || cols == 0) return;

  MINIOPS_RMSNORM_DISPATCH(x, dw, "rmsnorm_backward_dw", {
    const int64_t row_tiles = std::min<int64_t>(rows, kDwRowTiles);
    auto partial = torch::empty({row_tiles, cols}, x.options().dtype(
        std::is_same_v<ACC, double> ? at::kDouble : at::kFloat));
    ACC* pp = partial.data_ptr<ACC>();
    launch_dw_partial<T, ACC>(x.data_ptr<T>(), dy.data_ptr<T>(), rstd.data_ptr<ACC>(), pp,
                                  rows, cols, x.stride(0), dy.stride(0), row_tiles);
    const int threads = 256;
    const int blocks = static_cast<int>(std::min<int64_t>((cols + threads - 1) / threads, 1024));
    rmsnormBackwardDwReduce<WT, ACC><<<blocks, threads>>>(pp, dw.data_ptr<WT>(), cols, row_tiles);
  });
  C10_CUDA_KERNEL_LAUNCH_CHECK();
}

// module.cu owns the PYBIND11_MODULE block and calls this.
void bind_rmsnorm(pybind11::module& m) {
  m.def("rmsnorm_forward_out", &rmsnorm_forward_out, "RMSNorm forward (CUDA)");
  m.def("rmsnorm_backward_dx_out", &rmsnorm_backward_dx_out, "RMSNorm dx (CUDA)");
  m.def("rmsnorm_backward_dw_out", &rmsnorm_backward_dw_out, "RMSNorm dw (CUDA)");
}

