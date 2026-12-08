// Element load/store and row reductions shared by every CUDA operator.
//
// Two ops now need the same four things: convert an element to the
// accumulation type on load, convert back on store, reduce a warp, reduce a
// block with one shared-memory slot per warp.  They were written twice with
// small differences; this is the union, and the differences are parameters
// rather than a second copy.

#pragma once

#include <torch/extension.h>

#include <cuda.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cfloat>
#include <cmath>
#include <limits>
#include <type_traits>

namespace miniops {

// ---------------------------------------------------------------------------
// Element load / store
//
// Everything below is templated on (T, ACC): T is the storage type of the
// tensor in memory, ACC the type the arithmetic runs in.  Both are compile-time
// so the compiler emits one conversion instruction, not a branch.
// ---------------------------------------------------------------------------

// Load one element as ACC.
template <typename T, typename ACC>
__device__ __forceinline__ ACC load_as(const T* p) {
  if constexpr (std::is_same_v<T, float>) {
    return static_cast<ACC>(__ldg(p));
  } else if constexpr (std::is_same_v<T, at::Half>) {
    return static_cast<ACC>(__half2float(__ldg(reinterpret_cast<const __half*>(p))));
  } else if constexpr (std::is_same_v<T, at::BFloat16>) {
    return static_cast<ACC>(
        __bfloat162float(__ldg(reinterpret_cast<const __nv_bfloat16*>(p))));
  } else {
    return static_cast<ACC>(__ldg(p));
  }
}

// Load one element as ACC, or ``fill`` when ``valid`` is false.
//
// The masked variant exists because the two ops disagree on what an invalid
// lane should hold: softmax wants -FLT_MAX so it never wins the max reduction,
// everything else wants 0 so it contributes nothing to a sum.  A default
// argument would hide that choice at the call site.
template <typename T, typename ACC>
__device__ __forceinline__ ACC load_as(const T* p, bool valid, ACC fill) {
  // If, not a ternary.  A ternary on the *load result* still executes the load
  // in every lane, so a masked lane reads past the end of its row — harmless
  // when the row is not the last one, and a wrong value when it is.
  if (!valid) return fill;
  return load_as<T, ACC>(p);
}

// Store an ACC value through T, with one rounding.
template <typename T, typename ACC>
__device__ __forceinline__ void store_from(T* p, ACC v) {
  if constexpr (std::is_same_v<T, float>) {
    *p = static_cast<float>(v);
  } else if constexpr (std::is_same_v<T, at::Half>) {
    *p = __float2half(static_cast<float>(v));
  } else if constexpr (std::is_same_v<T, at::BFloat16>) {
    *p = __float2bfloat16(static_cast<float>(v));
  } else {
    *p = static_cast<T>(v);
  }
}

// Round a register value through the element type and back.
//
// Used to reproduce, bit for bit, a value that a previous kernel stored and
// this one has to reason about — softmax's backward recomputes `y` in fp32 but
// the forward wrote bf16, and the difference is several ulp.  Takes a register
// value, so it must not use __ldg.
template <typename T, typename ACC>
__device__ __forceinline__ ACC round_through_type(ACC v) {
  if constexpr (std::is_same_v<T, float>) {
    return v;
  } else if constexpr (std::is_same_v<T, at::Half>) {
    return static_cast<ACC>(__half2float(__float2half(static_cast<float>(v))));
  } else if constexpr (std::is_same_v<T, at::BFloat16>) {
    return static_cast<ACC>(__bfloat162float(__float2bfloat16(static_cast<float>(v))));
  } else {
    // T is double (or a type with no rounding to do): pass through, at ACC's
    // precision.  A float parameter here silently truncated fp64 to fp32 —
    // 6.7e-10 of error in a path checked to 1e-12, which is how it was caught.
    return v;
  }
}

// ---------------------------------------------------------------------------
// dtype-generic scalars
//
// A kernel templated on the accumulation type cannot write `-FLT_MAX`, `fmaxf`
// or `__expf` without committing to float.  These three keep the fast intrinsic
// for float and fall back to the exact one for double.
// ---------------------------------------------------------------------------

template <typename ACC>
__device__ __forceinline__ ACC lowest() {
  return -std::numeric_limits<ACC>::max();
}

template <typename ACC>
__device__ __forceinline__ ACC max_of(ACC a, ACC b) {
  if constexpr (std::is_same_v<ACC, double>) {
    return fmax(a, b);
  } else {
    return fmaxf(a, b);
  }
}

template <typename ACC>
__device__ __forceinline__ ACC exp_of(ACC v) {
  if constexpr (std::is_same_v<ACC, double>) {
    return exp(v);
  } else {
    return __expf(v);
  }
}

// ---------------------------------------------------------------------------
// Warp reductions
// ---------------------------------------------------------------------------

template <typename ACC>
__device__ __forceinline__ ACC warp_sum(ACC v) {
#pragma unroll
  for (int offset = 16; offset > 0; offset >>= 1) v += __shfl_down_sync(0xffffffffu, v, offset);
  return v;
}

// fmaxf/fmax, not max(): with <algorithm> in scope `max` resolves to the
// integer overload for float too, which compares the *bit patterns*.  For
// positive floats those agree, which is why this passes on a first look and
// then quietly returns a wrong row max on a row with negative values.
template <typename ACC>
__device__ __forceinline__ ACC _max(ACC a, ACC b) {
  if constexpr (std::is_same_v<ACC, double>) {
    return fmax(a, b);
  } else {
    return fmaxf(a, b);
  }
}

template <typename ACC>
__device__ __forceinline__ ACC warp_max(ACC v) {
#pragma unroll
  for (int offset = 16; offset > 0; offset >>= 1) v = _max(v, __shfl_down_sync(0xffffffffu, v, offset));
  return v;
}

// Broadcast the result of a warp reduction to every lane, so a caller does not
// need a second shuffle to get the row scalar out of lane 0.
template <typename ACC>
__device__ __forceinline__ ACC warp_sum_all(ACC v) {
  return __shfl_sync(0xffffffffu, warp_sum(v), 0);
}

// ---------------------------------------------------------------------------
// Block reductions
//
// One value per warp in shared memory, then every thread reads all of them
// back.  Deliberately not a shared-memory tree: the tree costs one
// __syncthreads per level (8 of them for 256 threads), this costs one.
//
// The second stage needs no barrier — after the first __syncthreads each thread
// reads the per-warp slots independently.
// ---------------------------------------------------------------------------

template <typename ACC, int BLOCK>
__device__ __forceinline__ ACC block_sum(ACC v, ACC* scratch) {
  constexpr int kWarps = BLOCK / 32;
  const int lane = threadIdx.x % 32;
  const int warp = threadIdx.x / 32;
  v = warp_sum(v);
  if (lane == 0) scratch[warp] = v;
  __syncthreads();
  ACC s = ACC(0);
#pragma unroll
  for (int i = 0; i < kWarps; ++i) s += scratch[i];
  return s;
}

template <typename ACC, int BLOCK>
__device__ __forceinline__ ACC block_max(ACC v, ACC* scratch) {
  constexpr int kWarps = BLOCK / 32;
  const int lane = threadIdx.x % 32;
  const int warp = threadIdx.x / 32;
  v = warp_max(v);
  if (lane == 0) scratch[warp] = v;
  __syncthreads();
  ACC m = -std::numeric_limits<ACC>::max();
#pragma unroll
  for (int i = 0; i < kWarps; ++i) m = _max(m, scratch[i]);
  return m;
}

// Successive block reductions need a barrier between them: without it a thread
// can overwrite scratch[warp] for the next reduction while another thread is
// still reading the previous values.
__device__ __forceinline__ void block_sync() { __syncthreads(); }

// ---------------------------------------------------------------------------
// Shared row-width heuristics
// ---------------------------------------------------------------------------

// Both ops cache a row in registers when it fits and stream when it does not;
// these are the two thresholds that decision uses.
constexpr int kItemsMax = 32;
constexpr int kMaxColsCached = 1024 * 16;  // 16384

// One thread block per row is only worth it while each thread still gets real
// work; past 256 * kItemsMax columns the block count would need a 1024-thread
// block to keep one row per block.
inline int choose_block(int64_t cols) { return cols <= 256 * kItemsMax ? 256 : 1024; }

// Smallest power of two >= ceil(cols / block), capped at max_items.
//
// The compiler must see the result as a template constant for `vals[ITEMS]` to
// live in registers rather than local memory, which is why it is a switch over
// this function's return value at every call site.
inline int choose_items(int64_t cols, int block, int max_items) {
  const int64_t per_thread = (cols + block - 1) / block;
  int items = 1;
  while (items < per_thread && items < max_items) items <<= 1;
  return items;
}

// Every entry point here takes a [M, N] row-major tensor; reject anything else
// at the boundary rather than reading the wrong memory.
inline void check_2d_cuda(const torch::Tensor& t, const char* name) {
  TORCH_CHECK(t.is_cuda(), name, " must be a CUDA tensor");
  TORCH_CHECK(t.is_contiguous(), name, " must be contiguous");
  TORCH_CHECK(t.dim() == 2, name, " must be 2-D [M, N]");
}

// Snapshot of one shape, so a kernel launch does not re-derive it.
struct RowLayout {
  int64_t rows;
  int64_t cols;
  int64_t stride;
};

}  // namespace miniops
