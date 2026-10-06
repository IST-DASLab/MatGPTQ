/*
 * Copyright (C) 2026 Elvir Crncevic (elvircrn@gmail.com). All Rights Reserved.
 * Heavily adapted by Max Kleinegger (mkleinegger@gmail.com).
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *       http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

#include "include/common.cuh"
#include "include/gemm.h"

#include <cstdlib>
#include <cstring>
#include <type_traits>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_fp16.hpp>
#include <cuda_pipeline.h>
#include <cuda_runtime.h>

namespace MATGPTQ_CUDA {

static constexpr u32 FULL_MASK = 0xFFFFFFFFu;

using Load_t = __int128_t;

DEVICE_INLINE void cp_async128(Load_t *__restrict__ dst, const Load_t *__restrict__ src) {
  u32 s_dst = u32(__cvta_generic_to_shared(dst));
  asm volatile("cp.async.ca.shared.global [%0], [%1], 16;\n" ::"r"(s_dst), "l"(src));
}

template <class T> DEVICE_INLINE auto fp16_to_fp162(const T &x) {
  if constexpr (std::is_same_v<T, half>) {
    return __half2half2(x);
  } else {
    return __bfloat162bfloat162(x);
  }
}

template <class T> DEVICE_INLINE T fp32_to_fp16(float x) {
  if constexpr (std::is_same_v<T, half>) {
    return __float2half_rn(x);
  } else {
    return __float2bfloat16_rn(x);
  }
}

template <class T> DEVICE_INLINE float fp16_to_float(const T &x) {
  if constexpr (std::is_same_v<T, half>) {
    return __half2float(x);
  } else {
    return __bfloat162float(x);
  }
}

// Stolen from CUTLASS.
// Produces [0, 15] ranges.
template <u32 BITS> struct FastInterleavedAndUnbiasedNumericArrayConverterBF16 {
  using result_type = Bfloat16Weight::FragA;
  using source_type = Vec<u32, 8>;
  DEVICE_INLINE
  static result_type convert(u32 source) {
    result_type result;
    auto *h = reinterpret_cast<uint32_t *>(&result);
    constexpr u32 MAGIC_MASK = 0b00000000011110000000000001111000u;
    h[0] = ((source >> 1u) & MAGIC_MASK) | 0x41804180u;
    h[1] = ((source >> 5u) & MAGIC_MASK) | 0x41804180u; //
    h[2] = ((source >> 9u) & MAGIC_MASK) | 0x41804180u;
    h[3] = ((source << 3u) & MAGIC_MASK) | 0x41804180u; //
    u32 DIFF_U32 = 0b01000001100000000100000110000000u;
    const auto DIFF = *reinterpret_cast<__nv_bfloat162 *>(&DIFF_U32);

    result.elems[0] -= DIFF;
    result.elems[1] -= DIFF;
    result.elems[2] -= DIFF;
    result.elems[3] -= DIFF;
    return result;
  }

  DEVICE_INLINE result_type operator()(u32 s) const { return convert(s); }
};

// Stolen from CUTLASS.
// Produces [0, 15] ranges.
template <u32 BITS> struct FastInterleavedAndUnbiasedNumericArrayConverter {
  using result_type = Float16Weight::FragA;
  using source_type = Vec<u32, 8>;

  DEVICE_INLINE
  static result_type convert(u32 const &source) {
    result_type result;

    uint32_t *h = reinterpret_cast<uint32_t *>(&result);
    uint32_t const i4s = reinterpret_cast<uint32_t const &>(source);

    // First, we extract the i4s and construct an intermediate fp16 number.
    static constexpr uint32_t immLut = (0xf0 & 0xcc) | 0xaa;
    static constexpr uint32_t BOTTOM_MASK = 0x000f000f;
    static constexpr uint32_t TOP_MASK = 0x00f000f0;
    static constexpr uint32_t I4s_TO_F16s_MAGIC_NUM = 0x64006400;

    // Note that the entire sequence only requires 1 shift instruction. This is
    // thanks to the register packing format and the fact that we force our
    // integers to be unsigned, and account for this in the fp16 subtractions.
    // In addition, I exploit the fact that sub and fma have the same throughput
    // in order to convert elt_23 and elt_67 to fp16 without having to shift
    // them to the bottom bits before hand.

    // Shift right by 8 to now consider elt_45 and elt_67. Issue first to hide
    // RAW dependency if we issue immediately before required.
    const uint32_t top_i4s = i4s >> 8;
    // Extract elt_01 - (i4s & 0x000f000f) | 0x64006400
    asm volatile("lop3.b32 %0, %1, %2, %3, %4;\n" : "=r"(h[0]) : "r"(i4s), "n"(BOTTOM_MASK), "n"(I4s_TO_F16s_MAGIC_NUM), "n"(immLut));
    // Extract elt_23 (i4s & 0x00f000f0) | 0x64006400
    asm volatile("lop3.b32 %0, %1, %2, %3, %4;\n" : "=r"(h[1]) : "r"(i4s), "n"(TOP_MASK), "n"(I4s_TO_F16s_MAGIC_NUM), "n"(immLut));
    // Extract elt_45 (top_i4s & 0x000f000f) | 0x64006400
    asm volatile("lop3.b32 %0, %1, %2, %3, %4;\n" : "=r"(h[2]) : "r"(top_i4s), "n"(BOTTOM_MASK), "n"(I4s_TO_F16s_MAGIC_NUM), "n"(immLut));
    // Extract elt_67 (top_i4s & 0x00f000f0) | 0x64006400
    asm volatile("lop3.b32 %0, %1, %2, %3, %4;\n" : "=r"(h[3]) : "r"(top_i4s), "n"(TOP_MASK), "n"(I4s_TO_F16s_MAGIC_NUM), "n"(immLut));

    // I use inline PTX below because I am not sure if the compiler will emit
    // float2half instructions if I use the half2 ctor. In this case, I chose
    // performance reliability over code readability.

    // This is the half2 {1032, 1032} represented as an integer.
    // Haotian: subtract {1024, 1024} instead, we do not need to map to [-8, 7]
    static constexpr uint32_t FP16_TOP_MAGIC_NUM = 0x64006400;
    // This is the half2 {1 / 16, 1 / 16} represented as an integer.
    static constexpr uint32_t ONE_SIXTEENTH = 0x2c002c00;
    // Haotian: Let's use {-64, -64}.
    static constexpr uint32_t NEG_64 = 0xd400d400;

    // Finally, we construct the output numbers.
    // Convert elt_01
    asm volatile("sub.f16x2 %0, %1, %2;\n" : "=r"(h[0]) : "r"(h[0]), "r"(FP16_TOP_MAGIC_NUM));
    // Convert elt_23
    asm volatile("fma.rn.f16x2 %0, %1, %2, %3;\n" : "=r"(h[1]) : "r"(h[1]), "r"(ONE_SIXTEENTH), "r"(NEG_64));
    // Convert elt_45
    asm volatile("sub.f16x2 %0, %1, %2;\n" : "=r"(h[2]) : "r"(h[2]), "r"(FP16_TOP_MAGIC_NUM));
    // Convert elt_67
    asm volatile("fma.rn.f16x2 %0, %1, %2, %3;\n" : "=r"(h[3]) : "r"(h[3]), "r"(ONE_SIXTEENTH), "r"(NEG_64));

    return result;
  }

  DEVICE_INLINE result_type operator()(u32 s) const { return convert(s); }
};

[[nodiscard]] __device__ __host__ constexpr int updiv(int x, int y) { return (x + y - 1) / y; }

// Wait until at most `n` async copy stages are still pending.
template <int n> DEVICE_INLINE void cp_async_wait() { asm volatile("cp.async.wait_group %0;\n" ::"n"(n)); }

// Folding the zero point into the scale multiply pays only while dequantization is
// instruction-bound (low bitwidths); see the batched kernel for the measured crossover.
static constexpr int FOLD_CENTRE_MAX_BITS = 4;

// The planes are MSB-first (split_up_n_bits): v0 holds master bits 7-6, v1 bit 5, v2
// bit 4, v3 bits 3-2 and v4 bits 1-0, so a BITS-wide slice reads a prefix of them. The
// high nibble (bits 7-4) alone is the code at <= 4 bits, in units of 16 master steps;
// 6/8-bit codes add the low nibble and come out in master steps. slice_unit<BITS>() is
// that unit: the epilogues multiply it back and the zero point is expressed in it.
template <int BITS> constexpr float slice_unit() { return BITS <= 4 ? 16.0f : 1.0f; }

// -z * scale for a checkpoint zero point z (master codes), the term the kernels fold into
// one hfma2 per weight: c * scale + (-z * scale). In decode units z sits (z - 128) /
// slice_unit() from the symmetric code_zero, whose MSB recentring it inherits. Computed
// in fp32 and rounded once, so the decoded zero never rounds to the weight type alone.
template <int BITS, class Scalar_t> DEVICE_INLINE auto folded_zero(Scalar_t z, Scalar_t scale, float code_zero) {
  const float zero = (fp16_to_float(z) - 128.0f) / slice_unit<BITS>() + code_zero;
  return fp16_to_fp162(fp32_to_fp16<Scalar_t>(-zero * fp16_to_float(scale)));
}

// Nibble bit masks. Each plane word carries the fields of four fragments (j), at the
// positions reduce()/reduce_1_0() in utils.cpp give them; the shifts below move
// fragment j's fields to their significance within the nibble.
static constexpr u32 NIBBLE_LOW_TWO = 0x33333333u;  // bits 1-0
static constexpr u32 NIBBLE_HIGH_TWO = 0xccccccccu; // bits 3-2
static constexpr u32 NIBBLE_BIT1 = 0x22222222u;
static constexpr u32 NIBBLE_BIT0 = 0x11111111u;

// Fragment j's high nibbles (master bits 7-6 from v0, 5 from v1, 4 from v2), one per
// weight, in the order the nibble converters expect.
template <int BITS>
DEVICE_INLINE u32 high_nibbles(const u32 j, const u32 v0_lower, const u32 v0_higher, const u32 v1, const u32 v2) {
  u32 bits;
  switch (j) {
  case 0:
    bits = (v0_lower << 2u) & NIBBLE_HIGH_TWO;
    if constexpr (BITS >= 3) {
      bits |= (v1 >> 2u) & NIBBLE_BIT1;
    }
    if constexpr (BITS >= 4) {
      bits |= (v2 >> 3u) & NIBBLE_BIT0;
    }
    break;
  case 1:
    bits = v0_lower & NIBBLE_HIGH_TWO;
    if constexpr (BITS >= 3) {
      bits |= (v1 >> 1u) & NIBBLE_BIT1;
    }
    if constexpr (BITS >= 4) {
      bits |= (v2 >> 2u) & NIBBLE_BIT0;
    }
    break;
  case 2:
    bits = (v0_higher << 2u) & NIBBLE_HIGH_TWO;
    if constexpr (BITS >= 3) {
      bits |= v1 & NIBBLE_BIT1;
    }
    if constexpr (BITS >= 4) {
      bits |= (v2 >> 1u) & NIBBLE_BIT0;
    }
    break;
  case 3:
    bits = v0_higher & NIBBLE_HIGH_TWO;
    if constexpr (BITS >= 3) {
      bits |= (v1 << 1u) & NIBBLE_BIT1;
    }
    if constexpr (BITS >= 4) {
      bits |= v2 & NIBBLE_BIT0;
    }
    break;
  default:
    bits = 0;
  }
  return bits;
}

// Fragment j's low nibbles (master bits 3-2 from v3, 1-0 from v4); only 6/8-bit reads them.
template <int BITS>
DEVICE_INLINE u32 low_nibbles(const u32 j, const u32 v3_lower, const u32 v3_higher, const u32 v4_lower, const u32 v4_higher) {
  u32 bits2;
  switch (j) {
  case 0:
    bits2 = (v3_lower << 2u) & NIBBLE_HIGH_TWO;
    if constexpr (BITS >= 8) {
      bits2 |= v4_lower & NIBBLE_LOW_TWO;
    }
    break;
  case 1:
    bits2 = v3_lower & NIBBLE_HIGH_TWO;
    if constexpr (BITS >= 8) {
      bits2 |= (v4_lower >> 2u) & NIBBLE_LOW_TWO;
    }
    break;
  case 2:
    bits2 = (v3_higher << 2u) & NIBBLE_HIGH_TWO;
    if constexpr (BITS >= 8) {
      bits2 |= v4_higher & NIBBLE_LOW_TWO;
    }
    break;
  case 3:
    bits2 = v3_higher & NIBBLE_HIGH_TWO;
    if constexpr (BITS >= 8) {
      bits2 |= (v4_higher >> 2u) & NIBBLE_LOW_TWO;
    }
    break;
  default:
    bits2 = 0;
  }
  return bits2;
}

// CENTER=false leaves codes un-centred so the caller can fold the zero point into
// its scale multiply as a single hfma2. Callers with no scale keep CENTER=true.
template <class Conv, int BITS, class T, class U, bool CENTER = true>
DEVICE_INLINE auto convert(const u32 j, const u32 v0_lower, const u32 v0_higher, const u32 v1, const u32 v2, const u32 v3_lower, const u32 v3_higher, const u32 v4_lower, const u32 v4_higher,
                           const T sixteen, const U minus) {
  auto frag_a = Conv()(high_nibbles<BITS>(j, v0_lower, v0_higher, v1, v2));

  if constexpr (BITS >= 6) {
    const auto low_nibble = Conv()(low_nibbles<BITS>(j, v3_lower, v3_higher, v4_lower, v4_higher));

    // 16 * high + low in one instruction; every value is an integer <= 255, exact in
    // fp16 and bf16.
#pragma unroll
    for (int i = 0; i < 4; i++) {
      frag_a.elems[i] = __hfma2(frag_a.elems[i], sixteen, low_nibble.elems[i]);
    }
  }

  if constexpr (CENTER) {
#pragma unroll
    for (int i = 0; i < 4; i++) {
      frag_a.elems[i] = __hsub2(frag_a.elems[i], minus);
    }
  }

  return frag_a;
}

template <u32 OUT_K = 4> using FragC = Vec<float, OUT_K>;

__device__ inline void mma(const Float16Weight::FragA &a_frag, const Float16Weight::FragB &b_frag, FragC<> &frag_c) {
  const uint32_t *a = reinterpret_cast<const uint32_t *>(&a_frag);
  const uint32_t *b = reinterpret_cast<const uint32_t *>(&b_frag);
  float *c = reinterpret_cast<float *>(&frag_c);

  asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
               "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%11,%12,%13};\n"
               : "=f"(c[0]), "=f"(c[1]), "=f"(c[2]), "=f"(c[3])
               : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]), "f"(c[0]), "f"(c[1]), "f"(c[2]), "f"(c[3]));
}

__device__ inline void mma(const Bfloat16Weight::FragA &a_frag, const Bfloat16Weight::FragB &b_frag, FragC<> &frag_c) {
  const uint32_t *a = reinterpret_cast<const uint32_t *>(&a_frag);
  const uint32_t *b = reinterpret_cast<const uint32_t *>(&b_frag);
  float *c = reinterpret_cast<float *>(&frag_c);

  asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
               "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%10,%11,%12,%13};\n"
               : "=f"(c[0]), "=f"(c[1]), "=f"(c[2]), "=f"(c[3])
               : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]), "f"(c[0]), "f"(c[1]), "f"(c[2]), "f"(c[3]));
}

template <class T> __device__ inline void __ldsm2(T &frag_b, const void *smem_ptr) {
  uint32_t *b = reinterpret_cast<uint32_t *>(&frag_b);
  uint32_t smem = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
  asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];\n" : "=r"(b[0]), "=r"(b[1]) : "r"(smem));
}

// Two adjacent batch tiles in one instruction. The x2 form needs the row
// addresses of two 8x8 atoms in lanes 0-15; the x4 form needs four in lanes
// 0-31, which for the staged layout is just `base + lane_id * 8`.
template <class T> __device__ inline void __ldsm4(T &frag_b_lower, T &frag_b_higher, const void *smem_ptr) {
  uint32_t *lower = reinterpret_cast<uint32_t *>(&frag_b_lower);
  uint32_t *higher = reinterpret_cast<uint32_t *>(&frag_b_higher);
  uint32_t smem = static_cast<uint32_t>(__cvta_generic_to_shared(smem_ptr));
  asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];\n"
               : "=r"(lower[0]), "=r"(lower[1]), "=r"(higher[0]), "=r"(higher[1])
               : "r"(smem));
}

// A warp holds the whole batch tile in registers, so each packed weight is
// fetched once and reused across the tile. WARPS_M warps share a double-buffered
// activation tile while WARPS_K warps split the reduction.
template <int BITS, int GROUP_SIZE, int BATCH_TILE, int WARPS_M, int WARPS_K, class Conv_t, class Weight_t>
__global__ __launch_bounds__(32 * WARPS_M *WARPS_K) void gptq_matryoshka_batched(
    u32 m, u32 n, u32 batch_size,
    const u32 *__restrict__ v0_lower_ptr, const u32 *__restrict__ v0_higher_ptr,
    const u32 *__restrict__ v1_ptr, const u32 *__restrict__ v2_ptr,
    const u32 *__restrict__ v3_lower_ptr, const u32 *__restrict__ v3_higher_ptr,
    const u32 *__restrict__ v4_lower_ptr, const u32 *__restrict__ v4_higher_ptr,
    const typename Weight_t::Scalar_t *__restrict__ scales,
    // per-group zero points in master codes, laid out like the scales (Weight_t::has_zero)
    const typename Weight_t::Scalar_t *__restrict__ zeros,
    const typename Weight_t::Scalar_t *__restrict__ input,
    typename Weight_t::Scalar_t *__restrict__ output,
    // Symmetric zero point subtracted from a reconstructed slice code
    float code_zero) {
  using Scalar_t = typename Weight_t::Scalar_t;
  static constexpr bool HAS_ZERO = Weight_t::has_zero;

  static constexpr u32 WARP_SIZE = 32;
  static constexpr u32 CTA_THREADS = WARPS_M * WARPS_K * WARP_SIZE;
  static constexpr u32 OUTPUT_ROWS = 16;
  static constexpr u32 MMA_K = 16;
  static constexpr u32 MMA_N = 8;
  static constexpr u32 REDUCTION_TILE = 64; // k covered by one packed-weight load
  static constexpr u32 BATCH_TILES = BATCH_TILE / MMA_N;
  static constexpr u32 STAGE_K = REDUCTION_TILE * WARPS_K;
  static constexpr u32 B_PER_K_TILE = BATCH_TILE * MMA_K;
  static constexpr u32 STAGE_HALVES = STAGE_K * BATCH_TILE;
  static constexpr u32 CHUNKS_PER_BATCH = STAGE_K / 8;
  static constexpr u32 COPIES_PER_STAGE = BATCH_TILE * CHUNKS_PER_BATCH;
  static constexpr u32 COPIES_PER_THREAD = updiv(COPIES_PER_STAGE, CTA_THREADS);
  // A wide row block can have more threads than 16-byte chunks to stage.
  static constexpr bool COPIES_COVER_CTA = COPIES_PER_STAGE % CTA_THREADS == 0;
  // The cross-warp reduction only runs after the last stage, so it reuses s_b.
  static constexpr u32 REDUCE_HALVES = 2 * (WARPS_K - 1) * WARPS_M * WARP_SIZE * BATCH_TILES * 4;
  static constexpr u32 SMEM_HALVES = (2 * STAGE_HALVES > REDUCE_HALVES) ? 2 * STAGE_HALVES : REDUCE_HALVES;
  // Groups a single reduction tile spans; the coarser group sizes stay at one.
  static constexpr u32 GROUPS_PER_TILE = [] {
    if constexpr (GROUP_SIZE == -1) {
      return 1u;
    } else {
      return REDUCTION_TILE < static_cast<u32>(GROUP_SIZE)
                 ? 1u
                 : REDUCTION_TILE / static_cast<u32>(GROUP_SIZE);
    }
  }();

  static_assert(BATCH_TILE % MMA_N == 0);

  __shared__ __align__(128) Scalar_t s_b[SMEM_HALVES];

  const u32 thread_id = threadIdx.x;
  const u32 warp_id = thread_id / WARP_SIZE;
  const u32 lane_id = thread_id % WARP_SIZE;
  const u32 warp_m = warp_id % WARPS_M;
  const u32 warp_k = warp_id / WARPS_M;

  const u32 row_tile_count = m / OUTPUT_ROWS;
  const u32 block_row_tile = blockIdx.x * WARPS_M + warp_m;
  const bool active_row_tile = block_row_tile < row_tile_count;
  const u32 row_tile16 = min(block_row_tile, row_tile_count - 1);
  const u32 output_row_lower = row_tile16 * OUTPUT_ROWS + lane_id / 4;
  const u32 output_row_higher = output_row_lower + 8;
  const u32 batch_base = blockIdx.y * BATCH_TILE;
  const u32 active_batch = min(static_cast<u32>(BATCH_TILE), batch_size - batch_base);
  const u32 last_batch_row = batch_size - 1;

  FragC<> frag_c[BATCH_TILES];
#pragma unroll
  for (u32 batch_tile = 0; batch_tile < BATCH_TILES; batch_tile++) {
#pragma unroll
    for (u32 i = 0; i < 4; i++) {
      frag_c[batch_tile][i] = 0.0f;
    }
  }

  // A whole-tensor scale is loop invariant, so it is folded into the epilogue
  // instead of costing four multiplies per dequantized fragment.
  Scalar_t tensor_scale_lower{}, tensor_scale_higher{};
  if constexpr (GROUP_SIZE == -1) {
    tensor_scale_lower = scales[output_row_lower];
    tensor_scale_higher = scales[output_row_higher];
  }
  // ... unless there are zeros too: then both fold into one hfma2 per weight
  typename Weight_t::Group_t row_scale_lower{}, row_scale_higher{}, row_negz_lower{}, row_negz_higher{};
  if constexpr (HAS_ZERO && GROUP_SIZE == -1) {
    row_scale_lower = fp16_to_fp162(tensor_scale_lower);
    row_scale_higher = fp16_to_fp162(tensor_scale_higher);
    row_negz_lower = folded_zero<BITS>(zeros[output_row_lower], tensor_scale_lower, code_zero);
    row_negz_higher = folded_zero<BITS>(zeros[output_row_higher], tensor_scale_higher, code_zero);
  }

  // Rows past the batch are clamped onto the last real row rather than masked:
  // they only ever land in accumulator columns the epilogue does not store, and
  // this keeps the copy loop branch-free and fully unrolled.
  auto stage_copy = [&](u32 k_base, u32 buffer) {
#pragma unroll
    for (u32 c = 0; c < COPIES_PER_THREAD; c++) {
      const u32 copy = thread_id + c * CTA_THREADS;
      if constexpr (!COPIES_COVER_CTA) {
        if (copy >= COPIES_PER_STAGE) {
          break;
        }
      }
      const u32 batch = copy / CHUNKS_PER_BATCH;
      const u32 reduction = (copy % CHUNKS_PER_BATCH) * 8;
      const u32 dst = buffer * STAGE_HALVES + (reduction / MMA_K) * B_PER_K_TILE +
                      (batch / MMA_N) * 128 + ((reduction % MMA_K) / 8) * 64 + (batch % MMA_N) * 8;
      const u32 src_row = min(batch_base + batch, last_batch_row);
      cp_async128(reinterpret_cast<Load_t *>(s_b + dst),
                  reinterpret_cast<const Load_t *>(input + static_cast<size_t>(src_row) * n + k_base + reduction));
    }
    __pipeline_commit();
  };

  // Everything a warp needs for one 64-wide reduction tile, held in registers so
  // the next tile can be fetched while the current one is still feeding MMAs.
  // Same fold as the direct kernel: (c - z) * s == c * s - z * s, so with -z*s
  // precomputed per group the centre and the scale cost one hfma2 per half2
  // instead of a hsub2 and a hmul2. Gated to low bitwidths for the same reason --
  // there the kernel is instruction-bound and the extra live values are cheap.
  //
  // Also gated to BATCH_TILE <= 16 -- the fold needs register headroom. T16 sits
  // at 62 registers with 4+ blocks/SM and gained 1.01-1.11x everywhere. T32 is at
  // the 64-register boundary (56-62 -> 63-64) and netted to zero: +1.9% at 2-bit,
  // -1.7% at 3-bit, mixed at 4-bit. T64 crosses it (80 -> 93, 3 -> 2 blocks/SM)
  // and lost 0.83-0.90x at batch 64 on m >= 8192. Above T16 the instantiations
  // compile to the original code, byte for byte.
  //
  // Zero-point kernels always fold (see folded_zero()), per group or, with per-row scales, per row.
  static constexpr bool FOLD_CENTRE =
      HAS_ZERO || ((BITS <= FOLD_CENTRE_MAX_BITS) && (GROUP_SIZE != -1) && (BATCH_TILE <= 16));

  struct ReductionTile {
    u32 v0_lower, v0_higher, v1, v2, v3_lower, v3_higher, v4_lower, v4_higher;
    typename Weight_t::Group_t scale_lower[GROUPS_PER_TILE];
    typename Weight_t::Group_t scale_higher[GROUPS_PER_TILE];
    typename Weight_t::Group_t negz_lower[FOLD_CENTRE ? GROUPS_PER_TILE : 1];
    typename Weight_t::Group_t negz_higher[FOLD_CENTRE ? GROUPS_PER_TILE : 1];
  };

  auto load_reduction_tile = [&](u32 reduction_tile) {
    ReductionTile tile{};
    const u32 weights_index = row_tile16 * (n / 2) + reduction_tile * WARP_SIZE + lane_id;
    tile.v0_lower = v0_lower_ptr[weights_index];
    tile.v0_higher = v0_higher_ptr[weights_index];
    if constexpr (BITS >= 3) {
      tile.v1 = v1_ptr[weights_index];
    }
    if constexpr (BITS >= 4) {
      tile.v2 = v2_ptr[weights_index];
    }
    if constexpr (BITS >= 6) {
      tile.v3_lower = v3_lower_ptr[weights_index];
      tile.v3_higher = v3_higher_ptr[weights_index];
    }
    if constexpr (BITS >= 8) {
      tile.v4_lower = v4_lower_ptr[weights_index];
      tile.v4_higher = v4_higher_ptr[weights_index];
    }
    if constexpr (GROUP_SIZE != -1) {
      const u32 scale_base =
          row_tile16 * (n / GROUP_SIZE) * 16 + (reduction_tile * REDUCTION_TILE / GROUP_SIZE) * 16 + lane_id / 4;
#pragma unroll
      for (u32 group = 0; group < GROUPS_PER_TILE; group++) {
        tile.scale_lower[group] = fp16_to_fp162(scales[scale_base + group * 16]);
        tile.scale_higher[group] = fp16_to_fp162(scales[scale_base + group * 16 + 8]);
        if constexpr (HAS_ZERO) {
          tile.negz_lower[group] = folded_zero<BITS>(zeros[scale_base + group * 16],
                                                     scales[scale_base + group * 16], code_zero);
          tile.negz_higher[group] = folded_zero<BITS>(zeros[scale_base + group * 16 + 8],
                                                      scales[scale_base + group * 16 + 8], code_zero);
        } else if constexpr (FOLD_CENTRE) {
          const auto minus_neg = fp16_to_fp162<Scalar_t>(fp32_to_fp16<Scalar_t>(-code_zero));
          tile.negz_lower[group] = __hmul2(minus_neg, tile.scale_lower[group]);
          tile.negz_higher[group] = __hmul2(minus_neg, tile.scale_higher[group]);
        }
      }
    }
    return tile;
  };

  const u32 stages = n / STAGE_K;
  const u32 reduction_tiles = n / REDUCTION_TILE;
  stage_copy(0, 0);
  auto tile = load_reduction_tile(min(warp_k, reduction_tiles - 1));

  for (u32 stage = 0; stage < stages; stage++) {
    const u32 buffer = stage & 1u;
    if (stage + 1 < stages) {
      stage_copy((stage + 1) * STAGE_K, buffer ^ 1u);
    }
    // Issued before this stage's MMAs so the ~500-cycle global latency is paid
    // under tensor-core work rather than in front of the first convert.
    const auto next = load_reduction_tile(min((stage + 1) * WARPS_K + warp_k, reduction_tiles - 1));
    if (stage + 1 < stages) {
      cp_async_wait<1>(); // this stage's copies landed; the next one is still in flight
    } else {
      cp_async_wait<0>();
    }
    __syncthreads();

#pragma unroll
    for (u32 mma_tile = 0; mma_tile < 4; mma_tile++) {
      const auto sixteen = fp16_to_fp162<Scalar_t>(fp32_to_fp16<Scalar_t>(16.0f));
      const auto minus = fp16_to_fp162<Scalar_t>(fp32_to_fp16<Scalar_t>(code_zero));
      auto frag_a = convert<Conv_t, BITS, typename Weight_t::Group_t, typename Weight_t::Group_t, !FOLD_CENTRE>(
          mma_tile, tile.v0_lower, tile.v0_higher, tile.v1, tile.v2, tile.v3_lower, tile.v3_higher, tile.v4_lower,
          tile.v4_higher, sixteen, minus);

      if constexpr (HAS_ZERO && GROUP_SIZE == -1) {
        frag_a.elems[0] = __hfma2(frag_a.elems[0], row_scale_lower, row_negz_lower);
        frag_a.elems[2] = __hfma2(frag_a.elems[2], row_scale_lower, row_negz_lower);
        frag_a.elems[1] = __hfma2(frag_a.elems[1], row_scale_higher, row_negz_higher);
        frag_a.elems[3] = __hfma2(frag_a.elems[3], row_scale_higher, row_negz_higher);
      } else if constexpr (GROUP_SIZE != -1) {
        const u32 group = (mma_tile * MMA_K) / GROUP_SIZE;
        if constexpr (FOLD_CENTRE) {
          frag_a.elems[0] = __hfma2(frag_a.elems[0], tile.scale_lower[group], tile.negz_lower[group]);
          frag_a.elems[2] = __hfma2(frag_a.elems[2], tile.scale_lower[group], tile.negz_lower[group]);
          frag_a.elems[1] = __hfma2(frag_a.elems[1], tile.scale_higher[group], tile.negz_higher[group]);
          frag_a.elems[3] = __hfma2(frag_a.elems[3], tile.scale_higher[group], tile.negz_higher[group]);
        } else {
          frag_a.elems[0] = __hmul2(frag_a.elems[0], tile.scale_lower[group]);
          frag_a.elems[2] = __hmul2(frag_a.elems[2], tile.scale_lower[group]);
          frag_a.elems[1] = __hmul2(frag_a.elems[1], tile.scale_higher[group]);
          frag_a.elems[3] = __hmul2(frag_a.elems[3], tile.scale_higher[group]);
        }
      }

      const auto *b_base = s_b + buffer * STAGE_HALVES + (warp_k * 4 + mma_tile) * B_PER_K_TILE + lane_id * 8;
      typename Weight_t::FragB frag_b[BATCH_TILES];
      if constexpr (BATCH_TILES == 1) {
        __ldsm2(frag_b[0], b_base);
      } else {
#pragma unroll
        for (u32 batch_pair = 0; batch_pair < BATCH_TILES / 2; batch_pair++) {
          __ldsm4(frag_b[2 * batch_pair], frag_b[2 * batch_pair + 1], b_base + batch_pair * 256);
        }
      }
#pragma unroll
      for (u32 batch_tile = 0; batch_tile < BATCH_TILES; batch_tile++) {
        mma(frag_a, frag_b[batch_tile], frag_c[batch_tile]);
      }
    }

    __syncthreads(); // the buffer is refilled two stages from now
    tile = next;
  }

  if constexpr (WARPS_K > 1) {
    auto *s_reduce = reinterpret_cast<float *>(s_b);
    const u32 slot = (warp_m * WARP_SIZE + lane_id) * BATCH_TILES * 4;
    if (warp_k != 0) {
#pragma unroll
      for (u32 batch_tile = 0; batch_tile < BATCH_TILES; batch_tile++) {
#pragma unroll
        for (u32 i = 0; i < 4; i++) {
          s_reduce[(warp_k - 1) * WARPS_M * WARP_SIZE * BATCH_TILES * 4 + slot + batch_tile * 4 + i] =
              frag_c[batch_tile][i];
        }
      }
    }
    __syncthreads();
    if (warp_k != 0) {
      return;
    }
#pragma unroll
    for (u32 source = 1; source < WARPS_K; source++) {
#pragma unroll
      for (u32 batch_tile = 0; batch_tile < BATCH_TILES; batch_tile++) {
#pragma unroll
        for (u32 i = 0; i < 4; i++) {
          frag_c[batch_tile][i] +=
              s_reduce[(source - 1) * WARPS_M * WARP_SIZE * BATCH_TILES * 4 + slot + batch_tile * 4 + i];
        }
      }
    }
  }

  static constexpr float OUTPUT_SCALE = slice_unit<BITS>();
  float scale_lower = OUTPUT_SCALE, scale_higher = OUTPUT_SCALE;
  if constexpr (GROUP_SIZE == -1 && !HAS_ZERO) {  // with zeros the row scale was applied per weight
    scale_lower *= fp16_to_float(tensor_scale_lower);
    scale_higher *= fp16_to_float(tensor_scale_higher);
  }

#pragma unroll
  for (u32 batch_tile = 0; batch_tile < BATCH_TILES; batch_tile++) {
    const u32 output_column = batch_tile * MMA_N + 2 * (lane_id % 4);
    if (active_row_tile && output_column < active_batch) {
      output[(batch_base + output_column) * m + output_row_lower] =
          fp32_to_fp16<Scalar_t>(frag_c[batch_tile][0] * scale_lower);
      output[(batch_base + output_column) * m + output_row_higher] =
          fp32_to_fp16<Scalar_t>(frag_c[batch_tile][2] * scale_higher);
    }
    if (active_row_tile && output_column + 1 < active_batch) {
      output[(batch_base + output_column + 1) * m + output_row_lower] =
          fp32_to_fp16<Scalar_t>(frag_c[batch_tile][1] * scale_lower);
      output[(batch_base + output_column + 1) * m + output_row_higher] =
          fp32_to_fp16<Scalar_t>(frag_c[batch_tile][3] * scale_higher);
    }
  }
}

struct PackedWeights {
  const u32 *v0_lower;
  const u32 *v0_higher;
  const u32 *v1;
  const u32 *v2;
  const u32 *v3_lower;
  const u32 *v3_higher;
  const u32 *v4_lower;
  const u32 *v4_higher;
};

// One matmul call: everything a launch needs besides its compile-time configuration.
struct Problem {
  u32 m, n, batch_size;
  PackedWeights weights;
  const void *scales;
  const void *zeros;  // per-group zero points like the scales, or nullptr for the symmetric 128
  const void *input;
  void *output;
  float code_zero;
  cudaStream_t stream;
};

template <int BITS, class Weight_t>
using Converter_t = std::conditional_t<
    std::is_same_v<typename Weight_t::Scalar_t, half>,
    FastInterleavedAndUnbiasedNumericArrayConverter<BITS>,
    FastInterleavedAndUnbiasedNumericArrayConverterBF16<BITS>>;

#include "include/direct.cuh"

static constexpr int BATCHED_WARPS_M = 4;
static constexpr int BATCHED_WIDE_WARPS_M = 8;
static constexpr int BATCHED_NARROW_WARPS_M = 2;
static constexpr int BATCHED_WARPS_K = 2;

static u32 device_sm_count() {
  static const u32 count = [] {
    int device = 0, sms = 0;
    CHECK_CUDA(cudaGetDevice(&device));
    CHECK_CUDA(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, device));
    return static_cast<u32>(sms);
  }();
  return count;
}

template <int BITS, int GROUP_SIZE, int BATCH_TILE, int WARPS_M, int WARPS_K, class Weight_t>
void launch_batched_k(const Problem &p) {
  using Scalar_t = typename Weight_t::Scalar_t;
  const PackedWeights &w = p.weights;
  gptq_matryoshka_batched<BITS, GROUP_SIZE, BATCH_TILE, WARPS_M, WARPS_K, Converter_t<BITS, Weight_t>, Weight_t>
      <<<dim3(updiv(p.m, 16 * WARPS_M), updiv(p.batch_size, BATCH_TILE), 1), 32 * WARPS_M * WARPS_K, 0, p.stream>>>(
          p.m, p.n, p.batch_size,
          w.v0_lower, w.v0_higher, w.v1, w.v2, w.v3_lower, w.v3_higher, w.v4_lower, w.v4_higher,
          reinterpret_cast<const Scalar_t *>(p.scales),
          reinterpret_cast<const Scalar_t *>(p.zeros),
          reinterpret_cast<const Scalar_t *>(p.input),
          reinterpret_cast<Scalar_t *>(p.output), p.code_zero);
}

// Warps of one instantiation the device keeps resident at once, from the occupancy
// API (registers, shared memory and the per-SM ceilings all included), cached per
// instantiation. It is what decides the reduction split below: 8-warp blocks pack
// five to an SM (40 warps) where 16-warp blocks pack two (32) and 32-warp blocks
// one, which the register counts alone (46-62 everywhere) do not reveal.
template <int BITS, int GROUP_SIZE, int BATCH_TILE, int WARPS_M, int WARPS_K, class Weight_t>
u32 batched_resident_warps() {
  static const u32 warps = [] {
    int blocks_per_sm = 0;
    CHECK_CUDA(cudaOccupancyMaxActiveBlocksPerMultiprocessor(
        &blocks_per_sm,
        gptq_matryoshka_batched<
            BITS, GROUP_SIZE, BATCH_TILE, WARPS_M, WARPS_K, Converter_t<BITS, Weight_t>, Weight_t>,
        32 * WARPS_M * WARPS_K, 0));
    return static_cast<u32>(blocks_per_sm) * WARPS_M * WARPS_K * device_sm_count();
  }();
  return warps;
}

// Every 16-row tile puts one warp per K split in flight, whatever WARPS_M groups them
// into, so a launch is a single wave when (m / 16) * WARPS_K warps are resident at once.
template <int BITS, int GROUP_SIZE, int BATCH_TILE, int WARPS_M, int WARPS_K, class Weight_t>
bool batched_one_wave(u32 m) {
  return updiv(m, 16) * WARPS_K <=
         batched_resident_warps<BITS, GROUP_SIZE, BATCH_TILE, WARPS_M, WARPS_K, Weight_t>();
}

// The kernel walks n in stages of REDUCTION_TILE * WARPS_K columns and has no tail
// stage, so a split may only be used where its stage width divides n (n=11008 with
// WARPS_K=8 would drop the last 256 columns). WARPS_K=2 needs n % 128 == 0, which the
// packed layout guarantees.
template <int WARPS_K>
constexpr bool batched_stage_divides(u32 n) {
  return n % (64u * WARPS_K) == 0;
}

// Reduction-split selection for a fixed WARPS_M. Extra WARPS_K adds parallelism
// without re-reading the weights (unlike a smaller BATCH_TILE), and the deepest split
// that still fits one wave wins: measured on an 84-SM A6000 at batch 4-16, m=4096
// takes 8, m=8192 4, m=12288-14336 2, and a split that spills into a second wave
// loses 5-25% to its tail. When even WARPS_K=2 is multi-wave (m=28672) the 2.7 waves
// of a 4-way split beat the 1.3 waves of a 2-way one by 1.05-1.20x -- except for the
// 16-row tile below 4 bits (2-bit 0.94x, 3-bit 0.99x). At batch >= 32 the kernel is
// compute-bound and any split loses. Shared memory for the cross-warp reduction
// scales with WARPS_K * WARPS_M * BATCH_TILE, hence the guards; over them ptxas
// rejects the launch.
template <int BITS, int GROUP_SIZE, int BATCH_TILE, int WARPS_M, class Weight_t>
void launch_batched(const Problem &p) {
  if (p.batch_size <= 16) {
    if constexpr (WARPS_M * 8 <= 32 && WARPS_M * BATCH_TILE <= 64) {
      if (batched_stage_divides<8>(p.n) &&
          batched_one_wave<BITS, GROUP_SIZE, BATCH_TILE, WARPS_M, 8, Weight_t>(p.m)) {
        return launch_batched_k<BITS, GROUP_SIZE, BATCH_TILE, WARPS_M, 8, Weight_t>(p);
      }
    }
    if constexpr (WARPS_M * 4 <= 32 && WARPS_M * BATCH_TILE <= 128) {
      const bool multi_wave =
          !batched_one_wave<BITS, GROUP_SIZE, BATCH_TILE, WARPS_M, 2, Weight_t>(p.m) &&
          (BATCH_TILE <= 8 || BITS >= 4);
      if (batched_stage_divides<4>(p.n) &&
          (batched_one_wave<BITS, GROUP_SIZE, BATCH_TILE, WARPS_M, 4, Weight_t>(p.m) || multi_wave)) {
        return launch_batched_k<BITS, GROUP_SIZE, BATCH_TILE, WARPS_M, 4, Weight_t>(p);
      }
    }
  }
  launch_batched_k<BITS, GROUP_SIZE, BATCH_TILE, WARPS_M, BATCHED_WARPS_K, Weight_t>(p);
}

// The 8-row tile picks WARPS_M and WARPS_K together: four warps per block unless that
// leaves SMs idle (m=4096 is 64 blocks on 84 SMs, and two-warp blocks there are worth
// 1.03-1.07x), and two warps per block wherever their denser packing keeps a split
// one wave that four cannot (m=12288: 384 blocks x 8 warps at 40 per SM, 1.11x over
// the 2-way split the four-warp grouping is left with). Nothing fits a tall matrix
// (m=28672), where the 4-way split's fuller last wave wins at every bitwidth.
template <int BITS, int GROUP_SIZE, class Weight_t>
void launch_batched_small(const Problem &p) {
  constexpr int T = 8;
  constexpr int WIDE = BATCHED_WARPS_M, NARROW = BATCHED_NARROW_WARPS_M;
  const bool blocks_short = updiv(p.m, 16 * WIDE) < device_sm_count();
  // Deepest split first; at each depth the four-warp grouping before the two-warp one.
  auto one_wave_split = [&]<int WARPS_K>() {
    if (!batched_stage_divides<WARPS_K>(p.n)) {
      return false;
    }
    if (!blocks_short && batched_one_wave<BITS, GROUP_SIZE, T, WIDE, WARPS_K, Weight_t>(p.m)) {
      launch_batched_k<BITS, GROUP_SIZE, T, WIDE, WARPS_K, Weight_t>(p);
      return true;
    }
    if (batched_one_wave<BITS, GROUP_SIZE, T, NARROW, WARPS_K, Weight_t>(p.m)) {
      launch_batched_k<BITS, GROUP_SIZE, T, NARROW, WARPS_K, Weight_t>(p);
      return true;
    }
    return false;
  };
  if (one_wave_split.template operator()<8>() || one_wave_split.template operator()<4>() ||
      one_wave_split.template operator()<2>()) {
    return;
  }
  if (batched_stage_divides<4>(p.n)) {
    return launch_batched_k<BITS, GROUP_SIZE, T, WIDE, 4, Weight_t>(p);
  }
  launch_batched_k<BITS, GROUP_SIZE, T, WIDE, 2, Weight_t>(p);
}

template <int BITS, int GROUP_SIZE, int BATCH_TILE, class Weight_t>
void launch_batched_rows(const Problem &p) {
  if constexpr (BATCH_TILE == 8) {
    launch_batched_small<BITS, GROUP_SIZE, Weight_t>(p);
  } else {
    // Eight warps sharing one activation stage pays off on the 32/64-row tiles of a
    // tall matrix; on the 16-row tile it measured a wash (0.98-1.01x) and the four-warp
    // grouping is the one whose reduction split above was tuned.
    if constexpr (BATCH_TILE >= 32) {
      if (p.m >= 16384) {
        return launch_batched<BITS, GROUP_SIZE, BATCH_TILE, BATCHED_WIDE_WARPS_M, Weight_t>(p);
      }
    }
    launch_batched<BITS, GROUP_SIZE, BATCH_TILE, BATCHED_WARPS_M, Weight_t>(p);
  }
}

// Exceptions to the tile/split rules below, each a configuration those rules already
// compile. They key on how many 64-row blocks the layer has relative to the SMs, and
// on the bitwidth, because a smaller batch tile re-reads the whole weight matrix once
// per extra tile: that is cheap at <= 4 bits and not at 6/8 bits. Measured on an
// 84-SM A6000 over 12 layer shapes x 5 bitwidths x batch 5-128, against the default:
//   * fewer than SMs/2 row blocks (m < ~2.7k, e.g. an unfused k/v projection) leave most
//     of the GPU idle at batch 9-64: split the reduction 8/8/4 ways on the 8/16/32-row
//     tile, 1.44x geomean, every point faster.
//   * SMs/2 to SMs row blocks (m ~2.7-5.4k) at batch 17-32 and <= 4 bits: the 16-row
//     tile with a 4-way split beats the 32-row tile unsplit, 1.11x (1.02x worst). At 6/8
//     bits the second weight read costs more than it wins, so they keep the default.
//   * batch >= 48 at <= 4 bits on m 8192-16383 (and at batch >= 128 on the SMs/2..SMs
//     band): eight warps per activation stage halve its L2->smem restaging, 1.08x.
//   * batch 5-8 where four-warp 8-row blocks leave 1-1.5 blocks per SM (m ~5.4-8k, e.g.
//     a fused 6144-row qkv projection): two-warp blocks even out the tail, 1.10x.
template <int BITS, int GROUP_SIZE, class Weight_t>
bool launch_batched_exception(const Problem &p) {
  const u32 sms = device_sm_count();
  const u32 row_blocks = updiv(p.m, 16 * BATCHED_WARPS_M);
  const u32 batch_size = p.batch_size;
  if (2 * row_blocks < sms && batch_size >= 9 && batch_size <= 64) {
    if (batch_size <= 16 && batched_stage_divides<8>(p.n)) {
      launch_batched_k<BITS, GROUP_SIZE, 8, BATCHED_NARROW_WARPS_M, 8, Weight_t>(p);
      return true;
    }
    if (batch_size > 16 && batch_size <= 32 && batched_stage_divides<8>(p.n)) {
      launch_batched_k<BITS, GROUP_SIZE, 16, BATCHED_WARPS_M, 8, Weight_t>(p);
      return true;
    }
    if (batch_size > 32 && batched_stage_divides<4>(p.n)) {
      launch_batched_k<BITS, GROUP_SIZE, 32, BATCHED_WARPS_M, 4, Weight_t>(p);
      return true;
    }
    return false;
  }
  const bool half_filled = 2 * row_blocks >= sms && row_blocks < sms;
  if constexpr (BITS <= 4) {
    if (half_filled && batch_size >= 17 && batch_size <= 32 && batched_stage_divides<4>(p.n)) {
      launch_batched_k<BITS, GROUP_SIZE, 16, BATCHED_WARPS_M, 4, Weight_t>(p);
      return true;
    }
    if ((batch_size >= 48 && p.m >= 8192 && p.m < 16384) || (batch_size >= 128 && half_filled)) {
      launch_batched_k<BITS, GROUP_SIZE, 32, BATCHED_WIDE_WARPS_M, 2, Weight_t>(p);
      return true;
    }
  }
  if (batch_size >= 5 && batch_size <= 8 && row_blocks >= sms && 2 * row_blocks < 3 * sms &&
      batched_stage_divides<4>(p.n)) {
    launch_batched_k<BITS, GROUP_SIZE, 8, BATCHED_NARROW_WARPS_M, 4, Weight_t>(p);
    return true;
  }
  return false;
}

template <int BITS, int GROUP_SIZE, class Weight_t>
void launch_batched_tile(const Problem &p) {
  if (launch_batched_exception<BITS, GROUP_SIZE, Weight_t>(p)) {
    return;
  }
  // Batch <= 8 fits one MMA n-tile, so the 8-row tile does half the MMAs, stages half
  // the activations and holds half the accumulators of the 16-row tile for the same
  // weight traffic: 1.03-1.32x at batch 4-8 on an A6000 (most at 2-3 bits, least at
  // 8), provided the warps are grouped as launch_batched_small does -- with one warp
  // per block, its original grouping, it lost to the 16-row tile everywhere.
  int tile = p.batch_size <= 8 ? 8 : p.batch_size <= 16 ? 16 : p.batch_size <= 32 ? 32 : 64;
  // Above that the kernel re-reads the whole weight matrix once per grid.y, so a
  // smaller tile only pays off when grid.x = updiv(m, 16 * WARPS_M) cannot fill the
  // GPU on its own. Measured on an 84-SM A6000: halving the tile is worth 1.09-1.22x
  // when m < 8192 and the batch is >= 32, and a loss everywhere else -- 256+ blocks
  // cost more in repeated weight traffic than they recover in occupancy.
  if (p.m < 8192 && p.batch_size >= 32) {
    tile /= 2;
  }
  switch (tile) {
    case 8:
      launch_batched_rows<BITS, GROUP_SIZE, 8, Weight_t>(p);
      break;
    case 16:
      launch_batched_rows<BITS, GROUP_SIZE, 16, Weight_t>(p);
      break;
    case 32:
      launch_batched_rows<BITS, GROUP_SIZE, 32, Weight_t>(p);
      break;
    default:
      launch_batched_rows<BITS, GROUP_SIZE, 64, Weight_t>(p);
      break;
  }
}

// Overrides retain reproducible A/B benchmarks of direct-load MMA against the
// staged 8-row tile at batches 1-4, including on other GPUs than the A6000.
enum class SmallBatchKernel { Auto, Direct, Tensorcore };

SmallBatchKernel small_batch_kernel() {
  static const auto backend = [] {
    const char *value = std::getenv("MATGPTQ_SMALL_BATCH_KERNEL");
    if (value == nullptr || std::strcmp(value, "auto") == 0) return SmallBatchKernel::Auto;
    if (std::strcmp(value, "direct") == 0) return SmallBatchKernel::Direct;
    if (std::strcmp(value, "tensorcore") == 0) return SmallBatchKernel::Tensorcore;
    throw std::invalid_argument("MATGPTQ_SMALL_BATCH_KERNEL must be auto, direct, or tensorcore");
  }();
  return backend;
}

template <int BITS, int GROUP_SIZE, int BATCH, class Weight_t>
void launch_small_direct(const Problem &p) {
  using Scalar_t = typename Weight_t::Scalar_t;
  using Group_t = typename Weight_t::Group_t;
  auto launch = [&]<int WARPS_K>() {
    gptq_matryoshka_direct<BITS, GROUP_SIZE, BATCH, WARPS_K, Weight_t>
        <<<p.m / 16, 32 * WARPS_K, 0, p.stream>>>(
            p.m, p.n, p.weights, reinterpret_cast<const Scalar_t *>(p.scales),
            reinterpret_cast<const Scalar_t *>(p.zeros),
            reinterpret_cast<const Group_t *>(p.input), reinterpret_cast<Scalar_t *>(p.output), p.code_zero);
  };
  const u32 m = p.m, n = p.n;
  // A narrow matrix has at most one block per SM; use more warps to shorten its
  // serial reduction. Short reductions need fewer warps, including partial tiles.
  if (n <= 128) launch.template operator()<2>();
  else if (n <= 256) launch.template operator()<4>();
  else if (n <= 512) launch.template operator()<8>();
  else {
    // Direct MMA has no activation-stage barriers. More K warps shorten the
    // dependency chain on narrow layers; wide layers need fewer warps per CTA
    // to avoid extra occupancy waves. Long reductions favor eight over sixteen.
    if (n > 1024 && m <= 16 * device_sm_count()) launch.template operator()<32>();
    else if (m <= 32 * device_sm_count()) launch.template operator()<16>();
    else if (m <= 64 * device_sm_count()) {
      if constexpr (BITS <= 3 && BATCH <= 2) {
        if (n <= 8192) launch.template operator()<16>();
        else launch.template operator()<8>();
      } else launch.template operator()<8>();
    } else {
      // Fine-group, high-bitwidth weights raise the live register count. On
      // tall layers two-warp blocks avoid the tail-wave penalty of four.
      if constexpr (GROUP_SIZE == 32 && BITS >= 6) {
        if (m >= 128 * device_sm_count()) launch.template operator()<2>();
        else launch.template operator()<4>();
      } else launch.template operator()<4>();
    }
  }
}

template <int BITS, int GROUP_SIZE, class Weight_t>
void launch_small_direct_batch(const Problem &p) {
  switch (p.batch_size) {
    case 1: launch_small_direct<BITS, GROUP_SIZE, 1, Weight_t>(p); break;
    case 2: launch_small_direct<BITS, GROUP_SIZE, 2, Weight_t>(p); break;
    case 3: launch_small_direct<BITS, GROUP_SIZE, 3, Weight_t>(p); break;
    case 4: launch_small_direct<BITS, GROUP_SIZE, 4, Weight_t>(p); break;
  }
}

// Direct-load MMA serves batches 1-4 everywhere except where the staged 8-row tile
// measured faster: long reductions on tall layers at batches 3/4.
template <int BITS, int GROUP_SIZE, class Weight_t>
bool prefer_direct_mma(const Problem &p) {
  // At high bitwidths, whole-row scaling makes the staged MMA kernel competitive
  // on long reductions. Keep it at batches 3/4 where direct loads showed no win.
  if constexpr (GROUP_SIZE == -1 && BITS >= 6) {
    if (p.batch_size >= 3 && p.m > 32 * device_sm_count() && p.n > 8192) return false;
  }
  // FP16's 4-bit decoder has a different register/occupancy crossover from
  // BF16 on long reductions; retain staged MMA at batches 3/4 there.
  if constexpr (std::is_same_v<typename Weight_t::Scalar_t, half> && BITS == 4 && GROUP_SIZE == 128) {
    if (p.batch_size >= 3 && p.m > 32 * device_sm_count() && p.n > 8192) return false;
  }
  return true;
}

template <int BITS, class Weight_t, class Launch>
void dispatch_group_size(int group_size, Launch &launch) {
  if (group_size == -1) {
    launch.template operator()<BITS, -1, Weight_t>();
  } else if (group_size == 32) {
    launch.template operator()<BITS, 32, Weight_t>();
  } else {
    launch.template operator()<BITS, 128, Weight_t>();
  }
}

template <class Weight_t, class Launch>
void dispatch_kernel(int bitwidth, int group_size, Launch &launch) {
  switch (bitwidth) {
  case 2:
    dispatch_group_size<2, Weight_t>(group_size, launch);
    break;
  case 3:
    dispatch_group_size<3, Weight_t>(group_size, launch);
    break;
  case 4:
    dispatch_group_size<4, Weight_t>(group_size, launch);
    break;
  case 6:
    dispatch_group_size<6, Weight_t>(group_size, launch);
    break;
  default:
    dispatch_group_size<8, Weight_t>(group_size, launch);
  }
}

int matmul_matgptq_host(
    int64_t bitwidth,
    int64_t group_size,
    int64_t m,
    int64_t n,
    int64_t k,
    const void *matgptq_weights,
    const void *matgptq_scales,
    const void *matgptq_zeros,
    const void *input,
    void *output,
    cudaStream_t stream,
    Features features) {
  // An empty batch has nothing to compute, and a grid with no blocks is an invalid launch.
  if (k == 0) {
    return 0;
  }
  const auto *packed = reinterpret_cast<const u32 *>(matgptq_weights);
  const int64_t offset = (m * n) / 32;
  // slice_code_zero() is in slice-code units; the kernels decode in slice_unit() steps
  // (a power-of-two rescale, so the value stays exact in fp16 and bf16).
  const float code_zero = slice_code_zero(static_cast<int>(bitwidth)) *
                          static_cast<float>(1 << (8 - bitwidth)) / (bitwidth <= 4 ? 16.0f : 1.0f);
  const Problem problem{
      static_cast<u32>(m),
      static_cast<u32>(n),
      static_cast<u32>(k),
      PackedWeights{
          packed,
          packed + offset,
          packed + 2 * offset,
          packed + 3 * offset,
          packed + 4 * offset,
          packed + 5 * offset,
          packed + 6 * offset,
          packed + 7 * offset,
      },
      matgptq_scales,
      matgptq_zeros,
      input,
      output,
      code_zero,
      stream,
  };

  const auto small_backend = small_batch_kernel();
  auto launch = [&]<int BITS, int GROUP_SIZE, class Weight_t>() {
    const bool use_direct = problem.batch_size <= 4 &&
        small_backend != SmallBatchKernel::Tensorcore &&
        (small_backend == SmallBatchKernel::Direct || prefer_direct_mma<BITS, GROUP_SIZE, Weight_t>(problem));
    if (use_direct) {
      launch_small_direct_batch<BITS, GROUP_SIZE, Weight_t>(problem);
    } else {
      launch_batched_tile<BITS, GROUP_SIZE, Weight_t>(problem);
    }
  };

  if (features.flags.is_bf16) {
    if (matgptq_zeros != nullptr) {
      dispatch_kernel<WithZeros<Bfloat16Weight>>(bitwidth, group_size, launch);
    } else {
      dispatch_kernel<Bfloat16Weight>(bitwidth, group_size, launch);
    }
  } else if (matgptq_zeros != nullptr) {
    dispatch_kernel<WithZeros<Float16Weight>>(bitwidth, group_size, launch);
  } else {
    dispatch_kernel<Float16Weight>(bitwidth, group_size, launch);
  }

  if (!features.flags.is_async) {
    CHECK_CUDA(cudaDeviceSynchronize());
  }

  return 0;
}
}
