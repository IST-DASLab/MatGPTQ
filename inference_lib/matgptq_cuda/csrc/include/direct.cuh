/*
 * Copyright (C) 2026 Max Kleinegger (mkleinegger@gmail.com). All Rights Reserved.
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

#pragma once

// Private implementation, included inside MATGPTQ_CUDA after the converters.
// Direct-load MMA for batches 1-4: each warp visits independent 64-column tiles
// and reads activations through the read-only cache, so the reduction loop has
// no shared-memory staging and no barriers. Accumulates in FP32.
template <int BITS, int GROUP_SIZE, int BATCH, int WARPS_K, class Weight_t>
__global__ __launch_bounds__(32 * WARPS_K) void gptq_matryoshka_direct(
    u32 m, u32 n, PackedWeights weights,
    const typename Weight_t::Scalar_t *__restrict__ scales,
    const typename Weight_t::Scalar_t *__restrict__ zeros,
    const typename Weight_t::Group_t *__restrict__ input,
    typename Weight_t::Scalar_t *__restrict__ output, float code_zero) {
  using Scalar_t = typename Weight_t::Scalar_t;
  using Group_t = typename Weight_t::Group_t;
  using Conv_t = Converter_t<BITS, Weight_t>;
  constexpr bool HAS_ZERO = Weight_t::has_zero;
  // Per-group zeros are always folded (see folded_zero()); so are per-row ones, which
  // moves the row scale out of the epilogue into the same hfma2.
  constexpr bool FOLD_CENTRE = HAS_ZERO || (BITS <= FOLD_CENTRE_MAX_BITS && GROUP_SIZE != -1);
  constexpr int GROUPS = GROUP_SIZE == 32 ? 2 : 1;
  static_assert(BATCH >= 1 && BATCH <= 4);
  static_assert(WARPS_K >= 2 && WARPS_K <= 32);
  static_assert((WARPS_K & (WARPS_K - 1)) == 0);
  const u32 lane = threadIdx.x % 32;
  const u32 warp = threadIdx.x / 32;
  const u32 row_tile = blockIdx.x;
  const auto sixteen = fp16_to_fp162(fp32_to_fp16<Scalar_t>(16.0f));
  const auto zero = fp16_to_fp162(fp32_to_fp16<Scalar_t>(code_zero));
  const auto negative_zero = fp16_to_fp162(fp32_to_fp16<Scalar_t>(-code_zero));
  Group_t row_scale_lo{}, row_scale_hi{}, row_negz_lo{}, row_negz_hi{};
  if constexpr (HAS_ZERO && GROUP_SIZE == -1) {
    const u32 row = row_tile * 16 + lane / 4;
    row_scale_lo = fp16_to_fp162(scales[row]);
    row_scale_hi = fp16_to_fp162(scales[row + 8]);
    row_negz_lo = folded_zero<BITS>(zeros[row], scales[row], code_zero);
    row_negz_hi = folded_zero<BITS>(zeros[row + 8], scales[row + 8], code_zero);
  }
  FragC<> mma_acc{};

  for (u32 tile = warp; tile < n / 64; tile += WARPS_K) {
    const u32 index = row_tile * (n / 2) + tile * 32 + lane;
    const u32 v0_lo = weights.v0_lower[index], v0_hi = weights.v0_higher[index];
    u32 v1 = 0, v2 = 0, v3_lo = 0, v3_hi = 0, v4_lo = 0, v4_hi = 0;
    if constexpr (BITS >= 3) v1 = weights.v1[index];
    if constexpr (BITS >= 4) v2 = weights.v2[index];
    if constexpr (BITS >= 6) {
      v3_lo = weights.v3_lower[index];
      v3_hi = weights.v3_higher[index];
    }
    if constexpr (BITS >= 8) {
      v4_lo = weights.v4_lower[index];
      v4_hi = weights.v4_higher[index];
    }
    Group_t scale_lo[GROUPS], scale_hi[GROUPS], negz_lo[GROUPS], negz_hi[GROUPS];
    if constexpr (GROUP_SIZE != -1) {
      const u32 base = row_tile * (n / GROUP_SIZE) * 16 + (tile * 64 / GROUP_SIZE) * 16 + lane / 4;
#pragma unroll
      for (int g = 0; g < GROUPS; ++g) {
        scale_lo[g] = fp16_to_fp162(scales[base + g * 16]);
        scale_hi[g] = fp16_to_fp162(scales[base + g * 16 + 8]);
        if constexpr (HAS_ZERO) {
          negz_lo[g] = folded_zero<BITS>(zeros[base + g * 16], scales[base + g * 16], code_zero);
          negz_hi[g] = folded_zero<BITS>(zeros[base + g * 16 + 8], scales[base + g * 16 + 8], code_zero);
        } else if constexpr (FOLD_CENTRE) {
          negz_lo[g] = __hmul2(negative_zero, scale_lo[g]);
          negz_hi[g] = __hmul2(negative_zero, scale_hi[g]);
        }
      }
    }
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      auto w = convert<Conv_t, BITS, Group_t, Group_t, !FOLD_CENTRE>(
          j, v0_lo, v0_hi, v1, v2, v3_lo, v3_hi, v4_lo, v4_hi, sixteen, zero);
      if constexpr (HAS_ZERO && GROUP_SIZE == -1) {
#pragma unroll
        for (int i = 0; i < 4; ++i) {
          w[i] = __hfma2(w[i], i % 2 == 0 ? row_scale_lo : row_scale_hi, i % 2 == 0 ? row_negz_lo : row_negz_hi);
        }
      } else if constexpr (GROUP_SIZE != -1) {
        constexpr int DIVISOR = GROUP_SIZE == 32 ? 2 : 4;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
          const auto s = i % 2 == 0 ? scale_lo[j / DIVISOR] : scale_hi[j / DIVISOR];
          if constexpr (FOLD_CENTRE) {
            const auto z = i % 2 == 0 ? negz_lo[j / DIVISOR] : negz_hi[j / DIVISOR];
            w[i] = __hfma2(w[i], s, z);
          } else {
            w[i] = __hmul2(w[i], s);
          }
        }
      }
      // The MMA B fragment holds two half2 values per lane: eight activation
      // rows, with the four lane groups covering k=[0,8) and k=[8,16).
      // Unused batch rows repeat the last real row and are never stored.
      const u32 batch = min(lane / 4, static_cast<u32>(BATCH - 1));
      const auto *x = input + batch * (n / 2) + tile * 32 + j * 8 + lane % 4;
      typename Weight_t::FragB activation;
      activation[0] = __ldg(x);
      activation[1] = __ldg(x + 4);
      mma(w, activation, mma_acc);
    }
  }

  // Transpose the partials so a subgroup of WARPS_K lanes reduces each
  // output in parallel. Padding limits shared-memory bank conflicts.
  __shared__ float partial[BATCH][16][WARPS_K + 1];
  const u32 col = 2 * (lane % 4);
  if (col < BATCH) {
    partial[col][lane / 4][warp] = mma_acc[0];
    partial[col][lane / 4 + 8][warp] = mma_acc[2];
  }
  if (col + 1 < BATCH) {
    partial[col + 1][lane / 4][warp] = mma_acc[1];
    partial[col + 1][lane / 4 + 8][warp] = mma_acc[3];
  }
  __syncthreads();
  const u32 split = threadIdx.x % WARPS_K;
  for (u32 index = threadIdx.x / WARPS_K; index < BATCH * 16; index += 32) {
    const u32 b = index / 16, row = index % 16;
    float sum = partial[b][row][split];
#pragma unroll
    for (int offset = WARPS_K / 2; offset > 0; offset /= 2)
      sum += __shfl_down_sync(FULL_MASK, sum, offset, WARPS_K);
    if (split == 0) {
      float scale = slice_unit<BITS>();
      if constexpr (GROUP_SIZE == -1 && !HAS_ZERO) scale *= fp16_to_float(scales[row_tile * 16 + row]);
      output[b * m + row_tile * 16 + row] = fp32_to_fp16<Scalar_t>(sum * scale);
    }
  }
}
