/*
 * Copyright (C) 2026 Elvir Crncevic (elvircrn@gmail.com). All Rights Reserved.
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
#include <iostream>
#include <stdexcept>
#include <cstdint>
#include <climits>

#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <cuda_runtime.h>

#include <cstdint>
#include <cuda.h>

#ifndef __host__
#define __host__
#endif

#ifndef __device__
#define __device__
#endif

#ifndef __forceinline__
#define __forceinline__
#endif

#define DEVICE_INLINE __forceinline__ __device__

#define CHECK_CUDA(func)                                                                                                                                                                               \
  {                                                                                                                                                                                                    \
    cudaError_t status = (func);                                                                                                                                                                       \
    if (status != cudaSuccess) {                                                                                                                                                                       \
      printf("CUDA API failed at line %d with error: %s (%d)\n", __LINE__, cudaGetErrorString(status), status);                                                                                        \
      exit(1);                                                                                                                                                                                         \
    }                                                                                                                                                                                                  \
  }

using u64 = unsigned long long;
using s32 = int;
using s64 = long long int;
using u32 = unsigned int;
using u8 = unsigned char;
using u16 = unsigned short;

union Features {
  u32 _;

  struct {
    u32 is_async : 1;
    u32 is_bf16 : 1;
    u32 stub : 30;
  } flags;
};

// Zero point the kernels subtract from a reconstructed slice code.
//
// A slice is the MSB prefix of the 8-bit master code: it drops the low d = 8 - bits
// bits. Truncation undershoots by (2^d - 1)/2 master codes, so the reconstruction is
// recentred on the truncation bin, which shifts the symmetric zero point 2^(bits - 1)
// by 0.5 - 2^-(d + 1) slice units. Every value it produces is exact in fp16 and bf16.
[[nodiscard]] __host__ __device__ constexpr float slice_code_zero(int bits) {
  const int dropped = 8 - bits;
  return static_cast<float>(1 << (bits - 1)) - 0.5f + 0.5f / static_cast<float>(1 << dropped);
}

// Instances of `Vec` are used to organize groups of >>registers<<, as needed
// for instance as inputs to tensor core operations. Consequently, all
// corresponding index accesses must be compile-time constants, which is why we
// extensively use `#pragma unroll` throughout the kernel code to guarantee
// this.
template <typename T, int n> struct Vec {
  T elems[n];

  DEVICE_INLINE T &operator[](int i) { return elems[i]; }
  DEVICE_INLINE const T operator[](int i) const { return elems[i]; }
};

namespace MATGPTQ_CUDA {
struct Float16Weight {
  static constexpr const char *name = "fp16";
  using Scalar_t = half;
  using Group_t = half2;
  using FragA = Vec<half2, 4>;
  using FragB = Vec<half2, 2>;
  static constexpr bool has_zero = false;
};

struct Bfloat16Weight {
  static constexpr const char *name = "bf16";
  using Scalar_t = nv_bfloat16;
  using Group_t = nv_bfloat162;
  using FragA = Vec<nv_bfloat162, 4>;
  using FragB = Vec<nv_bfloat162, 2>;
  static constexpr bool has_zero = false;
};

// Per-group zero points: the kernels subtract a loaded zero, stored like the scales,
// instead of the symmetric 128. A separate type, so the symmetric kernels are unchanged.
template <class Weight_t> struct WithZeros : Weight_t {
  static constexpr bool has_zero = true;
};

}