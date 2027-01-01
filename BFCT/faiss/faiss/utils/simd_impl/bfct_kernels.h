/*
 * Copyright (c) 2026 The BFCT Authors.
 *
 * This source code is licensed under the MIT license found in the
 * LICENSE file in the root directory of this source tree.
 */

#pragma once

// SIMD kernels of the BFCT filters (impl/bfct/). They follow faiss's per-file
// SIMD rules ("SIMD guard rules" in faiss/docs/simd_dynamic_dispatch_migration.md):
// each level's specializations live in bfct_kernels_<level>.cpp.
//
// Node pruning (node_satisfies_dnf): each bitmap kernel scans one attribute's
// slice of a node bitmap against the matching slice of a compiled DNF term and
// stops at the first word that decides the answer. The result is a pure
// function of the input bits, so every SIMD level must return exactly the
// scalar result; only the early exit granularity differs (1 word scalar,
// 4 words AVX2, 8 words AVX-512).
//
// Leaf filter (evaluate_leaf_node): each leaf mask kernel evaluates one
// condition on one column of a leaf's column-major attribute storage (see
// BFCTLeafStorage) and writes the passing rows as a bitmask, row i at bit
// (i % 64) of out[i / 64], for ceil(n / 64) words. Bits at or past `n` are
// always zero. Again every SIMD level must produce the scalar bitmask exactly.
//
// Leaf entry test (node pruning of a leaf without a bitmap: bfct_leaf_bins_any scans a leaf's bin column for an entry whose bin lies
// in one of the condition's bin ranges, and stops at the first vector of rows
// that has one. Like the bitmap kernels, the answer is a pure function of the
// inputs and every level returns the scalar result.
//
// All kernels take raw pointers only. The SIMD translation units are compiled
// with -mavx2 / -mavx512*, and any inline library template they instantiate
// (std::min, std::vector, ...) could be emitted there as a weak symbol with
// those instructions and then picked by the linker for every caller.

#include <cstddef>
#include <cmath>
#include <cstdint>

#include <faiss/utils/simd_levels.h>
#include <faiss/utils/simd_impl/bfct_sq8.h>

namespace faiss {
namespace detail {

// Fixed-parameter encoding: clip and round to nearest even.
// Rounding is mode-independent (bfct_sq8_round_code), like the SIMD kernels.
// Every level computes (x-min)*inv in float32, which is only valid when
// BFCTSQ8Parameters::float_path_safe holds; encode() checks that first.
template <SIMDLevel Level>
inline void bfct_sq8_encode(const float* x, uint8_t* out, const float* min, const float* inv, size_t d) {
    for (size_t j = 0; j < d; ++j) {
        const float z = inv[j] == 0 ? 0 : (x[j] - min[j]) * inv[j];
        // Same operand order as the SIMD min/max: a NaN maps to 255 (as in
        // encode_scalar) instead of reaching an undefined float->int cast.
        const float upper = z < 255 ? z : 255;
        const float clipped = upper > 0 ? upper : 0;
        out[j] = bfct_sq8_round_code(clipped);
    }
}
#ifdef COMPILE_SIMD_AVX2
template <> void bfct_sq8_encode<SIMDLevel::AVX2>(const float*, uint8_t*, const float*, const float*, size_t);
#endif
#ifdef COMPILE_SIMD_AVX512
template <> void bfct_sq8_encode<SIMDLevel::AVX512>(const float*, uint8_t*, const float*, const float*, size_t);
#endif

// Squared L2 against decoded SQ8; q is centered once per query (q - min).
template <SIMDLevel Level>
inline float bfct_sq8_L2sqr(const float* q, const uint8_t* codes, const float* scale, size_t d) {
    float sum = 0;
    for (size_t j = 0; j < d; ++j) {
        const float z = q[j] - static_cast<float>(codes[j]) * scale[j];
        sum += z * z;
    }
    return sum;
}

#ifdef COMPILE_SIMD_AVX2
template <> float bfct_sq8_L2sqr<SIMDLevel::AVX2>(const float*, const uint8_t*, const float*, size_t);
#endif
#ifdef COMPILE_SIMD_AVX512
template <> float bfct_sq8_L2sqr<SIMDLevel::AVX512>(const float*, const uint8_t*, const float*, size_t);
#endif

// Inner product of two float32 rows, for the build and the updates of the
// inner-product metric (k-means assignment, sigma estimate, insertion descent),
// whose rows sit in the L1 / L2 cache. The search takes faiss's
// fvec_inner_product instead: its centroids and rows are not in the L1 cache,
// where four sums were about 2% slower than faiss's single, more unrolled one.
// The primary template keeps
// four running sums so that the compiler can vectorize it at strict
// floating-point semantics. Levels round differently, so results agree only up
// to rounding, as for fvec_L2sqr.
template <SIMDLevel Level>
inline float bfct_inner_product(const float* a, const float* b, size_t d) {
    float s[4] = {0, 0, 0, 0};
    size_t j = 0;
    for (; j + 4 <= d; j += 4) {
        for (size_t l = 0; l < 4; ++l) {
            s[l] += a[j + l] * b[j + l];
        }
    }
    float sum = s[0] + s[1] + s[2] + s[3];
    for (; j < d; ++j) {
        sum += a[j] * b[j];
    }
    return sum;
}

#ifdef COMPILE_SIMD_AVX2
template <> float bfct_inner_product<SIMDLevel::AVX2>(const float*, const float*, size_t);
#endif
#ifdef COMPILE_SIMD_AVX512
template <> float bfct_inner_product<SIMDLevel::AVX512>(const float*, const float*, size_t);
#endif

// Squared L2 distance of two float32 rows, for the k-means assignment of the
// L2 build (BFCTL2AssignIndex), whose entry and K centroids sit in the L1 / L2
// cache. faiss's fvec_L2sqr keeps one running sum, which bounds a long row by the
// add latency there. The search keeps fvec_L2sqr: the centroids and rows it
// reads are not in the L1 cache, and four sums were not faster. The primary
// template keeps four
// running sums like bfct_inner_product; levels round differently, so results
// agree only up to rounding.
template <SIMDLevel Level>
inline float bfct_L2sqr(const float* a, const float* b, size_t d) {
    float s[4] = {0, 0, 0, 0};
    size_t j = 0;
    for (; j + 4 <= d; j += 4) {
        for (size_t l = 0; l < 4; ++l) {
            const float z = a[j + l] - b[j + l];
            s[l] += z * z;
        }
    }
    float sum = s[0] + s[1] + s[2] + s[3];
    for (; j < d; ++j) {
        const float z = a[j] - b[j];
        sum += z * z;
    }
    return sum;
}

#ifdef COMPILE_SIMD_AVX2
template <> float bfct_L2sqr<SIMDLevel::AVX2>(const float*, const float*, size_t);
#endif
#ifdef COMPILE_SIMD_AVX512
template <> float bfct_L2sqr<SIMDLevel::AVX512>(const float*, const float*, size_t);
#endif

// Sum of weights[j] * codes[j]: the inner product with a decoded SQ8 row, up to
// the per-query constant q.min. The weights are q[j] * scale[j], computed once
// per query.
template <SIMDLevel Level>
inline float bfct_sq8_weighted_sum(const float* weights, const uint8_t* codes, size_t d) {
    float sum = 0;
    for (size_t j = 0; j < d; ++j) {
        sum += weights[j] * static_cast<float>(codes[j]);
    }
    return sum;
}

#ifdef COMPILE_SIMD_AVX2
template <> float bfct_sq8_weighted_sum<SIMDLevel::AVX2>(const float*, const uint8_t*, size_t);
#endif
#ifdef COMPILE_SIMD_AVX512
template <> float bfct_sq8_weighted_sum<SIMDLevel::AVX512>(const float*, const uint8_t*, size_t);
#endif

// True iff (a[w] & b[w]) != 0 for some w in [0, n).
// Numerical intervals and categorical existence conditions.
// Primary template is the scalar fallback; SIMD levels without a dedicated
// specialization (ARM_NEON, ARM_SVE, NONE, ...) use it directly.
template <SIMDLevel Level>
inline bool bfct_bitmap_intersects(
        const uint64_t* a,
        const uint64_t* b,
        size_t n) {
    for (size_t w = 0; w < n; ++w) {
        if ((a[w] & b[w]) != 0) {
            return true;
        }
    }
    return false;
}

// True iff (~have[w] & need[w]) == 0 for every w in [0, n), i.e. `have`
// holds every bit of `need`. Categorical superset conditions.
template <SIMDLevel Level>
inline bool bfct_bitmap_covers(
        const uint64_t* have,
        const uint64_t* need,
        size_t n) {
    for (size_t w = 0; w < n; ++w) {
        if ((~have[w] & need[w]) != 0) {
            return false;
        }
    }
    return true;
}

// --- Leaf mask kernels (scalar primary templates) ---

// Rows whose value lies in any of the `nranges` closed intervals
// [ranges[2r], ranges[2r + 1]]. Numerical conditions. `col` holds n floats.
template <SIMDLevel Level>
inline void bfct_leaf_range_mask(
        const float* col,
        size_t n,
        const float* ranges,
        size_t nranges,
        uint64_t* out) {
    for (size_t base = 0; base < n; base += 64) {
        const size_t rows = n - base < 64 ? n - base : 64;
        uint64_t word = 0;
        for (size_t i = 0; i < rows; ++i) {
            const float v = col[base + i];
            for (size_t r = 0; r < nranges; ++r) {
                if (v >= ranges[2 * r] && v <= ranges[2 * r + 1]) {
                    word |= uint64_t(1) << i;
                    break;
                }
            }
        }
        out[base / 64] = word;
    }
}

// Rows whose int32 value lies in any of the `nranges` closed intervals
// [ranges[2r], ranges[2r + 1]] (lo <= hi). Int32 numerical conditions. The
// unsigned difference folds both bounds into one compare, exactly over the
// whole int32 range: lo <= v <= hi iff uint32(v - lo) <= uint32(hi - lo).
template <SIMDLevel Level>
inline void bfct_leaf_int32_range_mask(
        const int32_t* col,
        size_t n,
        const int32_t* ranges,
        size_t nranges,
        uint64_t* out) {
    for (size_t base = 0; base < n; base += 64) {
        const size_t rows = n - base < 64 ? n - base : 64;
        uint64_t word = 0;
        for (size_t i = 0; i < rows; ++i) {
            const uint32_t v = static_cast<uint32_t>(col[base + i]);
            for (size_t r = 0; r < nranges; ++r) {
                const uint32_t lo = static_cast<uint32_t>(ranges[2 * r]);
                const uint32_t width = static_cast<uint32_t>(ranges[2 * r + 1]) - lo;
                if (v - lo <= width) {
                    word |= uint64_t(1) << i;
                    break;
                }
            }
        }
        out[base / 64] = word;
    }
}

// Rows with (cols[w * stride + i] & need[w]) != 0 for some w < words, i.e. the
// row holds at least one required label. Categorical existence conditions of
// a label attribute held as bit columns (BFCTLabelStorage::Bitmap;
// BFCTLeafStorage::label_column). `cols` is the first of `words` label-mask
// columns, `stride` rows apart.
template <SIMDLevel Level>
inline void bfct_leaf_any_mask(
        const uint64_t* cols,
        size_t stride,
        size_t words,
        const uint64_t* need,
        size_t n,
        uint64_t* out) {
    for (size_t base = 0; base < n; base += 64) {
        const size_t rows = n - base < 64 ? n - base : 64;
        uint64_t word = 0;
        for (size_t i = 0; i < rows; ++i) {
            for (size_t w = 0; w < words; ++w) {
                if ((cols[w * stride + base + i] & need[w]) != 0) {
                    word |= uint64_t(1) << i;
                    break;
                }
            }
        }
        out[base / 64] = word;
    }
}

// Rows with (~cols[w * stride + i] & need[w]) == 0 for every w < words, i.e.
// the row holds every required label. Categorical superset conditions of a
// label attribute held as bit columns, as bfct_leaf_any_mask.
template <SIMDLevel Level>
inline void bfct_leaf_all_mask(
        const uint64_t* cols,
        size_t stride,
        size_t words,
        const uint64_t* need,
        size_t n,
        uint64_t* out) {
    for (size_t base = 0; base < n; base += 64) {
        const size_t rows = n - base < 64 ? n - base : 64;
        uint64_t word = 0;
        for (size_t i = 0; i < rows; ++i) {
            bool pass = true;
            for (size_t w = 0; w < words; ++w) {
                if ((~cols[w * stride + base + i] & need[w]) != 0) {
                    pass = false;
                    break;
                }
            }
            if (pass) {
                word |= uint64_t(1) << i;
            }
        }
        out[base / 64] = word;
    }
}

// True iff some row i < n has ranges[2r] <= bins[i] <= ranges[2r + 1] for
// some r < nranges. A tombstone's bin is kBFCTDeadBin (0xffffffff), above
// every range. The unsigned difference folds both bounds into one compare:
// bins[i] - lo <= hi - lo.
template <SIMDLevel Level>
inline bool bfct_leaf_bins_any(
        const uint32_t* bins,
        size_t n,
        const uint32_t* ranges,
        size_t nranges) {
    for (size_t r = 0; r < nranges; ++r) {
        const uint32_t lo = ranges[2 * r];
        const uint32_t width = ranges[2 * r + 1] - lo;
        for (size_t i = 0; i < n; ++i) {
            if (bins[i] - lo <= width) {
                return true;
            }
        }
    }
    return false;
}

// Rows with bytes[i] == 0. Turns the tombstone flags into the live-row mask.
template <SIMDLevel Level>
inline void bfct_leaf_zero_byte_mask(
        const uint8_t* bytes,
        size_t n,
        uint64_t* out) {
    for (size_t base = 0; base < n; base += 64) {
        const size_t rows = n - base < 64 ? n - base : 64;
        uint64_t word = 0;
        for (size_t i = 0; i < rows; ++i) {
            if (bytes[base + i] == 0) {
                word |= uint64_t(1) << i;
            }
        }
        out[base / 64] = word;
    }
}

// COMPILE_SIMD_* is a build-system define (link-time promise that the
// specialization will be available): the build compiles
// bfct_kernels_{avx2,avx512}.cpp only when it defines the matching level.
#ifdef COMPILE_SIMD_AVX2
template <>
bool bfct_bitmap_intersects<SIMDLevel::AVX2>(
        const uint64_t* a,
        const uint64_t* b,
        size_t n);
template <>
bool bfct_bitmap_covers<SIMDLevel::AVX2>(
        const uint64_t* have,
        const uint64_t* need,
        size_t n);
template <>
void bfct_leaf_range_mask<SIMDLevel::AVX2>(
        const float* col,
        size_t n,
        const float* ranges,
        size_t nranges,
        uint64_t* out);
template <>
void bfct_leaf_int32_range_mask<SIMDLevel::AVX2>(
        const int32_t* col,
        size_t n,
        const int32_t* ranges,
        size_t nranges,
        uint64_t* out);
template <>
void bfct_leaf_any_mask<SIMDLevel::AVX2>(
        const uint64_t* cols,
        size_t stride,
        size_t words,
        const uint64_t* need,
        size_t n,
        uint64_t* out);
template <>
void bfct_leaf_all_mask<SIMDLevel::AVX2>(
        const uint64_t* cols,
        size_t stride,
        size_t words,
        const uint64_t* need,
        size_t n,
        uint64_t* out);
template <>
void bfct_leaf_zero_byte_mask<SIMDLevel::AVX2>(
        const uint8_t* bytes,
        size_t n,
        uint64_t* out);
template <>
bool bfct_leaf_bins_any<SIMDLevel::AVX2>(
        const uint32_t* bins,
        size_t n,
        const uint32_t* ranges,
        size_t nranges);
#endif

#ifdef COMPILE_SIMD_AVX512
template <>
bool bfct_bitmap_intersects<SIMDLevel::AVX512>(
        const uint64_t* a,
        const uint64_t* b,
        size_t n);
template <>
bool bfct_bitmap_covers<SIMDLevel::AVX512>(
        const uint64_t* have,
        const uint64_t* need,
        size_t n);
template <>
void bfct_leaf_range_mask<SIMDLevel::AVX512>(
        const float* col,
        size_t n,
        const float* ranges,
        size_t nranges,
        uint64_t* out);
template <>
void bfct_leaf_int32_range_mask<SIMDLevel::AVX512>(
        const int32_t* col,
        size_t n,
        const int32_t* ranges,
        size_t nranges,
        uint64_t* out);
template <>
void bfct_leaf_any_mask<SIMDLevel::AVX512>(
        const uint64_t* cols,
        size_t stride,
        size_t words,
        const uint64_t* need,
        size_t n,
        uint64_t* out);
template <>
void bfct_leaf_all_mask<SIMDLevel::AVX512>(
        const uint64_t* cols,
        size_t stride,
        size_t words,
        const uint64_t* need,
        size_t n,
        uint64_t* out);
template <>
void bfct_leaf_zero_byte_mask<SIMDLevel::AVX512>(
        const uint8_t* bytes,
        size_t n,
        uint64_t* out);
template <>
bool bfct_leaf_bins_any<SIMDLevel::AVX512>(
        const uint32_t* bins,
        size_t n,
        const uint32_t* ranges,
        size_t nranges);
#endif

} // namespace detail
} // namespace faiss
