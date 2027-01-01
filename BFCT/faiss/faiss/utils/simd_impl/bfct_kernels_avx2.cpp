/*
 * Copyright (c) 2026 The BFCT Authors.
 *
 * This source code is licensed under the MIT license found in the
 * LICENSE file in the root directory of this source tree.
 */

#include <faiss/utils/simd_impl/bfct_kernels.h>

#include <immintrin.h>

namespace faiss {
namespace detail {

template <>
void bfct_sq8_encode<SIMDLevel::AVX2>(const float* x, uint8_t* out, const float* min, const float* inv, size_t d) {
    size_t j = 0;
    for (; j + 8 <= d; j += 8) {
        __m256 z = _mm256_mul_ps(_mm256_sub_ps(_mm256_loadu_ps(x + j), _mm256_loadu_ps(min + j)), _mm256_loadu_ps(inv + j));
        z = _mm256_blendv_ps(z, _mm256_setzero_ps(), _mm256_cmp_ps(_mm256_loadu_ps(inv + j), _mm256_setzero_ps(), _CMP_EQ_OQ));
        z = _mm256_max_ps(_mm256_setzero_ps(), _mm256_min_ps(z, _mm256_set1_ps(255)));
        const __m256i rounded = _mm256_cvttps_epi32(_mm256_round_ps(z, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC));
        const __m128i words = _mm_packus_epi32(_mm256_castsi256_si128(rounded), _mm256_extracti128_si256(rounded, 1));
        const __m128i bytes = _mm_packus_epi16(words, words);
        _mm_storel_epi64(reinterpret_cast<__m128i*>(out + j), bytes);
    }
    bfct_sq8_encode<SIMDLevel::NONE>(x + j, out + j, min + j, inv + j, d - j);
}

template <>
float bfct_sq8_L2sqr<SIMDLevel::AVX2>(const float* q, const uint8_t* codes, const float* scale, size_t d) {
    __m256 sum = _mm256_setzero_ps();
    size_t j = 0;
    for (; j + 8 <= d; j += 8) {
        const __m256 decoded = _mm256_mul_ps(
                _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(codes + j)))),
                _mm256_loadu_ps(scale + j));
        const __m256 z = _mm256_sub_ps(_mm256_loadu_ps(q + j), decoded);
        sum = _mm256_add_ps(sum, _mm256_mul_ps(z, z));
    }
    __m128 halves = _mm_add_ps(_mm256_castps256_ps128(sum), _mm256_extractf128_ps(sum, 1));
    halves = _mm_hadd_ps(halves, halves);
    halves = _mm_hadd_ps(halves, halves);
    float result = _mm_cvtss_f32(halves);
    for (; j < d; ++j) {
        const float z = q[j] - codes[j] * scale[j];
        result += z * z;
    }
    return result;
}

// Sum of the eight lanes of `v`.
static inline float reduce_add_ps(__m256 v) {
    __m128 halves = _mm_add_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps(v, 1));
    halves = _mm_hadd_ps(halves, halves);
    halves = _mm_hadd_ps(halves, halves);
    return _mm_cvtss_f32(halves);
}

// The inner-product kernels keep four accumulators: a single running sum caps
// the loop at one vector per FMA latency (about 4 cycles). That limit shows when
// the rows are in the L1 cache, and with AVX2 in the L2 cache too; further out,
// the memory is slower than either. The sums are added at the end.
template <>
float bfct_inner_product<SIMDLevel::AVX2>(const float* a, const float* b, size_t d) {
    __m256 s0 = _mm256_setzero_ps();
    __m256 s1 = _mm256_setzero_ps();
    __m256 s2 = _mm256_setzero_ps();
    __m256 s3 = _mm256_setzero_ps();
    size_t j = 0;
    for (; j + 32 <= d; j += 32) {
        s0 = _mm256_fmadd_ps(_mm256_loadu_ps(a + j), _mm256_loadu_ps(b + j), s0);
        s1 = _mm256_fmadd_ps(_mm256_loadu_ps(a + j + 8), _mm256_loadu_ps(b + j + 8), s1);
        s2 = _mm256_fmadd_ps(_mm256_loadu_ps(a + j + 16), _mm256_loadu_ps(b + j + 16), s2);
        s3 = _mm256_fmadd_ps(_mm256_loadu_ps(a + j + 24), _mm256_loadu_ps(b + j + 24), s3);
    }
    for (; j + 8 <= d; j += 8) {
        s0 = _mm256_fmadd_ps(_mm256_loadu_ps(a + j), _mm256_loadu_ps(b + j), s0);
    }
    float result = reduce_add_ps(_mm256_add_ps(_mm256_add_ps(s0, s1), _mm256_add_ps(s2, s3)));
    for (; j < d; ++j) {
        result += a[j] * b[j];
    }
    return result;
}

// The same four accumulators, with the square of the difference as one FMA
// (faiss's fvec_L2sqr has one running sum, and GCC's generic tuning emits it as
// a multiply and an add).
template <>
float bfct_L2sqr<SIMDLevel::AVX2>(const float* a, const float* b, size_t d) {
    __m256 s0 = _mm256_setzero_ps();
    __m256 s1 = _mm256_setzero_ps();
    __m256 s2 = _mm256_setzero_ps();
    __m256 s3 = _mm256_setzero_ps();
    size_t j = 0;
    for (; j + 32 <= d; j += 32) {
        const __m256 z0 = _mm256_sub_ps(_mm256_loadu_ps(a + j), _mm256_loadu_ps(b + j));
        const __m256 z1 = _mm256_sub_ps(_mm256_loadu_ps(a + j + 8), _mm256_loadu_ps(b + j + 8));
        const __m256 z2 = _mm256_sub_ps(_mm256_loadu_ps(a + j + 16), _mm256_loadu_ps(b + j + 16));
        const __m256 z3 = _mm256_sub_ps(_mm256_loadu_ps(a + j + 24), _mm256_loadu_ps(b + j + 24));
        s0 = _mm256_fmadd_ps(z0, z0, s0);
        s1 = _mm256_fmadd_ps(z1, z1, s1);
        s2 = _mm256_fmadd_ps(z2, z2, s2);
        s3 = _mm256_fmadd_ps(z3, z3, s3);
    }
    for (; j + 8 <= d; j += 8) {
        const __m256 z = _mm256_sub_ps(_mm256_loadu_ps(a + j), _mm256_loadu_ps(b + j));
        s0 = _mm256_fmadd_ps(z, z, s0);
    }
    float result = reduce_add_ps(_mm256_add_ps(_mm256_add_ps(s0, s1), _mm256_add_ps(s2, s3)));
    for (; j < d; ++j) {
        const float z = a[j] - b[j];
        result += z * z;
    }
    return result;
}

// 8 codes widened to float32.
static inline __m256 sq8_codes_as_float(const uint8_t* codes) {
    return _mm256_cvtepi32_ps(_mm256_cvtepu8_epi32(_mm_loadl_epi64(reinterpret_cast<const __m128i*>(codes))));
}

template <>
float bfct_sq8_weighted_sum<SIMDLevel::AVX2>(const float* w, const uint8_t* codes, size_t d) {
    __m256 s0 = _mm256_setzero_ps();
    __m256 s1 = _mm256_setzero_ps();
    __m256 s2 = _mm256_setzero_ps();
    __m256 s3 = _mm256_setzero_ps();
    size_t j = 0;
    for (; j + 32 <= d; j += 32) {
        s0 = _mm256_fmadd_ps(sq8_codes_as_float(codes + j), _mm256_loadu_ps(w + j), s0);
        s1 = _mm256_fmadd_ps(sq8_codes_as_float(codes + j + 8), _mm256_loadu_ps(w + j + 8), s1);
        s2 = _mm256_fmadd_ps(sq8_codes_as_float(codes + j + 16), _mm256_loadu_ps(w + j + 16), s2);
        s3 = _mm256_fmadd_ps(sq8_codes_as_float(codes + j + 24), _mm256_loadu_ps(w + j + 24), s3);
    }
    for (; j + 8 <= d; j += 8) {
        s0 = _mm256_fmadd_ps(sq8_codes_as_float(codes + j), _mm256_loadu_ps(w + j), s0);
    }
    float result = reduce_add_ps(_mm256_add_ps(_mm256_add_ps(s0, s1), _mm256_add_ps(s2, s3)));
    for (; j < d; ++j) {
        result += w[j] * static_cast<float>(codes[j]);
    }
    return result;
}

// 8 words per iteration (two 256-bit lanes folded before one test), then
// 4 words, then a scalar tail. Pruned nodes read the whole slice, so the
// unrolled body is the common path for wide slices.

template <>
bool bfct_bitmap_intersects<SIMDLevel::AVX2>(
        const uint64_t* a,
        const uint64_t* b,
        size_t n) {
    size_t w = 0;
    for (; w + 8 <= n; w += 8) {
        const __m256i x0 = _mm256_loadu_si256((const __m256i*)(a + w));
        const __m256i y0 = _mm256_loadu_si256((const __m256i*)(b + w));
        const __m256i x1 = _mm256_loadu_si256((const __m256i*)(a + w + 4));
        const __m256i y1 = _mm256_loadu_si256((const __m256i*)(b + w + 4));
        const __m256i hit = _mm256_or_si256(
                _mm256_and_si256(x0, y0), _mm256_and_si256(x1, y1));
        if (!_mm256_testz_si256(hit, hit)) {
            return true;
        }
    }
    if (w + 4 <= n) {
        const __m256i x = _mm256_loadu_si256((const __m256i*)(a + w));
        const __m256i y = _mm256_loadu_si256((const __m256i*)(b + w));
        if (!_mm256_testz_si256(x, y)) {
            return true;
        }
        w += 4;
    }
    for (; w < n; ++w) {
        if ((a[w] & b[w]) != 0) {
            return true;
        }
    }
    return false;
}

template <>
bool bfct_bitmap_covers<SIMDLevel::AVX2>(
        const uint64_t* have,
        const uint64_t* need,
        size_t n) {
    size_t w = 0;
    for (; w + 8 <= n; w += 8) {
        const __m256i h0 = _mm256_loadu_si256((const __m256i*)(have + w));
        const __m256i r0 = _mm256_loadu_si256((const __m256i*)(need + w));
        const __m256i h1 = _mm256_loadu_si256((const __m256i*)(have + w + 4));
        const __m256i r1 = _mm256_loadu_si256((const __m256i*)(need + w + 4));
        // andnot(h, r) = ~h & r: required bits the node lacks.
        const __m256i missing = _mm256_or_si256(
                _mm256_andnot_si256(h0, r0), _mm256_andnot_si256(h1, r1));
        if (!_mm256_testz_si256(missing, missing)) {
            return false;
        }
    }
    if (w + 4 <= n) {
        const __m256i h = _mm256_loadu_si256((const __m256i*)(have + w));
        const __m256i r = _mm256_loadu_si256((const __m256i*)(need + w));
        // testc(h, r) == 1 iff (~h & r) == 0.
        if (!_mm256_testc_si256(h, r)) {
            return false;
        }
        w += 4;
    }
    for (; w < n; ++w) {
        if ((~have[w] & need[w]) != 0) {
            return false;
        }
    }
    return true;
}


// --- Leaf mask kernels ---
//
// Rows are processed in 64-row blocks, one output word each. Inside a block,
// every vector covers 8 floats (range), 4 label words (any / all) or 32 bytes
// (tombstones); the rows left over at the end of the column go through the
// scalar loop, so nothing is read past row n.

// As the int32 kernel below: one range has a loop of its own, and otherwise
// the bounds of up to kHoistedRanges ranges are broadcast once per call
// rather than once per 8 rows. Ordered compares: the same result as the
// scalar `>=` / `<=`.
template <>
void bfct_leaf_range_mask<SIMDLevel::AVX2>(
        const float* col,
        size_t n,
        const float* ranges,
        size_t nranges,
        uint64_t* out) {
    if (nranges == 1) {
        const float lo_s = ranges[0];
        const float hi_s = ranges[1];
        const __m256 lo0 = _mm256_set1_ps(lo_s);
        const __m256 hi0 = _mm256_set1_ps(hi_s);
        for (size_t base = 0; base < n; base += 64) {
            const size_t rows = n - base < 64 ? n - base : 64;
            uint64_t word = 0;
            size_t c = 0;
            for (; c + 8 <= rows; c += 8) {
                const __m256 v = _mm256_loadu_ps(col + base + c);
                const __m256 hit = _mm256_and_ps(_mm256_cmp_ps(v, lo0, _CMP_GE_OQ), _mm256_cmp_ps(v, hi0, _CMP_LE_OQ));
                word |= static_cast<uint64_t>(_mm256_movemask_ps(hit)) << c;
            }
            for (; c < rows; ++c) {
                const float v = col[base + c];
                if (v >= lo_s && v <= hi_s) {
                    word |= uint64_t(1) << c;
                }
            }
            out[base / 64] = word;
        }
        return;
    }
    constexpr size_t kHoistedRanges = 8;
    __m256 lo[kHoistedRanges];
    __m256 hi[kHoistedRanges];
    const size_t hoisted = nranges < kHoistedRanges ? nranges : kHoistedRanges;
    for (size_t r = 0; r < hoisted; ++r) {
        lo[r] = _mm256_set1_ps(ranges[2 * r]);
        hi[r] = _mm256_set1_ps(ranges[2 * r + 1]);
    }
    for (size_t base = 0; base < n; base += 64) {
        const size_t rows = n - base < 64 ? n - base : 64;
        uint64_t word = 0;
        size_t c = 0;
        for (; c + 8 <= rows; c += 8) {
            const __m256 v = _mm256_loadu_ps(col + base + c);
            __m256 hit = _mm256_setzero_ps();
            for (size_t r = 0; r < hoisted; ++r) {
                hit = _mm256_or_ps(
                        hit, _mm256_and_ps(_mm256_cmp_ps(v, lo[r], _CMP_GE_OQ), _mm256_cmp_ps(v, hi[r], _CMP_LE_OQ)));
            }
            for (size_t r = hoisted; r < nranges; ++r) {
                const __m256 lo_r = _mm256_set1_ps(ranges[2 * r]);
                const __m256 hi_r = _mm256_set1_ps(ranges[2 * r + 1]);
                hit = _mm256_or_ps(
                        hit, _mm256_and_ps(_mm256_cmp_ps(v, lo_r, _CMP_GE_OQ), _mm256_cmp_ps(v, hi_r, _CMP_LE_OQ)));
            }
            word |= static_cast<uint64_t>(_mm256_movemask_ps(hit)) << c;
        }
        for (; c < rows; ++c) {
            const float v = col[base + c];
            for (size_t r = 0; r < nranges; ++r) {
                if (v >= ranges[2 * r] && v <= ranges[2 * r + 1]) {
                    word |= uint64_t(1) << c;
                    break;
                }
            }
        }
        out[base / 64] = word;
    }
}

// 8 rows per compare. AVX2 has no unsigned compare, so uint32(v - lo) <=
// width is min_epu32(v - lo, width) == v - lo. As in the AVX-512 kernel, one
// range has a loop of its own, and otherwise the bounds and widths of up to
// kHoistedRanges ranges are broadcast once per call.
template <>
void bfct_leaf_int32_range_mask<SIMDLevel::AVX2>(
        const int32_t* col,
        size_t n,
        const int32_t* ranges,
        size_t nranges,
        uint64_t* out) {
    if (nranges == 1) {
        // The common single interval: no loop over the ranges at all.
        const __m256i lo0 = _mm256_set1_epi32(ranges[0]);
        const uint32_t width_s = static_cast<uint32_t>(ranges[1]) - static_cast<uint32_t>(ranges[0]);
        const __m256i width0 = _mm256_set1_epi32(static_cast<int>(width_s));
        for (size_t base = 0; base < n; base += 64) {
            const size_t rows = n - base < 64 ? n - base : 64;
            uint64_t word = 0;
            size_t c = 0;
            for (; c + 8 <= rows; c += 8) {
                const __m256i v = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(col + base + c));
                const __m256i diff = _mm256_sub_epi32(v, lo0);
                const __m256i hit = _mm256_cmpeq_epi32(_mm256_min_epu32(diff, width0), diff);
                word |= static_cast<uint64_t>(_mm256_movemask_ps(_mm256_castsi256_ps(hit))) << c;
            }
            for (; c < rows; ++c) {
                if (static_cast<uint32_t>(col[base + c]) - static_cast<uint32_t>(ranges[0]) <= width_s) {
                    word |= uint64_t(1) << c;
                }
            }
            out[base / 64] = word;
        }
        return;
    }
    constexpr size_t kHoistedRanges = 8;
    __m256i lo[kHoistedRanges];
    __m256i width[kHoistedRanges];
    const size_t hoisted = nranges < kHoistedRanges ? nranges : kHoistedRanges;
    for (size_t r = 0; r < hoisted; ++r) {
        lo[r] = _mm256_set1_epi32(ranges[2 * r]);
        width[r] = _mm256_set1_epi32(static_cast<int>(
                static_cast<uint32_t>(ranges[2 * r + 1]) - static_cast<uint32_t>(ranges[2 * r])));
    }
    for (size_t base = 0; base < n; base += 64) {
        const size_t rows = n - base < 64 ? n - base : 64;
        uint64_t word = 0;
        size_t c = 0;
        for (; c + 8 <= rows; c += 8) {
            const __m256i v = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(col + base + c));
            __m256i hit = _mm256_setzero_si256();
            for (size_t r = 0; r < hoisted; ++r) {
                const __m256i diff = _mm256_sub_epi32(v, lo[r]);
                hit = _mm256_or_si256(hit, _mm256_cmpeq_epi32(_mm256_min_epu32(diff, width[r]), diff));
            }
            for (size_t r = hoisted; r < nranges; ++r) {
                const __m256i lo_r = _mm256_set1_epi32(ranges[2 * r]);
                const __m256i width_r = _mm256_set1_epi32(static_cast<int>(
                        static_cast<uint32_t>(ranges[2 * r + 1]) -
                        static_cast<uint32_t>(ranges[2 * r])));
                const __m256i diff = _mm256_sub_epi32(v, lo_r);
                hit = _mm256_or_si256(hit, _mm256_cmpeq_epi32(_mm256_min_epu32(diff, width_r), diff));
            }
            word |= static_cast<uint64_t>(_mm256_movemask_ps(_mm256_castsi256_ps(hit))) << c;
        }
        for (; c < rows; ++c) {
            const uint32_t v = static_cast<uint32_t>(col[base + c]);
            for (size_t r = 0; r < nranges; ++r) {
                const uint32_t lo_s = static_cast<uint32_t>(ranges[2 * r]);
                if (v - lo_s <= static_cast<uint32_t>(ranges[2 * r + 1]) - lo_s) {
                    word |= uint64_t(1) << c;
                    break;
                }
            }
        }
        out[base / 64] = word;
    }
}

template <>
void bfct_leaf_any_mask<SIMDLevel::AVX2>(
        const uint64_t* cols,
        size_t stride,
        size_t words,
        const uint64_t* need,
        size_t n,
        uint64_t* out) {
    const __m256i zero = _mm256_setzero_si256();
    for (size_t base = 0; base < n; base += 64) {
        const size_t rows = n - base < 64 ? n - base : 64;
        uint64_t word = 0;
        size_t c = 0;
        for (; c + 4 <= rows; c += 4) {
            __m256i any = zero;
            for (size_t w = 0; w < words; ++w) {
                const __m256i v = _mm256_loadu_si256(
                        (const __m256i*)(cols + w * stride + base + c));
                const __m256i req = _mm256_set1_epi64x(static_cast<long long>(need[w]));
                any = _mm256_or_si256(any, _mm256_and_si256(v, req));
            }
            // A lane passes iff it has some required label, i.e. is non-zero.
            const int empty = _mm256_movemask_pd(
                    _mm256_castsi256_pd(_mm256_cmpeq_epi64(any, zero)));
            word |= static_cast<uint64_t>(~empty & 0xF) << c;
        }
        for (; c < rows; ++c) {
            for (size_t w = 0; w < words; ++w) {
                if ((cols[w * stride + base + c] & need[w]) != 0) {
                    word |= uint64_t(1) << c;
                    break;
                }
            }
        }
        out[base / 64] = word;
    }
}

template <>
void bfct_leaf_all_mask<SIMDLevel::AVX2>(
        const uint64_t* cols,
        size_t stride,
        size_t words,
        const uint64_t* need,
        size_t n,
        uint64_t* out) {
    const __m256i zero = _mm256_setzero_si256();
    for (size_t base = 0; base < n; base += 64) {
        const size_t rows = n - base < 64 ? n - base : 64;
        uint64_t word = 0;
        size_t c = 0;
        for (; c + 4 <= rows; c += 4) {
            __m256i missing = zero;
            for (size_t w = 0; w < words; ++w) {
                const __m256i v = _mm256_loadu_si256(
                        (const __m256i*)(cols + w * stride + base + c));
                const __m256i req = _mm256_set1_epi64x(static_cast<long long>(need[w]));
                // andnot(v, req) = ~v & req: required labels the row lacks.
                missing = _mm256_or_si256(missing, _mm256_andnot_si256(v, req));
            }
            const int ok = _mm256_movemask_pd(
                    _mm256_castsi256_pd(_mm256_cmpeq_epi64(missing, zero)));
            word |= static_cast<uint64_t>(ok) << c;
        }
        for (; c < rows; ++c) {
            bool pass = true;
            for (size_t w = 0; w < words; ++w) {
                if ((~cols[w * stride + base + c] & need[w]) != 0) {
                    pass = false;
                    break;
                }
            }
            if (pass) {
                word |= uint64_t(1) << c;
            }
        }
        out[base / 64] = word;
    }
}

template <>
void bfct_leaf_zero_byte_mask<SIMDLevel::AVX2>(
        const uint8_t* bytes,
        size_t n,
        uint64_t* out) {
    const __m256i zero = _mm256_setzero_si256();
    for (size_t base = 0; base < n; base += 64) {
        const size_t rows = n - base < 64 ? n - base : 64;
        uint64_t word = 0;
        size_t c = 0;
        for (; c + 32 <= rows; c += 32) {
            const __m256i v = _mm256_loadu_si256((const __m256i*)(bytes + base + c));
            const uint32_t eq = static_cast<uint32_t>(
                    _mm256_movemask_epi8(_mm256_cmpeq_epi8(v, zero)));
            word |= static_cast<uint64_t>(eq) << c;
        }
        for (; c < rows; ++c) {
            if (bytes[base + c] == 0) {
                word |= uint64_t(1) << c;
            }
        }
        out[base / 64] = word;
    }
}

// 8 rows per compare, then a scalar tail. AVX2 has no unsigned compare:
// d <= width (unsigned) is min_epu32(d, width) == d.
template <>
bool bfct_leaf_bins_any<SIMDLevel::AVX2>(
        const uint32_t* bins,
        size_t n,
        const uint32_t* ranges,
        size_t nranges) {
    for (size_t r = 0; r < nranges; ++r) {
        const uint32_t lo_s = ranges[2 * r];
        const uint32_t width_s = ranges[2 * r + 1] - lo_s;
        const __m256i lo = _mm256_set1_epi32(static_cast<int>(lo_s));
        const __m256i width = _mm256_set1_epi32(static_cast<int>(width_s));
        size_t i = 0;
        for (; i + 8 <= n; i += 8) {
            const __m256i v = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(bins + i));
            const __m256i diff = _mm256_sub_epi32(v, lo);
            const __m256i in = _mm256_cmpeq_epi32(_mm256_min_epu32(diff, width), diff);
            if (_mm256_movemask_epi8(in) != 0) {
                return true;
            }
        }
        for (; i < n; ++i) {
            if (bins[i] - lo_s <= width_s) {
                return true;
            }
        }
    }
    return false;
}

} // namespace detail
} // namespace faiss
