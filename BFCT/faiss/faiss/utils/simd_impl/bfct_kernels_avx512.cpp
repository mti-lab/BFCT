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
void bfct_sq8_encode<SIMDLevel::AVX512>(const float* x, uint8_t* out, const float* min, const float* inv, size_t d) {
    size_t j = 0;
    for (; j + 16 <= d; j += 16) {
        __m512 z = _mm512_mul_ps(_mm512_sub_ps(_mm512_loadu_ps(x + j), _mm512_loadu_ps(min + j)), _mm512_loadu_ps(inv + j));
        // A constant dimension stays code 0 even if subtraction overflows.
        z = _mm512_mask_mov_ps(z, _mm512_cmp_ps_mask(_mm512_loadu_ps(inv + j), _mm512_setzero_ps(), _CMP_EQ_OQ), _mm512_setzero_ps());
        z = _mm512_max_ps(_mm512_setzero_ps(), _mm512_min_ps(z, _mm512_set1_ps(255)));
        const __m512i rounded = _mm512_cvt_roundps_epi32(z, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
        _mm_storeu_si128(reinterpret_cast<__m128i*>(out + j), _mm512_cvtusepi32_epi8(rounded));
    }
    bfct_sq8_encode<SIMDLevel::NONE>(x + j, out + j, min + j, inv + j, d - j);
}

template <>
float bfct_sq8_L2sqr<SIMDLevel::AVX512>(const float* q, const uint8_t* codes, const float* scale, size_t d) {
    // Same multiply/subtract/square/reduce sequence as the AVX2 kernel.
    __m512 sum = _mm512_setzero_ps();
    size_t j = 0;
    for (; j + 16 <= d; j += 16) {
        const __m512 decoded = _mm512_mul_ps(
                _mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(codes + j)))),
                _mm512_loadu_ps(scale + j));
        const __m512 z = _mm512_sub_ps(_mm512_loadu_ps(q + j), decoded);
        sum = _mm512_add_ps(sum, _mm512_mul_ps(z, z));
    }
    float result = _mm512_reduce_add_ps(sum);
    for (; j < d; ++j) {
        const float z = q[j] - codes[j] * scale[j];
        result += z * z;
    }
    return result;
}

// The inner-product kernels keep four accumulators: a single running sum caps
// the loop at one vector per FMA latency (about 4 cycles). That limit shows when
// the rows are in the L1 cache, and with AVX2 in the L2 cache too; further out,
// the memory is slower than either. The sums are added at the end.
template <>
float bfct_inner_product<SIMDLevel::AVX512>(const float* a, const float* b, size_t d) {
    __m512 s0 = _mm512_setzero_ps();
    __m512 s1 = _mm512_setzero_ps();
    __m512 s2 = _mm512_setzero_ps();
    __m512 s3 = _mm512_setzero_ps();
    size_t j = 0;
    for (; j + 64 <= d; j += 64) {
        s0 = _mm512_fmadd_ps(_mm512_loadu_ps(a + j), _mm512_loadu_ps(b + j), s0);
        s1 = _mm512_fmadd_ps(_mm512_loadu_ps(a + j + 16), _mm512_loadu_ps(b + j + 16), s1);
        s2 = _mm512_fmadd_ps(_mm512_loadu_ps(a + j + 32), _mm512_loadu_ps(b + j + 32), s2);
        s3 = _mm512_fmadd_ps(_mm512_loadu_ps(a + j + 48), _mm512_loadu_ps(b + j + 48), s3);
    }
    for (; j + 16 <= d; j += 16) {
        s0 = _mm512_fmadd_ps(_mm512_loadu_ps(a + j), _mm512_loadu_ps(b + j), s0);
    }
    if (j < d) {
        // The masked load never touches memory past d.
        const __mmask16 tail = static_cast<__mmask16>((1u << (d - j)) - 1u);
        s1 = _mm512_fmadd_ps(_mm512_maskz_loadu_ps(tail, a + j), _mm512_maskz_loadu_ps(tail, b + j), s1);
    }
    return _mm512_reduce_add_ps(_mm512_add_ps(_mm512_add_ps(s0, s1), _mm512_add_ps(s2, s3)));
}

// The same four accumulators, with the square of the difference as one FMA
// (faiss's fvec_L2sqr has one running sum, and GCC's generic tuning emits it as
// a multiply and an add).
template <>
float bfct_L2sqr<SIMDLevel::AVX512>(const float* a, const float* b, size_t d) {
    __m512 s0 = _mm512_setzero_ps();
    __m512 s1 = _mm512_setzero_ps();
    __m512 s2 = _mm512_setzero_ps();
    __m512 s3 = _mm512_setzero_ps();
    size_t j = 0;
    for (; j + 64 <= d; j += 64) {
        const __m512 z0 = _mm512_sub_ps(_mm512_loadu_ps(a + j), _mm512_loadu_ps(b + j));
        const __m512 z1 = _mm512_sub_ps(_mm512_loadu_ps(a + j + 16), _mm512_loadu_ps(b + j + 16));
        const __m512 z2 = _mm512_sub_ps(_mm512_loadu_ps(a + j + 32), _mm512_loadu_ps(b + j + 32));
        const __m512 z3 = _mm512_sub_ps(_mm512_loadu_ps(a + j + 48), _mm512_loadu_ps(b + j + 48));
        s0 = _mm512_fmadd_ps(z0, z0, s0);
        s1 = _mm512_fmadd_ps(z1, z1, s1);
        s2 = _mm512_fmadd_ps(z2, z2, s2);
        s3 = _mm512_fmadd_ps(z3, z3, s3);
    }
    for (; j + 16 <= d; j += 16) {
        const __m512 z = _mm512_sub_ps(_mm512_loadu_ps(a + j), _mm512_loadu_ps(b + j));
        s0 = _mm512_fmadd_ps(z, z, s0);
    }
    if (j < d) {
        // The masked loads never touch memory past d; the masked-out lanes are 0 - 0.
        const __mmask16 tail = static_cast<__mmask16>((1u << (d - j)) - 1u);
        const __m512 z = _mm512_sub_ps(_mm512_maskz_loadu_ps(tail, a + j), _mm512_maskz_loadu_ps(tail, b + j));
        s1 = _mm512_fmadd_ps(z, z, s1);
    }
    return _mm512_reduce_add_ps(_mm512_add_ps(_mm512_add_ps(s0, s1), _mm512_add_ps(s2, s3)));
}

// 16 codes widened to float32.
static inline __m512 sq8_codes_as_float(const uint8_t* codes) {
    return _mm512_cvtepi32_ps(_mm512_cvtepu8_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(codes))));
}

template <>
float bfct_sq8_weighted_sum<SIMDLevel::AVX512>(const float* w, const uint8_t* codes, size_t d) {
    __m512 s0 = _mm512_setzero_ps();
    __m512 s1 = _mm512_setzero_ps();
    __m512 s2 = _mm512_setzero_ps();
    __m512 s3 = _mm512_setzero_ps();
    size_t j = 0;
    for (; j + 64 <= d; j += 64) {
        s0 = _mm512_fmadd_ps(sq8_codes_as_float(codes + j), _mm512_loadu_ps(w + j), s0);
        s1 = _mm512_fmadd_ps(sq8_codes_as_float(codes + j + 16), _mm512_loadu_ps(w + j + 16), s1);
        s2 = _mm512_fmadd_ps(sq8_codes_as_float(codes + j + 32), _mm512_loadu_ps(w + j + 32), s2);
        s3 = _mm512_fmadd_ps(sq8_codes_as_float(codes + j + 48), _mm512_loadu_ps(w + j + 48), s3);
    }
    for (; j + 16 <= d; j += 16) {
        s0 = _mm512_fmadd_ps(sq8_codes_as_float(codes + j), _mm512_loadu_ps(w + j), s0);
    }
    float result = _mm512_reduce_add_ps(_mm512_add_ps(_mm512_add_ps(s0, s1), _mm512_add_ps(s2, s3)));
    for (; j < d; ++j) {
        result += w[j] * static_cast<float>(codes[j]);
    }
    return result;
}

// 16 words per iteration (two 512-bit lanes whose test masks are OR-ed), then
// 8 words, then one masked load for the 1..7 word tail. The masked load never
// touches memory past `n`, so no scalar tail is needed.

template <>
bool bfct_bitmap_intersects<SIMDLevel::AVX512>(
        const uint64_t* a,
        const uint64_t* b,
        size_t n) {
    size_t w = 0;
    for (; w + 16 <= n; w += 16) {
        const __m512i x0 = _mm512_loadu_si512(a + w);
        const __m512i y0 = _mm512_loadu_si512(b + w);
        const __m512i x1 = _mm512_loadu_si512(a + w + 8);
        const __m512i y1 = _mm512_loadu_si512(b + w + 8);
        if ((_mm512_test_epi64_mask(x0, y0) | _mm512_test_epi64_mask(x1, y1)) != 0) {
            return true;
        }
    }
    if (w + 8 <= n) {
        const __m512i x = _mm512_loadu_si512(a + w);
        const __m512i y = _mm512_loadu_si512(b + w);
        if (_mm512_test_epi64_mask(x, y) != 0) {
            return true;
        }
        w += 8;
    }
    if (w < n) {
        const __mmask8 m = static_cast<__mmask8>((1u << (n - w)) - 1u);
        const __m512i x = _mm512_maskz_loadu_epi64(m, a + w);
        const __m512i y = _mm512_maskz_loadu_epi64(m, b + w);
        if (_mm512_test_epi64_mask(x, y) != 0) {
            return true;
        }
    }
    return false;
}

template <>
bool bfct_bitmap_covers<SIMDLevel::AVX512>(
        const uint64_t* have,
        const uint64_t* need,
        size_t n) {
    size_t w = 0;
    for (; w + 16 <= n; w += 16) {
        const __m512i h0 = _mm512_loadu_si512(have + w);
        const __m512i r0 = _mm512_loadu_si512(need + w);
        const __m512i h1 = _mm512_loadu_si512(have + w + 8);
        const __m512i r1 = _mm512_loadu_si512(need + w + 8);
        // andnot(h, r) = ~h & r: required bits the node lacks.
        const __m512i missing = _mm512_or_si512(
                _mm512_andnot_si512(h0, r0), _mm512_andnot_si512(h1, r1));
        if (_mm512_test_epi64_mask(missing, missing) != 0) {
            return false;
        }
    }
    if (w + 8 <= n) {
        const __m512i h = _mm512_loadu_si512(have + w);
        const __m512i r = _mm512_loadu_si512(need + w);
        const __m512i missing = _mm512_andnot_si512(h, r);
        if (_mm512_test_epi64_mask(missing, missing) != 0) {
            return false;
        }
        w += 8;
    }
    if (w < n) {
        // Masked-off lanes load 0 in both operands, so they never report a
        // missing bit.
        const __mmask8 m = static_cast<__mmask8>((1u << (n - w)) - 1u);
        const __m512i h = _mm512_maskz_loadu_epi64(m, have + w);
        const __m512i r = _mm512_maskz_loadu_epi64(m, need + w);
        const __m512i missing = _mm512_andnot_si512(h, r);
        if (_mm512_test_epi64_mask(missing, missing) != 0) {
            return false;
        }
    }
    return true;
}


// --- Leaf mask kernels ---
//
// Rows are processed in 64-row blocks, one output word each. Inside a block,
// every vector covers 16 cells (range) or 64 bytes (tombstones); the last,
// partial block of the column uses masked loads, which neither read past row
// n nor let a padding lane set a bit, and the comparisons of that block are
// masked by the load mask for the same reason. In the range kernels, the full
// blocks before it take plain loads. The tombstone kernel
// (bfct_leaf_zero_byte_mask) uses the masked load for every block, with an
// all-ones mask on a full one, which loads the same bytes; it runs only for a
// leaf with tombstones (leaf_filter_mask skips it otherwise).

namespace {

inline __mmask16 bfct_tail_mask16(size_t count) {
    return count >= 16 ? static_cast<__mmask16>(0xFFFF)
                       : static_cast<__mmask16>((1u << count) - 1u);
}

inline __mmask8 bfct_tail_mask8(size_t count) {
    return count >= 8 ? static_cast<__mmask8>(0xFF)
                      : static_cast<__mmask8>((1u << count) - 1u);
}

// Rows of the value range [lo, hi] (ordered compares: the same result as the
// scalar `>=` / `<=`; attribute values are validated to be finite), among
// the lanes of `lm`.
inline __mmask16 bfct_float_in_range16(__mmask16 lm, __m512 v, __m512 lo, __m512 hi) {
    const __mmask16 ge = _mm512_mask_cmp_ps_mask(lm, v, lo, _CMP_GE_OQ);
    return _mm512_mask_cmp_ps_mask(ge, v, hi, _CMP_LE_OQ);
}

} // namespace

// As the int32 kernel below: one range has a loop of its own, and otherwise
// the bounds of up to kHoistedRanges ranges are broadcast once per call
// rather than once per 16 rows. A full 64-row block takes four plain loads;
// only the last, partial block uses masked loads.
template <>
void bfct_leaf_range_mask<SIMDLevel::AVX512>(
        const float* col,
        size_t n,
        const float* ranges,
        size_t nranges,
        uint64_t* out) {
    const size_t full = n / 64 * 64;
    if (nranges == 1) {
        const __m512 lo0 = _mm512_set1_ps(ranges[0]);
        const __m512 hi0 = _mm512_set1_ps(ranges[1]);
        const __mmask16 all = static_cast<__mmask16>(0xFFFF);
        for (size_t base = 0; base < full; base += 64) {
            uint64_t word = 0;
            for (size_t c = 0; c < 64; c += 16) {
                const __m512 v = _mm512_loadu_ps(col + base + c);
                word |= static_cast<uint64_t>(bfct_float_in_range16(all, v, lo0, hi0)) << c;
            }
            out[base / 64] = word;
        }
        if (full < n) {
            const size_t rows = n - full;
            uint64_t word = 0;
            for (size_t c = 0; c < rows; c += 16) {
                const __mmask16 lm = bfct_tail_mask16(rows - c);
                const __m512 v = _mm512_maskz_loadu_ps(lm, col + full + c);
                word |= static_cast<uint64_t>(bfct_float_in_range16(lm, v, lo0, hi0)) << c;
            }
            out[full / 64] = word;
        }
        return;
    }
    constexpr size_t kHoistedRanges = 8;
    __m512 lo[kHoistedRanges];
    __m512 hi[kHoistedRanges];
    const size_t hoisted = nranges < kHoistedRanges ? nranges : kHoistedRanges;
    for (size_t r = 0; r < hoisted; ++r) {
        lo[r] = _mm512_set1_ps(ranges[2 * r]);
        hi[r] = _mm512_set1_ps(ranges[2 * r + 1]);
    }
    auto rows16 = [&](__mmask16 lm, __m512 v) {
        __mmask16 hit = 0;
        for (size_t r = 0; r < hoisted; ++r) {
            hit |= bfct_float_in_range16(lm, v, lo[r], hi[r]);
        }
        for (size_t r = hoisted; r < nranges; ++r) {
            hit |= bfct_float_in_range16(
                    lm, v, _mm512_set1_ps(ranges[2 * r]), _mm512_set1_ps(ranges[2 * r + 1]));
        }
        return hit;
    };
    for (size_t base = 0; base < full; base += 64) {
        uint64_t word = 0;
        for (size_t c = 0; c < 64; c += 16) {
            const __m512 v = _mm512_loadu_ps(col + base + c);
            word |= static_cast<uint64_t>(rows16(static_cast<__mmask16>(0xFFFF), v)) << c;
        }
        out[base / 64] = word;
    }
    if (full < n) {
        const size_t rows = n - full;
        uint64_t word = 0;
        for (size_t c = 0; c < rows; c += 16) {
            const __mmask16 lm = bfct_tail_mask16(rows - c);
            const __m512 v = _mm512_maskz_loadu_ps(lm, col + full + c);
            word |= static_cast<uint64_t>(rows16(lm, v)) << c;
        }
        out[full / 64] = word;
    }
}

// 16 rows per compare: one subtraction and one unsigned compare per range
// (see the scalar template). One range, the common case, has a loop of its
// own; otherwise the bounds and widths of up to
// kHoistedRanges ranges are broadcast once per call rather than once per 16
// rows: recomputing hi - lo and moving it into a vector register in the loop
// made two or three ranges slower than the float32 kernel.
template <>
void bfct_leaf_int32_range_mask<SIMDLevel::AVX512>(
        const int32_t* col,
        size_t n,
        const int32_t* ranges,
        size_t nranges,
        uint64_t* out) {
    if (nranges == 1) {
        // The common single interval: no loop over the ranges at all.
        const __m512i lo0 = _mm512_set1_epi32(ranges[0]);
        const __m512i width0 = _mm512_set1_epi32(static_cast<int>(
                static_cast<uint32_t>(ranges[1]) - static_cast<uint32_t>(ranges[0])));
        // Full 64-row blocks take plain loads; the last, partial one masked loads.
        const size_t full = n / 64 * 64;
        for (size_t base = 0; base < full; base += 64) {
            uint64_t word = 0;
            for (size_t c = 0; c < 64; c += 16) {
                const __m512i v = _mm512_loadu_si512(col + base + c);
                const __mmask16 hit = _mm512_cmple_epu32_mask(_mm512_sub_epi32(v, lo0), width0);
                word |= static_cast<uint64_t>(hit) << c;
            }
            out[base / 64] = word;
        }
        if (full < n) {
            const size_t rows = n - full;
            uint64_t word = 0;
            for (size_t c = 0; c < rows; c += 16) {
                const __mmask16 lm = bfct_tail_mask16(rows - c);
                const __m512i v = _mm512_maskz_loadu_epi32(lm, col + full + c);
                const __mmask16 hit =
                        _mm512_mask_cmple_epu32_mask(lm, _mm512_sub_epi32(v, lo0), width0);
                word |= static_cast<uint64_t>(hit) << c;
            }
            out[full / 64] = word;
        }
        return;
    }
    constexpr size_t kHoistedRanges = 8;
    __m512i lo[kHoistedRanges];
    __m512i width[kHoistedRanges];
    const size_t hoisted = nranges < kHoistedRanges ? nranges : kHoistedRanges;
    for (size_t r = 0; r < hoisted; ++r) {
        lo[r] = _mm512_set1_epi32(ranges[2 * r]);
        width[r] = _mm512_set1_epi32(static_cast<int>(
                static_cast<uint32_t>(ranges[2 * r + 1]) - static_cast<uint32_t>(ranges[2 * r])));
    }
    auto rows16 = [&](__mmask16 lm, __m512i v) {
        __mmask16 hit = 0;
        for (size_t r = 0; r < hoisted; ++r) {
            hit |= _mm512_mask_cmple_epu32_mask(lm, _mm512_sub_epi32(v, lo[r]), width[r]);
        }
        for (size_t r = hoisted; r < nranges; ++r) {
            const __m512i lo_r = _mm512_set1_epi32(ranges[2 * r]);
            const __m512i width_r = _mm512_set1_epi32(static_cast<int>(
                    static_cast<uint32_t>(ranges[2 * r + 1]) -
                    static_cast<uint32_t>(ranges[2 * r])));
            hit |= _mm512_mask_cmple_epu32_mask(lm, _mm512_sub_epi32(v, lo_r), width_r);
        }
        return hit;
    };
    const size_t full = n / 64 * 64;
    for (size_t base = 0; base < full; base += 64) {
        uint64_t word = 0;
        for (size_t c = 0; c < 64; c += 16) {
            const __m512i v = _mm512_loadu_si512(col + base + c);
            word |= static_cast<uint64_t>(rows16(static_cast<__mmask16>(0xFFFF), v)) << c;
        }
        out[base / 64] = word;
    }
    if (full < n) {
        const size_t rows = n - full;
        uint64_t word = 0;
        for (size_t c = 0; c < rows; c += 16) {
            const __mmask16 lm = bfct_tail_mask16(rows - c);
            const __m512i v = _mm512_maskz_loadu_epi32(lm, col + full + c);
            word |= static_cast<uint64_t>(rows16(lm, v)) << c;
        }
        out[full / 64] = word;
    }
}

template <>
void bfct_leaf_any_mask<SIMDLevel::AVX512>(
        const uint64_t* cols,
        size_t stride,
        size_t words,
        const uint64_t* need,
        size_t n,
        uint64_t* out) {
    for (size_t base = 0; base < n; base += 64) {
        const size_t rows = n - base < 64 ? n - base : 64;
        uint64_t word = 0;
        for (size_t c = 0; c < rows; c += 8) {
            const __mmask8 lm = bfct_tail_mask8(rows - c);
            __mmask8 hit = 0;
            for (size_t w = 0; w < words; ++w) {
                const __m512i v = _mm512_maskz_loadu_epi64(lm, cols + w * stride + base + c);
                const __m512i req = _mm512_set1_epi64(static_cast<long long>(need[w]));
                hit |= _mm512_mask_test_epi64_mask(lm, v, req);
            }
            word |= static_cast<uint64_t>(hit) << c;
        }
        out[base / 64] = word;
    }
}

template <>
void bfct_leaf_all_mask<SIMDLevel::AVX512>(
        const uint64_t* cols,
        size_t stride,
        size_t words,
        const uint64_t* need,
        size_t n,
        uint64_t* out) {
    for (size_t base = 0; base < n; base += 64) {
        const size_t rows = n - base < 64 ? n - base : 64;
        uint64_t word = 0;
        for (size_t c = 0; c < rows; c += 8) {
            __mmask8 ok = bfct_tail_mask8(rows - c);
            for (size_t w = 0; w < words && ok != 0; ++w) {
                const __m512i v = _mm512_maskz_loadu_epi64(ok, cols + w * stride + base + c);
                const __m512i req = _mm512_set1_epi64(static_cast<long long>(need[w]));
                // andnot(v, req) = ~v & req: required labels the row lacks.
                const __m512i missing = _mm512_andnot_si512(v, req);
                ok = _mm512_mask_testn_epi64_mask(ok, missing, missing);
            }
            word |= static_cast<uint64_t>(ok) << c;
        }
        out[base / 64] = word;
    }
}

template <>
void bfct_leaf_zero_byte_mask<SIMDLevel::AVX512>(
        const uint8_t* bytes,
        size_t n,
        uint64_t* out) {
    for (size_t base = 0; base < n; base += 64) {
        const size_t rows = n - base < 64 ? n - base : 64;
        const __mmask64 lm = rows == 64 ? ~static_cast<__mmask64>(0)
                                        : (static_cast<__mmask64>(1) << rows) - 1;
        const __m512i v = _mm512_maskz_loadu_epi8(lm, bytes + base);
        out[base / 64] = static_cast<uint64_t>(
                _mm512_mask_cmpeq_epi8_mask(lm, v, _mm512_setzero_si512()));
    }
}

// 16 rows per compare; the tail is one masked load, which never touches memory
// past `n`. A range's width is hi - lo, so bins[i] - lo <= width (unsigned)
// is lo <= bins[i] <= hi.
template <>
bool bfct_leaf_bins_any<SIMDLevel::AVX512>(
        const uint32_t* bins,
        size_t n,
        const uint32_t* ranges,
        size_t nranges) {
    for (size_t r = 0; r < nranges; ++r) {
        const __m512i lo = _mm512_set1_epi32(static_cast<int>(ranges[2 * r]));
        const __m512i width =
                _mm512_set1_epi32(static_cast<int>(ranges[2 * r + 1] - ranges[2 * r]));
        size_t i = 0;
        for (; i + 16 <= n; i += 16) {
            const __m512i v = _mm512_loadu_si512(bins + i);
            if (_mm512_cmple_epu32_mask(_mm512_sub_epi32(v, lo), width) != 0) {
                return true;
            }
        }
        if (i < n) {
            const __mmask16 m = static_cast<__mmask16>((1u << (n - i)) - 1u);
            const __m512i v = _mm512_maskz_loadu_epi32(m, bins + i);
            if (_mm512_mask_cmple_epu32_mask(m, _mm512_sub_epi32(v, lo), width) != 0) {
                return true;
            }
        }
    }
    return false;
}

} // namespace detail
} // namespace faiss
