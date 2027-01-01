/*
 * Copyright (c) 2026 The BFCT Authors.
 *
 * This source code is licensed under the MIT license found in the
 * LICENSE file in the root directory of this source tree.
 */

#pragma once

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <vector>
#include <faiss/impl/FaissAssert.h>

namespace faiss {

enum class BFCTLeafCodec : uint8_t { None = 0, SQ8 = 1 };

// Round a clipped value in [0, 255] to the nearest code, ties to even, in
// every floating-point rounding mode. std::nearbyint would follow fesetround(),
// while the AVX2 / AVX-512 kernels round to nearest-even explicitly, so a
// non-default mode made scalar tails and SIMD bodies disagree. floor() and the
// subtraction are exact here (|z| < 2^24), hence mode-independent.
inline uint8_t bfct_sq8_round_code(float z) {
    const float lower = std::floor(z);
    const float fraction = z - lower;
    const int code = static_cast<int>(lower);
    if (fraction > 0.5f || (fraction == 0.5f && (code & 1) != 0)) {
        return static_cast<uint8_t>(code + 1);
    }
    return static_cast<uint8_t>(code);
}

// Parameters are owned by the index, trained once per build, and serialized.
// Codes are derived data. Query coordinates are never clipped or quantized.
struct BFCTSQ8Parameters {
    std::vector<float> min, scale, inv_scale;
    // True iff every dimension can use the float32 formula (x-min)*inv_scale
    // that the SIMD kernels evaluate; see float_path_ok(). When false, encode()
    // falls back to encode_scalar(), which handles the other dimensions in
    // double.
    bool float_path_safe = true;
    // True once min/scale come from data (train with n > 0, or a read()).
    // Untrained parameters are all zero and would encode every row as 0.
    bool trained = false;

    void train(size_t n, const float* x, size_t d) {
        min.assign(d, 0.0f);
        scale.assign(d, 0.0f);
        inv_scale.assign(d, 0.0f);
        trained = false;
        if (n == 0) return;
        // The range per chunk of rows in parallel, then over the chunks in their
        // order. std::min and std::max keep the first of equal values (+0 and -0
        // too), so the range is the one of a single pass over the rows in order,
        // whatever the number of threads.
        constexpr size_t kChunkRows = 8192;
        const size_t chunks = (n + kChunkRows - 1) / kChunkRows;
        std::vector<float> chunk_lo(chunks * d), chunk_hi(chunks * d);
        int finite = 1;
#pragma omp parallel for reduction(& : finite) if (chunks > 1)
        for (int64_t c = 0; c < static_cast<int64_t>(chunks); ++c) {
            const size_t first = static_cast<size_t>(c) * kChunkRows;
            const size_t last = std::min(n, first + kChunkRows);
            float* lo = chunk_lo.data() + static_cast<size_t>(c) * d;
            float* up = chunk_hi.data() + static_cast<size_t>(c) * d;
            std::copy_n(x + first * d, d, lo);
            std::copy_n(x + first * d, d, up);
            for (size_t i = first; i < last; ++i) {
                for (size_t j = 0; j < d; ++j) {
                    const float v = x[i * d + j];
                    finite &= std::isfinite(v) ? 1 : 0;
                    lo[j] = std::min(lo[j], v);
                    up[j] = std::max(up[j], v);
                }
            }
        }
        FAISS_THROW_IF_NOT_MSG(finite, "SQ8 requires finite base vectors");
        std::vector<float> hi(chunk_hi.begin(), chunk_hi.begin() + d);
        std::copy_n(chunk_lo.data(), d, min.data());
        for (size_t c = 1; c < chunks; ++c) {
            for (size_t j = 0; j < d; ++j) {
                min[j] = std::min(min[j], chunk_lo[c * d + j]);
                hi[j] = std::max(hi[j], chunk_hi[c * d + j]);
            }
        }
        for (size_t j = 0; j < d; ++j) {
            scale[j] = static_cast<float>((static_cast<double>(hi[j]) - min[j]) / 255.0);
            FAISS_THROW_IF_NOT_MSG(hi[j] == min[j] || scale[j] > 0, "SQ8 range is too small for float32 scale");
            FAISS_THROW_IF_NOT_MSG(std::isfinite(scale[j]), "SQ8 range overflows float32");
        }
        rebuild_inverse();
        trained = true;
    }

    void rebuild_inverse() {
        FAISS_THROW_IF_NOT_MSG(min.size() == scale.size(), "Invalid SQ8 parameter dimensions");
        inv_scale.resize(scale.size());
        float_path_safe = true;
        for (size_t j = 0; j < scale.size(); ++j) {
            FAISS_THROW_IF_NOT_MSG(std::isfinite(min[j]) && std::isfinite(scale[j]) && scale[j] >= 0,
                                   "Invalid SQ8 parameters");
            inv_scale[j] = scale[j] > 0 ? 1.0f / scale[j] : 0.0f;
            float_path_safe = float_path_safe && float_path_ok(j);
        }
    }

    // Whether dimension j may be encoded as float32 (x-min)*inv_scale.
    // Two cases need double instead:
    // - an infinite inverse (scale is subnormal-small);
    // - a range so wide that x-min can overflow float32 for an x inside the
    //   trained range (e.g. min=-3e38, max=3e38): +inf would clip to 255 even
    //   though the value lies mid-range. The trained range is
    //   max-min ~= 255*scale, so 256*scale <= FLT_MAX rules this out with
    //   margin for the rounding of scale. Outside the range an overflow is
    //   harmless: +inf / -inf clip to 255 / 0, the codes of such values anyway.
    bool float_path_ok(size_t j) const {
        return std::isfinite(inv_scale[j]) &&
                static_cast<double>(scale[j]) * 256.0 <= static_cast<double>(std::numeric_limits<float>::max());
    }

    void encode(const float* x, uint8_t* out) const;

    // Independent scalar oracle, also handles extremely small scales and
    // ranges whose float32 subtraction would overflow (float_path_ok()).
    void encode_scalar(const float* x, uint8_t* out) const {
        for (size_t j = 0; j < min.size(); ++j) {
            // Nearest-even rounding, as the SIMD kernels, with clipping for adds.
            const float z = scale[j] == 0 ? 0 : (float_path_ok(j)
                    ? (x[j] - min[j]) * inv_scale[j]
                    : static_cast<float>((static_cast<double>(x[j]) - min[j]) / scale[j]));
            out[j] = bfct_sq8_round_code(std::max(0.0f, std::min(255.0f, z)));
        }
    }
};

} // namespace faiss
