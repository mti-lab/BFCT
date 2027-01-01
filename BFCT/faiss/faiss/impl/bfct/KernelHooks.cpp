/*
 * Copyright (c) 2026 The BFCT Authors.
 *
 * This source code is licensed under the MIT license found in the
 * LICENSE file in the root directory of this source tree.
 */

#include <faiss/impl/bfct/KernelHooks.h>

#include <faiss/impl/FaissAssert.h>
#include <faiss/impl/bfct/TreeHelpers-inl.h>
#include <faiss/utils/simd_impl/bfct_dispatch.h>

namespace faiss {

using namespace bfct_internal;

std::string bfct_get_simd_level() {
    return SIMDConfig::get_level_name();
}

void bfct_set_simd_level(const std::string& level) {
    SIMDConfig::set_level(to_simd_level(level));
}

bool bfct_simd_level_available(const std::string& level) {
    return SIMDConfig::is_simd_level_available(to_simd_level(level));
}

float bfct_sq8_distance(const float* q, const uint8_t* codes, const float* scale, size_t d) {
    return detail::bfct_select_bitmap_kernels().sq8_L2sqr(q, codes, scale, d);
}

float bfct_inner_product_kernel(const float* attr_idx, const float* b, size_t d) {
    return detail::bfct_select_bitmap_kernels().inner_product(attr_idx, b, d);
}

float bfct_sq8_weighted_sum_kernel(const float* weights, const uint8_t* codes, size_t d) {
    return detail::bfct_select_bitmap_kernels().sq8_weighted_sum(weights, codes, d);
}

float bfct_L2sqr_kernel(const float* a, const float* b, size_t d) {
    return detail::bfct_select_bitmap_kernels().L2sqr(a, b, d);
}

bool bfct_bitmap_kernel(int op, const uint64_t* attr_idx, const uint64_t* b, size_t n) {
    FAISS_THROW_IF_NOT_MSG(op == 0 || op == 1, "op must be 0 (intersects) or 1 (covers)");
    const detail::BFCTKernels kernels = detail::bfct_select_bitmap_kernels();
    return op == 0 ? kernels.intersects(attr_idx, b, n) : kernels.covers(attr_idx, b, n);
}

bool bfct_leaf_bins_kernel(const uint32_t* bins, size_t n, const uint32_t* ranges, size_t nranges) {
    return detail::bfct_select_bitmap_kernels().leaf_bins_any(bins, n, ranges, nranges);
}

void bfct_leaf_int32_range_kernel(
        const int32_t* values,
        size_t n,
        const int32_t* ranges,
        size_t nranges,
        uint64_t* out) {
    detail::bfct_select_bitmap_kernels().leaf_int32_range_mask(values, n, ranges, nranges, out);
}

} // namespace faiss
