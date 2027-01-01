/*
 * Copyright (c) 2026 The BFCT Authors.
 *
 * This source code is licensed under the MIT license found in the
 * LICENSE file in the root directory of this source tree.
 */

#pragma once

// Private dispatch wrapper for the BFCT filter kernels (bfct_kernels.h).
//
// The kernels are called once per (node, active attribute) and once per
// (leaf, active attribute) in the search hot loop, so they are NOT dispatched
// per call: bfct_select_kernels() resolves the SIMD level once (per
// search call) into a set of function pointers, and the hot loop calls
// through them. This keeps the level switch
// of with_selected_simd_levels out of the per-node path while still honouring SIMDConfig::set_level() between calls.
//
// Levels without a specialization (ARM, RISC-V, NONE) get the scalar primary
// template.

#include <faiss/impl/simd_dispatch.h>
#include <faiss/utils/distances.h>
#include <faiss/utils/simd_impl/bfct_kernels.h>

namespace faiss {
namespace detail {

struct BFCTKernels {
    void (*sq8_encode)(const float*, uint8_t*, const float*, const float*, size_t);
    // |q' - s c|^2 directly. The search uses the expanded form (sq8_weighted_sum and
    // the leaf's SQ8 norms); this one is the reference the tests compare it with
    // (bfct_sq8_distance, sq8_l2_expansion_matches_the_direct_distance).
    float (*sq8_L2sqr)(const float*, const uint8_t*, const float*, size_t);
    // Node pruning.
    bool (*intersects)(const uint64_t* a, const uint64_t* b, size_t n);
    bool (*covers)(const uint64_t* have, const uint64_t* need, size_t n);
    // Leaf filter.
    void (*leaf_range_mask)(
            const float* col,
            size_t n,
            const float* ranges,
            size_t nranges,
            uint64_t* out);
    void (*leaf_int32_range_mask)(
            const int32_t* col,
            size_t n,
            const int32_t* ranges,
            size_t nranges,
            uint64_t* out);
    void (*leaf_any_mask)(
            const uint64_t* cols,
            size_t stride,
            size_t words,
            const uint64_t* need,
            size_t n,
            uint64_t* out);
    void (*leaf_all_mask)(
            const uint64_t* cols,
            size_t stride,
            size_t words,
            const uint64_t* need,
            size_t n,
            uint64_t* out);
    void (*leaf_zero_byte_mask)(const uint8_t* bytes, size_t n, uint64_t* out);
    // Leaf row test (node pruning of a leaf without a bitmap).
    bool (*leaf_bins_any)(
            const uint32_t* bins,
            size_t n,
            const uint32_t* ranges,
            size_t nranges);
    // Inner-product metric: the build and updates (inner_product; the search uses
    // fvec_inner_product), and decoded SQ8 rows in the search (sq8_weighted_sum).
    float (*inner_product)(const float* a, const float* b, size_t d);
    float (*sq8_weighted_sum)(const float* weights, const uint8_t* codes, size_t d);
    // L2 metric: the k-means assignment of the build (the search uses fvec_L2sqr).
    float (*L2sqr)(const float* a, const float* b, size_t d);
    // faiss's own fvec_L2sqr / fvec_inner_product, which the search uses for
    // the centroid scores, the float32 leaf rows and the SQ8 rerank. Calling
    // fvec_L2sqr() resolves the SIMD level on every call (distances_dispatch.h);
    // these are the same functions resolved once. They are resolved over
    // faiss's level list (AVAILABLE_SIMD_LEVELS_BASE_WITH_SVE), not the BFCT
    // kernels' one, so that every CPU runs the function fvec_L2sqr() would.
    float (*fvec_L2sqr)(const float* x, const float* y, size_t d);
    float (*fvec_inner_product)(const float* x, const float* y, size_t d);
};

// The table for one SIMD level. Every entry is set: fvec_L2sqr /
// fvec_inner_product are faiss's functions at the same level SL (each level
// of AVAILABLE_SIMD_LEVELS_BASE is also in faiss's level list), so a table
// made here is safe to hand to the leaf scan or the search. bfct_select_kernels()
// replaces those two entries with the ones resolved over faiss's own level list.
template <SIMDLevel SL>
constexpr BFCTKernels bfct_bitmap_kernels_for() {
    return BFCTKernels{
            &bfct_sq8_encode<SL>,
            &bfct_sq8_L2sqr<SL>,
            &bfct_bitmap_intersects<SL>,
            &bfct_bitmap_covers<SL>,
            &bfct_leaf_range_mask<SL>,
            &bfct_leaf_int32_range_mask<SL>,
            &bfct_leaf_any_mask<SL>,
            &bfct_leaf_all_mask<SL>,
            &bfct_leaf_zero_byte_mask<SL>,
            &bfct_leaf_bins_any<SL>,
            &bfct_inner_product<SL>,
            &bfct_sq8_weighted_sum<SL>,
            &bfct_L2sqr<SL>,
            &fvec_L2sqr<SL>,
            &fvec_inner_product<SL>};
}

// The table at the configured level with one switch on the level: every
// entry is set, but fvec_L2sqr / fvec_inner_product are taken at the BFCT
// kernels' level, which can differ from faiss's own choice (ARM SVE). For the
// callers that use only the BFCT kernels and resolve the table once per
// kernel call (KernelHooks.cpp); the search and the build use
// bfct_select_kernels().
inline BFCTKernels bfct_select_bitmap_kernels() {
    return with_selected_simd_levels<AVAILABLE_SIMD_LEVELS_BASE>(
            []<SIMDLevel SL>() { return bfct_bitmap_kernels_for<SL>(); });
}

// The full table: the BFCT kernels as in bfct_select_bitmap_kernels(), and
// fvec_L2sqr / fvec_inner_product resolved over faiss's level list, so that
// they are the very functions faiss's fvec_L2sqr() would call. Two switches
// on the level; resolve it once per operation, not per row.
inline BFCTKernels bfct_select_kernels() {
    BFCTKernels kernels = bfct_select_bitmap_kernels();
    with_selected_simd_levels<AVAILABLE_SIMD_LEVELS_BASE_WITH_SVE>([&]<SIMDLevel SL>() {
        kernels.fvec_L2sqr = &fvec_L2sqr<SL>;
        kernels.fvec_inner_product = &fvec_inner_product<SL>;
    });
    return kernels;
}

// The SQ8 encoder alone, for the callers that encode one entry at a time
// (BFCTSQ8Parameters::encode: one switch on the level, instead of the whole
// table of bfct_select_kernels()).
inline auto bfct_select_sq8_encode() {
    return with_selected_simd_levels<AVAILABLE_SIMD_LEVELS_BASE>(
            []<SIMDLevel SL>() { return &bfct_sq8_encode<SL>; });
}

} // namespace detail
} // namespace faiss
