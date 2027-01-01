/*
 * Copyright (c) 2026 The BFCT Authors.
 *
 * This source code is licensed under the MIT license found in the
 * LICENSE file in the root directory of this source tree.
 */

#ifndef FAISS_IMPL_BFCT_KERNEL_HOOKS_H
#define FAISS_IMPL_BFCT_KERNEL_HOOKS_H

#include <cstddef>
#include <cstdint>
#include <string>

#include <faiss/impl/bfct/AttributeSchema.h>
#include <faiss/impl/bfct/Predicate.h>

namespace faiss {

/** Node pruning test: false when no vector of the subtree can satisfy `dnf`
 * according to `node_bitmap` (schema.total_bitmap_words() words, the node's
 * slice of BFCTTree::bitmap_arena). The only node-level filter implementation.
 *
 * With `node_summary` (the node's schema.num_summary_words() words of
 * BFCTTree::summary_arena), attributes that have a summary are first decided
 * from it and read the bitmap only for the buckets it leaves open
 *. The answer is the same with or without it. */
bool node_satisfies_dnf(
        const uint64_t* node_bitmap,
        const BFCTDNFPredicate& dnf,
        const BFCTAttributeSchema& schema,
        const uint64_t* node_summary = nullptr);

/** SIMD level of the node pruning kernels, for tests and diagnostics.
 *
 * The bitmap kernels behind node_satisfies_dnf() follow faiss' global
 * SIMDConfig level (auto-detected at load time, or FAISS_SIMD_LEVEL). Level
 * names are those of faiss::to_string(SIMDLevel): "NONE", "AVX2", "AVX512",
 * "AVX512_VPOPCNT", "AVX512_SPR", "ARM_NEON", "ARM_SVE", "RISCV_RVV". Setting
 * the level is process-wide and also changes every other faiss kernel (e.g.
 * fvec_L2sqr), so callers should restore the previous level. Every level
 * returns bit-identical pruning decisions. */
std::string bfct_get_simd_level();
/// Throws if `level` is unknown or not available on this build / CPU.
void bfct_set_simd_level(const std::string& level);
bool bfct_simd_level_available(const std::string& level);

/** SQ8 approximate L2^2 between a query already shifted by the codec's
 * per-dimension minimum and one entry of codes, through the same dispatch the
 * search uses (current SIMD level). Tests compare levels with this. */
float bfct_sq8_distance(const float* centered_query, const uint8_t* codes, const float* scale, size_t d);

/** The inner-product metric's kernels, through the same dispatch the search
 * uses (current SIMD level): the inner product of two float32 entries, and the
 * sum of weights[j] * codes[j] over an SQ8 entry. Tests compare levels with these. */
float bfct_inner_product_kernel(const float* attr_idx, const float* b, size_t d);
float bfct_sq8_weighted_sum_kernel(const float* weights, const uint8_t* codes, size_t d);
/** The squared L2 distance of two float32 entries, through the same dispatch
 * the search uses (current SIMD level). Tests compare levels with this. */
float bfct_L2sqr_kernel(const float* a, const float* b, size_t d);

/** Run one bitmap kernel on `n` words through the same dispatch the search
 * uses (current SIMD level). op 0: any((a & b) != 0) (numerical / existence);
 * op 1: all((~a & b) == 0) (superset). Tests compare levels with this. */
bool bfct_bitmap_kernel(int op, const uint64_t* attr_idx, const uint64_t* b, size_t n);

/** Run the leaf entry test's bin kernel through the
 * same dispatch the search uses: whether some of the `n` bins lies in one of
 * the `nranges` [lo, hi] pairs of `ranges`. Tests compare levels with this. */
bool bfct_leaf_bins_kernel(const uint32_t* bins, size_t n, const uint32_t* ranges, size_t nranges);

/** Run the leaf filter's int32 kernel (Int32 attributes) through the same
 * dispatch the search uses: bit i of out[i / 64] (ceil(n / 64) words) is set
 * when values[i] lies in one of the `nranges` [lo, hi] pairs of `ranges`
 * (lo <= hi). Tests compare levels with this. */
void bfct_leaf_int32_range_kernel(
        const int32_t* values,
        size_t n,
        const int32_t* ranges,
        size_t nranges,
        uint64_t* out);

} // namespace faiss

#endif // FAISS_IMPL_BFCT_KERNEL_HOOKS_H
