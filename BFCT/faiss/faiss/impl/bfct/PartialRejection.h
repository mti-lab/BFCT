/*
 * Copyright (c) 2026 The BFCT Authors.
 *
 * This source code is licensed under the MIT license found in the
 * LICENSE file in the root directory of this source tree.
 */

#ifndef FAISS_IMPL_BFCT_PARTIAL_REJECTION_H
#define FAISS_IMPL_BFCT_PARTIAL_REJECTION_H

#include <faiss/MetricType.h>
#include <faiss/impl/bfct/SearchTypes.h>
#include <faiss/utils/simd_impl/bfct_sq8.h>

namespace faiss {

/* The automatic settings of the partial-dimension rejection: whether to keep partial norms (and rotate the
 * vectors for them), how many dimensions the prefix has, whether a search
 * rejects, and its margin. They depend only on the index (its dimension and
 * leaf codec) and the metric. */

// The smallest dimension for which the automatic settings keep partial norms.
constexpr int kBFCTAutoPartialMinDim = 256;

// IndexBFCT::set_partial_dims: the prefix of bfct_auto_partial_dims.
constexpr int kBFCTPartialDimsAuto = -1;

// Whether the automatic settings use the rejection for an index of `d`
// dimensions: only with SQ8 leaves (the partial norms live with the codes) and
// d >= kBFCTAutoPartialMinDim. `d` is the dimension the leaf scan scores, so
// the one after any rotation, with the zero padding of a Hadamard rotation:
// whether the rejection pays depends on the length of the scored vectors
// (IndexBFCTPreTransform::auto_partial_plan resolves the rotation first).
constexpr bool bfct_auto_partial(int d, BFCTLeafCodec codec) {
    return codec == BFCTLeafCodec::SQ8 && d >= kBFCTAutoPartialMinDim;
}

// The automatic prefix for an index of `d` dimensions (after any rotation), or
// 0 where bfct_auto_partial says no: a quarter of d, rounded down to a multiple
// of 16. The SQ8 kernel (bfct_sq8_weighted_sum) scores 64 and then 16
// dimensions at a time and the rest one by one, so a prefix that is not a
// multiple of 16 leaves a scalar tail in both parts of the scan.
constexpr int bfct_auto_partial_dims(int d, BFCTLeafCodec codec) {
    return bfct_auto_partial(d, codec) ? d / 64 * 16 : 0;
}

// The default margin partial_z of the metric (BFCTSearchParams::experimental.partial_z
// unset): 2 for L2, 3 for the inner product.
constexpr float bfct_default_partial_z(MetricType metric) {
    return metric == METRIC_INNER_PRODUCT ? 3.0f : 2.0f;
}

// The margin a search uses: params.experimental.partial_z, or the metric's default.
inline float bfct_partial_z(const BFCTSearchParams& params, MetricType metric) {
    return params.experimental.partial_z ? *params.experimental.partial_z : bfct_default_partial_z(metric);
}

// Whether a search with `params` rejects on an index with this leaf codec and
// these partial dims. On always does (and the search throws where it cannot);
// Auto does where it can: SQ8 leaves with partial norms, the patience rule and
// no exact leaf scan.
inline bool bfct_partial_reject_applies(const BFCTSearchParams& params, BFCTLeafCodec codec, int partial_dims) {
    switch (params.experimental.partial_reject) {
        case BFCTPartialReject::Off:
            return false;
        case BFCTPartialReject::On:
            return true;
        case BFCTPartialReject::Auto:
            break;
    }
    return codec == BFCTLeafCodec::SQ8 && partial_dims > 0 && params.experimental.stopping == BFCTStopping::Patience && !params.experimental.exact_leaf_scan;
}

} // namespace faiss

#endif // FAISS_IMPL_BFCT_PARTIAL_REJECTION_H
