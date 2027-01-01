/*
 * Copyright (c) 2026 The BFCT Authors.
 *
 * This source code is licensed under the MIT license found in the
 * LICENSE file in the root directory of this source tree.
 */

#ifndef FAISS_IMPL_BFCT_BUILD_PARAMS_H
#define FAISS_IMPL_BFCT_BUILD_PARAMS_H

#include <faiss/MetricType.h>
#include <faiss/impl/bfct/Emeans.h>
#include <faiss/impl/bfct/PartialRejection.h>
#include <faiss/utils/simd_impl/bfct_sq8.h>

namespace faiss {

// The passes of each algorithm when BFCTKmeansParams::niter is 0.
constexpr int kBFCTDefaultEmeansEpochs = 10;
constexpr int kBFCTDefaultLloydIters = 30;

/** The k-means that splits each node, in the build and in the leaf splits of
 * the dynamic updates. `niter` is the iterations of Lloyd or the epochs of
 * e-means (which also plan its batches and step sizes). */
struct BFCTKmeansParams {
    BFCTKmeansAlgo algo = BFCTKmeansAlgo::Emeans;
    int niter = 0; // > 0, or 0: the algorithm's default (kBFCTDefault*)

    int resolved_niter() const {
        if (niter > 0) return niter;
        return algo == BFCTKmeansAlgo::Emeans ? kBFCTDefaultEmeansEpochs : kBFCTDefaultLloydIters;
    }
};

/** Research settings of the build. */
struct BFCTBuildExperimentalParams {
    // Leaf split threshold of the dynamic updates relative to max_leaf_size
    // (finite, >= 1). It can also be changed after the build
    // (IndexBFCT::set_split_factor).
    float split_factor = 1.5f;
    // Inner-product metric: the share of the live entries sampled for sigma_u,
    // in (0, 1], at least kBFCTIPSigmaMinSample entries.
    float ip_sigma_sample_ratio = 0.01f;
    // SQ8 only: the leaves keep the partial norms of their entries split at
    // this many dimensions (0 < partial_dims < d; 0: none) for the
    // partial-dimension rejection. kBFCTPartialDimsAuto is
    // bfct_auto_partial_dims(d, leaf_codec), resolved by the constructor: a
    // quarter of d for SQ8 from 256 dimensions, else 0.
    int partial_dims = kBFCTPartialDimsAuto;
};

/** Everything an IndexBFCT is built with besides its dimension, metric and
 * attribute schema (IndexBFCT's constructor). One struct
 * fixes the build: the constructor checks it with validate() and applies it in
 * one place, so no setter has to come before another. */
struct BFCTBuildParams {
    int K = 16;               // branching factor of the k-means tree (>= 2)
    int max_leaf_size = 1024; // the most entries a leaf holds after the build (>= 1)
    BFCTLeafCodec leaf_codec = BFCTLeafCodec::SQ8;
    BFCTKmeansParams kmeans;
    BFCTBuildExperimentalParams experimental;

    // Throw unless the parameters are valid for an index of d dimensions and
    // `metric` (d may be 0 for an index that is read from a file).
    void validate(int d, MetricType metric) const;
};

} // namespace faiss

#endif // FAISS_IMPL_BFCT_BUILD_PARAMS_H
