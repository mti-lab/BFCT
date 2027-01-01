/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * Copyright (c) 2026 The BFCT Authors.
 *
 * This source code is licensed under the MIT license found in the
 * LICENSE file in the root directory of this source tree.
 */

#pragma once

#include <cstddef>
#include <cstdint>
#include <functional>

#include <faiss/MetricType.h>

namespace faiss {

// The k-means that trains each node of the BFCT tree (BFCTTree::kmeans_algo).
enum class BFCTKmeansAlgo : uint8_t {
    Lloyd = 0,  // faiss::Clustering, kmeans_niter iterations
    Emeans = 1, // e-means (bfct_emeans_train), kmeans_niter epochs
};

namespace bfct_internal {

// The training plan e-means resolves for n rows, k clusters, d dimensions and
// `nepochs` epochs (the fork's contrib/e_means/base.py, _resolve_run_recipe, with
// the "auto" batch law and the fitted step law).
struct BFCTEmeansRecipe {
    size_t batch_size = 0;
    double alpha0 = 0;
    double unused_threshold = 0; // 0: no revivals (d <= 2)
    size_t total_steps = 0;
};
BFCTEmeansRecipe bfct_emeans_recipe(size_t n, size_t k, size_t d, int nepochs);

// assign(rows, m, centroids, labels, scores): for each of the m rows, the nearest of
// the k centroids (k x d, row-major): the smallest squared L2 distance, or in the
// spherical mode the largest inner product, and that score.
using BFCTEmeansAssign = std::function<
        void(const float* const* rows, size_t m, const float* centroids, idx_t* labels, float* scores)>;

// Train k centroids on the n rows of x (row-major, n x d) by e-means and write them
// to `centroids` (k x d). Returns the number of clusters revived by splits.
//
// A port of the FP32 NumPy reference NumpyEmeans of the fork's contrib/e_means
// (Algorithm 1 of "e-means: outperforming k-means in one-tenth the epochs",
// arXiv:2611.09501), restricted to one in-memory matrix trained on every row and
// whole epochs: a mini-batch EMA of the cluster masses and positions, its step
// annealed by a cosine schedule to a tenth of alpha0, revivals of nearly unused
// clusters every 5 steps, and the closing means of the rows assigned during the
// last epoch. With `spherical`, the rows must be unit vectors; the positions are
// projected to the unit sphere for the assignment and at the end, as
// NumpyEmeans(spherical=True) does. The initial rows and the epoch orders come from
// faiss::rand_perm and the revival draws from std::mt19937_64, all from `seed`.
//
// The labels of a batch may be computed in parallel by `assign`; the sums and
// counts are then accumulated serially in row order, so the result does not
// depend on the number of threads. Requires n >= k >= 1 and nepochs >= 1.
size_t bfct_emeans_train(
        size_t n,
        size_t d,
        size_t k,
        const float* x,
        int nepochs,
        int64_t seed,
        bool spherical,
        const BFCTEmeansAssign& assign,
        float* centroids);

} // namespace bfct_internal
} // namespace faiss
