/*
 * Copyright (c) 2026 The BFCT Authors.
 *
 * This source code is licensed under the MIT license found in the
 * LICENSE file in the root directory of this source tree.
 */

#ifndef FAISS_IMPL_BFCT_THRESHOLDS_H
#define FAISS_IMPL_BFCT_THRESHOLDS_H

namespace faiss {

namespace detail {

// The thresholds of the node tests; BFCTAttributeSchema documents each one.
constexpr int kBFCTSummaryMinTotalWords = 40;
constexpr int kBFCTSummaryMinSpanWords = 4;
constexpr int kBFCTSummaryMinFullBuckets = 1;
constexpr int kBFCTSummaryFullExemptSpanWords = 16;
// It decides the index layout, unlike the others: a file records the layout it
// was written with, and read() rejects the other one.
constexpr int kBFCTNoLeafBitmapMinTotalWords = 256;
// 0 = none. Derived in memory only, so it leaves the file layout alone.
constexpr int kBFCTLeafCoarseWords = 32;

// The tree of the inner-product metric. The macro BFCT_IP_TREE replaces BFCT's
// tree at compile time, for experiments on its inner-product design only. It
// changes the tree, so the index and the results; the file layout stays the same.
//   0  BFCT's tree: spherical k-means, norm steps at depth 1 (the capped subtrees)
//   1  spherical k-means at every depth, never norm steps
//   2  L2 k-means of the raw entries at every depth, never norm steps (the tree of l2)
// The node score, the leaves and the updates are those of the inner product either way.
constexpr int kBFCTIPTreeCapped = 0;
constexpr int kBFCTIPTreeSpherical = 1;
constexpr int kBFCTIPTreeL2 = 2;
#ifdef BFCT_IP_TREE
constexpr int kBFCTIPTree = BFCT_IP_TREE;
#else
constexpr int kBFCTIPTree = kBFCTIPTreeCapped;
#endif
static_assert(kBFCTIPTree >= kBFCTIPTreeCapped && kBFCTIPTree <= kBFCTIPTreeL2, "BFCT_IP_TREE must be 0, 1 or 2");

} // namespace detail

} // namespace faiss

#endif // FAISS_IMPL_BFCT_THRESHOLDS_H
