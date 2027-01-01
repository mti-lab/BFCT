/*
 * Copyright (c) 2026 The BFCT Authors.
 *
 * This source code is licensed under the MIT license found in the
 * LICENSE file in the root directory of this source tree.
 */

#ifndef FAISS_IMPL_BFCT_SEARCH_SCRATCH_H
#define FAISS_IMPL_BFCT_SEARCH_SCRATCH_H

// The working memory and the leaf scan of the search. Used by the search itself
// and by the tests and probes that exercise its parts; not part of IndexBFCT's API.

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <utility>
#include <vector>

#include <faiss/MetricType.h>
#include <faiss/impl/bfct/AttributeSchema.h>
#include <faiss/impl/bfct/Predicate.h>

namespace faiss {

struct BFCTNode;

/** Binary heap of (distance, node-or-vector id) pairs over a vector the caller
 * owns. clear() keeps the capacity, so one search reuses a single allocation for
 * every query. The pairs are unique, so top() is well defined.
 *
 * push() and pop() are std::push_heap / std::pop_heap written out: the same
 * steps as libstdc++'s (bits/stl_heap.h: __push_heap, and __adjust_heap, which
 * moves the hole down to a leaf along the larger children and then sifts the
 * last element up from there), so `data` ends up in the same layout as with
 * the standard calls. The layout matters: the SQ8 rerank reads its candidate
 * queue in layout order (HybridQuery::finish). They are written out, and
 * force-inlined with replace_top(), because they run in the search loop: the
 * build has no LTO, and GCC's inline budget of the search's translation unit
 * (inline-unit-growth) left the std:: calls out of line.
 */
template <typename Compare>
struct BFCTHeap {
    using value_type = std::pair<float, idx_t>;
    std::vector<value_type> data;

    void clear() { data.clear(); }
    void reserve(size_t n) { data.reserve(n); }
    bool empty() const { return data.empty(); }
    size_t size() const { return data.size(); }
    const value_type& top() const { return data.front(); }
    __attribute__((always_inline)) void push(const value_type& value) {
        data.push_back(value);
        sift_up(data.data(), data.size() - 1, value);
    }
    __attribute__((always_inline)) void pop() {
        const size_t n = data.size();
        if (n > 1) {
            // std::pop_heap: the last element fills the root's hole.
            value_type* const first = data.data();
            const value_type value = first[n - 1];
            first[n - 1] = first[0];
            adjust_down(first, n - 1, value);
        }
        data.pop_back();
    }
    /** pop() then push(value) with one sift-down from the root instead of a
     * sift-down and a sift-up. The heap holds the same pairs afterwards, so
     * top() and the order of later pops are those of pop() + push(), but the
     * layout of `data` may differ: use it only on a heap that is read through
     * top() and pop() alone (not through `data`). Requires a non-empty heap. */
    __attribute__((always_inline)) void replace_top(const value_type& value) {
        const Compare comp;
        value_type* const first = data.data();
        const size_t n = data.size();
        size_t hole = 0;
        for (;;) {
            size_t child = 2 * hole + 1;
            if (child >= n) {
                break;
            }
            // The child that belongs above the other.
            if (child + 1 < n && comp(first[child], first[child + 1])) {
                ++child;
            }
            if (!comp(value, first[child])) {
                break;
            }
            first[hole] = first[child];
            hole = child;
        }
        first[hole] = value;
    }

private:
    // std::__push_heap with topIndex 0: move `value` up from `hole`.
    __attribute__((always_inline)) static void sift_up(value_type* first, size_t hole, const value_type& value) {
        const Compare comp;
        while (hole > 0) {
            const size_t parent = (hole - 1) / 2;
            if (!comp(first[parent], value)) {
                break;
            }
            first[hole] = first[parent];
            hole = parent;
        }
        first[hole] = value;
    }
    // std::__adjust_heap from the root over `len` elements: move the hole at 0
    // down to a leaf along the larger child (the right one unless it is less
    // than the left one), then sift `value` up from there.
    __attribute__((always_inline)) static void adjust_down(value_type* first, size_t len, const value_type& value) {
        const Compare comp;
        size_t hole = 0;
        size_t child = 0;
        while (child < (len - 1) / 2) {
            child = 2 * (child + 1);
            if (comp(first[child], first[child - 1])) {
                --child;
            }
            first[hole] = first[child];
            hole = child;
        }
        if ((len & 1) == 0 && child == (len - 2) / 2) {
            child = 2 * (child + 1);
            first[hole] = first[child - 1];
            hole = child - 1;
        }
        sift_up(first, hole, value);
    }
};

/// Max-heap: the farthest accepted candidate is on top, so it is the one evicted
/// when a nearer vector arrives at full capacity.
using BFCTCandidateQueue = BFCTHeap<std::less<std::pair<float, idx_t>>>;
/// Min-heap of (score, node) pairs. The search's own reserve queue is a
/// BFCTNodeQueue; this one is kept for the probes that reimplement the search.
using BFCTReserveQueue = BFCTHeap<std::greater<std::pair<float, idx_t>>>;

/** A node the search may visit, by its score: 8 bytes instead of the 16 of a
 * (float, idx_t) pair, as node IDs fit in 32 bits (BFCTNodeLinks::first_child;
 * write() checks the node count). Ordered as the pair would be: by score, then
 * by node ID, so the order is total and every candidate of a query is unique. */
struct BFCTNodeCandidate {
    float score;
    uint32_t node_id;
};

// std::pair's operator< on (score, node_id).
__attribute__((always_inline)) inline bool operator<(const BFCTNodeCandidate& a, const BFCTNodeCandidate& b) {
    return a.score < b.score || (!(b.score < a.score) && a.node_id < b.node_id);
}

/** Min-heap of the nodes the beam did not expand (the reserve queue of the
 * search), 4-ary: half the height of a binary heap, and the 4 children of a
 * slot are 32 contiguous bytes. The candidates are unique and totally ordered,
 * so top() and the order of the pops are those of any min-heap of them. */
struct BFCTNodeQueue {
    std::vector<BFCTNodeCandidate> data;

    void clear() { data.clear(); }
    bool empty() const { return data.empty(); }
    size_t size() const { return data.size(); }
    const BFCTNodeCandidate& top() const { return data.front(); }
    __attribute__((always_inline)) void push(const BFCTNodeCandidate& value) {
        data.push_back(value);
        BFCTNodeCandidate* const heap = data.data();
        size_t hole = data.size() - 1;
        while (hole > 0) {
            const size_t parent = (hole - 1) / 4;
            if (!(value < heap[parent])) {
                break;
            }
            heap[hole] = heap[parent];
            hole = parent;
        }
        heap[hole] = value;
    }
    __attribute__((always_inline)) void pop() {
        const BFCTNodeCandidate last = data.back();
        data.pop_back();
        const size_t n = data.size();
        if (n == 0) {
            return;
        }
        BFCTNodeCandidate* const heap = data.data();
        size_t hole = 0;
        for (;;) {
            const size_t first = 4 * hole + 1;
            if (first >= n) {
                break;
            }
            const size_t end = first + 4 < n ? first + 4 : n;
            size_t best = first;
            for (size_t c = first + 1; c < end; ++c) {
                if (heap[c] < heap[best]) {
                    best = c;
                }
            }
            if (!(heap[best] < last)) {
                break;
            }
            heap[hole] = heap[best];
            hole = best;
        }
        heap[hole] = last;
    }
};

/** Working set of one search thread.
 *
 * A thread reuses one instance for every query it handles: begin_query() only
 * clears the containers, so the per-query allocation of the beam, the reserve
 * queue and the candidate queue happens once instead of n times. The instance
 * is thread_local in search_bfct_hybrid(), so the reuse also spans calls
 * (a one-query-per-call caller allocates only on its first call).
 */
struct BFCTSearchScratch {
    std::vector<BFCTNodeCandidate> active_nodes; // beam front of the current level
    std::vector<BFCTNodeCandidate> next_nodes;   // scored children of that level
    std::vector<idx_t> beam_leaves;              // leaves the beam selected
    BFCTNodeQueue reserve_nodes;
    BFCTCandidateQueue result_queue;
    BFCTCandidateQueue rerank_candidates;
    BFCTCandidateQueue exact_results;
    std::vector<float> centered_query;
    // Entry masks of the leaf filter (evaluate_leaf_node); grown to the largest
    // leaf seen, never shrunk.
    std::vector<uint64_t> leaf_mask;

    void begin_query(size_t result_capacity) {
        active_nodes.clear();
        next_nodes.clear();
        beam_leaves.clear();
        reserve_nodes.clear();
        result_queue.clear();
        rerank_candidates.clear();
        exact_results.clear();
        // One extra slot: maybe_add_candidate pushes before evicting.
        result_queue.reserve(result_capacity + 1);
    }
};

bool maybe_add_candidate(
        BFCTCandidateQueue& result_queue,
        size_t result_capacity,
        float dist,
        idx_t id);

void write_topk_results(
        BFCTCandidateQueue& result_queue,
        idx_t k,
        float* out_distances,
        idx_t* out_labels);

/** Outcome of scanning one leaf node during a filtered search. */
struct BFCTLeafEvalResult {
    bool updated = false;         // candidate queue accepted a new vector
    bool has_exact_match = false; // at least one vector passed the strict filter
    int64_t data_dists_count = 0; // number of query-to-vector distances computed
    // Partial-dimension rejection only: entries of data_dists_count scored on
    // every dimension (the others were dropped after the first partial_dims).
    int64_t full_dists_count = 0;
};

/** Scan one leaf node: skip tombstones, apply the strict attribute filter and
 * update the candidate queue with external vector IDs. Shared by every BFCT
 * search variant so that the leaf semantics stay in one place. The search
 * calls the same implementation with the SIMD level resolved once per call;
 * this entry point resolves it on every call. */
BFCTLeafEvalResult evaluate_leaf_node(
        const BFCTNode& leaf,
        const float* query,
        int d,
        const BFCTDNFPredicate& dnf,
        const BFCTAttributeSchema& schema,
        size_t result_capacity,
        BFCTCandidateQueue& result_queue);

} // namespace faiss

#endif // FAISS_IMPL_BFCT_SEARCH_SCRATCH_H
