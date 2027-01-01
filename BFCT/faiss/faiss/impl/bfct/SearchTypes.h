/*
 * Copyright (c) 2026 The BFCT Authors.
 *
 * This source code is licensed under the MIT license found in the
 * LICENSE file in the root directory of this source tree.
 */

#ifndef FAISS_IMPL_BFCT_SEARCH_TYPES_H
#define FAISS_IMPL_BFCT_SEARCH_TYPES_H

#include <cstddef>
#include <cstdint>
#include <optional>

#include <faiss/MetricType.h>

namespace faiss {

/// BFCTSearchExperimentalParams::partial_reject: whether the search uses the
/// partial-dimension rejection.
enum class BFCTPartialReject : uint8_t {
    Off,  // never
    On,   // always (the search throws where it cannot)
    Auto, // where it can (bfct_partial_reject_applies)
};

/// BFCTSearchExperimentalParams::stopping: the stopping rule of the search.
enum class BFCTStopping : uint8_t {
    Patience, // stop after `patience` stale leaves (BFCTSearchParams::patience)
    EfSearch, // the original rule: a queue of ef_search entries (research only)
};

/// The distance cap of the patience rule that an unset
/// BFCTSearchParams::stop_gamma takes: 1.75 for L2, none (0) for the
/// inner product, which has no cap.
constexpr float bfct_default_stop_gamma(MetricType metric) {
    return metric == METRIC_INNER_PRODUCT ? 0.0f : 1.75f;
}

/** Search statistics output buffers. */
struct BFCTSearchStats {
    int64_t* visited_nodes = nullptr;
    int64_t* visited_leaf_nodes = nullptr;
    int64_t* centroid_dists_count = nullptr;
    int64_t* data_dists_count = nullptr;
    int64_t* pruned_nodes = nullptr;

    int64_t* beam_visited_nodes = nullptr;
    int64_t* beam_visited_leaf_nodes = nullptr;
    int64_t* backtrack_visited_nodes = nullptr;
    int64_t* backtrack_visited_leaf_nodes = nullptr;

    int64_t* early_terminated = nullptr;
    int64_t* termination_phase = nullptr;
    // Attribute conditions of the node test that the bitmap summary could not
    // decide, so that bitmap words were read: the words of the open buckets. In a
    // schema whose leaves have no bitmap (summary_coarse_node_test) only the
    // conditions that the summary and the coarse words both leave open count, for
    // the leaves (which then scan their entries) and, with coarse words, for the
    // internal nodes (which then read [prune_word_lo, prune_word_hi]). 0 when no
    // attribute has a summary.
    int64_t* summary_fallbacks = nullptr;
    // Leaf entries scored on every dimension: data_dists_count less the entries
    // that the partial-dimension rejection dropped (partial_reject).
    int64_t* full_dists_count = nullptr;

    // Per-phase time of each query, kBFCTNumSearchPhases entries per query
    // (query qi at phase_ticks[qi * kBFCTNumSearchPhases + phase]). Written
    // only by a build with BFCT_PROFILE_PHASES (bfct_phase_profiling_enabled());
    // any other build leaves the buffer untouched.
    int64_t* phase_ticks = nullptr;
};

/** Research settings of one filtered search (BFCTSearchParams::experimental). */
struct BFCTSearchExperimentalParams {
    // The stopping rule. EfSearch is the original rule: a candidate queue of
    // ef_search entries, and the search stops at the first leaf that holds a
    // matching entry but does not change that queue. In practice that collects
    // about ef_search matching entries, so the leaves visited scale with
    // ef_search / selectivity.
    // BFCTSearchParams::patience, stop_gamma and patience_row_ref belong to the
    // patience rule: with EfSearch, a patience or a stop_gamma above 0 throws,
    // and patience_row_ref is unused.
    BFCTStopping stopping = BFCTStopping::Patience;
    // EfSearch only: the candidate queue capacity (>= 0; 0: max(k, 64)).
    int ef_search = 0;
    // Exponent of the stale-leaf weight of the patience rule (finite, >= 0).
    // Unused while BFCTSearchParams::patience_row_ref = 0.
    float patience_row_exp = 0.3f;
    // SQ8 ablation: exact distances in the leaves; rerank_k is ignored.
    bool exact_leaf_scan = false;
    // Partial-dimension rejection. SQ8 leaves (not
    // exact_leaf_scan), the patience rule, and an index whose leaves keep
    // partial norms (IndexBFCT::set_partial_dims, d1 dimensions) only. An entry
    // is scored on its first d1 dimensions first, and dropped when even a
    // margin of partial_z cannot bring it past the threshold, the worst entry
    // of the full rerank queue (or of the result queue without one):
    //   inner product: p + |q_r| |x_r| (c + partial_z / sqrt(d - d1)) < s_th,
    //     p the prefix score, c = p / (|q_1| |x_1|) clamped to [-1, 1];
    //   L2: delta_1 d / d1 > delta_th (1 + partial_z / sqrt(d1))^2,
    //     delta_1 the prefix distance (ADSampling's test).
    // Dropped entries count in data_dists_count (and in the patience weight).
    // Meant for vectors in a randomly rotated basis (IndexBFCTPreTransform).
    // Auto rejects wherever the conditions above hold and is silent elsewhere,
    // so an index rejects as soon as it keeps partial norms; On requires them
    // (the search throws otherwise). See bfct_partial_reject_applies
    // (PartialRejection.h).
    BFCTPartialReject partial_reject = BFCTPartialReject::Auto;
    // Finite, >= 0. Unset: the metric's default (bfct_default_partial_z: 2 for
    // L2, 3 for the inner product).
    std::optional<float> partial_z;
};

/** Parameters of one filtered search (search_bfct_hybrid). `patience` has no
 * default: it depends on the target recall and must be set.
 *
 * Stopping rule (experimental.stopping, default Patience). The result queue
 * holds only the k best entries, and the search stops once `patience`
 * consecutive leaves with a matching entry left the top k unchanged (leaves
 * without a matching entry do not count); k must be > 0. `stop_gamma > 0`
 * adds a distance cap: the backtracking stops when the nearest node left in
 * the reserve queue scores above stop_gamma * (current k-th distance);
 * children above the cap are not queued at all, which changes no result
 * because the k-th distance never grows (a queue that drains after such a
 * drop is still reported as a cap stop, termination_phase 2). Both rules are
 * approximate: neither bounds the distance of the vectors left unvisited.
 *
 * `patience_row_ref > 0` weights the stale leaves: a leaf that leaves the top
 * k unchanged after m distances counts
 * max(1, (m / patience_row_ref)^experimental.patience_row_exp) instead of 1,
 * so a search whose leaves hold many matching entries (a high selectivity)
 * stops after fewer leaves. Leaves with at most patience_row_ref matching
 * entries count 1 as before; patience_row_ref = 0 is the unweighted rule.
 */
struct BFCTSearchParams {
    int beam_width = 32; // beam width W of the first phase (> 0)
    // The patience rule's stale leaves (>= 1). It has no default: 0 (unset)
    // throws, unless experimental.stopping is EfSearch.
    int patience = 0;
    // Distance cap of the patience rule (finite, >= 0; 0: off). Unset:
    // bfct_default_stop_gamma(metric). A value above 0 throws with the inner
    // product.
    std::optional<float> stop_gamma;
    // SQ8 with the patience rule: the approximate candidates reranked with
    // exact distances (>= k). Unset: 2 * k. The EfSearch rule reranks its
    // ef_search queue; leaves without SQ8 and experimental.exact_leaf_scan
    // ignore the field.
    std::optional<int> rerank_k;
    // Inner-product metric only: the coefficient a of the node score
    // q.c + a |q| sigma_u sqrt(2 ln n_u) (finite, >= 0).
    float ip_score_coef = 0.7f;
    // Weighted patience: the denominator r0 of the leaf weight (finite, >= 0;
    // 0: off).
    float patience_row_ref = 16.0f;
    BFCTSearchExperimentalParams experimental;
};

/** Search phases timed by a build with BFCT_PROFILE_PHASES
 *. Every phase except Total is a sum of disjoint
 * intervals inside Total; what Total holds beyond their sum is the beam
 * bookkeeping (partial_sort, the level loop), the leaf prefetches, the result
 * write-out and the cost of the timer reads themselves.
 *
 * The unit is the x86 time-stamp counter (steady_clock nanoseconds on other
 * architectures). A timer read costs 20-40 cycles and the search takes
 * several hundred of them per query, so the values are meant to be read as
 * shares of Total, not as absolute times. */
enum BFCTSearchPhase : int {
    kBFCTPhaseTotal = 0,        // the whole query
    kBFCTPhaseNodeFilter,       // node_satisfies_dnf on each child / the root
    kBFCTPhaseCentroidScore,    // query-to-centroid distance (+ the inner-product bonus)
    kBFCTPhaseLeafFilter,       // leaf_filter_mask: tombstones + DNF over the entries
    kBFCTPhaseLeafScan,         // distances of the passing entries + candidate queue
    kBFCTPhaseReserveQueue,     // push / top / pop of the reserve heap
    kBFCTNumSearchPhases
};

/// Name of a phase ("total", "node_filter", ...), for column headers.
const char* bfct_search_phase_name(int phase);
/// Whether this build times the search phases (compiled with BFCT_PROFILE_PHASES).
bool bfct_phase_profiling_enabled();
/// Clock behind the phase times: "tsc" (x86 time-stamp counter) or "steady_clock_ns".
const char* bfct_phase_clock_name();

} // namespace faiss

#endif // FAISS_IMPL_BFCT_SEARCH_TYPES_H
