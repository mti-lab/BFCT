/*
 * Copyright (c) 2026 The BFCT Authors.
 *
 * This source code is licensed under the MIT license found in the
 * LICENSE file in the root directory of this source tree.
 */

#include <faiss/impl/bfct/Tree.h>

#include <faiss/impl/bfct/KernelHooks.h>

#include <algorithm>
#include <cinttypes>
#include <cmath>

#include <faiss/impl/FaissAssert.h>
#include <faiss/impl/bfct/LeafScan-inl.h>
#include <faiss/impl/bfct/SearchScratch.h>
#include <faiss/impl/bfct/NodeTest-inl.h>
#include <faiss/impl/bfct/PartialRejection.h>
#include <faiss/impl/bfct/SearchPhaseTiming-inl.h>
#include <faiss/impl/bfct/TreeHelpers-inl.h>
#include <faiss/utils/distances.h>
#include <faiss/utils/prefetch.h>
#include <faiss/utils/simd_impl/bfct_dispatch.h>

namespace faiss {

using namespace bfct_internal;

namespace {

void fill_zero_stats(BFCTSearchStats* stats, idx_t n) {
    if (!stats) {
        return;
    }
    int64_t* counters[] = {
            stats->visited_nodes,
            stats->visited_leaf_nodes,
            stats->centroid_dists_count,
            stats->data_dists_count,
            stats->full_dists_count,
            stats->pruned_nodes,
            stats->beam_visited_nodes,
            stats->beam_visited_leaf_nodes,
            stats->backtrack_visited_nodes,
            stats->backtrack_visited_leaf_nodes,
            stats->early_terminated,
            stats->termination_phase,
            stats->summary_fallbacks,
    };
    for (int64_t* counter : counters) {
        if (counter) {
            std::fill_n(counter, n, 0);
        }
    }
#ifdef BFCT_PROFILE_PHASES
    if (stats->phase_ticks) {
        std::fill_n(stats->phase_ticks, n * kBFCTNumSearchPhases, 0);
    }
#endif
}

} // anonymous namespace

// ---------------------------------------------------------------------------
// Shared search helpers
// ---------------------------------------------------------------------------

bool maybe_add_candidate(
        BFCTCandidateQueue& result_queue,
        size_t result_capacity,
        float dist,
        idx_t id) {
    if (result_capacity == 0) {
        return false;
    }
    if (result_queue.size() < result_capacity) {
        result_queue.push({dist, id});
        return true;
    }
    if (dist < result_queue.top().first) {
        result_queue.pop();
        result_queue.push({dist, id});
        return true;
    }
    return false;
}

void write_topk_results(
        BFCTCandidateQueue& result_queue,
        idx_t k,
        float* out_distances,
        idx_t* out_labels) {
    if (k <= 0) {
        return;
    }
    std::fill_n(out_distances, k, HUGE_VALF);
    std::fill_n(out_labels, k, -1);

    while (result_queue.size() > (size_t)k) {
        result_queue.pop();
    }
    // Left-align valid results and keep sentinels only at the tail.
    const size_t result_count = std::min((size_t)k, result_queue.size());
    for (size_t i = result_count; i > 0; --i) {
        out_distances[i - 1] = result_queue.top().first;
        out_labels[i - 1] = result_queue.top().second;
        result_queue.pop();
    }
}

static void prefetch_leaf_payload(const BFCTNode& node, bool compressed) {
    // The first touch of a leaf misses once per section of its block. Only
    // the head of each section is requested: the columns and the coordinate
    // entries are read sequentially, and the hardware prefetcher follows the
    // stream once it has started.
    const BFCTLeafStorage& leaf = node.leaf;
    if (leaf.empty()) {
        return;
    }
    prefetch_L2(leaf.deleted_data());
    if (leaf.num_numerical() > 0) {
        prefetch_L2(leaf.numeric_column(0));
    }
    if (leaf.label_columns() > 0) {
        prefetch_L2(leaf.label_column(0));
    }
    if (const void* labels = leaf.label_prefetch_address()) {
        prefetch_L2(labels);
    }
    prefetch_L2(leaf.ids_data());
    const char* coords = reinterpret_cast<const char*>(compressed ? static_cast<const void*>(leaf.codes_data()) : static_cast<const void*>(leaf.coords_data()));
    prefetch_L2(coords);
    prefetch_L2(coords + 64);
}

const char* bfct_search_phase_name(int phase) {
    switch (phase) {
        case kBFCTPhaseTotal:
            return "total";
        case kBFCTPhaseNodeFilter:
            return "node_filter";
        case kBFCTPhaseCentroidScore:
            return "centroid_score";
        case kBFCTPhaseLeafFilter:
            return "leaf_filter";
        case kBFCTPhaseLeafScan:
            return "leaf_scan";
        case kBFCTPhaseReserveQueue:
            return "reserve_queue";
        default:
            FAISS_THROW_FMT("unknown BFCT search phase %d", phase);
    }
}

bool bfct_phase_profiling_enabled() {
    return kProfilePhases;
}

const char* bfct_phase_clock_name() {
#ifdef BFCT_PHASE_CLOCK_TSC
    return "tsc";
#else
    return "steady_clock_ns";
#endif
}

BFCTLeafEvalResult evaluate_leaf_node(
        const BFCTNode& leaf,
        const float* query,
        int d,
        const BFCTDNFPredicate& dnf,
        const BFCTAttributeSchema& schema,
        size_t result_capacity,
        BFCTCandidateQueue& result_queue) {
    std::vector<uint64_t> mask_buffer;
    return evaluate_leaf_node_impl(
            leaf, query, d, dnf, schema, result_capacity, result_queue,
            detail::bfct_select_kernels(), mask_buffer);
}

bool node_satisfies_dnf(
        const uint64_t* node_bitmap,
        const BFCTDNFPredicate& dnf,
        const BFCTAttributeSchema& schema,
        const uint64_t* node_summary) {
    return node_satisfies_dnf_impl(
            node_bitmap,
            node_summary,
            dnf,
            static_cast<size_t>(schema.total_bitmap_words()),
            detail::bfct_select_kernels());
}

// ---------------------------------------------------------------------------
// Search
// ---------------------------------------------------------------------------

namespace {

/** The search parameters as the query engine reads them: BFCTSearchParams
 * with every rule resolved for this index, metric and k (resolve_search_params). */
struct ResolvedSearchParams {
    int beam_width = 0;
    int patience = 0;         // 0: the EfSearch rule
    int ef_search = 0;        // EfSearch: the queue capacity
    float stop_gamma = 0.0f;  // 0: no cap
    int rerank_k = 0;         // SQ8 with the patience rule: the candidates (>= k)
    float ip_score_coef = 0.0f;
    float patience_row_ref = 0.0f;
    float patience_row_exp = 0.0f;
    bool partial_reject = false; // whether the search rejects (bfct_partial_reject_applies)
    float partial_z = 0.0f;      // the margin of the rejection (bfct_partial_z)
};

/** Per-query search counters.
 *
 * run_hybrid_query is instantiated once with CollectStats = false, where every
 * update below is compiled away, and once with true. Splitting the two keeps
 * the counter increments and the register pressure they cause out of the
 * search path when the caller did not ask for statistics.
 */
struct QueryCounters {
    int64_t visited_nodes = 0;
    int64_t visited_leaf_nodes = 0;
    int64_t centroid_dists = 0;
    int64_t data_dists = 0;
    int64_t pruned_nodes = 0;
    int64_t beam_visited_nodes = 0;
    int64_t beam_visited_leaf_nodes = 0;
    int64_t backtrack_visited_nodes = 0;
    int64_t backtrack_visited_leaf_nodes = 0;
    int64_t early_terminated = 0;
    // 0: not terminated, 1: beam phase, 2: backtrack phase
    int64_t termination_phase = 0;
    int64_t summary_fallbacks = 0;
    int64_t full_dists = 0;
#ifdef BFCT_PROFILE_PHASES
    // Per-phase time (BFCTSearchPhase).
    int64_t phase_ticks[kBFCTNumSearchPhases] = {};
#endif
};

#ifdef BFCT_PROFILE_PHASES
/** Publishes one query's phase buffer to current_phase_ticks() (for the leaf
 * scan) while the query runs. */
struct PhaseBufferBinding {
    explicit PhaseBufferBinding(int64_t* ticks) {
        t_phase_ticks = ticks;
    }
    ~PhaseBufferBinding() {
        t_phase_ticks = nullptr;
    }
    PhaseBufferBinding(const PhaseBufferBinding&) = delete;
    PhaseBufferBinding& operator=(const PhaseBufferBinding&) = delete;
};
#endif

/** Search of one query: a beam traversal that collects leaves and reserve nodes,
 * a scan of those leaves, then best-first backtracking over the reserve nodes.
 *
 * The template parameters select one specialized search loop per mode, so that a
 * loop carries no branch of the modes it does not serve. `scratch` belongs to the
 * calling thread and is reused across its queries; the query clears it before use
 * and leaves its capacity untouched. Every member function is force-inlined: this
 * object only names the state of what is one loop.
 *
 * With NoLeafBitmap (the schema tests leaves from their entries) a leaf child takes the
 * leaf entry test instead, and an internal node's bitmap is the entry of its child
 * block. Otherwise the node test is the two-stage one when the index has a bitmap
 * summary and some condition of `dnf` uses it, else the one-stage one.
 */
template <bool CollectStats, bool NoLeafBitmap, bool Patience, bool SQ8, bool IP>
class HybridQuery {
public:
    HybridQuery(
            const BFCTTree& tree,
            const float* q,
            idx_t k,
            const BFCTDNFPredicate& dnf,
            const ResolvedSearchParams& params,
            BFCTSearchScratch& scratch,
            const detail::BFCTKernels& kernels,
            QueryCounters& counters)
            : tree(tree),
              q(q),
              k(k),
              dnf(dnf),
              params(params),
              scratch(scratch),
              kernels(kernels),
              counters(counters),
              nodes(tree.nodes),
              node_links(tree.node_links),
              schema(tree.attribute_schema),
              d(tree.d),
              beam_width(params.beam_width),
              // The patience rule keeps only the k best entries: "updated" then
              // means "the top k changed", which is what the rule counts.
              result_capacity(Patience ? static_cast<size_t>(k) : static_cast<size_t>(params.ef_search)),
              candidate_capacity(
                      Patience ? static_cast<size_t>(params.rerank_k) : result_capacity),
              separate_candidates(SQ8 && Patience && candidate_capacity > result_capacity),
              result_read_by_pops(!SQ8 || separate_candidates),
              bitmap_words(tree.bitmap_words()),
              block_width(static_cast<uint32_t>(std::max(tree.K, 1))),
              block_shift((block_width & (block_width - 1)) == 0 ? __builtin_ctz(block_width) : -1),
              bitmap_arena(tree.bitmap_arena.data()),
              summary_words(tree.summary_words()),
              summary_arena(tree.summary_arena.data()),
              coarse_words(tree.coarse_words()),
              coarse_arena(tree.coarse_arena.data()),
              use_summary(summary_words > 0 && dnf.summary_any),
              coarse_internal(NoLeafBitmap && schema.num_coarse_words() > 0),
              ip_bonus(tree.ip_bonus_arena.data()),
              use_cap(Patience && params.stop_gamma > 0.0f),
              result_queue(scratch.result_queue),
              reserve_nodes(scratch.reserve_nodes) {}

    BFCT_ALWAYS_INLINE void run(float* out_distances, idx_t* out_labels) {
        // Phase timing rides on the statistics path: a caller that does not ask
        // for statistics gets the untimed code even in a profiling build.
#ifdef BFCT_PROFILE_PHASES
        phase_ticks = Profile ? counters.phase_ticks : nullptr;
        const PhaseBufferBinding phase_binding(phase_ticks);
#endif
        PhaseScope<Profile> total_timer(phase_ticks, kBFCTPhaseTotal);
        prepare_query();
        beam_phase();
        const bool stopped = scan_beam_leaves();
        if (!stopped) {
            backtrack_phase();
        }
        finish(out_distances, out_labels);
    }

private:
    // Phase timing is only on in a statistics run of a profiling build.
    static constexpr bool Profile = CollectStats && kProfilePhases;

    BFCT_ALWAYS_INLINE void prepare_query() {
        scratch.begin_query(result_capacity);
        // Inner product: the score of a node is -(q.c + a |q| bonus), and an entry's
        // SQ8 distance -(q.min + sum of q[j] scale[j] code[j]). The per-query
        // constants are computed once, here.
        if constexpr (IP) {
            ip_bonus_scale =
                    params.ip_score_coef * std::sqrt(fvec_inner_product(q, q, static_cast<size_t>(d)));
        }
        if constexpr (SQ8) {
            scratch.centered_query.resize(d);
            if constexpr (IP) {
                for (int j = 0; j < d; ++j) scratch.centered_query[j] = q[j] * tree.sq8.scale[j];
                sq8_offset = fvec_inner_product(q, tree.sq8.min.data(), static_cast<size_t>(d));
            } else {
                // L2: |q' - s c|^2 = |q'|^2 + sum_j (s_j c_j)^2 - sum_j (2 q'_j s_j) c_j with
                // q' = q - min; the middle term is the entry's SQ8 norm.
                double offset = 0.0;
                for (int j = 0; j < d; ++j) {
                    const float centered = q[j] - tree.sq8.min[j];
                    scratch.centered_query[j] = 2.0f * centered * tree.sq8.scale[j];
                    offset += static_cast<double>(centered) * static_cast<double>(centered);
                }
                sq8_offset = static_cast<float>(offset);
            }
            // The heap never holds more entries than the index has, so a huge
            // rerank_k (up to INT_MAX) must not size the reservation.
            if (separate_candidates) {
                scratch.rerank_candidates.reserve(
                        std::min(candidate_capacity, static_cast<size_t>(tree.ntotal)) + 1);
            }
            scratch.exact_results.reserve(static_cast<size_t>(k) + 1);
            if constexpr (Patience) {
                if (params.partial_reject) prepare_partial_scan();
            }
        }
    }

    // Per-query constants of the partial-dimension rejection.
    void prepare_partial_scan() {
        const size_t d1 = static_cast<size_t>(tree.partial_dims);
        const size_t dr = static_cast<size_t>(d) - d1;
        const float* min = tree.sq8.min.data();
        partial_scan.d1 = d1;
        if constexpr (IP) {
            partial_scan.off1 = fvec_inner_product(q, min, d1);
            partial_scan.off2 = fvec_inner_product(q + d1, min + d1, dr);
            partial_scan.q1 = std::sqrt(fvec_inner_product(q, q, d1));
            partial_scan.qr = std::sqrt(fvec_inner_product(q + d1, q + d1, dr));
            partial_scan.zf = params.partial_z / std::sqrt(static_cast<float>(dr));
        } else {
            partial_scan.q1 = fvec_L2sqr(q, min, d1);
            partial_scan.qr = fvec_L2sqr(q + d1, min + d1, dr);
            const float margin = 1.0f + params.partial_z / std::sqrt(static_cast<float>(d1));
            partial_scan.kappa = static_cast<float>(d1) / static_cast<float>(d) * margin * margin;
        }
        partial_scan.thr_queue = separate_candidates ? &scratch.rerank_candidates : &result_queue;
        partial_scan.thr_capacity = separate_candidates ? candidate_capacity : result_capacity;
        use_partial = true;
    }

    // Whether the node test keeps `node_id`.
    BFCT_ALWAYS_INLINE bool node_passes_test(idx_t node_id) {
        PhaseScope<Profile> timer(phase_ticks, kBFCTPhaseNodeFilter);
        int64_t* const fallbacks = CollectStats ? &counters.summary_fallbacks : nullptr;
        const uint64_t* node_bitmap;
        if constexpr (NoLeafBitmap) {
            const BFCTNodeLinks links = node_links[static_cast<size_t>(node_id)];
            if (links.child_count == 0) {
                return summary_coarse_node_test(
                        nodes[static_cast<size_t>(node_id)].leaf,
                        nullptr,
                        summary_arena + static_cast<size_t>(node_id) * summary_words,
                        coarse_arena + static_cast<size_t>(node_id) * coarse_words,
                        dnf,
                        schema,
                        kernels,
                        true,
                        fallbacks);
            }
            node_bitmap = bitmap_arena + child_block_index(links.first_child) * bitmap_words;
            if (coarse_internal) {
                return summary_coarse_node_test(
                        nodes[static_cast<size_t>(node_id)].leaf,
                        node_bitmap,
                        summary_arena + static_cast<size_t>(node_id) * summary_words,
                        coarse_arena + static_cast<size_t>(node_id) * coarse_words,
                        dnf,
                        schema,
                        kernels,
                        true,
                        fallbacks);
            }
        } else {
            node_bitmap = bitmap_arena + static_cast<size_t>(node_id) * bitmap_words;
        }
        if (use_summary) {
            return two_stage_node_test(
                    node_bitmap,
                    summary_arena + static_cast<size_t>(node_id) * summary_words,
                    dnf,
                    bitmap_words,
                    kernels,
                    fallbacks);
        }
        return one_stage_node_test(node_bitmap, dnf, bitmap_words, kernels);
    }

    // BFCTTree::child_block_index() without its 64-bit division by a run-time K
    // (one per internal node test): a shift when K is a power of two (K = 16 by
    // default), else a 32-bit division. Node IDs fit in 32
    // bits (BFCTNodeLinks::first_child), and an internal node's first child is
    // at least 1, so the result is the same.
    BFCT_ALWAYS_INLINE size_t child_block_index(uint32_t first_child) const {
        const uint32_t offset = first_child - 1;
        return block_shift >= 0 ? offset >> block_shift : offset / block_width;
    }

    BFCT_ALWAYS_INLINE bool satisfies_filter(idx_t node_id) {
        const bool ok = node_passes_test(node_id);
        if (CollectStats && !ok) {
            counters.pruned_nodes++;
        }
        return ok;
    }

    BFCT_ALWAYS_INLINE float compute_node_score(idx_t node_id) {
        PhaseScope<Profile> timer(phase_ticks, kBFCTPhaseCentroidScore);
        if (CollectStats) {
            counters.centroid_dists++;
        }
        if constexpr (IP) {
            return -(kernels.fvec_inner_product(q, tree.centroid_of(node_id), static_cast<size_t>(d)) +
                     ip_bonus_scale * ip_bonus[static_cast<size_t>(node_id)]);
        } else {
            return kernels.fvec_L2sqr(q, tree.centroid_of(node_id), static_cast<size_t>(d));
        }
    }

    BFCT_ALWAYS_INLINE BFCTLeafEvalResult evaluate_leaf(const BFCTNode& node) {
        const BFCTLeafEvalResult result = evaluate_leaf_node_impl<SQ8, IP>(
                node, SQ8 ? scratch.centered_query.data() : q, d, dnf, schema, result_capacity, result_queue,
                kernels, scratch.leaf_mask,
                separate_candidates ? &scratch.rerank_candidates : nullptr, candidate_capacity, sq8_offset,
                use_partial ? &partial_scan : nullptr, result_read_by_pops);
        if (CollectStats) {
            counters.data_dists += result.data_dists_count;
            counters.full_dists += result.full_dists_count;
        }
        return result;
    }

    // Stopping rule (BFCTSearchParams). The original rule stops at the first
    // leaf with a matching entry that leaves the candidate queue unchanged; the
    // patience rule stops at the patience-th such leaf in an entry. Leaves
    // without a matching entry never count.
    BFCT_ALWAYS_INLINE bool leaf_stops_search(const BFCTLeafEvalResult& r) {
        if (!r.has_exact_match) {
            return false;
        }
        if constexpr (Patience) {
            if (r.updated) {
                stale_leaves = 0.0f;
            } else {
                stale_leaves += stale_leaf_weight(r.data_dists_count);
            }
            return stale_leaves >= static_cast<float>(params.patience);
        } else {
            return !r.updated;
        }
    }

    // Weight of a stale leaf in the patience rule (BFCTSearchParams::patience_row_ref):
    // 1, or (m / r0)^exp for a leaf with m > r0 distances (never below 1). While
    // the weighting is off the float sum is an exact integer count up to 2^24
    // stale leaves, far more than a search visits.
    BFCT_ALWAYS_INLINE float stale_leaf_weight(int64_t dists) const {
        if (params.patience_row_ref > 0.0f) {
            const float m = static_cast<float>(dists) / params.patience_row_ref;
            if (m > 1.0f) {
                return std::max(1.0f, std::pow(m, params.patience_row_exp));
            }
        }
        return 1.0f;
    }

    // Distance cap of the patience rule: stop_gamma times the current k-th
    // distance, +inf until k entries are known. The k-th distance only shrinks,
    // so a node above the cap stays above it for the rest of the search.
    // An L2 distance is never below 0, but the expanded SQ8 one (evaluate_leaf_node_impl)
    // can round below it when k entries are (near) copies of the query; the k-th
    // distance is then taken as 0, so the cap does not turn negative and drop the
    // nodes at distance 0. The leaf distances themselves are
    // not clamped: their order still ranks the rerank candidates.
    BFCT_ALWAYS_INLINE float score_cap() const {
        if (result_queue.size() < static_cast<size_t>(k)) {
            return HUGE_VALF;
        }
        const float kth = result_queue.top().first;
        if constexpr (IP) {
            return params.stop_gamma * kth;
        } else {
            return params.stop_gamma * std::max(kth, 0.0f);
        }
    }

    BFCT_ALWAYS_INLINE void count_beam_visit() {
        if (CollectStats) {
            counters.visited_nodes++;
            counters.beam_visited_nodes++;
        }
    }

    BFCT_ALWAYS_INLINE void count_beam_leaf() {
        if (CollectStats) {
            counters.visited_leaf_nodes++;
            counters.beam_visited_leaf_nodes++;
        }
    }

    BFCT_ALWAYS_INLINE void record_stop(int64_t phase) {
        if (CollectStats) {
            counters.early_terminated = 1;
            counters.termination_phase = phase;
        }
    }

    // Walk down level by level: the beam_width best children of the level go on,
    // the other children wait in the reserve queue, and leaves are collected.
    BFCT_ALWAYS_INLINE void beam_phase() {
        std::vector<BFCTNodeCandidate>& active_nodes = scratch.active_nodes;
        std::vector<BFCTNodeCandidate>& next_nodes = scratch.next_nodes;
        std::vector<idx_t>& beam_leaves = scratch.beam_leaves;

        const idx_t root_id = tree.root_id;
        if (satisfies_filter(root_id)) {
            const float root_dist = compute_node_score(root_id);
            active_nodes.push_back({root_dist, static_cast<uint32_t>(root_id)});
        }
        while (!active_nodes.empty()) {
            next_nodes.clear();

            for (const auto& active : active_nodes) {
                const idx_t node_id = static_cast<idx_t>(active.node_id);
                const BFCTNodeLinks links = node_links[static_cast<size_t>(node_id)];
                count_beam_visit();
                if (links.child_count == 0) {
                    count_beam_leaf();
                    beam_leaves.push_back(node_id);
                    continue;
                }
                const idx_t first_child = static_cast<idx_t>(links.first_child);
                for (uint32_t child_idx = 0; child_idx < links.child_count; ++child_idx) {
                    const idx_t child_id = first_child + static_cast<idx_t>(child_idx);
                    if (satisfies_filter(child_id)) {
                        const float dist = compute_node_score(child_id);
                        next_nodes.push_back({dist, static_cast<uint32_t>(child_id)});
                    }
                }
            }

            // Only the `beam_width` nearest children have to be in order: the rest
            // go straight into the reserve heap, which re-sorts them anyway. The
            // (distance, id) pairs are unique, so the selected prefix and its order
            // are the same as under a full sort.
            const size_t ordered = std::min(next_nodes.size(), static_cast<size_t>(beam_width));
            std::partial_sort(next_nodes.begin(), next_nodes.begin() + ordered, next_nodes.end());
            active_nodes.clear();

            int selected = 0;
            for (const auto& candidate : next_nodes) {
                const idx_t node_id = static_cast<idx_t>(candidate.node_id);
                if (selected < beam_width) {
                    ++selected;
                    if (node_links[static_cast<size_t>(node_id)].child_count == 0) {
                        count_beam_visit();
                        count_beam_leaf();
                        beam_leaves.push_back(node_id);
                    } else {
                        active_nodes.push_back(candidate);
                    }
                } else {
                    PhaseScope<Profile> timer(phase_ticks, kBFCTPhaseReserveQueue);
                    reserve_nodes.push(candidate);
                }
            }
        }
    }

    // Scan the leaves the beam selected, in order. Returns whether the stopping
    // rule ended the search. The whole list is known here, so each leaf's payload
    // is requested one leaf ahead of its scan (the node records themselves first,
    // since the payload addresses live in them).
    BFCT_ALWAYS_INLINE bool scan_beam_leaves() {
        const std::vector<idx_t>& beam_leaves = scratch.beam_leaves;
        for (idx_t leaf_id : beam_leaves) {
            prefetch_L2(&nodes[leaf_id]);
        }
        for (size_t li = 0; li < beam_leaves.size(); ++li) {
            const BFCTNode& leaf = nodes[beam_leaves[li]];
            if (li + 1 < beam_leaves.size()) {
                prefetch_leaf_payload(nodes[beam_leaves[li + 1]], SQ8);
            }
            const BFCTLeafEvalResult leaf_eval = evaluate_leaf(leaf);
            if (leaf_stops_search(leaf_eval)) {
                record_stop(1);
                return true;
            }
        }
        return false;
    }

    // Consume the reserve queue best-first by score.
    BFCT_ALWAYS_INLINE void backtrack_phase() {
        // Set when the cap leaves a child out of the queue: if the queue then
        // runs dry, the cap (not the tree) ended the search.
        bool cap_dropped_child = false;
        bool search_terminated = false;
        while (!search_terminated && !reserve_nodes.empty()) {
            if (use_cap && reserve_nodes.top().score > score_cap()) {
                // The queue is ordered by score, so every node left is above the cap.
                record_stop(2);
                break;
            }
            const auto candidate = [&]() BFCT_ALWAYS_INLINE {
                PhaseScope<Profile> timer(phase_ticks, kBFCTPhaseReserveQueue);
                const auto top = reserve_nodes.top();
                reserve_nodes.pop();
                return top;
            }();
            const idx_t node_id = static_cast<idx_t>(candidate.node_id);
            const BFCTNodeLinks links = node_links[static_cast<size_t>(node_id)];
            if (CollectStats) {
                counters.visited_nodes++;
                counters.backtrack_visited_nodes++;
            }
            if (links.child_count == 0) {
                if (CollectStats) {
                    counters.visited_leaf_nodes++;
                    counters.backtrack_visited_leaf_nodes++;
                }
                // Scanning a leaf never pushes onto the reserve queue, so its top
                // is exactly the node processed next. Warm it if it is a leaf.
                if (!reserve_nodes.empty()) {
                    const idx_t next_id = static_cast<idx_t>(reserve_nodes.top().node_id);
                    if (node_links[static_cast<size_t>(next_id)].child_count == 0) {
                        prefetch_leaf_payload(nodes[next_id], SQ8);
                    }
                }
                const BFCTLeafEvalResult leaf_eval = evaluate_leaf(nodes[node_id]);
                if (leaf_stops_search(leaf_eval)) {
                    search_terminated = true;
                    record_stop(2);
                }
                continue;
            }

            const idx_t first_child = static_cast<idx_t>(links.first_child);
            const float cap = use_cap ? score_cap() : HUGE_VALF;
            for (uint32_t child_idx = 0; child_idx < links.child_count; ++child_idx) {
                const idx_t child_id = first_child + static_cast<idx_t>(child_idx);
                if (satisfies_filter(child_id)) {
                    const float dist = compute_node_score(child_id);
                    // A child above the cap would only end the search when it
                    // reached the top of the queue; leave it out instead.
                    if (dist > cap) {
                        cap_dropped_child = true;
                        continue;
                    }
                    PhaseScope<Profile> timer(phase_ticks, kBFCTPhaseReserveQueue);
                    reserve_nodes.push({dist, static_cast<uint32_t>(child_id)});
                }
            }
        }
        // A queue drained after the cap left children out is a cap stop, the same
        // as if those children had been queued and hit the top-of-queue check.
        if (CollectStats && cap_dropped_child && counters.early_terminated == 0) {
            record_stop(2);
        }
    }

    // Write the k best entries; with SQ8, by the exact distances of the candidates.
    BFCT_ALWAYS_INLINE void finish(float* out_distances, idx_t* out_labels) {
        if constexpr (SQ8) {
            const auto& candidates = separate_candidates ? scratch.rerank_candidates : result_queue;
            for (const auto& candidate : candidates.data) {
                const idx_t id = candidate.second;
                const BFCTVectorLocation loc = tree.vector_to_loc[static_cast<size_t>(id)];
                const float* entry = nodes[static_cast<size_t>(loc.node_id)].leaf.coords(loc.entry_idx);
                const float dist = [&] {
                    if constexpr (IP) return -kernels.fvec_inner_product(q, entry, static_cast<size_t>(d));
                    else return kernels.fvec_L2sqr(q, entry, static_cast<size_t>(d));
                }();
                maybe_add_candidate(scratch.exact_results, static_cast<size_t>(k), dist, id);
            }
            write_topk_results(scratch.exact_results, k, out_distances, out_labels);
        } else {
            write_topk_results(result_queue, k, out_distances, out_labels);
        }
    }

    const BFCTTree& tree;
    const float* const q;
    const idx_t k;
    const BFCTDNFPredicate& dnf;
    const ResolvedSearchParams& params;
    BFCTSearchScratch& scratch;
    const detail::BFCTKernels& kernels;
    QueryCounters& counters;
    int64_t* phase_ticks = nullptr;

    const std::vector<BFCTNode>& nodes;
    const std::vector<BFCTNodeLinks>& node_links;
    const BFCTAttributeSchema& schema;
    const int d;
    const int beam_width;
    const size_t result_capacity;
    const size_t candidate_capacity;
    const bool separate_candidates;
    // Whether the result queue is read through top() and pop() alone, so that
    // the leaf scan may evict with replace_top() (BFCTQueueGate). Not with SQ8
    // without separate candidates: finish() then reranks the result queue in
    // its layout order.
    const bool result_read_by_pops;

    const size_t bitmap_words;
    const uint32_t block_width; // K, the slots of a child block
    const int block_shift;      // log2(K) when K is a power of two, else -1
    const uint64_t* const bitmap_arena;
    const size_t summary_words;
    const uint64_t* const summary_arena;
    const size_t coarse_words;
    const uint64_t* const coarse_arena;
    const bool use_summary;
    // Internal nodes of a leaf-entries schema with coarse words take the leaf
    // entry test's summary and coarse steps too (summary_coarse_node_test).
    const bool coarse_internal;

    const float* const ip_bonus;
    float ip_bonus_scale = 0.0f;
    // The per-query constant of an SQ8 distance: q.min (IP) or |q - min|^2 (L2).
    float sq8_offset = 0.0f;
    const bool use_cap;
    float stale_leaves = 0.0f; // weighted count of stale leaves (patience rule)
    BFCTPartialScan partial_scan; // params.experimental.partial_reject (prepare_partial_scan)
    bool use_partial = false;

    BFCTCandidateQueue& result_queue;
    BFCTNodeQueue& reserve_nodes;
};

template <bool CollectStats, bool NoLeafBitmap, bool Patience, bool SQ8 = false, bool IP = false>
void run_hybrid_query(
        const BFCTTree& tree,
        const float* q,
        idx_t k,
        const BFCTDNFPredicate& dnf,
        const ResolvedSearchParams& params,
        BFCTSearchScratch& scratch,
        const detail::BFCTKernels& kernels,
        float* out_distances,
        idx_t* out_labels,
        QueryCounters& counters) {
    HybridQuery<CollectStats, NoLeafBitmap, Patience, SQ8, IP> query(
            tree, q, k, dnf, params, scratch, kernels, counters);
    query.run(out_distances, out_labels);
}

// Copy one query's counters to entry `qi` of every requested stats buffer.
void store_query_stats(BFCTSearchStats* stats, idx_t qi, const QueryCounters& counters) {
    if (stats->visited_nodes) stats->visited_nodes[qi] = counters.visited_nodes;
    if (stats->visited_leaf_nodes) stats->visited_leaf_nodes[qi] = counters.visited_leaf_nodes;
    if (stats->centroid_dists_count) stats->centroid_dists_count[qi] = counters.centroid_dists;
    if (stats->data_dists_count) stats->data_dists_count[qi] = counters.data_dists;
    if (stats->pruned_nodes) stats->pruned_nodes[qi] = counters.pruned_nodes;
    if (stats->beam_visited_nodes) stats->beam_visited_nodes[qi] = counters.beam_visited_nodes;
    if (stats->beam_visited_leaf_nodes) stats->beam_visited_leaf_nodes[qi] = counters.beam_visited_leaf_nodes;
    if (stats->backtrack_visited_nodes) stats->backtrack_visited_nodes[qi] = counters.backtrack_visited_nodes;
    if (stats->backtrack_visited_leaf_nodes) stats->backtrack_visited_leaf_nodes[qi] = counters.backtrack_visited_leaf_nodes;
    if (stats->early_terminated) stats->early_terminated[qi] = counters.early_terminated;
    if (stats->termination_phase) stats->termination_phase[qi] = counters.termination_phase;
    if (stats->summary_fallbacks) stats->summary_fallbacks[qi] = counters.summary_fallbacks;
    if (stats->full_dists_count) stats->full_dists_count[qi] = counters.full_dists;
#ifdef BFCT_PROFILE_PHASES
    if (stats->phase_ticks) {
        std::copy_n(counters.phase_ticks, kBFCTNumSearchPhases,
                    stats->phase_ticks + qi * kBFCTNumSearchPhases);
    }
#endif
}

} // anonymous namespace

void BFCTTree::search(
    idx_t n,
    const float* x,
    idx_t k,
    float* distances,
    idx_t* labels,
    const BFCTDNFPredicate* const* predicates,
    size_t predicate_count,
    const BFCTSearchParams& params,
    BFCTSearchStats* stats
) const {
    // First of all checks, so that an index read without its base vectors
    // fails here even when it is empty (root_id == -1).
    if (!has_leaf_coordinates) {
        FAISS_THROW_MSG(
                "BFCT index has no base vectors attached; "
                "call attach_base_vectors() after read() before searching");
    }
    const BFCTSearchExperimentalParams& exp = params.experimental;
    const bool patience = exp.stopping == BFCTStopping::Patience;
    FAISS_THROW_IF_NOT_MSG(
            exp.stopping == BFCTStopping::Patience || exp.stopping == BFCTStopping::EfSearch,
            "Unknown BFCT stopping rule");
    if (params.beam_width <= 0) {
        FAISS_THROW_MSG("beam_width must be > 0");
    }
    if (params.stop_gamma && !(*params.stop_gamma >= 0.0f && std::isfinite(*params.stop_gamma))) {
        FAISS_THROW_MSG("stop_gamma must be finite and >= 0");
    }
    if (!(params.patience_row_ref >= 0.0f) || !std::isfinite(params.patience_row_ref)) {
        FAISS_THROW_MSG("patience_row_ref must be finite and >= 0");
    }
    if (!(exp.patience_row_exp >= 0.0f) || !std::isfinite(exp.patience_row_exp)) {
        FAISS_THROW_MSG("patience_row_exp must be finite and >= 0");
    }
    if (patience) {
        // The patience has no default: it sets the recall (BFCTSearchParams).
        FAISS_THROW_IF_NOT_MSG(params.patience >= 1, "patience is required (>= 1) with the patience rule");
        // The result queue holds the k best entries, so k must be a valid
        // positive capacity.
        FAISS_THROW_IF_NOT_MSG(k > 0, "patience requires k > 0");
    } else {
        FAISS_THROW_IF_NOT_MSG(exp.ef_search >= 0, "ef_search must be >= 0");
        FAISS_THROW_IF_NOT_MSG(params.patience == 0, "patience needs the patience rule (experimental.stopping)");
        FAISS_THROW_IF_NOT_MSG(
                !params.stop_gamma || *params.stop_gamma == 0.0f, "stop_gamma needs the patience rule (experimental.stopping)");
    }
    // Auto only rejects where these hold (bfct_partial_reject_applies).
    if (exp.partial_reject == BFCTPartialReject::On) {
        FAISS_THROW_IF_NOT_MSG(
                leaf_codec == BFCTLeafCodec::SQ8 && !exp.exact_leaf_scan && patience,
                "partial_reject requires the SQ8 leaf scan (not exact_leaf_scan) and the patience rule");
        FAISS_THROW_IF_NOT_MSG(partial_dims > 0, "partial_reject requires set_partial_dims() on the index");
    }
    if (exp.partial_z && !(std::isfinite(*exp.partial_z) && *exp.partial_z >= 0.0f)) {
        FAISS_THROW_MSG("partial_z must be finite and >= 0");
    }
    if (is_ip()) {
        // A cap on -ip has no meaning (the k-th distance can be negative).
        FAISS_THROW_IF_NOT_MSG(
                !params.stop_gamma || *params.stop_gamma == 0.0f,
                "stop_gamma is not available with the inner-product metric");
        FAISS_THROW_IF_NOT_MSG(
                params.ip_score_coef >= 0.0f && std::isfinite(params.ip_score_coef), "ip_score_coef must be finite and >= 0");
    }
    // Every rule resolved once for the call.
    ResolvedSearchParams resolved;
    resolved.beam_width = params.beam_width;
    resolved.patience = patience ? params.patience : 0;
    resolved.ef_search = exp.ef_search > 0 ? exp.ef_search : std::max(static_cast<int>(k), 64);
    resolved.stop_gamma =
            patience ? params.stop_gamma.value_or(bfct_default_stop_gamma(metric_type)) : 0.0f;
    resolved.rerank_k = params.rerank_k.value_or(2 * static_cast<int>(k));
    resolved.ip_score_coef = params.ip_score_coef;
    resolved.patience_row_ref = patience ? params.patience_row_ref : 0.0f;
    resolved.patience_row_exp = exp.patience_row_exp;
    resolved.partial_reject = bfct_partial_reject_applies(params, leaf_codec, partial_dims);
    resolved.partial_z = bfct_partial_z(params, metric_type);
    if (leaf_codec == BFCTLeafCodec::SQ8 && !exp.exact_leaf_scan) {
        FAISS_THROW_IF_NOT_MSG(k > 0, "SQ8 requires k > 0");
        FAISS_THROW_IF_NOT_MSG(!params.rerank_k || *params.rerank_k >= k, "rerank_k must be >= k");
        FAISS_THROW_IF_NOT_MSG(patience || resolved.ef_search >= k, "SQ8 original rule requires ef_search >= k");
    }
    check_predicates(n, predicates, predicate_count);
    if (root_id == -1) {
        std::fill_n(labels, n * k, -1);
        std::fill_n(distances, n * k, HUGE_VALF);
        fill_zero_stats(stats, n);
        return;
    }
    const bool compressed = leaf_codec == BFCTLeafCodec::SQ8 && !params.experimental.exact_leaf_scan;
    const bool shared_predicate = (predicate_count == 1);
    const bool collect_stats = (stats != nullptr);
    // Resolved once per call (not per node); see bfct_dispatch.h.
    const detail::BFCTKernels kernels =
            detail::bfct_select_kernels();
    const bool no_leaf_bitmap = leaves_have_no_bitmap();
    const bool inner_product = is_ip();

    // `parallel` and `for` are split so that each thread binds its scratch
    // once instead of once per query. The scratch is thread_local, so it also
    // outlives the call: a caller that searches one query per call reuses the
    // beam, the queues and the leaf masks of the
    // previous call instead of reallocating and regrowing them every time.
    // begin_query() only clears the containers, so a reused scratch changes
    // nothing but the allocations; every thread (OpenMP or not) has its own.
#pragma omp parallel if(n > 1)
    {
        thread_local BFCTSearchScratch scratch;
#pragma omp for
        for (idx_t qi = 0; qi < n; ++qi) {
            const float* q = &x[qi * d];
            const BFCTDNFPredicate& dnf = *predicates[shared_predicate ? 0 : qi];
            float* out_distances = &distances[qi * k];
            idx_t* out_labels = &labels[qi * k];

            QueryCounters counters;
            // One instantiation per combination of: statistics on / off x leaves
            // with bitmaps / tested from their entries x original / patience
            // stopping rule x float32 / SQ8 entries x L2 / inner product. The L2
            // ones compile no code of the inner product, and vice versa.
            auto run_stop = [&]<bool CollectStats, bool NoLeafBitmap, bool SQ8, bool IP>() {
                if (patience) {
                    run_hybrid_query<CollectStats, NoLeafBitmap, true, SQ8, IP>(
                            *this, q, k, dnf, resolved, scratch, kernels,
                            out_distances, out_labels, counters);
                } else {
                    run_hybrid_query<CollectStats, NoLeafBitmap, false, SQ8, IP>(
                            *this, q, k, dnf, resolved, scratch, kernels,
                            out_distances, out_labels, counters);
                }
            };
            auto run_codec = [&]<bool CollectStats, bool NoLeafBitmap, bool SQ8>() {
                if (inner_product) run_stop.template operator()<CollectStats, NoLeafBitmap, SQ8, true>();
                else run_stop.template operator()<CollectStats, NoLeafBitmap, SQ8, false>();
            };
            auto run = [&]<bool CollectStats, bool NoLeafBitmap>() {
                if (compressed) run_codec.template operator()<CollectStats, NoLeafBitmap, true>();
                else run_codec.template operator()<CollectStats, NoLeafBitmap, false>();
            };
            if (collect_stats) {
                if (no_leaf_bitmap) {
                    run.template operator()<true, true>();
                } else {
                    run.template operator()<true, false>();
                }
                store_query_stats(stats, qi, counters);
            } else if (no_leaf_bitmap) {
                run.template operator()<false, true>();
            } else {
                run.template operator()<false, false>();
            }
        }
    }
}

} // namespace faiss
