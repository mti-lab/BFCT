/*
 * Copyright (c) 2026 The BFCT Authors.
 *
 * This source code is licensed under the MIT license found in the
 * LICENSE file in the root directory of this source tree.
 */

#ifndef FAISS_IMPL_BFCT_LEAF_SCAN_INL_H
#define FAISS_IMPL_BFCT_LEAF_SCAN_INL_H

// The leaf filter and the leaf scan of the search. They sit in a header so that
// the search loop, the only links caller, compiles them in its own translation
// unit (the build has no LTO).

#include <algorithm>
#include <cstddef>
#include <cmath>
#include <cstdint>
#include <vector>

#include <faiss/impl/bfct/Predicate.h>
#include <faiss/impl/bfct/SearchPhaseTiming-inl.h>
#include <faiss/impl/bfct/SearchScratch.h>
#include <faiss/impl/bfct/Tree.h>
#include <faiss/impl/bfct/TreeHelpers-inl.h>
#include <faiss/utils/distances.h>
#include <faiss/utils/prefetch.h>
#include <faiss/utils/simd_impl/bfct_dispatch.h>

namespace faiss {
namespace bfct_internal {
// Internal linkage on purpose: the compiler can then specialize these functions
// for their few call sites (constant arguments, unused parameters), which a
// function shared across translation units would not get.
namespace {

inline size_t leaf_mask_words(size_t entries) {
    return (entries + 63) / 64;
}

// The entry mask of every entry of an n-entry leaf (no bit at or past n).
inline void all_entries_mask(size_t n, uint64_t* out) {
    const size_t words = leaf_mask_words(n);
    for (size_t word_idx = 0; word_idx < words; ++word_idx) {
        out[word_idx] = ~uint64_t(0);
    }
    if (n % 64 != 0) {
        out[words - 1] = (uint64_t(1) << (n % 64)) - 1;
    }
}

/** The leaf-level DNF filter: write into `pass` the entries of `leaf` that are
 * live and satisfy `dnf` exactly, as a bitmask (entry i at bit i % 64 of
 * pass[i / 64]). This is the only leaf filter implementation. `pass` is the
 * exact mask whatever the result (vector_filter_mask reads it).
 *
 * Each (term, active attribute) condition is one kernel call over one column
 * of the leaf, producing the mask of the entries that meet it; the DNF is then
 * folded word by word: AND within a term, OR across terms. `work` must hold
 * 3 * leaf_mask_words(n) words. Returns whether any entry passes.
 *
 * A leaf without tombstones (tombstone_count() == 0, every static index) does
 * not read its tombstone flags: its live mask is every entry. A one-term DNF,
 * the usual query, writes its first condition straight into `pass` and ANDs
 * the others (and the live mask, when the leaf has tombstones) into it.
 */
bool leaf_filter_mask(
        const BFCTLeafStorage& leaf,
        const BFCTDNFPredicate& dnf,
        const BFCTAttributeSchema& schema,
        const detail::BFCTKernels& kernels,
        uint64_t* pass,
        uint64_t* work) {
    const size_t n = leaf.size();
    const size_t mask_words = leaf_mask_words(n);
    uint64_t* live = work;
    uint64_t* term_mask = work + mask_words;
    uint64_t* cond = work + 2 * mask_words;
    const bool has_tombstones = leaf.tombstone_count() != 0;
    // The lambdas below run once per leaf (condition_mask once per condition)
    // in the search's hot path, so they are force-inlined: GCC otherwise
    // outlines condition_mask.
    auto live_mask = [&](uint64_t* out) BFCT_ALWAYS_INLINE {
        if (has_tombstones) {
            kernels.leaf_zero_byte_mask(leaf.deleted_data(), n, out);
        } else {
            all_entries_mask(n, out);
        }
    };
    auto any_bit = [&](const uint64_t* mask) BFCT_ALWAYS_INLINE {
        uint64_t any = 0;
        for (size_t word_idx = 0; word_idx < mask_words; ++word_idx) {
            any |= mask[word_idx];
        }
        return any != 0;
    };
    if (dnf.num_terms == 0) {
        live_mask(pass);
        return any_bit(pass);
    }

    const size_t num_attrs = static_cast<size_t>(dnf.num_attrs);
    const size_t num_numeric = static_cast<size_t>(schema.num_numerical());
    const size_t label_words = static_cast<size_t>(schema.total_cat_words());
    // The mask of the entries that meet condition (term, attr_idx), into `out`.
    auto condition_mask = [&](size_t term, size_t attr_idx, uint64_t* out) BFCT_ALWAYS_INLINE {
        const size_t active_index = term * num_attrs + attr_idx;
        const BFCTAttributeSpec& spec = schema.spec(static_cast<int>(attr_idx));
        const size_t slot = static_cast<size_t>(spec.value_slot);
        if (spec.kind == BFCTAttrKind::Numerical) {
            // The value must lie in one of the term's intervals.
            const size_t j = term * num_numeric + slot;
            const uint32_t begin = dnf.range_offset[j];
            const uint32_t end = dnf.range_offset[j + 1];
            if (spec.value_type == BFCTValueType::Int32) {
                // Both the column and the bounds are int32 cells.
                kernels.leaf_int32_range_mask(
                        reinterpret_cast<const int32_t*>(leaf.numeric_column(slot)), n,
                        reinterpret_cast<const int32_t*>(dnf.ranges.data() + begin),
                        (end - begin) / 2, out);
            } else {
                kernels.leaf_range_mask(
                        leaf.numeric_column(slot), n, dnf.ranges.data() + begin,
                        (end - begin) / 2, out);
            }
        } else if (spec.label_column >= 0) {
            // A Bitmap attribute: the dense kernels over its bit columns.
            // Only the words from the first to the last nonzero word of the
            // condition's mask are read: a zero word can neither give an
            // existence condition a match nor a superset condition a missing
            // label. add_labels rejects an empty set, so a mask without a
            // nonzero word comes only from a hand-made predicate: no label to
            // hold (no entry) or to miss (every entry).
            const uint64_t* need = &dnf.cat_masks[term * label_words + slot];
            const size_t words = static_cast<size_t>(spec.cat_words);
            size_t first = 0;
            while (first < words && need[first] == 0) ++first;
            const bool any_mode = dnf.label_match[active_index] == kBFCTMatchAny;
            if (first == words) {
                if (any_mode) {
                    std::fill_n(out, mask_words, uint64_t(0));
                } else {
                    all_entries_mask(n, out);
                }
                return;
            }
            size_t last = words - 1;
            while (need[last] == 0) --last;
            const uint64_t* cols = leaf.label_column(static_cast<size_t>(spec.label_column) + first);
            if (any_mode) {
                // existence / OR: the vector has at least one of the labels
                kernels.leaf_any_mask(cols, leaf.capacity(), last - first + 1, need + first, n, out);
            } else {
                // superset / AND: the vector has every label
                kernels.leaf_all_mask(cols, leaf.capacity(), last - first + 1, need + first, n, out);
            }
        } else {
            // A Lists attribute. existence / OR: the vector has at least one
            // of the labels; superset / AND: the vector has every label. Both
            // over the leaf's inverted lists (BFCTLeafStorage::label_match_mask).
            const uint32_t range_begin = dnf.cat_label_range_offset[active_index];
            const uint32_t range_end = dnf.cat_label_range_offset[active_index + 1];
            leaf.label_match_mask(
                    dnf.label_match[active_index] == kBFCTMatchAny, dnf.cat_label_ranges.data() + range_begin,
                    (range_end - range_begin) / 2, out);
        }
    };
    // dst &= src; whether any bit is left.
    auto and_into = [&](uint64_t* dst, const uint64_t* src) BFCT_ALWAYS_INLINE {
        uint64_t any = 0;
        for (size_t word_idx = 0; word_idx < mask_words; ++word_idx) {
            dst[word_idx] &= src[word_idx];
            any |= dst[word_idx];
        }
        return any != 0;
    };

    if (dnf.num_terms == 1) {
        bool written = false; // pass holds the AND of the conditions so far
        for (size_t attr_idx = 0; attr_idx < num_attrs; ++attr_idx) {
            if (!dnf.attr_active[attr_idx]) {
                continue;
            }
            bool any;
            if (!written) {
                condition_mask(0, attr_idx, pass);
                written = true;
                any = any_bit(pass);
            } else {
                condition_mask(0, attr_idx, cond);
                any = and_into(pass, cond);
            }
            if (!any) {
                return false; // pass is all zero
            }
        }
        if (!written) {
            // A term without conditions: every live entry.
            live_mask(pass);
            return any_bit(pass);
        }
        if (has_tombstones) {
            live_mask(cond);
            return and_into(pass, cond);
        }
        return true;
    }

    live_mask(live);
    std::fill_n(pass, mask_words, uint64_t(0));
    for (int term_idx = 0; term_idx < dnf.num_terms; ++term_idx) {
        const size_t term = static_cast<size_t>(term_idx);
        uint64_t term_has_match = 0;
        for (size_t word_idx = 0; word_idx < mask_words; ++word_idx) {
            term_mask[word_idx] = live[word_idx];
            term_has_match |= live[word_idx];
        }
        for (size_t attr_idx = 0; attr_idx < num_attrs && term_has_match != 0; ++attr_idx) {
            if (!dnf.attr_active[term * num_attrs + attr_idx]) {
                continue;
            }
            condition_mask(term, attr_idx, cond);
            term_has_match = and_into(term_mask, cond) ? 1 : 0;
        }
        // OR over terms; stop once every live entry has passed.
        bool all_live_pass = true;
        for (size_t word_idx = 0; word_idx < mask_words; ++word_idx) {
            pass[word_idx] |= term_mask[word_idx];
            all_live_pass = all_live_pass && pass[word_idx] == live[word_idx];
        }
        if (all_live_pass) {
            break;
        }
    }
    return any_bit(pass);
}

// How far ahead of the scan the leaf loop prefetches the passing entries: about
// this many bytes of entries in flight (16 cache lines), and at least one entry.
constexpr size_t kBFCTEntryPrefetchBytes = 1024;

inline size_t bfct_prefetch_ahead_entries(size_t entry_bytes) {
    return std::max<size_t>(1, kBFCTEntryPrefetchBytes / std::max<size_t>(1, entry_bytes));
}

// Ascending positions of the set bits of an entry mask, one per next() call;
// -1 once the mask is exhausted.
struct BFCTMaskCursor {
    const uint64_t* mask;
    size_t words;
    size_t word_idx = 0;
    uint64_t bits;

    BFCTMaskCursor(const uint64_t* mask_, size_t words_)
            : mask(mask_), words(words_), bits(words_ ? mask_[0] : 0) {}

    BFCT_ALWAYS_INLINE ptrdiff_t next() {
        while (bits == 0) {
            if (++word_idx >= words) {
                word_idx = words;
                return -1;
            }
            bits = mask[word_idx];
        }
        const ptrdiff_t i = static_cast<ptrdiff_t>(word_idx * 64 + static_cast<size_t>(lowest_bit(bits)));
        bits &= bits - 1;
        return i;
    }
};

// Prefetch the cache lines of the `bytes` bytes at `p` into L1.
inline void prefetch_entry_bytes(const void* p, size_t bytes) {
    // Every line from the one holding the first byte to the one holding the
    // last (an entry need not start on a line boundary).
    const uintptr_t first = reinterpret_cast<uintptr_t>(p) & ~uintptr_t(63);
    const uintptr_t last = reinterpret_cast<uintptr_t>(p) + bytes - 1;
    for (uintptr_t line = first; line <= last; line += 64) prefetch_L1(reinterpret_cast<const void*>(line));
}

// Per-query constants of the partial-dimension rejection
// (BFCTSearchParams::experimental.partial_reject), set up by the search. The entry norms
// are the leaf's (BFCTLeafStorage::partial_norms).
struct BFCTPartialScan {
    size_t d1 = 0;
    // Inner product: q.min over the first d1 / the other dimensions, and |q_1|,
    // |q_r|. L2: |q'_1|^2 and |q'_r|^2 of q' = q - min (off1, off2 unused).
    float off1 = 0.0f, off2 = 0.0f;
    float q1 = 0.0f, qr = 0.0f;
    float zf = 0.0f;    // inner product: partial_z / sqrt(d - d1)
    float kappa = 0.0f; // L2: (d1 / d) (1 + partial_z / sqrt(d1))^2
    // Whose worst entry is the threshold, and from which size on.
    const BFCTCandidateQueue* thr_queue = nullptr;
    size_t thr_capacity = 0;
};

/** The admission test of maybe_add_candidate() on one queue, with the
 * queue's state held in locals for the leaf loop: `open` while the queue has
 * room (every distance is admitted, as maybe_add_candidate pushes it), else
 * `worst` = top().first (a distance is admitted iff it is strictly smaller).
 * A capacity of 0 admits nothing. The leaf loop reads an entry's ID and
 * touches the heap only for the admitted distances, which at full capacity
 * are a small part of the rows scanned.
 *
 * `replace` lets add() evict with replace_top() (one sift-down) instead of
 * pop() + push(). The queue then holds the same pairs, but `data` may be laid
 * out differently, so it is set only for a queue that is read through top()
 * and pop() alone. The SQ8 rerank (HybridQuery::finish) reads its candidate
 * queue through `data`, in layout order, and keeps the first of two equal
 * exact distances: that queue must keep the layout of pop() + push(). */
struct BFCTQueueGate {
    BFCTCandidateQueue& queue;
    const size_t capacity;
    const bool replace;
    bool open = false;
    float worst = 0.0f;

    BFCTQueueGate(BFCTCandidateQueue& queue_, size_t capacity_, bool replace_)
            : queue(queue_), capacity(capacity_), replace(replace_) {
        refresh();
    }

    BFCT_ALWAYS_INLINE void refresh() {
        if (capacity == 0) {
            open = false;
            worst = -HUGE_VALF;
            return;
        }
        open = queue.size() < capacity;
        worst = open ? 0.0f : queue.top().first;
    }
    BFCT_ALWAYS_INLINE bool admits(float dist) const {
        return open || dist < worst;
    }
    // Add an admitted distance (admits(dist) holds).
    BFCT_ALWAYS_INLINE void add(float dist, idx_t id) {
        if (open) {
            queue.push({dist, id});
        } else if (replace) {
            queue.replace_top({dist, id});
        } else {
            queue.pop();
            queue.push({dist, id});
        }
        refresh();
    }
};

/** evaluate_leaf_node() with the SIMD level already resolved into `kernels`
 * and a caller-owned mask buffer, so that the search resolves the level once
 * per call and allocates nothing per leaf.
 *
 * Two steps: the filter builds the mask of the passing entries over the columns
 * of the leaf, then one loop computes the distance of each passing entry and
 * updates the candidate queue right away. The second step keeps the
 * "distance -> queue update" of one entry next to the load of the next entry
 * (splitting them into two passes costs more than it saves), and visits the entries in ascending order, the same order as
 * an entry-by-entry scan, so the results are identical.
 *
 * With `candidates` (the SQ8 rerank candidates, capacity above
 * result_capacity), both queues receive the same distances from the start of
 * the query, so the result queue holds a subset of the candidate queue and
 * its worst distance is at most the candidate queue's: a distance that the
 * candidate queue does not admit is not admitted by the result queue either,
 * and the loop skips the second test. `result_read_by_pops` says that the
 * caller reads `result_queue` through top() and pop() alone (BFCTQueueGate).
 *
 * A BFCT_PROFILE_PHASES build times the two steps into
 * kBFCTPhaseLeafFilter / kBFCTPhaseLeafScan of the current query's phase
 * buffer (current_phase_ticks(); null outside a timed search).
 */
template <bool SQ8 = false, bool IP = false>
BFCTLeafEvalResult evaluate_leaf_node_impl(
        const BFCTNode& node,
        const float* query,
        int d,
        const BFCTDNFPredicate& dnf,
        const BFCTAttributeSchema& schema,
        size_t result_capacity,
        BFCTCandidateQueue& result_queue,
        const detail::BFCTKernels& kernels,
        std::vector<uint64_t>& mask_buffer,
        BFCTCandidateQueue* candidates = nullptr,
        size_t candidate_capacity = 0,
        float sq8_offset = 0.0f,
        const BFCTPartialScan* partial = nullptr,
        bool result_read_by_pops = false) {
    BFCTLeafEvalResult result;
    const BFCTLeafStorage& leaf = node.leaf;
    const size_t n = leaf.size();
    if (n == 0) {
        return result;
    }
    const size_t mask_words = leaf_mask_words(n);
    if (mask_buffer.size() < 4 * mask_words) {
        mask_buffer.resize(4 * mask_words);
    }
    uint64_t* pass = mask_buffer.data();
    int64_t* const phase_ticks = current_phase_ticks();
    const bool any_pass = [&] {
        PhaseScope<kProfilePhases> timer(phase_ticks, kBFCTPhaseLeafFilter);
        return leaf_filter_mask(leaf, dnf, schema, kernels, pass, pass + mask_words);
    }();
    if (!any_pass) {
        return result;
    }
    result.has_exact_match = true;
    PhaseScope<kProfilePhases> timer(phase_ticks, kBFCTPhaseLeafScan);
    // The filter has already fixed every entry the loop will read, so the entry
    // (SQ8 codes or float32 coordinates) a few passing entries ahead is
    // prefetched (bfct_prefetch_ahead_entries). The entries of a leaf are not in
    // cache (the SQ8 codes of a million 128-dimensional entries take 128 MB), and
    // when the filter skips entries the hardware prefetcher loses the stream, so
    // each entry would otherwise wait for its own miss. A second cursor walks the
    // same mask ahead of the scan; it only issues prefetches, so the entries,
    // their order and the distances are unchanged.
    // With the partial-dimension rejection, only the prefix that every entry needs.
    const size_t entry_bytes = SQ8 ? (partial ? partial->d1 : static_cast<size_t>(d))
                                   : static_cast<size_t>(d) * sizeof(float);
    auto entry_address = [&](size_t i) -> const void* {
        if constexpr (SQ8) return leaf.codes(i);
        else return leaf.coords(i);
    };
    BFCTMaskCursor ahead(pass, mask_words);
    for (size_t r = bfct_prefetch_ahead_entries(entry_bytes); r > 0; --r) {
        const ptrdiff_t j = ahead.next();
        if (j < 0) break;
        prefetch_entry_bytes(entry_address(static_cast<size_t>(j)), entry_bytes);
    }

    const bool separate = SQ8 && candidates != nullptr;
    // The candidate queue is read in layout order by the rerank; the result
    // queue only by pops when the caller says so (BFCTQueueGate).
    BFCTQueueGate res_gate(result_queue, result_capacity, result_read_by_pops);
    BFCTQueueGate cand_gate(separate ? *candidates : result_queue, separate ? candidate_capacity : 0, false);

    // Offer one scored entry to the queues (maybe_add_candidate on the
    // candidate queue, then on the result queue).
    auto offer = [&](float dist, size_t i) BFCT_ALWAYS_INLINE {
        if constexpr (SQ8) {
            if (separate) {
                if (!cand_gate.admits(dist)) return;
                const idx_t id = leaf.id(i);
                cand_gate.add(dist, id);
                if (res_gate.admits(dist)) {
                    res_gate.add(dist, id);
                    result.updated = true;
                }
                return;
            }
        }
        if (res_gate.admits(dist)) {
            res_gate.add(dist, leaf.id(i));
            result.updated = true;
        }
    };

    // One loop per mode, so that the partial-dimension branch is taken once
    // per leaf instead of once per entry.
    auto scan = [&]<bool Partial>() BFCT_ALWAYS_INLINE {
        // The partial threshold is the worst distance of the queue that the
        // candidates go to (BFCTPartialScan::thr_queue).
        [[maybe_unused]] const BFCTQueueGate& thr_gate = separate ? cand_gate : res_gate;
        for (size_t word_idx = 0; word_idx < mask_words; ++word_idx) {
            uint64_t bits = pass[word_idx];
            while (bits != 0) {
                const size_t i = word_idx * 64 + static_cast<size_t>(lowest_bit(bits));
                bits &= bits - 1;
                {
                    const ptrdiff_t j = ahead.next();
                    if (j >= 0) prefetch_entry_bytes(entry_address(static_cast<size_t>(j)), entry_bytes);
                }
                if constexpr (Partial) {
                    // Score the first d1 dimensions; drop the entry when even an
                    // optimistic rest cannot pass the threshold.
                    result.data_dists_count++;
                    const uint8_t* code = leaf.codes(i);
                    const size_t d1 = partial->d1;
                    const float* norms = leaf.partial_norms() + 2 * i;
                    const float p = kernels.sq8_weighted_sum(query, code, d1);
                    if (!thr_gate.open) {
                        if constexpr (IP) {
                            // p is q_1.x_1 less q_1.min_1; the threshold is a score.
                            const float s1 = partial->off1 + p;
                            const float denom = partial->q1 * norms[0];
                            float cosine = denom > 0.0f ? s1 / denom : 0.0f;
                            cosine = std::min(1.0f, std::max(-1.0f, cosine));
                            if (s1 + partial->qr * norms[1] * (cosine + partial->zf) < -thr_gate.worst) continue;
                        } else {
                            // p = 2 q'_1.y_1, so |q'_1 - y_1|^2 = |q'_1|^2 + |y_1|^2 - p.
                            if (partial->q1 + norms[0] - p > partial->kappa * thr_gate.worst) continue;
                        }
                    }
                    result.full_dists_count++;
                    const float rest = kernels.sq8_weighted_sum(query + d1, code + d1, static_cast<size_t>(d) - d1);
                    const float dist = IP ? -(sq8_offset + p + rest) : sq8_offset + leaf.sq8_norm(i) - (p + rest);
                    offer(dist, i);
                } else {
                    // For SQ8, `query` holds q[j] * scale[j] (IP) or 2 (q[j] - min[j]) scale[j]
                    // (L2), and sq8_offset the per-query constant. With IP the distance
                    // is the negated inner product: smaller is closer, as with L2.
                    const float dist = [&] {
                        if constexpr (SQ8 && IP) return -(sq8_offset + kernels.sq8_weighted_sum(query, leaf.codes(i), d));
                        else if constexpr (SQ8) return sq8_offset + leaf.sq8_norm(i) - kernels.sq8_weighted_sum(query, leaf.codes(i), d);
                        else if constexpr (IP) return -kernels.fvec_inner_product(query, leaf.coords(i), d);
                        else return kernels.fvec_L2sqr(query, leaf.coords(i), d);
                    }();
                    result.data_dists_count++;
                    result.full_dists_count++;
                    offer(dist, i);
                }
            }
        }
    };
    if constexpr (SQ8) {
        if (partial) {
            scan.template operator()<true>();
            return result;
        }
    }
    scan.template operator()<false>();
    return result;
}

} // anonymous namespace
} // namespace bfct_internal
} // namespace faiss

#endif // FAISS_IMPL_BFCT_LEAF_SCAN_INL_H
