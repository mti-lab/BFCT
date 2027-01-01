/*
 * Copyright (c) 2026 The BFCT Authors.
 *
 * This source code is licensed under the MIT license found in the
 * LICENSE file in the root directory of this source tree.
 */

#ifndef FAISS_IMPL_BFCT_NODE_TEST_INL_H
#define FAISS_IMPL_BFCT_NODE_TEST_INL_H

// The node tests of the search. They sit in a header so that the search loop,
// the only links caller, compiles them in its own translation unit (the build has
// no LTO).

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <vector>

#include <faiss/impl/bfct/AttributeSchema.h>
#include <faiss/impl/bfct/LeafStorage.h>
#include <faiss/impl/bfct/Predicate.h>
#include <faiss/impl/bfct/TreeHelpers-inl.h>
#include <faiss/utils/simd_impl/bfct_dispatch.h>

namespace faiss {
namespace bfct_internal {
// Internal linkage on purpose: the compiler can then specialize these functions
// for their few call sites (constant arguments, unused parameters), which a
// function shared across translation units would not get.
namespace {

// Attribute slices at least this many words long go to the SIMD bitmap
// kernels; shorter ones stay on the inline scalar loop. A kernel call is an
// indirect call, which costs more than the one or two words a narrow slice
// (e.g. a 10% interval over bins=1000) usually needs, and below 8 words the
// AVX-512 kernel has no full vector to work on.
constexpr size_t kBFCTSimdMinWords = 8;

// Condition of one attribute over bitmap words [w_lo, w_hi]. label_match 0
// (numerical interval(s), categorical existence): some vector of the subtree
// may match iff the node has any selected bit. label_match 1 (categorical
// superset): the subtree must hold every required label (the node bitmap is
// the OR over the subtree, so this is necessary but not sufficient; leaves
// check exactly). Attributes never share a bitmap word, so the words hold
// only this attribute's bits, and each test stops at the first word that
// decides it.
BFCT_ALWAYS_INLINE inline bool attr_words_pass(
        const uint64_t* node_bitmap,
        const uint64_t* cond,
        uint8_t label_match,
        size_t word_lo,
        size_t word_hi,
        const detail::BFCTKernels& kernels) {
    const size_t span = word_hi - word_lo + 1;
    if (label_match == kBFCTMatchAny) {
        if (span >= kBFCTSimdMinWords) {
            return kernels.intersects(node_bitmap + word_lo, cond + word_lo, span);
        }
        for (size_t word_idx = word_lo; word_idx <= word_hi; ++word_idx) {
            if ((node_bitmap[word_idx] & cond[word_idx]) != 0) {
                return true;
            }
        }
        return false;
    }
    if (span >= kBFCTSimdMinWords) {
        return kernels.covers(node_bitmap + word_lo, cond + word_lo, span);
    }
    for (size_t word_idx = word_lo; word_idx <= word_hi; ++word_idx) {
        if ((~node_bitmap[word_idx] & cond[word_idx]) != 0) {
            return false;
        }
    }
    return true;
}

/** The one-stage node test: every condition reads its bitmap words. Separate from
 * the two-stage test for predicates and schemas that do not use a summary: one test
 * with the summary branches compiled in was measurably slower even where no
 * condition took them (code size in the search loop). */
inline bool one_stage_node_test(
        const uint64_t* node_bitmap,
        const BFCTDNFPredicate& dnf,
        size_t words,
        const detail::BFCTKernels& kernels) {
    if (dnf.num_terms == 0) {
        return true; // no filter
    }
    if (node_bitmap == nullptr) {
        return false;
    }
    prefetch_L1(node_bitmap);

    const size_t num_attrs = static_cast<size_t>(dnf.num_attrs);
    for (int term_idx = 0; term_idx < dnf.num_terms; ++term_idx) {
        const size_t term = static_cast<size_t>(term_idx);
        const uint64_t* or_bm = dnf.or_bitmaps.data() + term * words;
        // Empty without a superset condition (BFCTDNFPredicate::superset_any),
        // and then never read.
        const uint64_t* and_bm = dnf.superset_any ? dnf.and_bitmaps.data() + term * words : nullptr;
        prefetch_L1(or_bm);
        if (dnf.superset_any) {
            prefetch_L1(and_bm);
        }
        bool term_pass = true;
        for (size_t attr_idx = 0; attr_idx < num_attrs; ++attr_idx) {
            if (!dnf.attr_active[term * num_attrs + attr_idx]) {
                continue;
            }
            const size_t active_index = term * num_attrs + attr_idx;
            const int32_t word_lo_i = dnf.prune_word_lo[active_index];
            const int32_t word_hi_i = dnf.prune_word_hi[active_index];
            if (word_lo_i < 0) {
                term_pass = false;
                break;
            }
            const uint8_t mode = dnf.label_match[active_index];
            const uint64_t* cond = mode == kBFCTMatchAny ? or_bm : and_bm;
            const bool attr_pass = attr_words_pass(
                    node_bitmap, cond, mode, static_cast<size_t>(word_lo_i), static_cast<size_t>(word_hi_i), kernels);
            if (!attr_pass) {
                term_pass = false;
                break;
            }
        }
        if (term_pass) {
            return true; // OR over terms: short-circuit
        }
    }
    return false;
}

/** The two-stage node test: conditions with summary_use start from `node_summary`
 * (not null) and read the bitmap only for the buckets it leaves open; the others
 * read their words directly. `fallbacks`, when not null, counts the conditions the
 * summary left open. Not inlined, so that the search loop of summary-free queries
 * carries only a call to it. */
__attribute__((noinline)) bool two_stage_node_test(
        const uint64_t* node_bitmap,
        const uint64_t* node_summary,
        const BFCTDNFPredicate& dnf,
        size_t words,
        const detail::BFCTKernels& kernels,
        int64_t* fallbacks) {
    if (dnf.num_terms == 0) {
        return true; // no filter
    }
    if (node_bitmap == nullptr) {
        return false;
    }
    // When every condition starts from the summary, the bitmap is read only
    // for the buckets it leaves open, so prefetching the bitmap's first line
    // (usually not a word the test needs) would only add memory traffic.
    const bool summary_first = !dnf.bitmap_prefetch;
    if (!summary_first) {
        prefetch_L1(node_bitmap);
    }

    const size_t num_attrs = static_cast<size_t>(dnf.num_attrs);
    for (int term_idx = 0; term_idx < dnf.num_terms; ++term_idx) {
        const size_t term = static_cast<size_t>(term_idx);
        const uint64_t* or_bm = dnf.or_bitmaps.data() + term * words;
        // Empty without a superset condition, and then never read.
        const uint64_t* and_bm = dnf.superset_any ? dnf.and_bitmaps.data() + term * words : nullptr;
        if (!summary_first) {
            prefetch_L1(or_bm);
            if (dnf.superset_any) {
                prefetch_L1(and_bm);
            }
        }
        bool term_pass = true;
        for (size_t attr_idx = 0; attr_idx < num_attrs; ++attr_idx) {
            if (!dnf.attr_active[term * num_attrs + attr_idx]) {
                continue;
            }
            const size_t active_index = term * num_attrs + attr_idx;
            const int32_t word_lo_i = dnf.prune_word_lo[active_index];
            const int32_t word_hi_i = dnf.prune_word_hi[active_index];
            if (word_lo_i < 0) {
                term_pass = false;
                break;
            }
            const size_t word_lo = static_cast<size_t>(word_lo_i);
            const size_t word_hi = static_cast<size_t>(word_hi_i);
            const uint8_t mode = dnf.label_match[active_index];
            const uint64_t* cond = mode == kBFCTMatchAny ? or_bm : and_bm;
            const int32_t slot = dnf.summary_slot[attr_idx];
            bool attr_pass;
            if (slot < 0 || !dnf.summary_use[active_index]) {
                attr_pass = attr_words_pass(node_bitmap, cond, mode, word_lo, word_hi, kernels);
            } else {
                // Two-stage test. Bit j of the
                // summary says whether bucket j of the attribute holds a node
                // bit, and condition bits lie only in the `touch` buckets, so
                // the words of any other bucket cannot decide the test.
                const uint64_t summary = node_summary[slot];
                const uint64_t touch = dnf.summary_touch[active_index];
                uint64_t open;
                if (mode == kBFCTMatchAny) {
                    // A node bit in a bucket made only of condition bits
                    // passes; no node bit in any touched bucket fails.
                    if ((summary & dnf.summary_full[active_index]) != 0) {
                        attr_pass = true;
                        open = 0;
                    } else {
                        open = summary & touch;
                        attr_pass = false;
                    }
                } else {
                    // A required label in a bucket without node bits fails;
                    // otherwise every touched bucket must be checked.
                    open = (touch & ~summary) != 0 ? 0 : touch;
                    attr_pass = open != 0;
                }
                if (open != 0) {
                    if (fallbacks != nullptr) {
                        ++*fallbacks;
                    }
                    // Scan the open buckets only, clipped to [w_lo, w_hi].
                    // label_match 0 passes at the first bucket that
                    // intersects; label_match 1 fails at the first that
                    // misses a label.
                    const size_t bucket = static_cast<size_t>(dnf.summary_bucket_words[attr_idx]);
                    const size_t first_word = static_cast<size_t>(dnf.summary_first_word[attr_idx]);
                    attr_pass = (mode != kBFCTMatchAny);
                    while (open != 0) {
                        const size_t j = static_cast<size_t>(__builtin_ctzll(open));
                        open &= open - 1;
                        const size_t begin = std::max(first_word + j * bucket, word_lo);
                        const size_t end = std::min(first_word + (j + 1) * bucket - 1, word_hi);
                        if (begin > end) {
                            continue;
                        }
                        const bool pass =
                                attr_words_pass(node_bitmap, cond, mode, begin, end, kernels);
                        if (mode == kBFCTMatchAny && pass) {
                            attr_pass = true;
                            break;
                        }
                        if (mode != kBFCTMatchAny && !pass) {
                            attr_pass = false;
                            break;
                        }
                    }
                }
            }
            if (!attr_pass) {
                term_pass = false;
                break;
            }
        }
        if (term_pass) {
            return true; // OR over terms: short-circuit
        }
    }
    return false;
}

// --- The node test of a schema whose leaves have no bitmap ---

// Some live entry of `leaf` holds one of the labels of `need` (`words` label
// words from column `first_column`): categorical existence.
inline bool leaf_entries_have_any_label(
        const BFCTLeafStorage& leaf,
        size_t first_column,
        size_t words,
        const uint64_t* need) {
    return leaf.live_entries_have_any_label(first_column, words, need);
}

// The live entries of `leaf` hold every label of `need` between them (the OR of
// their label words covers it): categorical superset, as the bitmap test.
inline bool leaf_entries_cover_labels(
        const BFCTLeafStorage& leaf,
        size_t first_column,
        size_t words,
        const uint64_t* need) {
    // Reused across calls (no allocation per leaf).
    thread_local std::vector<uint64_t> have;
    have.assign(words, 0);
    leaf.or_live_label_words(first_column, words, have.data());
    for (size_t word_idx = 0; word_idx < words; ++word_idx) {
        if ((~have[word_idx] & need[word_idx]) != 0) {
            return false;
        }
    }
    return true;
}

/** Node test of a leaf that has no bitmap (schemas with
 * BFCTAttributeSchema::leaves_have_no_bitmap). A leaf's bitmap would be the OR of
 * its live entries, so "some bit of the condition is set" is "some live entry
 * meets the condition" (label_match 0) and "every required label is set" is
 * "the live entries hold every required label" (label_match 1): the answer is the
 * one-stage test's on that bitmap, bit for bit.
 *
 * Every condition first tries the leaf's summary (`node_summary`, the same
 * branches as the two-stage test), whatever summary_use says: the summary
 * words of the siblings share a cache line, while the entries are a miss in a
 * separate block. Then the node's coarse
 * words (`node_coarse`, kLeafCoarseWords) decide what they can.
 * Only the conditions both leave open scan the entries, counted in
 * `fallbacks`. With `use_summary` false (tests only) every condition scans
 * the entries.
 *
 * An internal node of such a schema (`node_bitmap` not null; `leaf` is then
 * unused) takes the same summary and coarse steps, its coarse words being
 * those of its bitmap, and reads its bitmap words where they leave a
 * condition open: its bitmap is as wide as the attribute (12.5 KB at
 * bins=100000), so reading it is a miss as well. */
__attribute__((noinline)) bool summary_coarse_node_test(
        const BFCTLeafStorage& leaf,
        const uint64_t* node_bitmap,
        const uint64_t* node_summary,
        const uint64_t* node_coarse,
        const BFCTDNFPredicate& dnf,
        const BFCTAttributeSchema& schema,
        const detail::BFCTKernels& kernels,
        bool use_summary,
        int64_t* fallbacks) {
    if (dnf.num_terms == 0) {
        return true; // no filter
    }
    const size_t num_attrs = static_cast<size_t>(dnf.num_attrs);
    const size_t num_numeric = static_cast<size_t>(schema.num_numerical());
    const size_t label_words = static_cast<size_t>(schema.total_cat_words());
    for (int term_idx = 0; term_idx < dnf.num_terms; ++term_idx) {
        const size_t term = static_cast<size_t>(term_idx);
        bool term_pass = true;
        for (size_t attr_idx = 0; attr_idx < num_attrs && term_pass; ++attr_idx) {
            const size_t active_index = term * num_attrs + attr_idx;
            if (!dnf.attr_active[active_index]) {
                continue;
            }
            if (dnf.prune_word_lo[active_index] < 0) {
                term_pass = false; // no bin of the domain can match
                break;
            }
            const uint8_t mode = dnf.label_match[active_index];
            if (use_summary) {
                const uint64_t summary = node_summary[dnf.summary_slot[attr_idx]];
                const uint64_t touch = dnf.summary_touch[active_index];
                if (mode == kBFCTMatchAny) {
                    if ((summary & dnf.summary_full[active_index]) != 0) {
                        continue; // an entry in a bucket of condition bits only
                    }
                    if ((summary & touch) == 0) {
                        term_pass = false; // no entry in any touched bucket
                        break;
                    }
                } else if ((touch & ~summary) != 0) {
                    term_pass = false; // a required label in an empty bucket
                    break;
                }
                // Then the coarse words (kLeafCoarseWords): a node bit in a
                // coarse bit made only of condition bins passes, none in a
                // touched coarse bit fails; an exact copy (labels, narrow
                // attributes) decides every condition.
                const int32_t c_lo = dnf.coarse_lo.empty() ? -1 : dnf.coarse_lo[active_index];
                if (c_lo >= 0) {
                    const int32_t c_hi = dnf.coarse_hi[active_index];
                    const size_t term_base =
                            term * static_cast<size_t>(schema.num_coarse_words());
                    const uint64_t* c_touch = dnf.coarse_touch.data() + term_base;
                    const uint64_t* entry = node_coarse;
                    if (mode == kBFCTMatchAny) {
                        const uint64_t* c_full = dnf.coarse_full.data() + term_base;
                        bool pass = false;
                        uint64_t open = 0;
                        for (int32_t word_idx = c_lo; word_idx <= c_hi; ++word_idx) {
                            const uint64_t r = entry[word_idx];
                            if ((r & c_full[word_idx]) != 0) {
                                pass = true;
                                break;
                            }
                            open |= r & c_touch[word_idx];
                        }
                        if (pass) {
                            continue;
                        }
                        if (open == 0) {
                            term_pass = false;
                            break;
                        }
                    } else if (schema.spec(static_cast<int>(attr_idx)).coarse_group == 1) {
                        bool missing = false;
                        for (int32_t word_idx = c_lo; word_idx <= c_hi && !missing; ++word_idx) {
                            missing = (c_touch[word_idx] & ~entry[word_idx]) != 0;
                        }
                        if (missing) {
                            term_pass = false;
                            break;
                        }
                        continue;
                    }
                }
            }
            if (fallbacks != nullptr) {
                ++*fallbacks;
            }
            const BFCTAttributeSpec& spec = schema.spec(static_cast<int>(attr_idx));
            const size_t slot = static_cast<size_t>(spec.value_slot);
            bool pass;
            if (node_bitmap != nullptr) {
                const size_t words = static_cast<size_t>(schema.total_bitmap_words());
                const uint64_t* cond =
                        (mode == kBFCTMatchAny ? dnf.or_bitmaps.data() : dnf.and_bitmaps.data()) + term * words;
                pass = attr_words_pass(
                        node_bitmap, cond, mode,
                        static_cast<size_t>(dnf.prune_word_lo[active_index]),
                        static_cast<size_t>(dnf.prune_word_hi[active_index]), kernels);
            } else if (spec.kind == BFCTAttrKind::Numerical) {
                const size_t j = term * num_numeric + slot;
                const uint32_t begin = dnf.bin_range_offset[j];
                const uint32_t end = dnf.bin_range_offset[j + 1];
                pass = kernels.leaf_bins_any(
                        leaf.bin_column(slot), leaf.size(), dnf.bin_ranges.data() + begin,
                        (end - begin) / 2);
            } else {
                const uint64_t* need = &dnf.cat_masks[term * label_words + slot];
                const size_t words = static_cast<size_t>(spec.cat_words);
                pass = mode == kBFCTMatchAny ? leaf_entries_have_any_label(leaf, slot, words, need)
                                 : leaf_entries_cover_labels(leaf, slot, words, need);
            }
            term_pass = pass;
        }
        if (term_pass) {
            return true; // OR over terms: short-circuit
        }
    }
    return false;
}

/** node_satisfies_dnf() with the SIMD level already resolved into `kernels`,
 * so that a caller resolves it once per call instead of per node. The search
 * loop picks one of the two tests once per query instead (HybridQuery). */
inline bool node_satisfies_dnf_impl(
        const uint64_t* node_bitmap,
        const uint64_t* node_summary,
        const BFCTDNFPredicate& dnf,
        size_t words,
        const detail::BFCTKernels& kernels) {
    if (node_summary != nullptr && dnf.summary_any) {
        return two_stage_node_test(node_bitmap, node_summary, dnf, words, kernels, nullptr);
    }
    return one_stage_node_test(node_bitmap, dnf, words, kernels);
}

} // anonymous namespace
} // namespace bfct_internal
} // namespace faiss

#endif // FAISS_IMPL_BFCT_NODE_TEST_INL_H
