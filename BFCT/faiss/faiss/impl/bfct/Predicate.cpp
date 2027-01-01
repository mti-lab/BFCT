/*
 * Copyright (c) 2026 The BFCT Authors.
 *
 * This source code is licensed under the MIT license found in the
 * LICENSE file in the root directory of this source tree.
 */

#include <faiss/impl/bfct/Predicate.h>

#include <algorithm>
#include <cmath>
#include <limits>

#include <faiss/impl/FaissAssert.h>
#include <faiss/impl/bfct/TreeHelpers-inl.h>

namespace faiss {

using namespace bfct_internal;

// ---------------------------------------------------------------------------
// BFCTDNFBuilder
// ---------------------------------------------------------------------------

BFCTDNFBuilder::BFCTDNFBuilder(const BFCTAttributeSchema& schema, int max_terms)
        : schema_(schema), max_terms_(max_terms) {
    if (schema_.empty()) {
        FAISS_THROW_MSG("BFCTDNFBuilder requires a non-empty attribute schema");
    }
    if (max_terms_ <= 0) {
        FAISS_THROW_MSG("BFCTDNFBuilder max_terms must be > 0");
    }
    FAISS_THROW_IF_NOT_MSG(
            schema_.bins_trained(),
            "BFCTDNFBuilder: the schema's bin tables (quantile bins, label bins) are not learned yet "
            "(build the index first and use its schema)");
    schema_.finalize();
}

int BFCTDNFBuilder::begin_term() {
    if (num_terms_ >= max_terms_) {
        FAISS_THROW_FMT("too many DNF terms (limit %d)", max_terms_);
    }
    const size_t num_attrs = schema_.size();
    if (static_cast<size_t>(num_terms_) == terms_.size()) {
        terms_.emplace_back();
    }
    // A term kept from before a reset() is cleared in place (its vectors keep
    // their capacity).
    StagedTerm& term = terms_[static_cast<size_t>(num_terms_)];
    term.active.assign(num_attrs, 0);
    term.mode.assign(num_attrs, 0);
    term.ranges.resize(num_attrs);
    for (std::vector<float>& ranges : term.ranges) {
        ranges.clear();
    }
    term.cat_masks.assign(static_cast<size_t>(schema_.total_cat_words()), 0);
    return num_terms_++;
}

void BFCTDNFBuilder::reset() {
    num_terms_ = 0;
}

void BFCTDNFBuilder::check_term_and_attr(int term, int attr_idx) const {
    if (term < 0 || term >= num_terms_) {
        FAISS_THROW_FMT("invalid term index %d", term);
    }
    if (attr_idx < 0 || attr_idx >= static_cast<int>(schema_.size())) {
        FAISS_THROW_FMT("invalid attribute index %d", attr_idx);
    }
}

void BFCTDNFBuilder::add_range(int term, int attr_idx, float lo, float hi) {
    check_term_and_attr(term, attr_idx);
    if (schema_.spec(attr_idx).kind != BFCTAttrKind::Numerical) {
        FAISS_THROW_FMT("attribute %d is categorical, not numerical", attr_idx);
    }
    if (schema_.spec(attr_idx).value_type != BFCTValueType::Float32) {
        FAISS_THROW_FMT("attribute %d is int32: use add_int32_range", attr_idx);
    }
    check_finite(lo, "range lo");
    check_finite(hi, "range hi");
    if (lo > hi) {
        FAISS_THROW_MSG("range lo must be <= hi");
    }
    StagedTerm& staged = terms_[term];
    staged.active[attr_idx] = 1;
    staged.mode[attr_idx] = 0;
    staged.ranges[attr_idx].push_back(lo);
    staged.ranges[attr_idx].push_back(hi);
}

void BFCTDNFBuilder::add_int32_range(int term, int attr_idx, int64_t lo, int64_t hi) {
    check_term_and_attr(term, attr_idx);
    const BFCTAttributeSpec& spec = schema_.spec(attr_idx);
    if (spec.kind != BFCTAttrKind::Numerical) {
        FAISS_THROW_FMT("attribute %d is categorical, not numerical", attr_idx);
    }
    if (spec.value_type != BFCTValueType::Int32) {
        FAISS_THROW_FMT("attribute %d is float32: use add_range", attr_idx);
    }
    if (lo > hi) {
        FAISS_THROW_MSG("range lo must be <= hi");
    }
    StagedTerm& staged = terms_[term];
    staged.active[attr_idx] = 1;
    staged.mode[attr_idx] = 0;
    // Clamped to the domain here, so that the bounds fit in int32 cells. An
    // interval that misses the domain matches no stored value: it adds no
    // range, and a condition left without one is unsatisfiable (build()).
    const int64_t clamped_lo = std::max<int64_t>(lo, spec.int_min);
    const int64_t clamped_hi = std::min<int64_t>(hi, spec.int_max);
    if (clamped_lo <= clamped_hi) {
        staged.ranges[attr_idx].push_back(bfct_int32_to_cell(static_cast<int32_t>(clamped_lo)));
        staged.ranges[attr_idx].push_back(bfct_int32_to_cell(static_cast<int32_t>(clamped_hi)));
    }
}

void BFCTDNFBuilder::add_labels(
        int term,
        int attr_idx,
        const int* labels,
        size_t count,
        BFCTLabelMatch mode) {
    check_term_and_attr(term, attr_idx);
    const BFCTAttributeSpec& spec = schema_.spec(attr_idx);
    if (spec.kind != BFCTAttrKind::Categorical) {
        FAISS_THROW_FMT("attribute %d is numerical, not categorical", attr_idx);
    }
    if (mode != kBFCTMatchAny && mode != kBFCTMatchAll) {
        FAISS_THROW_MSG("check mode must be 0 (existence) or 1 (superset)");
    }
    if (count == 0 || labels == nullptr) {
        FAISS_THROW_MSG("add_labels requires at least one label");
    }
    // Validate every label before touching the staged term.
    for (size_t i = 0; i < count; ++i) {
        schema_.validate_label(attr_idx, labels[i]);
    }
    StagedTerm& staged = terms_[term];
    for (size_t i = 0; i < count; ++i) {
        set_bit(&staged.cat_masks[static_cast<size_t>(spec.value_slot)], labels[i]);
    }
    staged.active[attr_idx] = 1;
    staged.mode[attr_idx] = static_cast<uint8_t>(mode);
}

namespace {

/** Fill the summary masks of one active (term, attribute) condition
 * and decide whether the node test uses them;
 * no-op for an attribute without a summary. prune_word_lo / _hi of the
 * condition must be set.
 *
 * touch bit j: bucket j holds a condition bit. full bit j (label_match 0):
 * every valid bit of bucket j -- the bits below bit_width, not the unused
 * high bits of the attribute's last word, which no node ever sets -- is a
 * condition bit, so any node bit in bucket j meets the condition. A bucket
 * past the attribute's last word is neither. */
void summarize_condition(
        const BFCTAttributeSpec& spec,
        const uint64_t* or_bm,
        const uint64_t* and_bm,
        uint8_t mode,
        BFCTDNFPredicate& pred,
        size_t active_index) {
    if (spec.summary_slot < 0) {
        return;
    }
    const int first_word = spec.bit_offset / 64;
    const uint64_t* cond = (mode == kBFCTMatchAny ? or_bm : and_bm) + first_word;
    const int width = (spec.bit_width + 63) / 64;
    const int32_t lo = pred.prune_word_lo[active_index];
    const int32_t hi = pred.prune_word_hi[active_index];
    uint64_t touch = 0;
    uint64_t full = 0;
    // The condition bits all lie in words [lo, hi] (no word at all when
    // lo < 0), so a bucket outside them is neither touched nor full (each of
    // its words has a valid bit that is not a condition bit). Only the
    // buckets overlapping [lo, hi] are scanned: the cost follows the width of
    // the condition, not of the attribute.
    if (lo >= 0) {
        // Valid bits of the attribute's last word; the others are all valid.
        const int last = width - 1;
        const int tail_bits = spec.bit_width - last * 64;
        const uint64_t last_invalid =
                tail_bits == 64 ? uint64_t(0) : ~((uint64_t(1) << tail_bits) - 1);
        const int j_lo = (lo - first_word) / spec.bucket_words;
        const int j_hi = (hi - first_word) / spec.bucket_words;
        for (int j = j_lo; j <= j_hi; ++j) {
            const int begin = j * spec.bucket_words;
            const int end = std::min(begin + spec.bucket_words, width);
            uint64_t any = 0;
            uint64_t all = ~uint64_t(0);
            for (int word_idx = begin; word_idx < end; ++word_idx) {
                any |= cond[word_idx];
                // A bit that is invalid counts as covered, so the last word is
                // full when its valid bits are.
                all &= cond[word_idx] | (word_idx == last ? last_invalid : uint64_t(0));
            }
            if (any != 0) {
                touch |= uint64_t(1) << j;
            }
            if (all == ~uint64_t(0) && mode == kBFCTMatchAny) {
                full |= uint64_t(1) << j;
            }
        }
    }
    pred.summary_touch[active_index] = touch;
    pred.summary_full[active_index] = full;
    // Whether the node test starts from the summary: rules (1) and (2) at
    // BFCTAttributeSchema::kSummaryMinSpanWords / kSummaryMinFullBuckets.
    const int32_t span = hi - lo + 1;
    const bool full_ok = mode != kBFCTMatchAny ||
            __builtin_popcountll(full) >= BFCTAttributeSchema::kSummaryMinFullBuckets ||
            (BFCTAttributeSchema::kSummaryFullExemptSpanWords > 0 &&
             span >= BFCTAttributeSchema::kSummaryFullExemptSpanWords);
    pred.summary_use[active_index] =
            (lo >= 0 && span >= BFCTAttributeSchema::kSummaryMinSpanWords && full_ok) ? 1 : 0;
}

// Where the conditions of one term go in the arrays of the predicate.
struct TermArrays {
    uint64_t* or_bm;
    uint64_t* and_bm;
    uint64_t* coarse_touch;
    uint64_t* coarse_full;
};

// Compile the condition of numerical attribute `attr_idx`: `intervals` are its
// [lo, hi, ...] cells.
void compile_numerical_condition(
        const BFCTAttributeSchema& schema,
        int attr_idx,
        const std::vector<float>& intervals,
        const TermArrays& term,
        BFCTDNFPredicate& pred,
        size_t active_index) {
    const BFCTAttributeSpec& spec = schema.spec(attr_idx);
    pred.ranges.insert(pred.ranges.end(), intervals.begin(), intervals.end());
    // The condition's bits are exactly the union of the interval
    // bins (attributes never share a word, and a numerical one
    // never sets and-bits), so its first / last non-zero word is
    // that of the lowest / highest bin: prune_word_lo / _hi come
    // from the intervals without a scan of the attribute's words.
    int32_t word_lo = -1;
    int32_t word_hi = -1;
    for (size_t r = 0; r < intervals.size(); r += 2) {
        int bin_lo = 0;
        int bin_hi = -1;
        const bool hit = spec.value_type == BFCTValueType::Int32
                ? schema.bins_for_int32_range(
                          attr_idx,
                          bfct_cell_to_int32(intervals[r]),
                          bfct_cell_to_int32(intervals[r + 1]),
                          &bin_lo, &bin_hi)
                : schema.bins_for_range(
                          attr_idx, intervals[r], intervals[r + 1],
                          &bin_lo, &bin_hi);
        if (hit) {
            const int lo_bit = spec.bit_offset + bin_lo;
            const int hi_bit = spec.bit_offset + bin_hi;
            set_bit_range(term.or_bm, lo_bit, hi_bit);
            const int32_t lo_word = lo_bit / 64;
            const int32_t hi_word = hi_bit / 64;
            word_lo = word_lo < 0 ? lo_word : std::min(word_lo, lo_word);
            word_hi = std::max(word_hi, hi_word);
            // The same bins for the leaf entry test.
            pred.bin_ranges.push_back(static_cast<uint32_t>(bin_lo));
            pred.bin_ranges.push_back(static_cast<uint32_t>(bin_hi));
            if (spec.coarse_word >= 0) {
                // Coarse bit c holds bins [c*g, min((c+1)*g, bins)).
                // It is touched when it meets the interval, and
                // full when it lies inside it (the last, shorter
                // bit once the interval reaches the last bin).
                // A coarse bit covered only by two intervals
                // together is not marked full: that is
                // conservative (it is then scanned), not wrong.
                const int coarse_group = spec.coarse_group;
                const int base = 64 * spec.coarse_word;
                set_bit_range(term.coarse_touch, base + bin_lo / coarse_group, base + bin_hi / coarse_group);
                const int full_lo = (bin_lo + coarse_group - 1) / coarse_group;
                const int full_hi = bin_hi == spec.bins - 1 ? (spec.bins - 1) / coarse_group
                                                         : (bin_hi + 1) / coarse_group - 1;
                if (full_lo <= full_hi) {
                    set_bit_range(term.coarse_full, base + full_lo, base + full_hi);
                }
                const int32_t c_lo = spec.coarse_word + bin_lo / coarse_group / 64;
                const int32_t c_hi = spec.coarse_word + bin_hi / coarse_group / 64;
                int32_t& lo = pred.coarse_lo[active_index];
                int32_t& hi = pred.coarse_hi[active_index];
                lo = lo < 0 ? c_lo : std::min(lo, c_lo);
                hi = std::max(hi, c_hi);
            }
        }
    }
    // When every interval misses the domain the or-bits stay empty
    // and the range stays -1, so the node test for this term is
    // always false (correct: no stored value can lie outside the
    // validated domain).
    pred.prune_word_lo[active_index] = word_lo;
    pred.prune_word_hi[active_index] = word_hi;
    summarize_condition(spec, term.or_bm, term.and_bm, kBFCTMatchAny, pred, active_index);
}

// Compile the condition of categorical attribute `attr_idx`: `labels` is its
// label mask, and `mode` says whether any or all of the labels are required.
// With label bins the bitmaps get the bins of the labels: a node passes when
// one of them (existence) or all of them (superset) is set, which every node
// holding a matching entry does, as each of its labels sets its bin. The leaf
// checks keep reading `labels` (BFCTDNFPredicate::cat_masks).
void compile_label_condition(
        const BFCTAttributeSchema& schema,
        int attr_idx,
        const uint64_t* labels,
        uint8_t mode,
        const TermArrays& term,
        BFCTDNFPredicate& pred,
        size_t active_index) {
    const BFCTAttributeSpec& spec = schema.spec(attr_idx);
    // The condition's bitmap words: the label mask itself, or its bins.
    // Predicates are compiled inside the timed query span, so the buffer is
    // kept per thread instead of allocated per condition (assign() reuses
    // its capacity once it has grown to the widest attribute).
    thread_local std::vector<uint64_t> bin_words;
    const uint64_t* cond_words = labels;
    int words = spec.cat_words;
    if (spec.label_bins > 0) {
        words = schema.attr_words(attr_idx);
        bin_words.assign(static_cast<size_t>(words), 0);
        schema.or_label_bins(attr_idx, labels, bin_words.data());
        cond_words = bin_words.data();
    }
    // Existence labels go to the or-bitmap and superset labels to the
    // and-bitmap; an attribute uses exactly one of the two. The node
    // test reads only the bitmap selected by label_match (see
    // node_satisfies_dnf), so a superset attribute sets no or-bits.
    // bit_offset is a multiple of 64, so condition word w is bitmap word
    // first_word + w as it is: the condition is copied word by word,
    // and its first / last non-zero word gives prune_word_lo / _hi
    // (no other condition shares these words).
    uint64_t* target = (mode == kBFCTMatchAny) ? term.or_bm : term.and_bm;
    const int32_t first_word = spec.bit_offset / 64;
    for (int word_idx = 0; word_idx < words; ++word_idx) {
        const uint64_t word = cond_words[word_idx];
        if (word == 0) {
            continue;
        }
        target[first_word + word_idx] |= word;
        if (pred.prune_word_lo[active_index] < 0) {
            pred.prune_word_lo[active_index] = first_word + word_idx;
        }
        pred.prune_word_hi[active_index] = first_word + word_idx;
    }
    // add_labels() rejects empty label sets, so every categorical
    // condition has at least one bit. The node test relies on this:
    // an empty range means "unsatisfiable", which would be wrong for
    // an (always true) empty superset condition.
    FAISS_THROW_IF_NOT_MSG(
            pred.prune_word_lo[active_index] >= 0,
            "categorical DNF condition has no labels");
    if (spec.coarse_word >= 0) {
        // Labels (bins) are copied exactly (coarse_group 1): every label
        // of a coarse bit is the label itself, so `full` is `touch`.
        const int rel = spec.coarse_word;
        for (int word_idx = 0; word_idx < words; ++word_idx) {
            term.coarse_touch[rel + word_idx] = cond_words[word_idx];
            term.coarse_full[rel + word_idx] = mode == kBFCTMatchAny ? cond_words[word_idx] : uint64_t(0);
        }
        pred.coarse_lo[active_index] =
                spec.coarse_word + (pred.prune_word_lo[active_index] - first_word);
        pred.coarse_hi[active_index] =
                spec.coarse_word + (pred.prune_word_hi[active_index] - first_word);
    }
    summarize_condition(spec, term.or_bm, term.and_bm, mode, pred, active_index);
}

} // namespace

namespace {

/** Clear `bitmaps` to `size` zero words. `recorded_terms` is the num_terms
 * `pred` (the predicate the bitmaps belong to) had before build_into() marked
 * it incomplete. When that build was completed (recorded_terms >= 0) with the
 * same bitmap size, only the words of its conditions' ranges [prune_word_lo,
 * prune_word_hi] can be set (each condition writes its bits there, in one of
 * the two bitmaps), so only those are cleared; otherwise every word is. */
void clear_bitmap_words(
        const BFCTDNFPredicate& pred,
        int recorded_terms,
        size_t words,
        size_t size,
        std::vector<uint64_t>& bitmaps) {
    const size_t old_terms = recorded_terms > 0 ? static_cast<size_t>(recorded_terms) : 0;
    const size_t old_attrs = pred.num_attrs > 0 ? static_cast<size_t>(pred.num_attrs) : 0;
    const bool recorded = recorded_terms >= 0 && bitmaps.size() == size && size == old_terms * words &&
            pred.attr_active.size() == old_terms * old_attrs &&
            pred.prune_word_lo.size() == old_terms * old_attrs && pred.prune_word_hi.size() == old_terms * old_attrs;
    if (!recorded) {
        bitmaps.assign(size, 0);
        return;
    }
    for (size_t t = 0; t < old_terms; ++t) {
        for (size_t a = 0; a < old_attrs; ++a) {
            const size_t i = t * old_attrs + a;
            const int32_t lo = pred.prune_word_lo[i];
            const int32_t hi = pred.prune_word_hi[i];
            if (!pred.attr_active[i] || lo < 0) {
                continue;
            }
            std::fill(bitmaps.begin() + static_cast<ptrdiff_t>(t * words) + lo,
                      bitmaps.begin() + static_cast<ptrdiff_t>(t * words) + hi + 1, uint64_t(0));
        }
    }
#ifndef NDEBUG
    // The partial clearing relies on `pred` having been written only by
    // build_into() (BFCTDNFBuilder::build_into); a word edited by hand outside
    // the recorded ranges would survive. Debug builds check the result in full.
    FAISS_THROW_IF_NOT_MSG(
            std::all_of(bitmaps.begin(), bitmaps.end(), [](uint64_t w) { return w == 0; }),
            "BFCTDNFBuilder::build_into: the predicate's bitmaps were edited outside build_into "
            "(reset it with BFCTDNFPredicate{} before reusing it)");
#endif
}

} // namespace

BFCTDNFPredicate BFCTDNFBuilder::build() const {
    BFCTDNFPredicate pred;
    build_into(pred);
    return pred;
}

void BFCTDNFBuilder::build_into(BFCTDNFPredicate& pred) const {
    const size_t num_terms = static_cast<size_t>(num_terms_);
    const size_t num_attrs = schema_.size();
    const size_t words = static_cast<size_t>(schema_.total_bitmap_words());
    const size_t num_numeric = static_cast<size_t>(schema_.num_numerical());
    const size_t label_words = static_cast<size_t>(schema_.total_cat_words());

    // A superset condition is the only writer of and_bitmaps.
    bool superset_any = false;
    for (size_t term_idx = 0; term_idx < num_terms; ++term_idx) {
        for (size_t attr_idx = 0; attr_idx < num_attrs; ++attr_idx) {
            superset_any = superset_any ||
                    (terms_[term_idx].active[attr_idx] && terms_[term_idx].mode[attr_idx] == kBFCTMatchAll &&
                     schema_.spec(static_cast<int>(attr_idx)).kind == BFCTAttrKind::Categorical);
        }
    }
    // The bitmaps are cleared with the previous contents' word ranges, which
    // the arrays below then overwrite. `pred` is marked incomplete before
    // its first write, so that a throw at any later point (the clearing
    // included: a reallocation, or the debug check) leaves it rejected by the
    // search and cleared in full by the next build_into(). The previous
    // predicate's term count is kept aside for the clearing.
    const int recorded_terms = pred.num_terms;
    pred.num_terms = -1;
    clear_bitmap_words(pred, recorded_terms, words, num_terms * words, pred.or_bitmaps);
    if (superset_any) {
        clear_bitmap_words(pred, recorded_terms, words, num_terms * words, pred.and_bitmaps);
    } else {
        pred.and_bitmaps.clear();
    }
    pred.num_attrs = static_cast<int>(num_attrs);
    pred.superset_any = superset_any ? 1 : 0;
    pred.bin_tables_digest = schema_.bin_tables_digest();
    pred.ranges.clear();
    pred.bin_ranges.clear();
    pred.cat_label_ranges.clear();
    pred.attr_active.assign(num_terms * num_attrs, 0);
    pred.label_match.assign(num_terms * num_attrs, 0);
    pred.prune_word_lo.assign(num_terms * num_attrs, -1);
    pred.prune_word_hi.assign(num_terms * num_attrs, -1);
    pred.range_offset.assign(num_terms * num_numeric + 1, 0);
    pred.bin_range_offset.assign(num_terms * num_numeric + 1, 0);
    pred.cat_masks.assign(num_terms * label_words, 0);
    pred.cat_label_range_offset.assign(num_terms * num_attrs + 1, 0);
    pred.summary_slot.assign(num_attrs, -1);
    pred.summary_bucket_words.assign(num_attrs, 0);
    pred.summary_first_word.assign(num_attrs, 0);
    for (size_t attr_idx = 0; attr_idx < num_attrs; ++attr_idx) {
        const BFCTAttributeSpec& spec = schema_.spec(static_cast<int>(attr_idx));
        pred.summary_slot[attr_idx] = spec.summary_slot;
        pred.summary_bucket_words[attr_idx] = spec.bucket_words;
        pred.summary_first_word[attr_idx] = spec.bit_offset / 64;
    }
    pred.summary_touch.assign(num_terms * num_attrs, 0);
    pred.summary_full.assign(num_terms * num_attrs, 0);
    pred.summary_use.assign(num_terms * num_attrs, 0);
    // A schema without coarse words leaves the coarse arrays empty, so that
    // its predicates cost no more to compile (the compile is timed per query).
    const size_t coarse_words = static_cast<size_t>(schema_.num_coarse_words());
    if (coarse_words > 0) {
        pred.coarse_lo.assign(num_terms * num_attrs, -1);
        pred.coarse_hi.assign(num_terms * num_attrs, -1);
        pred.coarse_touch.assign(num_terms * coarse_words, 0);
        pred.coarse_full.assign(num_terms * coarse_words, 0);
    } else {
        pred.coarse_lo.clear();
        pred.coarse_hi.clear();
        pred.coarse_touch.clear();
        pred.coarse_full.clear();
    }

    for (size_t term_idx = 0; term_idx < num_terms; ++term_idx) {
        const StagedTerm& staged = terms_[term_idx];
        const TermArrays term{
                pred.or_bitmaps.data() + term_idx * words,
                superset_any ? pred.and_bitmaps.data() + term_idx * words : nullptr,
                pred.coarse_touch.data() + term_idx * coarse_words,
                pred.coarse_full.data() + term_idx * coarse_words};
        std::copy(staged.cat_masks.begin(), staged.cat_masks.end(),
                  pred.cat_masks.begin() + term_idx * label_words);

        for (size_t attr_idx = 0; attr_idx < num_attrs; ++attr_idx) {
            const BFCTAttributeSpec& spec = schema_.spec(static_cast<int>(attr_idx));
            if (spec.kind == BFCTAttrKind::Numerical) {
                // Slots are visited in increasing (t, slot) order, so the
                // offsets form a prefix sum over the concatenated ranges.
                pred.range_offset[term_idx * num_numeric + static_cast<size_t>(spec.value_slot)] =
                        static_cast<uint32_t>(pred.ranges.size());
                pred.bin_range_offset[term_idx * num_numeric + static_cast<size_t>(spec.value_slot)] =
                        static_cast<uint32_t>(pred.bin_ranges.size());
            }
            if (!staged.active[attr_idx]) {
                continue;
            }
            pred.attr_active[term_idx * num_attrs + attr_idx] = 1;
            const size_t active_index = term_idx * num_attrs + attr_idx;
            if (spec.kind == BFCTAttrKind::Numerical) {
                pred.label_match[term_idx * num_attrs + attr_idx] = kBFCTMatchAny;
                compile_numerical_condition(
                        schema_, static_cast<int>(attr_idx), staged.ranges[attr_idx], term, pred, active_index);
                continue;
            }
            const uint8_t mode = staged.mode[attr_idx];
            pred.label_match[term_idx * num_attrs + attr_idx] = mode;
            // The labels of the mask as ranges of leaf label IDs, for the
            // leaf filter. (t, a) are visited in increasing order, so the
            // offsets form a prefix sum; the start of (t, a) is its offset.
            {
                const uint64_t* mask = &staged.cat_masks[static_cast<size_t>(spec.value_slot)];
                const int32_t base = 64 * spec.value_slot;
                pred.cat_label_range_offset[active_index] = static_cast<uint32_t>(pred.cat_label_ranges.size());
                bool first = true;
                for (int word_idx = 0; word_idx < spec.cat_words; ++word_idx) {
                    for (uint64_t bits = mask[word_idx]; bits != 0; bits &= bits - 1) {
                        const int32_t id = base + 64 * word_idx + static_cast<int32_t>(lowest_bit(bits));
                        if (!first && pred.cat_label_ranges.back() + 1 == id) {
                            pred.cat_label_ranges.back() = id; // extends the last run
                        } else {
                            pred.cat_label_ranges.push_back(id);
                            pred.cat_label_ranges.push_back(id);
                        }
                        first = false;
                    }
                }
            }
            compile_label_condition(
                    schema_, static_cast<int>(attr_idx), &staged.cat_masks[static_cast<size_t>(spec.value_slot)], mode,
                    term, pred, active_index);
        }
    }
    // Every (t, a) without labels starts where the next one does, so that
    // end - begin is 0 for it: fill the offsets from the back.
    pred.cat_label_range_offset[num_terms * num_attrs] = static_cast<uint32_t>(pred.cat_label_ranges.size());
    for (size_t i = num_terms * num_attrs; i-- > 0;) {
        const BFCTAttributeSpec& spec = schema_.spec(static_cast<int>(i % num_attrs));
        if (!pred.attr_active[i] || spec.kind != BFCTAttrKind::Categorical) {
            pred.cat_label_range_offset[i] = pred.cat_label_range_offset[i + 1];
        }
    }
    pred.range_offset[num_terms * num_numeric] = static_cast<uint32_t>(pred.ranges.size());
    pred.bin_range_offset[num_terms * num_numeric] = static_cast<uint32_t>(pred.bin_ranges.size());
    pred.bitmap_prefetch = 0;
    pred.summary_any = 0;
    for (size_t i = 0; i < num_terms * num_attrs; ++i) {
        if (pred.attr_active[i] && !pred.summary_use[i]) {
            pred.bitmap_prefetch = 1;
        }
        if (pred.summary_use[i]) {
            pred.summary_any = 1;
        }
    }
    pred.num_terms = static_cast<int>(num_terms);
}

} // namespace faiss
