/*
 * Copyright (c) 2026 The BFCT Authors.
 *
 * This source code is licensed under the MIT license found in the
 * LICENSE file in the root directory of this source tree.
 */

#ifndef FAISS_IMPL_BFCT_PREDICATE_H
#define FAISS_IMPL_BFCT_PREDICATE_H

#include <cstddef>
#include <cstdint>
#include <vector>

#include <faiss/impl/bfct/AttributeSchema.h>

namespace faiss {

/** How the labels of a categorical condition are matched. A numerical condition
 * counts as kBFCTMatchAny: some bin of its intervals must be set. */
enum BFCTLabelMatch : uint8_t {
    kBFCTMatchAny = 0, // the vector has at least one of the labels
    kBFCTMatchAll = 1  // the vector has every label
};

/** A DNF filter predicate compiled against one BFCTAttributeSchema.
 *
 * Every member is a flat array: term t occupies a contiguous slice of each.
 * The struct is read-only after BFCTDNFBuilder::build() and is safe to share
 * across threads. A predicate with num_terms == 0 means "no filter".
 *
 * Its members are public, but only BFCTDNFBuilder may write them: a
 * predicate that BFCTDNFBuilder::build_into() fills again is cleared only in
 * the word ranges its previous build recorded, so a word edited by hand in
 * between would survive into the next predicate.
 */
struct BFCTDNFPredicate {
    int num_terms = 0;
    int num_attrs = 0;          // == schema.size()

    // --- Node pruning. Term t owns words [t*W, (t+1)*W), W = total_bitmap_words ---
    // Each active attribute sets bits in exactly one of the two bitmaps:
    // or_bitmaps for numerical bins and existence labels (label_match 0),
    // and_bitmaps for superset labels (label_match 1). and_bitmaps is empty
    // when no condition is a superset one (superset_any == 0): nothing reads it
    // then, and the build does not clear it word by word.
    std::vector<uint64_t> or_bitmaps;
    std::vector<uint64_t> and_bitmaps;
    // 1 when some active condition is a superset one (label_match 1).
    uint8_t superset_any = 0;

    // --- Per (term, attribute). Index: t * num_attrs + a ---
    std::vector<uint8_t> attr_active;  // 1 = constrained, 0 = don't care
    std::vector<uint8_t> label_match;   // 0 = existence/OR, 1 = superset/AND
                                       // (Numerical is always 0)
    // First/last bitmap word that may affect pruning for (term, attribute).
    // Inactive attributes use -1. Active attributes with no possible matching
    // bitmap bits (for example a numerical interval outside the schema domain)
    // also use -1 and make that term unsatisfiable.
    std::vector<int32_t> prune_word_lo;
    std::vector<int32_t> prune_word_hi;

    // --- Two-stage node test over the bitmap summary. Copied from the schema, per attribute: its summary slot (-1 =
    //     no summary), bucket width in words and first bitmap word. ---
    std::vector<int32_t> summary_slot;
    std::vector<int32_t> summary_bucket_words;
    std::vector<int32_t> summary_first_word;
    // Per (term, attribute), index t * num_attrs + a, 0 for attributes
    // without a summary. Bit j of `summary_touch` is set when bucket j holds
    // a condition bit (or-bits for label_match 0, and-bits for 1); bit j of
    // `summary_full` (label_match 0 only) when every valid bit of bucket j is
    // a condition bit, so that any node bit there passes.
    std::vector<uint64_t> summary_touch;
    std::vector<uint64_t> summary_full;
    // Per (term, attribute): 1 when the node test starts from the summary,
    // 0 when it reads the bitmap words directly (no summary, or a condition
    // narrower than BFCTAttributeSchema::kSummaryMinSpanWords).
    std::vector<uint8_t> summary_use;
    // 1 when some active condition reads the bitmap directly, so that the
    // node test prefetches the bitmap's first line as the one-stage test does.
    uint8_t bitmap_prefetch = 1;
    // 1 when some condition uses the summary. Otherwise the search runs the
    // one-stage node test, compiled without the summary branches.
    uint8_t summary_any = 0;

    // --- Leaf exact check, numerical. Ranges of (term t, numerical slot j) are
    //     ranges[range_offset[t*Nn + j] .. range_offset[t*Nn + j + 1]),
    //     stored as [lo, hi, lo, hi, ...]. Nn = schema.num_numerical(). The
    //     bounds are cells like the values (bfct_int32_to_cell): float32 for
    //     a Float32 attribute, int32 for an Int32 one, clamped to its domain
    //     (an Int32 interval that misses the domain is left out). ---
    std::vector<float> ranges;
    std::vector<uint32_t> range_offset;   // size num_terms * Nn + 1

    // --- Leaf entry test, numerical. The bins of
    //     the intervals above, as the or-bitmaps hold them: [lo, hi] pairs of
    //     (term t, numerical slot j) in bin_ranges[bin_range_offset[t*Nn + j]
    //     .. bin_range_offset[t*Nn + j + 1]). An interval that misses the
    //     domain has none. A leaf meets the condition iff one of its live
    //     entries has its bin in one of the pairs. ---
    std::vector<uint32_t> bin_ranges;
    std::vector<uint32_t> bin_range_offset; // size num_terms * Nn + 1

    // --- Exact label check, categorical. Mask of (term t, spec a) starts at
    //     cat_masks[t * Wcat + spec(a).value_slot]. Wcat = total_cat_words().
    //     The node test of a leaf tested from its entries reads the masks. ---
    std::vector<uint64_t> cat_masks;      // size num_terms * Wcat
    // The labels of each mask as ranges of leaf label IDs, for the leaf
    // filter over a leaf's inverted lists (BFCTLeafStorage). A label ID is the
    // bit index in the concatenated label words: label l of spec(a) is
    // 64 * spec(a).value_slot + l. Runs of consecutive labels are merged into
    // one [lo, hi] pair. (term t, attribute a) owns the pairs
    // cat_label_ranges[cat_label_range_offset[t*A + a] .. cat_label_range_offset[t*A + a + 1]),
    // stored as [lo, hi, lo, hi, ...] in ascending order; A = num_attrs, and
    // inactive and numerical attributes own none.
    std::vector<int32_t> cat_label_ranges;
    std::vector<uint32_t> cat_label_range_offset; // size num_terms * num_attrs + 1

    // --- Coarse words (leaf entry schemas, kLeafCoarseWords; the layout is the
    //     schema's BFCTAttributeSpec::coarse_*). The arrays below are empty
    //     when the schema has no coarse words. ---
    // They come last in the struct, so that the members every node test and
    // leaf filter reads share the first cache lines.
    // Per (term, attribute): first / last coarse word of the condition's
    // coarse bits, -1 when the attribute has no coarse words or the condition
    // none (a numerical interval outside the domain).
    std::vector<int32_t> coarse_lo;
    std::vector<int32_t> coarse_hi;
    // Term t owns words [t*C, (t+1)*C), C = schema.num_coarse_words(), in the
    // layout of a node's coarse words. `coarse_touch`: the coarse
    // bit holds a condition bit (or-bits for label_match 0, and-bits for 1);
    // `coarse_full` (label_match 0): every bin / label of the coarse bit is a
    // condition bit.
    std::vector<uint64_t> coarse_touch;
    std::vector<uint64_t> coarse_full;

    // BFCTAttributeSchema::bin_tables_digest() of the schema the predicate was
    // compiled against. The search checks it (BFCTTree::check_predicates): the
    // bins of other edges, even of the same shape, would prune wrongly.
    uint64_t bin_tables_digest = 0;

    bool empty() const { return num_terms == 0; }
};

/** Incrementally assembles an BFCTDNFPredicate. All attributes are addressed
 * by spec index; attributes not constrained in a term are "don't care". */
class BFCTDNFBuilder {
public:
    static const int kDefaultMaxTerms = 16;

    // The schema is copied, so the builder does not depend on the lifetime of
    // the caller's schema object (its bin tables are shared, not copied). It
    // must have its bin tables (BFCTAttributeSchema::bins_trained()).
    explicit BFCTDNFBuilder(const BFCTAttributeSchema& schema, int max_terms = kDefaultMaxTerms);

    // Start a new conjunction; returns its term index.
    int begin_term();

    // Constrain a Float32 numerical attribute. Calling it repeatedly for the same
    // (term, attr) ORs the intervals together -- this is the only way to
    // express a multi-interval condition. Intervals may extend beyond the
    // declared domain (they are clamped when the pruning bitmap is built).
    void add_range(int term, int attr_idx, float lo, float hi);
    // The same for an Int32 attribute: the integers lo..hi (lo <= hi, any
    // int64 bounds). An interval of real bounds [a, b] is [ceil(a), floor(b)].
    void add_int32_range(int term, int attr_idx, int64_t lo, int64_t hi);

    // Constrain a categorical attribute. mode: 0 = existence/OR (any of the
    // labels), 1 = superset/AND (all of them). Repeated calls for the same
    // (term, attr) merge the label sets and the last mode wins.
    void add_labels(int term, int attr_idx, const int* labels, size_t count, BFCTLabelMatch mode);

    int num_terms() const { return num_terms_; }

    // Drop the staged terms but keep their memory, so that one builder
    // compiles one predicate after another (one per query) without copying
    // the schema or allocating the staged terms again.
    void reset();

    // Finalize offsets and pruning bitmaps.
    BFCTDNFPredicate build() const;
    // The same into `out`, reusing its arrays' memory: a caller that compiles
    // one predicate per query into the same object allocates nothing once the
    // arrays have grown. The words a previous build_into() into `out` set are
    // cleared from its recorded word ranges instead of the whole bitmaps. The
    // result equals build()'s, provided that nothing but build_into() wrote
    // `out` since the previous build_into() into it: a bit set by hand
    // outside the recorded ranges is not cleared (debug builds check that the
    // bitmaps are all zero after the clearing). To reuse a predicate that was
    // edited, assign it BFCTDNFPredicate{} first. If it throws, `out` is left
    // with a negative num_terms (the search rejects it) and the next
    // build_into() clears it in full.
    void build_into(BFCTDNFPredicate& out) const;

private:
    struct StagedTerm {
        std::vector<uint8_t> active;              // per spec
        std::vector<uint8_t> mode;                // per spec
        std::vector<std::vector<float>> ranges;   // per spec, [lo, hi, ...] cells
        std::vector<uint64_t> cat_masks;          // total_cat_words
    };

    void check_term_and_attr(int term, int attr_idx) const;

    BFCTAttributeSchema schema_;
    int max_terms_;
    // The first num_terms_ are the staged terms; the others are kept from
    // before a reset() for their memory.
    std::vector<StagedTerm> terms_;
    int num_terms_ = 0;
};

} // namespace faiss

#endif // FAISS_IMPL_BFCT_PREDICATE_H
