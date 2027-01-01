/*
 * Copyright (c) 2026 The BFCT Authors.
 *
 * This source code is licensed under the MIT license found in the
 * LICENSE file in the root directory of this source tree.
 */

#ifndef FAISS_IMPL_BFCT_ATTRIBUTE_SCHEMA_H
#define FAISS_IMPL_BFCT_ATTRIBUTE_SCHEMA_H

#include <algorithm>
#include <bit>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <vector>

#include <faiss/impl/bfct/Thresholds.h>

namespace faiss {

enum class BFCTAttrKind : uint8_t {
    Numerical = 0,
    Categorical = 1
};

/** Value type of a numerical attribute. Either way a value takes one 4-byte
 * cell of the numerical entry (see bfct_int32_to_cell). */
enum class BFCTValueType : uint8_t {
    Float32 = 0,
    Int32 = 1
};

/** How the bins of a numerical attribute split its domain.
 *
 * Uniform: `bins` equal-width bins over [min, max] (the formula of
 * BFCTAttributeSchema::bin_for_value). Quantile: bins - 1 edges learned from
 * the build data by every build() (equal-frequency bins; train_quantile_edges
 * in Binning.h). Explicit:
 * edges the caller fixed with set_numerical_edges / set_int32_edges, which
 * build() keeps. Either table maps a value to the number of edges <= it. */
enum class BFCTBinning : uint8_t {
    Uniform = 0,
    Quantile = 1,
    Explicit = 2
};

// Default bins for a numeric attribute whose caller does not choose them.
// add_numerical / add_int32 take the bins and binning explicitly.
constexpr int kBFCTDefaultNumericBins = 8192;
constexpr BFCTBinning kBFCTDefaultNumericBinning = BFCTBinning::Quantile;

/** How the label -> bin table of a categorical attribute with label bins
 * (BFCTAttributeSpec::label_bins > 0) is made. DP: learned from the build data
 * by every build() with the frequency-sorted interval DP
 * (bfct_binning::train_label_bins in Binning.h). Explicit:
 * the table the caller fixed with set_label_bins, which build() keeps. */
enum class BFCTLabelBinning : uint8_t {
    DP = 0,
    Explicit = 1
};

/** The query-label prior of the DP of BFCTLabelBinning::DP: uniform over the
 * labels the build data holds, or proportional to their row frequency. */
enum class BFCTLabelPrior : uint8_t {
    Uniform = 0,
    Frequency = 1
};

/** How the leaves hold the labels of a categorical attribute. Lists: per leaf, an inverted list per label that some entry holds
 * (the leaf filter reads the lists of the condition's labels, whatever the
 * cardinality). Bitmap: per leaf, the attribute's cat_words label words of
 * every entry as bit columns (the leaf filter reads, for every entry, the
 * words from the first to the last nonzero word of the condition).
 * The two give the same results. Auto is only an argument of add_categorical, which resolves it by
 * the cardinality (BFCTAttributeSchema::kLabelBitmapMaxCategories); a spec
 * holds Lists or Bitmap. */
enum class BFCTLabelStorage : uint8_t {
    Lists = 0,
    Bitmap = 1,
    Auto = 2
};

/** Where a leaf holds each label word of the caller's row-major label format
 * (BFCTAttributeSchema::total_cat_words() words): in bit column
 * word_column[w] (BFCTLeafStorage::label_column) for a word of a Bitmap
 * attribute, in the inverted lists (kListWord) otherwise. Derived from the
 * schema by finalize() and shared by its copies and by the leaves. */
struct BFCTLeafLabelLayout {
    static constexpr uint32_t kListWord = std::numeric_limits<uint32_t>::max();
    std::vector<uint32_t> word_column; // total_cat_words() entries
    uint32_t columns = 0;              // words of the Bitmap attributes
};

/** A numerical entry is an array of 4-byte cells typed `float`: the value of a
 * Float32 attribute, or the bit pattern of the value of an Int32 attribute
 * (which a float32 could not hold exactly beyond 2^24). These two are the
 * only conversions between an int32 value and its cell; the cell is only
 * ever copied as it is, never used as a float. */
inline float bfct_int32_to_cell(int32_t v) {
    return std::bit_cast<float>(v);
}
inline int32_t bfct_cell_to_int32(float cell) {
    return std::bit_cast<int32_t>(cell);
}

/** One attribute of an BFCT index.
 *
 * A numerical attribute holds one value per vector -- a float32 in
 * [min_val, max_val] or an int32 in [int_min, int_max] (value_type) -- and
 * is split into `bins` bitmap bins over that domain, equal-width or by a
 * table of edges (binning). A
 * categorical attribute holds a label set per vector (a bitmask over
 * `num_categories` labels) and uses one bitmap bit per label, or, with
 * label_bins > 0, one bit per bin of a label -> bin table (several labels
 * share a bit; the entries and the leaf checks keep the labels). A
 * single-attribute index is simply a schema with one numerical spec.
 */
struct BFCTAttributeSpec {
    BFCTAttrKind kind = BFCTAttrKind::Numerical;

    // --- Numerical ---
    BFCTValueType value_type = BFCTValueType::Float32;
    float min_val = 0.0f;      // Float32 domain (0 for Int32)
    float max_val = 0.0f;
    int32_t int_min = 0;       // Int32 domain (0 for Float32)
    int32_t int_max = 0;
    int bins = 0;              // number of bitmap bins
    BFCTBinning binning = BFCTBinning::Uniform; // edges in BFCTAttributeSchema's bin tables

    // --- Categorical ---
    int num_categories = 0;
    // Bitmap bins of the labels, 0 for one bit per label; otherwise
    // 0 < label_bins < num_categories (add_categorical normalizes a larger
    // value to 0). The table is in BFCTAttributeSchema's bin tables.
    int label_bins = 0;
    BFCTLabelBinning label_binning = BFCTLabelBinning::DP;
    BFCTLabelPrior label_prior = BFCTLabelPrior::Uniform; // Uniform when label_bins == 0
    // How the leaves hold the labels (Lists or Bitmap, never Auto). It
    // changes the leaf layout and the cost of the leaf filter, not the results.
    BFCTLabelStorage label_storage = BFCTLabelStorage::Lists;

    // --- Derived by BFCTAttributeSchema::finalize(); never set by callers ---
    int bit_offset = 0;        // start bit in the node bitmap (multiple of 64:
                               // attributes never share a bitmap word)
    int bit_width = 0;         // bins (Numerical), num_categories or label_bins (Categorical)
    int value_slot = 0;        // Numerical: column of the numerical entry / leaf column
                               // Categorical: word offset in the label-mask entry
    int cat_words = 0;         // Categorical: (num_categories + 63) / 64, the label
                               // words of an entry (not of the bitmap with label bins)
    int label_column = -1;     // Categorical with Bitmap storage: the leaf bit
                               // column of its first label word (its words take
                               // cat_words consecutive columns); -1 otherwise
    // Bitmap summary. When the node bitmap is at
    // least BFCTAttributeSchema::kSummaryMinTotalWords words wide, every
    // attribute gets one 64-bit summary word per node: its words are split
    // into 64 buckets of `bucket_words` consecutive words, and bit j says
    // "bucket j holds a bit of the node". With a narrower bitmap no attribute
    // has one (summary_slot == -1, bucket_words == 0).
    int summary_slot = -1;     // index into a node's summary words
    int bucket_words = 0;      // ceil(attribute words / 64)
    // Coarse words (leaf entry schemas only, BFCTAttributeSchema::
    // kLeafCoarseWords): the node's bitmap of the attribute at a resolution
    // of `coarse_group` bins (labels) per bit, in `coarse_words` words of the
    // node's coarse words (BFCTTree::coarse_arena), from word `coarse_word`
    // on. coarse_group == 1 is the bitmap itself. -1 / 0 / 0 when the
    // attribute has none.
    int coarse_word = -1;
    int coarse_words = 0;
    int coarse_group = 0;
};

/** The bin tables of a schema: the edges of its Quantile and Explicit numerical
 * attributes and the label -> bin tables of its categorical attributes with
 * label bins. Immutable once installed and shared by every copy of the schema
 * (BFCTDNFBuilder copies the schema for each predicate, inside the timed span of
 * a query), so a copy costs a reference count, not the tables. */
struct BFCTBinTables {
    struct Attr {
        // Whether the table is set. Kept apart from the edges, which are
        // empty for bins == 1.
        bool trained = false;
        // bins - 1 non-decreasing edges in the domain: Float32 attributes use
        // `edges`, Int32 ones `int_edges`. A value lies in bin "number of
        // edges <= value".
        std::vector<float> edges;
        std::vector<int32_t> int_edges;
        // Categorical attributes with label bins: the bin of each of the
        // num_categories labels, in [0, label_bins).
        std::vector<uint32_t> label_to_bin;
        // Bins that received a build value when build() learned the table
        // (edges: a value; label bins: a label of some build row), -1 when not
        // known (Explicit tables, or tables read from a file).
        int nonempty_bins = -1;
        // Label bins learned by build(): J_model of the DP (the expected
        // false-positive node passes of a one-label query under the
        // independence model, bfct_binning::assign_label_bins). NaN when not
        // known, as nonempty_bins.
        double label_bin_objective = std::numeric_limits<double>::quiet_NaN();
        // Hash of this attribute's table alone (0 when it has none). Set by
        // install_bin_tables, for tracing which table a result came from;
        // predicates check the schema-wide `digest` below.
        uint64_t digest = 0;
    };
    std::vector<Attr> attrs; // per spec index; empty for the other attributes
    // Hash of every table (0 when the schema has none). A predicate carries
    // the digest of the schema it was compiled against (BFCTDNFPredicate::
    // bin_tables_digest): bins of other edges would prune wrongly.
    uint64_t digest = 0;
};

/** Ordered list of attributes plus the derived bitmap / storage layout.
 *
 * Every attribute is addressed by its spec index (its position in the
 * schema). bin_for_value / bins_for_range are the only places where values
 * are mapped to bitmap bins, and validate_* are the only value checks: data
 * and query paths both go through them so they cannot disagree.
 */
class BFCTAttributeSchema {
public:
    // --- Thresholds of the node tests. They change only the latency, not the
    //     results. ---

    // The attributes get a bitmap summary (BFCTAttributeSpec::summary_slot) when
    // the node bitmap is at least this many words wide: below that it mostly
    // stays in cache, and reading it is as cheap as reading a summary.
    static constexpr int kSummaryMinTotalWords = detail::kBFCTSummaryMinTotalWords;
    // Which conditions (term, attribute) of a summarized schema start from the
    // summary; the others read their bitmap words directly. Applied when a
    // predicate is compiled, so the search only reads BFCTDNFPredicate::summary_use.
    //
    // (1) The pruning words must span at least this many words. A narrower
    // condition is decided by a word or two of one cache line.
    static constexpr int kSummaryMinSpanWords = detail::kBFCTSummaryMinSpanWords;
    // (2) A kBFCTMatchAny condition must have at least this many `full` buckets
    // (every valid bit of the bucket is a condition bit): without one the summary
    // can only reject, and every node that passes reads its bitmap words as well.
    static constexpr int kSummaryMinFullBuckets = detail::kBFCTSummaryMinFullBuckets;
    // ... unless the condition spans at least this many words (0 = never exempt):
    // then a direct read covers several cache lines, and rejecting nodes from the
    // summary alone already pays. kBFCTMatchAll conditions need only rule (1).
    static constexpr int kSummaryFullExemptSpanWords = detail::kBFCTSummaryFullExemptSpanWords;
    // From this node bitmap width on, the leaves have no bitmap: the node test of
    // a leaf starts from its summary and reads its entries where the summary leaves
    // it open, and only internal nodes keep a bitmap. A leaf bitmap is the OR of its
    // live entries, so the decisions are those of the bitmap exactly. A schema
    // without a summary keeps its leaf bitmaps, since this test starts from one.
    //
    // A build with another value cannot read the files of this one for the
    // schemas that the two values classify differently.
    static constexpr int kNoLeafBitmapMinTotalWords = detail::kBFCTNoLeafBitmapMinTotalWords;
    // Up to this many coarse words per attribute, in schemas whose leaves have no
    // bitmap (0 = none). They hold the node's bitmap at a coarser resolution, of
    // `coarse_group` = ceil(bins / (64 * kLeafCoarseWords)) bins per bit, in their
    // own arena (BFCTTree::coarse_arena) so that sibling summaries stay on one or
    // two cache lines. A condition is decided from them when some node bit lies in
    // a coarse bit made only of condition bins (pass) or no node bit lies in a
    // coarse bit touching one (fail); only the rest reads the entries (leaf) or
    // the bitmap words (internal node).
    static constexpr int kLeafCoarseWords = detail::kBFCTLeafCoarseWords;
    // BFCTLabelStorage::Auto gives a categorical attribute of at most this many
    // labels (one label word per entry) Bitmap storage, and a larger one Lists.
    static constexpr int kLabelBitmapMaxCategories = 64;

    // `binning` is Uniform or Quantile; Explicit edges are given with
    // set_numerical_edges / set_int32_edges.
    void add_numerical(float min_v, float max_v, int bins, BFCTBinning binning = BFCTBinning::Uniform);
    // A numerical attribute with int32 values in [min_v, max_v]. The leaves
    // compare its values as integers, exactly over the whole int32 range;
    // with bins = max_v - min_v + 1 (Uniform) every value has a bin of its own.
    void add_int32(int32_t min_v, int32_t max_v, int bins, BFCTBinning binning = BFCTBinning::Uniform);
    // `bins` > 0 gives the labels that many bitmap bins (one bit per label
    // when bins == 0 or bins >= num_categories); `prior` is that of their DP
    // (BFCTLabelBinning::DP). An Explicit table is given with set_label_bins.
    // `storage` is how the leaves hold the labels; Auto picks Bitmap up to
    // kLabelBitmapMaxCategories labels and Lists above (resolve_label_storage).
    void add_categorical(
            int num_categories,
            int bins = 0,
            BFCTLabelPrior prior = BFCTLabelPrior::Uniform,
            BFCTLabelStorage storage = BFCTLabelStorage::Auto);
    // The storage Auto gives an attribute of `num_categories` labels; any
    // other `storage` as it is.
    static BFCTLabelStorage resolve_label_storage(int num_categories, BFCTLabelStorage storage) {
        if (storage != BFCTLabelStorage::Auto) return storage;
        return num_categories <= kLabelBitmapMaxCategories ? BFCTLabelStorage::Bitmap : BFCTLabelStorage::Lists;
    }
    // Recompute the derived layout. Idempotent; called by BFCTTree::set_schema.
    void finalize();
    void clear();

    // --- Bin tables (BFCTBinTables) ---

    // Set the bins - 1 edges of a Float32 (Int32) numerical attribute and make
    // it `binning` (Explicit: kept by build(); Quantile: learned again by the
    // next build(), as read() restores it). The edges must be finite (Float32),
    // non-decreasing and in the domain; otherwise this throws and changes
    // nothing.
    void set_numerical_edges(int attr_idx, const std::vector<float>& edges,
                             BFCTBinning binning = BFCTBinning::Explicit);
    void set_int32_edges(int attr_idx, const std::vector<int32_t>& edges,
                         BFCTBinning binning = BFCTBinning::Explicit);
    // Set the label -> bin table of a categorical attribute with label bins
    // and make it `binning` (Explicit: kept by build(); DP: learned again by
    // the next build(), as read() restores it). The table holds one bin in
    // [0, label_bins) per label; otherwise this throws and changes nothing.
    void set_label_bins(int attr_idx, const std::vector<uint32_t>& label_to_bin,
                        BFCTLabelBinning binning = BFCTLabelBinning::Explicit);
    // Learn the edges of every Quantile attribute from the n validated entries
    // `num_attrs` (n x num_numerical() cells), as build() does before it
    // indexes them. Throws when some attribute is Quantile and n == 0.
    void train_bins(size_t n, const float* num_attrs);
    // Learn the label -> bin table of every DP label attribute from the n
    // validated label entries `cat_masks` (n x total_cat_words() words) and
    // the sizes (live entries) of the nodes of the clustered tree that the
    // model counts (every node but the root; the root alone when it is the
    // only node), as build() does once it has clustered them: the DP of
    // bfct_binning::train_label_bins with the attribute's prior. n == 0 (or no label in any
    // entry) gives label l bin l % label_bins.
    void train_label_bins(size_t n, const uint64_t* cat_masks, const std::vector<int64_t>& node_sizes);
    // Whether a categorical attribute has label bins that build() learns
    // (label_binning == DP), i.e. whether train_label_bins does anything.
    bool has_dp_label_bins() const;
    // Whether every attribute that maps values through a table has one. An
    // untrained schema cannot encode entries or compile predicates: BFCTTree
    // and BFCTDNFBuilder refuse it.
    bool bins_trained() const;
    // Whether some numerical attribute is not Uniform or some categorical one
    // has label bins.
    bool has_bin_tables() const;
    // The edges of attribute `attr_idx` (empty when it has none).
    const std::vector<float>& numerical_edges(int attr_idx) const;
    const std::vector<int32_t>& int32_edges(int attr_idx) const;
    // The label -> bin table of attribute `attr_idx` (empty when it has none).
    const std::vector<uint32_t>& label_to_bin(int attr_idx) const;
    // OR the bins of the labels of `labels` (the attribute's cat_words label
    // words) into `bin_words` (its attr_words() bitmap words). Attribute
    // `attr_idx` must have trained label bins.
    void or_label_bins(int attr_idx, const uint64_t* labels, uint64_t* bin_words) const;
    // Bins that received a build value (a label of a build row) when build()
    // learned the table of `attr_idx`, or -1 (BFCTBinTables::Attr::nonempty_bins).
    int nonempty_bins(int attr_idx) const;
    // J_model of the label bins that build() learned for `attr_idx`, or NaN
    // (BFCTBinTables::Attr::label_bin_objective).
    double label_bin_objective(int attr_idx) const;
    uint64_t bin_tables_digest() const { return bin_tables_ ? bin_tables_->digest : 0; }
    // Hash of the table of attribute `attr_idx` alone (BFCTBinTables::Attr::
    // digest; 0 when it has none). Changes only when that attribute's table does.
    uint64_t bin_table_digest(int attr_idx) const;

    size_t size() const { return specs_.size(); }
    bool empty() const { return specs_.empty(); }
    const BFCTAttributeSpec& spec(int idx) const { return specs_[idx]; }
    const std::vector<BFCTAttributeSpec>& specs() const { return specs_; }

    // End bit of the last attribute, including the padding that aligns each
    // attribute to a word boundary.
    int total_bitmap_bits() const { return total_bitmap_bits_; }
    int total_bitmap_words() const { return total_bitmap_words_; }
    int num_numerical() const { return num_numerical_; }
    int num_categorical() const { return num_categorical_; }
    int total_cat_words() const { return total_cat_words_; }
    // Label words of the Bitmap attributes, i.e. the bit columns of a leaf.
    int num_label_columns() const { return leaf_label_layout_ ? static_cast<int>(leaf_label_layout_->columns) : 0; }
    // Where the leaves hold each label word (BFCTLeafLabelLayout); null when
    // every label word is in the inverted lists (no Bitmap attribute).
    const std::shared_ptr<const BFCTLeafLabelLayout>& leaf_label_layout() const { return leaf_label_layout_; }
    // Number of summarized attributes, i.e. summary words per node.
    int num_summary_words() const { return num_summary_words_; }
    // Coarse words (kLeafCoarseWords) per node, summed over the attributes,
    // i.e. the stride of BFCTTree::coarse_arena; 0 unless the leaves are
    // tested from their entries.
    int num_coarse_words() const { return num_coarse_words_; }
    // Bitmap words of attribute `attr_idx` (ceil(bit_width / 64)).
    int attr_words(int attr_idx) const {
        return (specs_[attr_idx].bit_width + 63) / 64;
    }
    // Whether the leaves are tested from their entries and keep no bitmap
    // (kNoLeafBitmapMinTotalWords). Their leaf blocks then hold a bin column per
    // numerical attribute (BFCTLeafStorage::bin_column).
    bool leaves_have_no_bitmap() const { return leaves_have_no_bitmap_; }

    // --- Bitmap summary ---

    // Write the num_summary_words() summary words of a node whose bitmap is
    // `bitmap` (total_bitmap_words() words) to `summary`.
    void summarize(const uint64_t* bitmap, uint64_t* summary) const;
    // Summary slot and bucket of bitmap word `word`; false when its attribute
    // has no summary. `attr_idx`, when not null, receives the word's owner
    // (word_owner), which the lookup finds anyway.
    bool summary_bucket(uint32_t word, int* slot, int* bucket, int* attr_idx = nullptr) const;
    // Set the summary bit of the bucket holding bitmap word `word` (no-op for
    // attributes without a summary). For bits that were just added.
    void mark_summary_bit(uint32_t word, uint64_t* summary) const;
    // Write the num_coarse_words() coarse words of a node whose bitmap is
    // `bitmap` to `entry`.
    void coarsen(const uint64_t* bitmap, uint64_t* entry) const;
    // Recompute, from `bitmap`, the coarse bits in `entry` (a node's coarse
    // words) that cover the
    // `count` bitmap words `words` (words whose bits changed either way).
    void coarsen_words(const uint64_t* bitmap, const uint32_t* words, size_t count, uint64_t* entry) const;
    // Set the coarse bits of `bits`, bits just added to bitmap word `word`,
    // in the coarse words `entry` of a node (no-op for attributes without
    // coarse words).
    void mark_coarse_bits(uint32_t word, uint64_t bits, uint64_t* entry) const;

    // The single implementation of value -> bin. Uniform: bin floor((v - min) /
    // (max - min) * bins), the last bin from max on, computed in double.
    // Quantile / Explicit: the number of edges <= v (a binary search).
    // Callers must have validated that `v` lies in the domain (see
    // validate_numerical / validate_int32). bin_for_value is that of a
    // Float32 attribute and bin_for_int32 that of an Int32 one (the same bins
    // for a value both can hold), and bin_for_cell picks one by the
    // attribute's value type.
    int bin_for_value(int attr_idx, float v) const;
    int bin_for_int32(int attr_idx, int32_t v) const;
    int bin_for_cell(int attr_idx, float cell) const {
        return specs_[attr_idx].value_type == BFCTValueType::Int32
                ? bin_for_int32(attr_idx, bfct_cell_to_int32(cell))
                : bin_for_value(attr_idx, cell);
    }
    // bin_for_cell of every numerical attribute of a validated entry:
    // `num_attrs` holds num_numerical() cells, `bins` receives as many bins
    // (the entry's entries of the leaf bin columns).
    void encode_bins(const float* num_attrs, uint32_t* bins) const;

    // Bin range [out_lo, out_hi] covered by the query interval, clamped to the
    // declared domain. Returns false when the interval misses the domain.
    // bins_for_range is for Float32 attributes, bins_for_int32_range (any
    // int64 bounds) for Int32 ones.
    bool bins_for_range(int attr_idx, float lo, float hi, int* out_lo, int* out_hi) const;
    bool bins_for_int32_range(int attr_idx, int64_t lo, int64_t hi, int* out_lo, int* out_hi) const;

    void validate_numerical(int attr_idx, float v) const;   // throws (Float32)
    void validate_int32(int attr_idx, int32_t v) const;     // throws (Int32)
    void validate_label(int attr_idx, int label) const;     // throws

    // Validate one vector's attribute entry: num_attrs holds num_numerical()
    // cells, cat_masks holds total_cat_words() words. Throws on the first
    // invalid value or label.
    void validate_attributes(const float* num_attrs, const uint64_t* cat_masks) const;
    // Whether some numerical attribute holds int32 values.
    bool has_int32() const { return num_int32_ > 0; }

    // OR the bitmap bits of one attribute entry into `bitmap`
    // (total_bitmap_words() words). The entry must have been validated.
    // This is the dense expansion of for_each_attribute_word.
    void encode_attributes(const float* num_attrs, const uint64_t* cat_masks, uint64_t* bitmap) const;

    // --- Sparse entry encoding (the only value -> bitmap word mapping) ---
    //
    // An entry sets one bit per numerical attribute and the bits of its labels
    // for a categorical attribute, i.e. a handful of the total_bitmap_words()
    // words. The dynamic-update paths therefore work on (word, bits) pairs
    // instead of full-width bitmaps.
    //
    // The entry is read through two accessors so that both the row-major input
    // format and the column-major leaf storage can be encoded without a copy:
    // `num_at(slot)` returns the cell of numerical slot `slot` and
    // `cat_at(w)` returns label-mask word `w` of the entry.

    // Visit the (word index, bits) pairs set by attribute `attr_idx` of one
    // entry: exactly one pair for a numerical attribute, one per non-zero label
    // word (bin word, with label bins) for a categorical one. Word indices are
    // strictly increasing.
    template <typename NumAt, typename CatAt, typename Visit>
    void for_each_attr_word(int attr_idx, NumAt&& num_at, CatAt&& cat_at, Visit&& visit) const {
        const BFCTAttributeSpec& spec = specs_[attr_idx];
        const uint32_t first_word = static_cast<uint32_t>(spec.bit_offset / 64);
        if (spec.kind == BFCTAttrKind::Numerical) {
            const int bit = spec.bit_offset + bin_for_cell(attr_idx, num_at(spec.value_slot));
            visit(static_cast<uint32_t>(bit / 64), uint64_t(1) << (bit % 64));
            return;
        }
        if (spec.label_bins > 0) {
            for_each_label_bin_word(attr_idx, cat_at, visit);
            return;
        }
        // bit_offset is a multiple of 64, so label word w is bitmap word
        // first_word + w as it is (bits past num_categories are rejected by
        // validate_attributes).
        for (int word_idx = 0; word_idx < spec.cat_words; ++word_idx) {
            const uint64_t bits = cat_at(spec.value_slot + word_idx);
            if (bits != 0) {
                visit(first_word + static_cast<uint32_t>(word_idx), bits);
            }
        }
    }

    // for_each_attr_word over every attribute. Attributes never share a word
    // and are laid out in spec order, so the word indices of the whole entry are
    // strictly increasing: the visited pairs are the entry's sparse bitmap.
    template <typename NumAt, typename CatAt, typename Visit>
    void for_each_attribute_word(NumAt&& num_at, CatAt&& cat_at, Visit&& visit) const {
        for (size_t attr_idx = 0; attr_idx < specs_.size(); ++attr_idx) {
            for_each_attr_word(static_cast<int>(attr_idx), num_at, cat_at, visit);
        }
    }

    // Spec index of the attribute that owns bitmap word `word`, or -1 for a
    // word past the last attribute.
    int word_owner(uint32_t word) const;

private:
    // Bitmap words of a label-bin attribute up to which for_each_label_bin_word
    // ORs the bins into a dense buffer on the stack (label_bins <= 4096).
    static constexpr int kDenseLabelBinWords = 64;

    // for_each_attr_word of a categorical attribute with label bins: the bins
    // of the entry's labels, visited as (word, bits) in increasing word order.
    // Only `cat_at` reads the labels, so another label layout would encode the
    // same way.
    template <typename CatAt, typename Visit>
    void for_each_label_bin_word(int attr_idx, CatAt&& cat_at, Visit&& visit) const {
        const BFCTAttributeSpec& spec = specs_[attr_idx];
        const uint32_t first_word = static_cast<uint32_t>(spec.bit_offset / 64);
        const uint32_t* table = trained_table(attr_idx).label_to_bin.data();
        const int words = (spec.bit_width + 63) / 64;
        if (words <= kDenseLabelBinWords) {
            uint64_t dense[kDenseLabelBinWords];
            std::fill_n(dense, words, uint64_t(0));
            for (int word_idx = 0; word_idx < spec.cat_words; ++word_idx) {
                for (uint64_t bits = cat_at(spec.value_slot + word_idx); bits != 0; bits &= bits - 1) {
                    const uint32_t bin = table[64 * word_idx + std::countr_zero(bits)];
                    dense[bin >> 6] |= uint64_t(1) << (bin & 63);
                }
            }
            for (int word_idx = 0; word_idx < words; ++word_idx) {
                if (dense[word_idx] != 0) visit(first_word + static_cast<uint32_t>(word_idx), dense[word_idx]);
            }
            return;
        }
        // Wide: sort the entry's bins and visit them word by word, in a
        // buffer kept per thread (no allocation per entry).
        thread_local std::vector<uint32_t> bins;
        bins.clear();
        for (int word_idx = 0; word_idx < spec.cat_words; ++word_idx) {
            for (uint64_t bits = cat_at(spec.value_slot + word_idx); bits != 0; bits &= bits - 1) {
                bins.push_back(table[64 * word_idx + std::countr_zero(bits)]);
            }
        }
        std::sort(bins.begin(), bins.end());
        for (size_t i = 0; i < bins.size();) {
            const uint32_t word = bins[i] >> 6;
            uint64_t value = 0;
            for (; i < bins.size() && (bins[i] >> 6) == word; ++i) value |= uint64_t(1) << (bins[i] & 63);
            visit(first_word + word, value);
        }
    }

    // A copy of the tables (sized to the specs) for a setter to change before
    // install_bin_tables publishes it.
    BFCTBinTables copy_bin_tables() const;
    // Publish `tables` with its digest recomputed.
    void install_bin_tables(BFCTBinTables tables);
    void check_table_attr(int attr_idx, BFCTValueType type, const char* caller) const;
    // The table of a Quantile / Explicit attribute or of a categorical one with
    // label bins; throws when it is not trained.
    const BFCTBinTables::Attr& trained_table(int attr_idx) const;

    // Derive leaf_label_layout_ from the specs (finalize). The layout is kept
    // when it is already that of the specs: BFCTDNFBuilder finalizes its copy
    // of the schema once per predicate, inside the timed span of a query.
    void derive_leaf_label_layout();

    std::vector<BFCTAttributeSpec> specs_;
    // Null while no attribute has a table.
    std::shared_ptr<const BFCTBinTables> bin_tables_;
    // Null while no attribute has Bitmap storage.
    std::shared_ptr<const BFCTLeafLabelLayout> leaf_label_layout_;
    int total_bitmap_bits_ = 0;
    int total_bitmap_words_ = 0;
    int num_numerical_ = 0;
    int num_int32_ = 0;
    int num_categorical_ = 0;
    int total_cat_words_ = 0;
    int num_summary_words_ = 0;
    int num_coarse_words_ = 0;
    bool leaves_have_no_bitmap_ = false;
};

} // namespace faiss

#endif // FAISS_IMPL_BFCT_ATTRIBUTE_SCHEMA_H
