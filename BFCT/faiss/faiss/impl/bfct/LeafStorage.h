/*
 * Copyright (c) 2026 The BFCT Authors.
 *
 * This source code is licensed under the MIT license found in the
 * LICENSE file in the root directory of this source tree.
 */

#ifndef FAISS_IMPL_BFCT_LEAF_STORAGE_H
#define FAISS_IMPL_BFCT_LEAF_STORAGE_H

#include <cstddef>
#include <cstdint>
#include <memory>
#include <utility>
#include <vector>

#include <faiss/MetricType.h>
#include <faiss/impl/bfct/AttributeSchema.h>
#include <faiss/utils/simd_impl/bfct_sq8.h>

namespace faiss {

/// Bin column entry of a tombstoned entry (BFCTLeafStorage::bin_column). Bins are
/// below 2^31, so no condition's bin range contains it.
constexpr uint32_t kBFCTDeadBin = 0xffffffffu;

/** The entries of one leaf, held in a single allocation (except the label lists).
 *
 * Layout. Every section is 64-byte aligned and
 * sized for capacity() entries, so the filter kernels can address a column by
 * one pointer and appending an entry never shifts a section:
 *
 *   is_deleted     uint8   [capacity]
 *       tombstone flags
 *   bin columns    uint32  [bin_columns][capacity]
 *       bin of numerical slot j, entry i at bin_column(j)[i]; kBFCTDeadBin for a
 *       tombstone (bin_columns is 0 or the numerical attribute count, below)
 *   value columns  float   [num_numeric][capacity]
 *       value (cell) of numerical slot j, entry i at numeric_column(j)[i]; the bits
 *       of an int32 for an Int32 slot
 *   label columns  uint64  [label_columns][capacity]
 *       the label words of the Bitmap label attributes (below), entry i of
 *       column c at label_column(c)[i]
 *   external IDs   idx_t   [capacity]
 *   SQ8 norms      float   [capacity]
 *       optional, with the codes of an L2 index (the inner product never reads
 *       them); sum_j (scale[j] code[j])^2 of entry i, the squared norm of the
 *       decoded entry minus min (derived, not in the file)
 *   partial norms  float   [capacity][2]
 *       optional, with the codes (BFCTTree::partial_dims); the two parts of
 *       the decoded entry split at partial_dims() dimensions: with the inner
 *       product |x_1| and |x_r| of x = min + scale code, with L2 |y_1|^2 and
 *       |y_r|^2 of y = scale code (derived from the codes, but kept in the
 *       file and read back as written, not recomputed)
 *   SQ8 codes      uint8   [capacity][dim]
 *       optional; scanned instead of floats
 *   coordinates    float   [capacity][dim]
 *       row-major: distances read one entry at a time
 *
 * The numerical attributes are column-major so that the leaf filter tests one
 * attribute of 8-16 entries per SIMD compare (see evaluate_leaf_node); the
 * tombstones and attribute columns come first because the filter reads them
 * for every entry, whereas IDs and coordinates are read only for the entries that
 * pass. Keeping everything in one block also means a leaf is one allocation
 * to reach.
 *
 * The bin columns exist only when the schema tests leaves from their entries
 * (BFCTAttributeSchema::leaves_have_no_bitmap; bin_columns = num_numeric),
 * and come right after the tombstones because the node test of a leaf reads
 * them. They cache bin_for_value of the numerical columns: the storage does
 * not know the schema, so every writer passes the bins along with the values
 * (BFCTAttributeSchema::encode_bins), and set_deleted marks a tombstone's
 * bins dead. They are derived data and not part of the file.
 *
 * The labels follow the label layout given to reset() (BFCTLeafLabelLayout,
 * from the schema's BFCTLabelStorage of each attribute; none: every word in
 * the lists). Label word w of the caller's row-major format (cat_words()
 * words per entry, every label attribute's words in a row) is either a bit
 * column of the block (a Bitmap attribute's word; the leaf filter reads it
 * with the dense kernels, BFCTKernels::leaf_any_mask) or held in the
 * inverted lists, which are not in the block. A leaf with no word in the
 * lists (has_label_lists() false) keeps no lists, counts or pairs at all.
 *
 * The lists hold an entry's label set as label IDs: label ID 64 w + b stands
 * for bit b of label word w (a word held in the lists). The leaf keeps an
 * inverted list per label ID that some entry holds, in three arrays: the
 * label IDs in ascending order
 * (label_keys_), and for the k-th of them the entries that hold it, in
 * ascending order, at label_entries_[label_offsets_[k] .. label_offsets_[k + 1]).
 * The leaf filter of a label condition finds the lists of the condition's
 * labels by binary search, so its cost follows the condition's labels and
 * their entries, not the label cardinality or the labels the entries hold.
 * Label IDs are below 2^31.
 * A tombstone keeps its labels, as it keeps its other attributes. A
 * label_match_mask over the lists and the dense kernels over the columns
 * give the same entry mask for the same labels.
 *
 * A leaf that reset() lays out is being filled: set_entry / set_attrs only
 * collect the (label ID, entry) pairs, and finish_labels() builds the lists
 * from them in one sorted pass (inserting the pairs one by one would shift
 * the arrays for each). Every writer that fills a reset leaf calls
 * finish_labels() before the leaf is read; the label readers throw while the
 * labels are unfinished.
 *
 * A leaf read from a file gets its lists as written (set_label_lists),
 * without collecting pairs.
 *
 * dim() is 0 when the coordinates are absent (after BFCTTree::read(), until
 * attach_base_vectors()). Entries are addressed by the local index stored in
 * BFCTVectorLocation. The on-disk format of the other attributes is row-major
 * and independent of this layout; BFCTTree::write_impl / read_impl convert.
 * The file holds the labels as the leaf does: the bit columns, then these
 * lists.
 */
class BFCTLeafStorage {
public:
    BFCTLeafStorage() = default;
    BFCTLeafStorage(const BFCTLeafStorage& other);
    BFCTLeafStorage& operator=(const BFCTLeafStorage& other);
    BFCTLeafStorage(BFCTLeafStorage&& other) noexcept;
    BFCTLeafStorage& operator=(BFCTLeafStorage&& other) noexcept;
    ~BFCTLeafStorage();

    // Release the memory and forget the layout (used when a leaf becomes an
    // internal node).
    void clear();
    // Replace the contents with `n` zero-initialized live entries of the given
    // widths. The capacity is exactly `n`. `bin_columns` is 0 or num_numerical.
    // `with_sq8_norms` (only with `with_codes`) keeps the SQ8 norm of each entry,
    // which only the L2 leaf scan reads (BFCTTree::leaf_sq8_norms()).
    // `partial_dims` > 0 (only with `with_codes`) keeps the partial norms of
    // each entry (see the layout), of the inner product when `partial_ip`.
    // `label_layout` (cat_words entries; null: every word in the lists)
    // says which label words are bit columns.
    void reset(
            size_t n,
            size_t dim,
            size_t num_numerical,
            size_t cat_words,
            size_t bin_columns,
            bool with_codes = false,
            bool with_sq8_norms = false,
            size_t partial_dims = 0,
            bool partial_ip = false,
            std::shared_ptr<const BFCTLeafLabelLayout> label_layout = nullptr);
    // Append one live entry and return its local index. The capacity grows
    // geometrically, so a run of appends costs amortized O(entry width).
    // `x` must hold dim() floats, `num` num_numerical() floats, `cat`
    // cat_words() words and `bins` bin_columns() bins; each may be null when
    // that width is 0.
    size_t append(
            const float* x,
            const float* num,
            const uint64_t* cat,
            idx_t id,
            const uint32_t* bins,
            const BFCTSQ8Parameters* sq8 = nullptr);
    // Change the coordinate width, keeping every other column. New
    // coordinates are zero; dim == 0 drops them.
    void set_dim(size_t dim);

    size_t size() const { return size_; }
    size_t capacity() const { return capacity_; }
    bool empty() const { return size_ == 0; }
    size_t dim() const { return dim_; }
    size_t num_numerical() const { return num_numerical_; }
    size_t cat_words() const { return cat_words_; }
    size_t bin_columns() const { return bin_columns_; }
    bool has_codes() const { return with_codes_; }
    bool has_sq8_norms() const { return with_sq8_norms_; }
    const uint8_t* codes(size_t i) const { return codes_ + i * dim_; }
    const uint8_t* codes_data() const { return codes_; }
    uint8_t* codes_data() { return codes_; }
    // Encode entry i from its coordinates, and refresh its SQ8 norm and partial
    // norms if the leaf keeps them.
    void encode_attributes(size_t i, const BFCTSQ8Parameters& sq8);
    // The SQ8 norm of entry i from its codes (after the codes were read from a file);
    // only for a leaf that keeps them (has_sq8_norms()).
    void refresh_sq8_norm(size_t i, const BFCTSQ8Parameters& sq8);
    // sum_j (scale[j] code[j])^2 of entry i, in double; what refresh_sq8_norm stores.
    float decoded_sq8_norm(size_t i, const BFCTSQ8Parameters& sq8) const;
    float sq8_norm(size_t i) const { return sq8_norms_[i]; }

    // --- Partial norms (BFCTTree::partial_dims; the partial-dimension rejection) ---
    size_t partial_dims() const { return partial_dims_; }
    bool partial_ip() const { return partial_ip_; }
    // Two floats per entry, entry i at [2 i, 2 i + 1]; null when not kept.
    const float* partial_norms() const { return partial_norms_; }
    float* partial_norms_data() { return partial_norms_; }  // for read()
    // Keep (partial_dims > 0) or drop (0) the partial norms, and compute them for
    // every entry from its codes. Only for a leaf with codes; partial_dims < dim
    // once the codes are laid out.
    void set_partial_dims(size_t partial_dims, bool partial_ip, const BFCTSQ8Parameters& sq8);
    // The partial norms of entry i from its codes (fixed summation order, so the
    // same at every SIMD level); what encode_attributes stores.
    void decoded_partial_norms(size_t i, const BFCTSQ8Parameters& sq8, float out[2]) const;
    void refresh_partial_norms(size_t i, const BFCTSQ8Parameters& sq8);

    // --- Entry access ---
    const float* coords(size_t i) const { return coords_ + i * dim_; }
    float* coords(size_t i) { return coords_ + i * dim_; }
    idx_t id(size_t i) const { return ids_[i]; }
    bool is_deleted(size_t i) const { return deleted_[i] != 0; }
    // Number of tombstones among the size() entries. Not in the file: the
    // writers of the flags (set_deleted, set_entry, reset) keep it, and the
    // leaf filter skips the tombstone flags of a leaf without any.
    size_t tombstone_count() const { return tombstones_; }
    // Marking an entry deleted also marks its bins dead (kBFCTDeadBin), so that
    // the entry test of the node pruning never sees it. Clearing the flag
    // leaves the bins as they are: set_entry / set_attrs write live bins.
    void set_deleted(size_t i, bool deleted);
    // Gather / scatter one attribute entry in the caller's row-major format
    // (num_numerical() floats, cat_words() words, bin_columns() bins). Null
    // pointers are skipped. Gathering an entry's labels searches every
    // inverted list of the leaf; get_label_rows gathers every entry's in one
    // scan.
    void get_attrs(size_t i, float* num, uint64_t* cat) const;
    void get_bins(size_t i, uint32_t* bins) const;
    void set_attrs(size_t i, const float* num, const uint64_t* cat, const uint32_t* bins);
    // Overwrite a whole entry and mark it live. `x` is ignored when dim() == 0.
    void set_entry(
            size_t i,
            const float* x,
            const float* num,
            const uint64_t* cat,
            idx_t id,
            const uint32_t* bins,
            const BFCTSQ8Parameters* sq8 = nullptr);

    // --- Column access for the leaf filter kernels ---
    const uint8_t* deleted_data() const { return deleted_; }
    const uint32_t* bin_column(size_t j) const { return bins_ + j * capacity_; }
    const float* numeric_column(size_t j) const { return num_ + j * capacity_; }

    // --- Labels (the bit columns and the inverted lists; see the class comment) ---
    // Label words held as bit columns, and whether some word is in the lists.
    size_t label_columns() const { return label_column_count_; }
    bool has_label_lists() const { return cat_words_ > label_column_count_; }
    // Bit column c (c < label_columns()): the label word of entry i at [i],
    // for size() entries (capacity() apart from the next column).
    const uint64_t* label_column(size_t c) const { return label_columns_ + c * capacity_; }
    uint64_t* label_column_data(size_t c) { return label_columns_ + c * capacity_; } // for read()
    // The label words of every entry in the caller's row-major format,
    // entry i at out[i * cat_words()], for size() entries.
    void get_label_rows(uint64_t* out) const;
    // OR into out[0 .. words) the label words [first, first + words) of the
    // live entries.
    void or_live_label_words(size_t first, size_t words, uint64_t* out) const;
    // Whether some live entry holds one of the labels of `need`, the label
    // words [first, first + words).
    bool live_entries_have_any_label(size_t first, size_t words, const uint64_t* need) const;
    // The leaf filter of a label condition of an attribute held in the
    // lists, as an entry mask (entry i at bit i % 64 of out[i / 64],
    // ceil(size() / 64) words; tombstones included): the entries that hold at
    // least one (any_mode) or every label of the condition, given as
    // `nranges` ascending [lo, hi] pairs of label IDs
    // (BFCTDNFPredicate::cat_label_ranges). The condition of a Bitmap
    // attribute reads label_column instead.
    void label_match_mask(bool any_mode, const int32_t* ranges, size_t nranges, uint64_t* out) const;
    // Build the inverted lists from the pairs the writes of a reset leaf
    // collected (see the class comment). A no-op when the labels are finished.
    void finish_labels();
    // The inverted lists as they are held (finished labels only; the file
    // holds them as they are): label_key_count() label IDs, then
    // label_key_count() + 1 offsets (null when there is no list) and
    // label_entry_count() entry indices.
    size_t label_key_count() const;
    const uint32_t* label_keys_data() const;
    const uint32_t* label_offsets_data() const;
    const uint32_t* label_entries_data() const;
    size_t label_entry_count() const;
    // Install the inverted lists of a reset leaf whose entries were written
    // without labels (BFCTTree::read), instead of collecting the
    // pairs for finish_labels. Throws unless they are well formed: label IDs
    // strictly ascending, below 64 cat_words() and of words held in the
    // lists, offsets.size() ==
    // keys.size() + 1 with offsets[0] == 0, strictly increasing (no empty
    // list) and ending at entries.size(), and each list strictly ascending
    // below size(). Whether a label ID names a label of its attribute (and not
    // a padding bit past num_categories) is the caller's check: the storage
    // does not know the schema.
    void set_label_lists(std::vector<uint32_t> keys, std::vector<uint32_t> offsets, std::vector<uint32_t> entries);
    // Bytes the labels occupy: the bit columns, the list elements in use and
    // the per-entry counts of size() entries (not their spare capacity, as
    // the other leaf payloads in get_index_stats()).
    size_t label_bytes() const;
    // The first line of the label lists, for the leaf prefetch (null without
    // lists; the bit columns are prefetched through label_column).
    const void* label_prefetch_address() const;
    const idx_t* ids_data() const { return ids_; }
    const float* coords_data() const { return coords_; }

private:
    // Allocate a block for `capacity` entries of the current widths and copy the
    // first size_ entries of every column into it (the rest is zero).
    void relayout(size_t capacity, size_t dim);
    // Replace the labels of entry i with the set bits of `cat` (cat_words_ words).
    // The words of the bit columns are written there, the others to the lists.
    void set_labels(size_t i, const uint64_t* cat);
    // Throw unless the labels are finished (finish_labels).
    void check_labels_finished() const;

    // What the node test of a leaf reads (bins_, size_, capacity_) comes
    // first, so that it shares a cache line of the BFCTNode record.
    uint32_t* bins_ = nullptr;
    uint32_t size_ = 0;
    uint32_t capacity_ = 0;
    uint32_t tombstones_ = 0; // deleted_ flags set among the size_ entries
    uint8_t* block_ = nullptr; // owns the allocation; section pointers below
    uint8_t* deleted_ = nullptr;
    float* num_ = nullptr;
    idx_t* ids_ = nullptr;
    float* coords_ = nullptr;
    uint8_t* codes_ = nullptr;
    uint64_t* label_columns_ = nullptr;
    float* sq8_norms_ = nullptr;
    float* partial_norms_ = nullptr;
    bool with_codes_ = false;
    bool with_sq8_norms_ = false;
    bool partial_ip_ = false;
    uint32_t partial_dims_ = 0;
    size_t block_bytes_ = 0;
    uint32_t dim_ = 0;
    uint32_t num_numerical_ = 0;
    uint32_t cat_words_ = 0;
    uint32_t bin_columns_ = 0;
    uint32_t label_column_count_ = 0;
    // Where each label word is held (null: every word in the lists).
    std::shared_ptr<const BFCTLeafLabelLayout> label_layout_;
    // Whether label word w is a bit column (its column then
    // label_layout_->word_column[w]).
    bool is_label_column(size_t w) const {
        return label_layout_ != nullptr && label_layout_->word_column[w] != BFCTLeafLabelLayout::kListWord;
    }
    // The inverted lists (see the class comment; label_offsets_ has one more
    // element than label_keys_, or none without labels, however the leaf
    // lost them), and per entry the number of its labels in the lists
    // (capacity entries when has_label_lists(), none otherwise; 0 lets a
    // write skip removing the entry from the lists).
    std::vector<uint32_t> label_keys_;
    std::vector<uint32_t> label_offsets_;
    std::vector<uint32_t> label_entries_;
    std::vector<uint32_t> label_counts_;
    // While filling (after reset), the pairs (label ID << 32 | entry)
    // collected for finish_labels.
    bool filling_ = false;
    std::vector<uint64_t> pending_labels_;
    // The list of label ID `id` ([begin, end) in label_entries_); empty when
    // no entry holds it.
    std::pair<size_t, size_t> label_list(uint32_t id) const;
};

} // namespace faiss

#endif // FAISS_IMPL_BFCT_LEAF_STORAGE_H
