/*
 * Copyright (c) 2026 The BFCT Authors.
 *
 * This source code is licensed under the MIT license found in the
 * LICENSE file in the root directory of this source tree.
 */

#include <faiss/impl/bfct/LeafStorage.h>

#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>
#include <new>

#include <faiss/impl/FaissAssert.h>
#include <faiss/impl/bfct/TreeHelpers-inl.h>
#include <faiss/utils/simd_impl/bfct_dispatch.h>

namespace faiss {

using namespace bfct_internal;

// ---------------------------------------------------------------------------
// BFCTLeafStorage
// ---------------------------------------------------------------------------

namespace {

constexpr size_t kLeafSectionAlign = 64;

inline size_t align_leaf_section(size_t bytes) {
    return (bytes + kLeafSectionAlign - 1) & ~(kLeafSectionAlign - 1);
}

// Byte offsets of the sections of a leaf block (see BFCTLeafStorage).
struct LeafBlockLayout {
    size_t bins = 0;
    size_t num = 0;
    size_t labels = 0;
    size_t ids = 0;
    size_t sq8_norms = 0;
    size_t partial_norms = 0;
    size_t coords = 0;
    size_t codes = 0;
    size_t total = 0;

    LeafBlockLayout(
            size_t capacity,
            size_t dim,
            size_t num_numeric,
            size_t bin_columns,
            size_t label_columns,
            bool with_codes,
            bool with_sq8_norms,
            bool with_partial_norms) {
        bins = align_leaf_section(capacity * sizeof(uint8_t));
        num = bins + align_leaf_section(bin_columns * capacity * sizeof(uint32_t));
        labels = num + align_leaf_section(num_numeric * capacity * sizeof(float));
        ids = labels + align_leaf_section(label_columns * capacity * sizeof(uint64_t));
        sq8_norms = ids + align_leaf_section(capacity * sizeof(idx_t));
        partial_norms = sq8_norms + (with_codes && with_sq8_norms ? align_leaf_section(capacity * sizeof(float)) : 0);
        codes = partial_norms + (with_codes && with_partial_norms ? align_leaf_section(2 * capacity * sizeof(float)) : 0);
        coords = codes + (with_codes ? align_leaf_section(capacity * dim) : 0);
        total = coords + align_leaf_section(capacity * dim * sizeof(float));
    }
};

} // anonymous namespace

void BFCTSQ8Parameters::encode(const float* x, uint8_t* out) const {
    // The SIMD kernels evaluate (x-min)*inv_scale in float32 for every
    // dimension; parameters where that is not exact enough take the scalar
    // path, which switches those dimensions to double.
    if (!float_path_safe) {
        encode_scalar(x, out);
        return;
    }
    detail::bfct_select_sq8_encode()(x, out, min.data(), inv_scale.data(), min.size());
}

BFCTLeafStorage::BFCTLeafStorage(const BFCTLeafStorage& other) {
    *this = other;
}

BFCTLeafStorage& BFCTLeafStorage::operator=(const BFCTLeafStorage& other) {
    if (this == &other) {
        return *this;
    }
    clear();
    num_numerical_ = other.num_numerical_;
    cat_words_ = other.cat_words_;
    bin_columns_ = other.bin_columns_;
    label_column_count_ = other.label_column_count_;
    label_layout_ = other.label_layout_;
    dim_ = other.dim_;
    with_codes_ = other.with_codes_;
    with_sq8_norms_ = other.with_sq8_norms_;
    partial_ip_ = other.partial_ip_;
    partial_dims_ = other.partial_dims_;
    if (other.block_ != nullptr) {
        // Same capacity, so the sections line up and one copy suffices.
        relayout(other.capacity_, other.dim_);
        std::copy_n(other.block_, other.block_bytes_, block_);
    }
    size_ = other.size_;
    tombstones_ = other.tombstones_;
    label_keys_ = other.label_keys_;
    label_offsets_ = other.label_offsets_;
    label_entries_ = other.label_entries_;
    label_counts_ = other.label_counts_;
    filling_ = other.filling_;
    pending_labels_ = other.pending_labels_;
    return *this;
}

BFCTLeafStorage::BFCTLeafStorage(BFCTLeafStorage&& other) noexcept {
    *this = std::move(other);
}

BFCTLeafStorage& BFCTLeafStorage::operator=(BFCTLeafStorage&& other) noexcept {
    if (this == &other) {
        return *this;
    }
    clear();
    bins_ = other.bins_;
    block_ = other.block_;
    deleted_ = other.deleted_;
    num_ = other.num_;
    ids_ = other.ids_;
    coords_ = other.coords_;
    codes_ = other.codes_;
    label_columns_ = other.label_columns_;
    sq8_norms_ = other.sq8_norms_;
    partial_norms_ = other.partial_norms_;
    with_codes_ = other.with_codes_;
    with_sq8_norms_ = other.with_sq8_norms_;
    partial_ip_ = other.partial_ip_;
    partial_dims_ = other.partial_dims_;
    block_bytes_ = other.block_bytes_;
    size_ = other.size_;
    capacity_ = other.capacity_;
    tombstones_ = other.tombstones_;
    dim_ = other.dim_;
    num_numerical_ = other.num_numerical_;
    cat_words_ = other.cat_words_;
    bin_columns_ = other.bin_columns_;
    label_column_count_ = other.label_column_count_;
    label_layout_ = std::move(other.label_layout_);
    label_keys_ = std::move(other.label_keys_);
    label_offsets_ = std::move(other.label_offsets_);
    label_entries_ = std::move(other.label_entries_);
    label_counts_ = std::move(other.label_counts_);
    filling_ = other.filling_;
    pending_labels_ = std::move(other.pending_labels_);
    other.block_ = nullptr;
    other.clear();
    return *this;
}

BFCTLeafStorage::~BFCTLeafStorage() {
    clear();
}

void BFCTLeafStorage::clear() {
    if (block_ != nullptr) {
        ::operator delete(block_, std::align_val_t(kLeafSectionAlign));
    }
    bins_ = nullptr;
    block_ = nullptr;
    deleted_ = nullptr;
    num_ = nullptr;
    ids_ = nullptr;
    coords_ = nullptr;
    codes_ = nullptr;
    label_columns_ = nullptr;
    sq8_norms_ = nullptr;
    partial_norms_ = nullptr;
    with_codes_ = false;
    with_sq8_norms_ = false;
    partial_ip_ = false;
    partial_dims_ = 0;
    block_bytes_ = 0;
    size_ = 0;
    capacity_ = 0;
    tombstones_ = 0;
    dim_ = 0;
    num_numerical_ = 0;
    cat_words_ = 0;
    bin_columns_ = 0;
    label_column_count_ = 0;
    label_layout_.reset();
    // clear() also releases the memory (a leaf that becomes an internal node).
    std::vector<uint32_t>().swap(label_keys_);
    std::vector<uint32_t>().swap(label_offsets_);
    std::vector<uint32_t>().swap(label_entries_);
    std::vector<uint32_t>().swap(label_counts_);
    filling_ = false;
    std::vector<uint64_t>().swap(pending_labels_);
}

void BFCTLeafStorage::relayout(size_t capacity, size_t dim) {
    FAISS_THROW_IF_NOT_MSG(
            capacity <= std::numeric_limits<uint32_t>::max() &&
                    dim <= std::numeric_limits<uint32_t>::max(),
            "BFCT leaf is too large");
    const bool with_partial = with_codes_ && partial_dims_ > 0;
    const LeafBlockLayout layout(
            capacity, dim, num_numerical_, bin_columns_, label_column_count_, with_codes_, with_sq8_norms_,
            with_partial);
    uint8_t* block = nullptr;
    if (layout.total > 0) {
        block = static_cast<uint8_t*>(
                ::operator new(layout.total, std::align_val_t(kLeafSectionAlign)));
        if (size_ > 0 && dim == dim_) {
            // The live coordinate/code prefixes are overwritten below. Zero
            // only metadata, spare entries and padding, retaining the same bytes
            // without writing the largest copied sections twice on append.
            std::fill_n(block, layout.codes, uint8_t(0));
            if (with_codes_) {
                const size_t code_end = layout.codes + size_ * dim;
                std::fill(block + code_end, block + layout.coords, uint8_t(0));
            }
            const size_t coord_end = layout.coords + size_ * dim * sizeof(float);
            std::fill(block + coord_end, block + layout.total, uint8_t(0));
        } else {
            // Width changes also need zero-filled new dimensions per entry.
            std::fill_n(block, layout.total, uint8_t(0));
        }
    }
    uint8_t* deleted = block;
    uint32_t* bins = reinterpret_cast<uint32_t*>(block + layout.bins);
    float* num = reinterpret_cast<float*>(block + layout.num);
    uint64_t* label_columns = reinterpret_cast<uint64_t*>(block + layout.labels);
    idx_t* ids = reinterpret_cast<idx_t*>(block + layout.ids);
    float* coords = reinterpret_cast<float*>(block + layout.coords);
    uint8_t* codes = with_codes_ && dim > 0 ? block + layout.codes : nullptr;
    float* sq8_norms = with_sq8_norms_ ? reinterpret_cast<float*>(block + layout.sq8_norms) : nullptr;
    float* partial_norms = with_partial ? reinterpret_cast<float*>(block + layout.partial_norms) : nullptr;

    // Carry the live prefix of every column over to the new stride.
    const size_t n = size_;
    if (n > 0) {
        std::copy_n(deleted_, n, deleted);
        for (size_t j = 0; j < bin_columns_; ++j) {
            std::copy_n(bins_ + j * capacity_, n, bins + j * capacity);
        }
        for (size_t j = 0; j < num_numerical_; ++j) {
            std::copy_n(num_ + j * capacity_, n, num + j * capacity);
        }
        for (size_t c = 0; c < label_column_count_; ++c) {
            std::copy_n(label_columns_ + c * capacity_, n, label_columns + c * capacity);
        }
        std::copy_n(ids_, n, ids);
        if (with_sq8_norms_ && sq8_norms_ != nullptr) std::copy_n(sq8_norms_, n, sq8_norms);
        // Absent before set_partial_dims lays the section out; it fills it then.
        if (with_partial && partial_norms_ != nullptr) std::copy_n(partial_norms_, 2 * n, partial_norms);
        const size_t kept_dim = std::min<size_t>(dim, dim_);
        if (dim == dim_ && kept_dim > 0) {
            // Ordinary capacity growth keeps the entry stride. Copy each
            // contiguous payload once instead of two small copies per entry.
            std::copy_n(coords_, n * dim, coords);
            if (with_codes_) std::copy_n(codes_, n * dim, codes);
        } else {
            for (size_t i = 0; i < n && kept_dim > 0; ++i) {
                std::copy_n(coords_ + i * dim_, kept_dim, coords + i * dim);
                if (with_codes_) std::copy_n(codes_ + i * dim_, kept_dim, codes + i * dim);
            }
        }
    }
    if (block_ != nullptr) {
        ::operator delete(block_, std::align_val_t(kLeafSectionAlign));
    }
    block_ = block;
    bins_ = bins;
    deleted_ = deleted;
    num_ = num;
    label_columns_ = label_columns;
    ids_ = ids;
    coords_ = coords;
    codes_ = codes;
    sq8_norms_ = sq8_norms;
    partial_norms_ = partial_norms;
    block_bytes_ = layout.total;
    capacity_ = static_cast<uint32_t>(capacity);
    dim_ = static_cast<uint32_t>(dim);
    // The label lists do not move; only the per-entry counts follow the capacity.
    if (has_label_lists()) {
        label_counts_.resize(capacity, 0);
    }
}

void BFCTLeafStorage::reset(
        size_t n,
        size_t dim,
        size_t num_numerical,
        size_t cat_words,
        size_t bin_columns,
        bool with_codes,
        bool with_sq8_norms,
        size_t partial_dims,
        bool partial_ip,
        std::shared_ptr<const BFCTLeafLabelLayout> label_layout) {
    clear();
    FAISS_THROW_IF_NOT_MSG(
            num_numerical <= std::numeric_limits<uint32_t>::max() &&
                    cat_words <= std::numeric_limits<uint32_t>::max(),
            "BFCT leaf is too wide");
    FAISS_THROW_IF_NOT_MSG(
            bin_columns == 0 || bin_columns == num_numerical,
            "BFCT leaf bin columns must be 0 or one per numerical attribute");
    // Label IDs are 64 w + b below 2^31 (a condition's ranges are int32).
    FAISS_THROW_IF_NOT_MSG(
            cat_words <= static_cast<size_t>(std::numeric_limits<int32_t>::max() / 64),
            "BFCT leaf has too many label words");
    num_numerical_ = static_cast<uint32_t>(num_numerical);
    cat_words_ = static_cast<uint32_t>(cat_words);
    bin_columns_ = static_cast<uint32_t>(bin_columns);
    if (label_layout != nullptr) {
        FAISS_THROW_IF_NOT_MSG(
                label_layout->word_column.size() == cat_words && label_layout->columns <= cat_words,
                "BFCT leaf label layout does not match the label words");
        label_column_count_ = label_layout->columns;
        // A layout without columns is that of no layout.
        if (label_column_count_ > 0) label_layout_ = std::move(label_layout);
    }
    with_codes_ = with_codes;
    with_sq8_norms_ = with_codes && with_sq8_norms;
    FAISS_THROW_IF_NOT_MSG(
            partial_dims <= std::numeric_limits<uint32_t>::max(), "BFCT partial dims are too large");
    partial_dims_ = with_codes ? static_cast<uint32_t>(partial_dims) : 0;
    partial_ip_ = partial_dims_ > 0 && partial_ip;
    dim_ = static_cast<uint32_t>(dim);
    if (n > 0) {
        relayout(n, dim);
    }
    size_ = static_cast<uint32_t>(n);
    // The writes that fill the entries collect their list labels (finish_labels).
    filling_ = has_label_lists();
}

size_t BFCTLeafStorage::append(
        const float* x,
        const float* num,
        const uint64_t* cat,
        idx_t id,
        const uint32_t* bins,
        const BFCTSQ8Parameters* sq8) {
    // An append is an update: the labels of a reset leaf are built first.
    finish_labels();
    if (size_ == capacity_) {
        // Geometric growth keeps a run of appends amortized.
        const size_t grown = std::max<size_t>(2 * static_cast<size_t>(capacity_), 4);
        relayout(grown, dim_);
    }
    const size_t i = size_++;
    set_entry(i, x, num, cat, id, bins, sq8);
    return i;
}

void BFCTLeafStorage::set_dim(size_t dim) {
    if (dim == dim_) {
        return;
    }
    if (capacity_ == 0) {
        dim_ = static_cast<uint32_t>(dim);
        return;
    }
    relayout(capacity_, dim);
}

void BFCTLeafStorage::get_attrs(size_t i, float* num, uint64_t* cat) const {
    if (num != nullptr) {
        for (size_t j = 0; j < num_numerical_; ++j) {
            num[j] = num_[j * capacity_ + i];
        }
    }
    if (cat != nullptr && cat_words_ > 0) {
        std::fill_n(cat, cat_words_, uint64_t(0));
        for (size_t w = 0; label_column_count_ > 0 && w < cat_words_; ++w) {
            if (is_label_column(w)) cat[w] = label_column(label_layout_->word_column[w])[i];
        }
        if (!has_label_lists()) {
            return;
        }
        size_t left = label_counts_[i];
        if (left == 0) {
            return;
        }
        check_labels_finished();
        // One binary search per list of the leaf.
        const uint32_t entry = static_cast<uint32_t>(i);
        for (size_t k = 0; left > 0 && k < label_keys_.size(); ++k) {
            const auto first = label_entries_.begin() + label_offsets_[k];
            const auto last = label_entries_.begin() + label_offsets_[k + 1];
            if (std::binary_search(first, last, entry)) {
                const uint32_t id = label_keys_[k];
                cat[id / 64] |= uint64_t(1) << (id % 64);
                --left;
            }
        }
    }
}

void BFCTLeafStorage::set_deleted(size_t i, bool deleted) {
    const bool was = deleted_[i] != 0;
    if (was != deleted) {
        tombstones_ = deleted ? tombstones_ + 1 : tombstones_ - 1;
    }
    deleted_[i] = deleted ? 1 : 0;
    if (deleted) {
        for (size_t j = 0; j < bin_columns_; ++j) {
            bins_[j * capacity_ + i] = kBFCTDeadBin;
        }
    }
}

void BFCTLeafStorage::get_bins(size_t i, uint32_t* bins) const {
    if (bins != nullptr) {
        for (size_t j = 0; j < bin_columns_; ++j) {
            bins[j] = bins_[j * capacity_ + i];
        }
    }
}

void BFCTLeafStorage::set_attrs(
        size_t i,
        const float* num,
        const uint64_t* cat,
        const uint32_t* bins) {
    // New values without their bins would leave stale bins behind, which the
    // node test would then read as the entry's (a silently wrong pruning).
    FAISS_THROW_IF_NOT_MSG(
            bins != nullptr || num == nullptr || bin_columns_ == 0,
            "BFCT leaf entries with bin columns need their bins");
    if (bins != nullptr) {
        for (size_t j = 0; j < bin_columns_; ++j) {
            bins_[j * capacity_ + i] = bins[j];
        }
    }
    if (num != nullptr) {
        for (size_t j = 0; j < num_numerical_; ++j) {
            num_[j * capacity_ + i] = num[j];
        }
    }
    if (cat != nullptr && cat_words_ > 0) {
        set_labels(i, cat);
    }
}

void BFCTLeafStorage::check_labels_finished() const {
    FAISS_THROW_IF_NOT_MSG(!filling_, "BFCT leaf labels are read before finish_labels()");
}

std::pair<size_t, size_t> BFCTLeafStorage::label_list(uint32_t id) const {
    const auto it = std::lower_bound(label_keys_.begin(), label_keys_.end(), id);
    if (it == label_keys_.end() || *it != id) {
        return {0, 0};
    }
    const size_t k = static_cast<size_t>(it - label_keys_.begin());
    return {label_offsets_[k], label_offsets_[k + 1]};
}

void BFCTLeafStorage::finish_labels() {
    if (!filling_) {
        return;
    }
    filling_ = false;
    FAISS_THROW_IF_NOT_MSG(label_keys_.empty(), "BFCT leaf labels are filled twice");
    if (pending_labels_.empty()) {
        return;
    }
    // The offsets are 32-bit.
    FAISS_THROW_IF_NOT_MSG(
            pending_labels_.size() <= std::numeric_limits<uint32_t>::max(), "BFCT leaf holds too many labels");
    // Label-major order: each label's entries become one ascending list.
    std::sort(pending_labels_.begin(), pending_labels_.end());
    label_entries_.resize(pending_labels_.size());
    for (size_t p = 0; p < pending_labels_.size(); ++p) {
        const uint32_t id = static_cast<uint32_t>(pending_labels_[p] >> 32);
        if (label_keys_.empty() || label_keys_.back() != id) {
            label_keys_.push_back(id);
            label_offsets_.push_back(static_cast<uint32_t>(p));
        }
        label_entries_[p] = static_cast<uint32_t>(pending_labels_[p]);
    }
    label_offsets_.push_back(static_cast<uint32_t>(pending_labels_.size()));
    label_keys_.shrink_to_fit();
    label_offsets_.shrink_to_fit();
    std::vector<uint64_t>().swap(pending_labels_);
}

size_t BFCTLeafStorage::label_key_count() const {
    check_labels_finished();
    return label_keys_.size();
}

const uint32_t* BFCTLeafStorage::label_keys_data() const {
    check_labels_finished();
    return label_keys_.data();
}

const uint32_t* BFCTLeafStorage::label_offsets_data() const {
    check_labels_finished();
    return label_offsets_.empty() ? nullptr : label_offsets_.data();
}

const uint32_t* BFCTLeafStorage::label_entries_data() const {
    check_labels_finished();
    return label_entries_.data();
}

size_t BFCTLeafStorage::label_entry_count() const {
    check_labels_finished();
    return label_entries_.size();
}

void BFCTLeafStorage::set_label_lists(
        std::vector<uint32_t> keys,
        std::vector<uint32_t> offsets,
        std::vector<uint32_t> entries) {
    // Only a reset leaf whose writes collected no labels: the lists replace
    // the pairs, so there must be none to lose.
    FAISS_THROW_IF_NOT_MSG(
            filling_ && pending_labels_.empty() && label_keys_.empty(),
            "BFCT leaf labels can only be installed in a reset leaf without labels");
    FAISS_THROW_IF_NOT_MSG(
            offsets.size() == keys.size() + 1 && offsets[0] == 0 && offsets.back() == entries.size(),
            "BFCT leaf label lists have invalid offsets");
    const uint64_t key_end = 64 * static_cast<uint64_t>(cat_words_);
    for (size_t k = 0; k < keys.size(); ++k) {
        FAISS_THROW_IF_NOT_MSG(
                keys[k] < key_end && (k == 0 || keys[k] > keys[k - 1]) && !is_label_column(keys[k] / 64),
                "BFCT leaf label lists have label IDs out of order or out of range");
        FAISS_THROW_IF_NOT_MSG(offsets[k + 1] > offsets[k], "BFCT leaf label lists have an empty list");
        // offsets.back() == entries.size() alone does not bound the inner
        // ones: a later offset may still decrease, and this list is read now.
        FAISS_THROW_IF_NOT_MSG(offsets[k + 1] <= entries.size(), "BFCT leaf label lists have invalid offsets");
        for (size_t p = offsets[k]; p < offsets[k + 1]; ++p) {
            FAISS_THROW_IF_NOT_MSG(
                    entries[p] < size_ && (p == offsets[k] || entries[p] > entries[p - 1]),
                    "BFCT leaf label lists have entries out of order or out of range");
        }
    }
    for (const uint32_t entry : entries) {
        ++label_counts_[entry];
    }
    filling_ = false;
    if (keys.empty()) {
        return; // no lists, as finish_labels leaves a leaf without labels
    }
    label_keys_ = std::move(keys);
    label_offsets_ = std::move(offsets);
    label_entries_ = std::move(entries);
}

void BFCTLeafStorage::set_labels(size_t i, const uint64_t* cat) {
    // The words of the bit columns are written in place; the rest of this
    // function keeps the lists of the other words.
    for (size_t w = 0; label_column_count_ > 0 && w < cat_words_; ++w) {
        if (is_label_column(w)) label_column_data(label_layout_->word_column[w])[i] = cat[w];
    }
    if (!has_label_lists()) {
        return;
    }
    if (filling_ && label_counts_[i] == 0) {
        // A reset leaf being filled: collect the pairs for finish_labels.
        uint32_t count = 0;
        for (size_t word_idx = 0; word_idx < cat_words_; ++word_idx) {
            if (is_label_column(word_idx)) continue;
            for (uint64_t bits = cat[word_idx]; bits != 0; bits &= bits - 1) {
                const uint64_t id = 64 * word_idx + static_cast<size_t>(lowest_bit(bits));
                pending_labels_.push_back((id << 32) | i);
                ++count;
            }
        }
        label_counts_[i] = count;
        return;
    }
    // An entry written twice while filling: build the lists first.
    finish_labels();
    const uint32_t entry = static_cast<uint32_t>(i);
    if (label_counts_[i] > 0) {
        // Drop entry i from every list that holds it, and the lists it empties.
        size_t kept_keys = 0;
        size_t kept = 0;
        for (size_t k = 0; k < label_keys_.size(); ++k) {
            const size_t begin = label_offsets_[k];
            const size_t end = label_offsets_[k + 1];
            label_offsets_[kept_keys] = static_cast<uint32_t>(kept);
            for (size_t p = begin; p < end; ++p) {
                if (label_entries_[p] != entry) {
                    label_entries_[kept++] = label_entries_[p];
                }
            }
            if (kept > label_offsets_[kept_keys]) {
                label_keys_[kept_keys++] = label_keys_[k];
            }
        }
        label_keys_.resize(kept_keys);
        label_offsets_.resize(kept_keys + 1);
        label_offsets_[kept_keys] = static_cast<uint32_t>(kept);
        label_entries_.resize(kept);
        // A leaf without lists holds no offset either (as finish_labels and
        // set_label_lists leave it), so that label_bytes() does not depend on
        // how the leaf lost its labels and a leaf read from a file reports
        // the same.
        if (kept_keys == 0) {
            label_offsets_.clear();
        }
    }
    // Entry i is now in no list. Its count follows the lists: 0 until it has
    // joined the lists of its new labels (set at the end), so that a throw
    // below (the size check, an allocation) leaves the count and the lists
    // consistent.
    label_counts_[i] = 0;
    // The new labels of the entry, ascending.
    thread_local std::vector<uint32_t> ids;
    ids.clear();
    for (size_t word_idx = 0; word_idx < cat_words_; ++word_idx) {
        if (is_label_column(word_idx)) continue;
        for (uint64_t bits = cat[word_idx]; bits != 0; bits &= bits - 1) {
            ids.push_back(static_cast<uint32_t>(64 * word_idx + static_cast<size_t>(lowest_bit(bits))));
        }
    }
    if (ids.empty()) {
        return;
    }
    FAISS_THROW_IF_NOT_MSG(
            label_entries_.size() + ids.size() < std::numeric_limits<uint32_t>::max(),
            "BFCT leaf holds too many labels");
    // Entry i is now in no list: add it to the lists of its labels. For label
    // j (ascending), key[j] is the position of its list in label_keys_ (where
    // a new list goes, if no entry holds the label), and pos[j] the position
    // of entry i in label_entries_ (each list ascends; a new list starts
    // where the next one does). Both ascend with j, so the arrays grow from
    // the back, one block per label, each moved by memmove (and the offsets
    // raised) by the number of labels before it: O(lists + entries) moves in
    // all, where inserting the labels one by one moved the arrays' tails and
    // raised the offsets once per label.
    const size_t m = ids.size();
    const size_t old_keys = label_keys_.size();
    const size_t old_entries = label_entries_.size();
    thread_local std::vector<size_t> key;
    thread_local std::vector<size_t> pos;
    thread_local std::vector<uint8_t> exists;
    key.resize(m);
    pos.resize(m);
    exists.resize(m);
    size_t added_keys = 0;
    {
        auto it = label_keys_.begin();
        for (size_t j = 0; j < m; ++j) {
            it = std::lower_bound(it, label_keys_.end(), ids[j]);
            const size_t k = static_cast<size_t>(it - label_keys_.begin());
            key[j] = k;
            exists[j] = it != label_keys_.end() && *it == ids[j];
            const size_t begin = k < old_keys ? label_offsets_[k] : old_entries;
            if (exists[j]) {
                const auto first = label_entries_.begin() + static_cast<ptrdiff_t>(begin);
                const auto last = label_entries_.begin() + static_cast<ptrdiff_t>(label_offsets_[k + 1]);
                pos[j] = static_cast<size_t>(std::lower_bound(first, last, entry) - label_entries_.begin());
            } else {
                pos[j] = begin;
                ++added_keys;
            }
        }
    }
    // The entries: those from pos[j] up move by j + 1.
    label_entries_.resize(old_entries + m);
    uint32_t* const entries = label_entries_.data();
    size_t block_end = old_entries;
    for (size_t j = m; j-- > 0;) {
        // An empty block (the entry goes at the block's end) moves nothing;
        // its destination may then be one past the array's end.
        if (block_end > pos[j]) {
            std::memmove(entries + pos[j] + j + 1, entries + pos[j], (block_end - pos[j]) * sizeof(uint32_t));
        }
        entries[pos[j] + j] = entry;
        block_end = pos[j];
    }
    // The keys and the offsets: the old lists past label j's move by the new
    // lists up to label j and start j + 1 entries later.
    const size_t new_keys = old_keys + added_keys;
    label_keys_.resize(new_keys);
    if (label_offsets_.empty()) {
        label_offsets_.push_back(0);
    }
    label_offsets_.resize(new_keys + 1);
    uint32_t* const keys = label_keys_.data();
    uint32_t* const offsets = label_offsets_.data();
    size_t shift = added_keys; // new lists among the labels 0 .. j
    size_t block_hi = old_keys;
    for (size_t j = m; j-- > 0;) {
        const size_t k = key[j];
        const size_t block_lo = exists[j] ? k + 1 : k;
        if (block_hi > block_lo) {
            std::memmove(keys + block_lo + shift, keys + block_lo, (block_hi - block_lo) * sizeof(uint32_t));
        }
        for (size_t t = block_hi; t-- > block_lo;) {
            offsets[t + shift] = offsets[t] + static_cast<uint32_t>(j + 1);
        }
        if (exists[j]) {
            // Entry i joins list k, which starts after the j labels before.
            keys[k + shift] = keys[k];
            offsets[k + shift] = offsets[k] + static_cast<uint32_t>(j);
        } else {
            --shift;
            // A new list holding entry i alone.
            keys[k + shift] = ids[j];
            offsets[k + shift] = static_cast<uint32_t>(pos[j] + j);
        }
        block_hi = k;
    }
    offsets[new_keys] = static_cast<uint32_t>(old_entries + m);
    label_counts_[i] = static_cast<uint32_t>(m);
}

void BFCTLeafStorage::get_label_rows(uint64_t* out) const {
    check_labels_finished();
    std::fill_n(out, static_cast<size_t>(size_) * cat_words_, uint64_t(0));
    for (size_t w = 0; label_column_count_ > 0 && w < cat_words_; ++w) {
        if (!is_label_column(w)) continue;
        const uint64_t* column = label_column(label_layout_->word_column[w]);
        for (size_t i = 0; i < size_; ++i) out[i * cat_words_ + w] = column[i];
    }
    for (size_t k = 0; k < label_keys_.size(); ++k) {
        const uint32_t id = label_keys_[k];
        for (size_t p = label_offsets_[k]; p < label_offsets_[k + 1]; ++p) {
            out[label_entries_[p] * static_cast<size_t>(cat_words_) + id / 64] |= uint64_t(1) << (id % 64);
        }
    }
}

void BFCTLeafStorage::or_live_label_words(size_t first, size_t words, uint64_t* out) const {
    check_labels_finished();
    // The bit columns: the OR of the live entries' words.
    for (size_t w = 0; label_column_count_ > 0 && w < words; ++w) {
        if (!is_label_column(first + w)) continue;
        const uint64_t* column = label_column(label_layout_->word_column[first + w]);
        uint64_t value = 0;
        if (tombstones_ == 0) {
            for (size_t i = 0; i < size_; ++i) value |= column[i];
        } else {
            for (size_t i = 0; i < size_; ++i) value |= deleted_[i] == 0 ? column[i] : 0;
        }
        out[w] |= value;
    }
    // The lists hold no label of a column word, so the scan below skips them.
    const uint32_t lo = static_cast<uint32_t>(64 * first);
    const uint32_t end = static_cast<uint32_t>(64 * (first + words));
    for (size_t k = static_cast<size_t>(std::lower_bound(label_keys_.begin(), label_keys_.end(), lo) - label_keys_.begin());
         k < label_keys_.size() && label_keys_[k] < end; ++k) {
        for (size_t p = label_offsets_[k]; p < label_offsets_[k + 1]; ++p) {
            if (deleted_[label_entries_[p]] == 0) {
                const uint32_t rel = label_keys_[k] - lo;
                out[rel / 64] |= uint64_t(1) << (rel % 64);
                break;
            }
        }
    }
}

bool BFCTLeafStorage::live_entries_have_any_label(size_t first, size_t words, const uint64_t* need) const {
    check_labels_finished();
    for (size_t word_idx = 0; word_idx < words; ++word_idx) {
        if (need[word_idx] != 0 && is_label_column(first + word_idx)) {
            const uint64_t* column = label_column(label_layout_->word_column[first + word_idx]);
            for (size_t i = 0; i < size_; ++i) {
                if ((column[i] & need[word_idx]) != 0 && deleted_[i] == 0) {
                    return true;
                }
            }
            continue;
        }
        for (uint64_t bits = need[word_idx]; bits != 0; bits &= bits - 1) {
            const uint32_t id = static_cast<uint32_t>(64 * (first + word_idx) + static_cast<size_t>(lowest_bit(bits)));
            const auto [begin, end] = label_list(id);
            for (size_t p = begin; p < end; ++p) {
                if (deleted_[label_entries_[p]] == 0) {
                    return true;
                }
            }
        }
    }
    return false;
}

void BFCTLeafStorage::label_match_mask(bool any_mode, const int32_t* ranges, size_t nranges, uint64_t* out) const {
    check_labels_finished();
    const size_t n = size_;
    const size_t mask_words = (n + 63) / 64;
    // The ranges ascend, so each binary search over the leaf's labels starts
    // where the previous one ended.
    auto key = label_keys_.begin();
    auto set_list_bits = [&](size_t k, uint64_t* mask) {
        for (size_t p = label_offsets_[k]; p < label_offsets_[k + 1]; ++p) {
            const size_t i = label_entries_[p];
            mask[i / 64] |= uint64_t(1) << (i % 64);
        }
    };
    if (any_mode) {
        // One binary search per range of the condition; the lists of the
        // labels in the range follow it.
        std::fill_n(out, mask_words, uint64_t(0));
        for (size_t r = 0; r < nranges; ++r) {
            const uint32_t lo = static_cast<uint32_t>(ranges[2 * r]);
            const uint32_t hi = static_cast<uint32_t>(ranges[2 * r + 1]);
            key = std::lower_bound(key, label_keys_.end(), lo);
            for (; key != label_keys_.end() && *key <= hi; ++key) {
                set_list_bits(static_cast<size_t>(key - label_keys_.begin()), out);
            }
        }
        return;
    }
    // Superset: the entries that hold every label. First the list of each
    // label; a label no entry holds leaves no entry at all.
    thread_local std::vector<size_t> lists;
    lists.clear();
    for (size_t r = 0; r < nranges; ++r) {
        for (int32_t label = ranges[2 * r]; label <= ranges[2 * r + 1]; ++label) {
            key = std::lower_bound(key, label_keys_.end(), static_cast<uint32_t>(label));
            if (key == label_keys_.end() || *key != static_cast<uint32_t>(label)) {
                std::fill_n(out, mask_words, uint64_t(0));
                return;
            }
            lists.push_back(static_cast<size_t>(key - label_keys_.begin()));
        }
    }
    if (lists.empty()) {
        // No label required: every entry.
        std::fill_n(out, mask_words, ~uint64_t(0));
        if (n % 64 != 0) {
            out[mask_words - 1] = (uint64_t(1) << (n % 64)) - 1;
        }
        return;
    }
    // The shortest list first, written straight into `out`; the others
    // narrow it down, shortest first, until no entry is left.
    auto length = [&](size_t k) { return label_offsets_[k + 1] - label_offsets_[k]; };
    std::sort(lists.begin(), lists.end(), [&](size_t a, size_t b) {
        return length(a) < length(b) || (length(a) == length(b) && a < b);
    });
    std::fill_n(out, mask_words, uint64_t(0));
    set_list_bits(lists[0], out);
    if (lists.size() == 1) {
        return;
    }
    thread_local std::vector<uint64_t> holds;
    holds.resize(mask_words);
    for (size_t j = 1; j < lists.size(); ++j) {
        std::fill_n(holds.data(), mask_words, uint64_t(0));
        set_list_bits(lists[j], holds.data());
        uint64_t left = 0;
        for (size_t word_idx = 0; word_idx < mask_words; ++word_idx) {
            out[word_idx] &= holds[word_idx];
            left |= out[word_idx];
        }
        if (left == 0) {
            return;
        }
    }
}

const void* BFCTLeafStorage::label_prefetch_address() const {
    return label_keys_.empty() ? nullptr : static_cast<const void*>(label_keys_.data());
}

size_t BFCTLeafStorage::label_bytes() const {
    // The elements in use, as get_index_stats() counts every leaf payload
    // (size(), not capacity()): the per-entry counts of
    // size() entries, though they are sized to capacity() (relayout), and the
    // lists without the spare capacity that label edits leave behind. A leaf
    // read from a file then reports what the built leaf did.
    return static_cast<size_t>(size_) * label_column_count_ * sizeof(uint64_t) +
            label_keys_.size() * sizeof(uint32_t) + label_offsets_.size() * sizeof(uint32_t) +
            label_entries_.size() * sizeof(uint32_t) +
            (has_label_lists() ? static_cast<size_t>(size_) * sizeof(uint32_t) : 0);
}

void BFCTLeafStorage::encode_attributes(size_t i, const BFCTSQ8Parameters& sq8) {
    sq8.encode(coords(i), codes_ + i * dim_);
    if (with_sq8_norms_) refresh_sq8_norm(i, sq8);
    if (partial_norms_ != nullptr) refresh_partial_norms(i, sq8);
}

float BFCTLeafStorage::decoded_sq8_norm(size_t i, const BFCTSQ8Parameters& sq8) const {
    // Sixteen running sums in a fixed order: the value is the same at every SIMD
    // level (this file is compiled for the baseline ISA and the order is written
    // out), and the independent sums let the compiler vectorize the loop. It runs
    // for every entry when an index is read, where one running sum in double took
    // about 0.9 s per 10^9 dimensions; this takes about 0.14 s, and differs from
    // the double sum by at most about 2e-7 relative.
    const uint8_t* c = codes_ + i * dim_;
    const float* scale = sq8.scale.data();
    constexpr size_t kLanes = 16;
    float sums[kLanes] = {};
    size_t j = 0;
    for (; j + kLanes <= dim_; j += kLanes) {
        for (size_t l = 0; l < kLanes; ++l) {
            const float v = scale[j + l] * static_cast<float>(c[j + l]);
            sums[l] += v * v;
        }
    }
    for (size_t l = 0; j < dim_; ++j, ++l) {
        const float v = scale[j] * static_cast<float>(c[j]);
        sums[l] += v * v;
    }
    double norm = 0.0;
    for (float s : sums) norm += s;
    return static_cast<float>(norm);
}

void BFCTLeafStorage::refresh_sq8_norm(size_t i, const BFCTSQ8Parameters& sq8) {
    sq8_norms_[i] = decoded_sq8_norm(i, sq8);
}

void BFCTLeafStorage::decoded_partial_norms(size_t i, const BFCTSQ8Parameters& sq8, float out[2]) const {
    // As decoded_sq8_norm: sixteen running sums in a fixed order per part, so
    // the value does not depend on the SIMD level and the loop vectorizes.
    const uint8_t* c = codes_ + i * dim_;
    const float* scale = sq8.scale.data();
    const float* min = sq8.min.data();
    const bool ip = partial_ip_;
    constexpr size_t kLanes = 16;
    auto part = [&](size_t begin, size_t end) {
        float sums[kLanes] = {};
        size_t j = begin;
        for (; j + kLanes <= end; j += kLanes) {
            for (size_t l = 0; l < kLanes; ++l) {
                const float y = scale[j + l] * static_cast<float>(c[j + l]);
                const float v = ip ? min[j + l] + y : y;
                sums[l] += v * v;
            }
        }
        for (size_t l = 0; j < end; ++j, ++l) {
            const float y = scale[j] * static_cast<float>(c[j]);
            const float v = ip ? min[j] + y : y;
            sums[l] += v * v;
        }
        double total = 0.0;
        for (float s : sums) total += s;
        return ip ? static_cast<float>(std::sqrt(total)) : static_cast<float>(total);
    };
    out[0] = part(0, partial_dims_);
    out[1] = part(partial_dims_, dim_);
}

void BFCTLeafStorage::refresh_partial_norms(size_t i, const BFCTSQ8Parameters& sq8) {
    decoded_partial_norms(i, sq8, partial_norms_ + 2 * i);
}

void BFCTLeafStorage::set_partial_dims(size_t partial_dims, bool partial_ip, const BFCTSQ8Parameters& sq8) {
    FAISS_THROW_IF_NOT_MSG(with_codes_ || partial_dims == 0, "BFCT partial norms need SQ8 codes");
    FAISS_THROW_IF_NOT_MSG(
            partial_dims <= std::numeric_limits<uint32_t>::max(), "BFCT partial dims are too large");
    const bool had = partial_dims_ > 0;
    partial_dims_ = static_cast<uint32_t>(partial_dims);
    partial_ip_ = partial_dims > 0 && partial_ip;
    if (capacity_ > 0 && had != (partial_dims > 0)) relayout(capacity_, dim_);
    if (partial_norms_ == nullptr) return;
    FAISS_THROW_IF_NOT_MSG(
            codes_ != nullptr && partial_dims_ < dim_, "BFCT partial norms need codes wider than partial_dims");
    for (size_t i = 0; i < size_; ++i) refresh_partial_norms(i, sq8);
}

void BFCTLeafStorage::set_entry(
        size_t i,
        const float* x,
        const float* num,
        const uint64_t* cat,
        idx_t id,
        const uint32_t* bins,
        const BFCTSQ8Parameters* sq8) {
    if (deleted_[i] != 0) {
        --tombstones_;
    }
    deleted_[i] = 0;
    ids_[i] = id;
    set_attrs(i, num, cat, bins);
    if (dim_ > 0 && x != nullptr) {
        std::copy_n(x, dim_, coords_ + i * dim_);
        if (with_codes_) {
            FAISS_THROW_IF_NOT_MSG(sq8 != nullptr, "SQ8 entry write requires parameters");
            encode_attributes(i, *sq8);
        }
    }
}

} // namespace faiss
