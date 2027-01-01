/*
 * Copyright (c) 2026 The BFCT Authors.
 *
 * This source code is licensed under the MIT license found in the
 * LICENSE file in the root directory of this source tree.
 */

#include <faiss/impl/bfct/AttributeSchema.h>

#include <algorithm>
#include <cmath>
#include <limits>

#include <faiss/impl/FaissAssert.h>
#include <faiss/impl/bfct/Binning.h>
#include <faiss/impl/bfct/TreeHelpers-inl.h>

namespace faiss {

using namespace bfct_internal;

// ---------------------------------------------------------------------------
// BFCTAttributeSchema
// ---------------------------------------------------------------------------

namespace {

void check_add_binning(BFCTBinning binning) {
    FAISS_THROW_IF_NOT_MSG(
            binning == BFCTBinning::Uniform || binning == BFCTBinning::Quantile,
            "numerical attribute binning must be Uniform or Quantile (Explicit edges are set with "
            "set_numerical_edges / set_int32_edges)");
}

// FNV-1a over bytes, the digest of the bin tables.
uint64_t fnv1a(uint64_t h, const void* data, size_t size) {
    const unsigned char* bytes = static_cast<const unsigned char*>(data);
    for (size_t i = 0; i < size; ++i) {
        h ^= bytes[i];
        h *= 0x100000001b3ULL;
    }
    return h;
}

// Whether attribute `spec` maps its values or labels through a table.
bool has_table(const BFCTAttributeSpec& spec) {
    return spec.kind == BFCTAttrKind::Numerical ? spec.binning != BFCTBinning::Uniform : spec.label_bins > 0;
}

} // namespace

void BFCTAttributeSchema::add_numerical(float min_v, float max_v, int bins, BFCTBinning binning) {
    check_add_binning(binning);
    check_finite(min_v, "numerical attribute min");
    check_finite(max_v, "numerical attribute max");
    if (min_v > max_v) {
        FAISS_THROW_MSG("numerical attribute min must be <= max");
    }
    if (bins <= 0) {
        FAISS_THROW_MSG("numerical attribute bins must be > 0");
    }
    BFCTAttributeSpec spec;
    spec.kind = BFCTAttrKind::Numerical;
    spec.min_val = min_v;
    spec.max_val = max_v;
    spec.bins = bins;
    spec.binning = binning;
    specs_.push_back(spec);
    finalize();
}

void BFCTAttributeSchema::add_int32(int32_t min_v, int32_t max_v, int bins, BFCTBinning binning) {
    check_add_binning(binning);
    if (min_v > max_v) {
        FAISS_THROW_MSG("int32 attribute min must be <= max");
    }
    if (bins <= 0) {
        FAISS_THROW_MSG("int32 attribute bins must be > 0");
    }
    BFCTAttributeSpec spec;
    spec.kind = BFCTAttrKind::Numerical;
    spec.value_type = BFCTValueType::Int32;
    spec.int_min = min_v;
    spec.int_max = max_v;
    spec.bins = bins;
    spec.binning = binning;
    specs_.push_back(spec);
    finalize();
}

void BFCTAttributeSchema::add_categorical(
        int num_categories,
        int bins,
        BFCTLabelPrior prior,
        BFCTLabelStorage storage) {
    if (num_categories <= 0) {
        FAISS_THROW_MSG("categorical attribute num_categories must be > 0");
    }
    FAISS_THROW_IF_NOT_MSG(bins >= 0, "categorical attribute bins must be >= 0 (0: one bit per label)");
    FAISS_THROW_IF_NOT_MSG(
            prior == BFCTLabelPrior::Uniform || prior == BFCTLabelPrior::Frequency,
            "categorical attribute label prior must be Uniform or Frequency");
    FAISS_THROW_IF_NOT_MSG(
            storage == BFCTLabelStorage::Lists || storage == BFCTLabelStorage::Bitmap ||
                    storage == BFCTLabelStorage::Auto,
            "categorical attribute label storage must be Lists, Bitmap or Auto");
    BFCTAttributeSpec spec;
    spec.kind = BFCTAttrKind::Categorical;
    spec.num_categories = num_categories;
    spec.label_storage = resolve_label_storage(num_categories, storage);
    // As many bins as labels or more: one bit per label, with nothing left of
    // the request.
    if (bins > 0 && bins < num_categories) {
        spec.label_bins = bins;
        spec.label_prior = prior;
    }
    specs_.push_back(spec);
    finalize();
}

void BFCTAttributeSchema::finalize() {
    int bit = 0;
    int num_slot = 0;
    int num_int32 = 0;
    int cat_word = 0;
    int label_column = 0;
    int num_categorical = 0;
    for (auto& spec : specs_) {
        // Every attribute starts on a fresh 64-bit word, so no bitmap word is
        // shared by two attributes. node_satisfies_dnf() tests one attribute
        // by scanning its words against the term's whole or/and bitmaps; if a
        // word held bits of two attributes, a match on one could make the
        // other pass, weakening pruning. The padding bits are never set.
        bit = (bit + 63) / 64 * 64;
        spec.bit_offset = bit;
        if (spec.kind == BFCTAttrKind::Numerical) {
            spec.bit_width = spec.bins;
            spec.value_slot = num_slot++;
            spec.cat_words = 0;
            num_int32 += spec.value_type == BFCTValueType::Int32 ? 1 : 0;
        } else {
            spec.cat_words = (spec.num_categories + 63) / 64;
            spec.bit_width = spec.label_bins > 0 ? spec.label_bins : spec.num_categories;
            spec.value_slot = cat_word;
            cat_word += spec.cat_words;
            // The Bitmap attributes' words take the leaf bit columns in spec order.
            if (spec.label_storage == BFCTLabelStorage::Bitmap) {
                spec.label_column = label_column;
                label_column += spec.cat_words;
            } else {
                spec.label_column = -1;
            }
            ++num_categorical;
        }
        bit += spec.bit_width;
    }
    total_bitmap_bits_ = bit;
    total_bitmap_words_ = (bit + 63) / 64;
    num_numerical_ = num_slot;
    num_int32_ = num_int32;
    num_categorical_ = num_categorical;
    total_cat_words_ = cat_word;
    derive_leaf_label_layout();

    // Bitmap summary layout: one summary word per
    // attribute, in spec order, once the node bitmap is wide enough.
    const bool summarized = total_bitmap_words_ >= kSummaryMinTotalWords;
    int summary_slot = 0;
    for (auto& spec : specs_) {
        if (summarized) {
            spec.summary_slot = summary_slot++;
            spec.bucket_words = ((spec.bit_width + 63) / 64 + 63) / 64;
        } else {
            spec.summary_slot = -1;
            spec.bucket_words = 0;
        }
    }
    num_summary_words_ = summary_slot;
    // Leaves are tested from their entries from
    // kNoLeafBitmapMinTotalWords on, provided the schema has a summary (the leaf
    // entry test starts from it; the summary threshold is the smaller one, so
    // it always has one here).
    leaves_have_no_bitmap_ = total_bitmap_words_ >= kNoLeafBitmapMinTotalWords && num_summary_words_ > 0;

    // Coarse words: every attribute of a leaf entry schema gets at most
    // kLeafCoarseWords words of its bitmap, `coarse_group` bins per bit, in
    // each node's coarse words (BFCTTree::coarse_arena). A label set (the
    // bins of the labels, with label bins) is copied exactly when it fits,
    // and has none otherwise (a coarse label bit could not decide a superset
    // condition).
    int coarse = 0;
    for (auto& spec : specs_) {
        spec.coarse_word = -1;
        spec.coarse_words = 0;
        spec.coarse_group = 0;
        if (!leaves_have_no_bitmap_ || kLeafCoarseWords <= 0) {
            continue;
        }
        const int words = (spec.bit_width + 63) / 64;
        if (words <= kLeafCoarseWords) {
            spec.coarse_group = 1;
            spec.coarse_words = words;
        } else if (spec.kind == BFCTAttrKind::Numerical) {
            const int bits = 64 * kLeafCoarseWords;
            spec.coarse_group = (spec.bins + bits - 1) / bits;
            const int coarse_bits = (spec.bins + spec.coarse_group - 1) / spec.coarse_group;
            spec.coarse_words = (coarse_bits + 63) / 64;
        } else {
            continue;
        }
        spec.coarse_word = coarse;
        coarse += spec.coarse_words;
    }
    num_coarse_words_ = coarse;
}

void BFCTAttributeSchema::derive_leaf_label_layout() {
    // Whether the layout held is that of the specs (no allocation).
    auto matches = [&](const BFCTLeafLabelLayout& layout) {
        if (layout.word_column.size() != static_cast<size_t>(total_cat_words_)) return false;
        uint32_t columns = 0;
        for (const auto& spec : specs_) {
            if (spec.kind != BFCTAttrKind::Categorical) continue;
            for (int w = 0; w < spec.cat_words; ++w) {
                const uint32_t want = spec.label_column < 0 ? BFCTLeafLabelLayout::kListWord
                                                            : static_cast<uint32_t>(spec.label_column + w);
                if (layout.word_column[static_cast<size_t>(spec.value_slot + w)] != want) return false;
            }
            if (spec.label_column >= 0) columns += static_cast<uint32_t>(spec.cat_words);
        }
        return layout.columns == columns;
    };
    bool any_bitmap = false;
    for (const auto& spec : specs_) {
        any_bitmap = any_bitmap || spec.label_column >= 0;
    }
    if (!any_bitmap) {
        leaf_label_layout_.reset();
        return;
    }
    if (leaf_label_layout_ && matches(*leaf_label_layout_)) {
        return;
    }
    auto layout = std::make_shared<BFCTLeafLabelLayout>();
    layout->word_column.assign(static_cast<size_t>(total_cat_words_), BFCTLeafLabelLayout::kListWord);
    for (const auto& spec : specs_) {
        if (spec.kind != BFCTAttrKind::Categorical || spec.label_column < 0) continue;
        for (int w = 0; w < spec.cat_words; ++w) {
            layout->word_column[static_cast<size_t>(spec.value_slot + w)] = static_cast<uint32_t>(spec.label_column + w);
        }
        layout->columns += static_cast<uint32_t>(spec.cat_words);
    }
    leaf_label_layout_ = std::move(layout);
}

void BFCTAttributeSchema::clear() {
    specs_.clear();
    bin_tables_.reset();
    finalize();
}

// ---------------------------------------------------------------------------
// Bin tables
// ---------------------------------------------------------------------------

BFCTBinTables BFCTAttributeSchema::copy_bin_tables() const {
    BFCTBinTables tables;
    if (bin_tables_) tables = *bin_tables_;
    tables.attrs.resize(specs_.size());
    return tables;
}

void BFCTAttributeSchema::install_bin_tables(BFCTBinTables tables) {
    // The digest covers the table of every attribute that maps values or
    // labels through one; the binning itself (learned or Explicit) does not
    // change the bins.
    const uint64_t kFnvBasis = 0xcbf29ce484222325ULL;
    // Hash one attribute's table into `h`.
    auto hash_attr = [&](uint64_t h, size_t attr_idx) {
        const BFCTBinTables::Attr& attr = tables.attrs[attr_idx];
        const uint64_t idx = attr_idx;
        const uint8_t trained = attr.trained ? 1 : 0;
        const uint64_t sizes[2] = {attr.edges.size(), attr.int_edges.size()};
        h = fnv1a(h, &idx, sizeof(idx));
        h = fnv1a(h, &trained, sizeof(trained));
        h = fnv1a(h, sizes, sizeof(sizes));
        h = fnv1a(h, attr.edges.data(), attr.edges.size() * sizeof(float));
        h = fnv1a(h, attr.int_edges.data(), attr.int_edges.size() * sizeof(int32_t));
        // Only label attributes have a label table, so the digest of a schema
        // with numerical tables alone is that of the edges as before.
        if (specs_[attr_idx].kind == BFCTAttrKind::Categorical) {
            const uint64_t label_count = attr.label_to_bin.size();
            const int32_t label_bins = specs_[attr_idx].label_bins;
            h = fnv1a(h, &label_count, sizeof(label_count));
            h = fnv1a(h, &label_bins, sizeof(label_bins));
            h = fnv1a(h, attr.label_to_bin.data(), attr.label_to_bin.size() * sizeof(uint32_t));
        }
        return h;
    };
    uint64_t h = kFnvBasis;
    bool any = false;
    for (size_t attr_idx = 0; attr_idx < specs_.size(); ++attr_idx) {
        BFCTBinTables::Attr& attr = tables.attrs[attr_idx];
        if (!has_table(specs_[attr_idx])) {
            attr.digest = 0;
            continue;
        }
        any = true;
        h = hash_attr(h, attr_idx);
        // The same bytes alone give the attribute's own digest, so relearning
        // one attribute's table
        // leaves the others' digests unchanged.
        const uint64_t own = hash_attr(kFnvBasis, attr_idx);
        attr.digest = own == 0 ? 1 : own;
    }
    // 0 stands for "no tables", which a schema with one never hashes to.
    tables.digest = !any ? 0 : (h == 0 ? 1 : h);
    bin_tables_ = std::make_shared<const BFCTBinTables>(std::move(tables));
}

uint64_t BFCTAttributeSchema::bin_table_digest(int attr_idx) const {
    FAISS_THROW_IF_NOT_FMT(
            attr_idx >= 0 && attr_idx < static_cast<int>(specs_.size()),
            "bin_table_digest: invalid attribute index %d", attr_idx);
    if (!bin_tables_ || static_cast<size_t>(attr_idx) >= bin_tables_->attrs.size()) {
        return 0;
    }
    return bin_tables_->attrs[attr_idx].digest;
}

void BFCTAttributeSchema::check_table_attr(int attr_idx, BFCTValueType type, const char* caller) const {
    FAISS_THROW_IF_NOT_FMT(
            attr_idx >= 0 && attr_idx < static_cast<int>(specs_.size()), "%s: invalid attribute index %d", caller,
            attr_idx);
    const BFCTAttributeSpec& spec = specs_[attr_idx];
    FAISS_THROW_IF_NOT_FMT(
            spec.kind == BFCTAttrKind::Numerical && spec.value_type == type, "%s: attribute %d is not a %s attribute",
            caller, attr_idx, type == BFCTValueType::Int32 ? "int32" : "float32 numerical");
}

void BFCTAttributeSchema::set_numerical_edges(int attr_idx, const std::vector<float>& edges, BFCTBinning binning) {
    check_table_attr(attr_idx, BFCTValueType::Float32, "set_numerical_edges");
    FAISS_THROW_IF_NOT_MSG(
            binning == BFCTBinning::Quantile || binning == BFCTBinning::Explicit,
            "set_numerical_edges: binning must be Quantile or Explicit");
    const BFCTAttributeSpec& spec = specs_[attr_idx];
    FAISS_THROW_IF_NOT_FMT(
            edges.size() == static_cast<size_t>(spec.bins) - 1, "set_numerical_edges: attribute %d needs %d edges, got %zu",
            attr_idx, spec.bins - 1, edges.size());
    for (size_t i = 0; i < edges.size(); ++i) {
        FAISS_THROW_IF_NOT_FMT(
                std::isfinite(edges[i]), "set_numerical_edges: edge %zu of attribute %d is not finite", i, attr_idx);
        FAISS_THROW_IF_NOT_FMT(
                edges[i] >= spec.min_val && edges[i] <= spec.max_val,
                "set_numerical_edges: edge %zu of attribute %d (%.9g) is outside the domain [%.9g, %.9g]", i,
                attr_idx, edges[i], spec.min_val, spec.max_val);
        FAISS_THROW_IF_NOT_FMT(
                i == 0 || edges[i] >= edges[i - 1],
                "set_numerical_edges: edge %zu of attribute %d is below the previous edge", i, attr_idx);
    }
    BFCTBinTables tables = copy_bin_tables();
    BFCTBinTables::Attr& attr = tables.attrs[attr_idx];
    attr = BFCTBinTables::Attr();
    attr.trained = true;
    attr.edges = edges;
    // -0.0 -> +0.0, as train_quantile_edges does: both bin every value the
    // same way (upper_bound compares them equal), so they get one digest.
    for (float& edge : attr.edges) {
        if (edge == 0.0f) edge = 0.0f;
    }
    specs_[attr_idx].binning = binning;
    install_bin_tables(std::move(tables));
}

void BFCTAttributeSchema::set_int32_edges(int attr_idx, const std::vector<int32_t>& edges, BFCTBinning binning) {
    check_table_attr(attr_idx, BFCTValueType::Int32, "set_int32_edges");
    FAISS_THROW_IF_NOT_MSG(
            binning == BFCTBinning::Quantile || binning == BFCTBinning::Explicit,
            "set_int32_edges: binning must be Quantile or Explicit");
    const BFCTAttributeSpec& spec = specs_[attr_idx];
    FAISS_THROW_IF_NOT_FMT(
            edges.size() == static_cast<size_t>(spec.bins) - 1, "set_int32_edges: attribute %d needs %d edges, got %zu",
            attr_idx, spec.bins - 1, edges.size());
    for (size_t i = 0; i < edges.size(); ++i) {
        FAISS_THROW_IF_NOT_FMT(
                edges[i] >= spec.int_min && edges[i] <= spec.int_max,
                "set_int32_edges: edge %zu of attribute %d (%d) is outside the domain [%d, %d]", i, attr_idx,
                edges[i], spec.int_min, spec.int_max);
        FAISS_THROW_IF_NOT_FMT(
                i == 0 || edges[i] >= edges[i - 1],
                "set_int32_edges: edge %zu of attribute %d is below the previous edge", i, attr_idx);
    }
    BFCTBinTables tables = copy_bin_tables();
    BFCTBinTables::Attr& attr = tables.attrs[attr_idx];
    attr = BFCTBinTables::Attr();
    attr.trained = true;
    attr.int_edges = edges;
    specs_[attr_idx].binning = binning;
    install_bin_tables(std::move(tables));
}

void BFCTAttributeSchema::set_label_bins(
        int attr_idx,
        const std::vector<uint32_t>& label_to_bin,
        BFCTLabelBinning binning) {
    FAISS_THROW_IF_NOT_FMT(
            attr_idx >= 0 && attr_idx < static_cast<int>(specs_.size()), "set_label_bins: invalid attribute index %d",
            attr_idx);
    const BFCTAttributeSpec& spec = specs_[attr_idx];
    FAISS_THROW_IF_NOT_FMT(
            spec.kind == BFCTAttrKind::Categorical && spec.label_bins > 0,
            "set_label_bins: attribute %d is not a categorical attribute with label bins", attr_idx);
    FAISS_THROW_IF_NOT_MSG(
            binning == BFCTLabelBinning::DP || binning == BFCTLabelBinning::Explicit,
            "set_label_bins: binning must be DP or Explicit");
    FAISS_THROW_IF_NOT_FMT(
            label_to_bin.size() == static_cast<size_t>(spec.num_categories),
            "set_label_bins: attribute %d needs %d labels, got %zu", attr_idx, spec.num_categories,
            label_to_bin.size());
    for (size_t label = 0; label < label_to_bin.size(); ++label) {
        FAISS_THROW_IF_NOT_FMT(
                label_to_bin[label] < static_cast<uint32_t>(spec.label_bins),
                "set_label_bins: label %zu of attribute %d has bin %u, outside [0, %d)", label, attr_idx,
                label_to_bin[label], spec.label_bins);
    }
    BFCTBinTables tables = copy_bin_tables();
    BFCTBinTables::Attr& attr = tables.attrs[attr_idx];
    attr = BFCTBinTables::Attr();
    attr.trained = true;
    attr.label_to_bin = label_to_bin;
    specs_[attr_idx].label_binning = binning;
    install_bin_tables(std::move(tables));
}

bool BFCTAttributeSchema::has_dp_label_bins() const {
    for (const BFCTAttributeSpec& spec : specs_) {
        if (spec.kind == BFCTAttrKind::Categorical && spec.label_bins > 0 &&
            spec.label_binning == BFCTLabelBinning::DP) {
            return true;
        }
    }
    return false;
}

void BFCTAttributeSchema::train_label_bins(
        size_t n,
        const uint64_t* cat_masks,
        const std::vector<int64_t>& node_sizes) {
    if (!has_dp_label_bins()) return;
    FAISS_THROW_IF_NOT_MSG(n == 0 || cat_masks != nullptr, "train_label_bins: the label entries are missing");
    // H depends on the tree only, so the attributes share it.
    const bfct_binning::LabelCoverage coverage(node_sizes);
    const size_t stride = static_cast<size_t>(total_cat_words_);
    BFCTBinTables tables = copy_bin_tables();
    for (size_t attr_idx = 0; attr_idx < specs_.size(); ++attr_idx) {
        const BFCTAttributeSpec& spec = specs_[attr_idx];
        if (spec.kind != BFCTAttrKind::Categorical || spec.label_bins <= 0 ||
            spec.label_binning != BFCTLabelBinning::DP) {
            continue;
        }
        // The rows of each label (the only input the DP reads from the
        // entries). Integer sums: the counts do not depend
        // on the thread count.
        const size_t num_labels = static_cast<size_t>(spec.num_categories);
        std::vector<int64_t> counts(num_labels, 0);
        const int64_t rows = static_cast<int64_t>(n);
#pragma omp parallel if (rows >= 65536)
        {
            std::vector<int64_t> local(num_labels, 0);
#pragma omp for schedule(static)
            for (int64_t i = 0; i < rows; ++i) {
                const uint64_t* labels = cat_masks + static_cast<size_t>(i) * stride + spec.value_slot;
                for (int word_idx = 0; word_idx < spec.cat_words; ++word_idx) {
                    for (uint64_t bits = labels[word_idx]; bits != 0; bits &= bits - 1) {
                        ++local[64 * static_cast<size_t>(word_idx) + std::countr_zero(bits)];
                    }
                }
            }
#pragma omp critical(bfct_train_label_bins)
            for (size_t l = 0; l < num_labels; ++l) counts[l] += local[l];
        }
        bfct_binning::LabelBinTable learned = bfct_binning::train_label_bins(
                counts, rows, spec.label_bins, spec.label_prior == BFCTLabelPrior::Frequency, coverage);
        BFCTBinTables::Attr attr;
        attr.trained = true;
        attr.label_to_bin = std::move(learned.label_to_bin);
        attr.nonempty_bins = learned.nonempty_bins;
        attr.label_bin_objective = learned.objective;
        tables.attrs[attr_idx] = std::move(attr);
    }
    install_bin_tables(std::move(tables));
}

void BFCTAttributeSchema::train_bins(size_t n, const float* num_attrs) {
    bool any = false;
    for (const BFCTAttributeSpec& spec : specs_) {
        any = any || (spec.kind == BFCTAttrKind::Numerical && spec.binning == BFCTBinning::Quantile);
    }
    if (!any) return;
    FAISS_THROW_IF_NOT_MSG(
            n > 0 && num_attrs != nullptr,
            "quantile bins require a non-empty build (their edges are learned from the build values)");
    const size_t stride = static_cast<size_t>(num_numerical_);
    BFCTBinTables tables = copy_bin_tables();
    for (size_t attr_idx = 0; attr_idx < specs_.size(); ++attr_idx) {
        const BFCTAttributeSpec& spec = specs_[attr_idx];
        if (spec.kind != BFCTAttrKind::Numerical || spec.binning != BFCTBinning::Quantile) continue;
        BFCTBinTables::Attr attr;
        attr.trained = true;
        if (spec.value_type == BFCTValueType::Int32) {
            std::vector<int32_t> values(n);
            for (size_t i = 0; i < n; ++i) values[i] = bfct_cell_to_int32(num_attrs[i * stride + spec.value_slot]);
            attr.int_edges = bfct_binning::train_quantile_edges(std::move(values), spec.bins, &attr.nonempty_bins);
        } else {
            std::vector<float> values(n);
            for (size_t i = 0; i < n; ++i) values[i] = num_attrs[i * stride + spec.value_slot];
            attr.edges = bfct_binning::train_quantile_edges(std::move(values), spec.bins, &attr.nonempty_bins);
        }
        tables.attrs[attr_idx] = std::move(attr);
    }
    install_bin_tables(std::move(tables));
}

const BFCTBinTables::Attr& BFCTAttributeSchema::trained_table(int attr_idx) const {
    // The entry points refuse an untrained schema (bins_trained()); this keeps a
    // direct call from reading a table that is not there.
    FAISS_THROW_IF_NOT_FMT(
            bin_tables_ && static_cast<size_t>(attr_idx) < bin_tables_->attrs.size() &&
                    bin_tables_->attrs[attr_idx].trained,
            "BFCT attribute %d has no bin table yet: build() learns it (or set it with "
            "set_numerical_edges / set_int32_edges / set_label_bins)",
            attr_idx);
    return bin_tables_->attrs[attr_idx];
}

bool BFCTAttributeSchema::bins_trained() const {
    for (size_t attr_idx = 0; attr_idx < specs_.size(); ++attr_idx) {
        const BFCTAttributeSpec& spec = specs_[attr_idx];
        if (!has_table(spec)) continue;
        if (!bin_tables_ || attr_idx >= bin_tables_->attrs.size() || !bin_tables_->attrs[attr_idx].trained) {
            return false;
        }
    }
    return true;
}

bool BFCTAttributeSchema::has_bin_tables() const {
    for (const BFCTAttributeSpec& spec : specs_) {
        if (has_table(spec)) return true;
    }
    return false;
}

const std::vector<float>& BFCTAttributeSchema::numerical_edges(int attr_idx) const {
    static const std::vector<float> kNone;
    if (!bin_tables_ || attr_idx < 0 || static_cast<size_t>(attr_idx) >= bin_tables_->attrs.size()) return kNone;
    return bin_tables_->attrs[attr_idx].edges;
}

const std::vector<int32_t>& BFCTAttributeSchema::int32_edges(int attr_idx) const {
    static const std::vector<int32_t> kNone;
    if (!bin_tables_ || attr_idx < 0 || static_cast<size_t>(attr_idx) >= bin_tables_->attrs.size()) return kNone;
    return bin_tables_->attrs[attr_idx].int_edges;
}

const std::vector<uint32_t>& BFCTAttributeSchema::label_to_bin(int attr_idx) const {
    static const std::vector<uint32_t> kNone;
    if (!bin_tables_ || attr_idx < 0 || static_cast<size_t>(attr_idx) >= bin_tables_->attrs.size()) return kNone;
    return bin_tables_->attrs[attr_idx].label_to_bin;
}

void BFCTAttributeSchema::or_label_bins(int attr_idx, const uint64_t* labels, uint64_t* bin_words) const {
    const BFCTAttributeSpec& spec = specs_[attr_idx];
    const uint32_t* table = trained_table(attr_idx).label_to_bin.data();
    for (int word_idx = 0; word_idx < spec.cat_words; ++word_idx) {
        for (uint64_t bits = labels[word_idx]; bits != 0; bits &= bits - 1) {
            const uint32_t bin = table[64 * word_idx + std::countr_zero(bits)];
            bin_words[bin >> 6] |= uint64_t(1) << (bin & 63);
        }
    }
}

int BFCTAttributeSchema::nonempty_bins(int attr_idx) const {
    if (!bin_tables_ || attr_idx < 0 || static_cast<size_t>(attr_idx) >= bin_tables_->attrs.size()) return -1;
    return bin_tables_->attrs[attr_idx].nonempty_bins;
}

double BFCTAttributeSchema::label_bin_objective(int attr_idx) const {
    if (!bin_tables_ || attr_idx < 0 || static_cast<size_t>(attr_idx) >= bin_tables_->attrs.size()) {
        return std::numeric_limits<double>::quiet_NaN();
    }
    return bin_tables_->attrs[attr_idx].label_bin_objective;
}

int BFCTAttributeSchema::bin_for_value(int attr_idx, float v) const {
    const BFCTAttributeSpec& spec = specs_[attr_idx];
    if (spec.binning != BFCTBinning::Uniform) {
        // The number of edges <= v. The edges are non-decreasing, so the map
        // is monotone, which is all bins_for_range relies on.
        const std::vector<float>& edges = trained_table(attr_idx).edges;
        return static_cast<int>(std::upper_bound(edges.begin(), edges.end(), v) - edges.begin());
    }
    if (v >= spec.max_val) {
        return spec.bins - 1;
    }
    if (v <= spec.min_val) {
        return 0;
    }
    const double ratio = (static_cast<double>(v) - spec.min_val) /
            (static_cast<double>(spec.max_val) - spec.min_val);
    const int bin = static_cast<int>(std::floor(ratio * spec.bins));
    return std::max(0, std::min(spec.bins - 1, bin));
}

// The same double arithmetic as bin_for_value. An int32 and its difference
// from min are exact in double, so a value that a Float32 attribute with the
// same domain holds as well (|v| <= 2^24) gets the same bin there: an integer
// attribute indexed as Int32 is pruned exactly as it was as Float32. Rounding
// to nearest keeps the map monotone, which is all the pruning relies on.
int BFCTAttributeSchema::bin_for_int32(int attr_idx, int32_t v) const {
    const BFCTAttributeSpec& spec = specs_[attr_idx];
    if (spec.binning != BFCTBinning::Uniform) {
        const std::vector<int32_t>& edges = trained_table(attr_idx).int_edges;
        return static_cast<int>(std::upper_bound(edges.begin(), edges.end(), v) - edges.begin());
    }
    if (v >= spec.int_max) {
        return spec.bins - 1;
    }
    if (v <= spec.int_min) {
        return 0;
    }
    const double ratio = (static_cast<double>(v) - static_cast<double>(spec.int_min)) /
            (static_cast<double>(spec.int_max) - static_cast<double>(spec.int_min));
    const int bin = static_cast<int>(std::floor(ratio * spec.bins));
    return std::max(0, std::min(spec.bins - 1, bin));
}

void BFCTAttributeSchema::encode_bins(const float* num_attrs, uint32_t* bins) const {
    for (size_t attr_idx = 0; attr_idx < specs_.size(); ++attr_idx) {
        const BFCTAttributeSpec& spec = specs_[attr_idx];
        if (spec.kind == BFCTAttrKind::Numerical) {
            bins[spec.value_slot] = static_cast<uint32_t>(
                    bin_for_cell(static_cast<int>(attr_idx), num_attrs[spec.value_slot]));
        }
    }
}

bool BFCTAttributeSchema::bins_for_range(
        int attr_idx,
        float lo,
        float hi,
        int* out_lo,
        int* out_hi) const {
    const BFCTAttributeSpec& spec = specs_[attr_idx];
    check_finite(lo, "range_lo");
    check_finite(hi, "range_hi");
    if (lo > hi) {
        return false;
    }
    const float clamped_lo = std::max(lo, spec.min_val);
    const float clamped_hi = std::min(hi, spec.max_val);
    if (clamped_lo > clamped_hi) {
        return false; // interval misses the domain
    }
    *out_lo = bin_for_value(attr_idx, clamped_lo);
    *out_hi = bin_for_value(attr_idx, clamped_hi);
    return true;
}

bool BFCTAttributeSchema::bins_for_int32_range(
        int attr_idx,
        int64_t lo,
        int64_t hi,
        int* out_lo,
        int* out_hi) const {
    const BFCTAttributeSpec& spec = specs_[attr_idx];
    const int64_t clamped_lo = std::max<int64_t>(lo, spec.int_min);
    const int64_t clamped_hi = std::min<int64_t>(hi, spec.int_max);
    if (clamped_lo > clamped_hi) {
        return false; // empty, or misses the domain
    }
    *out_lo = bin_for_int32(attr_idx, static_cast<int32_t>(clamped_lo));
    *out_hi = bin_for_int32(attr_idx, static_cast<int32_t>(clamped_hi));
    return true;
}

void BFCTAttributeSchema::validate_int32(int attr_idx, int32_t v) const {
    const BFCTAttributeSpec& spec = specs_[attr_idx];
    if (v < spec.int_min || v > spec.int_max) {
        FAISS_THROW_FMT(
                "BFCT attribute %d value %d is out of bounds [%d, %d]",
                attr_idx,
                v,
                spec.int_min,
                spec.int_max);
    }
}

void BFCTAttributeSchema::validate_numerical(int attr_idx, float v) const {
    const BFCTAttributeSpec& spec = specs_[attr_idx];
    check_finite(v, "numerical attribute");
    if (v < spec.min_val || v > spec.max_val) {
        FAISS_THROW_FMT(
                "BFCT attribute %d value %.9g is out of bounds [%.9g, %.9g]",
                attr_idx,
                v,
                spec.min_val,
                spec.max_val);
    }
}

void BFCTAttributeSchema::validate_label(int attr_idx, int label) const {
    const BFCTAttributeSpec& spec = specs_[attr_idx];
    if (label < 0 || label >= spec.num_categories) {
        FAISS_THROW_FMT(
                "BFCT attribute %d label %d is out of bounds [0, %d)",
                attr_idx,
                label,
                spec.num_categories);
    }
}

void BFCTAttributeSchema::validate_attributes(const float* num_attrs, const uint64_t* cat_masks) const {
    for (size_t attr_idx = 0; attr_idx < specs_.size(); ++attr_idx) {
        const BFCTAttributeSpec& spec = specs_[attr_idx];
        if (spec.kind == BFCTAttrKind::Numerical) {
            if (spec.value_type == BFCTValueType::Int32) {
                validate_int32(static_cast<int>(attr_idx), bfct_cell_to_int32(num_attrs[spec.value_slot]));
            } else {
                validate_numerical(static_cast<int>(attr_idx), num_attrs[spec.value_slot]);
            }
            continue;
        }
        // Label bits past num_categories in the last word are invalid labels.
        const int used_bits = spec.num_categories % 64;
        if (used_bits == 0) {
            continue;
        }
        const uint64_t last = cat_masks[spec.value_slot + spec.cat_words - 1];
        const uint64_t extra = last >> used_bits;
        if (extra != 0) {
            validate_label(
                    static_cast<int>(attr_idx),
                    (spec.cat_words - 1) * 64 + used_bits + lowest_bit(extra));
        }
    }
}

void BFCTAttributeSchema::encode_attributes(
        const float* num_attrs,
        const uint64_t* cat_masks,
        uint64_t* bitmap) const {
    for_each_attribute_word(
            [num_attrs](int slot) { return num_attrs[slot]; },
            [cat_masks](int word_idx) { return cat_masks[word_idx]; },
            [bitmap](uint32_t word, uint64_t bits) { bitmap[word] |= bits; });
}

void BFCTAttributeSchema::summarize(const uint64_t* bitmap, uint64_t* summary) const {
    for (const BFCTAttributeSpec& spec : specs_) {
        if (spec.summary_slot < 0) {
            continue;
        }
        const uint64_t* words = bitmap + spec.bit_offset / 64;
        const int width = (spec.bit_width + 63) / 64;
        uint64_t bits = 0;
        for (int word_idx = 0; word_idx < width; ++word_idx) {
            if (words[word_idx] != 0) {
                bits |= uint64_t(1) << (word_idx / spec.bucket_words);
            }
        }
        summary[spec.summary_slot] = bits;
    }
}

bool BFCTAttributeSchema::summary_bucket(uint32_t word, int* slot, int* bucket, int* attr_idx_out) const {
    const int attr_idx = word_owner(word);
    if (attr_idx < 0 || specs_[attr_idx].summary_slot < 0) {
        return false;
    }
    const BFCTAttributeSpec& spec = specs_[attr_idx];
    if (attr_idx_out != nullptr) {
        *attr_idx_out = attr_idx;
    }
    *slot = spec.summary_slot;
    *bucket = (static_cast<int>(word) - spec.bit_offset / 64) / spec.bucket_words;
    return true;
}

void BFCTAttributeSchema::mark_summary_bit(uint32_t word, uint64_t* summary) const {
    int slot = 0, bucket = 0;
    if (summary_bucket(word, &slot, &bucket)) {
        summary[slot] |= uint64_t(1) << bucket;
    }
}

void BFCTAttributeSchema::coarsen(const uint64_t* bitmap, uint64_t* entry) const {
    for (const BFCTAttributeSpec& spec : specs_) {
        if (spec.coarse_word < 0) {
            continue;
        }
        uint64_t* out = entry + spec.coarse_word;
        const uint64_t* words = bitmap + spec.bit_offset / 64;
        const int width = (spec.bit_width + 63) / 64;
        std::fill_n(out, spec.coarse_words, uint64_t(0));
        for (int word_idx = 0; word_idx < width; ++word_idx) {
            or_coarse_word(spec, word_idx, words[word_idx], out);
        }
    }
}

void BFCTAttributeSchema::coarsen_words(
        const uint64_t* bitmap,
        const uint32_t* words,
        size_t count,
        uint64_t* entry) const {
    for (size_t i = 0; i < count; ++i) {
        const int attr_idx = word_owner(words[i]);
        if (attr_idx < 0 || specs_[attr_idx].coarse_word < 0) {
            continue;
        }
        const BFCTAttributeSpec& spec = specs_[attr_idx];
        const uint64_t* attr = bitmap + spec.bit_offset / 64;
        const int local = static_cast<int>(words[i]) - spec.bit_offset / 64;
        uint64_t* out = entry + spec.coarse_word;
        if (spec.coarse_group == 1) {
            out[local] = attr[local];
            continue;
        }
        // Every coarse bit that covers a bin of the word, from all its bins
        // (which may lie in the neighbouring words).
        const int g = spec.coarse_group;
        int c_lo = 0, c_hi = 0;
        coarse_bits_of_word(spec, local, &c_lo, &c_hi);
        for (int c = c_lo; c <= c_hi; ++c) {
            const int b_lo = c * g;
            const int b_hi = std::min(b_lo + g, spec.bit_width) - 1;
            bool any = false;
            for (int word_idx = b_lo / 64; word_idx <= b_hi / 64 && !any; ++word_idx) {
                uint64_t mask = ~uint64_t(0);
                if (word_idx == b_lo / 64) mask &= ~uint64_t(0) << (b_lo % 64);
                if (word_idx == b_hi / 64) mask &= ~uint64_t(0) >> (63 - b_hi % 64);
                any = (attr[word_idx] & mask) != 0;
            }
            const uint64_t bit = uint64_t(1) << (c % 64);
            out[c / 64] = any ? (out[c / 64] | bit) : (out[c / 64] & ~bit);
        }
    }
}

void BFCTAttributeSchema::mark_coarse_bits(uint32_t word, uint64_t bits, uint64_t* entry) const {
    const int attr_idx = word_owner(word);
    if (attr_idx < 0 || specs_[attr_idx].coarse_word < 0) {
        return;
    }
    const BFCTAttributeSpec& spec = specs_[attr_idx];
    or_coarse_word(spec, static_cast<int>(word) - spec.bit_offset / 64, bits, entry + spec.coarse_word);
}

int BFCTAttributeSchema::word_owner(uint32_t word) const {
    const uint64_t bit = static_cast<uint64_t>(word) * 64;
    for (size_t attr_idx = 0; attr_idx < specs_.size(); ++attr_idx) {
        const BFCTAttributeSpec& spec = specs_[attr_idx];
        // Each attribute starts on a word boundary and owns the words up to
        // the end of its bits; the padding before the next one belongs to it.
        if (bit >= static_cast<uint64_t>(spec.bit_offset) &&
            bit < static_cast<uint64_t>(spec.bit_offset + spec.bit_width)) {
            return static_cast<int>(attr_idx);
        }
    }
    return -1;
}

} // namespace faiss
