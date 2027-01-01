/*
 * Copyright (c) 2026 The BFCT Authors.
 *
 * This source code is licensed under the MIT license found in the
 * LICENSE file in the root directory of this source tree.
 */

#include <faiss/impl/bfct/Tree.h>

#include <algorithm>
#include <cinttypes>
#include <cmath>
#include <exception>

#include <faiss/impl/FaissAssert.h>
#include <faiss/impl/bfct/TreeHelpers-inl.h>

namespace faiss {

using namespace bfct_internal;

// ---------------------------------------------------------------------------
// Configuration
// ---------------------------------------------------------------------------

BFCTTree::BFCTTree(int d, int K, int max_leaf_size, MetricType metric)
    : d(d),
      metric_type(metric),
      K(K),
      max_leaf_size(max_leaf_size),
      kmeans_niter(100),
      split_factor(1.5f),
      split_threshold(0),
      merge_threshold(0),
      root_id(-1),
      next_external_id(0),
      has_leaf_coordinates(true) {
    FAISS_THROW_IF_NOT_MSG(
            metric == METRIC_L2 || metric == METRIC_INNER_PRODUCT,
            "BFCT supports METRIC_L2 and METRIC_INNER_PRODUCT only");
    // d == 0 is allowed here only for an index that read() fills in (the
    // default IndexBFCT); build() and add_vector() require d >= 1.
    FAISS_THROW_IF_NOT_FMT(d >= 0, "BFCT dimension must be >= 0, got %d", d);
    check_tree_shape(/*require_dim=*/false);
    is_trained = true;
    refresh_split_thresholds();
}

void BFCTTree::check_tree_shape(bool require_dim) const {
    // K = 1 would put every row into one leaf (a brute-force scan), and K = 0
    // or max_leaf_size <= 0 would fail inside the k-means or never stop
    // splitting. The fields are public, so build() and add_vector() check
    // them again before they change anything.
    FAISS_THROW_IF_NOT_FMT(!require_dim || d >= 1, "BFCT dimension must be >= 1, got %d", d);
    FAISS_THROW_IF_NOT_FMT(K >= 2, "BFCT branching factor K must be >= 2, got %d", K);
    FAISS_THROW_IF_NOT_FMT(max_leaf_size >= 1, "BFCT max_leaf_size must be >= 1, got %d", max_leaf_size);
}

void BFCTTree::refresh_split_thresholds() {
    if (split_factor < 1.0f) {
        split_factor = 1.0f;
    }
    const int effective_leaf_size = std::max(max_leaf_size, 1);
    merge_threshold = effective_leaf_size;
    split_threshold = static_cast<int>(
            std::ceil(static_cast<double>(effective_leaf_size) * split_factor));
    // The split threshold must stay strictly above the merge threshold,
    // otherwise a split would immediately be undone by the next deletion.
    if (split_threshold <= merge_threshold) {
        split_threshold = merge_threshold + 1;
    }
    thresholds_leaf_size = max_leaf_size;
    thresholds_split_factor = split_factor;
}

void BFCTTree::sync_split_thresholds() {
    if (max_leaf_size != thresholds_leaf_size || split_factor != thresholds_split_factor) {
        refresh_split_thresholds();
    }
}

void BFCTTree::set_split_factor(float factor) {
    if (!(factor >= 1.0f) || !std::isfinite(factor)) {
        FAISS_THROW_MSG("split_factor must be a finite value >= 1.0");
    }
    split_factor = factor;
    refresh_split_thresholds();
}

void BFCTTree::set_ip_sigma_sample_ratio(float ratio) {
    FAISS_THROW_IF_NOT_MSG(
            ratio > 0.0f && ratio <= 1.0f, "ip_sigma_sample_ratio must lie in (0, 1]");
    ip_sigma_sample_ratio = ratio;
}

void BFCTTree::set_ip_update_policy(const BFCTIPUpdatePolicy& policy) {
    FAISS_THROW_IF_NOT_MSG(is_ip(), "set_ip_update_policy needs the inner-product metric");
    FAISS_THROW_IF_NOT_MSG(
            policy.ceiling_rebuild_divisor >= 0 && policy.ceiling_rebuild_min_entries >= 0 &&
                    policy.sq8_range_divisor >= 0 && policy.sq8_range_min_entries >= 0,
            "BFCTIPUpdatePolicy fields must be >= 0");
    ip_update_policy = policy;
}

void BFCTTree::set_leaf_codec(BFCTLeafCodec codec) {
    FAISS_THROW_IF_NOT_MSG(root_id == -1 && nodes.empty(), "set_leaf_codec must be called before build (or after reset)");
    FAISS_THROW_IF_NOT_MSG(codec == BFCTLeafCodec::None || codec == BFCTLeafCodec::SQ8, "Unknown BFCT leaf codec");
    leaf_codec = codec;
    sq8 = BFCTSQ8Parameters();
    if (codec == BFCTLeafCodec::SQ8) sq8.train(0, nullptr, d);
    // The partial norms live with the SQ8 codes: another codec cannot keep them
    // (and read() would reject a file that declared them without SQ8).
    else partial_dims = 0;
}

void BFCTTree::set_schema(const BFCTAttributeSchema& schema) {
    if (root_id != -1 || !nodes.empty()) {
        FAISS_THROW_MSG("set_schema must be called before build (or after reset)");
    }
    if (schema.empty()) {
        FAISS_THROW_MSG("BFCT attribute schema must declare at least one attribute");
    }
    attribute_schema = schema;
    attribute_schema.finalize();
}

void BFCTTree::check_attribute_inputs(
        const float* num_attrs,
        const uint64_t* cat_masks,
        const char* caller) const {
    if (attribute_schema.empty()) {
        FAISS_THROW_FMT(
                "%s: BFCT attribute schema is not configured; call set_schema() first",
                caller);
    }
    if (attribute_schema.num_numerical() > 0 && num_attrs == nullptr) {
        FAISS_THROW_FMT(
                "%s requires num_attrs (the schema has %d numerical attributes)",
                caller,
                attribute_schema.num_numerical());
    }
    if (attribute_schema.num_categorical() > 0 && cat_masks == nullptr) {
        FAISS_THROW_FMT(
                "%s requires cat_masks (the schema has %d categorical attributes)",
                caller,
                attribute_schema.num_categorical());
    }
}

void BFCTTree::check_predicates(
        idx_t n,
        const BFCTDNFPredicate* const* predicates,
        size_t predicate_count) const {
    if (predicate_count != 1 && predicate_count != static_cast<size_t>(n)) {
        FAISS_THROW_FMT(
                "predicate_count must be 1 (shared) or n (one per query); got %zu for n=%" PRId64,
                predicate_count,
                static_cast<int64_t>(n));
    }
    if (predicate_count > 0 && predicates == nullptr) {
        FAISS_THROW_MSG("predicates must not be null");
    }
    const size_t words = bitmap_words();
    const size_t num_attrs = attribute_schema.size();
    const size_t num_numeric = static_cast<size_t>(attribute_schema.num_numerical());
    const size_t label_words = static_cast<size_t>(attribute_schema.total_cat_words());
    for (size_t i = 0; i < predicate_count; ++i) {
        const BFCTDNFPredicate* p = predicates[i];
        if (p == nullptr) {
            FAISS_THROW_FMT("predicate %zu is null", i);
        }
        if (p->num_terms < 0) {
            FAISS_THROW_FMT("predicate %zu has a negative term count", i);
        }
        if (p->num_terms == 0) {
            continue; // no filter; independent of the schema
        }
        const size_t terms = static_cast<size_t>(p->num_terms);
        if (static_cast<size_t>(p->num_attrs) != num_attrs ||
            p->or_bitmaps.size() != terms * words ||
            p->and_bitmaps.size() != (p->superset_any ? terms * words : 0) ||
            p->attr_active.size() != terms * num_attrs ||
            p->label_match.size() != terms * num_attrs ||
            p->prune_word_lo.size() != terms * num_attrs ||
            p->prune_word_hi.size() != terms * num_attrs ||
            p->range_offset.size() != terms * num_numeric + 1 ||
            p->cat_masks.size() != terms * label_words ||
            p->range_offset.back() != p->ranges.size() ||
            p->bin_range_offset.size() != terms * num_numeric + 1 ||
            p->bin_range_offset.back() != p->bin_ranges.size() ||
            p->cat_label_range_offset.size() != terms * num_attrs + 1 ||
            p->cat_label_range_offset.back() != p->cat_label_ranges.size() ||
            p->cat_label_ranges.size() % 2 != 0 ||
            p->summary_slot.size() != num_attrs ||
            p->summary_bucket_words.size() != num_attrs ||
            p->summary_first_word.size() != num_attrs ||
            p->summary_touch.size() != terms * num_attrs ||
            p->summary_full.size() != terms * num_attrs ||
            p->summary_use.size() != terms * num_attrs ||
            p->coarse_lo.size() !=
                    (attribute_schema.num_coarse_words() > 0 ? terms * num_attrs : 0) ||
            p->coarse_hi.size() != p->coarse_lo.size() ||
            p->coarse_touch.size() !=
                    terms * static_cast<size_t>(attribute_schema.num_coarse_words()) ||
            p->coarse_full.size() !=
                    terms * static_cast<size_t>(attribute_schema.num_coarse_words())) {
            FAISS_THROW_FMT(
                    "predicate %zu was not built for this index's attribute schema",
                    i);
        }
        // Without and_bitmaps no condition may read them (a superset one).
        if (!p->superset_any) {
            for (size_t c = 0; c < terms * num_attrs; ++c) {
                if (p->attr_active[c] && p->label_match[c] != kBFCTMatchAny) {
                    FAISS_THROW_FMT(
                            "predicate %zu has a superset condition but no and_bitmaps (superset_any = 0)", i);
                }
            }
        }
        if (p->bin_tables_digest != attribute_schema.bin_tables_digest()) {
            FAISS_THROW_FMT(
                    "predicate %zu was compiled with other bin tables (bin edges, label bins) than this index's "
                    "(build it from the index's own schema)",
                    i);
        }
        // The node test indexes summary_arena and the bitmap with these, so
        // they must match the index's own layout exactly.
        for (size_t attr_idx = 0; attr_idx < num_attrs; ++attr_idx) {
            const BFCTAttributeSpec& spec = attribute_schema.spec(static_cast<int>(attr_idx));
            if (p->summary_slot[attr_idx] != spec.summary_slot ||
                p->summary_bucket_words[attr_idx] != spec.bucket_words ||
                p->summary_first_word[attr_idx] != spec.bit_offset / 64) {
                FAISS_THROW_FMT(
                        "predicate %zu was not built for this index's attribute schema",
                        i);
            }
        }
        check_label_conditions(*p, i);
    }
}

void BFCTTree::check_label_conditions(const BFCTDNFPredicate& p, size_t predicate_idx) const {
    // A Bitmap attribute's leaf filter reads cat_masks and a Lists attribute's
    // reads cat_label_ranges (LeafScan-inl.h). BFCTDNFBuilder derives the
    // ranges from the masks; a hand-made predicate where the two disagree
    // would make the results depend on label_storage, so it is refused.
    // The cost is one pass over the condition's label words per term.
    const size_t num_attrs = attribute_schema.size();
    const size_t label_words = static_cast<size_t>(attribute_schema.total_cat_words());
    const size_t terms = static_cast<size_t>(p.num_terms);
    for (size_t term = 0; term < terms; ++term) {
        for (size_t attr_idx = 0; attr_idx < num_attrs; ++attr_idx) {
            const BFCTAttributeSpec& spec = attribute_schema.spec(static_cast<int>(attr_idx));
            if (spec.kind != BFCTAttrKind::Categorical) continue;
            const size_t active_index = term * num_attrs + attr_idx;
            const uint32_t range_begin = p.cat_label_range_offset[active_index];
            const uint32_t range_end = p.cat_label_range_offset[active_index + 1];
            if (range_end < range_begin || range_end > p.cat_label_ranges.size() ||
                (range_end - range_begin) % 2 != 0) {
                FAISS_THROW_FMT("predicate %zu has malformed cat_label_range_offset", predicate_idx);
            }
            if (!p.attr_active[active_index]) {
                // Neither filter reads an inactive condition, but it owns no ranges.
                if (range_end != range_begin) {
                    FAISS_THROW_FMT(
                            "predicate %zu has label ranges for an inactive attribute %zu", predicate_idx, attr_idx);
                }
                continue;
            }
            const uint64_t* mask = &p.cat_masks[term * label_words + static_cast<size_t>(spec.value_slot)];
            const size_t words = static_cast<size_t>(spec.cat_words);
            // No bit past the attribute's last label (padding of the last word).
            const int tail_bits = spec.num_categories % 64;
            if (tail_bits != 0 && (mask[words - 1] >> tail_bits) != 0) {
                FAISS_THROW_FMT(
                        "predicate %zu sets cat_masks bits past num_categories of attribute %zu",
                        predicate_idx,
                        attr_idx);
            }
            // Every label of the ranges is set in the mask, the ranges are
            // ascending, disjoint and inside the attribute, and they hold as
            // many labels as the mask has bits: the two are the same set.
            const int64_t base = 64 * static_cast<int64_t>(spec.value_slot);
            int64_t previous_hi = base - 1;
            int64_t labels = 0;
            for (uint32_t r = range_begin; r < range_end; r += 2) {
                const int64_t lo = p.cat_label_ranges[r];
                const int64_t hi = p.cat_label_ranges[r + 1];
                if (lo <= previous_hi || hi < lo || hi >= base + spec.num_categories) {
                    FAISS_THROW_FMT(
                            "predicate %zu has label ranges of attribute %zu that are not ascending, disjoint "
                            "and inside its labels",
                            predicate_idx,
                            attr_idx);
                }
                for (int64_t id = lo; id <= hi; ++id) {
                    const int64_t label = id - base;
                    if (((mask[label >> 6] >> (label & 63)) & 1) == 0) {
                        FAISS_THROW_FMT(
                                "predicate %zu has cat_masks and cat_label_ranges that disagree for attribute %zu",
                                predicate_idx,
                                attr_idx);
                    }
                }
                labels += hi - lo + 1;
                previous_hi = hi;
            }
            int64_t bits = 0;
            for (size_t w = 0; w < words; ++w) bits += __builtin_popcountll(mask[w]);
            if (bits != labels) {
                FAISS_THROW_FMT(
                        "predicate %zu has cat_masks and cat_label_ranges that disagree for attribute %zu",
                        predicate_idx,
                        attr_idx);
            }
        }
    }
}

void BFCTTree::reset() {
    // The attribute schema is kept so that set_schema -> build -> build works.
    nodes.clear();
    node_links.clear();
    centroid_arena.clear();
    bitmap_arena.clear();
    summary_arena.clear();
    coarse_arena.clear();
    ip_bonus_arena.clear();
    ip_nodes.clear();
    ip_sq8_clipped_entries = 0;
    ip_sq8_seen_lo.clear();
    ip_sq8_seen_hi.clear();
    ip_subtree_rebuilds = 0;
    ip_sq8_range_grows = 0;
    free_child_blocks.clear();
    vector_to_loc.clear();
    root_id = -1;
    next_external_id = 0;
    has_leaf_coordinates = true;
    ntotal = 0;
}

void BFCTTree::set_partial_dims(int d1) {
    FAISS_THROW_IF_NOT_MSG(d1 >= 0, "partial_dims must be >= 0");
    FAISS_THROW_IF_NOT_MSG(d1 == 0 || leaf_codec == BFCTLeafCodec::SQ8, "partial_dims needs the SQ8 leaf codec");
    FAISS_THROW_IF_NOT_MSG(d1 < d, "partial_dims must be < d");
    // The norms come from the codes, which every non-empty SQ8 leaf holds (built,
    // or read from the file). Checked before anything changes, so that a
    // mistake leaves the index as it was.
    for (const BFCTNode& node : nodes) {
        FAISS_THROW_IF_NOT_MSG(
                d1 == 0 || node.leaf.empty() || node.leaf.codes_data() != nullptr,
                "partial_dims needs the SQ8 codes of the leaves: call attach_base_vectors() first");
    }
    partial_dims = d1;
    const bool ip = is_ip();
    // A leaf can still throw while it re-lays out its block (allocation
    // failure). An exception must not leave the OpenMP region, so the first one
    // is kept and rethrown after the loop; the leaves are then only partly
    // converted and the index should not be used.
    std::exception_ptr error;
#pragma omp parallel for schedule(dynamic, 16)
    for (idx_t slot = 0; slot < static_cast<idx_t>(nodes.size()); ++slot) {
        try {
            BFCTLeafStorage& leaf = nodes[static_cast<size_t>(slot)].leaf;
            if (leaf.has_codes()) leaf.set_partial_dims(static_cast<size_t>(d1), ip, sq8);
        } catch (...) {
#pragma omp critical(bfct_set_partial_dims)
            if (!error) error = std::current_exception();
        }
    }
    if (error) std::rethrow_exception(error);
}

void BFCTTree::set_kmeans_niter(int niter) {
    if (niter <= 0) {
        FAISS_THROW_MSG("kmeans_niter must be > 0");
    }
    kmeans_niter = niter;
}

void BFCTTree::set_kmeans_algo(BFCTKmeansAlgo algo) {
    FAISS_THROW_IF_NOT_MSG(
            algo == BFCTKmeansAlgo::Lloyd || algo == BFCTKmeansAlgo::Emeans, "Unknown BFCT k-means algorithm");
    kmeans_algo = algo;
}

// ---------------------------------------------------------------------------
// Node slot management
// ---------------------------------------------------------------------------

void BFCTTree::resize_arenas_to_nodes() {
    const size_t count = nodes.size();
    node_links.resize(count);
    centroid_arena.resize(count * static_cast<size_t>(d), 0.0f);
    if (is_ip()) {
        ip_nodes.resize(count);
        ip_bonus_arena.resize(count, 0.0f);
    }
    if (defer_bitmap_arenas) {
        return; // sized by build() once the tree is clustered
    }
    bitmap_arena.resize(bitmap_count_for(count) * bitmap_words(), 0);
    summary_arena.resize(count * summary_words(), 0);
    coarse_arena.resize(count * coarse_words(), 0);
}

void BFCTTree::reserve_node_headroom(size_t node_count) {
    // At least one child block of room, so that a tiny index also gets one
    // split without a reallocation.
    const size_t block = static_cast<size_t>(std::max(K, 1));
    const size_t cap = node_count + std::max(node_count / kNodeHeadroomDivisor, block);
    nodes.reserve(cap);
    node_links.reserve(cap);
    centroid_arena.reserve(cap * static_cast<size_t>(d));
    if (is_ip()) {
        ip_nodes.reserve(cap);
        ip_bonus_arena.reserve(cap);
    }
    bitmap_arena.reserve(bitmap_count_for(cap) * bitmap_words());
    summary_arena.reserve(cap * summary_words());
    coarse_arena.reserve(cap * coarse_words());
}

void BFCTTree::reserve_id_headroom(size_t id_count) {
    vector_to_loc.reserve(id_count + std::max<size_t>(id_count / kNodeHeadroomDivisor, 1));
}

void BFCTTree::clear_node_slot(idx_t node_id) {
    const size_t slot = static_cast<size_t>(node_id);
    nodes[slot] = BFCTNode();
    node_links[slot] = BFCTNodeLinks();
    std::fill_n(centroid_of(node_id), static_cast<size_t>(d), 0.0f);
    if (is_ip()) {
        ip_nodes[slot] = BFCTIPNode();
        ip_bonus_arena[slot] = 0.0f;
    }
    if (defer_bitmap_arenas) {
        return; // the arenas do not cover this slot yet; build() zero-fills them
    }
    // The slot is a leaf now: with leaves tested from their entries it owns no
    // bitmap (its former child block's entry goes with the block).
    if (uint64_t* bitmap = bitmap_of(node_id)) {
        std::fill_n(bitmap, bitmap_words(), uint64_t(0));
    }
    std::fill_n(summary_arena.data() + slot * summary_words(), summary_words(), uint64_t(0));
    std::fill_n(coarse_arena.data() + slot * coarse_words(), coarse_words(), uint64_t(0));
}

idx_t BFCTTree::allocate_root_slot() {
    // The root never moves and is never released, so it gets a slot of its own
    // outside the K-wide child blocks.
    nodes.emplace_back();
    const idx_t node_id = static_cast<idx_t>(nodes.size()) - 1;
    resize_arenas_to_nodes();
    clear_node_slot(node_id);
    return node_id;
}

idx_t BFCTTree::allocate_child_block() {
    const size_t block = static_cast<size_t>(std::max(K, 1));
    idx_t first;
    if (!free_child_blocks.empty()) {
        first = free_child_blocks.back();
        free_child_blocks.pop_back();
    } else {
        first = static_cast<idx_t>(nodes.size());
        nodes.resize(nodes.size() + block);
        resize_arenas_to_nodes();
    }
    // Slots a split does not use stay zeroed: they are unreachable from the
    // root, and zeroing keeps every slot's arena entries defined (free slots are
    // written to disk as they are, and node_filter_mask reads every slot).
    for (size_t i = 0; i < block; ++i) {
        clear_node_slot(first + static_cast<idx_t>(i));
    }
    clear_child_block_bitmap(first);
    return first;
}

void BFCTTree::release_child_block(idx_t first_child) {
    const size_t block = static_cast<size_t>(std::max(K, 1));
    for (size_t i = 0; i < block; ++i) {
        clear_node_slot(first_child + static_cast<idx_t>(i));
    }
    clear_child_block_bitmap(first_child);
    free_child_blocks.push_back(first_child);
}

void BFCTTree::clear_child_block_bitmap(idx_t first_child) {
    if (!leaves_have_no_bitmap() || defer_bitmap_arenas) {
        return;
    }
    std::fill_n(
            bitmap_arena.data() + child_block_index(static_cast<uint32_t>(first_child)) * bitmap_words(),
            bitmap_words(),
            uint64_t(0));
}

void BFCTTree::refresh_node_mean_sq_radius(idx_t node_id) {
    const BFCTNode& node = node_at(node_id);
    links_at(node_id).mean_sq_radius =
            node.total_vectors > 0
                    ? static_cast<float>(
                              node.sum_sq_dev / static_cast<double>(node.total_vectors))
                    : 0.0f;
    if (is_ip()) {
        refresh_ip_node(node_id);
    }
}

bool BFCTTree::has_vector(idx_t vector_id) const {
    if (vector_id < 0 || vector_id >= static_cast<idx_t>(vector_to_loc.size())) {
        return false;
    }
    return location_at(vector_id).node_id >= 0;
}

void BFCTTree::get_attributes(idx_t vector_id, float* out_num, uint64_t* out_cat) const {
    if (!has_vector(vector_id)) {
        FAISS_THROW_FMT(
                "BFCT vector %" PRId64 " is not present in the index",
                static_cast<int64_t>(vector_id));
    }
    const BFCTVectorLocation loc = location_at(vector_id);
    const BFCTNode& leaf = node_at(loc.node_id);
    const size_t entry_idx = static_cast<size_t>(loc.entry_idx);
    leaf.leaf.get_attrs(entry_idx, out_num, out_cat);
}

void BFCTTree::reconstruct(idx_t key, float* recons) const {
    if (!has_vector(key)) {
        FAISS_THROW_FMT(
                "BFCT vector %" PRId64 " is not present in the index",
                static_cast<int64_t>(key));
    }
    if (!has_leaf_coordinates) {
        FAISS_THROW_MSG("BFCT index has no base vectors attached");
    }
    const BFCTVectorLocation loc = location_at(key);
    const BFCTNode& leaf = node_at(loc.node_id);
    std::copy_n(leaf.leaf.coords(static_cast<size_t>(loc.entry_idx)), d, recons);
}


} // namespace faiss
