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

#include <faiss/impl/FaissAssert.h>
#include <faiss/impl/bfct/TreeHelpers-inl.h>
#include <faiss/utils/distances.h>

namespace faiss {

using namespace bfct_internal;

// ---------------------------------------------------------------------------
// Attribute updates
// ---------------------------------------------------------------------------

void BFCTTree::update_attribute(
        idx_t vector_id,
        const float* num_attrs,
        const uint64_t* cat_masks) {
    check_attribute_inputs(num_attrs, cat_masks, "update_attribute");
    if (!has_vector(vector_id)) {
        return;
    }
    attribute_schema.validate_attributes(num_attrs, cat_masks);
    apply_attribute_updates(&vector_id, num_attrs, cat_masks, 1);
}

void BFCTTree::update_attributes_batch(
        const idx_t* vector_ids,
        const float* num_attrs,
        const uint64_t* cat_masks,
        size_t count) {
    if (count == 0) {
        return;
    }
    check_attribute_inputs(num_attrs, cat_masks, "update_attributes_batch");
    const size_t num_numeric = static_cast<size_t>(attribute_schema.num_numerical());
    const size_t label_words = static_cast<size_t>(attribute_schema.total_cat_words());

    // Validate every incoming entry before mutating anything.
    for (size_t i = 0; i < count; ++i) {
        if (!has_vector(vector_ids[i])) {
            continue;
        }
        attribute_schema.validate_attributes(entry_ptr(num_attrs, i, num_numeric), entry_ptr(cat_masks, i, label_words));
    }
    apply_attribute_updates(vector_ids, num_attrs, cat_masks, count);
}

void BFCTTree::apply_attribute_updates(
        const idx_t* vector_ids,
        const float* num_attrs,
        const uint64_t* cat_masks,
        size_t count) {
    const size_t num_numeric = static_cast<size_t>(attribute_schema.num_numerical());
    const size_t label_words = static_cast<size_t>(attribute_schema.total_cat_words());

    // Apply all entries, collecting the (leaf, word) pairs whose bits an entry
    // changed; each affected leaf is then refreshed once, on those words only.
    // The work lists are a few entries per entry. They are reused across calls
    // (thread_local, like the search scratch) so that a caller that updates one
    // entry per call does not pay for allocations.
    using WordBits = std::pair<uint32_t, uint64_t>;
    thread_local std::vector<WordBits> old_words;
    thread_local std::vector<WordBits> new_words;
    thread_local std::vector<std::pair<idx_t, uint32_t>> dirty;
    thread_local std::vector<uint32_t> bins;
    bins.resize(num_numeric);
    dirty.clear();
    for (size_t i = 0; i < count; ++i) {
        const idx_t vid = vector_ids[i];
        if (!has_vector(vid)) {
            continue;
        }
        const BFCTVectorLocation loc = location_at(vid);
        BFCTLeafStorage& leaf = node_at(loc.node_id).leaf;
        const size_t entry_idx = static_cast<size_t>(loc.entry_idx);
        const float* num_values = entry_ptr(num_attrs, i, num_numeric);
        const uint64_t* label_values = entry_ptr(cat_masks, i, label_words);

        old_words.clear();
        new_words.clear();
        auto push_to = [](std::vector<WordBits>& out) {
            return [&out](uint32_t word_idx, uint64_t bits) { out.emplace_back(word_idx, bits); };
        };
        for_each_leaf_entry_word(attribute_schema, leaf, entry_idx, push_to(old_words));
        for_each_input_attribute_word(attribute_schema, num_values, label_values, push_to(new_words));
        leaf.set_attrs(entry_idx, num_values, label_values, input_bins(num_values, bins.data()));

        // Both lists are sorted by word. A word whose bits did not change
        // cannot change any bitmap; every other word of the old or the new entry
        // may (the old bits may now be missing from the leaf, the new ones
        // must be added).
        size_t old_pos = 0, new_pos = 0;
        while (old_pos < old_words.size() || new_pos < new_words.size()) {
            if (new_pos == new_words.size() ||
                (old_pos < old_words.size() && old_words[old_pos].first < new_words[new_pos].first)) {
                dirty.emplace_back(loc.node_id, old_words[old_pos++].first);
            } else if (old_pos == old_words.size() || new_words[new_pos].first < old_words[old_pos].first) {
                dirty.emplace_back(loc.node_id, new_words[new_pos++].first);
            } else {
                if (old_words[old_pos].second != new_words[new_pos].second) {
                    dirty.emplace_back(loc.node_id, old_words[old_pos].first);
                }
                ++old_pos;
                ++new_pos;
            }
        }
    }
    if (dirty.empty()) {
        return;
    }

    // One refresh per leaf, then one upward walk per leaf. Every leaf is
    // refreshed before the first walk: a walk recomputes an ancestor's summary
    // bits from its children's summaries, so a sibling leaf refreshed only
    // afterwards would leave a stale bit behind whenever its own walk stops
    // below that ancestor -- which it does as soon as a leaf's words are
    // computed from its entries (leaves without a bitmap), since the first walk
    // already sees every leaf's new entries. With every leaf current, each walk
    // keeps "internal word = OR of the children's words" (and the summaries)
    // true, so a walk that stops early leaves consistent ancestors behind,
    // and the end state does not depend on the order.
    std::sort(dirty.begin(), dirty.end());
    dirty.erase(std::unique(dirty.begin(), dirty.end()), dirty.end());
    thread_local std::vector<uint32_t> words;
    thread_local std::vector<uint32_t> changed;       // changed words of all leaves
    thread_local std::vector<std::pair<idx_t, size_t>> ranges; // (leaf, end in changed)
    changed.clear();
    ranges.clear();
    for (size_t i = 0; i < dirty.size();) {
        const idx_t leaf_id = dirty[i].first;
        words.clear();
        for (; i < dirty.size() && dirty[i].first == leaf_id; ++i) {
            words.push_back(dirty[i].second);
        }
        refresh_leaf_words(leaf_id, words);
        changed.insert(changed.end(), words.begin(), words.end());
        ranges.emplace_back(leaf_id, changed.size());
    }
    size_t begin = 0;
    for (const auto& [leaf_id, end] : ranges) {
        words.assign(changed.begin() + static_cast<std::ptrdiff_t>(begin),
                     changed.begin() + static_cast<std::ptrdiff_t>(end));
        begin = end;
        propagate_words_up(leaf_id, words);
    }
}

// ---------------------------------------------------------------------------
// Dynamic insertion / deletion
// ---------------------------------------------------------------------------

idx_t BFCTTree::descend_to_leaf(const float* x) const {
    idx_t curr = root_id;
    while (curr != -1 && !node_is_leaf(curr)) {
        const BFCTNodeLinks links = links_at(curr);
        const idx_t first_child = static_cast<idx_t>(links.first_child);
        // The children are contiguous, so this walks one run of the arena.
        const float* child_centroids = centroid_of(first_child);
        idx_t best = -1;
        float best_dist = 0.0f;
        for (uint32_t child_idx = 0; child_idx < links.child_count; ++child_idx) {
            const float dist = fvec_L2sqr(
                    x, child_centroids + static_cast<size_t>(child_idx) * static_cast<size_t>(d), d);
            if (best == -1 || dist < best_dist) {
                best_dist = dist;
                best = first_child + static_cast<idx_t>(child_idx);
            }
        }
        if (best == -1) {
            // Defensive: an internal node without children cannot be descended.
            break;
        }
        curr = best;
    }
    return curr;
}

void BFCTTree::propagate_statistics_up(idx_t node_id, const float* x, bool inserted) {
    idx_t curr = node_id;
    while (curr != -1) {
        BFCTNode& node = node_at(curr);
        const int64_t n_before = node.total_vectors;
        const int64_t n_after = inserted ? n_before + 1 : n_before - 1;

        float* centroid = centroid_of(curr);
        if (n_after <= 0) {
            node.total_vectors = 0;
            std::fill_n(centroid, static_cast<size_t>(d), 0.0f);
            node.sum_sq_dev = 0.0;
        } else {
            // Welford update: centroid moves toward (insert) or away from
            // (delete) x, and the dispersion accumulator is corrected with the
            // deviations measured against the centroid before and after.
            double m2_delta = 0.0;
            for (int j = 0; j < d; ++j) {
                const double dev_before =
                        static_cast<double>(x[j]) - static_cast<double>(centroid[j]);
                const double step = dev_before / static_cast<double>(n_after);
                const double c_new = inserted ? static_cast<double>(centroid[j]) + step
                                              : static_cast<double>(centroid[j]) - step;
                m2_delta += dev_before * (static_cast<double>(x[j]) - c_new);
                centroid[j] = static_cast<float>(c_new);
            }
            node.total_vectors = n_after;
            if (maintains_cluster_radii()) {
                node.sum_sq_dev += inserted ? m2_delta : -m2_delta;
                if (node.sum_sq_dev < 0.0) {
                    node.sum_sq_dev = 0.0;
                }
            }
        }
        // The cached radius is derived from the two values just updated.
        refresh_node_mean_sq_radius(curr);
        curr = node.parent;
    }
}

void BFCTTree::propagate_new_bits_up(
        idx_t node_id,
        std::vector<std::pair<uint32_t, uint64_t>>& entry_words) {
    idx_t curr = node_id;
    while (curr != -1 && !entry_words.empty()) {
        uint64_t* bitmap = bitmap_of(curr);
        uint64_t* summary = summary_of(curr);
        uint64_t* coarse = coarse_of(curr);
        if (bitmap == nullptr) {
            // A leaf tested from its entries: the entry is already stored, so
            // only its summary takes the bits, and all of them go up.
            for (const auto& rw : entry_words) {
                attribute_schema.mark_summary_bit(rw.first, summary);
                if (coarse != nullptr) {
                    attribute_schema.mark_coarse_bits(rw.first, rw.second, coarse);
                }
            }
            curr = node_at(curr).parent;
            continue;
        }
        size_t kept = 0;
        for (size_t j = 0; j < entry_words.size(); ++j) {
            const uint32_t word_idx = entry_words[j].first;
            const uint64_t bits = entry_words[j].second;
            if ((bitmap[word_idx] & bits) != bits) {
                bitmap[word_idx] |= bits;
                // Bits are only added, so the bucket now holds a node bit.
                if (summary != nullptr) {
                    attribute_schema.mark_summary_bit(word_idx, summary);
                    if (coarse != nullptr) {
                        attribute_schema.mark_coarse_bits(word_idx, bits, coarse);
                    }
                }
                entry_words[kept++] = entry_words[j];
            }
        }
        entry_words.resize(kept);
        curr = node_at(curr).parent;
    }
}

idx_t BFCTTree::add_vector(const float* x, const float* num_attrs, const uint64_t* cat_masks) {
    FAISS_THROW_IF_NOT_MSG(x != nullptr, "add_vector requires a non-null vector");
    check_tree_shape(/*require_dim=*/true);
    // max_leaf_size and split_factor are public fields: re-derive the split /
    // merge thresholds if either changed since build() (or the last update),
    // so a value set after build() takes effect at the next split.
    sync_split_thresholds();
    if (leaf_codec == BFCTLeafCodec::SQ8) {
        // Same reason as build(): untrained (all-zero) parameters would give
        // every added entry code 0, so the approximate distances could not
        // rank anything. The parameters come only from build() or read().
        FAISS_THROW_IF_NOT_MSG(
                sq8.trained,
                "SQ8 leaf codec requires build() with base vectors before add_vector");
    }
    // The same for the bin tables of quantile and label bins, which only
    // build() learns.
    FAISS_THROW_IF_NOT_MSG(
            attribute_schema.bins_trained(),
            "the bin tables of quantile / label bins are learned by build(): build the index before add_vector");
    // The vector is checked before anything changes, as build() checks its entries:
    // an L2 entry by check_l2_vectors (with or without SQ8; the k-means of a later
    // split_leaf trains on a sample and would not see it), an inner-product one by
    // its norm below.
    if (!is_ip()) check_l2_vectors(1, x, d);
    check_attribute_inputs(num_attrs, cat_masks, "add_vector");
    if (!has_leaf_coordinates) {
        FAISS_THROW_MSG(
                "BFCT index has no base vectors attached; "
                "call attach_base_vectors() after read() before inserting");
    }
    attribute_schema.validate_attributes(num_attrs, cat_masks);
    const float ip_ln_x = is_ip() ? static_cast<float>(ip_log_norm(ip_vector_norm(x, d))) : 0.0f;
    return insert_checked_vector(x, num_attrs, cat_masks, ip_ln_x);
}

idx_t BFCTTree::insert_checked_vector(
        const float* x,
        const float* num_attrs,
        const uint64_t* cat_masks,
        float ip_ln_x) {
    if (root_id == -1) {
        // A fresh slot has no children, which already makes it a leaf.
        root_id = allocate_root_slot();
        if (is_ip()) {
            // No entries to estimate from: an isotropic C has tr(Sigma C) = r^2 / d.
            ip_node_at(root_id).sigma_sq_ratio = 1.0f / static_cast<float>(d);
        }
    }

    idx_t over_node = -1;
    idx_t leaf_id = is_ip() ? descend_to_leaf_ip(x, ip_ln_x, &over_node) : descend_to_leaf(x);
    FAISS_THROW_IF_NOT_MSG(leaf_id != -1, "BFCT greedy descent reached an invalid node");

    const size_t num_numeric = static_cast<size_t>(attribute_schema.num_numerical());
    const size_t label_words = static_cast<size_t>(attribute_schema.total_cat_words());
    {
        BFCTLeafStorage& leaf = node_at(leaf_id).leaf;
        if (leaf.empty()) {
            // A fresh (or fully merged-away) leaf has no layout yet.
            reset_leaf_storage(leaf, 0, static_cast<size_t>(d));
        }
        FAISS_THROW_IF_NOT_MSG(
                leaf.dim() == static_cast<size_t>(d) && leaf.num_numerical() == num_numeric &&
                        leaf.cat_words() == label_words &&
                        leaf.label_columns() == static_cast<size_t>(attribute_schema.num_label_columns()) &&
                        leaf.bin_columns() == leaf_bin_columns(),
                "BFCT leaf storage is inconsistent: coordinates are missing");
    }

    const idx_t ext_id = next_external_id++;
    {
        BFCTLeafStorage& leaf = node_at(leaf_id).leaf;
        thread_local std::vector<uint32_t> bins;
        bins.resize(num_numeric);
        const float* num_values = num_numeric > 0 ? num_attrs : nullptr;
        const size_t entry_idx = leaf.append(
                x, num_values, label_words > 0 ? cat_masks : nullptr, ext_id,
                input_bins(num_values, bins.data()), leaf_codec == BFCTLeafCodec::SQ8 ? &sq8 : nullptr);
        if (static_cast<size_t>(ext_id) >= vector_to_loc.size()) {
            vector_to_loc.resize(static_cast<size_t>(ext_id) + 1);
        }
        location_at(ext_id) = {leaf_id, static_cast<int>(entry_idx)};
    }

    ntotal += 1;
    if (is_ip() && leaf_codec == BFCTLeafCodec::SQ8) {
        ip_track_sq8_range(x);
    }
    propagate_statistics_up(leaf_id, x, true);
    // Reused across calls, see update_attributes_batch.
    thread_local std::vector<std::pair<uint32_t, uint64_t>> entry_words;
    entry_words.clear();
    for_each_input_attribute_word(
            attribute_schema, num_attrs, cat_masks, [](uint32_t word_idx, uint64_t bits) {
                entry_words.emplace_back(word_idx, bits);
            });
    propagate_new_bits_up(leaf_id, entry_words);

    if (over_node != -1 && ip_note_entry_over_ceiling(over_node)) {
        return ext_id;
    }

    // Margin-based split: at most one split per insertion, no cascading.
    if (node_at(leaf_id).total_vectors > split_threshold) {
        split_leaf(leaf_id);
    }
    return ext_id;
}

void BFCTTree::add_vectors(
        idx_t n,
        const float* x,
        const float* num_attrs,
        const uint64_t* cat_masks,
        idx_t* out_ids) {
    // A negative count would pass the n == 0 early return below (as build()).
    FAISS_THROW_IF_NOT_MSG(n >= 0, "add_vectors requires n >= 0");
    check_attribute_inputs(num_attrs, cat_masks, "add_vectors");
    const size_t num_numeric = static_cast<size_t>(attribute_schema.num_numerical());
    const size_t label_words = static_cast<size_t>(attribute_schema.total_cat_words());
    // Reject the whole batch before inserting anything.
    for (idx_t i = 0; i < n; ++i) {
        attribute_schema.validate_attributes(
                entry_ptr(num_attrs, static_cast<size_t>(i), num_numeric),
                entry_ptr(cat_masks, static_cast<size_t>(i), label_words));
    }
    if (leaf_codec == BFCTLeafCodec::SQ8 && n > 0) {
        FAISS_THROW_IF_NOT_MSG(
                sq8.trained,
                "SQ8 leaf codec requires build() with base vectors before add_vector");
    }
    FAISS_THROW_IF_NOT_MSG(
            n == 0 || attribute_schema.bins_trained(),
            "the bin tables of quantile / label bins are learned by build(): build the index before add_vector");
    if (n == 0) {
        return;
    }
    // Every check of add_vector, once for the whole batch, so that a bad entry
    // leaves the index unchanged; then each vector is inserted without them.
    FAISS_THROW_IF_NOT_MSG(x != nullptr, "add_vectors requires non-null vectors");
    check_tree_shape(/*require_dim=*/true);
    sync_split_thresholds();
    std::vector<float> norms;
    if (is_ip()) {
        norms = ip_vector_norms(n, x, d);
    } else {
        check_l2_vectors(n, x, d);
    }
    if (!has_leaf_coordinates) {
        FAISS_THROW_MSG(
                "BFCT index has no base vectors attached; "
                "call attach_base_vectors() after read() before inserting");
    }
    for (idx_t i = 0; i < n; ++i) {
        const float ip_ln_x = is_ip() ? static_cast<float>(ip_log_norm(norms[static_cast<size_t>(i)])) : 0.0f;
        const idx_t assigned = insert_checked_vector(
                &x[static_cast<size_t>(i) * d],
                entry_ptr(num_attrs, static_cast<size_t>(i), num_numeric),
                entry_ptr(cat_masks, static_cast<size_t>(i), label_words), ip_ln_x);
        if (out_ids) {
            out_ids[i] = assigned;
        }
    }
}

void BFCTTree::split_leaf(idx_t leaf_id) {
    if (K < 2) {
        return;
    }
    // Collect live vectors; tombstones are dropped by the split itself.
    std::vector<size_t> live;
    {
        const BFCTNode& leaf = node_at(leaf_id);
        live.reserve(leaf.leaf.size());
        for (size_t i = 0; i < leaf.leaf.size(); ++i) {
            if (!leaf.leaf.is_deleted(i)) {
                live.push_back(i);
            }
        }
    }
    const size_t live_count = live.size();
    if (live_count < static_cast<size_t>(K)) {
        return;
    }

    const size_t num_numeric = static_cast<size_t>(attribute_schema.num_numerical());
    const size_t label_words = static_cast<size_t>(attribute_schema.total_cat_words());
    std::vector<float> sub_x(live_count * static_cast<size_t>(d));
    std::vector<float> sub_num_attrs(live_count * num_numeric);
    std::vector<uint64_t> sub_cat_attrs(live_count * label_words);
    const size_t bin_columns = leaf_bin_columns();
    std::vector<uint32_t> sub_bins(live_count * bin_columns);
    std::vector<idx_t> sub_ids(live_count);
    {
        const BFCTNode& leaf = node_at(leaf_id);
        // Every entry's labels in one pass over the leaf's inverted lists.
        const uint64_t* label_rows = gather_leaf_label_rows(leaf.leaf);
        for (size_t i = 0; i < live_count; ++i) {
            std::copy_n(leaf.leaf.coords(live[i]), d, &sub_x[i * static_cast<size_t>(d)]);
            leaf.leaf.get_attrs(live[i], num_numeric > 0 ? &sub_num_attrs[i * num_numeric] : nullptr, nullptr);
            if (label_rows != nullptr) {
                std::copy_n(label_rows + live[i] * label_words, label_words, &sub_cat_attrs[i * label_words]);
            }
            leaf.leaf.get_bins(live[i], bin_columns > 0 ? &sub_bins[i * bin_columns] : nullptr);
            sub_ids[i] = leaf.leaf.id(live[i]);
        }
    }

    std::vector<idx_t> labels(live_count);
    IPLeafSplit ip_plan;
    if (is_ip()) {
        ip_plan = ip_label_leaf_split(leaf_id, live_count, sub_x.data(), labels.data());
    } else {
        l2_kmeans_labels(live_count, sub_x.data(), nullptr, labels.data());
    }
    const auto groups = group_by_label(labels.data(), live_count, K, [](size_t i) { return i; });

    // A degenerate clustering that keeps every point together must not split,
    // otherwise the same leaf would be re-split on every subsequent insertion.
    const size_t used_children = count_nonempty_groups(groups);
    if (used_children < 2) {
        return;
    }

    node_at(leaf_id).leaf.clear();
    const idx_t first_child = claim_child_block(leaf_id, used_children);
    idx_t next_child = first_child;
    for (int child_idx = 0; child_idx < K; ++child_idx) {
        const std::vector<size_t>& group = groups[static_cast<size_t>(child_idx)];
        if (group.empty()) {
            continue;
        }
        const idx_t child_id = next_child++;
        BFCTNode& child = node_at(child_id);
        child.parent = leaf_id;
        reset_leaf_storage(child.leaf, group.size(), static_cast<size_t>(d));
        for (size_t i = 0; i < group.size(); ++i) {
            const size_t src = group[i];
            child.leaf.set_entry(
                    i,
                    &sub_x[src * static_cast<size_t>(d)],
                    entry_ptr(sub_num_attrs.data(), src, num_numeric),
                    entry_ptr(sub_cat_attrs.data(), src, label_words),
                    sub_ids[src],
                    entry_ptr(sub_bins.data(), src, bin_columns), leaf_codec == BFCTLeafCodec::SQ8 ? &sq8 : nullptr);
            vector_to_loc[static_cast<size_t>(sub_ids[src])] = {child_id, static_cast<int>(i)};
        }
        child.leaf.finish_labels(); // the inverted lists of the filled leaf
        if (is_ip()) {
            ip_init_split_child(child_id, leaf_id, ip_plan, child_idx, group);
        }
    }
    if (ip_plan.norm_split) {
        ip_finish_norm_split(leaf_id, ip_plan);
    }

    // The parent keeps the same live vector set, so its centroid, dispersion,
    // total_vectors, bitmap and summary all remain valid; only its storage
    // role changes -- except that a leaf tested from its entries had no bitmap,
    // so its new one (the entry of its child block) is built from the children.
    for (idx_t child_id = first_child; child_id < next_child; ++child_id) {
        recompute_node_statistics(child_id);
        recompute_node_bitmap(child_id);
    }
    if (leaves_have_no_bitmap()) {
        recompute_node_bitmap(leaf_id);
    }
}

bool BFCTTree::remove_vector(idx_t vector_id) {
    if (vector_id < 0 || vector_id >= static_cast<idx_t>(vector_to_loc.size())) {
        return false;
    }
    const BFCTVectorLocation loc = location_at(vector_id);
    if (loc.node_id < 0 || loc.entry_idx < 0) {
        return false;
    }
    if (!has_leaf_coordinates) {
        FAISS_THROW_MSG(
                "BFCT index has no base vectors attached; "
                "call attach_base_vectors() after read() before removing");
    }

    const idx_t leaf_id = loc.node_id;
    const size_t entry_idx = static_cast<size_t>(loc.entry_idx);
    BFCTLeafStorage& leaf = node_at(leaf_id).leaf;
    // The removed entry's bits can only disappear from the words it sets.
    // Reused across calls, see update_attributes_batch.
    thread_local std::vector<uint32_t> words;
    words.clear();
    for_each_leaf_entry_word(
            attribute_schema, leaf, entry_idx, [](uint32_t word_idx, uint64_t) {
                words.push_back(word_idx);
            });

    // A tombstone keeps the entry's coordinates in place, and nothing below
    // reallocates the leaf block before try_merge_children, so the statistics
    // update can read them without a copy.
    leaf.set_deleted(entry_idx, true);
    location_at(vector_id) = BFCTVectorLocation();
    ntotal -= 1;
    if (is_ip()) {
        ip_forget_removed_entry(leaf_id, leaf.coords(entry_idx));
    }

    propagate_statistics_up(leaf_id, leaf.coords(entry_idx), false);
    refresh_leaf_words(leaf_id, words);
    propagate_words_up(leaf_id, words);

    const idx_t parent_id = node_at(leaf_id).parent;
    if (parent_id != -1) {
        // Same as add_vector(): the merge threshold follows the public
        // max_leaf_size. refresh_split_thresholds() clamps a value below 1.
        sync_split_thresholds();
        try_merge_children(parent_id);
    }
    return true;
}

size_t BFCTTree::remove_vectors(const idx_t* vector_ids, size_t size) {
    size_t removed = 0;
    for (size_t i = 0; i < size; ++i) {
        if (remove_vector(vector_ids[i])) {
            ++removed;
        }
    }
    return removed;
}

void BFCTTree::try_merge_children(idx_t parent_id) {
    const BFCTNodeLinks parent_links = links_at(parent_id);
    if (parent_links.child_count == 0) {
        return;
    }
    if (node_at(parent_id).total_vectors > merge_threshold) {
        return;
    }
    const idx_t first_child = static_cast<idx_t>(parent_links.first_child);
    // A parent below the merge threshold is not guaranteed to have only leaf
    // children: deletions are only checked at the parent of the affected leaf,
    // so an internal sibling can linger below the threshold. Verify explicitly
    // and skip the merge otherwise.
    std::vector<idx_t> children;
    children.reserve(parent_links.child_count);
    for (uint32_t child_idx = 0; child_idx < parent_links.child_count; ++child_idx) {
        const idx_t child_id = first_child + static_cast<idx_t>(child_idx);
        if (!node_is_leaf(child_id)) {
            return;
        }
        children.push_back(child_id);
    }
    size_t live_total = 0;
    for (idx_t child_id : children) {
        const BFCTNode& child = node_at(child_id);
        for (size_t i = 0; i < child.leaf.size(); ++i) {
            if (!child.leaf.is_deleted(i)) {
                ++live_total;
            }
        }
    }

    // Gather the live entries of every child into a fresh block. The target's
    // own storage is empty (it is an internal node), and the children's
    // blocks stay untouched until their slots are released below.
    const size_t num_numeric = static_cast<size_t>(attribute_schema.num_numerical());
    const size_t label_words = static_cast<size_t>(attribute_schema.total_cat_words());
    const size_t bin_columns = leaf_bin_columns();
    BFCTLeafStorage merged;
    reset_leaf_storage(merged, live_total, static_cast<size_t>(d));
    std::vector<float> num_values(num_numeric);
    std::vector<uint64_t> label_values(label_words);
    std::vector<uint32_t> bin_values(bin_columns);
    size_t next = 0;
    for (idx_t child_id : children) {
        const BFCTLeafStorage& child = node_at(child_id).leaf;
        // Every entry's labels in one pass over the child's inverted lists.
        const uint64_t* label_rows = gather_leaf_label_rows(child);
        for (size_t i = 0; i < child.size(); ++i) {
            if (child.is_deleted(i)) {
                continue;
            }
            child.get_attrs(i, num_values.data(), nullptr);
            if (label_rows != nullptr) {
                std::copy_n(label_rows + i * label_words, label_words, label_values.data());
            }
            child.get_bins(i, bin_values.data());
            merged.set_entry(
                    next, child.coords(i), num_values.data(), label_values.data(), child.id(i),
                    bin_columns > 0 ? bin_values.data() : nullptr, leaf_codec == BFCTLeafCodec::SQ8 ? &sq8 : nullptr);
            location_at(child.id(i)) = {
                    parent_id, static_cast<int>(next)};
            ++next;
        }
    }
    merged.finish_labels(); // the inverted lists of the filled leaf
    node_at(parent_id).leaf = std::move(merged);
    // Read before the block is released. The first child is the top step: the
    // step of the largest norm always has an entry when the split is made.
    const float ip_top_step_ceiling = is_ip() ? ip_node_at(first_child).log_norm_ceiling : HUGE_VALF;

    // The whole block goes back to the free list as one run, which is exactly
    // the shape a later split asks for.
    links_at(parent_id) = BFCTNodeLinks();
    release_child_block(first_child);
    if (is_ip()) {
        ip_finish_merge(parent_id, live_total, ip_top_step_ceiling);
    }

    // Tombstones are gone: re-anchor the statistics on exact data (this also
    // clears the drift accumulated by the incremental updates). The bitmap is
    // already exact: it was the OR of the children's bitmaps, each of which
    // encoded exactly its live entries, and the merged leaf holds exactly those
    // entries (check_tree_invariants verifies this). The same holds for the
    // summary, which is all a leaf tested from its entries keeps: its bitmap
    // went back with the child block.
    // So do the coarse words (kLeafCoarseWords) of the former internal node,
    // derived from that bitmap; they are rebuilt from the entries anyway, which
    // is cheap next to the merge, so that they never depend on the bitmap
    // that just went back.
    coarsen_leaf(parent_id);
    recompute_node_statistics(parent_id);
}

} // namespace faiss
