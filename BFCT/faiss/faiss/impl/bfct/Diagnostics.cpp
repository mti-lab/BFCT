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
#include <faiss/impl/bfct/LeafScan-inl.h>
#include <faiss/impl/bfct/NodeTest-inl.h>
#include <faiss/impl/bfct/TreeHelpers-inl.h>
#include <faiss/utils/distances.h>
#include <faiss/utils/simd_impl/bfct_dispatch.h>

namespace faiss {

using namespace bfct_internal;

// ---------------------------------------------------------------------------
// Diagnostics
// ---------------------------------------------------------------------------

BFCTIndexStats BFCTTree::get_index_stats() const {
    BFCTIndexStats stats;
    stats.allocated_node_slots = static_cast<int64_t>(nodes.size());
    // Freed slots are counted in slots, not blocks, so the ratio to
    // allocated_node_slots still reads as a fragmentation rate.
    stats.free_node_slots =
            static_cast<int64_t>(free_child_blocks.size()) * static_cast<int64_t>(std::max(K, 1));
    stats.live_vectors = ntotal;
    // No early return for an empty index: the header, the schema and the
    // trailing counters are serialized even when there are no nodes at all, so
    // serialized_total_bytes must account for them.
    accumulate_payload_bytes(stats);
    accumulate_tree_shape(stats);
    accumulate_serialized_bytes(stats);
    stats.payload_total_bytes = stats.tree_payload_bytes + stats.bitmap_payload_bytes +
            stats.mapping_payload_bytes + stats.vector_payload_bytes +
            stats.auxiliary_payload_bytes + stats.code_payload_bytes;
    stats.serialized_total_bytes = stats.serialized_header_bytes + stats.serialized_tree_bytes +
            stats.serialized_bitmap_bytes + stats.serialized_mapping_bytes +
            stats.serialized_vector_bytes + stats.serialized_code_bytes + stats.serialized_auxiliary_bytes;
    return stats;
}

void BFCTTree::accumulate_payload_bytes(BFCTIndexStats& stats) const {
    const uint64_t dim = static_cast<uint64_t>(d);
    const uint64_t words = static_cast<uint64_t>(bitmap_words());
    const uint64_t num_numeric = static_cast<uint64_t>(attribute_schema.num_numerical());
    const uint64_t label_words = static_cast<uint64_t>(attribute_schema.total_cat_words());

    // The centroid, the bitmap and the child range live in the arenas, which
    // are sized by node count rather than per node, so they are accounted for
    // once below instead of inside this lambda.
    auto accumulate_node_sizes = [&](const BFCTNode& node, bool is_leaf) {
        stats.tree_payload_bytes += static_cast<uint64_t>(sizeof(node.parent));
        stats.tree_payload_bytes += static_cast<uint64_t>(sizeof(node.total_vectors));
        // Leaf payloads count the entries in use (size), not the spare capacity
        // or the alignment padding of the leaf block.
        const uint64_t entries = static_cast<uint64_t>(node.leaf.size());
        stats.tree_payload_bytes += entries * static_cast<uint64_t>(sizeof(idx_t));
        // Attribute values follow the vectors into the leaves.
        stats.mapping_payload_bytes += entries *
                (static_cast<uint64_t>(node.leaf.num_numerical()) * sizeof(float));
        // The labels as the leaf holds them (bit columns and inverted lists).
        stats.mapping_payload_bytes += static_cast<uint64_t>(node.leaf.label_bytes());
        // The bin columns of leaves tested from their entries (in memory only).
        stats.mapping_payload_bytes +=
                entries * static_cast<uint64_t>(node.leaf.bin_columns()) * sizeof(uint32_t);
        // Base vector coordinates held by the leaves (none before attach,
        // except the zeroed entries of a leaf read with its SQ8 codes).
        stats.vector_payload_bytes +=
                entries * static_cast<uint64_t>(node.leaf.dim()) * sizeof(float);
        // Tombstone flags and the dispersion accumulator are BFCT-specific.
        stats.auxiliary_payload_bytes += entries * static_cast<uint64_t>(sizeof(uint8_t));
        stats.auxiliary_payload_bytes += static_cast<uint64_t>(sizeof(node.sum_sq_dev));

        // Serialized layout (see write_impl): the arenas are written in bulk,
        // one fixed-width entry per allocated slot including the freed ones.
        stats.serialized_tree_bytes += sizeof(BFCTNodeLinks);               // child range + mean squared radius
        stats.serialized_tree_bytes += sizeof(int64_t);                   // parent
        stats.serialized_tree_bytes += dim * sizeof(float);               // centroid
        stats.serialized_tree_bytes += sizeof(int64_t);                   // total_vectors
        stats.serialized_auxiliary_bytes += sizeof(double);               // sum_sq_dev
        if (is_leaf) {
            const uint64_t local = static_cast<uint64_t>(node.leaf.size());
            stats.serialized_tree_bytes += sizeof(uint32_t);              // local count
            stats.serialized_tree_bytes += local * sizeof(int64_t);       // external IDs
            stats.serialized_mapping_bytes += local * num_numeric * sizeof(float);
            // The bit columns, one word per entry each (write_nodes).
            stats.serialized_mapping_bytes += local * static_cast<uint64_t>(node.leaf.label_columns()) * sizeof(uint64_t);
            if (label_words > static_cast<uint64_t>(attribute_schema.num_label_columns())) {
                // The label count, the label IDs, their offsets (count + 1)
                // and the entries of the lists, all uint32 (write_nodes).
                const uint64_t keys = static_cast<uint64_t>(node.leaf.label_key_count());
                const uint64_t list_entries = static_cast<uint64_t>(node.leaf.label_entry_count());
                stats.serialized_mapping_bytes += (2 + 2 * keys + list_entries) * sizeof(uint32_t);
            }
            stats.serialized_auxiliary_bytes += local * sizeof(uint8_t);  // tombstones
        }
    };

    // Byte accounting covers every allocated node slot, including slots freed by
    // merges. Node IDs are array offsets, so freed slots cannot be compacted
    // away: they still occupy memory and write_impl() still serializes them.
    // Counting only reachable nodes here would under-report the file size.
    for (size_t node_id = 0; node_id < nodes.size(); ++node_id) {
        accumulate_node_sizes(nodes[node_id], node_links[node_id].child_count == 0);
    }
    // Arena payloads, sized by allocated slot count.
    const uint64_t slots = static_cast<uint64_t>(nodes.size());
    stats.tree_payload_bytes += slots * static_cast<uint64_t>(sizeof(BFCTNodeLinks));
    stats.tree_payload_bytes += slots * dim * sizeof(float);
    if (is_ip()) {
        stats.tree_payload_bytes += slots * (sizeof(BFCTIPNode) + sizeof(float));
        // sigma_sq_ratio, log_norm_max, log_norm_ceiling, step, entries_over_ceiling and norm_split per slot.
        stats.serialized_tree_bytes += slots * (5 * sizeof(float) + sizeof(uint8_t));
    }
    // One bitmap per slot, or per child block when the leaves are tested
    // from their entries; written to the file as it is.
    const uint64_t bitmap_count = static_cast<uint64_t>(bitmap_count_for(nodes.size()));
    stats.bitmap_payload_bytes += bitmap_count * words * sizeof(uint64_t);
    stats.serialized_bitmap_bytes += bitmap_count * words * sizeof(uint64_t);
    // The bitmap summary is in memory only: derived on read, not written.
    stats.bitmap_payload_bytes +=
            slots * static_cast<uint64_t>(summary_words()) * sizeof(uint64_t);
    // So are the coarse words.
    stats.bitmap_payload_bytes +=
            slots * static_cast<uint64_t>(coarse_words()) * sizeof(uint64_t);

    stats.mapping_payload_bytes +=
            static_cast<uint64_t>(vector_to_loc.size()) * static_cast<uint64_t>(sizeof(BFCTVectorLocation));
    stats.auxiliary_payload_bytes +=
            static_cast<uint64_t>(free_child_blocks.size()) * static_cast<uint64_t>(sizeof(idx_t));
    stats.auxiliary_payload_bytes += (sq8.min.size() + sq8.scale.size() + sq8.inv_scale.size()) * sizeof(float);
    for (size_t node_id = 0; node_id < nodes.size(); ++node_id) {
        const BFCTNode& node = nodes[node_id];
        if (node.leaf.has_codes()) {
            stats.code_payload_bytes += node.leaf.size() * node.leaf.dim();
        }
        if (node.leaf.has_sq8_norms()) {
            // The SQ8 norm of each entry (derived; not in the file; L2 only).
            stats.auxiliary_payload_bytes += static_cast<uint64_t>(node.leaf.size()) * sizeof(float);
        }
        if (node.leaf.partial_norms() != nullptr) {
            // The two partial norms of each entry (also in the file).
            stats.auxiliary_payload_bytes += static_cast<uint64_t>(node.leaf.size()) * 2 * sizeof(float);
        }
        // The file holds d code bytes per entry of every SQ8 leaf.
        if (leaf_codec == BFCTLeafCodec::SQ8 && node_links[node_id].child_count == 0)
            stats.serialized_code_bytes += static_cast<uint64_t>(node.leaf.size()) * static_cast<uint64_t>(d);
        // And two partial norms per entry.
        if (partial_dims > 0 && node_links[node_id].child_count == 0)
            stats.serialized_auxiliary_bytes += static_cast<uint64_t>(node.leaf.size()) * 2 * sizeof(float);
    }
}

void BFCTTree::accumulate_tree_shape(BFCTIndexStats& stats) const {
    // Shape statistics, in contrast, describe the live tree only.
    int64_t leaf_depth_sum = 0;

    if (root_id >= 0 && static_cast<size_t>(root_id) < nodes.size()) {
        std::vector<std::pair<idx_t, int64_t>> stack;
        std::vector<uint8_t> seen(nodes.size(), 0);
        stack.push_back({root_id, 0});

        while (!stack.empty()) {
            const idx_t node_id = stack.back().first;
            const int64_t depth = stack.back().second;
            stack.pop_back();
            if (node_id < 0 || static_cast<size_t>(node_id) >= nodes.size()) {
                continue;
            }
            if (seen[static_cast<size_t>(node_id)] != 0) {
                continue;
            }
            seen[static_cast<size_t>(node_id)] = 1;

            const BFCTNode& node = node_at(node_id);
            const BFCTNodeLinks links = links_at(node_id);
            ++stats.total_nodes;
            if (depth > stats.max_depth) {
                stats.max_depth = depth;
            }
            if (links.child_count == 0) {
                ++stats.leaf_nodes;
                leaf_depth_sum += depth;
                stats.tombstone_vectors +=
                        static_cast<int64_t>(node.leaf.size()) - node.total_vectors;
                continue;
            }
            for (uint32_t child_idx = 0; child_idx < links.child_count; ++child_idx) {
                stack.push_back(
                        {static_cast<idx_t>(links.first_child) + static_cast<idx_t>(child_idx), depth + 1});
            }
        }
    } else {
        // Fallback for malformed roots; report conservative depth=0.
        for (size_t node_id = 0; node_id < nodes.size(); ++node_id) {
            ++stats.total_nodes;
            if (node_links[node_id].child_count == 0) {
                ++stats.leaf_nodes;
                stats.tombstone_vectors += static_cast<int64_t>(nodes[node_id].leaf.size()) -
                        nodes[node_id].total_vectors;
            }
        }
    }

    if (stats.leaf_nodes > 0) {
        stats.avg_leaf_depth = static_cast<double>(leaf_depth_sum) / static_cast<double>(stats.leaf_nodes);
    }
}

void BFCTTree::accumulate_serialized_bytes(BFCTIndexStats& stats) const {
    stats.serialized_header_bytes += sizeof(int);       // d
    stats.serialized_header_bytes += sizeof(int64_t);   // ntotal
    stats.serialized_header_bytes += sizeof(is_trained);
    stats.serialized_header_bytes += sizeof(int);       // metric type
    stats.serialized_header_bytes += sizeof(uint8_t) + (sq8.min.size() + sq8.scale.size()) * sizeof(float); // codec + parameters
    stats.serialized_header_bytes += sizeof(uint8_t);   // the unused byte after the codec
    stats.serialized_header_bytes += sizeof(int32_t);   // partial_dims
    stats.serialized_header_bytes += sizeof(uint8_t);   // kmeans_algo
    if (is_ip()) {
        stats.serialized_header_bytes += sizeof(float); // ip_sigma_sample_ratio
        stats.serialized_header_bytes += 4 * sizeof(int32_t); // BFCTIPUpdatePolicy
        if (leaf_codec == BFCTLeafCodec::SQ8) {
            stats.serialized_header_bytes += sizeof(uint32_t) +
                    (ip_sq8_seen_lo.size() + ip_sq8_seen_hi.size()) * sizeof(float); // the range statistics
        }
    }
    stats.serialized_header_bytes += sizeof(uint32_t);  // serialization version
    stats.serialized_header_bytes += sizeof(int32_t);   // K
    stats.serialized_header_bytes += sizeof(int32_t);   // max_leaf_size
    stats.serialized_header_bytes += sizeof(int32_t);   // kmeans_niter
    stats.serialized_header_bytes += sizeof(float);     // split_factor
    stats.serialized_header_bytes += sizeof(int64_t);   // root_id
    stats.serialized_header_bytes += sizeof(int64_t);   // next_external_id
    stats.serialized_header_bytes += sizeof(uint32_t);  // node count

    // The external-ID -> location map is not serialized: read_impl() rebuilds it
    // from the leaves.
    stats.serialized_mapping_bytes += sizeof(uint32_t); // spec count
    stats.serialized_header_bytes += sizeof(uint8_t);   // leaf layout
    stats.serialized_mapping_bytes += static_cast<uint64_t>(attribute_schema.size()) *
            (sizeof(uint8_t) + sizeof(float) * 2 + sizeof(int32_t) * 2 +
             sizeof(uint8_t) + sizeof(int32_t) * 2);
    // The bin table of each attribute (write_attribute_schema), which the
    // schema also holds in memory.
    for (size_t attr_idx = 0; attr_idx < attribute_schema.size(); ++attr_idx) {
        const int attr = static_cast<int>(attr_idx);
        const uint64_t edge_bytes = attribute_schema.numerical_edges(attr).size() * sizeof(float) +
                attribute_schema.int32_edges(attr).size() * sizeof(int32_t);
        const uint64_t label_table_bytes = attribute_schema.label_to_bin(attr).size() * sizeof(uint32_t);
        stats.mapping_payload_bytes += edge_bytes + label_table_bytes;
        if (attribute_schema.spec(attr).kind == BFCTAttrKind::Numerical) {
            stats.serialized_mapping_bytes += sizeof(uint8_t) + edge_bytes; // binning + edges
        } else {
            // label_bins, label_binning, label_prior, label_storage + the label -> bin table
            stats.serialized_mapping_bytes += sizeof(int32_t) + 3 * sizeof(uint8_t) + label_table_bytes;
        }
    }

    // Base vectors are never serialized: they are re-attached after read().
    stats.serialized_auxiliary_bytes += sizeof(uint32_t);    // free block count
    stats.serialized_auxiliary_bytes +=
            static_cast<uint64_t>(free_child_blocks.size()) * sizeof(int64_t);
}

void BFCTTree::node_filter_mask(
        const BFCTDNFPredicate& pred,
        uint8_t* out,
        bool use_summary) const {
    const BFCTDNFPredicate* const pred_ptr = &pred;
    check_predicates(1, &pred_ptr, 1);
    const detail::BFCTKernels kernels = detail::bfct_select_kernels();
    const size_t words = bitmap_words();
    for (size_t slot = 0; slot < nodes.size(); ++slot) {
        const idx_t node_id = static_cast<idx_t>(slot);
        const uint64_t* bitmap = bitmap_of(node_id);
        if (bitmap == nullptr) {
            // A leaf (or free slot) tested from its entries; with use_summary
            // false every condition scans the entries.
            out[slot] = summary_coarse_node_test(
                                nodes[slot].leaf, nullptr, summary_of(node_id), coarse_of(node_id),
                                pred, attribute_schema, kernels, use_summary, nullptr)
                    ? 1
                    : 0;
            continue;
        }
        if (use_summary && attribute_schema.num_coarse_words() > 0) {
            // An internal node of a leaf-entries schema: as in the search.
            out[slot] = summary_coarse_node_test(
                                nodes[slot].leaf, bitmap, summary_of(node_id), coarse_of(node_id),
                                pred, attribute_schema, kernels, true, nullptr)
                    ? 1
                    : 0;
            continue;
        }
        out[slot] = node_satisfies_dnf_impl(
                            bitmap,
                            use_summary ? summary_of(node_id) : nullptr,
                            pred,
                            words,
                            kernels)
                ? 1
                : 0;
    }
}

void BFCTTree::vector_filter_mask(const BFCTDNFPredicate& pred, uint8_t* out) const {
    const BFCTDNFPredicate* const pred_ptr = &pred;
    check_predicates(1, &pred_ptr, 1);
    const detail::BFCTKernels kernels = detail::bfct_select_kernels();
    std::fill_n(out, static_cast<size_t>(std::max<idx_t>(next_external_id, 0)), uint8_t(0));
    std::vector<uint64_t> mask;
    for (size_t node_id = 0; node_id < nodes.size(); ++node_id) {
        const BFCTLeafStorage& leaf = nodes[node_id].leaf;
        if (node_links[node_id].child_count != 0 || leaf.empty()) {
            continue;
        }
        const size_t mask_words = leaf_mask_words(leaf.size());
        mask.assign(4 * mask_words, 0);
        leaf_filter_mask(leaf, pred, attribute_schema, kernels, mask.data(), mask.data() + mask_words);
        for (size_t i = 0; i < leaf.size(); ++i) {
            if ((mask[i / 64] >> (i % 64)) & 1) {
                out[static_cast<size_t>(leaf.id(i))] = 1;
            }
        }
    }
}

BFCTNodeFalsePositives BFCTTree::count_node_false_positives(const BFCTDNFPredicate& pred) const {
    BFCTNodeFalsePositives out;
    const std::vector<idx_t> model_nodes = label_model_nodes();
    if (model_nodes.empty()) return out;
    std::vector<uint8_t> passes(nodes.size(), 0);
    node_filter_mask(pred, passes.data(), true); // checks the predicate
    // Whether a node holds a live entry that satisfies pred: its leaves'
    // exact filter, carried up to every ancestor.
    const detail::BFCTKernels kernels = detail::bfct_select_kernels();
    std::vector<uint8_t> holds(nodes.size(), 0);
    std::vector<uint64_t> mask;
    for (const idx_t node_id : model_nodes) {
        const BFCTLeafStorage& leaf = nodes[static_cast<size_t>(node_id)].leaf;
        if (links_at(node_id).child_count != 0 || leaf.empty()) continue;
        const size_t mask_words = leaf_mask_words(leaf.size());
        mask.assign(4 * mask_words, 0);
        leaf_filter_mask(leaf, pred, attribute_schema, kernels, mask.data(), mask.data() + mask_words);
        bool any = false;
        for (size_t w = 0; w < mask_words && !any; ++w) any = mask[w] != 0;
        for (idx_t up = node_id; any && up >= 0 && !holds[static_cast<size_t>(up)];
             up = nodes[static_cast<size_t>(up)].parent) {
            holds[static_cast<size_t>(up)] = 1;
        }
    }
    for (const idx_t node_id : model_nodes) {
        ++out.nodes;
        if (!passes[static_cast<size_t>(node_id)]) continue;
        ++out.passed;
        if (!holds[static_cast<size_t>(node_id)]) ++out.false_positives;
    }
    return out;
}

void BFCTTree::check_tree_invariants() const {
    std::vector<uint8_t> reached;
    check_tree_structure(reached);
    check_bitmap_invariants(reached);
    if (is_ip() && !nodes.empty()) {
        check_ip_invariants(reached);
    }
    if (leaf_codec == BFCTLeafCodec::SQ8 && has_leaf_coordinates) {
        FAISS_THROW_IF_NOT_MSG(sq8.min.size() == static_cast<size_t>(d), "Missing SQ8 parameters");
        FAISS_THROW_IF_NOT_MSG(sq8.trained || ntotal == 0, "SQ8 entries encoded with untrained parameters");
        std::vector<uint8_t> encoded(d);
        for (const BFCTNode& node : nodes) {
            const BFCTLeafStorage& leaf = node.leaf;
            if (leaf.empty()) continue;
            FAISS_THROW_IF_NOT_MSG(leaf.has_codes() && leaf.codes_data() != nullptr, "Missing SQ8 leaf codes");
            for (size_t i = 0; i < leaf.size(); ++i) {
                if (leaf.is_deleted(i)) continue;
                sq8.encode_scalar(leaf.coords(i), encoded.data());
                FAISS_THROW_IF_NOT_MSG(std::equal(encoded.begin(), encoded.end(), leaf.codes(i)), "SQ8 codes disagree with float entries");
            }
        }
    }
    // The SQ8 norm of every entry follows its codes, also when the codes came from
    // a file and the coordinates are not attached yet (they are derived on read).
    // Only an L2 index keeps them (leaf_sq8_norms()).
    if (leaf_codec == BFCTLeafCodec::SQ8) {
        for (const BFCTNode& node : nodes) {
            const BFCTLeafStorage& leaf = node.leaf;
            FAISS_THROW_IF_NOT_MSG(
                    leaf.empty() || leaf.has_sq8_norms() == leaf_sq8_norms(), "SQ8 norms kept for the wrong metric");
            if (leaf.empty() || leaf.codes_data() == nullptr || !leaf.has_sq8_norms()) continue;
            for (size_t i = 0; i < leaf.size(); ++i) {
                FAISS_THROW_IF_NOT_MSG(leaf.sq8_norm(i) == leaf.decoded_sq8_norm(i, sq8), "SQ8 norm disagrees with the codes");
            }
        }
    }
    // So do the partial norms, kept by every SQ8 leaf when partial_dims > 0.
    if (leaf_codec == BFCTLeafCodec::SQ8) {
        float expected[2];
        for (const BFCTNode& node : nodes) {
            const BFCTLeafStorage& leaf = node.leaf;
            if (leaf.empty()) continue;
            FAISS_THROW_IF_NOT_MSG(
                    leaf.partial_dims() == leaf_partial_dims() && (partial_dims == 0 || leaf.partial_ip() == is_ip()),
                    "Partial norms kept with other partial dims than the index");
            if (leaf.partial_norms() == nullptr || leaf.codes_data() == nullptr) continue;
            for (size_t i = 0; i < leaf.size(); ++i) {
                leaf.decoded_partial_norms(i, sq8, expected);
                FAISS_THROW_IF_NOT_MSG(
                        leaf.partial_norms()[2 * i] == expected[0] && leaf.partial_norms()[2 * i + 1] == expected[1],
                        "Partial norms disagree with the codes");
            }
        }
    }
}

void BFCTTree::check_tree_structure(std::vector<uint8_t>& reached) const {
    const size_t slots = nodes.size();
    const size_t words = bitmap_words();
    reached.assign(slots, 0);
    const size_t block = static_cast<size_t>(std::max(K, 1));

    FAISS_THROW_IF_NOT_FMT(
            node_links.size() == slots,
            "BFCT node_links has %zu entries but there are %zu node slots",
            node_links.size(),
            slots);
    FAISS_THROW_IF_NOT_FMT(
            centroid_arena.size() == slots * static_cast<size_t>(d),
            "BFCT centroid_arena has %zu floats, expected %zu",
            centroid_arena.size(),
            slots * static_cast<size_t>(d));
    FAISS_THROW_IF_NOT_FMT(
            bitmap_arena.size() == bitmap_count_for(slots) * words,
            "BFCT bitmap_arena has %zu words, expected %zu",
            bitmap_arena.size(),
            bitmap_count_for(slots) * words);
    FAISS_THROW_IF_NOT_FMT(
            summary_arena.size() == slots * summary_words(),
            "BFCT summary_arena has %zu words, expected %zu",
            summary_arena.size(),
            slots * summary_words());
    FAISS_THROW_IF_NOT_FMT(
            coarse_arena.size() == slots * coarse_words(),
            "BFCT coarse_arena has %zu words, expected %zu",
            coarse_arena.size(),
            slots * coarse_words());
    FAISS_THROW_IF_NOT_MSG(
            ip_nodes.size() == (is_ip() ? slots : 0) && ip_bonus_arena.size() == ip_nodes.size(),
            "BFCT inner-product arenas do not match the node slots");

    if (root_id == -1) {
        FAISS_THROW_IF_NOT_MSG(
                slots == 0, "BFCT index has no root but still holds node slots");
        return;
    }
    FAISS_THROW_IF_NOT_MSG(
            root_id >= 0 && static_cast<size_t>(root_id) < slots,
            "BFCT root_id is out of range");
    FAISS_THROW_IF_NOT_MSG(
            node_at(root_id).parent == -1,
            "BFCT root has a parent");
    // The root owns slot 0 and the child blocks follow it K slots apart
    // (allocate_root_slot / allocate_child_block): child_block_index() relies on it.
    FAISS_THROW_IF_NOT_MSG(root_id == 0, "BFCT root is not node slot 0");

    // Every slot must be claimed exactly once: by the root, by the K-wide
    // block of some internal node, or by the free list.
    enum : uint8_t { kUnclaimed = 0, kRoot = 1, kInUse = 2, kFree = 3 };
    std::vector<uint8_t> claim(slots, kUnclaimed);
    claim[static_cast<size_t>(root_id)] = kRoot;

    std::vector<idx_t> stack{root_id};
    reached[static_cast<size_t>(root_id)] = 1;
    while (!stack.empty()) {
        const idx_t node_id = stack.back();
        stack.pop_back();
        const BFCTNodeLinks links = links_at(node_id);
        if (links.child_count == 0) {
            continue;
        }
        FAISS_THROW_IF_NOT_FMT(
                static_cast<size_t>(links.child_count) <= block,
                "BFCT node %" PRId64 " has %u children but blocks hold %zu",
                static_cast<int64_t>(node_id),
                unsigned(links.child_count),
                block);
        const size_t first = static_cast<size_t>(links.first_child);
        FAISS_THROW_IF_NOT_FMT(
                first >= 1 && (first - 1) % block == 0,
                "BFCT node %" PRId64 " has a child block at %zu, off the block grid",
                static_cast<int64_t>(node_id),
                first);
        FAISS_THROW_IF_NOT_FMT(
                first + block <= slots,
                "BFCT node %" PRId64 " has a child block [%zu, %zu) past the arena end %zu",
                static_cast<int64_t>(node_id),
                first,
                first + block,
                slots);
        for (size_t i = 0; i < block; ++i) {
            FAISS_THROW_IF_NOT_FMT(
                    claim[first + i] == kUnclaimed,
                    "BFCT node slot %zu belongs to more than one block",
                    first + i);
            claim[first + i] = kInUse;
        }
        for (uint32_t child_idx = 0; child_idx < links.child_count; ++child_idx) {
            const idx_t child_id = static_cast<idx_t>(first) + static_cast<idx_t>(child_idx);
            FAISS_THROW_IF_NOT_FMT(
                    node_at(child_id).parent == node_id,
                    "BFCT node %" PRId64 " is a child of %" PRId64 " but its parent is %" PRId64,
                    static_cast<int64_t>(child_id),
                    static_cast<int64_t>(node_id),
                    static_cast<int64_t>(node_at(child_id).parent));
            FAISS_THROW_IF_NOT_FMT(
                    reached[static_cast<size_t>(child_id)] == 0,
                    "BFCT node %" PRId64 " is reachable twice",
                    static_cast<int64_t>(child_id));
            reached[static_cast<size_t>(child_id)] = 1;
            stack.push_back(child_id);
        }
    }

    for (idx_t first_child : free_child_blocks) {
        FAISS_THROW_IF_NOT_FMT(
                first_child >= 1 && static_cast<size_t>(first_child) + block <= slots &&
                        (static_cast<size_t>(first_child) - 1) % block == 0,
                "BFCT free child block %" PRId64 " is out of range",
                static_cast<int64_t>(first_child));
        for (size_t i = 0; i < block; ++i) {
            const size_t slot = static_cast<size_t>(first_child) + i;
            FAISS_THROW_IF_NOT_FMT(
                    claim[slot] == kUnclaimed,
                    "BFCT node slot %zu is both free and in use",
                    slot);
            claim[slot] = kFree;
        }
    }
    for (size_t slot = 0; slot < slots; ++slot) {
        FAISS_THROW_IF_NOT_FMT(
                claim[slot] != kUnclaimed,
                "BFCT node slot %zu belongs to no block and to no free run",
                slot);
        // Slots outside the tree are cleared (clear_node_slot), so no child
        // range of theirs can point anywhere.
        FAISS_THROW_IF_NOT_FMT(
                reached[slot] != 0 || node_links[slot].child_count == 0,
                "BFCT node slot %zu is outside the tree but has children",
                slot);
    }

    // The leaf filter trusts tombstone_count() to skip the flags of a leaf
    // without tombstones.
    for (size_t slot = 0; slot < slots; ++slot) {
        if (reached[slot] == 0 || links_at(static_cast<idx_t>(slot)).child_count != 0) {
            continue;
        }
        const BFCTLeafStorage& leaf = nodes[slot].leaf;
        size_t tombstones = 0;
        for (size_t i = 0; i < leaf.size(); ++i) {
            tombstones += leaf.is_deleted(i) ? 1 : 0;
        }
        FAISS_THROW_IF_NOT_FMT(
                tombstones == leaf.tombstone_count(),
                "BFCT leaf %zu counts %zu tombstones but holds %zu",
                slot,
                leaf.tombstone_count(),
                tombstones);
    }

    for (size_t vid = 0; vid < vector_to_loc.size(); ++vid) {
        const BFCTVectorLocation loc = vector_to_loc[vid];
        if (loc.node_id < 0) {
            continue;
        }
        FAISS_THROW_IF_NOT_FMT(
                static_cast<size_t>(loc.node_id) < slots &&
                        reached[static_cast<size_t>(loc.node_id)] != 0 &&
                        links_at(loc.node_id).child_count == 0,
                "BFCT vector %zu points at node %" PRId64 ", which is not a reachable leaf",
                vid,
                static_cast<int64_t>(loc.node_id));
        const BFCTNode& leaf = node_at(loc.node_id);
        FAISS_THROW_IF_NOT_FMT(
                loc.entry_idx >= 0 && static_cast<size_t>(loc.entry_idx) < leaf.leaf.size(),
                "BFCT vector %zu has local index %d outside its leaf of size %zu",
                vid,
                loc.entry_idx,
                leaf.leaf.size());
        FAISS_THROW_IF_NOT_FMT(
                leaf.leaf.id(static_cast<size_t>(loc.entry_idx)) == static_cast<idx_t>(vid) &&
                        !leaf.leaf.is_deleted(static_cast<size_t>(loc.entry_idx)),
                "BFCT vector %zu does not occupy the slot its location points at",
                vid);
    }

}

void BFCTTree::check_bitmap_invariants(const std::vector<uint8_t>& reached) const {
    const size_t slots = nodes.size();
    const size_t words = bitmap_words();
    const bool no_leaf_bitmap = leaves_have_no_bitmap();
    // A leaf's bitmap, encoded from its live entries' values (for_each_leaf_entry_word,
    // i.e. bin_for_cell), independently of the bin columns it is checked
    // against.
    auto encode_leaf = [&](const BFCTLeafStorage& leaf, uint64_t* out) {
        const uint64_t* label_rows = gather_leaf_label_rows(leaf);
        for (size_t i = 0; i < leaf.size(); ++i) {
            if (!leaf.is_deleted(i)) {
                for_each_leaf_entry_word(
                        attribute_schema, leaf, i, [out](uint32_t word_idx, uint64_t bits) {
                            out[word_idx] |= bits;
                        }, label_rows);
            }
        }
    };

    // The bin columns of a leaf tested from its entries cache bin_for_value of
    // its live entries, and are dead for tombstones: a stale bin would prune (or
    // keep) the leaf by a value it no longer has.
    const size_t bin_columns = leaf_bin_columns();
    const size_t expected_label_words = static_cast<size_t>(attribute_schema.total_cat_words());
    const size_t expected_label_columns = static_cast<size_t>(attribute_schema.num_label_columns());
    std::vector<int> spec_of_slot(static_cast<size_t>(attribute_schema.num_numerical()));
    for (size_t attr_idx = 0; attr_idx < attribute_schema.size(); ++attr_idx) {
        const BFCTAttributeSpec& spec = attribute_schema.spec(static_cast<int>(attr_idx));
        if (spec.kind == BFCTAttrKind::Numerical) {
            spec_of_slot[static_cast<size_t>(spec.value_slot)] = static_cast<int>(attr_idx);
        }
    }
    for (size_t slot = 0; slot < slots; ++slot) {
        const BFCTLeafStorage& leaf = nodes[slot].leaf;
        if (leaf.empty()) {
            continue;
        }
        FAISS_THROW_IF_NOT_FMT(
                leaf.cat_words() == expected_label_words &&
                        leaf.label_columns() == expected_label_columns,
                "BFCT leaf %zu has %zu label words and %zu label columns, expected %zu and %zu",
                slot,
                leaf.cat_words(),
                leaf.label_columns(),
                expected_label_words,
                expected_label_columns);
        FAISS_THROW_IF_NOT_FMT(
                leaf.bin_columns() == bin_columns,
                "BFCT leaf %zu has %zu bin columns, expected %zu",
                slot,
                leaf.bin_columns(),
                bin_columns);
        for (size_t j = 0; j < bin_columns; ++j) {
            const uint32_t* bins = leaf.bin_column(j);
            const float* values = leaf.numeric_column(j);
            for (size_t i = 0; i < leaf.size(); ++i) {
                const uint32_t want = leaf.is_deleted(i)
                        ? kBFCTDeadBin
                        : static_cast<uint32_t>(
                                  attribute_schema.bin_for_cell(spec_of_slot[j], values[i]));
                FAISS_THROW_IF_NOT_FMT(
                        bins[i] == want,
                        "BFCT leaf %zu entry %zu has a bin column entry that differs from its value",
                        slot,
                        i);
            }
        }
    }

    // Every bitmap must equal what a full rebuild from the leaves would give,
    // since the dynamic updates maintain them word by word and a missing
    // bit silently prunes a matching subtree. Checking each node against its
    // own leaf entries or its children's stored bitmaps (or, for a leaf tested
    // from its entries, the child's entries) is equivalent by induction. Slots
    // outside the tree -- and, with leaf entries, bitmaps that no internal
    // node owns -- are all zero (allocate_child_block / release_child_block).
    std::vector<uint64_t> expected(words);
    std::vector<uint8_t> bitmap_owned(bitmap_count_for(slots), 0);
    for (size_t slot = 0; slot < slots; ++slot) {
        const idx_t node_id = static_cast<idx_t>(slot);
        const uint64_t* bitmap = bitmap_of(node_id);
        if (bitmap == nullptr) {
            continue; // a leaf tested from its entries: nothing stored
        }
        std::fill(expected.begin(), expected.end(), uint64_t(0));
        if (reached[slot] != 0) {
            const BFCTNodeLinks links = node_links[slot];
            if (links.child_count == 0) {
                encode_leaf(nodes[slot].leaf, expected.data());
            } else {
                for (uint32_t child_idx = 0; child_idx < links.child_count; ++child_idx) {
                    const idx_t child_id = static_cast<idx_t>(links.first_child + child_idx);
                    if (const uint64_t* child = bitmap_of(child_id)) {
                        for (size_t word_idx = 0; word_idx < words; ++word_idx) {
                            expected[word_idx] |= child[word_idx];
                        }
                    } else {
                        encode_leaf(node_at(child_id).leaf, expected.data());
                    }
                }
            }
            if (no_leaf_bitmap) {
                bitmap_owned[child_block_index(node_links[slot].first_child)] = 1;
            }
        }
        FAISS_THROW_IF_NOT_FMT(
                std::equal(expected.begin(), expected.end(), bitmap),
                "BFCT node %" PRId64 " has a bitmap that differs from its %s",
                static_cast<int64_t>(node_id),
                reached[slot] == 0 ? "empty slot (expected all zero)"
                        : node_links[slot].child_count == 0 ? "live leaf entries"
                                                          : "children's bitmaps");
    }
    for (size_t bitmap_idx = 0; no_leaf_bitmap && bitmap_idx < bitmap_owned.size(); ++bitmap_idx) {
        const uint64_t* bitmap = bitmap_arena.data() + bitmap_idx * words;
        FAISS_THROW_IF_NOT_FMT(
                bitmap_owned[bitmap_idx] != 0 || std::all_of(bitmap, bitmap + words,
                                                   [](uint64_t value) { return value == 0; }),
                "BFCT bitmap %zu belongs to no internal node but is not all zero",
                bitmap_idx);
    }

    // The summary is derived from the bitmap just verified, or from the
    // entries of a leaf that has none; a bucket bit missing from it would prune
    // as silently as a missing bitmap bit.
    const size_t sw = summary_words();
    if (sw == 0) {
        return;
    }
    // So are the coarse words (kLeafCoarseWords), from the same bitmap or
    // entries.
    const size_t cw = coarse_words();
    std::vector<uint64_t> expected_summary(sw);
    std::vector<uint64_t> expected_coarse(cw);
    for (size_t slot = 0; slot < slots; ++slot) {
        const idx_t node_id = static_cast<idx_t>(slot);
        const uint64_t* source = bitmap_of(node_id);
        if (source == nullptr) {
            std::fill(expected.begin(), expected.end(), uint64_t(0));
            if (reached[slot] != 0) {
                encode_leaf(nodes[slot].leaf, expected.data());
            }
            source = expected.data();
        }
        attribute_schema.summarize(source, expected_summary.data());
        if (cw > 0) {
            attribute_schema.coarsen(source, expected_coarse.data());
            FAISS_THROW_IF_NOT_FMT(
                    std::equal(expected_coarse.begin(), expected_coarse.end(), coarse_of(node_id)),
                    "BFCT node %" PRId64 " has coarse words that differ from its %s",
                    static_cast<int64_t>(node_id),
                    bitmap_of(node_id) != nullptr ? "bitmap" : "leaf entries");
        }
        FAISS_THROW_IF_NOT_FMT(
                std::equal(expected_summary.begin(), expected_summary.end(), summary_of(node_id)),
                "BFCT node %" PRId64 " has a bitmap summary that differs from its %s",
                static_cast<int64_t>(node_id),
                bitmap_of(node_id) != nullptr ? "bitmap" : "leaf entries");
    }
}

} // namespace faiss
