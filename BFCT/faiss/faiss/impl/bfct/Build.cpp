/*
 * Copyright (c) 2026 The BFCT Authors.
 *
 * This source code is licensed under the MIT license found in the
 * LICENSE file in the root directory of this source tree.
 */

#include <faiss/impl/bfct/Tree.h>

#include <algorithm>
#include <cmath>
#include <exception>

#include <faiss/Clustering.h>
#include <faiss/IndexFlat.h>
#include <faiss/impl/FaissAssert.h>
#include <faiss/impl/bfct/TreeHelpers-inl.h>
#include <faiss/utils/distances.h>
#include <faiss/utils/simd_impl/bfct_dispatch.h>

namespace faiss {

using namespace bfct_internal;

// ---------------------------------------------------------------------------
// Static build
// ---------------------------------------------------------------------------

void BFCTTree::build(
        idx_t n,
        const float* x,
        const float* num_attrs,
        const uint64_t* cat_masks) {
    FAISS_THROW_IF_NOT_MSG(n >= 0, "build requires n >= 0");
    // Before reset(): a bad K, max_leaf_size or d leaves the index untouched.
    check_tree_shape(/*require_dim=*/true);
    // The SQ8 parameters are trained here once and stay fixed, so an empty
    // build would leave every later code at 0 (all approximate distances
    // equal) and silently break the search. Require training vectors.
    FAISS_THROW_IF_NOT_MSG(
            leaf_codec != BFCTLeafCodec::SQ8 || n > 0,
            "SQ8 leaf codec requires a non-empty build (its parameters are trained from the build vectors)");
    check_attribute_inputs(num_attrs, cat_masks, "build");
    FAISS_THROW_IF_NOT_MSG(n == 0 || x != nullptr, "build requires non-null vectors");
    // Validate every attribute entry up front so that an invalid input leaves
    // the index untouched instead of half-built.
    const size_t num_numeric = static_cast<size_t>(attribute_schema.num_numerical());
    const size_t label_words = static_cast<size_t>(attribute_schema.total_cat_words());
    for (idx_t i = 0; i < n; ++i) {
        attribute_schema.validate_attributes(
                entry_ptr(num_attrs, static_cast<size_t>(i), num_numeric),
                entry_ptr(cat_masks, static_cast<size_t>(i), label_words));
    }

    // Checked here too: an entry without a finite norm leaves the index untouched.
    std::vector<float> ip_norms;
    if (is_ip() && n > 0) ip_norms = ip_vector_norms(n, x, d);
    // So does an L2 entry whose distances could overflow (check_l2_vectors): the L2
    // k-means would check only the coordinates of the entries it trains on
    // (kmeans_training_rows), after reset(), and not their distances.
    if (!is_ip() && n > 0) check_l2_vectors(n, x, d);

    BFCTSQ8Parameters trained;
    if (leaf_codec == BFCTLeafCodec::SQ8) trained.train(static_cast<size_t>(n), x, d);
    // The edges of the quantile bins are learned here as well, before reset():
    // a failure (an empty build) leaves the index untouched, and the leaves are
    // filled with bin columns encoded by the new edges. Explicit edges are kept.
    BFCTAttributeSchema binned_schema = attribute_schema;
    binned_schema.train_bins(static_cast<size_t>(n), num_attrs);
    reset();
    sq8 = std::move(trained);
    attribute_schema = std::move(binned_schema);
    refresh_split_thresholds();
    if (n == 0) {
        // No tree: the label bins get the table of an empty build.
        attribute_schema.train_label_bins(0, cat_masks, {});
        return;
    }

    ntotal = n;
    next_external_id = n;
    reserve_id_headroom(static_cast<size_t>(n)); // empty after reset(): no copy
    vector_to_loc.assign(static_cast<size_t>(n), BFCTVectorLocation());
    has_leaf_coordinates = true;

    // Cluster without the bitmap and summary arenas (see
    // defer_bitmap_arenas); the guard also restores the flag when clustering
    // throws, since the index is then left for reset() / the next build.
    struct DeferBitmaps {
        bool& flag;
        explicit DeferBitmaps(bool& f) : flag(f) { flag = true; }
        ~DeferBitmaps() { flag = false; }
    };
    {
        const DeferBitmaps defer(defer_bitmap_arenas);
        root_id = allocate_root_slot();

        std::vector<idx_t> all_vectors(n);
        for (idx_t i = 0; i < n; ++i) {
            all_vectors[i] = i;
        }

        std::vector<PendingLeaf> leaves;
        if (is_ip()) {
            const IPInputs entries{x, num_attrs, cat_masks, ip_norms.data(), nullptr};
            cluster_node_ip(root_id, std::move(all_vectors), entries, 0, false, false, leaves);
        } else {
            cluster_node(root_id, std::move(all_vectors), x, num_attrs, cat_masks, leaves);
        }
        fill_pending_leaves(leaves, x, num_attrs, cat_masks, nullptr);
    }
    // The final node count is known only now. The bitmap and summary arenas
    // are still empty, so reserving their headroom copies nothing; the
    // smaller arenas are copied once when the build's geometric growth left
    // less room than the headroom.
    reserve_node_headroom(nodes.size());
    bitmap_arena.assign(bitmap_count_for(nodes.size()) * bitmap_words(), 0);
    summary_arena.assign(nodes.size() * summary_words(), 0);
    coarse_arena.assign(nodes.size() * coarse_words(), 0);
    // The node statistics do not read the bitmaps, so they come first: the
    // label bins are learned from the clustered tree (its node sizes) and only
    // then encode the bitmaps. Clustering and the leaves read no label bin.
    compute_node_statistics_bottom_up(root_id);
    // Only DP label bins read the tree (quantile edges were learned above,
    // and Explicit tables are kept), so other schemas skip the node walk.
    if (attribute_schema.has_dp_label_bins()) {
        std::vector<int64_t> node_sizes;
        for (const idx_t node_id : label_model_nodes()) {
            node_sizes.push_back(nodes[static_cast<size_t>(node_id)].total_vectors);
        }
        attribute_schema.train_label_bins(static_cast<size_t>(n), cat_masks, node_sizes);
    }
    build_bitmaps_bottom_up(root_id);
    if (is_ip()) {
        estimate_ip_spreads();
    }
}

void BFCTTree::fill_pending_leaves(
        std::vector<PendingLeaf>& leaves,
        const float* x,
        const float* num_attrs,
        const uint64_t* cat_masks,
        const idx_t* vector_ids) {
    // Every child block is claimed by now, so the arenas stay where they are, and each
    // leaf writes only its own storage and the locations of its own entries. The
    // leaves are the same whatever the order they are filled in.
    std::exception_ptr error;
#pragma omp parallel for schedule(dynamic) if (leaves.size() > 1)
    for (idx_t i = 0; i < static_cast<idx_t>(leaves.size()); ++i) {
        try {
            const PendingLeaf& leaf = leaves[static_cast<size_t>(i)];
            fill_leaf_from_inputs(leaf.node_id, leaf.entries, x, num_attrs, cat_masks, vector_ids);
        } catch (...) {
#pragma omp critical(bfct_fill_pending_leaves)
            if (!error) error = std::current_exception();
        }
    }
    leaves.clear();
    if (error) std::rethrow_exception(error);
}

void BFCTTree::fill_leaf_from_inputs(
        idx_t node_id,
        const std::vector<idx_t>& entries,
        const float* x,
        const float* num_attrs,
        const uint64_t* cat_masks,
        const idx_t* vector_ids) {
    // A node with no children is a leaf; node_links[node_id] stays zeroed.
    BFCTNode& node = node_at(node_id);
    const size_t count = entries.size();
    const size_t num_numeric = static_cast<size_t>(attribute_schema.num_numerical());
    const size_t label_words = static_cast<size_t>(attribute_schema.total_cat_words());
    reset_leaf_storage(node.leaf, count, static_cast<size_t>(d));
    std::vector<uint32_t> bins(num_numeric);
    for (size_t i = 0; i < count; ++i) {
        const size_t entry = static_cast<size_t>(entries[i]);
        const idx_t id = vector_ids != nullptr ? vector_ids[entry] : entries[i];
        const float* num_values = entry_ptr(num_attrs, entry, num_numeric);
        node.leaf.set_entry(
                i,
                &x[entry * d],
                num_values,
                entry_ptr(cat_masks, entry, label_words),
                id,
                input_bins(num_values, bins.data()), leaf_codec == BFCTLeafCodec::SQ8 ? &sq8 : nullptr);
        location_at(id) = {node_id, static_cast<int>(i)};
    }
    node.leaf.finish_labels(); // the inverted lists of the filled leaf
}

namespace {

// The nearest of `k` centroids to each of n entries, entry i at row_of(i, scratch)
// (assign_to_best_centroid).
template <typename RowOf>
void l2_assign_entries(
        const float* centroids,
        idx_t k,
        size_t dim,
        idx_t n,
        RowOf&& row_of,
        float* distances,
        idx_t* labels,
        idx_t parallel_min = 256) {
    const detail::BFCTKernels kernels = detail::bfct_select_kernels();
    assign_to_best_centroid<true>(
            centroids, k, dim, n, [&](const float* entry, const float* centroid) { return kernels.L2sqr(entry, centroid, dim); },
            row_of, distances, labels, parallel_min);
}

// The assignment step of the L2 k-means, like BFCTIPAssignIndex for the inner
// product. IndexFlatL2 takes the BLAS path (|x|^2 + |c|^2 - 2 x.c by sgemm) for
// all but the smallest inputs, and that runs on one thread where OpenBLAS is
// limited to one; only the choice of the best centroid uses OpenMP.
// Here each entry computes its K distances directly with the BFCT kernel, so the
// whole step scales with the threads and the result does not depend on them.
struct BFCTL2AssignIndex : IndexFlatL2 {
    explicit BFCTL2AssignIndex(int dim) : IndexFlatL2(dim) {}

    void search(
            idx_t n,
            const float* x,
            idx_t k,
            float* distances,
            idx_t* labels,
            const SearchParameters* params = nullptr) const override {
        FAISS_THROW_IF_NOT_MSG(k == 1 && params == nullptr, "BFCTL2AssignIndex only assigns entries");
        const size_t dim = static_cast<size_t>(d);
        l2_assign_entries(get_xb(), ntotal, dim, n, [&](idx_t i, float*) { return x + static_cast<size_t>(i) * dim; },
                          distances, labels);
    }
};

} // namespace

void BFCTTree::l2_kmeans_labels(size_t entry_count, const float* x, const idx_t* rows, idx_t* labels) const {
    Clustering clustering(d, K);
    clustering.niter = kmeans_niter;
    const size_t dim = static_cast<size_t>(d);
    auto row_of = [&](size_t i) {
        return x + static_cast<size_t>(rows != nullptr ? rows[i] : static_cast<idx_t>(i)) * dim;
    };
    auto assign = [&](const float* centroids, idx_t k, idx_t n, auto&& entry_of, float* distances, idx_t* out,
                      idx_t parallel_min) {
        l2_assign_entries(centroids, k, dim, n, entry_of, distances, out, parallel_min);
    };
    // Only the entries of the training sample are copied (kmeans_training_rows).
    std::vector<float> centroids;
    {
        const std::vector<float> train_x = kmeans_training_sample(
                clustering, entry_count, dim, [&](size_t r, float* out) { std::copy_n(row_of(r), dim, out); });
        centroids = train_node_centroids<BFCTL2AssignIndex>(clustering, kmeans_algo, train_x, dim, assign);
    }
    std::vector<float> dists(entry_count);
    l2_assign_entries(centroids.data(), static_cast<idx_t>(centroids.size() / dim), dim,
                      static_cast<idx_t>(entry_count), [&](idx_t i, float*) { return row_of(static_cast<size_t>(i)); },
                      dists.data(), labels);
}

idx_t BFCTTree::claim_child_block(idx_t node_id, size_t child_count) {
    // The whole block is reserved before anything recurses: that keeps the
    // siblings contiguous in the arenas. It may reallocate them, so nothing may
    // hold a pointer into them across this call.
    const idx_t first_child = allocate_child_block();
    BFCTNodeLinks& links = links_at(node_id);
    links.first_child = static_cast<uint32_t>(first_child);
    links.child_count = static_cast<uint32_t>(child_count);
    return first_child;
}

void BFCTTree::cluster_node(
        idx_t node_id,
        std::vector<idx_t> parent_vectors,
        const float* x,
        const float* num_attrs,
        const uint64_t* cat_masks,
        std::vector<PendingLeaf>& leaves) {
    const size_t entry_count = parent_vectors.size();
    // The last use of parent_vectors on each path that makes a leaf.
    auto make_leaf = [&]() {
        leaves.push_back({node_id, std::move(parent_vectors)});
    };
    // Small enough, or too few entries to run k-means.
    if (entry_count <= static_cast<size_t>(max_leaf_size) || entry_count < static_cast<size_t>(K)) {
        make_leaf();
        return;
    }

    // The k-means reads the entries in place and copies only its training sample;
    // the labels go out of scope before the recursion.
    std::vector<std::vector<idx_t>> groups;
    {
        std::vector<idx_t> labels(entry_count);
        l2_kmeans_labels(entry_count, x, parent_vectors.data(), labels.data());
        groups = group_by_label(
                labels.data(), entry_count, K, [&](size_t i) { return parent_vectors[i]; });
    }

    // A clustering that keeps every entry together would recurse forever.
    const size_t used_children = count_nonempty_groups(groups);
    if (used_children < 2) {
        make_leaf();
        return;
    }

    // The groups hold every entry now; free this node's list before the recursion.
    std::vector<idx_t>().swap(parent_vectors);
    idx_t child_id = claim_child_block(node_id, used_children);
    for (std::vector<idx_t>& group : groups) {
        if (group.empty()) {
            continue;
        }
        node_at(child_id).parent = node_id;
        cluster_node(child_id, std::move(group), x, num_attrs, cat_masks, leaves); // the child's subtree holds them now
        ++child_id;
    }
}

void BFCTTree::visit_bottom_up(idx_t node_id, const std::function<void(idx_t)>& visit) {
    // The subtree in post-order (every node after its children), split into
    // its leaves and its internal nodes.
    std::vector<idx_t> leaves;
    std::vector<idx_t> internal;
    std::vector<std::pair<idx_t, bool>> stack{{node_id, false}};
    while (!stack.empty()) {
        const auto [id, expanded] = stack.back();
        stack.pop_back();
        const BFCTNodeLinks links = links_at(id);
        if (links.child_count == 0) {
            leaves.push_back(id);
            continue;
        }
        if (expanded) {
            internal.push_back(id);
            continue;
        }
        stack.push_back({id, true});
        for (uint32_t child_idx = links.child_count; child_idx-- > 0;) {
            stack.push_back({static_cast<idx_t>(links.first_child) + static_cast<idx_t>(child_idx), false});
        }
    }
    // A leaf reads and writes only its own records, so the leaves go in
    // parallel; each is computed as it would be alone, so the result does not
    // depend on the thread count. An exception must not leave the OpenMP
    // region: the first one is rethrown after it.
    std::exception_ptr error;
#pragma omp parallel for schedule(dynamic, 16) if (leaves.size() > 64)
    for (size_t i = 0; i < leaves.size(); ++i) {
        try {
            visit(leaves[i]);
        } catch (...) {
#pragma omp critical(bfct_visit_bottom_up)
            if (!error) error = std::current_exception();
        }
    }
    if (error) std::rethrow_exception(error);
    // The internal nodes fold their children's values, in post-order.
    for (const idx_t id : internal) {
        visit(id);
    }
}

void BFCTTree::build_bitmaps_bottom_up(idx_t node_id) {
    visit_bottom_up(node_id, [this](idx_t id) { recompute_node_bitmap(id); });
}

void BFCTTree::recompute_node_statistics(idx_t node_id) {
    BFCTNode& node = node_at(node_id);
    const BFCTNodeLinks links = links_at(node_id);
    const idx_t first_child = static_cast<idx_t>(links.first_child);
    std::vector<double> sum(static_cast<size_t>(d), 0.0);
    int64_t count = 0;

    if (links.child_count == 0) {
        for (size_t i = 0; i < node.leaf.size(); ++i) {
            if (node.leaf.is_deleted(i)) {
                continue;
            }
            const float* v = node.leaf.coords(i);
            for (int j = 0; j < d; ++j) {
                sum[j] += static_cast<double>(v[j]);
            }
            ++count;
        }
    } else {
        for (uint32_t child_idx = 0; child_idx < links.child_count; ++child_idx) {
            const idx_t child_id = first_child + static_cast<idx_t>(child_idx);
            const BFCTNode& child = node_at(child_id);
            if (child.total_vectors <= 0) {
                continue;
            }
            const float* child_centroid = centroid_of(child_id);
            count += child.total_vectors;
            for (int j = 0; j < d; ++j) {
                sum[j] += static_cast<double>(child_centroid[j]) *
                        static_cast<double>(child.total_vectors);
            }
        }
    }

    float* centroid = centroid_of(node_id);
    node.total_vectors = count;
    std::fill_n(centroid, static_cast<size_t>(d), 0.0f);
    node.sum_sq_dev = 0.0;
    if (count <= 0) {
        refresh_node_mean_sq_radius(node_id);
        return;
    }
    for (int j = 0; j < d; ++j) {
        centroid[j] = static_cast<float>(sum[j] / static_cast<double>(count));
    }
    if (!maintains_cluster_radii()) {
        refresh_node_mean_sq_radius(node_id);
        return;
    }

    double m2 = 0.0;
    if (links.child_count == 0) {
        for (size_t i = 0; i < node.leaf.size(); ++i) {
            if (node.leaf.is_deleted(i)) {
                continue;
            }
            const float* v = node.leaf.coords(i);
            m2 += static_cast<double>(fvec_L2sqr(centroid, v, d));
        }
    } else {
        // Parallel axis theorem: aggregate child dispersions around this centroid.
        for (uint32_t child_idx = 0; child_idx < links.child_count; ++child_idx) {
            const idx_t child_id = first_child + static_cast<idx_t>(child_idx);
            const BFCTNode& child = node_at(child_id);
            if (child.total_vectors <= 0) {
                continue;
            }
            const float centroid_dist_sq =
                    fvec_L2sqr(centroid, centroid_of(child_id), d);
            m2 += child.sum_sq_dev +
                    static_cast<double>(child.total_vectors) * centroid_dist_sq;
        }
    }
    node.sum_sq_dev = m2;
    refresh_node_mean_sq_radius(node_id);
}

std::vector<idx_t> BFCTTree::label_model_nodes() const {
    std::vector<idx_t> out;
    if (root_id < 0 || nodes.empty()) return out;
    if (links_at(root_id).child_count == 0) return {root_id};
    std::vector<idx_t> stack{root_id};
    while (!stack.empty()) {
        const idx_t node_id = stack.back();
        stack.pop_back();
        if (node_id != root_id) out.push_back(node_id);
        const BFCTNodeLinks links = links_at(node_id);
        for (uint32_t child_idx = links.child_count; child_idx-- > 0;) {
            stack.push_back(static_cast<idx_t>(links.first_child) + static_cast<idx_t>(child_idx));
        }
    }
    return out;
}

void BFCTTree::compute_node_statistics_bottom_up(idx_t node_id) {
    visit_bottom_up(node_id, [this](idx_t id) { recompute_node_statistics(id); });
}

} // namespace faiss
