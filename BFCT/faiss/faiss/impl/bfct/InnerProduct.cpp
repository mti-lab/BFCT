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
#include <limits>

#include <faiss/Clustering.h>
#include <faiss/IndexFlat.h>
#include <faiss/impl/FaissAssert.h>
#include <faiss/impl/bfct/TreeHelpers-inl.h>
#include <faiss/utils/distances.h>
#include <faiss/utils/random.h>
#include <faiss/utils/simd_impl/bfct_dispatch.h>

namespace faiss {

using namespace bfct_internal;

// ---------------------------------------------------------------------------
// Inner-product metric: tree, sigma_u and repair
// ---------------------------------------------------------------------------

namespace {

// The centroid of the largest inner product, of `k`, for each of n entries:
// entry i at row_of(i, scratch), where scratch holds dim floats of the thread
// (assign_to_best_centroid).
template <typename RowOf>
void ip_assign_entries(
        const float* centroids,
        idx_t k,
        size_t dim,
        idx_t n,
        RowOf&& row_of,
        float* distances,
        idx_t* labels,
        idx_t parallel_min = 256) {
    const detail::BFCTKernels kernels = detail::bfct_select_kernels();
    assign_to_best_centroid<false>(
            centroids, k, dim, n,
            [&](const float* entry, const float* centroid) { return kernels.inner_product(entry, centroid, dim); }, row_of,
            distances, labels, parallel_min);
}

// The assignment step of the spherical k-means. IndexFlatIP computes the inner
// products with BLAS (sgemm), which runs on one thread where OpenBLAS is
// limited to one, and only picks the best centroids with OpenMP. Here each
// entry is computed on its own with OpenMP, so the whole step scales with the
// threads and the result does not depend on them. The L2 k-means does the same
// with BFCTL2AssignIndex (Build.cpp).
struct BFCTIPAssignIndex : IndexFlatIP {
    explicit BFCTIPAssignIndex(int dim) : IndexFlatIP(dim) {}

    void search(
            idx_t n,
            const float* x,
            idx_t k,
            float* distances,
            idx_t* labels,
            const SearchParameters* params = nullptr) const override {
        FAISS_THROW_IF_NOT_MSG(k == 1 && params == nullptr, "BFCTIPAssignIndex only assigns entries");
        const size_t dim = static_cast<size_t>(d);
        ip_assign_entries(get_xb(), ntotal, dim, n,
                          [&](idx_t i, float*) { return x + static_cast<size_t>(i) * dim; }, distances, labels);
    }
};

} // namespace

void BFCTTree::ip_kmeans_labels(
        size_t entry_count,
        const float* x,
        const idx_t* rows,
        const float* norms,
        idx_t* labels) const {
    if constexpr (detail::kBFCTIPTree == detail::kBFCTIPTreeL2) {
        // The L2 tree of BFCT_IP_TREE (Thresholds.h): the L2 k-means of the raw entries.
        l2_kmeans_labels(entry_count, x, rows, labels);
        return;
    }
    Clustering clus(d, K);
    clus.niter = kmeans_niter;
    clus.spherical = true;
    const size_t dim = static_cast<size_t>(d);
    auto unit_of = [&](size_t i, float* unit) {
        const size_t row = static_cast<size_t>(rows != nullptr ? rows[i] : static_cast<idx_t>(i));
        ip_unit_vector(x + row * dim, norms[row], d, unit);
        return static_cast<const float*>(unit);
    };
    auto assign = [&](const float* centroids, idx_t k, idx_t n, auto&& entry_of, float* best, idx_t* out,
                      idx_t parallel_min) {
        ip_assign_entries(centroids, k, dim, n, entry_of, best, out, parallel_min);
    };
    // Only the unit vectors of the training sample are stored (kmeans_training_rows).
    std::vector<float> centroids;
    {
        const std::vector<float> train_unit =
                kmeans_training_sample(clus, entry_count, dim, [&](size_t r, float* out) { unit_of(r, out); });
        centroids = train_node_centroids<BFCTIPAssignIndex>(clus, kmeans_algo, train_unit, dim, assign);
    }
    std::vector<float> scores(entry_count);
    ip_assign_entries(centroids.data(), static_cast<idx_t>(centroids.size() / dim), dim,
                      static_cast<idx_t>(entry_count),
                      [&](idx_t i, float* scratch) { return unit_of(static_cast<size_t>(i), scratch); },
                      scores.data(), labels);
}

void BFCTTree::cluster_node_ip(
        idx_t node_id,
        std::vector<idx_t> entries,
        const IPInputs& in,
        int depth,
        bool capped,
        bool rebuild,
        std::vector<PendingLeaf>& leaves) {
    IPNormRange range;
    for (idx_t entry : entries) {
        range.add(ip_log_norm(in.norms[entry]));
    }
    if (capped) {
        ip_node_at(node_id).log_norm_ceiling = range.ceiling();
    }
    // The last use of entries on each path that makes a leaf.
    auto make_leaf = [&]() {
        leaves.push_back({node_id, std::move(entries)});
    };
    if (entries.size() <= static_cast<size_t>(max_leaf_size) || entries.size() < static_cast<size_t>(K)) {
        make_leaf();
        return;
    }

    const bool norm_split = range.splits_by_norm(depth, rebuild);
    std::vector<std::vector<idx_t>> groups(K);
    if (norm_split) {
        for (idx_t entry : entries) {
            groups[ip_norm_step(range.hi, ip_log_norm(in.norms[entry]), K)].push_back(entry);
        }
    } else {
        // The k-means makes the unit vectors of the entries as it needs them.
        const size_t entry_count = entries.size();
        std::vector<idx_t> labels(entry_count);
        ip_kmeans_labels(entry_count, in.x, entries.data(), in.norms, labels.data());
        groups = group_by_label(labels.data(), entry_count, K, [&](size_t i) { return entries[i]; });
    }
    const size_t used_children = count_nonempty_groups(groups);
    if (used_children < 2) {
        make_leaf(); // degenerate clustering
        return;
    }

    // The groups hold every entry now; free this node's list before the recursion.
    std::vector<idx_t>().swap(entries);
    const idx_t first_child = claim_child_block(node_id, used_children);
    if (norm_split) {
        BFCTIPNode& ip = ip_node_at(node_id);
        ip.norm_split = 1;
        ip.log_norm_max = static_cast<float>(range.hi);
        ip.log_norm_ceiling = HUGE_VALF; // its top step has the ceiling now
    }
    idx_t child_id = first_child;
    for (int i = 0; i < K; ++i) {
        if (groups[static_cast<size_t>(i)].empty()) {
            continue;
        }
        node_at(child_id).parent = node_id;
        BFCTIPNode& child = ip_node_at(child_id);
        child.sigma_sq_ratio = ip_node_at(node_id).sigma_sq_ratio; // a rebuilt capped keeps its own
        child.step = norm_split ? i : 0;
        // The capped_subtrees: the top step of a norm split, and the depth-1 nodes (a
        // rebuild has no depth: only its node and its top steps are capped_subtrees).
        const bool child_capped = norm_split ? i == 0 : (!rebuild && depth == 0);
        // The child's subtree holds the group's entries now.
        cluster_node_ip(
                child_id, std::move(groups[static_cast<size_t>(i)]), in, depth + 1, child_capped, rebuild, leaves);
        ++child_id;
    }
}

BFCTTree::IPLeafSplit BFCTTree::ip_label_leaf_split(
        idx_t leaf_id,
        size_t entry_count,
        const float* x,
        idx_t* labels) const {
    // The same rule per depth as the build (TreeHelpers-inl.h).
    IPLeafSplit plan;
    for (idx_t ancestor = node_at(leaf_id).parent; ancestor != -1;
         ancestor = node_at(ancestor).parent) {
        ++plan.depth;
    }
    const std::vector<float> norms = ip_vector_norms(static_cast<idx_t>(entry_count), x, d);
    plan.ln_norms.resize(entry_count);
    IPNormRange range;
    for (size_t i = 0; i < entry_count; ++i) {
        plan.ln_norms[i] = ip_log_norm(norms[i]);
        range.add(plan.ln_norms[i]);
    }
    plan.log_norm_max = range.hi;
    plan.norm_split = range.splits_by_norm(plan.depth, false);
    if (plan.norm_split) {
        for (size_t i = 0; i < entry_count; ++i) {
            labels[i] = ip_norm_step(plan.log_norm_max, plan.ln_norms[i], K);
        }
    } else {
        ip_kmeans_labels(entry_count, x, nullptr, norms.data(), labels);
    }
    return plan;
}

void BFCTTree::ip_init_split_child(
        idx_t child_id,
        idx_t leaf_id,
        const IPLeafSplit& plan,
        int step,
        const std::vector<size_t>& entries) {
    BFCTIPNode& ip = ip_node_at(child_id);
    ip.sigma_sq_ratio = ip_node_at(leaf_id).sigma_sq_ratio; // inherited
    ip.step = plan.norm_split ? step : 0;
    if (plan.norm_split ? step == 0 : plan.depth == 0) {
        IPNormRange range;
        for (size_t entry : entries) {
            range.add(plan.ln_norms[entry]);
        }
        ip.log_norm_ceiling = range.ceiling();
    }
}

void BFCTTree::ip_finish_norm_split(idx_t leaf_id, const IPLeafSplit& plan) {
    BFCTIPNode& ip = ip_node_at(leaf_id);
    ip.norm_split = 1;
    ip.log_norm_max = static_cast<float>(plan.log_norm_max);
    // Its top step has the ceiling now, and holds every entry below it.
    ip.log_norm_ceiling = HUGE_VALF;
    ip.entries_over_ceiling = 0;
}

bool BFCTTree::ip_note_entry_over_ceiling(idx_t over_node) {
    // The entry lies above the ceiling of a capped subtree. The
    // rebuild holds the entry too and splits as far as needed.
    const int64_t subtree_entries = node_at(over_node).total_vectors;
    const uint32_t entries_over_ceiling = ++ip_node_at(over_node).entries_over_ceiling;
    if (!ip_repair_due(
                entries_over_ceiling,
                ip_update_policy.ceiling_rebuild_min_entries,
                ip_update_policy.ceiling_rebuild_divisor,
                subtree_entries,
                max_leaf_size)) {
        return false;
    }
    rebuild_ip_capped_subtree(over_node);
    return true;
}

void BFCTTree::ip_finish_merge(idx_t parent_id, size_t live_entries, float top_step_ceiling) {
    // A leaf again; sigma_sq_ratio stays. A node that had the capped subtree on this path (itself or,
    // split by norm, its top step, which goes away here) is a capped subtree now, with the
    // ceiling of the entries it holds, so none of them is above it. Without entries
    // there is nothing to set it from, and it stays as it was.
    BFCTIPNode& ip = ip_node_at(parent_id);
    if (ip.norm_split != 0 || std::isfinite(ip.log_norm_ceiling)) {
        if (live_entries > 0) {
            const BFCTLeafStorage& leaf = node_at(parent_id).leaf;
            IPNormRange range;
            for (size_t r = 0; r < leaf.size(); ++r) {
                range.add(ip_log_norm(std::sqrt(fvec_norm_L2sqr(leaf.coords(r), static_cast<size_t>(d)))));
            }
            ip.log_norm_ceiling = range.ceiling();
        } else if (ip.norm_split != 0) {
            ip.log_norm_ceiling = top_step_ceiling;
        }
        ip.entries_over_ceiling = 0;
    }
    ip.norm_split = 0;
}

void BFCTTree::refresh_ip_node(idx_t node_id) {
    const size_t slot = static_cast<size_t>(node_id);
    BFCTIPNode& ip = ip_nodes[slot];
    ip.centroid_norm = std::sqrt(fvec_norm_L2sqr(centroid_of(node_id), static_cast<size_t>(d)));
    const double n = std::max<double>(static_cast<double>(nodes[slot].total_vectors), 2.0);
    ip_bonus_arena[slot] = static_cast<float>(std::sqrt(
            static_cast<double>(ip.sigma_sq_ratio) * static_cast<double>(node_links[slot].mean_sq_radius) * 2.0 * std::log(n)));
}

void BFCTTree::refresh_ip_sigma() {
    FAISS_THROW_IF_NOT_MSG(is_ip(), "refresh_ip_sigma needs the inner-product metric");
    FAISS_THROW_IF_NOT_MSG(
            has_leaf_coordinates, "BFCT index has no base vectors attached; call attach_base_vectors() first");
    estimate_ip_spreads();
}

/* sigma_u^2 = tr(Sigma_u C) = mean_{x in u}[x^T C x] - c^T C c, where Sigma_u is
 * the covariance of the entries of u and C the second moment of m sampled unit entries
 * Only the quadratic form x^T C x depends on C, so its
 * two ways give the same value and the cheaper one is taken: with m >= d through
 * C itself, O((m + N) d^2), else directly as the mean of (x.u_s)^2 over the
 * sample, O(N m d). The whole estimate is deterministic for a given index. */
void BFCTTree::estimate_ip_spreads() {
    if (root_id == -1 || ntotal == 0) {
        return;
    }
    const size_t dim = static_cast<size_t>(d);
    const detail::BFCTKernels kernels = detail::bfct_select_kernels();

    // The sample: a partial shuffle of the live IDs, read in ascending order.
    std::vector<idx_t> live;
    live.reserve(static_cast<size_t>(ntotal));
    for (size_t id = 0; id < vector_to_loc.size(); ++id) {
        if (vector_to_loc[id].node_id >= 0) {
            live.push_back(static_cast<idx_t>(id));
        }
    }
    const size_t total = live.size();
    const size_t entry_count = std::min(
            total,
            std::max<size_t>(
                    kBFCTIPSigmaMinSample,
                    static_cast<size_t>(std::ceil(static_cast<double>(ip_sigma_sample_ratio) * static_cast<double>(total)))));
    RandomGenerator rng(kBFCTIPSigmaSeed);
    for (size_t i = 0; i < entry_count; ++i) {
        const size_t j = i + static_cast<size_t>(rng.rand_int64()) % (total - i);
        std::swap(live[i], live[j]);
    }
    live.resize(entry_count);
    std::sort(live.begin(), live.end());

    // Unit entries of the sample.
    std::vector<float> unit(entry_count * dim);
#pragma omp parallel for if (entry_count > 1024)
    for (idx_t i = 0; i < static_cast<idx_t>(entry_count); ++i) {
        const BFCTVectorLocation loc = vector_to_loc[static_cast<size_t>(live[i])];
        const float* src = node_at(loc.node_id).leaf.coords(static_cast<size_t>(loc.entry_idx));
        ip_unit_vector(src, std::sqrt(kernels.inner_product(src, src, dim)), d, unit.data() + static_cast<size_t>(i) * dim);
    }

    // C (upper triangle, row-major), summed per block of entries in float32 and
    // over the blocks in float64, in block order: the rounding does not depend
    // on the number of threads.
    const bool use_c = entry_count >= dim;
    std::vector<float> c_matrix;
    if (use_c) {
        constexpr size_t kBlockRows = 1024;
        std::vector<double> sum(dim * dim, 0.0);
        const idx_t blocks = static_cast<idx_t>((entry_count + kBlockRows - 1) / kBlockRows);
#pragma omp parallel
        {
            std::vector<float> block(dim * dim);
#pragma omp for ordered schedule(static, 1)
            for (idx_t b = 0; b < blocks; ++b) {
                std::fill(block.begin(), block.end(), 0.0f);
                const size_t first = static_cast<size_t>(b) * kBlockRows;
                const size_t last = std::min(entry_count, first + kBlockRows);
                for (size_t r = first; r < last; ++r) {
                    const float* u = unit.data() + r * dim;
                    for (size_t j = 0; j < dim; ++j) {
                        fvec_madd(dim - j, block.data() + j * dim + j, u[j], u + j, block.data() + j * dim + j);
                    }
                }
#pragma omp ordered
                for (size_t k = 0; k < block.size(); ++k) {
                    sum[k] += static_cast<double>(block[k]);
                }
            }
        }
        c_matrix.resize(dim * dim);
        for (size_t k = 0; k < sum.size(); ++k) {
            c_matrix[k] = static_cast<float>(sum[k] / static_cast<double>(entry_count));
        }
        unit = std::vector<float>();
    }
    // x^T C x of `count` entries xs[0..count) at once, into q[0..count). Each value
    // is summed as for its entry alone, in the same order, so it does not depend on
    // the entries it goes with; but a row of C (or an entry of the sample) is read
    // once for all of them, where it took one read from the L3 cache or the memory
    // per entry (C is d^2 floats, 4 MiB at d = 1024).
    auto quadratic = [&](const float* const* xs, size_t count, double* q) {
        std::fill_n(q, count, 0.0);
        if (use_c) {
            for (size_t j = 0; j < dim; ++j) {
                const float* entry = c_matrix.data() + j * dim;
                for (size_t r = 0; r < count; ++r) {
                    const float* x = xs[r];
                    const float diag = entry[j] * x[j];
                    const float tail = j + 1 < dim ? kernels.inner_product(entry + j + 1, x + j + 1, dim - j - 1) : 0.0f;
                    q[r] += static_cast<double>(x[j]) * (static_cast<double>(diag) + 2.0 * static_cast<double>(tail));
                }
            }
        } else {
            for (size_t spec = 0; spec < entry_count; ++spec) {
                for (size_t r = 0; r < count; ++r) {
                    const double p = kernels.inner_product(unit.data() + spec * dim, xs[r], dim);
                    q[r] += p * p;
                }
            }
            for (size_t r = 0; r < count; ++r) {
                q[r] /= static_cast<double>(entry_count);
            }
        }
    };
    // Entries per call of quadratic: each row of C that a call reads serves all
    // of them.
    constexpr size_t kQuadraticRows = 4;

    // The nodes of the tree, parents before children.
    const size_t slots = nodes.size();
    std::vector<idx_t> order{root_id};
    for (size_t i = 0; i < order.size(); ++i) {
        const BFCTNodeLinks links = node_links[static_cast<size_t>(order[i])];
        for (uint32_t child_idx = 0; child_idx < links.child_count; ++child_idx) {
            order.push_back(static_cast<idx_t>(links.first_child) + static_cast<idx_t>(child_idx));
        }
    }
    // Sum of x^T C x over the live entries of each node, and c^T C c.
    std::vector<double> entry_sum(slots, 0.0);
    std::vector<double> centroid_form(slots, 0.0);
#pragma omp parallel for schedule(dynamic)
    for (idx_t i = 0; i < static_cast<idx_t>(order.size()); ++i) {
        const size_t slot = static_cast<size_t>(order[i]);
        const float* centroid = centroid_of(order[i]);
        quadratic(&centroid, 1, &centroid_form[slot]);
        if (node_links[slot].child_count == 0) {
            const BFCTLeafStorage& leaf = nodes[slot].leaf;
            double sum = 0.0;
            const float* block[kQuadraticRows];
            double q[kQuadraticRows];
            size_t count = 0;
            auto flush = [&]() {
                quadratic(block, count, q);
                for (size_t r = 0; r < count; ++r) {
                    sum += q[r]; // in the order of the entries
                }
                count = 0;
            };
            for (size_t r = 0; r < leaf.size(); ++r) {
                if (!leaf.is_deleted(r)) {
                    block[count++] = leaf.coords(r);
                    if (count == kQuadraticRows) flush();
                }
            }
            if (count > 0) flush();
            entry_sum[slot] = sum;
        }
    }
    for (size_t i = order.size(); i-- > 1;) {
        const size_t slot = static_cast<size_t>(order[i]);
        entry_sum[static_cast<size_t>(nodes[slot].parent)] += entry_sum[slot];
    }
    // sigma_sq_ratio, top-down: a node too tight to estimate from (r^2 lost in the rounding
    // of the mean, a single entry) takes its parent's, for the entries it may get later.
    for (idx_t node_id : order) {
        const size_t slot = static_cast<size_t>(node_id);
        const BFCTNode& node = nodes[slot];
        const idx_t parent = node.parent;
        const float inherited = parent == -1 ? 1.0f / static_cast<float>(d)
                                             : ip_node_at(parent).sigma_sq_ratio;
        BFCTIPNode& ip = ip_nodes[slot];
        ip.sigma_sq_ratio = inherited;
        if (node.total_vectors >= 2) {
            const double n = static_cast<double>(node.total_vectors);
            const double r2 = node.sum_sq_dev / n;
            const double c2 = kernels.inner_product(centroid_of(node_id), centroid_of(node_id), dim);
            if (r2 > 1e-10 * (r2 + c2)) {
                const double sigma2 = entry_sum[slot] / n - centroid_form[slot];
                ip.sigma_sq_ratio = static_cast<float>(std::min(1.0, std::max(0.0, sigma2 / r2)));
            }
        }
        refresh_ip_node(node_id);
    }
}

idx_t BFCTTree::descend_to_leaf_ip(const float* x, float ln_norm, idx_t* over_node) const {
    const detail::BFCTKernels kernels = detail::bfct_select_kernels();
    const size_t dim = static_cast<size_t>(d);
    *over_node = -1;
    idx_t curr = root_id;
    while (!node_is_leaf(curr)) {
        const BFCTNodeLinks links = links_at(curr);
        const idx_t first_child = static_cast<idx_t>(links.first_child);
        const BFCTIPNode& ip = ip_node_at(curr);
        idx_t best = first_child;
        if (ip.norm_split != 0) {
            // The nearest existing step: an entry above the largest norm goes to
            // the top step, and one in a step without entries to a neighbour. The
            // steps ascend with the child ID.
            const int target = ip_norm_step(ip.log_norm_max, ln_norm, K);
            int best_gap = std::numeric_limits<int>::max();
            for (uint32_t child_idx = 0; child_idx < links.child_count; ++child_idx) {
                const idx_t child = first_child + static_cast<idx_t>(child_idx);
                const int gap = std::abs(target - ip_node_at(child).step);
                if (gap >= best_gap) {
                    break;
                }
                best_gap = gap;
                best = child;
            }
        } else {
            // The largest cosine. The children are contiguous. A child whose entries
            // were all deleted has no centroid to compare with: it would take any
            // entry whose cosines with the others are negative. All children empty
            // leaves `best` at the first.
            float best_cos = -HUGE_VALF;
            for (uint32_t child_idx = 0; child_idx < links.child_count; ++child_idx) {
                const idx_t child = first_child + static_cast<idx_t>(child_idx);
                if (node_at(child).total_vectors == 0) {
                    continue;
                }
                const float norm = ip_node_at(child).centroid_norm;
                const float cos = norm > 0.0f ? kernels.inner_product(x, centroid_of(child), dim) / norm : 0.0f;
                if (cos > best_cos) {
                    best_cos = cos;
                    best = child;
                }
            }
        }
        curr = best;
        if (ln_norm > ip_node_at(curr).log_norm_ceiling) {
            *over_node = curr;
        }
    }
    return curr;
}

bool BFCTTree::ip_sq8_clips(const float* x) const {
    // One quantization step of slack: a smaller overflow costs what rounding does.
    for (int j = 0; j < d; ++j) {
        const float step = sq8.scale[j];
        if (x[j] < sq8.min[j] - step || x[j] > sq8.min[j] + 256.0f * step) {
            return true;
        }
    }
    return false;
}

void BFCTTree::ip_forget_removed_entry(idx_t leaf_id, const float* x) {
    // Both counts are of live entries. A file written before deletions were counted
    // can hold other values: testing only while a count is positive keeps it from
    // wrapping around, and skips the norm for the many capped_subtrees with nothing to count.
    for (idx_t ancestor = leaf_id; ancestor != -1; ancestor = node_at(ancestor).parent) {
        BFCTIPNode& ip = ip_node_at(ancestor);
        if (std::isfinite(ip.log_norm_ceiling)) {
            if (ip.entries_over_ceiling > 0 && ip_stored_ln_norm(x, d) > ip.log_norm_ceiling) {
                --ip.entries_over_ceiling;
            }
            break; // capped_subtrees do not nest
        }
    }
    if (ip_sq8_clipped_entries > 0 && ip_sq8_clips(x)) {
        if (--ip_sq8_clipped_entries == 0) {
            // The range seen may stay wider while entries remain: growing a little
            // further is harmless. With none left it has no entries to cover.
            ip_sq8_seen_lo.clear();
            ip_sq8_seen_hi.clear();
        }
    }
}

void BFCTTree::ip_track_sq8_range(const float* x) {
    const size_t dim = static_cast<size_t>(d);
    if (!ip_sq8_clips(x)) {
        return;
    }
    if (ip_sq8_seen_lo.empty()) {
        ip_sq8_seen_lo.assign(x, x + dim);
        ip_sq8_seen_hi.assign(x, x + dim);
    }
    for (size_t j = 0; j < dim; ++j) {
        ip_sq8_seen_lo[j] = std::min(ip_sq8_seen_lo[j], x[j]);
        ip_sq8_seen_hi[j] = std::max(ip_sq8_seen_hi[j], x[j]);
    }
    ++ip_sq8_clipped_entries;
    if (ip_repair_due(
                ip_sq8_clipped_entries,
                ip_update_policy.sq8_range_min_entries,
                ip_update_policy.sq8_range_divisor,
                ntotal,
                max_leaf_size)) {
        grow_ip_sq8_range();
    }
}

bool BFCTTree::grow_ip_sq8_range() {
    FAISS_THROW_IF_NOT_MSG(is_ip(), "grow_ip_sq8_range needs the inner-product metric");
    FAISS_THROW_IF_NOT_MSG(leaf_codec == BFCTLeafCodec::SQ8, "grow_ip_sq8_range needs the SQ8 leaf codec");
    FAISS_THROW_IF_NOT_MSG(
            has_leaf_coordinates, "BFCT index has no base vectors attached; call attach_base_vectors() first");
    if (ip_sq8_clipped_entries == 0) {
        return false;
    }
    const size_t dim = static_cast<size_t>(d);
    // Cover what was seen, with an eighth more on each side that grows, so that
    // a tail of larger entries does not trigger this again right away.
    for (size_t j = 0; j < dim; ++j) {
        const double lo = sq8.min[j];
        const double hi = lo + 255.0 * static_cast<double>(sq8.scale[j]);
        double new_lo = std::min<double>(lo, ip_sq8_seen_lo[j]);
        double new_hi = std::max<double>(hi, ip_sq8_seen_hi[j]);
        const double margin = (new_hi - new_lo) / 8.0;
        new_lo -= new_lo < lo ? margin : 0.0;
        new_hi += new_hi > hi ? margin : 0.0;
        sq8.min[j] = static_cast<float>(new_lo);
        sq8.scale[j] = static_cast<float>((new_hi - static_cast<double>(sq8.min[j])) / 255.0);
    }
    sq8.rebuild_inverse();
    // Every entry, tombstones too: the file holds their codes, and a merge may
    // read an entry only after this.
#pragma omp parallel for schedule(dynamic)
    for (idx_t slot = 0; slot < static_cast<idx_t>(nodes.size()); ++slot) {
        BFCTLeafStorage& leaf = node_at(slot).leaf;
        for (size_t r = 0; r < leaf.size(); ++r) {
            leaf.encode_attributes(r, sq8);
        }
    }
    ip_sq8_clipped_entries = 0;
    ip_sq8_seen_lo.clear();
    ip_sq8_seen_hi.clear();
    ++ip_sq8_range_grows;
    return true;
}

size_t BFCTTree::rebuild_ip_capped_subtrees(int64_t min_entries_over_ceiling) {
    FAISS_THROW_IF_NOT_MSG(is_ip(), "rebuild_ip_capped_subtrees needs the inner-product metric");
    FAISS_THROW_IF_NOT_MSG(min_entries_over_ceiling >= 0, "rebuild_ip_capped_subtrees needs min_entries_over_ceiling >= 0");
    FAISS_THROW_IF_NOT_MSG(
            has_leaf_coordinates, "BFCT index has no base vectors attached; call attach_base_vectors() first");
    // Decided before the first rebuild, which makes new capped subtrees. Capped subtrees do not nest,
    // so a rebuild leaves the other capped_subtrees of the list in place.
    std::vector<idx_t> due;
    for (size_t slot = 0; slot < ip_nodes.size(); ++slot) {
        const BFCTIPNode& ip = ip_nodes[slot];
        if (std::isfinite(ip.log_norm_ceiling) && static_cast<int64_t>(ip.entries_over_ceiling) >= min_entries_over_ceiling) {
            due.push_back(static_cast<idx_t>(slot));
        }
    }
    size_t rebuilt = 0;
    for (const idx_t capped : due) {
        if (node_at(capped).total_vectors == 0) {
            // Every entry was deleted: there is nothing to rebuild from. Only a
            // file written before deletions were counted can have a count here.
            ip_node_at(capped).entries_over_ceiling = 0;
            continue;
        }
        rebuild_ip_capped_subtree(capped);
        ++rebuilt;
    }
    return rebuilt;
}

BFCTIPMaintenanceStatus BFCTTree::get_ip_maintenance_status() const {
    FAISS_THROW_IF_NOT_MSG(is_ip(), "get_ip_maintenance_status needs the inner-product metric");
    BFCTIPMaintenanceStatus status;
    for (const BFCTIPNode& ip : ip_nodes) {
        if (std::isfinite(ip.log_norm_ceiling)) {
            ++status.capped_subtrees;
            status.subtrees_over_ceiling += ip.entries_over_ceiling > 0 ? 1 : 0;
            status.entries_over_ceiling += ip.entries_over_ceiling;
        }
    }
    status.sq8_clipped_entries = ip_sq8_clipped_entries;
    status.subtree_rebuilds = ip_subtree_rebuilds;
    status.sq8_range_grows = ip_sq8_range_grows;
    return status;
}

void BFCTTree::release_subtree_blocks(idx_t node_id) {
    const BFCTNodeLinks links = links_at(node_id);
    if (links.child_count == 0) {
        return;
    }
    for (uint32_t child_idx = 0; child_idx < links.child_count; ++child_idx) {
        release_subtree_blocks(static_cast<idx_t>(links.first_child) + static_cast<idx_t>(child_idx));
    }
    release_child_block(static_cast<idx_t>(links.first_child));
}

void BFCTTree::rebuild_ip_capped_subtree(idx_t node_id) {
    ++ip_subtree_rebuilds;
    const size_t dim = static_cast<size_t>(d);
    const size_t num_numeric = static_cast<size_t>(attribute_schema.num_numerical());
    const size_t label_words = static_cast<size_t>(attribute_schema.total_cat_words());
    // The live entries of the subtree, as an input like build()'s. Tombstones go
    // away here, as in a split or a merge.
    const size_t count = static_cast<size_t>(node_at(node_id).total_vectors);
    std::vector<float> x(count * dim);
    std::vector<float> num(count * num_numeric);
    std::vector<uint64_t> cat(count * label_words);
    std::vector<idx_t> ids(count);
    size_t next = 0;
    std::vector<idx_t> stack{node_id};
    while (!stack.empty()) {
        const idx_t curr = stack.back();
        stack.pop_back();
        const BFCTNodeLinks links = links_at(curr);
        for (uint32_t child_idx = 0; child_idx < links.child_count; ++child_idx) {
            stack.push_back(static_cast<idx_t>(links.first_child) + static_cast<idx_t>(child_idx));
        }
        const BFCTLeafStorage& leaf = node_at(curr).leaf;
        // Every entry's labels in one pass over the leaf's inverted lists.
        const uint64_t* label_rows = links.child_count == 0 ? gather_leaf_label_rows(leaf) : nullptr;
        for (size_t r = 0; links.child_count == 0 && r < leaf.size(); ++r) {
            if (leaf.is_deleted(r)) {
                continue;
            }
            FAISS_THROW_IF_NOT_MSG(next < count, "BFCT capped subtree subtree holds more live entries than its count");
            std::copy_n(leaf.coords(r), dim, x.data() + next * dim);
            leaf.get_attrs(r, num_numeric > 0 ? &num[next * num_numeric] : nullptr, nullptr);
            if (label_rows != nullptr) {
                std::copy_n(label_rows + r * label_words, label_words, &cat[next * label_words]);
            }
            ids[next] = leaf.id(r);
            ++next;
        }
    }
    FAISS_THROW_IF_NOT_MSG(next == count, "BFCT capped subtree subtree holds fewer live entries than its count");
    const std::vector<float> norms = ip_vector_norms(static_cast<idx_t>(count), x.data(), d);

    // The node becomes an empty leaf, keeping sigma_sq_ratio and its step in the parent.
    release_subtree_blocks(node_id);
    node_at(node_id).leaf.clear();
    links_at(node_id) = BFCTNodeLinks();
    {
        BFCTIPNode& ip = ip_node_at(node_id);
        ip.norm_split = 0;
        ip.log_norm_max = 0.0f;
        ip.log_norm_ceiling = HUGE_VALF;
        ip.entries_over_ceiling = 0;
    }

    std::vector<idx_t> entries(count);
    for (size_t i = 0; i < count; ++i) {
        entries[i] = static_cast<idx_t>(i);
    }
    const IPInputs in{x.data(), num.data(), cat.data(), norms.data(), ids.data()};
    std::vector<PendingLeaf> leaves;
    cluster_node_ip(node_id, std::move(entries), in, 0, true, true, leaves);
    fill_pending_leaves(leaves, in.x, in.num_attrs, in.cat_masks, in.vector_ids);
    // The live entries are the same, so the ancestors stay valid, and so does this
    // node's bitmap, which the new children rebuild all the same.
    build_bitmaps_bottom_up(node_id);
    compute_node_statistics_bottom_up(node_id);
}

void BFCTTree::check_ip_invariants(const std::vector<uint8_t>& reached) const {
    // Live entries above the ceiling of the capped subtree over them, per capped subtree.
    std::vector<uint32_t> entries_over_ceiling(nodes.size(), 0);
    for (size_t slot = 0; slot < nodes.size(); ++slot) {
        const BFCTIPNode& ip = ip_nodes[slot];
        const BFCTNodeLinks links = node_links[slot];
        if (reached[slot] == 0) {
            FAISS_THROW_IF_NOT_FMT(
                    ip.sigma_sq_ratio == 0.0f && ip_bonus_arena[slot] == 0.0f && ip.norm_split == 0,
                    "BFCT node slot %zu is outside the tree but has inner-product state",
                    slot);
            continue;
        }
        FAISS_THROW_IF_NOT_FMT(
                ip.sigma_sq_ratio >= 0.0f && ip.sigma_sq_ratio <= 1.0f, "BFCT node %zu has sigma_sq_ratio %f outside [0, 1]", slot, ip.sigma_sq_ratio);
        FAISS_THROW_IF_NOT_FMT(
                ip.norm_split == 0 || links.child_count > 0, "BFCT leaf %zu is marked as a norm split", slot);
        for (uint32_t child_idx = 0; ip.norm_split != 0 && child_idx + 1 < links.child_count; ++child_idx) {
            FAISS_THROW_IF_NOT_FMT(
                    ip_nodes[links.first_child + child_idx].step < ip_nodes[links.first_child + child_idx + 1].step,
                    "BFCT norm split %zu has steps out of order",
                    slot);
        }
        // Both are derived; a change of the statistics must have refreshed them.
        const float norm = std::sqrt(fvec_norm_L2sqr(centroid_of(static_cast<idx_t>(slot)), static_cast<size_t>(d)));
        FAISS_THROW_IF_NOT_FMT(
                std::abs(norm - ip.centroid_norm) <= 1e-4f * std::max(norm, 1e-20f),
                "BFCT node %zu has a stale centroid norm",
                slot);
        const double n = std::max<double>(static_cast<double>(nodes[slot].total_vectors), 2.0);
        const double bonus = std::sqrt(
                static_cast<double>(ip.sigma_sq_ratio) * static_cast<double>(links.mean_sq_radius) * 2.0 * std::log(n));
        FAISS_THROW_IF_NOT_FMT(
                std::abs(bonus - static_cast<double>(ip_bonus_arena[slot])) <= 1e-4 * std::max(bonus, 1e-20),
                "BFCT node %zu has a stale score term",
                slot);
        // Capped subtrees do not nest: at most one ceiling on the way to the root.
        idx_t capped = -1;
        for (idx_t ancestor = static_cast<idx_t>(slot); ancestor != -1; ancestor = node_at(ancestor).parent) {
            if (std::isfinite(ip_node_at(ancestor).log_norm_ceiling)) {
                FAISS_THROW_IF_NOT_FMT(capped == -1, "BFCT node %zu lies below two capped_subtrees", slot);
                capped = ancestor;
            }
        }
        const BFCTLeafStorage& leaf = nodes[slot].leaf;
        if (capped != -1 && links.child_count == 0 && has_leaf_coordinates) {
            const float cap = ip_node_at(capped).log_norm_ceiling;
            for (size_t r = 0; r < leaf.size(); ++r) {
                if (!leaf.is_deleted(r) && ip_stored_ln_norm(leaf.coords(r), d) > cap) {
                    ++entries_over_ceiling[static_cast<size_t>(capped)];
                }
            }
        }
    }
    for (size_t slot = 0; slot < nodes.size(); ++slot) {
        const BFCTIPNode& ip = ip_nodes[slot];
        if (reached[slot] == 0) {
            continue;
        }
        if (!std::isfinite(ip.log_norm_ceiling)) {
            FAISS_THROW_IF_NOT_FMT(ip.entries_over_ceiling == 0, "BFCT node %zu counts entries but has no ceiling", slot);
        } else if (has_leaf_coordinates) {
            FAISS_THROW_IF_NOT_FMT(
                    ip.entries_over_ceiling == entries_over_ceiling[slot],
                    "BFCT capped subtree subtree %zu counts %u entries above its ceiling but holds %u",
                    slot,
                    ip.entries_over_ceiling,
                    entries_over_ceiling[slot]);
        }
    }
}

} // namespace faiss
