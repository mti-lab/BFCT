/*
 * Copyright (c) 2026 The BFCT Authors.
 *
 * This source code is licensed under the MIT license found in the
 * LICENSE file in the root directory of this source tree.
 */

#ifndef FAISS_INDEX_BFCT_H
#define FAISS_INDEX_BFCT_H

#include <cstddef>
#include <cstdint>
#include <istream>
#include <ostream>

#include <faiss/Index.h>
#include <faiss/impl/bfct/AttributeSchema.h>
#include <faiss/impl/bfct/BuildParams.h>
#include <faiss/impl/bfct/KernelHooks.h>
#include <faiss/impl/bfct/LeafStorage.h>
#include <faiss/impl/bfct/PartialRejection.h>
#include <faiss/impl/bfct/Predicate.h>
#include <faiss/impl/bfct/SearchTypes.h>
#include <faiss/impl/bfct/Tree.h>
#include <faiss/utils/simd_impl/bfct_sq8.h>

namespace faiss {

/** IndexBFCT: Filtering ANN Search Index using a Bitmap-Filtered Clustering Tree
 *
 * The constructor takes everything the index is built with: the dimension,
 * the metric, the build parameters (BFCTBuildParams) and the attributes (one
 * BFCTAttributeSchema). Attribute entries are passed as two arrays: `num_attrs` with
 * schema.num_numerical() cells per vector (a float32 value, or an int32
 * value through bfct_int32_to_cell) and `cat_masks` with
 * schema.total_cat_words() label-mask words per vector. Either may be null
 * when the schema has no attribute of that kind. Filters are BFCTDNFPredicate
 * objects built with BFCTDNFBuilder.
 */
struct IndexBFCT : Index {
    BFCTTree tree;

    // An empty index to read() a file into. It has float32 leaves (not the
    // default SQ8), so that until read() it reports no codec and writes like
    // any empty index (an untrained SQ8 one refuses to).
    IndexBFCT() : IndexBFCT(0, METRIC_L2, unread_params()) {}
    // An empty index of d dimensions, ready for build(). `metric` is METRIC_L2
    // or METRIC_INNER_PRODUCT; any other throws, and so do parameters that
    // fail params.validate(d, metric). An empty schema leaves the attributes
    // unset: build() then throws (an index read from a file has its own).
    // A kBFCTPartialDimsAuto partial_dims is resolved here
    // (bfct_auto_partial_dims(d, leaf_codec)); get_build_params() holds the number.
    IndexBFCT(
            int d,
            MetricType metric,
            const BFCTBuildParams& params = {},
            const BFCTAttributeSchema& schema = {});

    // The parameters the index is built with, as resolved; after read(),
    // those of the file.
    BFCTBuildParams get_build_params() const;
    BFCTLeafCodec get_leaf_codec() const {
        return tree.leaf_codec;
    }
    const BFCTAttributeSchema& get_attribute_schema() const {
        return tree.attribute_schema;
    }

    // Build the index with coordinates and attributes.
    // External IDs are assigned as 0..n-1 in input order.
    void build(idx_t n, const float* x, const float* num_attrs, const uint64_t* cat_masks);

    // The settings below can also change after the build. They change only
    // what later calls do, never the tree that is already built.

    // The iterations of Lloyd for the leaf splits of later updates (> 0); the
    // file saves the value. The epochs of e-means planned its tree, so do not
    // change them on an e-means index (the callers refuse it).
    void set_kmeans_niter(int niter) {
        tree.set_kmeans_niter(niter);
    }
    int get_kmeans_niter() const {
        return tree.kmeans_niter;
    }
    BFCTKmeansAlgo get_kmeans_algo() const {
        return tree.kmeans_algo;
    }
    // Split hysteresis factor; updates the split and merge thresholds.
    void set_split_factor(float factor) {
        tree.set_split_factor(factor);
    }
    float get_split_factor() const {
        return tree.split_factor;
    }
    int get_split_threshold() const {
        return tree.split_threshold;
    }
    int get_merge_threshold() const {
        return tree.merge_threshold;
    }

    // Inner-product metric: the share of the live entries sampled for sigma_u
    // (BFCTBuildExperimentalParams::ip_sigma_sample_ratio).
    float get_ip_sigma_sample_ratio() const {
        return tree.ip_sigma_sample_ratio;
    }

    // SQ8 only: make every leaf keep the partial norms of its entries split at
    // d1 dimensions (0 < d1 < d; 0 drops them), which the partial-dimension
    // rejection of the search reads (BFCTSearchParams::experimental.partial_reject).
    // The constructor sets them from
    // BFCTBuildExperimentalParams::partial_dims; this call changes them later,
    // computing the norms from the codes (in parallel over the leaves). Updates
    // keep them. write() saves them and read() restores d1 and the norms.
    // kBFCTPartialDimsAuto takes bfct_auto_partial_dims(d, leaf codec)
    // (PartialRejection.h): d / 4 rounded down to a multiple of 16 for SQ8 and
    // d >= kBFCTAutoPartialMinDim, else 0 (it never throws for the codec).
    // get_partial_dims() and the file hold the resolved number.
    void set_partial_dims(int d1) {
        tree.set_partial_dims(d1 == kBFCTPartialDimsAuto ? bfct_auto_partial_dims(d, tree.leaf_codec) : d1);
    }
    int get_partial_dims() const {
        return tree.partial_dims;
    }
    // Whether search_bfct_hybrid with `params` uses the partial-dimension
    // rejection on this index (bfct_partial_reject_applies).
    bool partial_reject_applies(const BFCTSearchParams& params) const {
        return bfct_partial_reject_applies(params, tree.leaf_codec, tree.partial_dims);
    }
    // Inner-product metric: estimate sigma_u^2 / r_u^2 of every node again from
    // the current live entries. The updates never do this by themselves: they keep
    // the ratios of the last estimate.
    void refresh_ip_sigma() {
        tree.refresh_ip_sigma();
    }
    // Inner-product metric: when add_vector repairs the index by itself. Every
    // field is >= 0; the policy is saved with the index.
    void set_ip_update_policy(const BFCTIPUpdatePolicy& policy) {
        tree.set_ip_update_policy(policy);
    }
    const BFCTIPUpdatePolicy& get_ip_update_policy() const {
        return tree.ip_update_policy;
    }
    // Inner-product metric: rebuild now every capped subtree with at least min_entries_over_ceiling
    // entries above its ceiling (0: every capped subtree that holds entries), and return how
    // many were rebuilt. Needs the base vectors. Not during a search.
    size_t rebuild_ip_capped_subtrees(int64_t min_entries_over_ceiling = 1) {
        return tree.rebuild_ip_capped_subtrees(min_entries_over_ceiling);
    }
    // Inner-product metric with SQ8: grow the range now over the added entries it
    // clips and encode every entry again. False when no entry is clipped: nothing
    // changes. Needs the base vectors. Not during a search.
    bool grow_ip_sq8_range() {
        return tree.grow_ip_sq8_range();
    }
    BFCTIPMaintenanceStatus get_ip_maintenance_status() const {
        return tree.get_ip_maintenance_status();
    }

    // Replace the attribute entry of one vector. Unknown or removed IDs are
    // ignored.
    void update_attribute(idx_t vector_id, const float* num_attrs, const uint64_t* cat_masks) {
        tree.update_attribute(vector_id, num_attrs, cat_masks);
    }
    // Replace the attribute entries of `count` vectors (entry i of num_attrs /
    // cat_masks belongs to vector_ids[i]). Every entry is validated before
    // anything is modified, and the affected bitmaps are rebuilt once.
    void update_attributes_batch(
            const idx_t* vector_ids,
            const float* num_attrs,
            const uint64_t* cat_masks,
            size_t count) {
        tree.update_attributes_batch(vector_ids, num_attrs, cat_masks, count);
    }

    // Insert one vector; returns the newly assigned external ID.
    idx_t add_vector(const float* x, const float* num_attrs, const uint64_t* cat_masks);
    // Insert n vectors. out_ids (optional) receives the n assigned external IDs.
    // Every entry is validated before the first insertion.
    void add_vectors(
            idx_t n,
            const float* x,
            const float* num_attrs,
            const uint64_t* cat_masks,
            idx_t* out_ids);
    // Logically remove one vector. Returns false if the ID is unknown or already
    // removed.
    bool remove_vector(idx_t vector_id);
    // Logically remove several vectors; returns how many were actually removed.
    size_t remove_vectors(const idx_t* vector_ids, size_t size);

    // Whether the external ID currently refers to a live vector.
    bool has_vector(idx_t vector_id) const {
        return tree.has_vector(vector_id);
    }
    // Current attribute entry of a live vector (throws if absent). out_num
    // receives num_numerical() floats, out_cat total_cat_words() words; either
    // may be null when the schema has no attribute of that kind.
    void get_attributes(idx_t vector_id, float* out_num, uint64_t* out_cat) const {
        tree.get_attributes(vector_id, out_num, out_cat);
    }
    // Number of external IDs allocated so far (live + removed).
    idx_t get_next_external_id() const {
        return tree.next_external_id;
    }

    // Return lightweight index diagnostics without allocator overhead.
    BFCTIndexStats get_index_stats() const {
        return tree.get_index_stats();
    }
    // Verify the invariants of the tree; see BFCTTree::check_tree_invariants.
    void check_tree_invariants() const {
        tree.check_tree_invariants();
    }
    // For tests; see BFCTTree::node_filter_mask.
    void node_filter_mask(const BFCTDNFPredicate& pred, uint8_t* out, bool use_summary = true) const {
        tree.node_filter_mask(pred, out, use_summary);
    }
    // For tests; see BFCTTree::vector_filter_mask.
    void vector_filter_mask(const BFCTDNFPredicate& pred, uint8_t* out) const {
        tree.vector_filter_mask(pred, out);
    }
    // For research; see BFCTTree::count_node_false_positives.
    BFCTNodeFalsePositives count_node_false_positives(const BFCTDNFPredicate& pred) const {
        return tree.count_node_false_positives(pred);
    }

    // Filtered search. `predicates` holds `predicate_count` pointers: either 1
    // (shared by every query) or n (one per query). Any other count throws.
    void search_bfct_hybrid(
            idx_t n,
            const float* x,
            idx_t k,
            float* distances,
            idx_t* labels,
            const BFCTDNFPredicate* const* predicates,
            size_t predicate_count,
            const BFCTSearchParams& params,
            BFCTSearchStats* stats = nullptr) const {
        tree.search(n, x, k, distances, labels, predicates, predicate_count, params, stats);
    }

    // Save/load the index to/from a file. read() finishes with
    // check_tree_invariants(), so a structurally corrupted file throws.
    // write() refuses an SQ8 index whose parameters are not trained yet
    // (an SQ8 index without build()): the file has no trained flag.
    void write(const char* fname) const {
        tree.write(fname);
    }
    void read(const char* fname);
    void write_impl(std::ostream& os) const {
        tree.write_impl(os);
    }
    void read_impl(std::istream& is);
    // Restore leaf-local coordinates after read(). `x` is indexed by external
    // ID and must hold get_next_external_id() entries.
    void attach_base_vectors(idx_t n, const float* x) {
        tree.attach_base_vectors(n, x);
    }
    bool has_base_vectors() const {
        return tree.has_leaf_coordinates;
    }

    // Override pure virtual methods from Index
    void add(idx_t n, const float* x) override;
    void reset() override;
    void reconstruct(idx_t key, float* recons) const override {
        tree.reconstruct(key, recons);
    }
    // Unfiltered search (every live vector qualifies).
    void search(
            idx_t n,
            const float* x,
            idx_t k,
            float* distances,
            idx_t* labels,
            const SearchParameters* params = nullptr) const override;

private:
    // The parameters of the empty index of IndexBFCT() (float32 leaves).
    static BFCTBuildParams unread_params() {
        BFCTBuildParams params;
        params.leaf_codec = BFCTLeafCodec::None;
        return params;
    }
    // Copy the fields that faiss::Index exposes from the tree. On scope exit, so
    // that they follow the tree when an operation throws half way too.
    struct IndexFieldSync;
};

} // namespace faiss

#endif // FAISS_INDEX_BFCT_H
