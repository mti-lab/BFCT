/*
 * Copyright (c) 2026 The BFCT Authors.
 *
 * This source code is licensed under the MIT license found in the
 * LICENSE file in the root directory of this source tree.
 */

#ifndef FAISS_IMPL_BFCT_TREE_H
#define FAISS_IMPL_BFCT_TREE_H

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <istream>
#include <ostream>
#include <utility>
#include <vector>

#include <faiss/MetricType.h>
#include <faiss/impl/bfct/AttributeSchema.h>
#include <faiss/impl/bfct/Emeans.h>
#include <faiss/impl/bfct/LeafStorage.h>
#include <faiss/impl/bfct/Predicate.h>
#include <faiss/impl/bfct/SearchTypes.h>
#include <faiss/impl/FaissAssert.h>
#include <faiss/utils/simd_impl/bfct_sq8.h>

namespace faiss {

/** The part of a node that the search reads on every visit.
 *
 * These live in one array indexed by node ID (BFCTTree::node_links), separate
 * from the rest of BFCTNode, because a traversal touches only these three
 * fields plus the centroid and the bitmap. Keeping them contiguous turns
 * "score the children of this node" into a sequential scan of three arenas
 * instead of a pointer chase through one heap block per node.
 *
 * The children of a node are always the contiguous ID range
 * [first_child, first_child + child_count); see BFCTTree::allocate_child_block.
 * child_count == 0 is the definition of a leaf -- there is no separate flag.
 */
struct BFCTNodeLinks {
    uint32_t first_child = 0;  // meaningless when child_count == 0
    uint32_t child_count = 0;  // 0 marks a leaf
    // Mean squared L2 distance of the live vectors of the subtree from the
    // centroid (sum_sq_dev / total_vectors): the r_u^2 of the inner-product
    // node score. It is not a bound: vectors lie farther out. Maintained only
    // for the inner-product metric (maintains_cluster_radii()); 0 under L2.
    float mean_sq_radius = 0.0f;
};
static_assert(sizeof(BFCTNodeLinks) == 12, "BFCTNodeLinks is serialized as a packed array");

/** Node representing a cluster in the Bitmap-Filtered Clustering Tree.
 *
 * Holds everything the search path does *not* read: the tree back-link, the
 * subtree statistics, and -- for a leaf -- the vectors assigned to it in one
 * BFCTLeafStorage block. That keeps coordinates and attributes of one cluster
 * adjacent in memory (better cache locality during leaf scans) and makes
 * insertion/deletion a local operation. Deletions are logical (tombstones) and
 * are physically reclaimed when sibling leaves are merged back into their
 * parent.
 *
 * The centroid, the attribute bitmap and the child list are *not* here: they
 * live in BFCTTree::centroid_arena / bitmap_arena / node_links, indexed by the
 * same node ID (bitmap_arena: see BFCTTree::bitmap_index).
 */
struct BFCTNode {
    // Leaf-only local storage (empty when the node has children). First, so
    // that the fields the node test of a leaf reads (BFCTLeafStorage's first
    // 16 bytes) never straddle a cache line.
    BFCTLeafStorage leaf;

    idx_t parent = -1; // Parent node index, -1 for root

    // Number of live (non-tombstone) vectors in the subtree rooted at this node.
    int64_t total_vectors = 0;
    // Welford M2 accumulator: sum of squared L2 distances from the centroid
    // over the live vectors of the subtree. Only maintained for the
    // inner-product metric; BFCTNodeLinks::mean_sq_radius is M2 / total_vectors.
    double sum_sq_dev = 0.0;
};

// --- Inner-product metric ---

/// Width of one norm step of a norm split, in ln(norm): one step is a factor
/// of e^0.2 = 1.22. A node whose ln(norm) range fits in one step is not split
/// by norm. It is fixed, not a parameter.
constexpr double kBFCTIPNormStep = 0.2;
/// sigma_u of the node score comes from a sample of at least this many entries.
constexpr int kBFCTIPSigmaMinSample = 32;
/// Seed of that sample: the sample, and so the index, is deterministic.
constexpr int64_t kBFCTIPSigmaSeed = 1234;
/// Default of BFCTIPUpdatePolicy::ceiling_rebuild_divisor. It bounds the cost: a
/// capped subtree of n entries is rebuilt at most once per n / 8 inserted entries, even when
/// every new entry exceeds the largest norm so far.
constexpr int32_t kBFCTIPCeilingRebuildDivisor = 8;
/// Default of BFCTIPUpdatePolicy::sq8_range_divisor. All entries are encoded again
/// each time, an amortized cost of 64 d per added entry.
constexpr int32_t kBFCTIPSQ8RangeDivisor = 64;

/** When add_vector repairs an inner-product index by itself. Each repair runs once its count of entries reaches
 * max(min_entries, entries / divisor). A divisor of 0 turns that repair off: the entries
 * are still counted, and the calls rebuild_ip_capped_subtrees() and grow_ip_sq8_range()
 * repair at any time. Without a repair the recall can stop rising as entries
 * are added. */
struct BFCTIPUpdatePolicy {
    // Entries above the ceiling of a capped subtree, against the live entries of the capped subtree.
    int32_t ceiling_rebuild_divisor = kBFCTIPCeilingRebuildDivisor;
    int32_t ceiling_rebuild_min_entries = 0; // 0: max_leaf_size
    // With SQ8: added entries that the codec's range clips, against all live entries.
    // Clipping shrinks exactly the entries of large norm, the answers of the inner
    // product.
    int32_t sq8_range_divisor = kBFCTIPSQ8RangeDivisor;
    int32_t sq8_range_min_entries = 0; // 0: max_leaf_size
};

/** What an inner-product index has to repair, and what it has repaired. */
struct BFCTIPMaintenanceStatus {
    int64_t capped_subtrees = 0;            // nodes with a ceiling
    int64_t subtrees_over_ceiling = 0;       // capped_subtrees with entries above their ceiling
    int64_t entries_over_ceiling = 0;        // those entries, over all capped_subtrees
    int64_t sq8_clipped_entries = 0; // live entries the range clips
    // Since the index was created, reset or loaded, automatic or not.
    int64_t subtree_rebuilds = 0;
    int64_t sq8_range_grows = 0;
};

/** What an inner-product index keeps per node slot besides the arenas, cold:
 * the search reads none of it (it reads BFCTTree::ip_bonus_arena). */
struct BFCTIPNode {
    // sigma_u^2 / r_u^2 of the last estimate (build or refresh_ip_sigma),
    // fixed by the updates: they keep r_u^2 and thus sigma_u^2 = sigma_sq_ratio r_u^2.
    float sigma_sq_ratio = 0.0f;
    // |centroid|, for the cosine of the greedy descent. Derived: not in the file.
    float centroid_norm = 0.0f;
    // Children split by norm: ln of the largest norm the steps count down from.
    float log_norm_max = 0.0f;
    // Ceiling: an entry above it is counted in entries_over_ceiling, and the capped subtree is
    // rebuilt when too many are (rebuild_ip_capped_subtree). The entries of the capped subtree are below
    // it when it is set. Infinite except for a capped subtree: a depth-1 node not split by
    // norm, the top step of a norm split, or a norm split merged back into a leaf.
    // Capped subtrees do not nest.
    float log_norm_ceiling = HUGE_VALF;
    // Number of this node's norm step in its parent's norm split (else 0).
    int32_t step = 0;
    // Live entries above log_norm_ceiling, always 0 without a ceiling.
    uint32_t entries_over_ceiling = 0;
    // 1: the children are norm steps; 0: spherical k-means clusters (or a leaf).
    uint8_t norm_split = 0;
};

/** Location of a vector inside the tree: which leaf holds it and at which
 * offset within that leaf's local arrays. */
struct BFCTVectorLocation {
    idx_t node_id = -1;   // Leaf node holding the vector, -1 if absent
    int entry_idx = -1;   // 0-based offset inside the leaf's local arrays
};

/** Lightweight index statistics for benchmarking and diagnostics. */
struct BFCTIndexStats {
    int64_t total_nodes = 0;
    int64_t leaf_nodes = 0;
    int64_t max_depth = 0;
    double avg_leaf_depth = 0.0;

    uint64_t tree_payload_bytes = 0;
    uint64_t bitmap_payload_bytes = 0;
    uint64_t mapping_payload_bytes = 0;
    uint64_t vector_payload_bytes = 0;
    uint64_t code_payload_bytes = 0;
    uint64_t auxiliary_payload_bytes = 0;
    uint64_t payload_total_bytes = 0;

    uint64_t serialized_header_bytes = 0;
    uint64_t serialized_tree_bytes = 0;
    uint64_t serialized_bitmap_bytes = 0;
    uint64_t serialized_mapping_bytes = 0;
    uint64_t serialized_vector_bytes = 0;
    uint64_t serialized_code_bytes = 0; // SQ8 leaf codes
    uint64_t serialized_auxiliary_bytes = 0;
    uint64_t serialized_total_bytes = 0;

    // Dynamic-update diagnostics.
    int64_t live_vectors = 0;      // non-tombstone vectors currently indexed
    int64_t tombstone_vectors = 0; // logically deleted slots still allocated
    int64_t allocated_node_slots = 0; // nodes.size(), including recycled slots
    int64_t free_node_slots = 0;      // recycled node slots awaiting reuse
};

/** What BFCTTree::count_node_false_positives counts for one predicate, over
 * the nodes of the label-bin model (every node of the tree but the root; the
 * root alone when it is the only node). */
struct BFCTNodeFalsePositives {
    int64_t nodes = 0;           // nodes counted
    int64_t passed = 0;          // of them, nodes the node test passes
    int64_t false_positives = 0; // passed nodes without a live entry that satisfies the predicate
};

/** The tree of a BFCT index: its nodes, arenas and vector locations, and the
 * algorithms over them (construction, dynamic updates, search, serialization).
 *
 * IndexBFCT is the public interface on top of it, in the way IndexHNSW is on top
 * of HNSW. The words of this code:
 *
 *   entry    what a leaf holds of one vector: its coordinates, attribute values,
 *            external ID and tombstone flag, at a position of the leaf block
 *   bin      a value range of a numerical attribute, one bit of the node bitmap
 *   word     64 bits of a node bitmap
 *   summary  per attribute, 64 bits saying which buckets of its words hold a bit
 *   coarse   the bitmap of an attribute at a resolution of several bins per bit
 *   arena    an array indexed by node ID
 *   capped subtree  (inner product) a subtree under a norm ceiling, rebuilt when
 *            too many entries are added above the ceiling
 */
struct BFCTTree {
    // Mirrored by IndexBFCT in the fields of faiss::Index.
    int d;
    idx_t ntotal = 0;
    MetricType metric_type;
    bool is_trained = true;

    int K;                  // branching factor for K-means
    int max_leaf_size;      // threshold for leaf size
    // The passes over a node's training sample: the iterations of Lloyd, or the
    // epochs of e-means (which also plan its batch size and step schedule).
    int kmeans_niter;
    // The k-means of each node (Emeans.h).
    BFCTKmeansAlgo kmeans_algo = BFCTKmeansAlgo::Lloyd;

    // --- Dynamic update thresholds (hysteresis margin around max_leaf_size) ---
    float split_factor;     // split_threshold = ceil(max_leaf_size * split_factor)
    int split_threshold;    // a leaf is split once it exceeds this live count
    int merge_threshold;    // a parent absorbs its leaf children at or below this
    // The max_leaf_size / split_factor the two thresholds were last derived
    // from (refresh_split_thresholds). sync_split_thresholds() re-derives them
    // only when either field has changed since, so a threshold set directly
    // (as some tests do) is kept until then.
    int thresholds_leaf_size = 0;
    float thresholds_split_factor = 0.0f;

    std::vector<BFCTNode> nodes;
    // --- Search arenas, indexed by node ID and nodes.size() long (except
    //     bitmap_arena, see bitmap_index()) ---
    std::vector<BFCTNodeLinks> node_links;       // child range + mean squared radius
    std::vector<float> centroid_arena;       // node_id * d .. + d
    // Node bitmaps, bitmap_index(node_id) * bitmap_words() .. + words. Every
    // node has one, at entry node_id, unless the schema tests leaves from their
    // entries (BFCTAttributeSchema::leaves_have_no_bitmap:
    // then only internal nodes have one, at the entry of their child block
    // (child_block_index), and the arena has bitmap_count_for(nodes.size()) entries.
    std::vector<uint64_t> bitmap_arena;
    // Bitmap summary of the wide attributes,
    // node_id * summary_words() .. + summary_words(). Derived from
    // bitmap_arena: kept in step with it by every path that writes a bitmap,
    // rebuilt by read() and never serialized. Empty when no attribute is wide
    // enough to have a summary.
    std::vector<uint64_t> summary_arena;
    // Coarse words of the leaf-entries schemas
    // (BFCTAttributeSchema::kLeafCoarseWords), node_id * coarse_words() ..
    // + coarse_words(): a leaf's derived from its entries, an internal node's
    // from its bitmap, kept in step by every path that writes either, rebuilt
    // by read() and never serialized. A separate arena rather than more
    // summary words, so that the summary words of siblings stay in one or two
    // cache lines. Empty when the schema has none.
    std::vector<uint64_t> coarse_arena;
    idx_t root_id;
    // Child blocks freed by merges, available for reuse by subsequent splits.
    // Every block is exactly K slots wide (see allocate_child_block), so the
    // free list is a stack of block starts and can never fragment.
    std::vector<idx_t> free_child_blocks;

    // Map from external vector ID to its location in the tree.
    // Entries of removed vectors keep node_id == -1.
    std::vector<BFCTVectorLocation> vector_to_loc;

    // Spare capacity kept after build() and read(), as 1 / this of the node count
    // (and of the external ID count). The node arenas are contiguous vectors, so a
    // split that outgrows their capacity reallocates and copies all of them, charged
    // to one insertion. reserve() takes address space only, so memory stays untouched
    // until a split uses it.
    static constexpr size_t kNodeHeadroomDivisor = 4;

    // Monotonic external ID allocator; removed IDs are never reused.
    idx_t next_external_id;

    // Attribute definitions shared by storage, bitmaps and predicates.
    BFCTAttributeSchema attribute_schema;

    // --- Inner-product metric (metric_type == METRIC_INNER_PRODUCT).
    //     Indexed by node ID like the arenas; empty for L2. ---
    // Share of the live entries sampled for sigma_u, in (0, 1].
    float ip_sigma_sample_ratio = 0.01f;
    // sigma_u sqrt(2 ln n_u) of the node score: what the search reads per
    // child, in its own arena so that 16 siblings take 64 bytes. They lie on two
    // cache lines: the blocks start at slot 1 + K i and the arena is not aligned
    // to a line. Derived from ip_nodes[id].sigma_sq_ratio and the node statistics: not in
    // the file.
    std::vector<float> ip_bonus_arena;
    std::vector<BFCTIPNode> ip_nodes;
    // With SQ8: the live entries the codec's range clips, and the smallest and largest
    // coordinates of those added since it last grew (d entries while there are any;
    // a deletion keeps them until no such entry is left).
    uint32_t ip_sq8_clipped_entries = 0;
    std::vector<float> ip_sq8_seen_lo, ip_sq8_seen_hi;
    // When add_vector repairs the index by itself.
    BFCTIPUpdatePolicy ip_update_policy;
    // BFCTIPMaintenanceStatus: not in the file.
    int64_t ip_subtree_rebuilds = 0;
    int64_t ip_sq8_range_grows = 0;
    bool is_ip() const {
        return metric_type == METRIC_INNER_PRODUCT;
    }

    BFCTLeafCodec leaf_codec = BFCTLeafCodec::None;
    BFCTSQ8Parameters sq8; // fixed between builds; the leaf codes are serialized

    // The per-node radii (sum_sq_dev, mean_sq_radius) feed only the node score
    // of the inner product, so only that metric maintains them.
    bool maintains_cluster_radii() const {
        return is_ip();
    }
    // Whether leaf-local coordinates are populated (false right after read()).
    bool has_leaf_coordinates;
    // SQ8 only: the leaves keep the partial norms of their entries split at
    // this many dimensions (BFCTLeafStorage), which the partial-dimension
    // rejection of the search reads (BFCTSearchParams::experimental.partial_reject). 0: none.
    // Written to the file with the norms.
    int partial_dims = 0;
    // Set partial_dims and compute the partial norms of every entry.
    void set_partial_dims(int d1);

    // --- Accessors by node or vector ID ---
    BFCTNode& node_at(idx_t node_id) {
        return nodes[static_cast<size_t>(node_id)];
    }
    const BFCTNode& node_at(idx_t node_id) const {
        return nodes[static_cast<size_t>(node_id)];
    }
    BFCTNodeLinks& links_at(idx_t node_id) {
        return node_links[static_cast<size_t>(node_id)];
    }
    const BFCTNodeLinks& links_at(idx_t node_id) const {
        return node_links[static_cast<size_t>(node_id)];
    }
    BFCTIPNode& ip_node_at(idx_t node_id) {
        return ip_nodes[static_cast<size_t>(node_id)];
    }
    const BFCTIPNode& ip_node_at(idx_t node_id) const {
        return ip_nodes[static_cast<size_t>(node_id)];
    }
    BFCTVectorLocation& location_at(idx_t vector_id) {
        return vector_to_loc[static_cast<size_t>(vector_id)];
    }
    const BFCTVectorLocation& location_at(idx_t vector_id) const {
        return vector_to_loc[static_cast<size_t>(vector_id)];
    }
    // A node with no children is a leaf; there is no separate flag.
    bool node_is_leaf(idx_t node_id) const {
        return node_links[static_cast<size_t>(node_id)].child_count == 0;
    }
    float* centroid_of(idx_t node_id) {
        return centroid_arena.data() + static_cast<size_t>(node_id) * static_cast<size_t>(d);
    }
    const float* centroid_of(idx_t node_id) const {
        return centroid_arena.data() + static_cast<size_t>(node_id) * static_cast<size_t>(d);
    }
    // Whether leaves are tested from their entries and have no bitmap.
    bool leaves_have_no_bitmap() const {
        return attribute_schema.leaves_have_no_bitmap();
    }
    // Entry of bitmap_arena of the child block starting at `first_child`. The
    // root owns slot 0 and every child block is K slots wide, so the blocks
    // start at 1, 1 + K, 1 + 2K, ... (allocate_child_block; verified by
    // check_tree_invariants). A node owns its child block while it is
    // internal, so the block's entry is its bitmap.
    size_t child_block_index(uint32_t first_child) const {
        return (static_cast<size_t>(first_child) - 1) / static_cast<size_t>(std::max(K, 1));
    }
    // Entries of bitmap_arena for `slots` node slots: one per slot, or one per
    // child block when leaves use their entries.
    size_t bitmap_count_for(size_t slots) const {
        if (!leaves_have_no_bitmap()) {
            return slots;
        }
        return slots == 0 ? 0 : (slots - 1) / static_cast<size_t>(std::max(K, 1));
    }
    // Entry of `node_id` in bitmap_arena, or kNoBitmap for a leaf when
    // leaves use their entries.
    static constexpr size_t kNoBitmap = static_cast<size_t>(-1);
    size_t bitmap_index(idx_t node_id) const {
        if (!leaves_have_no_bitmap()) {
            return static_cast<size_t>(node_id);
        }
        const BFCTNodeLinks& links = node_links[static_cast<size_t>(node_id)];
        return links.child_count == 0 ? kNoBitmap : child_block_index(links.first_child);
    }
    // The node's bitmap, or null for a leaf when leaves use their entries.
    uint64_t* bitmap_of(idx_t node_id) {
        const size_t entry = bitmap_index(node_id);
        return entry == kNoBitmap ? nullptr : bitmap_arena.data() + entry * bitmap_words();
    }
    const uint64_t* bitmap_of(idx_t node_id) const {
        const size_t entry = bitmap_index(node_id);
        return entry == kNoBitmap ? nullptr : bitmap_arena.data() + entry * bitmap_words();
    }
    // Bitmap words per node, i.e. the stride of bitmap_arena.
    size_t bitmap_words() const {
        return static_cast<size_t>(attribute_schema.total_bitmap_words());
    }
    // Bin columns of a leaf block: one per numerical attribute when leaves
    // use their entries, else none.
    size_t leaf_bin_columns() const {
        return leaves_have_no_bitmap() ? static_cast<size_t>(attribute_schema.num_numerical()) : 0;
    }
    // Whether an SQ8 leaf keeps the SQ8 norm of its entries: only the L2 leaf scan
    // reads them (its expanded distance), so an inner-product index leaves them out.
    bool leaf_sq8_norms() const {
        return leaf_codec == BFCTLeafCodec::SQ8 && !is_ip();
    }
    // The partial dims of an SQ8 leaf block (partial_dims), or 0.
    size_t leaf_partial_dims() const {
        return leaf_codec == BFCTLeafCodec::SQ8 ? static_cast<size_t>(partial_dims) : 0;
    }
    // Lay `leaf` out for `n` zero-initialized entries of `dim` coordinates with
    // this tree's per-leaf sections (attribute columns, bins, SQ8 codes and
    // norms, partial norms). Every path that makes a leaf block goes through
    // here, so that a new section is added in one place.
    void reset_leaf_storage(BFCTLeafStorage& leaf, size_t n, size_t dim) const {
        leaf.reset(
                n,
                dim,
                static_cast<size_t>(attribute_schema.num_numerical()),
                static_cast<size_t>(attribute_schema.total_cat_words()),
                leaf_bin_columns(),
                leaf_codec == BFCTLeafCodec::SQ8,
                leaf_sq8_norms(),
                leaf_partial_dims(),
                is_ip(),
                attribute_schema.leaf_label_layout());
    }
    // Summary words per node, i.e. the stride of summary_arena (may be 0).
    size_t summary_words() const {
        return static_cast<size_t>(attribute_schema.num_summary_words());
    }
    // The node's summary words, or null when the schema has none.
    uint64_t* summary_of(idx_t node_id) {
        return summary_words() == 0
                ? nullptr
                : summary_arena.data() + static_cast<size_t>(node_id) * summary_words();
    }
    const uint64_t* summary_of(idx_t node_id) const {
        return summary_words() == 0
                ? nullptr
                : summary_arena.data() + static_cast<size_t>(node_id) * summary_words();
    }
    // Coarse words per node, i.e. the stride of coarse_arena (may be 0).
    size_t coarse_words() const {
        return static_cast<size_t>(attribute_schema.num_coarse_words());
    }
    // The node's coarse words, or null when the schema has none.
    uint64_t* coarse_of(idx_t node_id) {
        return coarse_words() == 0
                ? nullptr
                : coarse_arena.data() + static_cast<size_t>(node_id) * coarse_words();
    }
    const uint64_t* coarse_of(idx_t node_id) const {
        return coarse_words() == 0
                ? nullptr
                : coarse_arena.data() + static_cast<size_t>(node_id) * coarse_words();
    }

    // `metric` is METRIC_L2 or METRIC_INNER_PRODUCT; any other throws. K must
    // be >= 2 and max_leaf_size >= 1. d may be 0 only for an index that
    // read() fills in: build() and add_vector() require d >= 1.
    BFCTTree(int d, int K, int max_leaf_size, MetricType metric);

    // Configure the attributes. Only allowed while the index holds no tree
    // (before build(), or after reset()).
    void set_schema(const BFCTAttributeSchema& schema);
    void set_leaf_codec(BFCTLeafCodec codec);

    // Build the index with coordinates and attributes.
    // External IDs are assigned as 0..n-1 in input order.
    void build(idx_t n, const float* x, const float* num_attrs, const uint64_t* cat_masks);

    void set_kmeans_niter(int niter);
    void set_kmeans_algo(BFCTKmeansAlgo algo);

    // Split hysteresis factor; updates split_threshold / merge_threshold.
    void set_split_factor(float factor);

    // Inner-product metric: the share of the live entries sampled for sigma_u, in
    // (0, 1], at least kBFCTIPSigmaMinSample entries (build() and refresh_ip_sigma()).
    void set_ip_sigma_sample_ratio(float ratio);
    // Inner-product metric: estimate sigma_u^2 / r_u^2 of every node again from
    // the current live entries. The updates never do this by themselves: they keep
    // the ratios of the last estimate.
    void refresh_ip_sigma();
    // Inner-product metric: when add_vector repairs the index by itself. Every
    // field is >= 0; the policy is saved with the index.
    void set_ip_update_policy(const BFCTIPUpdatePolicy& policy);
    // Inner-product metric: rebuild now every capped subtree with at least min_entries_over_ceiling
    // entries above its ceiling (0: every capped subtree that holds entries), and return how
    // many were rebuilt. Needs the base vectors. Not during a search.
    size_t rebuild_ip_capped_subtrees(int64_t min_entries_over_ceiling = 1);
    // Inner-product metric with SQ8: grow the range now over the added entries it
    // clips and encode every entry again. False when no entry is clipped: nothing
    // changes. Needs the base vectors. Not during a search.
    bool grow_ip_sq8_range();
    BFCTIPMaintenanceStatus get_ip_maintenance_status() const;

    // Replace the attribute entry of one vector. Unknown or removed IDs are
    // ignored.
    void update_attribute(idx_t vector_id, const float* num_attrs, const uint64_t* cat_masks);

    // Replace the attribute entries of `count` vectors (entry i of num_attrs /
    // cat_masks belongs to vector_ids[i]). Every entry is validated before
    // anything is modified, and the affected bitmaps are rebuilt once.
    void update_attributes_batch(
            const idx_t* vector_ids,
            const float* num_attrs,
            const uint64_t* cat_masks,
            size_t count);

    // --- Dynamic vector insertion / deletion ---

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
    bool has_vector(idx_t vector_id) const;
    // Current attribute entry of a live vector (throws if absent). out_num
    // receives num_numerical() floats, out_cat total_cat_words() words; either
    // may be null when the schema has no attribute of that kind.
    void get_attributes(idx_t vector_id, float* out_num, uint64_t* out_cat) const;

    // Return lightweight index diagnostics without allocator overhead.
    BFCTIndexStats get_index_stats() const;

    // Verify the structural invariants of the arena layout and throw on the
    // first violation. Intended for tests and debugging after a sequence of
    // dynamic updates; the cost is linear in the number of slots.
    //
    // Checks: the arenas are as long as `nodes`; every internal node's children
    // are the contiguous range [first_child, first_child + child_count) and
    // point back at it; the root has no parent and every other reachable node
    // has one; the K-wide child blocks and the free list partition every slot
    // exactly once; `vector_to_loc` points at a live slot of a real leaf; and
    // every bitmap equals a full rebuild from the leaves (a leaf's bitmap
    // encodes exactly its live entries, an internal node's is the OR of its
    // children's, a slot outside the tree is all zero), and every summary
    // word equals the summary of its node's bitmap. With leaves tested from
    // their entries: the root is slot 0 and child blocks start at 1 + bK, an
    // internal node's bitmap is the OR of its children's (a leaf child's
    // encoded from its entries), bitmaps no internal node owns are zero, a
    // leaf's summary is that of its entries, and every bin column entry is the
    // bin of its entry's value (kBFCTDeadBin for a tombstone). read() runs the
    // structural checks only.
    void check_tree_invariants() const;

    // Evaluate the node pruning test node_satisfies_dnf() on every node slot
    // (the leaf entry test on a leaf without a bitmap) and write 1 (may contain
    // a match) or 0 (pruned) to out[slot]. `out` must hold
    // get_index_stats().allocated_node_slots entries. Free slots have an
    // all-zero bitmap (or no entries) and report 0 unless `pred` has no terms.
    // With `use_summary` the test starts from the bitmap summary as the
    // search does; without it, it reads the bitmap (or the entries) only. For
    // tests of the bitmap kernels, the summary and the leaf entry test; the
    // search never calls this.
    void node_filter_mask(
            const BFCTDNFPredicate& pred,
            uint8_t* out,
            bool use_summary = true) const;

    // Evaluate the leaf filter of evaluate_leaf_node() on every leaf entry and
    // write, for each external ID, 1 if the vector is live and satisfies
    // `pred` exactly, 0 otherwise. `out` must hold get_next_external_id()
    // entries. For tests of the SIMD leaf mask kernels; the search never
    // calls this.
    void vector_filter_mask(const BFCTDNFPredicate& pred, uint8_t* out) const;

    // Run the node test of the search (node_filter_mask with use_summary) on
    // every node of the label-bin model and count the nodes it passes without
    // a live entry that satisfies `pred` exactly (vector_filter_mask). For
    // research (J_model of the label bins against the tree); the search never
    // calls this.
    BFCTNodeFalsePositives count_node_false_positives(const BFCTDNFPredicate& pred) const;
    // The nodes of the label-bin model in preorder (whose sizes
    // build() gives BFCTAttributeSchema::train_label_bins): every node reachable from
    // the root but the root, or the root alone when it has no children (empty
    // without a root).
    std::vector<idx_t> label_model_nodes() const;

    // --- Filtered search ---
    //
    // `predicates` holds `predicate_count` pointers: either 1 (shared by every
    // query) or n (one per query). Any other count throws.

    void search(
        idx_t n,
        const float* x,
        idx_t k,
        float* distances,
        idx_t* labels,
        const BFCTDNFPredicate* const* predicates,
        size_t predicate_count,
        const BFCTSearchParams& params,
        BFCTSearchStats* stats = nullptr
    ) const;

    // Save/load the index to/from a file. read() finishes with
    // check_tree_invariants(), so a structurally corrupted file throws.
    // write() refuses an SQ8 index whose parameters are not trained yet
    // (set_leaf_codec(SQ8) without build()): the file has no trained flag.
    // It refuses quantile bins without edges for the same reason.
    void write(const char* fname) const;
    void read(const char* fname);
    void write_impl(std::ostream& os) const;
    // A failed read leaves the index as it was (read_impl reads into a new
    // tree and moves it in at the end). The cost: while reading into an index
    // that already holds a tree, both trees are in memory, so the peak is
    // about the old tree's size plus the new one's.
    void read_impl(std::istream& is);
    // Restore leaf-local coordinates after read(), once. Throws on an index
    // that already holds them (after build(), or a second call). `x` is indexed by external
    // ID and must hold get_next_external_id() entries.
    void attach_base_vectors(idx_t n, const float* x);

    void reset();
    void reconstruct(idx_t key, float* recons) const;

protected:
    // Throw unless K >= 2 and max_leaf_size >= 1 (and d >= 1 with
    // `require_dim`). Called by the constructor, build() and add_vector()
    // before they change anything. read() checks the file's values itself
    // (read_parameters), with messages that name the file.
    void check_tree_shape(bool require_dim) const;
    // Recompute derived thresholds from max_leaf_size and split_factor.
    void refresh_split_thresholds();
    // refresh_split_thresholds() if max_leaf_size or split_factor (public
    // fields) changed since the thresholds were derived. Called by
    // add_vector() and remove_vector() before they split or merge.
    void sync_split_thresholds();
    // Recompute centroid / sum_sq_dev / total_vectors of a leaf from its live
    // vectors, and of an internal node from its children.
    void recompute_node_statistics(idx_t node_id);
    // Recompute a node bitmap in place from its own contents (no propagation).
    void recompute_node_bitmap(idx_t node_id);

private:
    // True while build() clusters the tree: the bitmap and summary arenas are then
    // neither grown nor cleared, because nothing reads or writes them before
    // build_bitmaps_bottom_up(). build() sizes them once afterwards, headroom
    // included, which spares the copies of the widest arena.
    bool defer_bitmap_arenas = false;

    // A leaf cluster_node / cluster_node_ip has made: the entries it will hold.
    struct PendingLeaf {
        idx_t node_id;
        std::vector<idx_t> entries;
    };
    // The leaves are filled after the recursion, by fill_pending_leaves(): then
    // every child block is claimed, and the leaves fill in parallel. The entries
    // are taken by value: a leaf moves them into its PendingLeaf, an internal node
    // frees them once it has split them into its children's groups.
    void cluster_node(
            idx_t node_id,
            std::vector<idx_t> parent_vectors,
            const float* x,
            const float* num_attrs,
            const uint64_t* cat_masks,
            std::vector<PendingLeaf>& leaves);
    // fill_leaf_from_inputs() for each of `leaves`, in parallel; empties `leaves`.
    void fill_pending_leaves(
            std::vector<PendingLeaf>& leaves,
            const float* x,
            const float* num_attrs,
            const uint64_t* cat_masks,
            const idx_t* vector_ids);
    // Make `node_id` a leaf holding `entries` (entry r of x, num_attrs and cat_masks,
    // external ID vector_ids[r], or r itself without vector_ids).
    void fill_leaf_from_inputs(
            idx_t node_id,
            const std::vector<idx_t>& entries,
            const float* x,
            const float* num_attrs,
            const uint64_t* cat_masks,
            const idx_t* vector_ids);

    // --- Inner-product metric ---

    // The input entries of cluster_node_ip.
    struct IPInputs {
        const float* x;
        const float* num_attrs;
        const uint64_t* cat_masks;
        const float* norms;   // |x| per entry
        const idx_t* vector_ids; // external ID per entry; null when it is the entry
    };
    // cluster_node for the inner product: spherical k-means, norm steps at
    // depth 1 (at every level with `rebuild`). A node with `capped` gets a ceiling.
    void cluster_node_ip(
            idx_t node_id,
            std::vector<idx_t> entries, // by value, as in cluster_node
            const IPInputs& in,
            int depth,
            bool capped,
            bool rebuild,
            std::vector<PendingLeaf>& leaves);
    // Cluster labels of m entries by k-means (BFCTTree::K clusters): entry i is row
    // rows[i] of x, or row i without rows. Only the training sample is copied.
    void l2_kmeans_labels(size_t entry_count, const float* x, const idx_t* rows, idx_t* labels) const;
    // Make `node_id` an internal node over a new child block, of which it uses
    // the first `child_count` slots. Returns the first slot.
    idx_t claim_child_block(idx_t node_id, size_t child_count);
    // Cluster labels of m entries by spherical k-means of their unit vectors: entry i
    // is row r = rows[i] of x (r = i without rows), of norm norms[r]. The unit vectors
    // are made for the training sample and, one at a time, for the assignment.
    void ip_kmeans_labels(size_t entry_count, const float* x, const idx_t* rows, const float* norms, idx_t* labels) const;
    // What split_leaf needs to know about the live entries of a leaf.
    struct IPLeafSplit {
        std::vector<double> ln_norms; // per entry
        double log_norm_max = 0.0;          // the largest of them
        int depth = 0;                // of the leaf
        bool norm_split = false;      // the children are norm steps
    };
    // Decide how leaf `leaf_id` splits, and label its m entries `x` accordingly.
    IPLeafSplit ip_label_leaf_split(idx_t leaf_id, size_t entry_count, const float* x, idx_t* labels) const;
    // Set the fields of a new child of a split leaf: `step` is its cluster, and
    // `entries` are the entries of `plan` it holds.
    void ip_init_split_child(
            idx_t child_id,
            idx_t leaf_id,
            const IPLeafSplit& plan,
            int step,
            const std::vector<size_t>& entries);
    // The split leaf itself, when its children are norm steps.
    void ip_finish_norm_split(idx_t leaf_id, const IPLeafSplit& plan);
    // An entry was added above the ceiling of capped subtree `over_node`: count it, and
    // rebuild the capped subtree when the policy says so. Returns whether it was rebuilt.
    bool ip_note_entry_over_ceiling(idx_t over_node);
    // Children were merged back into `parent_id`, now a leaf holding `live_entries`
    // entries; `top_step_ceiling` is the ceiling its first child had.
    void ip_finish_merge(idx_t parent_id, size_t live_entries, float top_step_ceiling);
    // Update the derived fields of a node from its statistics and its sigma_sq_ratio.
    void refresh_ip_node(idx_t node_id);
    // Estimate sigma_sq_ratio of every node from the current live entries, and refresh them.
    void estimate_ip_spreads();
    // Greedy descent by each node's rule. *over_node: the capped subtree whose ceiling
    // the entry exceeds, or -1.
    idx_t descend_to_leaf_ip(const float* x, float ln_norm, idx_t* over_node) const;
    // Build the subtree of a capped subtree again from its live entries, by norm steps from
    // its new largest norm. Its entries are the same, so the ancestors do not change.
    void rebuild_ip_capped_subtree(idx_t node_id);
    // Note an added entry in the SQ8 range statistics, and grow the range when
    // the policy says that too many entries are clipped.
    void ip_track_sq8_range(const float* x);
    // Whether the codec's range clips this entry by more than one step.
    bool ip_sq8_clips(const float* x) const;
    // Take an entry being removed out of the counts of the repairs: the capped subtree over
    // `leaf_id`, and the entries the SQ8 range clips.
    void ip_forget_removed_entry(idx_t leaf_id, const float* x);
    // Release the child blocks of the subtree below `node_id`.
    void release_subtree_blocks(idx_t node_id);
    // Part of check_tree_invariants().
    void check_ip_invariants(const std::vector<uint8_t>& reached) const;
    void build_bitmaps_bottom_up(idx_t node_id);
    void compute_node_statistics_bottom_up(idx_t node_id);
    // Call `visit` on every node of the subtree of `node_id`, each after its
    // children: on the leaves in parallel (a leaf's visit must touch only the
    // leaf's own records), then on the internal nodes in post-order.
    void visit_bottom_up(idx_t node_id, const std::function<void(idx_t)>& visit);
    // The sections of an index file, in file order (Serialization.cpp).
    void write_header(std::ostream& f) const;
    void write_parameters(std::ostream& f) const;
    void write_attribute_schema(std::ostream& f) const;
    void write_nodes(std::ostream& f) const;
    // The body of read_impl(), on the fresh tree it reads into.
    void read_into(std::istream& f);
    // Throws unless the file is of the current version.
    void read_header(std::istream& f);
    void read_parameters(std::istream& f);
    void read_attribute_schema(std::istream& f);
    // The bin table of numerical attribute `attr_idx` of `schema`, after
    // its spec.
    static void read_bin_table(std::istream& f, BFCTAttributeSchema& schema, int attr_idx);
    // The label bins of a categorical attribute of `num_categories`
    // labels, which this adds to `schema` as attribute `attr_idx`.
    static void read_label_bins(std::istream& f, BFCTAttributeSchema& schema, int attr_idx, int num_categories);
    void read_node_arenas(std::istream& f);
    void read_node_records(std::istream& f);
    void read_free_blocks(std::istream& f);
    // Rebuild vector_to_loc from the leaves, which the file holds it in.
    void rebuild_vector_locations();
    // Derive what the file does not hold, once the structure has been verified.
    void derive_after_read(const std::vector<uint8_t>& reached);

    // The parts of get_index_stats().
    void accumulate_payload_bytes(BFCTIndexStats& stats) const;
    void accumulate_tree_shape(BFCTIndexStats& stats) const;
    void accumulate_serialized_bytes(BFCTIndexStats& stats) const;

    // The two halves of check_tree_invariants(). The structural check fills
    // `reached` (1 for the slots reachable from the root); read() runs only
    // this half.
    void check_tree_structure(std::vector<uint8_t>& reached) const;
    void check_bitmap_invariants(const std::vector<uint8_t>& reached) const;

    // --- Word-level bitmap maintenance ---
    //
    // One entry changes at most a few bitmap words (see
    // BFCTAttributeSchema::for_each_attribute_word), so the dynamic updates never
    // touch a node's full bitmap_words() width: they recompute only the words
    // a changed entry can affect, and stop climbing as soon as no word changes.
    // The result is bit-identical to rebuilding every bitmap from the leaves,
    // which check_tree_invariants() verifies.

    // Recompute the listed words of a leaf's bitmap from its live entries.
    // `words` must be sorted and unique; on return it holds only the words
    // whose value changed (still sorted).
    void refresh_leaf_words(idx_t leaf_id, std::vector<uint32_t>& words);
    // `words` are the words of `node_id` that just changed. Recompute each of
    // them in the ancestors as the OR of the children's words, drop the ones
    // that did not change, and stop when none is left.
    void propagate_words_up(idx_t node_id, std::vector<uint32_t>& words);

    // --- Bitmap summary maintenance ---
    //
    // Every path that writes bitmap words also updates the summary bits of
    // the buckets holding them; check_tree_invariants() verifies that each
    // summary equals the summary of its node's bitmap.

    // Recompute the node's whole summary from its bitmap.
    void refresh_node_summary(idx_t node_id);
    // `words` of a leaf just changed: recompute the summary bits of their
    // buckets from the leaf's bitmap.
    void refresh_leaf_summary(idx_t leaf_id, const std::vector<uint32_t>& words);
    // `words` of an internal node just changed: recompute the summary bits of
    // their buckets from the word itself or the children's summaries.
    void refresh_internal_summary(idx_t node_id, const std::vector<uint32_t>& words);

    // --- Leaves without a bitmap (BFCTAttributeSchema::leaves_have_no_bitmap,
    //     ---
    //
    // A leaf's bitmap would be the OR of its live entries' sparse bitmaps. These
    // compute what it would hold from the entries (the bin columns and the label
    // columns; tombstones have dead bins and are skipped).

    // Word `word` of the leaf's bitmap.
    uint64_t leaf_entries_word(const BFCTLeafStorage& leaf, uint32_t word) const;
    // The bitmap words of categorical attribute `attr_idx` with label bins
    // that the leaf's live entries set: the bins of the union of their labels
    // (f(A u B) = f(A) u f(B), so each label is looked up once). Returns
    // attr_words(attr_idx) words in a buffer kept per thread, valid until the
    // next call.
    const uint64_t* leaf_label_bin_words(const BFCTLeafStorage& leaf, int attr_idx) const;
    // OR the leaf's bitmap into `bitmap` (bitmap_words() words).
    void or_leaf_entries(const BFCTLeafStorage& leaf, uint64_t* bitmap) const;
    // Whether bucket `bucket` of attribute `attr_idx` of the leaf's bitmap
    // holds a bit, i.e. its summary bit. For a label-bin attribute,
    // `label_bins` may pass leaf_label_bin_words(leaf, attr_idx) already
    // computed, so that a caller asking about several buckets encodes the
    // leaf once; null computes it here.
    bool leaf_entries_bucket_any(
            const BFCTLeafStorage& leaf,
            int attr_idx,
            int bucket,
            const uint64_t* label_bins = nullptr) const;
    // The leaf's summary words.
    void summarize_leaf_entries(const BFCTLeafStorage& leaf, uint64_t* summary) const;
    // Rebuild the coarse words of attribute `attr_idx` (kLeafCoarseWords) in
    // `entry`, a leaf's coarse words, from its entries; no-op for an attribute
    // without coarse words.
    void coarsen_leaf_entries(const BFCTLeafStorage& leaf, int attr_idx, uint64_t* entry) const;
    // Rebuild every coarse word of leaf `leaf_id` from its entries (no-op when
    // the schema has none).
    void coarsen_leaf(idx_t leaf_id);
    // OR words `words` (sorted) of a node's bitmap, whether it is stored or a
    // leaf's, into values[0 .. words.size()). A leaf's label-bin attribute is
    // encoded once for all its words.
    void or_node_words(idx_t node_id, const std::vector<uint32_t>& words, uint64_t* values) const;
    // Zero the bitmap of the child block starting at `first_child`
    // (a block is claimed by a new parent or released).
    void clear_child_block_bitmap(idx_t first_child);
    // The bins of a validated entry, into `bins` (num_numerical() entries),
    // when the leaves have bin columns; null otherwise, for set_entry & co.
    const uint32_t* input_bins(const float* num_attrs, uint32_t* bins) const;

    // Throw unless the schema is configured and the attribute pointers match it.
    void check_attribute_inputs(
            const float* num_attrs,
            const uint64_t* cat_masks,
            const char* caller) const;
    // Throw unless `predicates` is a valid 1-or-n pointer array for this index.
    void check_predicates(
            idx_t n,
            const BFCTDNFPredicate* const* predicates,
            size_t predicate_count) const;
    // Throw unless each label condition of `p` has the same labels in
    // cat_masks and cat_label_ranges (check_predicates; the leaf filter reads
    // the one of the attribute's label_storage).
    void check_label_conditions(const BFCTDNFPredicate& p, size_t predicate_idx) const;

    // --- Node slot management ---
    //
    // Children are always allocated K at a time so that the siblings of a node
    // occupy a contiguous ID range: that is what makes the arenas worth having,
    // because scoring the children of a node then walks three contiguous
    // blocks instead of K scattered ones. A split uses the first `m <= K`
    // slots of its block and leaves the rest zeroed and unreachable; a merge
    // returns the whole block. Demand and supply therefore have the same shape
    // and the free list never fragments.
    idx_t allocate_root_slot();          // the root owns one slot of its own
    idx_t allocate_child_block();        // K contiguous slots; returns the first
    void release_child_block(idx_t first_child);
    // Reset one slot to the empty state (no children, zero centroid / bitmap).
    void clear_node_slot(idx_t node_id);
    // Grow every arena to nodes.size() entries.
    void resize_arenas_to_nodes();

    // Reserve room in every node arena for node_count nodes plus the
    // headroom (1 / kNodeHeadroomDivisor, at least one child block). Keeps
    // the contents; on empty arenas (read()) nothing is copied.
    void reserve_node_headroom(size_t node_count);
    // The same for vector_to_loc and id_count external IDs.
    void reserve_id_headroom(size_t id_count);
    // Recompute BFCTNodeLinks::mean_sq_radius from the node's current statistics.
    void refresh_node_mean_sq_radius(idx_t node_id);
    // Greedy descent from the root to the leaf whose centroid is nearest to x.
    idx_t descend_to_leaf(const float* x) const;
    // Walk from `node_id` up to the root, applying the incremental (Welford)
    // update for one inserted / removed vector.
    void propagate_statistics_up(idx_t node_id, const float* x, bool inserted);
    // OR the sparse bitmap of one entry ((word, bits) pairs; consumed) into the
    // bitmaps of `node_id` and its ancestors. A pair already present in a node
    // is present in every ancestor too, so it is dropped there, and the walk
    // stops when no pair is left.
    void propagate_new_bits_up(
            idx_t node_id,
            std::vector<std::pair<uint32_t, uint64_t>>& entry_words);
    // Split an oversized leaf into up to K children. No-op when the leaf cannot
    // be split (too few live vectors, or degenerate clustering).
    void split_leaf(idx_t leaf_id);
    // The body of update_attributes_batch, once every entry has been checked
    // (update_attribute checks its one entry itself).
    void apply_attribute_updates(
            const idx_t* vector_ids,
            const float* num_attrs,
            const uint64_t* cat_masks,
            size_t count);
    // The body of add_vector, once the vector and its attributes have passed
    // every check of add_vector (add_vectors checks the whole batch at once).
    // `ip_ln_x` is ln |x| with the inner product, else unused.
    idx_t insert_checked_vector(const float* x, const float* num_attrs, const uint64_t* cat_masks, float ip_ln_x);
    // Absorb the children of `parent_id` back into it when they are all leaves
    // and the subtree has shrunk below merge_threshold. Physically drops
    // tombstones.
    void try_merge_children(idx_t parent_id);
};

} // namespace faiss

#endif // FAISS_IMPL_BFCT_TREE_H
