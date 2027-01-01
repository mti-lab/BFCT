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
#include <fstream>
#include <limits>

#include <faiss/impl/FaissAssert.h>
#include <faiss/impl/bfct/TreeHelpers-inl.h>

namespace faiss {

using namespace bfct_internal;

namespace {

// The format is the sequence of sections that the write_* functions below
// produce, in file order (BFCTTree::write_header and the ones after it). Only
// the current version is written and read: every index writes every section,
// whatever it holds, and a file of any other version is rejected with a
// message to rebuild it. A change to the format bumps kBFCTSerializationVersion and drops the
// reading of the previous version rather than keeping it.
constexpr uint32_t kBFCTSerializationVersion = 23;

static_assert(sizeof(idx_t) == sizeof(int64_t), "BFCT serializes idx_t as int64");

template <typename T>
void write_pod(std::ostream& f, const T& value) {
    f.write(reinterpret_cast<const char*>(&value), sizeof(T));
}

template <typename T>
void write_array(std::ostream& f, const T* data, size_t count) {
    if (count > 0) {
        f.write(reinterpret_cast<const char*>(data), count * sizeof(T));
    }
}

template <typename T>
void read_pod(std::istream& f, T& value) {
    f.read(reinterpret_cast<char*>(&value), sizeof(T));
}

template <typename T>
void read_array(std::istream& f, T* data, size_t count) {
    if (count > 0) {
        f.read(reinterpret_cast<char*>(data), count * sizeof(T));
    }
}

void check_stream(const std::istream& f, const char* msg) {
    if (f.fail() || f.bad()) {
        FAISS_THROW_MSG(msg);
    }
}

// Read the label lists of a leaf of `local` entries into `leaf` (reset,
// its entries written without labels). `word_attr` gives the attribute of each
// label word. A label ID must name a label of its attribute: a padding bit past
// num_categories would be looked up past label_to_bin (label bins), or show up
// as a label no entry can hold. The other checks are set_label_lists'. The
// offsets are checked before the entries are read (offsets[0] == 0, and each
// list at most `local` entries), so a corrupted offset cannot make this
// allocate more than the lists can hold: key_count * local entries.
void read_leaf_label_lists(
        std::istream& f,
        const BFCTAttributeSchema& schema,
        const std::vector<int>& word_attr,
        size_t local,
        BFCTLeafStorage& leaf) {
    uint32_t key_count = 0;
    read_pod(f, key_count);
    check_stream(f, "Failed to read BFCT leaf label lists");
    FAISS_THROW_IF_NOT_MSG(
            key_count <= 64 * word_attr.size() && (key_count == 0 || local > 0),
            "BFCT index file has an invalid leaf label count");
    std::vector<uint32_t> keys(key_count);
    std::vector<uint32_t> offsets(static_cast<size_t>(key_count) + 1);
    read_array(f, keys.data(), keys.size());
    read_array(f, offsets.data(), offsets.size());
    check_stream(f, "Failed to read BFCT leaf label lists");
    // Without this, offsets[0] (the only offset when key_count == 0) could be
    // anything and offsets.back() would size `entries` from it.
    FAISS_THROW_IF_NOT_MSG(offsets[0] == 0, "BFCT leaf label lists have invalid offsets");
    for (size_t k = 0; k < key_count; ++k) {
        const uint32_t word = keys[k] / 64;
        FAISS_THROW_IF_NOT_MSG(word < word_attr.size(), "BFCT index file has an out-of-range leaf label");
        const int attr = word_attr[word];
        const int first_word = schema.spec(attr).value_slot;
        schema.validate_label(attr, static_cast<int>(64 * (word - static_cast<uint32_t>(first_word)) + keys[k] % 64));
        FAISS_THROW_IF_NOT_MSG(
                offsets[k + 1] > offsets[k] && offsets[k + 1] - offsets[k] <= local,
                "BFCT leaf label lists have invalid offsets");
    }
    std::vector<uint32_t> entries(offsets.back());
    read_array(f, entries.data(), entries.size());
    check_stream(f, "Failed to read BFCT leaf label lists");
    leaf.set_label_lists(std::move(keys), std::move(offsets), std::move(entries));
}

} // anonymous namespace

void BFCTTree::write_impl(std::ostream& f) const {
    if (nodes.size() > std::numeric_limits<uint32_t>::max()) {
        FAISS_THROW_MSG("BFCT index has too many nodes to serialize");
    }
    // The file records SQ8 min/scale but no trained flag, and read() marks
    // them trained. Untrained parameters (an SQ8 index constructed but
    // not built) are all zero and would come back as trained, letting the
    // reloaded index accept inserts that add_vector() refuses here. All-zero
    // scales cannot tell the two states apart (a constant build is trained
    // with scale 0), so the untrained state is refused at write time.
    FAISS_THROW_IF_NOT_MSG(
            leaf_codec != BFCTLeafCodec::SQ8 || sq8.trained,
            "SQ8 leaf codec requires build() with base vectors before write");
    // The same for the bin tables of quantile and label bins: a file holds
    // trained ones only.
    FAISS_THROW_IF_NOT_MSG(
            attribute_schema.bins_trained(),
            "the bin tables of quantile / label bins are learned by build(): build the index before write");
    write_header(f);
    write_parameters(f);
    write_attribute_schema(f);
    write_nodes(f);

    // --- Free child blocks (block starts; every block is K slots wide) ---
    write_pod(f, static_cast<uint32_t>(free_child_blocks.size()));
    write_array(f, free_child_blocks.data(), free_child_blocks.size());

    if (f.fail()) {
        FAISS_THROW_MSG("Failed while writing BFCT index data to stream");
    }
}

void BFCTTree::write_header(std::ostream& f) const {
    write_pod(f, d);
    write_pod(f, static_cast<int64_t>(ntotal));
    write_pod(f, is_trained);
    write_pod(f, static_cast<int>(metric_type));
    write_pod(f, kBFCTSerializationVersion);
}

void BFCTTree::write_parameters(std::ostream& f) const {
    write_pod(f, static_cast<int32_t>(K));
    write_pod(f, static_cast<int32_t>(max_leaf_size));
    write_pod(f, static_cast<int32_t>(kmeans_niter));
    write_pod(f, split_factor);
    write_pod(f, static_cast<uint8_t>(leaf_codec));
    if (leaf_codec == BFCTLeafCodec::SQ8) {
        write_array(f, sq8.min.data(), sq8.min.size());
        write_array(f, sq8.scale.data(), sq8.scale.size());
    }
    write_pod(f, static_cast<uint8_t>(0)); // the unused byte after the codec
    if (is_ip()) {
        write_pod(f, ip_sigma_sample_ratio);
        write_pod(f, ip_update_policy.ceiling_rebuild_divisor);
        write_pod(f, ip_update_policy.ceiling_rebuild_min_entries);
        write_pod(f, ip_update_policy.sq8_range_divisor);
        write_pod(f, ip_update_policy.sq8_range_min_entries);
        if (leaf_codec == BFCTLeafCodec::SQ8) {
            write_pod(f, ip_sq8_clipped_entries);
            if (ip_sq8_clipped_entries > 0) {
                write_array(f, ip_sq8_seen_lo.data(), ip_sq8_seen_lo.size());
                write_array(f, ip_sq8_seen_hi.data(), ip_sq8_seen_hi.size());
            }
        }
    }
    write_pod(f, static_cast<int32_t>(partial_dims)); // 0 without partial norms
    write_pod(f, static_cast<uint8_t>(kmeans_algo));
}

void BFCTTree::write_attribute_schema(std::ostream& f) const {
    // The derived layout fields are recomputed on read.
    write_pod(f, static_cast<uint32_t>(attribute_schema.size()));
    for (size_t attr_idx = 0; attr_idx < attribute_schema.size(); ++attr_idx) {
        const BFCTAttributeSpec& spec = attribute_schema.spec(static_cast<int>(attr_idx));
        write_pod(f, static_cast<uint8_t>(spec.kind));
        write_pod(f, spec.min_val);
        write_pod(f, spec.max_val);
        write_pod(f, static_cast<int32_t>(spec.bins));
        write_pod(f, static_cast<int32_t>(spec.num_categories));
        write_pod(f, static_cast<uint8_t>(spec.value_type));
        write_pod(f, spec.int_min);
        write_pod(f, spec.int_max);
        // The binning of a numerical attribute and its bins - 1 edges, or
        // the label bins of a categorical one (label_bins, label_binning,
        // label_prior, all 0 for one bit per label), its label storage and
        // the label -> bin table.
        if (spec.kind == BFCTAttrKind::Numerical) {
            write_pod(f, static_cast<uint8_t>(spec.binning));
            if (spec.binning == BFCTBinning::Uniform) continue;
            if (spec.value_type == BFCTValueType::Int32) {
                const std::vector<int32_t>& edges = attribute_schema.int32_edges(static_cast<int>(attr_idx));
                write_array(f, edges.data(), edges.size());
            } else {
                const std::vector<float>& edges = attribute_schema.numerical_edges(static_cast<int>(attr_idx));
                write_array(f, edges.data(), edges.size());
            }
        } else {
            write_pod(f, static_cast<int32_t>(spec.label_bins));
            write_pod(f, static_cast<uint8_t>(spec.label_binning));
            write_pod(f, static_cast<uint8_t>(spec.label_prior));
            write_pod(f, static_cast<uint8_t>(spec.label_storage));
            if (spec.label_bins > 0) {
                const std::vector<uint32_t>& table = attribute_schema.label_to_bin(static_cast<int>(attr_idx));
                write_array(f, table.data(), table.size());
            }
        }
    }

    // The layout of the bitmap arena and the leaves. It follows from
    // the schema and kNoLeafBitmapMinTotalWords, which another version of
    // BFCT may set otherwise, so it is recorded for read() to check rather
    // than trusted.
    write_pod(f, static_cast<uint8_t>(leaves_have_no_bitmap() ? 1 : 0));

    write_pod(f, static_cast<int64_t>(root_id));
    write_pod(f, static_cast<int64_t>(next_external_id));
}

void BFCTTree::write_nodes(std::ostream& f) const {
    // The three arenas are written in bulk, then the per-node records. Leaf
    // coordinates are intentionally omitted; they are re-attached with
    // attach_base_vectors() after read(). Freed slots are zeroed in memory, so
    // they need no special treatment here.
    const size_t words = bitmap_words();
    const size_t num_numeric = static_cast<size_t>(attribute_schema.num_numerical());
    const size_t label_words = static_cast<size_t>(attribute_schema.total_cat_words());
    const size_t node_count = nodes.size();
    // The numerical attributes are column-major in memory (BFCTLeafStorage)
    // but stay row-major on disk, so that part of the format does not depend
    // on the in-memory layout. Entries are transposed through this buffer.
    // The labels are written as the leaf holds them: the bit columns of the
    // Bitmap attributes, then the inverted lists of the others.
    const size_t label_columns = static_cast<size_t>(attribute_schema.num_label_columns());
    const bool label_lists = label_words > label_columns;
    std::vector<float> num_values;
    write_pod(f, static_cast<uint32_t>(node_count));
    write_array(f, node_links.data(), node_count);
    write_array(f, centroid_arena.data(), node_count * static_cast<size_t>(d));
    // One entry per node, or per child block when the leaves are tested from
    // their entries: the arena as it is.
    write_array(f, bitmap_arena.data(), bitmap_count_for(node_count) * words);
    for (size_t node_id = 0; node_id < node_count; ++node_id) {
        const BFCTNode& node = nodes[node_id];
        write_pod(f, static_cast<int64_t>(node.parent));
        write_pod(f, static_cast<int64_t>(node.total_vectors));
        write_pod(f, node.sum_sq_dev);
        if (is_ip()) {
            // centroid_norm and the arena's score term are derived.
            const BFCTIPNode& ip = ip_nodes[node_id];
            write_pod(f, ip.sigma_sq_ratio);
            write_pod(f, ip.log_norm_max);
            write_pod(f, ip.log_norm_ceiling);
            write_pod(f, ip.step);
            write_pod(f, ip.entries_over_ceiling);
            write_pod(f, ip.norm_split);
        }
        if (node_links[node_id].child_count == 0) {
            const size_t local = node.leaf.size();
            num_values.resize(local * num_numeric);
            for (size_t i = 0; i < local; ++i) {
                node.leaf.get_attrs(i, num_numeric > 0 ? &num_values[i * num_numeric] : nullptr, nullptr);
            }
            write_pod(f, static_cast<uint32_t>(local));
            write_array(f, node.leaf.ids_data(), local);
            write_array(f, num_values.data(), local * num_numeric);
            for (size_t c = 0; c < label_columns; ++c) {
                // Column c: the word of each entry (tombstones included).
                write_array(f, node.leaf.label_column(c), local);
            }
            if (label_lists) {
                // The label IDs, the key_count + 1 offsets of their lists
                // (the single offset 0 without lists) and the entries.
                const size_t key_count = node.leaf.label_key_count();
                write_pod(f, static_cast<uint32_t>(key_count));
                write_array(f, node.leaf.label_keys_data(), key_count);
                if (key_count == 0) {
                    write_pod(f, static_cast<uint32_t>(0));
                } else {
                    write_array(f, node.leaf.label_offsets_data(), key_count + 1);
                }
                write_array(f, node.leaf.label_entries_data(), node.leaf.label_entry_count());
            }
            write_array(f, node.leaf.deleted_data(), local);
            if (leaf_codec == BFCTLeafCodec::SQ8 && local > 0) {
                // The codes of every entry (tombstones included).
                FAISS_THROW_IF_NOT_MSG(
                        node.leaf.has_codes() && node.leaf.dim() == static_cast<size_t>(d),
                        "SQ8 leaf codes are missing");
                write_array(f, node.leaf.codes_data(), local * static_cast<size_t>(d));
                if (partial_dims > 0) {
                    // The two partial norms of every entry, as kept in memory.
                    FAISS_THROW_IF_NOT_MSG(
                            node.leaf.partial_norms() != nullptr &&
                                    node.leaf.partial_dims() == static_cast<size_t>(partial_dims),
                            "BFCT leaf partial norms are missing");
                    write_array(f, node.leaf.partial_norms(), 2 * local);
                }
            }
        }
    }
}

void BFCTTree::write(const char* fname) const {
    std::ofstream f(fname, std::ios::binary);
    if (!f.is_open()) {
        FAISS_THROW_MSG("Could not open file for writing BFCT index");
    }
    write_impl(f);
}

void BFCTTree::attach_base_vectors(idx_t n, const float* x) {
    if (n < 0) {
        FAISS_THROW_MSG("attach_base_vectors received negative vector count");
    }
    if (n > 0 && x == nullptr) {
        FAISS_THROW_MSG("attach_base_vectors requires non-null pointer when n > 0");
    }
    // Only after read(): an index that already holds its coordinates (built,
    // or attached once) would take vectors other than those its centroids and
    // codes were made from. An empty tree holds nothing either way.
    FAISS_THROW_IF_NOT_MSG(
            !has_leaf_coordinates || root_id == -1,
            "attach_base_vectors: the index already holds its base vectors (call it once, after read())");
    if (n != next_external_id) {
        FAISS_THROW_FMT(
                "attach_base_vectors count mismatch: expected %" PRId64
                " entries (one per allocated external ID), got n=%" PRId64,
                static_cast<int64_t>(next_external_id),
                static_cast<int64_t>(n));
    }
    // Redistribute the base vectors into the leaves that own them. Slots of
    // removed vectors are refilled too so that a later merge or split sees a
    // fully populated coordinate array. Each node is its own, so the nodes go
    // in parallel; an exception must not leave the OpenMP region, so the first
    // one is rethrown after it (the leaves are then partly filled, as a throw
    // midway through a serial loop would leave them, and the index should not
    // be used).
    std::exception_ptr error;
#pragma omp parallel for schedule(dynamic, 16) if (nodes.size() > 64)
    for (size_t node_id = 0; node_id < nodes.size(); ++node_id) {
        try {
            BFCTNode& node = nodes[node_id];
            if (node_links[node_id].child_count != 0) {
                node.leaf.clear();
                continue;
            }
            const size_t local_sz = node.leaf.size();
            node.leaf.set_dim(static_cast<size_t>(d));
            for (size_t i = 0; i < local_sz; ++i) {
                const idx_t ext_id = node.leaf.id(i);
                if (ext_id < 0 || ext_id >= n) {
                    FAISS_THROW_FMT(
                            "attach_base_vectors: external ID %" PRId64 " is out of range",
                            static_cast<int64_t>(ext_id));
                }
                // The SQ8 codes came from the file and are kept as read.
                std::copy_n(&x[static_cast<size_t>(ext_id) * d], d, node.leaf.coords(i));
            }
        } catch (...) {
#pragma omp critical(bfct_attach_base_vectors)
            if (!error) error = std::current_exception();
        }
    }
    if (error) std::rethrow_exception(error);
    has_leaf_coordinates = true;
}

void BFCTTree::read_impl(std::istream& f) {
    // Read into a fresh tree and take it over only once the whole file has
    // passed its checks: a failed read leaves this index as it was. The
    // placeholder shape is replaced by the file's. Fields the file does not
    // hold (the inner-product settings of an L2 index) get the defaults of a
    // new tree, as they would on a freshly constructed index. Reading into an
    // index that already holds a tree keeps both in memory until the move
    // (peak = old + new); call reset() first to avoid it, at the cost of that
    // guarantee.
    BFCTTree loaded(0, 2, 1, METRIC_L2);
    loaded.read_into(f);
    *this = std::move(loaded);
}

void BFCTTree::read_into(std::istream& f) {
    read_header(f);
    read_parameters(f);
    read_attribute_schema(f);
    read_node_arenas(f);
    read_node_records(f);
    read_free_blocks(f);
    rebuild_vector_locations();

    // The search and the update paths index the arenas through node_links's
    // child ranges and root_id without bounds checks, so a corrupted file
    // must be rejected here rather than fault later. The check is linear in
    // the number of slots and vectors, which is small next to reading them.
    // The bitmap check of check_tree_invariants() is left out: a wrong bitmap
    // cannot cause an out-of-bounds access, and re-encoding every leaf entry and
    // folding the whole arena would add markedly to the load time of an index
    // with many bins.
    std::vector<uint8_t> reached;
    check_tree_structure(reached);
    derive_after_read(reached);

    // Leaf coordinates are not part of the file: the caller must re-attach them.
    // Note that ntotal == 0 is not sufficient to skip the re-attach: an index
    // whose vectors were all removed still holds tombstoned leaf slots, and
    // every entry needs its coordinates to keep the leaf storage consistent
    // with its entry count. Only a completely empty tree needs nothing attached.
    has_leaf_coordinates = (root_id == -1);
}

void BFCTTree::derive_after_read(const std::vector<uint8_t>& reached) {
    if (is_ip()) {
        // Derived: centroid_norm and the score term.
        for (size_t node_id = 0; node_id < nodes.size(); ++node_id) {
            if (reached[node_id] != 0) {
                FAISS_THROW_IF_NOT_MSG(
                        ip_nodes[node_id].sigma_sq_ratio >= 0.0f && ip_nodes[node_id].sigma_sq_ratio <= 1.0f,
                        "BFCT index file has a node with an invalid sigma_sq_ratio");
                refresh_ip_node(static_cast<idx_t>(node_id));
            }
        }
    }
    // The SQ8 norms of the leaf entries (L2) from the codes read from the
    // file, leaf by leaf in parallel. Neither loop below is expected to
    // throw, but their callees hold FAISS_THROW checks (refresh_node_summary
    // reaches check_labels_finished and leaf_entries_word), and an exception
    // must not leave an OpenMP region: the first one is caught and rethrown
    // after the region, so that a violated assumption is a read error the
    // caller can catch (read_impl reads into a fresh tree, so this index is
    // left as it was) rather than std::terminate.
    std::exception_ptr error;
    if (leaf_codec == BFCTLeafCodec::SQ8) {
#pragma omp parallel for schedule(dynamic, 16) if (nodes.size() > 64)
        for (size_t node_id = 0; node_id < nodes.size(); ++node_id) {
            try {
                BFCTLeafStorage& leaf = nodes[node_id].leaf;
                if (leaf.has_sq8_norms() && leaf.codes_data() != nullptr) {
                    for (size_t r = 0; r < leaf.size(); ++r) leaf.refresh_sq8_norm(r, sq8);
                }
            } catch (...) {
#pragma omp critical(bfct_derive_after_read)
                if (!error) error = std::current_exception();
            }
        }
        if (error) std::rethrow_exception(error);
    }
    if (leaves_have_no_bitmap() && summary_words() > 0) {
        // A node's summary and coarse words come from its own bitmap or
        // entries only, so the nodes go in parallel.
#pragma omp parallel for schedule(dynamic, 64) if (nodes.size() > 256)
        for (size_t node_id = 0; node_id < nodes.size(); ++node_id) {
            try {
                refresh_node_summary(static_cast<idx_t>(node_id));
            } catch (...) {
#pragma omp critical(bfct_derive_after_read)
                if (!error) error = std::current_exception();
            }
        }
        if (error) std::rethrow_exception(error);
    }
}

void BFCTTree::read_header(std::istream& f) {
    read_pod(f, d);
    int64_t ntotal_64 = 0;
    read_pod(f, ntotal_64);
    read_pod(f, is_trained);
    int m_type = 0;
    read_pod(f, m_type);
    uint32_t serialization_version = 0;
    read_pod(f, serialization_version);
    check_stream(f, "Failed to read BFCT index headers");
    if (serialization_version != kBFCTSerializationVersion) {
        FAISS_THROW_FMT(
                "Unsupported BFCT serialization version %u (expected %u). Only the current "
                "version is read: rebuild the index with this build (delete the cached index "
                "and re-run).",
                serialization_version,
                kBFCTSerializationVersion);
    }
    if (d <= 0) {
        FAISS_THROW_FMT("BFCT index has invalid dimension %d", d);
    }
    ntotal = ntotal_64;
    metric_type = (MetricType)m_type;
    FAISS_THROW_IF_NOT_FMT(
            metric_type == METRIC_L2 || is_ip(), "BFCT index file has an unsupported metric type %d", m_type);
}

void BFCTTree::read_parameters(std::istream& f) {
    int32_t k_branch = 0;
    int32_t leaf_size = 0;
    int32_t niter = 0;
    read_pod(f, k_branch);
    read_pod(f, leaf_size);
    read_pod(f, niter);
    read_pod(f, split_factor);
    check_stream(f, "Failed to read BFCT index parameters");
    // The setters and the constructor never let these through, so a file
    // holding them is corrupted. refresh_split_thresholds() would clamp a
    // split_factor below 1 but keep a NaN.
    FAISS_THROW_IF_NOT_FMT(k_branch >= 2, "BFCT index file has an invalid K %d", k_branch);
    FAISS_THROW_IF_NOT_FMT(leaf_size >= 1, "BFCT index file has an invalid max_leaf_size %d", leaf_size);
    FAISS_THROW_IF_NOT_FMT(niter >= 1, "BFCT index file has an invalid kmeans_niter %d", niter);
    FAISS_THROW_IF_NOT_MSG(
            std::isfinite(split_factor) && split_factor >= 1.0f, "BFCT index file has an invalid split_factor");
    K = k_branch;
    max_leaf_size = leaf_size;
    kmeans_niter = niter;
    refresh_split_thresholds();

    leaf_codec = BFCTLeafCodec::None;
    sq8 = BFCTSQ8Parameters();
    uint8_t codec = 0;
    read_pod(f, codec);
    check_stream(f, "Failed to read the BFCT leaf codec");
    FAISS_THROW_IF_NOT_MSG(codec <= 1, "Unknown BFCT leaf codec in file");
    leaf_codec = static_cast<BFCTLeafCodec>(codec);
    if (leaf_codec == BFCTLeafCodec::SQ8) {
        sq8.min.resize(d);
        sq8.scale.resize(d);
        read_array(f, sq8.min.data(), d);
        read_array(f, sq8.scale.data(), d);
        check_stream(f, "Failed to read SQ8 parameters");
        sq8.rebuild_inverse();
        // write() refuses untrained SQ8 parameters, so a file always
        // holds trained ones (possibly scale 0 for constant dimensions).
        sq8.trained = true;
    }
    {
        // Unused: write() always writes 0.
        uint8_t unused_u8 = 0;
        read_pod(f, unused_u8);
        check_stream(f, "Failed to read the BFCT byte after the codec");
        FAISS_THROW_IF_NOT_MSG(unused_u8 == 0, "Invalid BFCT byte after the codec in file");
    }
    if (is_ip()) {
        read_pod(f, ip_sigma_sample_ratio);
        check_stream(f, "Failed to read the BFCT sample ratio");
        FAISS_THROW_IF_NOT_MSG(
                ip_sigma_sample_ratio > 0.0f && ip_sigma_sample_ratio <= 1.0f,
                "Invalid ip_sigma_sample_ratio in file");
        ip_update_policy = BFCTIPUpdatePolicy();
        read_pod(f, ip_update_policy.ceiling_rebuild_divisor);
        read_pod(f, ip_update_policy.ceiling_rebuild_min_entries);
        read_pod(f, ip_update_policy.sq8_range_divisor);
        read_pod(f, ip_update_policy.sq8_range_min_entries);
        check_stream(f, "Failed to read the BFCT update policy");
        FAISS_THROW_IF_NOT_MSG(
                ip_update_policy.ceiling_rebuild_divisor >= 0 && ip_update_policy.ceiling_rebuild_min_entries >= 0 &&
                        ip_update_policy.sq8_range_divisor >= 0 && ip_update_policy.sq8_range_min_entries >= 0,
                "Invalid BFCTIPUpdatePolicy in file");
    }
    ip_sq8_clipped_entries = 0;
    ip_sq8_seen_lo.clear();
    ip_sq8_seen_hi.clear();
    ip_subtree_rebuilds = 0;
    ip_sq8_range_grows = 0;
    if (is_ip() && leaf_codec == BFCTLeafCodec::SQ8) {
        read_pod(f, ip_sq8_clipped_entries);
        check_stream(f, "Failed to read the BFCT SQ8 range statistics");
        if (ip_sq8_clipped_entries > 0) {
            ip_sq8_seen_lo.resize(static_cast<size_t>(d));
            ip_sq8_seen_hi.resize(static_cast<size_t>(d));
            read_array(f, ip_sq8_seen_lo.data(), ip_sq8_seen_lo.size());
            read_array(f, ip_sq8_seen_hi.data(), ip_sq8_seen_hi.size());
            check_stream(f, "Failed to read the BFCT SQ8 range statistics");
        }
    }
    // The leaves hold the partial norms split at this many dimensions (0: none).
    int32_t d1 = 0;
    read_pod(f, d1);
    check_stream(f, "Failed to read the BFCT partial dims");
    FAISS_THROW_IF_NOT_MSG(
            d1 == 0 || (leaf_codec == BFCTLeafCodec::SQ8 && d1 > 0 && d1 < d), "Invalid BFCT partial dims in file");
    partial_dims = d1;
    uint8_t algo = 0;
    read_pod(f, algo);
    check_stream(f, "Failed to read the BFCT k-means algorithm");
    FAISS_THROW_IF_NOT_MSG(
            algo == static_cast<uint8_t>(BFCTKmeansAlgo::Lloyd) || algo == static_cast<uint8_t>(BFCTKmeansAlgo::Emeans),
            "Invalid BFCT k-means algorithm in file");
    kmeans_algo = static_cast<BFCTKmeansAlgo>(algo);
}

void BFCTTree::read_attribute_schema(std::istream& f) {
    uint32_t num_specs = 0;
    read_pod(f, num_specs);
    check_stream(f, "Failed to read BFCT attribute schema");
    if (num_specs == 0) {
        FAISS_THROW_MSG("BFCT index file declares no attributes");
    }
    BFCTAttributeSchema schema;
    for (uint32_t spec = 0; spec < num_specs; ++spec) {
        uint8_t kind = 0;
        float min_val = 0.0f;
        float max_val = 0.0f;
        int32_t bins = 0;
        int32_t num_categories = 0;
        read_pod(f, kind);
        read_pod(f, min_val);
        read_pod(f, max_val);
        read_pod(f, bins);
        read_pod(f, num_categories);
        uint8_t value_type = 0;
        int32_t int_min = 0;
        int32_t int_max = 0;
        read_pod(f, value_type);
        read_pod(f, int_min);
        read_pod(f, int_max);
        check_stream(f, "Failed to read BFCT attribute spec");
        if (kind == static_cast<uint8_t>(BFCTAttrKind::Numerical)) {
            if (value_type == static_cast<uint8_t>(BFCTValueType::Float32)) {
                schema.add_numerical(min_val, max_val, bins);
            } else if (value_type == static_cast<uint8_t>(BFCTValueType::Int32)) {
                schema.add_int32(int_min, int_max, bins);
            } else {
                FAISS_THROW_FMT(
                        "BFCT index file has unknown attribute value type %u", unsigned(value_type));
            }
        } else if (kind == static_cast<uint8_t>(BFCTAttrKind::Categorical)) {
            read_label_bins(f, schema, static_cast<int>(spec), num_categories);
            continue;
        } else {
            FAISS_THROW_FMT("BFCT index file has unknown attribute kind %u", unsigned(kind));
        }
        read_bin_table(f, schema, static_cast<int>(spec));
    }
    attribute_schema = schema;
    uint8_t no_leaf_bitmap_u8 = 0;
    read_pod(f, no_leaf_bitmap_u8);
    check_stream(f, "Failed to read BFCT leaf layout");
    if (no_leaf_bitmap_u8 > 1 || (no_leaf_bitmap_u8 != 0) != leaves_have_no_bitmap()) {
        FAISS_THROW_FMT(
                "BFCT index file was written with %s, but this build gives its schema (%d bitmap "
                "words) %s (kNoLeafBitmapMinTotalWords = %d). Rebuild the index with this build.",
                no_leaf_bitmap_u8 != 0 ? "leaves tested from their entries" : "leaf bitmaps",
                attribute_schema.total_bitmap_words(),
                leaves_have_no_bitmap() ? "leaves tested from their entries" : "leaf bitmaps",
                BFCTAttributeSchema::kNoLeafBitmapMinTotalWords);
    }

    int64_t root_id_64 = -1;
    int64_t next_external_id_64 = 0;
    read_pod(f, root_id_64);
    read_pod(f, next_external_id_64);
    check_stream(f, "Failed to read BFCT root / ID allocator");
    root_id = root_id_64;
    next_external_id = next_external_id_64;
}

void BFCTTree::read_label_bins(std::istream& f, BFCTAttributeSchema& schema, int attr_idx, int num_categories) {
    int32_t label_bins = 0;
    uint8_t label_binning = 0;
    uint8_t label_prior = 0;
    uint8_t label_storage = 0;
    read_pod(f, label_bins);
    read_pod(f, label_binning);
    read_pod(f, label_prior);
    read_pod(f, label_storage);
    check_stream(f, "Failed to read BFCT label bins");
    // A file holds the resolved storage, never Auto.
    FAISS_THROW_IF_NOT_FMT(
            label_storage <= static_cast<uint8_t>(BFCTLabelStorage::Bitmap),
            "BFCT index file has unknown label storage %u", unsigned(label_storage));
    FAISS_THROW_IF_NOT_FMT(
            label_binning <= static_cast<uint8_t>(BFCTLabelBinning::Explicit),
            "BFCT index file has unknown label binning %u", unsigned(label_binning));
    FAISS_THROW_IF_NOT_FMT(
            label_prior <= static_cast<uint8_t>(BFCTLabelPrior::Frequency), "BFCT index file has unknown label prior %u",
            unsigned(label_prior));
    // add_categorical would take a count of num_categories or more for one bit
    // per label; a file holds the normalized count, and its fields are 0
    // without label bins.
    FAISS_THROW_IF_NOT_FMT(
            (label_bins == 0 && label_binning == 0 && label_prior == 0) ||
                    (label_bins > 0 && label_bins < num_categories),
            "BFCT index file has invalid label bins %d for attribute %d of %d labels", label_bins, attr_idx,
            num_categories);
    schema.add_categorical(
            num_categories, label_bins, static_cast<BFCTLabelPrior>(label_prior),
            static_cast<BFCTLabelStorage>(label_storage));
    if (label_bins == 0) return;
    // set_label_bins checks the table as it checks a caller's (every bin in
    // [0, label_bins)). A DP table stays DP (learned again by the next
    // build()), an Explicit one Explicit.
    std::vector<uint32_t> table(static_cast<size_t>(num_categories));
    read_array(f, table.data(), table.size());
    check_stream(f, "Failed to read BFCT label bin table");
    schema.set_label_bins(attr_idx, table, static_cast<BFCTLabelBinning>(label_binning));
}

void BFCTTree::read_bin_table(std::istream& f, BFCTAttributeSchema& schema, int attr_idx) {
    const BFCTAttributeSpec& spec = schema.spec(attr_idx);
    uint8_t binning = 0;
    read_pod(f, binning);
    check_stream(f, "Failed to read BFCT attribute binning");
    FAISS_THROW_IF_NOT_FMT(
            binning <= static_cast<uint8_t>(BFCTBinning::Explicit), "BFCT index file has unknown binning %u",
            unsigned(binning));
    if (binning == static_cast<uint8_t>(BFCTBinning::Uniform)) return;
    // set_*_edges checks them as it checks a caller's: finite, non-decreasing and
    // in the domain. A Quantile table stays Quantile (learned again by the next
    // build()), an Explicit one Explicit.
    const size_t count = static_cast<size_t>(spec.bins) - 1;
    if (spec.value_type == BFCTValueType::Int32) {
        std::vector<int32_t> edges(count);
        read_array(f, edges.data(), count);
        check_stream(f, "Failed to read BFCT bin edges");
        schema.set_int32_edges(attr_idx, edges, static_cast<BFCTBinning>(binning));
    } else {
        std::vector<float> edges(count);
        read_array(f, edges.data(), count);
        check_stream(f, "Failed to read BFCT bin edges");
        schema.set_numerical_edges(attr_idx, edges, static_cast<BFCTBinning>(binning));
    }
}

void BFCTTree::read_node_arenas(std::istream& f) {
    const size_t words = bitmap_words();
    uint32_t num_nodes = 0;
    read_pod(f, num_nodes);
    check_stream(f, "Failed to read BFCT node count");
    // Empty the arenas first so that reserving the headroom copies nothing,
    // then fill them within the reserved capacity.
    nodes.clear();
    node_links.clear();
    centroid_arena.clear();
    bitmap_arena.clear();
    summary_arena.clear();
    coarse_arena.clear();
    ip_nodes.clear();
    ip_bonus_arena.clear();
    reserve_node_headroom(num_nodes);
    nodes.assign(num_nodes, BFCTNode());
    node_links.assign(num_nodes, BFCTNodeLinks());
    if (is_ip()) {
        ip_nodes.assign(num_nodes, BFCTIPNode());
        ip_bonus_arena.assign(num_nodes, 0.0f);
    }
    centroid_arena.assign(static_cast<size_t>(num_nodes) * static_cast<size_t>(d), 0.0f);
    // One bitmap per node, or per child block when the leaves are tested
    // from their entries.
    const bool no_leaf_bitmap = leaves_have_no_bitmap();
    const size_t bitmap_count = bitmap_count_for(num_nodes);
    bitmap_arena.assign(bitmap_count * words, 0);
    read_array(f, node_links.data(), static_cast<size_t>(num_nodes));
    read_array(f, centroid_arena.data(), centroid_arena.size());
    // The bitmap summary is not stored. With a bitmap per node it is
    // derived here from each run of nodes right after the run is read, while
    // its bitmaps are still in cache, so that deriving it does not stream the
    // whole arena from memory
    // a second time. With leaf entries it is derived once the tree structure is
    // verified (below): the leaves' summaries come from their entries, and a
    // bitmap is found through its owner's child block.
    const size_t sw = summary_words();
    summary_arena.assign(static_cast<size_t>(num_nodes) * sw, 0);
    coarse_arena.assign(static_cast<size_t>(num_nodes) * coarse_words(), 0);
    constexpr size_t kReadRunBytes = size_t(1) << 20;
    const size_t run_nodes =
            std::max<size_t>(1, kReadRunBytes / std::max<size_t>(1, words * sizeof(uint64_t)));
    for (size_t first = 0; first < bitmap_count; first += run_nodes) {
        const size_t count = std::min(run_nodes, bitmap_count - first);
        read_array(f, bitmap_arena.data() + first * words, count * words);
        if (sw == 0 || no_leaf_bitmap || f.fail()) {
            continue;
        }
        for (size_t node_id = first; node_id < first + count; ++node_id) {
            attribute_schema.summarize(
                    bitmap_arena.data() + node_id * words, summary_arena.data() + node_id * sw);
        }
    }
    check_stream(f, "Failed to read BFCT node arenas");
}

void BFCTTree::read_node_records(std::istream& f) {
    const size_t num_numeric = static_cast<size_t>(attribute_schema.num_numerical());
    const size_t label_words = static_cast<size_t>(attribute_schema.total_cat_words());
    // The labels (the bit columns, then the inverted lists) are read after the
    // numerical values; the entries are filled without labels.
    const size_t label_columns = static_cast<size_t>(attribute_schema.num_label_columns());
    const bool label_lists = label_words > label_columns;
    const bool sq8_codes = leaf_codec == BFCTLeafCodec::SQ8;
    std::vector<idx_t> ids;
    std::vector<float> file_num_values;
    std::vector<uint8_t> deleted;
    std::vector<uint32_t> bins(num_numeric);
    // A tombstone's bins are dead (set_deleted writes them), so its bins are
    // not computed: the row passed instead.
    const std::vector<uint32_t> dead_bins(num_numeric, kBFCTDeadBin);
    // The numerical values are validated before use when something indexes by
    // them: the bin columns (leaves tested from their entries). They are
    // checked with no labels (`no_labels`). The labels are always checked, per
    // label ID of a leaf rather than per entry (read_leaf_label_lists): a label
    // past num_categories would be looked up past label_to_bin (label bins).
    const bool validate_entries = leaf_bin_columns() > 0;
    const std::vector<uint64_t> no_labels(label_words, 0);
    // The attribute of each label word, for read_leaf_label_lists, and the
    // label bits that each bit column may hold: a padding bit past
    // num_categories in the last word of an attribute would be looked up past
    // label_to_bin (label bins), or be a label no condition can name.
    std::vector<int> word_attr(label_words);
    std::vector<uint64_t> column_valid_bits(label_columns, ~uint64_t(0));
    for (size_t attr_idx = 0; attr_idx < attribute_schema.size(); ++attr_idx) {
        const BFCTAttributeSpec& spec = attribute_schema.spec(static_cast<int>(attr_idx));
        if (spec.kind != BFCTAttrKind::Categorical) continue;
        for (int w = 0; w < spec.cat_words; ++w) {
            word_attr[static_cast<size_t>(spec.value_slot + w)] = static_cast<int>(attr_idx);
        }
        if (spec.label_column >= 0 && spec.num_categories % 64 != 0) {
            column_valid_bits[static_cast<size_t>(spec.label_column + spec.cat_words - 1)] =
                    (uint64_t(1) << (spec.num_categories % 64)) - 1;
        }
    }
    for (size_t i = 0; i < nodes.size(); ++i) {
        BFCTNode& node = nodes[i];
        int64_t parent_64 = -1;
        int64_t total_vectors_64 = 0;
        read_pod(f, parent_64);
        read_pod(f, total_vectors_64);
        read_pod(f, node.sum_sq_dev);
        check_stream(f, "Failed to read BFCT node header");
        node.parent = parent_64;
        node.total_vectors = total_vectors_64;
        if (is_ip()) {
            BFCTIPNode& ip = ip_nodes[i];
            read_pod(f, ip.sigma_sq_ratio);
            read_pod(f, ip.log_norm_max);
            read_pod(f, ip.log_norm_ceiling);
            read_pod(f, ip.step);
            read_pod(f, ip.entries_over_ceiling);
            read_pod(f, ip.norm_split);
            check_stream(f, "Failed to read BFCT inner-product node record");
        }
        if (node_links[i].child_count == 0) {
            uint32_t local = 0;
            read_pod(f, local);
            check_stream(f, "Failed to read leaf vector count");
            // Row-major on disk (see write_impl); coordinates are attached
            // later, so the block is laid out without them.
            ids.resize(local);
            file_num_values.resize(static_cast<size_t>(local) * num_numeric);
            deleted.resize(local);
            read_array(f, ids.data(), ids.size());
            read_array(f, file_num_values.data(), file_num_values.size());
            check_stream(f, "Failed to read leaf entries");
            // SQ8: the codes follow; the block is laid out with the
            // coordinate width so that they have a place (the coordinates
            // stay zero until attach_base_vectors()).
            const bool codes_in_file = sq8_codes && local > 0;
            reset_leaf_storage(node.leaf, local, codes_in_file ? static_cast<size_t>(d) : 0);
            for (size_t c = 0; c < label_columns; ++c) {
                uint64_t* column = node.leaf.label_column_data(c);
                read_array(f, column, local);
                check_stream(f, "Failed to read BFCT leaf label columns");
                for (size_t r = 0; r < local; ++r) {
                    FAISS_THROW_IF_NOT_MSG(
                            (column[r] & ~column_valid_bits[c]) == 0,
                            "BFCT index file has an out-of-range leaf label");
                }
            }
            if (label_lists) {
                read_leaf_label_lists(f, attribute_schema, word_attr, local, node.leaf);
            }
            read_array(f, deleted.data(), deleted.size());
            check_stream(f, "Failed to read leaf entries");
            if (codes_in_file) {
                read_array(f, node.leaf.codes_data(), static_cast<size_t>(local) * static_cast<size_t>(d));
                check_stream(f, "Failed to read SQ8 leaf codes");
                if (partial_dims > 0) {
                    // Read as written rather than recomputed from the codes,
                    // so that loading costs no decoding pass. A norm (IP) or a
                    // squared norm (L2) is finite and non-negative.
                    float* norms = node.leaf.partial_norms_data();
                    read_array(f, norms, 2 * static_cast<size_t>(local));
                    check_stream(f, "Failed to read BFCT leaf partial norms");
                    for (size_t r = 0; r < 2 * static_cast<size_t>(local); ++r) {
                        FAISS_THROW_IF_NOT_MSG(
                                std::isfinite(norms[r]) && norms[r] >= 0.0f,
                                "BFCT index file has an invalid partial norm");
                    }
                }
                // The SQ8 norms come from the codes, in derive_after_read.
            }
            for (size_t r = 0; r < local; ++r) {
                const float* num_values = entry_ptr(file_num_values.data(), r, num_numeric);
                // The bin columns are derived, not stored. A value outside
                // the domain cannot come from write_impl, but must not index
                // anything: validate before binning (validate_entries above).
                if (validate_entries) {
                    attribute_schema.validate_attributes(num_values, no_labels.data());
                }
                // No labels: the lists are in place already.
                const uint32_t* entry_bins = deleted[r] != 0 && leaf_bin_columns() > 0
                        ? dead_bins.data()
                        : input_bins(num_values, bins.data());
                node.leaf.set_entry(r, nullptr, num_values, nullptr, ids[r], entry_bins, nullptr);
                node.leaf.set_deleted(r, deleted[r] != 0);
            }
        }
        check_stream(f, "Failed to read node details");
    }
}

void BFCTTree::read_free_blocks(std::istream& f) {
    const size_t block = static_cast<size_t>(std::max(K, 1));
    uint32_t free_count = 0;
    read_pod(f, free_count);
    check_stream(f, "Failed to read free child block count");
    free_child_blocks.resize(free_count);
    read_array(f, free_child_blocks.data(), free_child_blocks.size());
    check_stream(f, "Failed to read complete BFCT index data");
    for (idx_t first_child : free_child_blocks) {
        if (first_child < 0 ||
            static_cast<size_t>(first_child) + block > nodes.size()) {
            FAISS_THROW_FMT(
                    "BFCT index file has an out-of-range free child block %" PRId64,
                    static_cast<int64_t>(first_child));
        }
        // Restore the in-memory state of a released block (empty slots).
        for (size_t i = 0; i < block; ++i) {
            clear_node_slot(first_child + static_cast<idx_t>(i));
        }
    }
}

void BFCTTree::rebuild_vector_locations() {
    vector_to_loc.clear();
    reserve_id_headroom(static_cast<size_t>(std::max<idx_t>(next_external_id, 0)));
    vector_to_loc.assign(static_cast<size_t>(std::max<idx_t>(next_external_id, 0)), BFCTVectorLocation());
    int64_t live = 0;
    for (size_t node_id = 0; node_id < nodes.size(); ++node_id) {
        const BFCTNode& node = nodes[node_id];
        if (node_links[node_id].child_count != 0) {
            continue;
        }
        for (size_t i = 0; i < node.leaf.size(); ++i) {
            const idx_t ext_id = node.leaf.id(i);
            if (ext_id < 0 || ext_id >= next_external_id) {
                FAISS_THROW_FMT(
                        "BFCT index file has an out-of-range external ID %" PRId64,
                        static_cast<int64_t>(ext_id));
            }
            if (node.leaf.is_deleted(i)) {
                continue;
            }
            BFCTVectorLocation& loc = location_at(ext_id);
            if (loc.node_id != -1) {
                FAISS_THROW_FMT(
                        "BFCT index file stores external ID %" PRId64 " twice",
                        static_cast<int64_t>(ext_id));
            }
            loc = {static_cast<idx_t>(node_id), static_cast<int>(i)};
            ++live;
        }
    }
    if (live != ntotal) {
        FAISS_THROW_FMT(
                "BFCT index file is inconsistent: %" PRId64 " live vectors but ntotal=%" PRId64,
                live,
                static_cast<int64_t>(ntotal));
    }
}

void BFCTTree::read(const char* fname) {
    std::ifstream f(fname, std::ios::binary);
    if (!f.is_open()) {
        FAISS_THROW_MSG("Could not open file for reading BFCT index");
    }
    read_impl(f);
}

} // namespace faiss
