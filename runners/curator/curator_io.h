// Saving and loading a Curator index (faiss::MultiTenantIndexIVFHierarchical)
// for the Curator runner.
//
// Upstream has no save or load for this index (its index_read.cpp and
// index_write.cpp know nothing about it), so the runner defines its own
// format. Upstream code is not modified: the reader constructs a fresh index
// with the stored parameters and replaces its tree, storage and ID maps.
//
// Layout (little-endian, fixed-width):
//
//   char[8] "BBCURIDX", u32 format_version
//   header:  i32 d, i32 metric, u64 n_clusters, u64 bf_capacity,
//            f32 bf_false_pos, u64 max_sl_size, u64 clus_niter,
//            u64 max_leaf_size, i64 ntotal
//   storage ids: u64[ntotal] internal IDs, u32[ntotal] external IDs
//            (row r of the flat storage belongs to that pair; the vectors
//            themselves are not saved and are read again from the base file)
//   tenants: u64 count, i16[count] id_to_label (-1 = free slot),
//            u64 count, i16[count] free_list (ascending)
//   tree, pre-order from the root; per node:
//            u64 level, u64 sibling_id, u64 node_id,
//            u8 has_centroid, f32[d] centroid (if has_centroid),
//            i32 variance.n, f64 variance.sum,
//            u64 n_children,
//            u64 count, u64[count] vector_indices,
//            u64 n_shortlists, then per shortlist in ascending internal tenant
//            ID: i16 tenant, u64 count, u64[count] internal IDs
//   char[8] "BBCUREND"
//
// Bloom filters are not stored. A node's filter is a function of the tenants
// with a shortlist in its subtree, and TreeNode::recompute_bloom_filter()
// rebuilds it from the node's own shortlists and its children's filters; the
// reader does that bottom-up. This equals the original filter only while every
// node's bits equal the recomputed ones, which holds after a build, an add and
// a grant, but not necessarily after revoke_access (it recomputes only some
// nodes). The runner saves right after the build; write_curator_index checks
// the invariant on every node and refuses to save otherwise.
//
// Unordered containers are written in ascending key order, so the same index
// always gives the same bytes.
#pragma once

#include <faiss/MultiTenantIndexIVFHierarchical.h>

#include <algorithm>
#include <cerrno>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <functional>
#include <memory>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace curator_io {

static_assert(__BYTE_ORDER__ == __ORDER_LITTLE_ENDIAN__, "the index format is little-endian and written with raw fwrite");

using CuratorIndex = faiss::MultiTenantIndexIVFHierarchical;
using faiss::TreeNode;

constexpr uint32_t kFormatVersion = 1;
constexpr char kMagic[8] = {'B', 'B', 'C', 'U', 'R', 'I', 'D', 'X'};
constexpr char kEndMagic[8] = {'B', 'B', 'C', 'U', 'R', 'E', 'N', 'D'};
// Hard limits of upstream: internal vector IDs encode the tree path in 6 bits
// per level and the slot in a leaf in 10 bits; labels are int16; external IDs
// are uint32.
constexpr int64_t kMaxBranchFactor = faiss::CURATOR_MAX_BRANCH_FACTOR;  // 64
constexpr int64_t kMaxLeafCapacity = faiss::CURATOR_MAX_LEAF_SIZE;      // 1024
constexpr int32_t kMaxLabel = 32767;

// Construction parameters of the index (everything that shapes the tree).
struct IndexParams {
    int d = 0;
    size_t n_clusters = 0;
    size_t bf_capacity = 0;
    float bf_false_pos = 0;
    size_t max_sl_size = 0;
    size_t clus_niter = 0;
    size_t max_leaf_size = 0;
};

// Throws unless the parameters are usable. The upstream constructor checks
// n_clusters and max_leaf_size with FAISS_ASSERT, which aborts the process.
inline void validate_index_params(const IndexParams& p) {
    const auto fail = [](const std::string& msg) { throw std::runtime_error("invalid Curator parameters: " + msg); };
    if (p.d <= 0) fail("d must be > 0");
    if (p.n_clusters < 2 || p.n_clusters > static_cast<size_t>(kMaxBranchFactor))
        fail("nlist must be in [2, " + std::to_string(kMaxBranchFactor) + "]");
    // A node is split only while it holds more than max_leaf_size vectors,
    // and k-means needs at least nlist points.
    if (p.max_leaf_size < p.n_clusters || p.max_leaf_size > static_cast<size_t>(kMaxLeafCapacity))
        fail("max_leaf_size must be in [nlist, " + std::to_string(kMaxLeafCapacity) + "]");
    if (p.max_sl_size < 1) fail("max_sl_size must be >= 1");
    if (p.clus_niter < 1) fail("clus_niter must be >= 1");
    if (p.bf_capacity < 1) fail("bf_capacity must be >= 1");
    if (!(p.bf_false_pos > 0.0f && p.bf_false_pos < 1.0f)) fail("bf_error_rate must be in (0, 1)");
}

// An empty, untrained index. Search parameters are set per search.
inline std::unique_ptr<CuratorIndex> make_index(const IndexParams& p) {
    validate_index_params(p);
    return std::make_unique<CuratorIndex>(static_cast<size_t>(p.d), p.n_clusters, faiss::METRIC_L2, p.bf_capacity,
                                          p.bf_false_pos, p.max_sl_size, p.clus_niter, p.max_leaf_size);
}

namespace detail {

// Writes to a file, or only counts the bytes when constructed without a path.
class Writer {
   public:
    Writer() = default;
    explicit Writer(const std::string& path) : path_(path) {
        f_ = std::fopen(path.c_str(), "wb");
        if (!f_) throw std::runtime_error("cannot open " + path + ": " + std::strerror(errno));
    }
    ~Writer() {
        if (f_) std::fclose(f_);
    }
    Writer(const Writer&) = delete;
    Writer& operator=(const Writer&) = delete;

    template <typename T>
    void pod(const T& v) {
        array(&v, 1);
    }
    template <typename T>
    void array(const T* data, size_t count) {
        bytes_ += sizeof(T) * count;
        if (f_ && count != 0 && std::fwrite(data, sizeof(T), count, f_) != count)
            throw std::runtime_error("short write to " + path_);
    }
    void close() {
        if (!f_) return;
        const int rc = std::fclose(f_);
        f_ = nullptr;
        if (rc != 0) throw std::runtime_error("cannot close " + path_);
    }
    size_t bytes() const { return bytes_; }

   private:
    std::string path_;
    FILE* f_ = nullptr;
    size_t bytes_ = 0;
};

class Reader {
   public:
    explicit Reader(const std::string& path) : path_(path) {
        f_ = std::fopen(path.c_str(), "rb");
        if (!f_) throw std::runtime_error("cannot open " + path + ": " + std::strerror(errno));
    }
    ~Reader() { std::fclose(f_); }
    Reader(const Reader&) = delete;
    Reader& operator=(const Reader&) = delete;

    template <typename T>
    T pod() {
        T v;
        array(&v, 1);
        return v;
    }
    template <typename T>
    void array(T* data, size_t count) {
        if (count != 0 && std::fread(data, sizeof(T), count, f_) != count)
            throw std::runtime_error("truncated Curator index: " + path_);
    }
    // A u64 element count, checked against an upper bound, so that a corrupt
    // file fails cleanly instead of attempting a huge allocation.
    size_t count(size_t limit, const char* what) {
        const auto n = pod<uint64_t>();
        if (n > limit)
            throw std::runtime_error(std::string("corrupt Curator index: ") + what + " count " + std::to_string(n) +
                                     " exceeds " + std::to_string(limit));
        return static_cast<size_t>(n);
    }
    bool at_eof() { return std::fgetc(f_) == EOF; }

   private:
    std::string path_;
    FILE* f_;
};

[[noreturn]] inline void corrupt(const std::string& what) { throw std::runtime_error("corrupt Curator index: " + what); }

// Same bits in both filters. bloom_filter::operator== also compares the
// inserted-element count, which differs by construction (grant_access inserts
// a tenant into a node's filter once per grant, the recomputation once per
// tenant); contains() reads only the bits. The bit table is protected, so
// compare through the public union: a | b == a means b's bits are a subset of
// a's, and vice versa.
inline bool same_bits(const bloom_filter& a, const bloom_filter& b) {
    if (a.size() != b.size()) return false;
    bloom_filter a_or_b = a;
    a_or_b |= b;
    bloom_filter b_or_a = b;
    b_or_a |= a;
    return a_or_b == a && b_or_a == b;
}

inline bool rebuildable(const TreeNode* node) {
    for (const TreeNode* child : node->children)
        if (!rebuildable(child)) return false;
    return same_bits(node->bf, node->recompute_bloom_filter());
}

inline void write_node(Writer& w, const TreeNode* node, int d) {
    w.pod<uint64_t>(node->level);
    w.pod<uint64_t>(node->sibling_id);
    w.pod<uint64_t>(node->node_id);
    w.pod<uint8_t>(node->centroid ? 1 : 0);
    if (node->centroid) w.array(node->centroid, static_cast<size_t>(d));
    w.pod<int32_t>(node->variance.n);
    w.pod<double>(node->variance.sum);
    w.pod<uint64_t>(node->children.size());
    const auto& vecs = node->vector_indices.data;
    w.pod<uint64_t>(vecs.size());
    w.array(vecs.data(), vecs.size());
    std::vector<faiss::tid_t> tenants;
    for (const auto& entry : node->shortlists) tenants.push_back(entry.first);
    std::sort(tenants.begin(), tenants.end());
    w.pod<uint64_t>(tenants.size());
    for (faiss::tid_t tid : tenants) {
        const auto& sl = node->shortlists.at(tid).data;
        w.pod<faiss::tid_t>(tid);
        w.pod<uint64_t>(sl.size());
        w.array(sl.data(), sl.size());
    }
    for (const TreeNode* child : node->children) write_node(w, child, d);
}

// Limits used to reject corrupt counts while reading.
struct ReadContext {
    int d;
    const IndexParams* params;
    size_t ntotal;
    size_t tenant_slots;
    size_t leaf_vectors = 0;  // vector_indices summed over the leaves
};

// Read one node and its subtree and attach it to `parent`. The node joins
// parent->children before its subtree is read, so if reading throws, deleting
// the root releases everything read so far.
inline TreeNode* read_node(Reader& r, TreeNode* parent, size_t expected_sibling, ReadContext& ctx) {
    const auto level = r.pod<uint64_t>();
    const auto sibling_id = r.pod<uint64_t>();
    const auto node_id = r.pod<uint64_t>();
    const size_t expected_level = parent ? parent->level + 1 : 0;
    if (level != expected_level || sibling_id != expected_sibling || level > faiss::CURATOR_MAX_TREE_DEPTH)
        corrupt("unexpected tree position");
    const auto has_centroid = r.pod<uint8_t>();
    std::vector<float> centroid;
    if (has_centroid) {
        centroid.resize(static_cast<size_t>(ctx.d));
        r.array(centroid.data(), centroid.size());
    }
    // The constructor copies the centroid into aligned_alloc'd memory, which
    // matches the free() in ~TreeNode.
    auto* node = new TreeNode(level, sibling_id, parent, has_centroid ? centroid.data() : nullptr,
                              static_cast<size_t>(ctx.d), ctx.params->bf_capacity, ctx.params->bf_false_pos);
    std::unique_ptr<TreeNode> owned(parent ? nullptr : node);
    if (parent) parent->children.push_back(node);
    if (node->node_id != node_id) corrupt("node ID does not match its tree position");
    node->variance.n = r.pod<int32_t>();
    node->variance.sum = r.pod<double>();
    const size_t n_children = r.count(ctx.params->n_clusters, "children");
    if (n_children != 0 && n_children != ctx.params->n_clusters) corrupt("a node must have 0 or nlist children");
    const size_t n_vecs = r.count(ctx.ntotal, "leaf vectors");
    if (n_vecs != 0 && n_children != 0) corrupt("an inner node holds vectors");
    node->vector_indices.data.resize(n_vecs);
    r.array(node->vector_indices.data.data(), n_vecs);
    ctx.leaf_vectors += n_vecs;
    const size_t n_sl = r.count(ctx.tenant_slots, "shortlists");
    faiss::tid_t prev_tid = -1;
    for (size_t i = 0; i < n_sl; ++i) {
        const auto tid = r.pod<faiss::tid_t>();
        if (tid < 0 || static_cast<size_t>(tid) >= ctx.tenant_slots || tid <= prev_tid)
            corrupt("shortlist tenant IDs must be valid and ascending");
        prev_tid = tid;
        const size_t len = r.count(ctx.ntotal, "shortlist");
        faiss::ShortList sl;
        sl.data.resize(len);
        r.array(sl.data.data(), len);
        if (!std::is_sorted(sl.data.begin(), sl.data.end())) corrupt("shortlist is not sorted");
        node->shortlists.emplace(tid, std::move(sl));
    }
    for (size_t c = 0; c < n_children; ++c) read_node(r, node, c, ctx);
    // The children are complete, so this node's filter can be rebuilt now.
    node->bf = node->recompute_bloom_filter();
    owned.release();
    return node;
}

// `check_filters`: check first that every Bloom filter can be rebuilt from
// its subtree (recomputes every filter). Only counting the bytes skips it: the
// filters are not stored, so they do not change the size.
inline void write_index(const CuratorIndex& index, Writer& w, bool check_filters) {
    if (check_filters && !rebuildable(index.tree_root))
        throw std::runtime_error(
                "cannot save: a Bloom filter differs from the one rebuilt from its subtree (the index is saved right "
                "after the build, where this cannot happen)");
    const auto ntotal = static_cast<size_t>(index.ntotal);
    if (index.storage->ntotal != index.ntotal || index.vid_to_storage_idx.size() != ntotal ||
        index.id_allocator.label_to_id.size() != ntotal)
        throw std::runtime_error("cannot save: inconsistent ID maps");
    // Storage row -> (internal ID, external ID).
    std::vector<uint64_t> vids(ntotal);
    std::vector<uint32_t> labels(ntotal);
    std::vector<uint8_t> seen(ntotal, 0);
    for (const auto& [vid, row] : index.vid_to_storage_idx) {
        if (row >= ntotal || seen[row]) throw std::runtime_error("cannot save: inconsistent storage rows");
        seen[row] = 1;
        vids[row] = vid;
        labels[row] = index.id_allocator.get_label(vid);
    }
    w.array(kMagic, sizeof(kMagic));
    w.pod<uint32_t>(kFormatVersion);
    w.pod<int32_t>(index.d);
    w.pod<int32_t>(static_cast<int32_t>(index.metric_type));
    w.pod<uint64_t>(index.n_clusters);
    w.pod<uint64_t>(index.bf_capacity);
    w.pod<float>(index.bf_false_pos);
    w.pod<uint64_t>(index.max_sl_size);
    w.pod<uint64_t>(index.clus_niter);
    w.pod<uint64_t>(index.max_leaf_size);
    w.pod<int64_t>(index.ntotal);
    w.array(vids.data(), ntotal);
    w.array(labels.data(), ntotal);
    const auto& id_to_label = index.tid_allocator.id_to_label;
    w.pod<uint64_t>(id_to_label.size());
    w.array(id_to_label.data(), id_to_label.size());
    std::vector<faiss::tid_t> free_list(index.tid_allocator.free_list.begin(), index.tid_allocator.free_list.end());
    std::sort(free_list.begin(), free_list.end());
    w.pod<uint64_t>(free_list.size());
    w.array(free_list.data(), free_list.size());
    write_node(w, index.tree_root, index.d);
    w.array(kEndMagic, sizeof(kEndMagic));
}

}  // namespace detail

// Write the index to `path` and return the bytes written. Throws if the Bloom
// filter invariant is broken.
inline size_t write_curator_index(const CuratorIndex& index, const std::string& path) {
    detail::Writer w(path);
    detail::write_index(index, w, /*check_filters=*/true);
    w.close();
    return w.bytes();
}

// The size write_curator_index writes, counted without writing.
inline size_t curator_index_bytes(const CuratorIndex& index) {
    detail::Writer w;
    detail::write_index(index, w, /*check_filters=*/false);
    return w.bytes();
}

// Read an index written by write_curator_index. `vector_of(id, out)` writes
// the float32 vector of external ID `id` to `out`; it re-attaches the flat
// storage, which the file does not hold. Returns the index and its parameters.
inline std::pair<std::unique_ptr<CuratorIndex>, IndexParams> read_curator_index(
        const std::string& path, const std::function<void(uint32_t, float*)>& vector_of) {
    using detail::corrupt;
    detail::Reader r(path);
    char magic[8];
    r.array(magic, sizeof(magic));
    if (std::memcmp(magic, kMagic, sizeof(kMagic)) != 0) throw std::runtime_error("not a saved Curator index: " + path);
    const auto version = r.pod<uint32_t>();
    if (version != kFormatVersion)
        throw std::runtime_error("unsupported Curator index format version " + std::to_string(version));
    IndexParams p;
    p.d = r.pod<int32_t>();
    const auto metric = r.pod<int32_t>();
    p.n_clusters = r.pod<uint64_t>();
    p.bf_capacity = r.pod<uint64_t>();
    p.bf_false_pos = r.pod<float>();
    p.max_sl_size = r.pod<uint64_t>();
    p.clus_niter = r.pod<uint64_t>();
    p.max_leaf_size = r.pod<uint64_t>();
    const auto ntotal_i = r.pod<int64_t>();
    if (metric != static_cast<int32_t>(faiss::METRIC_L2)) corrupt("only METRIC_L2 is supported");
    if (ntotal_i < 0 || ntotal_i > (int64_t{1} << 32)) corrupt("ntotal out of range");
    validate_index_params(p);
    const auto ntotal = static_cast<size_t>(ntotal_i);
    const auto d = static_cast<size_t>(p.d);
    std::vector<uint64_t> vids(ntotal);
    std::vector<uint32_t> labels(ntotal);
    r.array(vids.data(), ntotal);
    r.array(labels.data(), ntotal);
    // At most one tenant slot per representable label.
    const size_t max_slots = static_cast<size_t>(kMaxLabel) + 1;
    std::vector<faiss::tid_t> id_to_label(r.count(max_slots, "tenant slots"));
    r.array(id_to_label.data(), id_to_label.size());
    std::vector<faiss::tid_t> free_list(r.count(max_slots, "free tenant slots"));
    r.array(free_list.data(), free_list.size());
    detail::ReadContext ctx{p.d, &p, ntotal, id_to_label.size()};
    std::unique_ptr<TreeNode> root(detail::read_node(r, nullptr, 0, ctx));
    char end[8];
    r.array(end, sizeof(end));
    if (std::memcmp(end, kEndMagic, sizeof(kEndMagic)) != 0 || !r.at_eof())
        corrupt("trailing data or missing end marker");
    if (ctx.leaf_vectors != ntotal) corrupt("the leaves do not hold exactly ntotal vectors");

    auto index = make_index(p);
    delete index->tree_root;  // the constructor's empty root
    index->tree_root = root.release();
    std::vector<float> x(ntotal * d);
    for (size_t row = 0; row < ntotal; ++row) vector_of(labels[row], x.data() + row * d);
    index->storage->add(static_cast<faiss::idx_t>(ntotal), x.data());
    index->ntotal = static_cast<faiss::idx_t>(ntotal);
    index->is_trained = true;
    index->vid_to_storage_idx.reserve(ntotal);
    index->id_allocator.label_to_id.reserve(ntotal);
    index->id_allocator.id_to_label.reserve(ntotal);
    for (size_t row = 0; row < ntotal; ++row) {
        if (index->id_allocator.has_label(labels[row]) || index->id_allocator.has_id(vids[row]))
            corrupt("duplicate vector ID");
        index->id_allocator.add_mapping(labels[row], vids[row]);
        index->vid_to_storage_idx[vids[row]] = row;
    }
    auto& tids = index->tid_allocator;
    tids.id_to_label = std::move(id_to_label);
    for (size_t slot = 0; slot < tids.id_to_label.size(); ++slot) {
        const faiss::tid_t label = tids.id_to_label[slot];
        if (label == -1) continue;
        if (label < 0 || !tids.label_to_id.emplace(label, static_cast<faiss::tid_t>(slot)).second)
            corrupt("invalid or duplicate tenant label");
    }
    for (faiss::tid_t slot : free_list) {
        if (slot < 0 || static_cast<size_t>(slot) >= tids.id_to_label.size() || tids.id_to_label[slot] != -1)
            corrupt("invalid free tenant slot");
        tids.free_list.insert(slot);
    }
    return {std::move(index), p};
}

}  // namespace curator_io
