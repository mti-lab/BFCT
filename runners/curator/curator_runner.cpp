// curator: the Curator runner.
//
// It builds one faiss::MultiTenantIndexIVFHierarchical of the Curator fork of
// faiss over the base vectors (or loads a saved one), then answers every
// search operation one query at a time on one thread. A condition takes one
// of two paths, fixed by the problem's expression:
// - label path: the expression is one label predicate. Every built (and
//   inserted) ID is granted each label it carries in that attribute, and a
//   query with one label is answered by Curator's own label index (its search
//   with that tenant). This is the use Curator is designed for.
// - bitmap path: any other expression. The shared evaluator (condition.h)
//   marks the matching live IDs, which the runner maps to Curator's internal
//   IDs and sorts; the sorted list goes to Curator's search for an arbitrary
//   ID set (search_with_bitmap_filter_optimized). The mapping and the sort are
//   the filter's part (filter_ms), as upstream's own benchmarks prepare them
//   before the search; Curator's temporary index and its search are the
//   search's (search_ms).
//
// Updates: an insert adds the vectors to the tree (add_vector_with_ids) and,
// on the label path, grants their labels. Curator cannot remove a vector: a
// delete revokes the ID's labels on the label path and only leaves the live
// bitmap on the bitmap path. update_attr changes a numeric attribute, which
// only the shared evaluator reads. On the bitmap path, the evaluator's index
// is brought up to date outside every timed region, before the next search or
// right after the update (run.json update.condition_index).
//
// Upstream is used unmodified. Its quirks handled here: no save/load
// (curator_io.h); a leaf silently corrupts past 1024 vectors (checked before
// every add); search_ef < top_k returns fewer than top_k IDs (rejected); a
// label never granted makes the search throw (such a query matches nothing
// and is not searched); BATCH_QUERY makes the label search parallel (unset);
// the label search does not return its results in order (sorted, in the
// search's timed region).
#include <omp.h>

#include <faiss/MultiTenantIndexIVFHierarchical.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdlib>
#include <filesystem>
#include <limits>
#include <memory>
#include <numeric>
#include <set>
#include <tuple>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

#include "bfct_bench/condition.h"
#include "bfct_bench/runner.h"
#include "curator_io.h"

// The k-means sgemm runs on the system BLAS; keep OpenBLAS from starting its
// own threads, so OpenMP alone sets the parallelism. Declared weak so the
// runner links against any BLAS.
extern "C" void openblas_set_num_threads(int) __attribute__((weak));

using namespace bfct_bench;
using curator_io::CuratorIndex;
using curator_io::IndexParams;

namespace {

constexpr const char* kName = "curator";
constexpr const char* kVersion = "0.1.0";
// The index file and the facts the runner records next to it (Index cache).
constexpr const char* kIndexFile = "index.curator";
constexpr const char* kIndexInfoFile = "index_info.json";

// Defaults of the build parameters.
constexpr int kDefaultNlist = 16;
constexpr int kDefaultMaxSlSize = 256;
constexpr int kDefaultMaxLeafSize = 256;
constexpr int kDefaultClusNiter = 20;
constexpr double kDefaultBfErrorRate = 0.01;
// Defaults of the search parameters. search_ef has none: it must be set.
constexpr int kDefaultBeamSize = 2;
constexpr double kDefaultVarianceBoost = 0.4;

json build_info() {
    return {
        {"compiler", CURATOR_RUNNER_CXX_COMPILER},
        {"cxx_flags", CURATOR_RUNNER_CXX_FLAGS},
        {"build_type", CURATOR_RUNNER_BUILD_TYPE},
        // The predefined macros of the flags (part of index_version).
        {"target_hash", CURATOR_RUNNER_TARGET_HASH},
        {"blas", CURATOR_RUNNER_BLAS},
    };
}

json version_info() {
    return {
        {"name", kName},
        {"version", kVersion},
        {"index_version", CURATOR_RUNNER_INDEX_VERSION},
        {"capabilities",
         {{"operations", {"build", "search", "insert", "delete", "update_attr"}},
          {"predicate_kinds", {"range", "label", "label_any"}},
          {"expression", "any; a single label predicate is answered by Curator's label index (one label per query), any other expression (label_any too) by the bitmap path"},
          {"metrics", {"l2"}},
          {"native_dtypes", {"float32"}},
          {"save_index", true}}},
        {"build", build_info()},
        // What the run picks (runner.h): the BLAS library, if any. Part of
        // the index cache key; the code target is in index_version.
        {"index_env", index_env()},
    };
}

// ---------------------------------------------------------------------------
// Parameters

struct BuildParams {
    IndexParams index;  // d and bf_capacity resolved
    int threads = 1;    // resolved: 0 became the available CPU count
};

struct SearchParams {
    size_t search_ef = 0;  // candidate list size
    size_t beam_size = kDefaultBeamSize;
    float variance_boost = static_cast<float>(kDefaultVarianceBoost);  // weight of a node's variance (label path only)
};

// A finite number; ints are accepted as numbers.
double number_param(const json& obj, const char* key, const std::string& where) {
    const json& v = obj.at(key);
    if (!v.is_number() || !std::isfinite(v.get<double>()))
        throw std::runtime_error(where + "." + key + " must be a finite number");
    return v.get<double>();
}

// `labels_in_build` is the number of distinct labels the built IDs carry in
// the label attribute (0 on the bitmap path); it is bf_capacity's default.
BuildParams parse_build(const json& b, int d, size_t labels_in_build) {
    check_keys(b, {"nlist", "max_sl_size", "max_leaf_size", "clus_niter", "bf_capacity", "bf_error_rate",
                   "build_threads"},
               "build");
    BuildParams p;
    IndexParams& ip = p.index;
    ip.d = d;
    ip.n_clusters = static_cast<size_t>(b.contains("nlist") ? int_param(b, "nlist", "build", 2) : kDefaultNlist);
    ip.max_sl_size =
            static_cast<size_t>(b.contains("max_sl_size") ? int_param(b, "max_sl_size", "build", 1) : kDefaultMaxSlSize);
    ip.max_leaf_size = static_cast<size_t>(b.contains("max_leaf_size") ? int_param(b, "max_leaf_size", "build", 1)
                                                                       : kDefaultMaxLeafSize);
    ip.clus_niter =
            static_cast<size_t>(b.contains("clus_niter") ? int_param(b, "clus_niter", "build", 1) : kDefaultClusNiter);
    ip.bf_capacity = b.contains("bf_capacity") ? static_cast<size_t>(int_param(b, "bf_capacity", "build", 1))
                                               : std::max<size_t>(1, labels_in_build);
    const double err = b.contains("bf_error_rate") ? number_param(b, "bf_error_rate", "build") : kDefaultBfErrorRate;
    if (!(err > 0.0 && err < 1.0)) throw std::runtime_error("build.bf_error_rate must be in (0, 1)");
    ip.bf_false_pos = static_cast<float>(err);
    curator_io::validate_index_params(ip);
    const int threads = b.contains("build_threads") ? int_param(b, "build_threads", "build", 0) : 1;
    p.threads = threads == 0 ? available_cpus() : threads;
    return p;
}

SearchParams parse_search(const json& s, int top_k) {
    check_keys(s, {"search_ef", "beam_size", "variance_boost"}, "search");
    if (!s.contains("search_ef")) throw std::runtime_error("search.search_ef is required");
    SearchParams p;
    p.search_ef = static_cast<size_t>(int_param(s, "search_ef", "search", 1));
    // Curator returns at most search_ef IDs.
    if (p.search_ef < static_cast<size_t>(top_k))
        throw std::runtime_error("search.search_ef must be at least top_k (" + std::to_string(top_k) + ")");
    if (s.contains("beam_size")) p.beam_size = static_cast<size_t>(int_param(s, "beam_size", "search", 1));
    if (s.contains("variance_boost")) {
        const double v = number_param(s, "variance_boost", "search");
        if (v < 0) throw std::runtime_error("search.variance_boost must be >= 0");
        p.variance_boost = static_cast<float>(v);
    }
    return p;
}

// The resolved build parameters that shape the index, as recorded next to it
// and compared when loading. build_threads is not included.
json index_params_json(const IndexParams& p) {
    return {{"nlist", p.n_clusters},     {"max_sl_size", p.max_sl_size}, {"max_leaf_size", p.max_leaf_size},
            {"clus_niter", p.clus_niter}, {"bf_capacity", p.bf_capacity}, {"bf_error_rate", p.bf_false_pos}};
}

// ---------------------------------------------------------------------------
// Labels

// The label path: the attribute whose labels are granted, or -1 (bitmap path).
// The expression must be exactly one label predicate.
int label_attribute(const Problem& exp) {
    const auto& dnf = exp.dnf();
    if (dnf.size() != 1 || dnf[0].size() != 1) return -1;
    const Predicate& p = exp.predicates()[static_cast<size_t>(dnf[0][0])];
    return p.kind == PredicateKind::kLabel ? p.attribute : -1;
}

// Check, before any work, that Curator can hold the labels of every ID of the
// label attribute: tenant IDs are int16 and negative ones mean "no filter",
// and upstream reserves the largest values for itself, so labels must lie in
// [0, 32766]. Each ID's labels are strictly ascending, so no (ID, label) pair
// is granted twice. Returns the number of distinct labels of IDs [0, count).
size_t check_labels(const Attribute& a, size_t count) {
    if (a.cardinality > curator_io::kMaxLabel)
        throw Unsupported("curator: label attribute " + a.name + " has more than " +
                          std::to_string(curator_io::kMaxLabel) + " labels");
    std::vector<uint8_t> seen(static_cast<size_t>(a.cardinality), 0);
    size_t distinct = 0;
    const size_t n = a.offsets.count() - 1;
    for (size_t id = 0; id < n; ++id) {
        auto [b, e] = a.labels_of(static_cast<int64_t>(id));
        for (const int32_t* l = b; l != e; ++l) {
            if (*l < 0 || *l >= a.cardinality) throw std::runtime_error("attribute " + a.name + ": label out of range");
            if (l != b && *(l - 1) >= *l)
                throw std::runtime_error("attribute " + a.name + ": labels of an ID must be strictly ascending");
            if (id < count && !seen[static_cast<size_t>(*l)]) {
                seen[static_cast<size_t>(*l)] = 1;
                ++distinct;
            }
        }
    }
    return distinct;
}

// ---------------------------------------------------------------------------
// Index

// The float32 vector of each ID, read from the base file, which is mapped
// only while it is read (build, load, insert).
struct BaseReader {
    const RunContext& ctx;
    const int64_t* id_to_row;
    // Call f(vector_of) with vector_of(id, out) writing the vector of `id`.
    template <typename F>
    void with(F&& f) const {
        std::unique_ptr<VectorFile> base = open_dataset(ctx.args.base, ctx.problem->base(), "base", false);
        f([&](size_t id, float* out) {
            base->row_as_float(id_to_row ? static_cast<size_t>(id_to_row[id]) : id, out);
        });
    }
    // The vectors of IDs [first, first + count) as one float32 array.
    std::vector<float> rows(size_t first, size_t count) const {
        const size_t dim = ctx.problem->base().dim;
        std::vector<float> x(count * dim);
        with([&](auto&& vector_of) {
            for (size_t i = 0; i < count; ++i) vector_of(first + i, x.data() + i * dim);
        });
        return x;
    }
};

// Reject an add that would put more than 1024 vectors into one leaf, before
// anything is added. add_vector_with_ids gives the j-th vector of a leaf the
// internal ID leaf.node_id | (j << offset) with 10 bits for j and never checks
// the leaf size, so the 1025th vector would collide silently with another
// vector's internal ID. The routing is the one add_vector_with_ids uses.
void check_leaf_capacity(CuratorIndex& index, const float* x, size_t n) {
    std::unordered_map<const faiss::TreeNode*, int64_t> incoming;
    for (size_t i = 0; i < n; ++i) incoming[index.assign_vec_to_leaf(x + i * static_cast<size_t>(index.d))]++;
    for (const auto& [leaf, count] : incoming) {
        const int64_t fill = static_cast<int64_t>(leaf->vector_indices.size()) + count;
        if (fill > curator_io::kMaxLeafCapacity)
            throw std::runtime_error("a leaf would hold " + std::to_string(fill) + " vectors (Curator's limit is " +
                                     std::to_string(curator_io::kMaxLeafCapacity) +
                                     "); nothing was added. Lower max_leaf_size");
    }
}

struct TreeStats {
    int64_t nodes = 0, leaves = 0, max_leaf = 0, depth = 0, shortlists = 0;
};

void collect_tree_stats(const faiss::TreeNode* node, TreeStats& s) {
    ++s.nodes;
    s.shortlists += static_cast<int64_t>(node->shortlists.size());
    if (node->children.empty()) {
        ++s.leaves;
        s.max_leaf = std::max(s.max_leaf, static_cast<int64_t>(node->vector_indices.size()));
        s.depth = std::max(s.depth, static_cast<int64_t>(node->level));
    }
    for (const faiss::TreeNode* c : node->children) collect_tree_stats(c, s);
}

json tree_stats_json(const CuratorIndex& index) {
    TreeStats s;
    collect_tree_stats(index.tree_root, s);
    return {{"node_count", s.nodes},
            {"leaf_count", s.leaves},
            {"max_leaf_size", s.max_leaf},
            {"max_depth", s.depth},
            {"shortlist_count", s.shortlists}};
}

// Per-label count of the live IDs that hold the label (label path). A query
// whose label has no live ID matches nothing; Curator would throw on a label
// never granted, and return nothing for one revoked from every ID.
class LabelCounts {
   public:
    LabelCounts() = default;
    LabelCounts(const Attribute& a, size_t count) : attr_(&a), live_(static_cast<size_t>(a.cardinality), 0) {
        for (size_t id = 0; id < count; ++id) add(static_cast<int64_t>(id), 1);
    }
    void add(int64_t id, int64_t delta) {
        auto [b, e] = attr_->labels_of(id);
        for (const int32_t* l = b; l != e; ++l) live_[static_cast<size_t>(*l)] += delta;
    }
    bool any(int32_t label) const {
        return label >= 0 && static_cast<size_t>(label) < live_.size() && live_[static_cast<size_t>(label)] > 0;
    }

   private:
    const Attribute* attr_ = nullptr;
    std::vector<int64_t> live_;
};

// Grant ID `id` every label it carries in `a`, in ascending label order.
void grant_labels(CuratorIndex& index, const Attribute& a, int64_t id) {
    auto [b, e] = a.labels_of(id);
    for (const int32_t* l = b; l != e; ++l) index.grant_access(id, static_cast<faiss::tid_t>(*l));
}

void revoke_labels(CuratorIndex& index, const Attribute& a, int64_t id) {
    auto [b, e] = a.labels_of(id);
    for (const int32_t* l = b; l != e; ++l) index.revoke_access(id, static_cast<faiss::tid_t>(*l));
}

// The internal ID of every known ID (bitmap path): the filter's map from the
// problem's IDs into Curator's ID space, indexed by ID. add_vector_with_ids
// fixes a vector's internal ID, and nothing the runner calls changes it, so
// the map only grows with inserts. It replaces upstream's per-query hash map
// lookups (search_with_bitmap_filter) with one array read per matching ID.
class InternalIds {
   public:
    // Add the internal IDs of IDs [first, first + n), which the index holds.
    void extend(const CuratorIndex& index, size_t first, size_t n) {
        if (first != vids_.size()) throw std::runtime_error("InternalIds: IDs must continue the known IDs");
        std::vector<faiss::ext_vid_t> ext(n);
        std::iota(ext.begin(), ext.end(), static_cast<faiss::ext_vid_t>(first));
        vids_.resize(first + n);
        index.get_label_to_vid_mapping(ext.data(), n, vids_.data() + first);
        for (size_t i = first; i < first + n; ++i)
            if (vids_[i] == static_cast<faiss::int_vid_t>(-1))
                throw std::runtime_error("Curator does not hold ID " + std::to_string(i));
    }
    faiss::int_vid_t operator[](size_t id) const { return vids_[id]; }
    size_t bytes() const { return vids_.size() * sizeof(faiss::int_vid_t); }

   private:
    std::vector<faiss::int_vid_t> vids_;
};

// ---------------------------------------------------------------------------
// Search

// Copy one query's result into the output row, nearest first. Upstream pads
// with (FLT_MAX, -1), and its label search returns the right set but not in
// order (search_one overwrites a heapified output with sorted candidates
// before heap_reorder), so rows are sorted by (distance, ID). Part of the
// search's timed region; `found` is scratch reused across queries.
void finalize_row(const float* D, const faiss::idx_t* I, int k, int64_t* out,
                  std::vector<std::pair<float, int64_t>>& found) {
    found.clear();
    for (int j = 0; j < k; ++j)
        if (I[j] >= 0) found.emplace_back(D[j], static_cast<int64_t>(I[j]));
    std::sort(found.begin(), found.end());
    for (size_t j = 0; j < found.size(); ++j) out[j] = found[j].second;
}

struct SearchContext {
    CuratorIndex* index;
    int label_attr;            // -1: bitmap path
    const LabelCounts* labels;  // label path
    ConditionIndex* cond;      // bitmap path
    const InternalIds* vids;   // bitmap path
    const Bitmap* live;
};

void run_search(RunContext& ctx, const Operation& op, SearchContext& sc, const std::vector<SearchParams>& params) {
    const Problem& exp = *ctx.problem;
    const VectorFile& query = *ctx.query;
    const size_t dim = query.dim();
    const int top_k = exp.top_k();
    // One query per call on one thread, so each query has its own latency.
    omp_set_num_threads(1);
    const bool label_path = sc.label_attr >= 0;
    std::unique_ptr<ConditionEvaluator> evaluator;
    std::unique_ptr<Bitmap> match;
    if (!label_path) {
        const AttributeIndex& attrs = sc.cond->get();
        evaluator = std::make_unique<ConditionEvaluator>(exp, attrs);
        match = std::make_unique<Bitmap>(attrs.count());
    }
    std::vector<faiss::int_vid_t> qualified;
    std::vector<std::pair<float, int64_t>> found;

    const std::string checkpoint = op.raw.at("checkpoint").get<std::string>();
    // Untimed: reading the conditions and the query vectors as float32.
    const std::vector<Condition> conditions = exp.conditions(op.raw.at("workload").get<std::string>());
    const std::vector<int64_t> rows = exp.query_rows(checkpoint);
    std::vector<float> xq(rows.size() * dim);
    for (size_t j = 0; j < rows.size(); ++j) query.row_as_float(static_cast<size_t>(rows[j]), xq.data() + j * dim);
    // The label of each query on the label path (checked to be one per query
    // before any work).
    const size_t label_pred = label_path ? static_cast<size_t>(exp.dnf()[0][0]) : 0;

    for (size_t k = 0; k < params.size(); ++k) {
        sc.index->search_ef = params[k].search_ef;
        sc.index->beam_size = params[k].beam_size;
        sc.index->variance_boost = params[k].variance_boost;
        std::vector<int64_t> ids(rows.size() * static_cast<size_t>(top_k), -1);
        std::vector<float> D(static_cast<size_t>(top_k));
        std::vector<faiss::idx_t> I(static_cast<size_t>(top_k));
        std::vector<double> latency(rows.size()), filter(rows.size()), search(rows.size(), 0.0);
        int64_t searched = 0, short_results = 0;
        double qualified_total = 0.0;
        for (size_t j = 0; j < rows.size(); ++j) {
            const Condition& cond = conditions[static_cast<size_t>(rows[j])];
            const int64_t t0 = now_ns();
            bool any;
            int32_t label = -1;
            if (label_path) {
                // Curator filters by the label itself; only whether a live ID
                // holds it is checked here (O(1)).
                label = cond.values[label_pred].labels[0];
                any = sc.labels->any(label);
            } else {
                // The matching live IDs, as Curator's internal IDs ascending.
                evaluator->evaluate(cond, *sc.live, *match);
                qualified.clear();
                match->for_each([&](size_t id) { qualified.push_back((*sc.vids)[id]); });
                std::sort(qualified.begin(), qualified.end());
                any = !qualified.empty();
            }
            const int64_t t1 = now_ns();
            filter[j] = (t1 - t0) / 1e6;
            latency[j] = filter[j];
            // A query that matches nothing is not searched; it returns -1.
            if (!any) continue;
            if (label_path) {
                sc.index->search(1, xq.data() + j * dim, top_k, static_cast<faiss::tid_t>(label), D.data(), I.data());
            } else {
                // Curator's own work for an arbitrary ID set: its temporary
                // index over the listed vectors, and the search of it.
                sc.index->search_with_bitmap_filter_optimized(1, xq.data() + j * dim, top_k, qualified.data(),
                                                              qualified.size(), D.data(), I.data());
                qualified_total += static_cast<double>(qualified.size());
            }
            // Writing the result nearest first into the output row is part
            // of the search.
            finalize_row(D.data(), I.data(), top_k, ids.data() + j * static_cast<size_t>(top_k), found);
            const int64_t t2 = now_ns();
            search[j] = (t2 - t1) / 1e6;
            latency[j] = (t2 - t0) / 1e6;
            if (ids[j * static_cast<size_t>(top_k) + static_cast<size_t>(top_k) - 1] < 0) ++short_results;
            ++searched;
        }
        json stats = {{"search_path", label_path ? "label" : "bitmap"},
                      {"searched_queries", searched},
                      {"unsatisfiable_queries", static_cast<int64_t>(rows.size()) - searched},
                      {"short_result_queries", short_results}};
        stats["qualified_count_mean"] =
                !label_path && searched ? json(qualified_total / static_cast<double>(searched)) : json(nullptr);
        write_search_outputs(ctx.args.out, checkpoint, k, static_cast<size_t>(top_k), ids, latency, &filter, &search,
                             &stats);
    }
}

// ---------------------------------------------------------------------------
// Updates

// Apply one update operation, timed per item (single) or as a whole (batch).
// On the bitmap path the update is then noted in the condition index
// (untimed; ConditionIndex::updated).
void run_update(RunContext& ctx, const Operation& op, CuratorIndex& index, DatasetState& state, int label_attr,
                LabelCounts& labels, ConditionIndex* cond_index, InternalIds* vids, const BaseReader& base) {
    Problem& exp = *ctx.problem;
    // Untimed: reading the inputs and checking them against the state.
    const Update u = read_update(exp, op);
    state.check(u);
    const bool single = ctx.config.execution == "single";
    const size_t n = u.count;
    const Attribute* attr = label_attr >= 0 ? &exp.attributes()[static_cast<size_t>(label_attr)] : nullptr;
    std::vector<double> seconds;
    double total = 0.0;
    const auto timed = [](auto&& f) {
        const int64_t t0 = now_ns();
        f();
        return (now_ns() - t0) / 1e9;
    };
    // Updates run on one thread, whatever build_threads is, so update times
    // compare across methods and do not depend on the machine's CPU count.
    omp_set_num_threads(1);

    if (u.op == "insert") {
        // Curator takes the problem IDs as its external IDs.
        const std::vector<float> x = base.rows(static_cast<size_t>(u.first_id), n);
        check_leaf_capacity(index, x.data(), n);
        std::vector<faiss::idx_t> xids(n);
        std::iota(xids.begin(), xids.end(), static_cast<faiss::idx_t>(u.first_id));
        const size_t d = static_cast<size_t>(index.d);
        if (single) {
            // One row: add_vector_with_ids (itself a loop over rows) and the
            // row's grants.
            for (size_t i = 0; i < n; ++i)
                seconds.push_back(timed([&] {
                    index.add_vector_with_ids(1, x.data() + i * d, &xids[i]);
                    if (attr) grant_labels(index, *attr, xids[i]);
                }));
        } else {
            total = timed([&] {
                index.add_vector_with_ids(static_cast<faiss::idx_t>(n), x.data(), xids.data());
                if (attr)
                    for (size_t i = 0; i < n; ++i) grant_labels(index, *attr, xids[i]);
            });
        }
        state.apply(u, exp);
        if (attr)
            for (size_t i = 0; i < n; ++i) labels.add(xids[i], 1);
        // Untimed, as the condition evaluator's upkeep: the filter's internal
        // IDs of the inserted IDs.
        if (vids) vids->extend(index, static_cast<size_t>(u.first_id), n);
    } else if (u.op == "delete") {
        // Curator has no vector removal: on the label path the ID loses its
        // labels (revoke_access); on both paths it leaves the live bitmap.
        const auto item = [&](size_t i) {
            if (attr) revoke_labels(index, *attr, u.ids[i]);
            state.apply_item(u, i, exp);
        };
        if (single) {
            for (size_t i = 0; i < n; ++i) seconds.push_back(timed([&] { item(i); }));
        } else {
            total = timed([&] {
                for (size_t i = 0; i < n; ++i) item(i);
            });
        }
        if (attr)
            for (int64_t id : u.ids) labels.add(id, -1);
    } else if (single) {
        // update_attr: a numeric attribute, which only the shared evaluator
        // reads; the index is unchanged.
        for (size_t i = 0; i < n; ++i) seconds.push_back(timed([&] { state.apply_item(u, i, exp); }));
    } else {
        total = timed([&] { state.apply(u, exp); });
    }
    if (single) {
        for (double s : seconds) total += s;
    } else {
        seconds.assign(1, total / static_cast<double>(n));
    }
    const json rebuild = cond_index ? cond_index->updated(u, state.known()) : json();
    write_update_outputs(ctx.args.out, u, ctx.config.execution, seconds, total, 0.0,
                         {{"ntotal", index.ntotal}, {"live_count", state.live_count()}}, rebuild);
}

// What the problem and run.json decide, checked before any work.
struct Plan {
    int label_attr = -1;  // the label path's attribute, or -1 (bitmap path)
    BuildParams build;
};

Plan plan_run(const RunContext& ctx) {
    const Problem& exp = *ctx.problem;
    Plan plan;
    const size_t count = exp.ops()[0].raw.at("count").get<size_t>();
    const int label_attr = label_attribute(exp);
    plan.label_attr = label_attr;
    size_t labels_in_build = 0;
    if (label_attr >= 0) {
        const Attribute& a = exp.attributes()[static_cast<size_t>(label_attr)];
        labels_in_build = check_labels(a, count);
        // Curator's label index answers one label per query.
        const size_t pred = static_cast<size_t>(exp.dnf()[0][0]);
        for (const Operation& op : exp.ops()) {
            if (op.op != "search") continue;
            for (const Condition& c : exp.conditions(op.raw.at("workload").get<std::string>()))
                if (c.values[pred].labels.size() != 1)
                    throw Unsupported("curator: a label condition must hold exactly one label (workload " +
                                      op.raw.at("workload").get<std::string>() + ")");
        }
    }
    if (exp.base().count > (size_t{1} << 32)) throw Unsupported("curator: more than 2^32 IDs");
    plan.build = parse_build(ctx.config.build, static_cast<int>(exp.base().dim), labels_in_build);
    return plan;
}

// The index key (runner.h, "Saved indexes"): besides the build parameters,
// the search path and the label path's attribute, whose labels the index
// holds (an index saved for another attribute would answer with its labels).
json index_key_of(const Problem& exp, const Plan& plan) {
    const json attribute =
            plan.label_attr >= 0 ? json(exp.attributes()[static_cast<size_t>(plan.label_attr)].name) : json(nullptr);
    return {{"index_params", index_params_json(plan.build.index)},
            {"search_path", plan.label_attr >= 0 ? "label" : "bitmap"},
            {"label_attribute", attribute}};
}

json index_key(RunContext& ctx) { return index_key_of(*ctx.problem, plan_run(ctx)); }

void run(RunContext& ctx) {
    Problem& exp = *ctx.problem;
    // Never let the label search run its queries in parallel.
    unsetenv("BATCH_QUERY");
    // Check everything before doing any work.
    const size_t count = exp.ops()[0].raw.at("count").get<size_t>();
    const Plan plan = plan_run(ctx);
    const int label_attr = plan.label_attr;
    const BuildParams& build = plan.build;
    const json key = index_key_of(exp, plan);
    std::vector<SearchParams> search;
    for (const json& s : ctx.config.search) search.push_back(parse_search(s, exp.top_k()));
    check_keys(ctx.config.update, {"execution", "condition_index"}, "update");
    if (openblas_set_num_threads) openblas_set_num_threads(1);
    ctx.environment["build_threads"] = build.threads;
    const char* search_path = label_attr >= 0 ? "label" : "bitmap";

    ctx.query = open_dataset(ctx.args.query, exp.query(), "query", false);
    const std::optional<NpyArray> id_to_row = exp.id_to_row();
    const BaseReader base{ctx, id_to_row ? id_to_row->as<int64_t>() : nullptr};
    const Attribute* attr = label_attr >= 0 ? &exp.attributes()[static_cast<size_t>(label_attr)] : nullptr;

    std::unique_ptr<CuratorIndex> index;
    int64_t index_bytes = -1;  // the saved size, once known
    omp_set_num_threads(build.threads);
    if (!ctx.args.index_in.empty()) {
        const std::string dir = ctx.args.index_in;
        const json info = read_json_file(dir + "/" + kIndexInfoFile);
        check_index_info(info, version_info(), exp, key);
        const int64_t t0 = now_ns();
        std::unique_ptr<CuratorIndex> loaded;
        IndexParams params;
        base.with([&](auto&& vector_of) {
            std::tie(loaded, params) = curator_io::read_curator_index(
                    dir + "/" + kIndexFile, [&](uint32_t id, float* out) {
                        // A damaged file must fail here, not read past the base.
                        if (id >= count) throw std::runtime_error("the saved index holds ID " + std::to_string(id) +
                                                                  ", outside the built IDs");
                        vector_of(id, out);
                    });
        });
        const int64_t t1 = now_ns();
        if (loaded->ntotal != static_cast<faiss::idx_t>(count) || params.d != build.index.d)
            throw std::runtime_error("the saved index does not match the build operation");
        index = std::move(loaded);
        report_loaded_build(ctx.summary, info);
        ctx.summary["load_time_sec"] = (t1 - t0) / 1e9;
    } else {
        // Untimed input preparation: the base vectors of the built IDs, by ID
        // (the flat storage copies them; x is released at the end of the build).
        std::vector<float> x = base.rows(0, count);
        std::vector<faiss::idx_t> xids(count);
        std::iota(xids.begin(), xids.end(), faiss::idx_t{0});
        // Timed: constructing the index and training on all the built
        // vectors (the tree's k-means), as upstream's benchmarks do; the
        // tenant argument is ignored.
        int64_t t0 = now_ns();
        index = curator_io::make_index(build.index);
        index->train(static_cast<faiss::idx_t>(count), x.data(), 0);
        double seconds = (now_ns() - t0) / 1e9;
        // Untimed: the leaf capacity check.
        check_leaf_capacity(*index, x.data(), count);
        // Timed: adding the vectors in ID order, then granting every label of
        // each ID, IDs in order and labels ascending.
        t0 = now_ns();
        index->add_vector_with_ids(static_cast<faiss::idx_t>(count), x.data(), xids.data());
        if (attr)
            for (size_t id = 0; id < count; ++id) grant_labels(*index, *attr, static_cast<int64_t>(id));
        seconds += (now_ns() - t0) / 1e9;
        ctx.summary["index_source"] = "built";
        ctx.summary["build_time_sec"] = seconds;
        ctx.summary["build_peak_rss_bytes"] = peak_rss_bytes();
        if (!ctx.args.index_out.empty()) {
            // Saving is not part of the build time.
            const std::string dir = ctx.args.index_out;
            std::filesystem::create_directories(dir);
            index_bytes = static_cast<int64_t>(curator_io::write_curator_index(*index, dir + "/" + kIndexFile));
            write_json(dir + "/" + kIndexInfoFile,
                       index_info_json(version_info(), exp, key,
                                       {{"build", ctx.config.build},
                                        {"build_time_sec", seconds},
                                        {"index_size_bytes", index_bytes}}));
        }
    }
    // Curator's own facts: the search path, the tree and the labels it holds.
    ctx.summary["curator"] = {{"search_path", search_path},
                              {"tree_stats", tree_stats_json(*index)},
                              {"label_count", static_cast<int64_t>(index->tid_allocator.label_to_id.size())}};

    // Untimed, outside the build: the live IDs, and either the per-label live
    // counts (label path) or the filter's structures (bitmap path): the shared
    // condition evaluator's index over the attributes of the built IDs and
    // their internal IDs.
    DatasetState state(exp.base().count, count);
    LabelCounts labels;
    std::unique_ptr<ConditionIndex> cond_index;
    std::unique_ptr<InternalIds> vids;
    if (attr) {
        labels = LabelCounts(*attr, count);
    } else {
        cond_index = std::make_unique<ConditionIndex>(exp, count, ctx.config.condition_index);
        vids = std::make_unique<InternalIds>();
        const int64_t t_cond = now_ns();
        cond_index->get();
        vids->extend(*index, 0, count);
        ctx.summary["condition_index_build_sec"] = (now_ns() - t_cond) / 1e9;
        ctx.summary["condition_index_bytes"] = cond_index->get().bytes() + state.live().bytes() + vids->bytes();
    }
    // The structures the benchmark adds for the conditions on the bitmap path:
    // the evaluator's index and the internal IDs (not the live bitmap). The
    // label path uses Curator's own label index (0; LabelCounts is not
    // counted).
    ctx.summary["aux_size_bytes"] = attr ? 0 : static_cast<int64_t>(cond_index->get().bytes() + vids->bytes());
    if (index_bytes < 0) index_bytes = static_cast<int64_t>(curator_io::curator_index_bytes(*index));
    ctx.summary["index_size_bytes"] = index_bytes;
    ctx.summary["vector_mode"] = exp.base().dtype == "float32" ? "native" : "float32";
    start_search_rss(ctx);

    SearchContext sc{index.get(), label_attr, &labels, cond_index.get(), vids.get(), &state.live()};
    for (const Operation& op : exp.ops()) {
        if (op.op == "build") continue;
        report_progress(ctx, op);
        if (op.op == "search") {
            run_search(ctx, op, sc, search);
        } else {
            run_update(ctx, op, *index, state, label_attr, labels, cond_index.get(), vids.get(), base);
        }
    }
    if (cond_index) ctx.summary["condition_index_update_sec"] = cond_index->update_seconds();
}

}  // namespace

int main(int argc, char** argv) { return runner_main(argc, argv, version_info(), run, index_key); }
