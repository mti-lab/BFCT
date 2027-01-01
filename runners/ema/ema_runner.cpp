// ema: the EMA (Edge Marker) runner.
//
// EMA is a two-layer HNSW graph (hnswlib's HierarchicalNSW, extended
// upstream) whose layer-0 edges carry an Edge Marker per attribute: a bit set
// of the attribute buckets of the vectors behind the edge. The upper layer is
// the vector nearest to each k-means centroid. A query passes its condition
// as a DNF over the attributes; the search skips the edges whose markers
// cannot match, and checks every result against the attribute values the
// index keeps. EMA evaluates the conditions itself, so this runner does not
// use the shared condition evaluator (condition.h): it translates each
// query's condition into EMA's DNF, and EMA turns the DNF into marker bits,
// both inside the query's timed region.
//
// The build follows upstream's Python build (tests/hashann.py, the bindings'
// add_items): the k-means level plan (faiss), the Edge Marker codebook from
// the attribute values of the built vectors (init_attr_mapping), then
// addPoint of every vector in ID order with the vector's level. Updates use
// EMA's own API: addPoint (insert), markDelete / deleteItems (delete, single /
// batch), updateAttrByLabel / batchUpdateAttrByLabel (update_attr). EMA labels
// are problem IDs.
#include <omp.h>

// hnswlib.h defines USE_SSE / USE_AVX / USE_AVX512 from the compiler's macros.
#include <hnswlib.h>

#include <faiss/Clustering.h>
#include <faiss/IndexFlat.h>
#include <faiss/utils/random.h>
#include <faiss/utils/simd_levels.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <limits>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include "bfct_bench/faiss_metric.h"
#include "bfct_bench/hnsw_space.h"
#include "bfct_bench/runner.h"

// faiss links a BLAS whose sgemm the k-means calls; keep OpenBLAS from
// starting its own threads (the k-means parallelizes through OpenMP). Declared
// weak so the runner links against any BLAS.
extern "C" void openblas_set_num_threads(int) __attribute__((weak));

using namespace bfct_bench;

namespace {

constexpr const char* kName = "ema";
constexpr const char* kVersion = "0.1.0";
// The index file (upstream's saveIndex) and the facts recorded next to it.
constexpr const char* kIndexFile = "index.ema";
constexpr const char* kIndexInfoFile = "index_info.json";

using EmaIndex = hnswlib::HierarchicalNSW<float>;
// One vector's attributes in EMA's form: per attribute, a numeric value (one
// int) or the vector's labels.
using Record = std::vector<std::vector<int>>;
// One query in EMA's form: dnf[term][attribute] = values (numeric: closed
// [lo, hi] pairs, any of which may hold; label: labels that must all be
// present, or with mode 0 any of which; empty: no constraint).
using Dnf = std::vector<Record>;
// EMA's check mode per term and attribute: -1 (its default: existence for a
// range, superset for labels) or 0 (existence: any of the labels, label_any).
using DnfModes = std::vector<std::vector<int8_t>>;

// Defaults of the build parameters.
constexpr int kDefaultM = 40;
constexpr int kDefaultEfConstruction = 300;
constexpr int kDefaultFtBits = 128;
constexpr int64_t kDefaultSeed = 1234;
// Upstream's k-means: 25 iterations, at most 2,560,000 training vectors.
constexpr int kKmeansIterations = 25;
constexpr size_t kKmeansMaxTrain = 2560000;
// Upstream's limits: M is capped at 10000; build_dnf_predicate builds each
// attribute's marker bits in a 256-byte buffer (2048 bits), and ft_bits must
// be a multiple of 8 (both only asserted upstream).
constexpr int kMaxM = 10000;
constexpr int kMaxFtBits = 2048;
// Defaults of the search parameters.
constexpr int kDefaultEfTop = 1;
constexpr int kDefaultMinDeg = 8;

const char* simd_variant() {
#if defined(USE_AVX512)
    return "avx512";
#elif defined(USE_AVX)
    return "avx";
#elif defined(USE_SSE)
    return "sse";
#else
    return "none";
#endif
}

json build_info() {
    return {
        {"compiler", EMA_RUNNER_CXX_COMPILER},
        {"cxx_flags", EMA_RUNNER_CXX_FLAGS},
        {"build_type", EMA_RUNNER_BUILD_TYPE},
        // The predefined macros of the flags on the building machine (part of
        // index_version): what -march=native resolved to.
        {"target_hash", EMA_RUNNER_TARGET_HASH},
        {"hnswlib_simd", simd_variant()},
        {"faiss_opt_level", EMA_RUNNER_FAISS_OPT_LEVEL},
        {"blas", EMA_RUNNER_BLAS},
        {"sanitize", EMA_RUNNER_SANITIZE},
    };
}

json version_info() {
    return {
        {"name", kName},
        {"version", kVersion},
        {"index_version", EMA_RUNNER_INDEX_VERSION},
        {"capabilities",
         {{"operations", {"build", "search", "insert", "delete", "update_attr"}},
          {"predicate_kinds", {"range", "label", "label_any"}},
          {"expression", "any, up to 16 terms in disjunctive normal form; int32 numeric attributes only"},
          {"metrics", {"l2", "ip"}},
          {"native_dtypes", {"float32"}},
          {"save_index", true}}},
        {"build", build_info()},
        // What the run picks (runner.h): the BLAS library and the SIMD level
        // of faiss's dynamic dispatch. Part of the index cache key.
        {"index_env", index_env(faiss::SIMDConfig::get_level_name())},
    };
}

// ---------------------------------------------------------------------------
// Parameters

struct BuildParams {
    int M = kDefaultM;  // layer 0 holds up to 2 * M edges
    int ef_construction = kDefaultEfConstruction;
    int ft_bits = kDefaultFtBits;  // Edge Marker bits per attribute, a multiple of 8
    bool edge_level_ft = true;     // one marker per edge (EMA's layout); false: one per vector
    int64_t n_centroids = 0;  // 0: upstream's min(4 * floor(sqrt(N)), N)
    int64_t seed = kDefaultSeed;
    int threads = 1;          // resolved: 0 became the available CPU count
};

struct SearchParams {
    int ef = 0;
    int ef_top = kDefaultEfTop;  // candidate list size in the upper layer
    bool use_ft = true;          // skip edges by their markers
    // When a vector has fewer matching edges than ft_routing_min_deg, also route
    // (not return results) through non-matching ones up to that number, taken
    // from the start of the neighbour list or (backfill_tail) from its end.
    bool ft_routing = true;
    int ft_routing_min_deg = kDefaultMinDeg;
    bool ft_routing_backfill_tail = false;
};

bool bool_param(const json& obj, const char* key, const std::string& where) {
    const json& v = obj.at(key);
    if (!v.is_boolean()) throw std::runtime_error(where + "." + key + " must be a bool");
    return v.get<bool>();
}

BuildParams parse_build(const json& b) {
    check_keys(b, {"M", "ef_construction", "ft_bits", "edge_level_ft", "n_centroids", "seed", "build_threads"},
               "build");
    BuildParams p;
    constexpr int64_t kIntMax = std::numeric_limits<int>::max();
    if (b.contains("M")) p.M = static_cast<int>(int_param(b, "M", "build", 2, kMaxM));
    if (b.contains("ef_construction"))
        p.ef_construction = static_cast<int>(int_param(b, "ef_construction", "build", 1, kIntMax));
    if (b.contains("ft_bits")) {
        p.ft_bits = static_cast<int>(int_param(b, "ft_bits", "build", 8, kMaxFtBits));
        if (p.ft_bits % 8 != 0) throw std::runtime_error("build.ft_bits must be a multiple of 8");
    }
    if (b.contains("edge_level_ft")) p.edge_level_ft = bool_param(b, "edge_level_ft", "build");
    if (b.contains("n_centroids") && !b.at("n_centroids").is_null())
        p.n_centroids = int_param(b, "n_centroids", "build", 1, kIntMax);
    // faiss's ClusteringParameters::seed is an int.
    if (b.contains("seed")) p.seed = int_param(b, "seed", "build", 0, kIntMax);
    const int threads = b.contains("build_threads") ? static_cast<int>(int_param(b, "build_threads", "build", 0, 4096))
                                                    : 1;
    p.threads = threads == 0 ? available_cpus() : threads;
    return p;
}

SearchParams parse_search(const json& s, int top_k) {
    check_keys(s, {"ef", "ef_top", "use_ft", "ft_routing", "ft_routing_min_deg", "ft_routing_backfill_tail"},
               "search");
    constexpr int64_t kIntMax = std::numeric_limits<int>::max();
    SearchParams p;
    if (!s.contains("ef")) throw std::runtime_error("search.ef is required");
    // EMA returns at most ef results, so ef below top_k could never fill a row.
    p.ef = static_cast<int>(int_param(s, "ef", "search", top_k, kIntMax));
    if (s.contains("ef_top")) p.ef_top = static_cast<int>(int_param(s, "ef_top", "search", 1, kIntMax));
    if (s.contains("use_ft")) p.use_ft = bool_param(s, "use_ft", "search");
    if (s.contains("ft_routing")) p.ft_routing = bool_param(s, "ft_routing", "search");
    if (s.contains("ft_routing_min_deg"))
        p.ft_routing_min_deg = static_cast<int>(int_param(s, "ft_routing_min_deg", "search", 0, kIntMax));
    if (s.contains("ft_routing_backfill_tail"))
        p.ft_routing_backfill_tail = bool_param(s, "ft_routing_backfill_tail", "search");
    return p;
}

// The build parameters that shape the saved index, resolved, as recorded next
// to it and compared when loading. build_threads is not included.
json index_params_json(const BuildParams& p, int64_t n_centroids) {
    return {{"M", p.M},
            {"ef_construction", p.ef_construction},
            {"ft_bits", p.ft_bits},
            {"edge_level_ft", p.edge_level_ft},
            {"n_centroids", n_centroids},
            {"seed", p.seed}};
}

// The index key (runner.h, "Saved indexes"): the resolved build parameters.
json index_key_of(const BuildParams& p, int64_t n_centroids) {
    return {{"index_params", index_params_json(p, n_centroids)}};
}

// ---------------------------------------------------------------------------
// Attributes and conditions in EMA's form

// EMA holds every attribute of the problem, in manifest order: a numeric
// attribute as one int ("numerical", type 0), a label attribute as a label set
// ("categorical", type 1). The labels of every label attribute lie in
// [0, max_cate_size).
struct Layout {
    std::vector<int> attr_types;
    int max_cate_size = 0;
};

// Throws Unsupported for a problem EMA cannot hold or answer.
Layout check_problem(const Problem& exp) {
    Layout layout;
    if (exp.attributes().empty()) throw Unsupported("EMA needs at least one attribute");
    for (const Attribute& a : exp.attributes()) {
        if (a.kind == AttributeKind::kNumeric) {
            // EMA stores attribute values as int.
            if (a.dtype != "int32")
                throw Unsupported("attribute " + a.name + ": EMA holds integer attributes only, not " + a.dtype);
            layout.attr_types.push_back(0);
        } else {
            if (a.cardinality > std::numeric_limits<int>::max())
                throw Unsupported("attribute " + a.name + ": too many labels");
            layout.attr_types.push_back(1);
            layout.max_cate_size = std::max(layout.max_cate_size, static_cast<int>(a.cardinality));
        }
    }
    if (exp.dnf().size() > static_cast<size_t>(EmaIndex::DNF_MAX_TERMS))
        throw Unsupported("the expression has " + std::to_string(exp.dnf().size()) +
                          " terms in disjunctive normal form; EMA takes at most " +
                          std::to_string(EmaIndex::DNF_MAX_TERMS));
    // EMA takes one label condition per attribute and term, with one mode.
    if (const auto shared = label_any_sharing_attribute(exp))
        throw Unsupported("predicate " + shared->first->id + " (label_any) shares its attribute with " +
                          shared->second->id + " in one DNF term");
    return layout;
}

// The attributes of `id` with the current values of the problem.
Record record_of(const Problem& exp, int64_t id) {
    Record r(exp.attributes().size());
    for (size_t j = 0; j < r.size(); ++j) {
        const Attribute& a = exp.attributes()[j];
        if (a.kind == AttributeKind::kNumeric) {
            // int32 values are held exactly as double.
            r[j].push_back(static_cast<int>(a.values[static_cast<size_t>(id)]));
        } else {
            auto [b, e] = a.labels_of(id);
            r[j].assign(b, e);
        }
    }
    return r;
}

// The closed int intervals of the int32 values inside the closed double
// intervals [low, high]: [ceil(low), floor(high)], clamped to int32; empty
// ones are dropped. For an int value x, low <= x <= high exactly when
// ceil(low) <= x <= floor(high), so the translation changes no match.
std::vector<std::pair<int, int>> int_intervals(const std::vector<std::pair<double, double>>& intervals) {
    constexpr double kMin = std::numeric_limits<int>::min(), kMax = std::numeric_limits<int>::max();
    std::vector<std::pair<int, int>> out;
    for (const auto& [low, high] : intervals) {
        const double lo = std::max(std::ceil(low), kMin), hi = std::min(std::floor(high), kMax);
        if (lo <= hi) out.emplace_back(static_cast<int>(lo), static_cast<int>(hi));
    }
    return out;
}

// Intersection of two ascending lists of disjoint closed intervals.
std::vector<std::pair<int, int>> intersect(const std::vector<std::pair<int, int>>& a,
                                           const std::vector<std::pair<int, int>>& b) {
    std::vector<std::pair<int, int>> out;
    size_t i = 0, j = 0;
    while (i < a.size() && j < b.size()) {
        const int lo = std::max(a[i].first, b[j].first), hi = std::min(a[i].second, b[j].second);
        if (lo <= hi) out.emplace_back(lo, hi);
        (a[i].second < b[j].second ? i : j)++;
    }
    return out;
}

// Translate one query's condition into EMA's DNF (inside the query's timed
// region; see run_search).
// Within a term, the range predicates on one attribute intersect and the
// label predicates on one attribute pool their labels (all must be present).
// A label_any predicate (alone on its attribute in the term, see
// check_problem) takes EMA's existence mode. Every label lies in the label
// space (Problem::conditions rejects any other). A term that cannot match
// (a range left empty, or a label_any predicate with no label) is dropped: an
// empty list would mean "no constraint" to EMA. Returns false if no term is
// left.
bool to_ema_dnf(const Problem& exp, const Condition& cond, Dnf& dnf, DnfModes& modes) {
    const size_t n_attr = exp.attributes().size();
    dnf.clear();
    modes.clear();
    std::vector<std::vector<std::pair<int, int>>> ranges(n_attr);
    std::vector<char> ranged(n_attr);
    for (const std::vector<int>& term : exp.dnf()) {
        Record t(n_attr);
        std::vector<int8_t> mode(n_attr, -1);
        std::fill(ranged.begin(), ranged.end(), 0);
        bool satisfiable = true;
        for (int p : term) {
            const Predicate& pred = exp.predicates()[static_cast<size_t>(p)];
            const size_t a = static_cast<size_t>(pred.attribute);
            const PredicateValue& v = cond.values[static_cast<size_t>(p)];
            if (pred.kind == PredicateKind::kRange) {
                std::vector<std::pair<int, int>> ints = int_intervals(v.intervals);
                ranges[a] = ranged[a] ? intersect(ranges[a], ints) : std::move(ints);
                ranged[a] = 1;
                if (ranges[a].empty()) satisfiable = false;
            } else if (pred.kind == PredicateKind::kLabelAny) {
                t[a].insert(t[a].end(), v.labels.begin(), v.labels.end());
                mode[a] = 0;
                if (t[a].empty()) satisfiable = false;
            } else {
                t[a].insert(t[a].end(), v.labels.begin(), v.labels.end());
            }
            if (!satisfiable) break;
        }
        if (!satisfiable) continue;
        for (size_t a = 0; a < n_attr; ++a) {
            if (ranged[a]) {
                for (const auto& [lo, hi] : ranges[a]) {
                    t[a].push_back(lo);
                    t[a].push_back(hi);
                }
            } else if (!t[a].empty()) {
                std::sort(t[a].begin(), t[a].end());
                t[a].erase(std::unique(t[a].begin(), t[a].end()), t[a].end());
            }
        }
        dnf.push_back(std::move(t));
        modes.push_back(std::move(mode));
    }
    return !dnf.empty();
}

// ---------------------------------------------------------------------------
// Index

// The base vectors are read with vectors_by_id (runner.h) as one array: the
// k-means takes the whole base as one array.

// Upstream's number of centroids: min(4 * floor(sqrt(N)), N).
int64_t default_centroids(size_t n) {
    return std::min<int64_t>(static_cast<int64_t>(std::floor(std::sqrt(static_cast<double>(n)))) * 4,
                             static_cast<int64_t>(n));
}

// The number of centroids of a build of `count` vectors.
int64_t resolved_centroids(const BuildParams& build, size_t count) {
    const int64_t n_centroids = build.n_centroids ? build.n_centroids : default_centroids(count);
    if (n_centroids > static_cast<int64_t>(count))
        throw std::runtime_error("build.n_centroids exceeds the number of built vectors");
    return n_centroids;
}

// A flat faiss index returns distances for L2 and similarities for the inner
// product. Multiplied by this sign, a smaller value is nearer under every metric.
float nearer_sign(Metric metric) {
    switch (metric) {
        case Metric::kL2:
            return 1.0f;
        case Metric::kIp:
            return -1.0f;
    }
    throw std::logic_error("nearer_sign: unhandled metric");
}

// Upstream's level plan (tests/hashann.py, clustering and
// closest_cluster_representatives): k-means with faiss (the problem's metric,
// not spherical, 25 iterations, `seed`), every vector assigned to its nearest
// centroid, and of each non-empty cluster the vector nearest to its centroid
// (ties: the smaller ID) goes to the upper layer (level 1). An empty cluster gives no vector. Above
// 2,560,000 vectors, the k-means trains on that many vectors drawn with
// faiss's rand_perm(seed) (upstream draws them with numpy).
std::vector<int> kmeans_levels(const float* x, size_t n, size_t d, int64_t k, int64_t seed, Metric metric,
                               json& stats) {
    std::vector<float> sample;
    const float* train = x;
    size_t n_train = n;
    if (n > kKmeansMaxTrain) {
        std::vector<int> perm(n);
        faiss::rand_perm(perm.data(), n, seed);
        perm.resize(kKmeansMaxTrain);
        std::sort(perm.begin(), perm.end());
        sample.resize(kKmeansMaxTrain * d);
        for (size_t i = 0; i < kKmeansMaxTrain; ++i)
            std::copy(x + static_cast<size_t>(perm[i]) * d, x + (static_cast<size_t>(perm[i]) + 1) * d,
                      sample.data() + i * d);
        train = sample.data();
        n_train = kKmeansMaxTrain;
    }
    faiss::Clustering clustering(static_cast<int>(d), static_cast<int>(k));
    clustering.niter = kKmeansIterations;
    clustering.seed = static_cast<int>(seed);
    // As upstream's clustering makes them: flat indexes of the metric.
    const faiss::MetricType flat_metric = to_faiss_metric(metric);
    {
        faiss::IndexFlat assigner(static_cast<faiss::idx_t>(d), flat_metric);
        clustering.train(static_cast<faiss::idx_t>(n_train), train, assigner);
    }
    sample = std::vector<float>();

    faiss::IndexFlat centroids(static_cast<faiss::idx_t>(d), flat_metric);
    centroids.add(k, clustering.centroids.data());
    const float sign = nearer_sign(metric);
    std::vector<float> best_distance(static_cast<size_t>(k), std::numeric_limits<float>::infinity());
    std::vector<int64_t> best_id(static_cast<size_t>(k), -1);
    // Assign in blocks of 65,536 vectors, as upstream does.
    constexpr size_t kBlock = 65536;
    std::vector<float> distance(kBlock);
    std::vector<faiss::idx_t> group(kBlock);
    for (size_t start = 0; start < n; start += kBlock) {
        const size_t m = std::min(kBlock, n - start);
        centroids.search(static_cast<faiss::idx_t>(m), x + start * d, 1, distance.data(), group.data());
        for (size_t i = 0; i < m; ++i) {
            // As upstream (closest_cluster_representatives), refuse an
            // assignment that is not a cluster or has no finite distance.
            if (group[i] < 0 || group[i] >= k || !std::isfinite(distance[i]))
                throw std::runtime_error("k-means: invalid centroid assignment of vector " +
                                         std::to_string(start + i));
            const size_t g = static_cast<size_t>(group[i]);
            // IDs ascend, so a strict comparison keeps the smaller ID on ties.
            const float rank = sign * distance[i];
            if (rank < best_distance[g]) {
                best_distance[g] = rank;
                best_id[g] = static_cast<int64_t>(start + i);
            }
        }
    }
    std::vector<int> levels(n, 0);
    int64_t empty = 0;
    for (int64_t id : best_id) {
        if (id < 0) ++empty;
        else levels[static_cast<size_t>(id)] = 1;
    }
    stats["n_centroids"] = k;
    stats["kmeans_train_size"] = n_train;
    stats["kmeans_empty_clusters"] = empty;
    stats["level1_count"] = k - empty;
    return levels;
}

// Add vectors x[i] with labels first_id + i, as upstream's add_items does:
// the labels are registered in the codebook first (so that new labels get
// their marker slots in input order), on an empty index the first vector is
// added alone, and the rest on `threads` threads (one thread for at most
// 4 * threads vectors).
void add_items(EmaIndex& index, const float* x, size_t d, int64_t first_id, const std::vector<Record>& records,
               const std::vector<int>& levels, int threads) {
    const size_t n = records.size();
    if (n == 0) return;
    if (n <= static_cast<size_t>(threads) * 4) threads = 1;
    index.register_attr_values(records);
    size_t start = 0;
    if (index.cur_element_count == 0) {
        index.addPoint(x, static_cast<hnswlib::labeltype>(first_id), records[0], false, levels[0]);
        start = 1;
    }
    hnswlib::ParallelFor(start, n, static_cast<size_t>(threads), [&](size_t i, size_t) {
        index.addPoint(x + i * d, static_cast<hnswlib::labeltype>(first_id + static_cast<int64_t>(i)), records[i],
                       false, levels[i]);
    });
}

// Index size: the size of the file saveIndex writes without the vectors
// (patch 0002). `saved` is a file saved so from the current state, or empty
// to save one into `scratch` and remove it.
int64_t index_size_bytes(EmaIndex& index, const std::string& saved, const std::string& scratch) {
    std::string path = saved;
    if (path.empty()) {
        path = scratch;
        index.saveIndex(path, /*with_vectors=*/false);
    }
    const int64_t bytes = static_cast<int64_t>(std::filesystem::file_size(path));
    if (saved.empty()) std::filesystem::remove(path);
    return bytes;
}

// Number of IDs the index will hold once every insert of the problem has
// been applied.
size_t final_count(const Problem& exp, size_t count) {
    size_t total = count;
    for (const Operation& op : exp.ops())
        if (op.op == "insert") total += op.raw.at("count").get<size_t>();
    return total;
}

// The capacity EMA grows to when `needed` vectors do not fit: the current one
// grown by half (at least one vector) as often as needed. An index in use does
// not know how many vectors will come, so it grows when it is full; the DIGRA
// runner grows the same way. Callers time it with the insert.
size_t grown_capacity(size_t capacity, size_t needed) {
    while (capacity < needed) capacity += std::max<size_t>(1, capacity / 2);
    return capacity;
}

void grow_to_fit(EmaIndex& index, size_t needed) {
    if (needed > index.max_elements_) index.resizeIndex(grown_capacity(index.max_elements_, needed));
}

// ---------------------------------------------------------------------------
// Operations

// Search every evaluated query of one search operation with every search
// parameter set.
void run_search(RunContext& ctx, const Operation& op, EmaIndex& index, const Bitmap& live,
                const std::vector<SearchParams>& params) {
    const Problem& exp = *ctx.problem;
    const VectorFile& query = *ctx.query;
    const size_t dim = query.dim();
    const size_t top_k = static_cast<size_t>(exp.top_k());
    // One query per call on one thread, so each query has its own latency.
    omp_set_num_threads(1);

    const std::string checkpoint = op.raw.at("checkpoint").get<std::string>();
    // Untimed: reading the conditions and the query vectors as float32.
    const std::vector<Condition> conditions = exp.conditions(op.raw.at("workload").get<std::string>());
    const std::vector<int64_t> rows = exp.query_rows(checkpoint);
    std::vector<float> xq(rows.size() * dim);
    for (size_t j = 0; j < rows.size(); ++j) query.row_as_float(static_cast<size_t>(rows[j]), xq.data() + j * dim);

    // One query's condition in EMA's DNF (to_ema_dnf), rewritten by every
    // query inside its timed region.
    Dnf dnf;
    DnfModes modes;
    std::vector<std::pair<float, int64_t>> found;
    for (size_t k = 0; k < params.size(); ++k) {
        const SearchParams& sp = params[k];
        index.setEf(static_cast<size_t>(sp.ef));
        index.setEfTop(static_cast<size_t>(sp.ef_top));
        index.set_ft_flag(sp.use_ft);
        index.set_ft_routing_flag(sp.ft_routing);
        index.set_ft_routing_min_deg(sp.ft_routing_min_deg);
        index.set_ft_routing_backfill_tail(sp.ft_routing_backfill_tail);

        std::vector<int64_t> ids(rows.size() * top_k, -1);
        std::vector<double> latency(rows.size());
        int64_t searched = 0, short_rows = 0;
        int64_t distance_computations = 0, hops = 0, ft_passed = 0, ft_false_positives = 0, predicate_checked = 0,
                total_neighbors = 0;
        for (size_t j = 0; j < rows.size(); ++j) {
            // Upstream's per-search counters, reset outside the timed region.
            index.metric_distance_computations = 0;
            index.metric_hops = 0;
            index.metric_ft_passed_total = 0;
            index.metric_ft_false_positives = 0;
            index.metric_predicate_checked = 0;
            index.metric_total_neighbors = 0;
            // Timed: translating the condition into EMA's DNF, the search,
            // which includes EMA's conversion of the DNF into marker bits
            // (build_dnf_predicate) and its exact check of the results, and
            // writing the result into the output row ordered by (distance,
            // ID). A query no term of which can match is not searched; it
            // returns -1 and its latency is the translation.
            int64_t* row = ids.data() + j * top_k;
            const int64_t t0 = now_ns();
            if (!to_ema_dnf(exp, conditions[static_cast<size_t>(rows[j])], dnf, modes)) {
                latency[j] = (now_ns() - t0) / 1e6;
                continue;
            }
            std::priority_queue<std::pair<float, hnswlib::labeltype>> result =
                index.hybridSearchDNF(xq.data() + j * dim, dnf, modes, top_k);
            found.clear();
            for (; !result.empty(); result.pop())
                found.emplace_back(result.top().first, static_cast<int64_t>(result.top().second));
            std::sort(found.begin(), found.end());
            const size_t returned = std::min(found.size(), top_k);
            for (size_t r = 0; r < returned; ++r) row[r] = found[r].second;
            latency[j] = (now_ns() - t0) / 1e6;
            ++searched;
            distance_computations += index.metric_distance_computations.load();
            hops += index.metric_hops.load();
            ft_passed += index.metric_ft_passed_total.load();
            ft_false_positives += index.metric_ft_false_positives.load();
            predicate_checked += index.metric_predicate_checked.load();
            total_neighbors += index.metric_total_neighbors.load();
            // Untimed: a label EMA does not know is an error. Deleted IDs are
            // kept: the contract leaves a deleted ID EMA returns to the
            // evaluator, which counts it as invalid.
            for (size_t r = 0; r < returned; ++r)
                if (row[r] < 0 || static_cast<size_t>(row[r]) >= live.size())
                    throw std::runtime_error("EMA returned the unknown ID " + std::to_string(row[r]));
            if (found.size() < top_k) ++short_rows;
        }
        const json stats = {{"searched_queries", searched},
                            {"unsatisfiable_queries", static_cast<int64_t>(rows.size()) - searched},
                            {"short_result_queries", short_rows},
                            {"distance_computations", distance_computations},
                            {"hops", hops},
                            {"ft_passed", ft_passed},
                            {"ft_false_positives", ft_false_positives},
                            {"predicate_checked", predicate_checked},
                            {"total_neighbors", total_neighbors}};
        write_search_outputs(ctx.args.out, checkpoint, k, top_k, ids, latency, nullptr, nullptr, &stats);
    }
}

// Apply one update operation, timed per item (single) or as a whole (batch).
void run_update(RunContext& ctx, const Operation& op, EmaIndex& index, DatasetState& state, const int64_t* id_to_row) {
    Problem& exp = *ctx.problem;
    // Untimed: reading the inputs, checking them against the state, and
    // preparing EMA's records.
    const Update u = read_update(exp, op);
    state.check(u);
    const bool single = ctx.config.execution == "single";
    const size_t n = u.count;
    std::vector<double> seconds;
    double total = 0.0;
    // What a batch delete's graph repair did, reported in stats.
    json repair_stats;
    const auto timed = [](auto&& f) {
        const int64_t t0 = now_ns();
        f();
        return (now_ns() - t0) / 1e9;
    };
    // Updates run on one thread, whatever build_threads is, so update times
    // compare across methods and do not depend on the machine's CPU count.
    omp_set_num_threads(1);

    if (u.op == "insert") {
        const size_t d = exp.base().dim;
        std::vector<float> x;
        {
            std::unique_ptr<VectorFile> base = open_dataset(ctx.args.base, exp.base(), "base", false);
            x = vectors_by_id(*base, id_to_row, static_cast<size_t>(u.first_id), n);
        }
        std::vector<Record> records(n);
        for (size_t i = 0; i < n; ++i) records[i] = record_of(exp, u.first_id + static_cast<int64_t>(i));
        // Inserted vectors stay in layer 0: the level plan is the build's.
        const std::vector<int> levels(n, 0);
        if (single) {
            // One addPoint per item on this thread, as add_items with one
            // thread (addPoint registers new labels itself).
            // A full index grows inside the item's time.
            for (size_t i = 0; i < n; ++i)
                seconds.push_back(timed([&] {
                    grow_to_fit(index, index.cur_element_count + 1);
                    index.addPoint(x.data() + i * d, static_cast<hnswlib::labeltype>(u.first_id + i), records[i],
                                   false, 0);
                }));
        } else {
            // A full index grows inside the operation's time, before the
            // adds.
            total = timed([&] {
                grow_to_fit(index, index.cur_element_count + n);
                add_items(index, x.data(), d, u.first_id, records, levels, 1);
            });
        }
    } else if (u.op == "delete") {
        if (single) {
            // single: one markDelete per item, without a repair.
            for (size_t i = 0; i < n; ++i)
                seconds.push_back(timed([&] { index.markDelete(static_cast<hnswlib::labeltype>(u.ids[i])); }));
        } else {
            // batch: one deleteItems call (upstream's delete_items, the
            // deletion its README recommends) on one thread: each point is
            // marked deleted and the graph and its markers are repaired
            // synchronously (IP-DiskANN-style repair of the incoming and
            // outgoing edges, then a scrub of the edges into deleted points).
            std::vector<hnswlib::labeltype> labels(u.ids.begin(), u.ids.end());
            EmaIndex::DeletedMarkerCleanupStats r;
            total = timed([&] { r = index.deleteItems(labels, 1); });
            repair_stats = {{"incoming_edges_repaired", r.incoming_edges_repaired},
                            {"outgoing_edges_added", r.outgoing_edges_added},
                            {"scrubbed_edges", r.scrubbed_edges}};
        }
    } else {
        // EMA rewrites all attributes of a vector: the others keep their
        // current values.
        std::vector<Record> records(n);
        std::vector<hnswlib::labeltype> labels(n);
        for (size_t i = 0; i < n; ++i) {
            records[i] = record_of(exp, u.ids[i]);
            records[i][static_cast<size_t>(u.attribute)] = {static_cast<int>(u.values[i])};
            labels[i] = static_cast<hnswlib::labeltype>(u.ids[i]);
        }
        if (single) {
            // updateAttrByLabel refreshes the markers of the edges into the
            // vector found from its own layer-0 list.
            for (size_t i = 0; i < n; ++i)
                seconds.push_back(timed([&] { index.updateAttrByLabel(labels[i], records[i]); }));
        } else {
            // batchUpdateAttrByLabel scans every layer-0 edge once.
            total = timed([&] { index.batchUpdateAttrByLabel(labels, records, 1); });
        }
    }
    state.apply(u, exp);
    if (single) {
        for (double s : seconds) total += s;
    } else {
        seconds.assign(1, total / static_cast<double>(n));
    }
    json stats = {{"ntotal", index.cur_element_count.load()},
                  {"deleted", index.num_deleted_.load()},
                  {"live_count", state.live_count()}};
    if (u.op == "delete" && !single) stats["repair"] = repair_stats;
    write_update_outputs(ctx.args.out, u, ctx.config.execution, seconds, total, 0.0, stats);
}

json index_key(RunContext& ctx) {
    const Problem& exp = *ctx.problem;
    const BuildParams build = parse_build(ctx.config.build);
    check_problem(exp);
    return index_key_of(build, resolved_centroids(build, exp.ops()[0].raw.at("count").get<size_t>()));
}

void run(RunContext& ctx) {
    Problem& exp = *ctx.problem;
    // Check everything before doing any work.
    const BuildParams build = parse_build(ctx.config.build);
    std::vector<SearchParams> search;
    for (const json& s : ctx.config.search) search.push_back(parse_search(s, exp.top_k()));
    check_keys(ctx.config.update, {"execution"}, "update");
    const Layout layout = check_problem(exp);
    const size_t count = exp.ops()[0].raw.at("count").get<size_t>();
    // The grown capacity can exceed the vectors by half; it must fit too.
    const size_t capacity = grown_capacity(count, final_count(exp, count));
    // tableint is unsigned, but upstream converts internal IDs to int in
    // places (add_attr_to_point, attr_at, neighbour handling), so they must
    // stay below 2^31.
    if (capacity > static_cast<size_t>(std::numeric_limits<int32_t>::max()))
        throw std::runtime_error("EMA's internal IDs must fit in int32");
    const int64_t n_centroids = resolved_centroids(build, count);
    if (openblas_set_num_threads) openblas_set_num_threads(1);
    ctx.environment["build_threads"] = build.threads;

    ctx.query = open_dataset(ctx.args.query, exp.query(), "query", false);
    const size_t d = exp.base().dim;
    const Metric metric = exp.metric();
    const std::unique_ptr<hnswlib::SpaceInterface<float>> space = make_hnsw_space(metric, d);
    const std::optional<NpyArray> id_to_row = exp.id_to_row();
    const int64_t* map = id_to_row ? id_to_row->as<int64_t>() : nullptr;

    std::unique_ptr<EmaIndex> index;
    std::string saved;  // the index file this run saved, if any
    omp_set_num_threads(build.threads);
    if (!ctx.args.index_in.empty()) {
        const std::string dir = ctx.args.index_in;
        const json info = read_json_file(dir + "/" + kIndexInfoFile);
        check_index_info(info, version_info(), exp, index_key_of(build, n_centroids));
        // Untimed: the vectors of the built IDs, which the file leaves out.
        std::vector<float> x;
        {
            std::unique_ptr<VectorFile> base = open_dataset(ctx.args.base, exp.base(), "base", false);
            x = vectors_by_id(*base, map, 0, count);
        }
        const int64_t t0 = now_ns();
        // dynamic = true: without it, loadIndex does not rebuild the label
        // lookup, so no label could be deleted or updated. with_vectors =
        // false (patch 0002): the vectors are written back below, by label.
        index = std::make_unique<EmaIndex>(space.get());
        index->loadIndex(dir + "/" + kIndexFile, space.get(), 0, true, false);
        if (index->label_offset_ - index->offsetData_ != space->get_data_size() || index->cur_element_count != count)
            throw std::runtime_error("the saved index does not match the build operation");
        for (size_t i = 0; i < count; ++i) {
            const hnswlib::labeltype label = index->getExternalLabel(static_cast<hnswlib::tableint>(i));
            if (label >= count) throw std::runtime_error("the saved index holds the unknown ID " + std::to_string(label));
            std::memcpy(index->getDataByInternalId(static_cast<hnswlib::tableint>(i)), x.data() + label * d,
                        d * sizeof(float));
        }
        const int64_t t1 = now_ns();
        x = std::vector<float>();  // EMA holds its own copy
        // The file records neither the dimension nor the metric.
        if (index->attr_type_ != layout.attr_types || index->max_cate_size_ != layout.max_cate_size)
            throw std::runtime_error("the saved index does not match the build operation");
        report_loaded_build(ctx.summary, info);
        ctx.summary["load_time_sec"] = (t1 - t0) / 1e9;
    } else {
        // Untimed input preparation: the base vectors and the attributes of
        // the built IDs, by ID.
        std::vector<float> x;
        {
            std::unique_ptr<VectorFile> base = open_dataset(ctx.args.base, exp.base(), "base", false);
            x = vectors_by_id(*base, map, 0, count);
        }
        std::vector<Record> records(count);
        for (size_t i = 0; i < count; ++i) records[i] = record_of(exp, static_cast<int64_t>(i));
        json level_stats = json::object();

        // Timed: the level plan, the index, the codebook and the adds.
        const int64_t t0 = now_ns();
        const std::vector<int> levels = kmeans_levels(x.data(), count, d, n_centroids, build.seed, metric, level_stats);
        const int64_t t1 = now_ns();
        // The seed of upstream's level generator is never drawn from: every
        // vector comes with its level. max_elements is the built count; the
        // index grows before the first insert.
        // top_elements is the number of centroids, as upstream passes it (it
        // is only stored).
        index = std::make_unique<EmaIndex>(space.get(), count, static_cast<size_t>(n_centroids),
                                           static_cast<size_t>(build.M), static_cast<size_t>(build.ef_construction),
                                           100, static_cast<size_t>(build.ft_bits), layout.attr_types,
                                           static_cast<size_t>(layout.max_cate_size), false, build.edge_level_ft);
        index->init_attr_mapping(records);
        add_items(*index, x.data(), d, 0, records, levels, build.threads);
        const int64_t t2 = now_ns();
        level_stats["level_plan_sec"] = (t1 - t0) / 1e9;
        level_stats["index_sec"] = (t2 - t1) / 1e9;
        ctx.summary["index_source"] = "built";
        ctx.summary["build_time_sec"] = (t2 - t0) / 1e9;
        ctx.summary["build_peak_rss_bytes"] = peak_rss_bytes();
        // Untimed: a parallel build leaves one visited list per thread in
        // the pool; the single-threaded searches need one. Keep one, as a
        // loaded index has, so search_rss_bytes counts only what the searches
        // use. The lists hold no state between searches.
        index->visited_list_pool_.reset(new hnswlib::VisitedListPool(1, static_cast<int>(index->max_elements_)));
        // Reported in the runner's log only (summary.json has fixed keys).
        std::cerr << "ema build: " << level_stats.dump() << "\n";
        if (!ctx.args.index_out.empty()) {
            // Saving is not part of the build time.
            const std::string dir = ctx.args.index_out;
            std::filesystem::create_directories(dir);
            saved = dir + "/" + kIndexFile;
            index->saveIndex(saved, /*with_vectors=*/false);
            write_json(dir + "/" + kIndexInfoFile,
                       index_info_json(version_info(), exp, index_key_of(build, n_centroids),
                                       {{"build", ctx.config.build},
                                        {"build_time_sec", ctx.summary["build_time_sec"]},
                                        {"level_plan", level_stats},
                                        {"index_size_bytes", index_size_bytes(*index, saved, "")}}));
        }
    }
    DatasetState state(exp.base().count, count);
    ctx.summary["index_size_bytes"] = index_size_bytes(*index, saved, ctx.args.out + "/.index_size.ema");
    // EMA holds the attributes and the codebook itself (in index_size_bytes).
    ctx.summary["aux_size_bytes"] = 0;
    ctx.summary["vector_mode"] = exp.base().dtype == "float32" ? "native" : "float32";
    ctx.environment["hnswlib_simd"] = simd_variant();
    // After releasing the build input: the index (with its own copy of the
    // vectors and the attributes) and the problem's attributes.
    start_search_rss(ctx);

    for (const Operation& op : exp.ops()) {
        if (op.op == "build") continue;
        report_progress(ctx, op);
        if (op.op == "search") {
            run_search(ctx, op, *index, state.live(), search);
        } else {
            run_update(ctx, op, *index, state, map);
        }
    }
}

}  // namespace

int main(int argc, char** argv) { return runner_main(argc, argv, version_info(), run, index_key); }
