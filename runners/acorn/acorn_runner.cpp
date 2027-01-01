// acorn: the ACORN runner.
//
// It builds one faiss::IndexACORNFlat of the ACORN fork of faiss over the base
// vectors (or loads a saved graph and re-attaches the vectors), then answers
// every search operation one query at a time on one thread. ACORN's graph is
// predicate-agnostic and holds no attributes. With build parameter filter =
// inline (default), the runner keeps them next to the graph (AttributeStore,
// inline_filter.h) and ACORN's filtered search evaluates each query's
// condition on each ID it visits, through an IDSelector (patch 0002) that
// keeps each ID's verdict for the rest of the query (MemoSelector). With
// filter = bitmap, the shared evaluator (condition.h) first marks the
// matching IDs in a bitmap, converted into the byte map upstream's filtered
// search reads (one byte per ID, 1 = passes), and the two parts are timed
// apart.
//
// Updates: an insert adds the vectors to the graph (IndexACORN::add) and,
// with inline, their attributes to the store. ACORN cannot remove a vector,
// and its graph does not depend on the attributes, so a delete only marks the
// ID dead in the live bitmap, which both filters test, and an update_attr
// changes the value in the store (inline) or the problem's value the
// shared evaluator reads (bitmap); the graph is unchanged. The shared
// evaluator's index (bitmap only) is brought up to date outside every timed
// region, before the next search or right after the update (run.json
// update.condition_index). Inserts need patch 0001 (methods/acorn/patches):
// upstream's graph construction writes out of bounds when it links levels
// >= 1, and an insert crashes without it.
//
// Two workarounds of upstream quirks are done here:
// - ACORN keeps `metadata` as a raw pointer into a caller-owned vector, and
//   reads metadata[id] for every ID it links. The runner owns that vector
//   (zeros: conditions reach ACORN as the filter) for as long as the index,
//   grows it before an insert and points ACORN at it again after a load or a
//   growth.
// - efSearch is set on the member acorn.efSearch only, and no search
//   parameters are passed: the candidate heap is sized from the member while
//   the inner loop would take params->efSearch, and the two could disagree.
// faiss::read_index is not used to load: it builds a placeholder
// IndexACORNFlat with M = 0, whose level probabilities are NaN, and loops
// without end. The runner writes and reads the graph itself (save_graph,
// load_graph).
#include <omp.h>

#include <faiss/IndexACORN.h>
#include <faiss/IndexFlat.h>
#include <faiss/impl/ACORN.h>
#include <faiss/impl/FaissAssert.h>
#include <faiss/impl/IDSelector.h>
#include <faiss/impl/io.h>
#include <faiss/impl/io_macros.h>
#include <faiss/index_io.h>
#include <faiss/utils/random.h>

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <filesystem>
#include <limits>
#include <memory>
#include <string>
#include <vector>

#include "bfct_bench/condition.h"
#include "bfct_bench/faiss_io.h"
#include "bfct_bench/faiss_metric.h"
#include "bfct_bench/inline_filter.h"
#include "bfct_bench/runner.h"

using namespace bfct_bench;

namespace {

constexpr const char* kName = "acorn";
constexpr const char* kVersion = "0.1.0";
// The graph file and the facts the runner records next to it (Index cache).
constexpr const char* kIndexFile = "index.acorn";
constexpr const char* kIndexInfoFile = "index_info.json";

// Defaults of the build parameters: ACORN-1 (gamma = 1) with M = 32 and
// M_beta = 64. ef_construction defaults to M * gamma.
constexpr int kDefaultM = 32;
constexpr int kDefaultGamma = 1;
constexpr int kDefaultMBeta = 64;
constexpr int64_t kDefaultSeed = 12345;
constexpr int kDefaultEfSearch = 16;

json build_info() {
    return {
        {"compiler", ACORN_RUNNER_CXX_COMPILER},
        {"cxx_flags", ACORN_RUNNER_CXX_FLAGS},
        {"build_type", ACORN_RUNNER_BUILD_TYPE},
        // The predefined macros of the flags (part of index_version).
        {"target_hash", ACORN_RUNNER_TARGET_HASH},
        {"blas", ACORN_RUNNER_BLAS},
    };
}

json version_info() {
    return {
        {"name", kName},
        {"version", kVersion},
        {"index_version", ACORN_RUNNER_INDEX_VERSION},
        {"capabilities",
         {{"operations", {"build", "search", "insert", "delete", "update_attr"}},
          {"predicate_kinds", {"range", "label", "label_any"}},
          {"expression", "any"},
          {"metrics", {"l2", "ip"}},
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
    int M = kDefaultM;
    int gamma = kDefaultGamma;  // neighbour-list expansion (1: ACORN-1)
    int M_beta = kDefaultMBeta;  // compression threshold of level 0
    int ef_construction = 0;  // resolved: 0 became M * gamma
    int64_t seed = kDefaultSeed;
    int threads = 1;  // resolved: 0 became the available CPU count
    FilterMode filter = FilterMode::kInline;
};

BuildParams parse_build(const json& b) {
    check_keys(b, {"M", "gamma", "M_beta", "ef_construction", "seed", "build_threads", "filter"}, "build");
    BuildParams p;
    p.filter = parse_filter_mode(b);
    // M = 1 gives ACORN no level probability at all (1 / log(M) is infinite).
    if (b.contains("M")) p.M = int_param(b, "M", "build", 2);
    if (b.contains("gamma")) p.gamma = int_param(b, "gamma", "build", 1);
    if (b.contains("M_beta")) p.M_beta = int_param(b, "M_beta", "build", 1);
    // ACORN throws on this combination (set_default_probas); reject it first.
    if (static_cast<int64_t>(p.M_beta) > 2 * static_cast<int64_t>(p.M) * p.gamma)
        throw std::runtime_error("build.M_beta must be at most 2 * M * gamma");
    p.ef_construction = b.contains("ef_construction") ? int_param(b, "ef_construction", "build", 1) : p.M * p.gamma;
    if (b.contains("seed")) {
        const json& v = b.at("seed");
        if (!v.is_number_integer() || v.get<int64_t>() < 0) throw std::runtime_error("build.seed must be an int >= 0");
        p.seed = v.get<int64_t>();
    }
    const int threads = b.contains("build_threads") ? int_param(b, "build_threads", "build", 0) : 1;
    p.threads = threads == 0 ? available_cpus() : threads;
    return p;
}

// The build parameters that shape the saved graph, resolved, as recorded next
// to it and compared when loading. build_threads is not included.
json index_params_json(const BuildParams& p) {
    return {{"M", p.M}, {"gamma", p.gamma}, {"M_beta", p.M_beta}, {"ef_construction", p.ef_construction},
            {"seed", p.seed}};
}

// The index key (runner.h, "Saved indexes"): the graph depends on the build
// parameters only (its metadata is never used to filter). The filter mode does
// not shape the graph, but the recorded build time includes storing the
// attributes with inline only, so it is part of the key.
json index_key_of(const BuildParams& p) {
    return {{"index_params", index_params_json(p)}, {"filter", filter_mode_name(p.filter)}};
}

json index_key(RunContext& ctx) { return index_key_of(parse_build(ctx.config.build)); }

// ---------------------------------------------------------------------------
// Index

// The base vectors are read with vectors_by_id (runner.h) as one array:
// IndexACORN::add takes its input as one array, and one add of all the
// vectors builds another graph than several adds of parts of them (each add
// inserts its vectors from the highest level down).

// Seed the level generator of the graph. ACORN draws one rand_float() per
// added vector to pick its level (ACORN::random_level), in insertion order,
// on one thread, whatever the number of build threads.
void seed_levels(faiss::IndexACORN& index, int64_t seed, size_t draws) {
    index.acorn.rng = faiss::RandomGenerator(seed);
    for (size_t i = 0; i < draws; ++i) index.acorn.rng.rand_float();
}

// Write the graph: the record faiss::write_index writes for an IndexACORN
// (fourcc "IHNH", the index header, the ACORN fields), without the trailing
// storage, whose vectors are read again from the base file when loading.
void save_graph(const faiss::IndexACORN& index, faiss::IOWriter* f) {
    const faiss::ACORN& a = index.acorn;
    uint32_t h = faiss::fourcc("IHNH");
    WRITE1(h);
    // Index header (write_index_header).
    WRITE1(index.d);
    WRITE1(index.ntotal);
    faiss::idx_t dummy = 1 << 20;
    WRITE1(dummy);
    WRITE1(dummy);
    WRITE1(index.is_trained);
    WRITE1(index.metric_type);
    // Graph (write_ACORN).
    WRITEVECTOR(a.assign_probas);
    WRITEVECTOR(a.cum_nneighbor_per_level);
    WRITEVECTOR(a.levels);
    WRITEVECTOR(a.offsets);
    WRITEVECTOR(a.neighbors);
    WRITEVECTOR(a.nb_per_level);
    WRITE1(a.entry_point);
    WRITE1(a.max_level);
    WRITE1(a.efConstruction);
    WRITE1(a.efSearch);
    WRITE1(a.upper_beam);
    WRITE1(a.gamma);
    WRITE1(a.M);
    WRITE1(a.M_beta);
}

// Size of the graph as saved, without the vectors.
int64_t index_size_bytes(const faiss::IndexACORN& index) {
    CountingWriter w;
    save_graph(index, &w);
    return static_cast<int64_t>(w.bytes);
}

// Read a graph written by save_graph, construct the index with the stored M,
// gamma and M_beta, overwrite its graph with the stored one, and attach the
// vectors `x` of IDs [0, count) as its flat storage.
std::unique_ptr<faiss::IndexACORNFlat> load_graph(const std::string& path, std::vector<int>& metadata,
                                                  const float* x, int64_t count, int d, faiss::MetricType metric) {
    faiss::FileIOReader reader(path.c_str());
    faiss::IOReader* f = &reader;  // name required by the READ* macros
    uint32_t h;
    READ1(h);
    FAISS_THROW_IF_NOT_MSG(h == faiss::fourcc("IHNH"), "not an ACORN graph (fourcc IHNH expected)");
    int file_d;
    faiss::idx_t ntotal, dummy;
    bool is_trained;
    faiss::MetricType metric_type;
    READ1(file_d);
    READ1(ntotal);
    READ1(dummy);
    READ1(dummy);
    READ1(is_trained);
    READ1(metric_type);
    if (file_d != d || ntotal != count || metric_type != metric)
        throw std::runtime_error("the saved index does not match the build operation");

    std::vector<double> assign_probas;
    std::vector<int> cum_nneighbor_per_level, levels;
    std::vector<size_t> offsets;
    std::vector<faiss::ACORN::NeighNode> neighbors;
    std::vector<faiss::ACORN::storage_idx_t> nb_per_level;
    faiss::ACORN::storage_idx_t entry_point;
    int max_level, ef_construction, ef_search, upper_beam, gamma, M, M_beta;
    READVECTOR(assign_probas);
    READVECTOR(cum_nneighbor_per_level);
    READVECTOR(levels);
    READVECTOR(offsets);
    READVECTOR(neighbors);
    READVECTOR(nb_per_level);
    READ1(entry_point);
    READ1(max_level);
    READ1(ef_construction);
    READ1(ef_search);
    READ1(upper_beam);
    READ1(gamma);
    READ1(M);
    READ1(M_beta);
    FAISS_THROW_IF_NOT_MSG(M > 1 && gamma > 0 && M_beta > 0, "corrupt ACORN graph header");
    FAISS_THROW_IF_NOT_MSG(static_cast<int64_t>(levels.size()) == ntotal &&
                                   static_cast<int64_t>(offsets.size()) == ntotal + 1,
                           "ACORN graph tables do not match ntotal");
    // The structure the search walks, checked so that a damaged file fails
    // here instead of reading out of bounds: every level within the table,
    // each ID's neighbour slots where its level puts them, every neighbour an
    // ID (or -1), and an entry point among the IDs.
    const int64_t n_levels = static_cast<int64_t>(cum_nneighbor_per_level.size());
    FAISS_THROW_IF_NOT_MSG(n_levels >= 2 && max_level >= 0 && max_level < n_levels - 1,
                           "corrupt ACORN graph: level table");
    FAISS_THROW_IF_NOT_MSG(ntotal == 0 || (entry_point >= 0 && entry_point < ntotal),
                           "corrupt ACORN graph: entry point");
    FAISS_THROW_IF_NOT_MSG(offsets[0] == 0, "corrupt ACORN graph: offsets");
    for (int64_t i = 0; i < ntotal; ++i) {
        const int level = levels[static_cast<size_t>(i)];
        FAISS_THROW_IF_NOT_MSG(level >= 1 && level < n_levels, "corrupt ACORN graph: levels");
        FAISS_THROW_IF_NOT_MSG(offsets[static_cast<size_t>(i) + 1] ==
                                       offsets[static_cast<size_t>(i)] +
                                               static_cast<size_t>(cum_nneighbor_per_level[static_cast<size_t>(level)]),
                               "corrupt ACORN graph: offsets");
    }
    FAISS_THROW_IF_NOT_MSG(offsets.back() == neighbors.size(), "corrupt ACORN graph: neighbour table size");
    for (const faiss::ACORN::NeighNode v : neighbors)
        FAISS_THROW_IF_NOT_MSG(v >= -1 && v < ntotal, "corrupt ACORN graph: neighbour ID");

    auto index = std::make_unique<faiss::IndexACORNFlat>(d, M, gamma, metadata, M_beta, metric);
    faiss::ACORN& a = index->acorn;
    a.assign_probas = std::move(assign_probas);
    a.cum_nneighbor_per_level = std::move(cum_nneighbor_per_level);
    a.levels = std::move(levels);
    a.offsets = std::move(offsets);
    a.neighbors = std::move(neighbors);
    a.nb_per_level = std::move(nb_per_level);
    a.entry_point = entry_point;
    a.max_level = max_level;
    a.efConstruction = ef_construction;
    a.efSearch = ef_search;
    a.upper_beam = upper_beam;
    // The storage is the empty IndexFlat the constructor created.
    index->storage->add(count, x);
    index->ntotal = count;
    index->is_trained = is_trained;
    // The constructor took metadata.data(); keep it pointing at the caller's
    // vector, which outlives the index.
    a.metadata = metadata.data();
    // The level generator is not saved; the caller replays it (seed_levels).
    return index;
}

// ---------------------------------------------------------------------------
// Search

// Zero the bytes of `set` in `bytes` (the whole of `bytes` if `set` holds more
// than 1/8 of it, so the cost follows the number of bytes set), and empty
// `set`.
void zero_bytes(std::vector<char>& bytes, std::vector<int32_t>& set) {
    if (set.size() > bytes.size() / 8) {
        std::fill(bytes.begin(), bytes.end(), 0);
    } else {
        for (int32_t id : set) bytes[static_cast<size_t>(id)] = 0;
    }
    set.clear();
}

// The byte map ACORN's filtered search reads: one byte per ID, 1 = the ID
// passes. It is zeroed once; each query sets the bytes of its matching IDs
// (assign) and clears them again after its search (clear), both inside its own
// timed region, so the map is all zeros between queries and the cost of a
// query does not depend on the query before it. clear() resets the whole map
// if the query set more than 1/8 of it, so the cost follows the number of
// matching IDs.
class ByteMap {
   public:
    explicit ByteMap(size_t n) : bytes_(n, 0) {}
    char* data() { return bytes_.data(); }

    // Set the map to the members of `match`; the map must be cleared. Returns
    // whether it has any.
    bool assign(const Bitmap& match) {
        match.for_each([&](size_t id) {
            bytes_[id] = 1;
            set_.push_back(static_cast<int32_t>(id));
        });
        return !set_.empty();
    }

    // Reset the bytes the last assign() set.
    void clear() { zero_bytes(bytes_, set_); }

   private:
    std::vector<char> bytes_;
    std::vector<int32_t> set_;  // the IDs set by the last assign()
};

// The inline filter of one query with each ID's verdict kept for the rest of
// the query (filter = inline). ACORN's search asks about the same ID many
// times: it tests a neighbour before it checks whether the neighbour was
// visited (it counts the neighbours that pass), and its greedy descent through
// the upper levels keeps no visited set. The first ask evaluates the condition
// (InlineCondition, the live bitmap included); later asks read one byte. The
// table holds one byte per ID, zeroed once; clear() resets the bytes the query
// set, inside the query's timed region, so the table is all zeros between
// queries (as ByteMap). Not thread-safe: the search runs on one thread.
class MemoSelector : public faiss::IDSelector {
   public:
    MemoSelector(const InlineCondition& cond, size_t n) : cond_(cond), verdict_(n, kUnknown) {}

    bool is_member(faiss::idx_t id) const override {
        char& v = verdict_[static_cast<size_t>(id)];
        if (v == kUnknown) {
            v = cond_(static_cast<size_t>(id)) ? kPasses : kFails;
            set_.push_back(static_cast<int32_t>(id));
        }
        return v == kPasses;
    }

    // Forget the verdicts of the last query.
    void clear() { zero_bytes(verdict_, set_); }

   private:
    static constexpr char kUnknown = 0, kPasses = 1, kFails = 2;
    const InlineCondition& cond_;
    mutable std::vector<char> verdict_;  // by ID: kUnknown, kPasses or kFails
    mutable std::vector<int32_t> set_;   // the IDs with a verdict
};

// Copy the IDs one search returned (nearest first, -1 padded) into the output
// row. Every returned ID passed the filter: since patch 0003 the entry point
// of the level-0 search enters the results only if it passes, as every other
// candidate does. The runner drops nothing (runner.h).
void copy_ids(const std::vector<faiss::idx_t>& labels, int64_t* out) {
    std::copy(labels.begin(), labels.end(), out);
}

// Search every evaluated query of one search operation with every search set.
// With inline, `store` holds the attributes and `attrs` is null; with bitmap,
// `attrs` is the shared evaluator's index and `store` is null.
void run_search(RunContext& ctx, const Operation& op, faiss::IndexACORNFlat& index, const AttributeStore* store,
                const AttributeIndex* attrs, const Bitmap& live, const std::vector<GraphSearchParams>& sets) {
    const Problem& exp = *ctx.problem;
    const VectorFile& query = *ctx.query;
    const size_t dim = query.dim();
    const int top_k = exp.top_k();
    // One query per call on one thread, so each query has its own latency.
    omp_set_num_threads(1);

    const std::string checkpoint = op.raw.at("checkpoint").get<std::string>();
    // Untimed: reading the conditions and the query vectors as float32.
    const std::vector<Condition> conditions = exp.conditions(op.raw.at("workload").get<std::string>());
    const std::vector<int64_t> rows = exp.query_rows(checkpoint);
    std::vector<float> xq(rows.size() * dim);
    for (size_t j = 0; j < rows.size(); ++j) query.row_as_float(static_cast<size_t>(rows[j]), xq.data() + j * dim);

    // Untimed, once per operation: the inline condition and its table of
    // verdicts, or the shared evaluator, its match bitmap and the byte map.
    // The table and the byte map are all zeros between queries (MemoSelector,
    // ByteMap).
    std::unique_ptr<InlineCondition> inline_cond;
    std::unique_ptr<MemoSelector> selector;
    std::unique_ptr<ConditionEvaluator> evaluator;
    std::unique_ptr<Bitmap> match;
    std::unique_ptr<ByteMap> bytemap;
    if (store) {
        inline_cond = std::make_unique<InlineCondition>(exp, *store, &live);
        selector = std::make_unique<MemoSelector>(*inline_cond, static_cast<size_t>(index.ntotal));
    } else {
        evaluator = std::make_unique<ConditionEvaluator>(exp, *attrs);
        match = std::make_unique<Bitmap>(attrs->count());
        bytemap = std::make_unique<ByteMap>(static_cast<size_t>(index.ntotal));
    }

    for (size_t k = 0; k < sets.size(); ++k) {
        // The member only; see the file comment.
        index.acorn.efSearch = sets[k].ef_search;
        std::vector<int64_t> ids(rows.size() * static_cast<size_t>(top_k), -1);
        std::vector<float> distances(static_cast<size_t>(top_k));
        std::vector<faiss::idx_t> labels(static_cast<size_t>(top_k));
        std::vector<double> latency(rows.size());
        double distance_computations = 0.0;

        if (inline_cond) {
            for (size_t j = 0; j < rows.size(); ++j) {
                const int64_t t0 = now_ns();
                // Converting the condition is part of the query; it cannot be
                // told apart from the search, which evaluates it. A query that
                // matches nothing is searched too: only the search can find
                // that out.
                inline_cond->set(conditions[static_cast<size_t>(rows[j])]);
                faiss::acorn_stats.reset();
                index.search(1, xq.data() + j * dim, top_k, distances.data(), labels.data(),
                             static_cast<const faiss::IDSelector&>(*selector), nullptr);
                // Writing the result and clearing the table for the next
                // query are inside the timed region.
                copy_ids(labels, ids.data() + j * static_cast<size_t>(top_k));
                selector->clear();
                latency[j] = (now_ns() - t0) / 1e6;
                distance_computations += static_cast<double>(faiss::acorn_stats.n3);
            }
            const double q = static_cast<double>(rows.size());
            const json stats = {
                {"filter", "inline"},
                {"searched_queries", static_cast<int64_t>(rows.size())},
                {"distance_computations_mean", rows.empty() ? json(nullptr) : json(distance_computations / q)}};
            write_search_outputs(ctx.args.out, checkpoint, k, static_cast<size_t>(top_k), ids, latency, nullptr,
                                 nullptr, &stats);
            continue;
        }

        std::vector<double> filter(rows.size()), search(rows.size(), 0.0);
        int64_t searched = 0;
        for (size_t j = 0; j < rows.size(); ++j) {
            const int64_t t0 = now_ns();
            evaluator->evaluate(conditions[static_cast<size_t>(rows[j])], live, *match);
            const bool any = bytemap->assign(*match);
            const int64_t t1 = now_ns();
            // A query that matches nothing is not searched; it returns -1.
            if (!any) {
                filter[j] = (t1 - t0) / 1e6;
                latency[j] = filter[j];
                continue;
            }
            faiss::acorn_stats.reset();
            index.search(1, xq.data() + j * dim, top_k, distances.data(), labels.data(), bytemap->data(), nullptr);
            copy_ids(labels, ids.data() + j * static_cast<size_t>(top_k));
            const int64_t t2 = now_ns();
            // Part of the condition's conversion: leave the map empty for the
            // next query.
            bytemap->clear();
            const int64_t t3 = now_ns();
            filter[j] = ((t1 - t0) + (t3 - t2)) / 1e6;
            search[j] = (t2 - t1) / 1e6;
            latency[j] = (t3 - t0) / 1e6;
            distance_computations += static_cast<double>(faiss::acorn_stats.n3);
            ++searched;
        }
        const json stats = {{"filter", "bitmap"},
                            {"searched_queries", searched},
                            {"unsatisfiable_queries", static_cast<int64_t>(rows.size()) - searched},
                            {"distance_computations_mean",
                             searched ? json(distance_computations / static_cast<double>(searched)) : json(nullptr)}};
        write_search_outputs(ctx.args.out, checkpoint, k, static_cast<size_t>(top_k), ids, latency, &filter, &search,
                             &stats);
    }
}

// Apply one update operation, timed per item (single) or as a whole (batch),
// then note it in the condition index (untimed; ConditionIndex::updated), if
// one is kept. `store` is null with bitmap.
void run_update(RunContext& ctx, const Operation& op, faiss::IndexACORNFlat& index, std::vector<int>& metadata,
                AttributeStore* store, DatasetState& state, ConditionIndex* cond_index, const int64_t* id_to_row) {
    Problem& exp = *ctx.problem;
    // Untimed: reading the inputs and checking them against the state.
    const Update u = read_update(exp, op);
    state.check(u);
    const bool single = ctx.config.execution == "single";
    const size_t n = u.count;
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
        // ACORN numbers the vectors in the order they are added; the inserted
        // IDs continue the known IDs (checked above), so they must equal it.
        if (index.ntotal != u.first_id)
            throw std::runtime_error("operation " + u.op_id + ": the graph holds " + std::to_string(index.ntotal) +
                                     " vectors, but the insert starts at ID " + std::to_string(u.first_id));
        std::vector<float> x;
        {
            std::unique_ptr<VectorFile> base = open_dataset(ctx.args.base, exp.base(), "base", false);
            x = vectors_by_id(*base, id_to_row, static_cast<size_t>(u.first_id), n);
        }
        // Untimed: room for the new IDs in metadata, which ACORN reads while
        // linking them. Growing may move the vector, so ACORN is pointed at it
        // again.
        metadata.resize(static_cast<size_t>(index.ntotal) + n, 0);
        index.acorn.metadata = metadata.data();
        const size_t d = static_cast<size_t>(index.d);
        const size_t first = static_cast<size_t>(u.first_id);
        // Timed: adding the vectors and, with inline, storing their
        // attributes.
        if (single) {
            for (size_t i = 0; i < n; ++i) {
                seconds.push_back(timed([&] {
                    index.add(1, x.data() + i * d);
                    if (store) store->append(exp, first + i, 1);
                }));
            }
        } else {
            total = timed([&] {
                index.add(static_cast<faiss::idx_t>(n), x.data());
                if (store) store->append(exp, first, n);
            });
        }
        state.apply(u, exp);
    } else if (u.op == "update_attr" && store) {
        // update_attr with inline: the value in the store changes; the graph
        // is unchanged. The problem's value follows untimed.
        const auto set = [&](size_t i) { store->apply_item(u, i); };
        if (single) {
            for (size_t i = 0; i < n; ++i) seconds.push_back(timed([&] { set(i); }));
        } else {
            total = timed([&] {
                for (size_t i = 0; i < n; ++i) set(i);
            });
        }
        state.apply(u, exp);
    } else {
        // delete: the ID leaves the live bitmap. update_attr with bitmap: the
        // problem's value, which the shared evaluator reads, changes. The
        // graph is unchanged.
        if (single) {
            for (size_t i = 0; i < n; ++i) seconds.push_back(timed([&] { state.apply_item(u, i, exp); }));
        } else {
            total = timed([&] { state.apply(u, exp); });
        }
    }
    if (single) {
        for (double s : seconds) total += s;
    } else {
        seconds.assign(1, total / static_cast<double>(n));
    }
    const json rebuild = cond_index ? cond_index->updated(u, state.known()) : json(nullptr);
    write_update_outputs(ctx.args.out, u, ctx.config.execution, seconds, total, 0.0,
                         {{"ntotal", index.ntotal}, {"live_count", state.live_count()}}, rebuild);
}

void run(RunContext& ctx) {
    const Problem& exp = *ctx.problem;
    // Check everything before doing any work.
    const BuildParams build = parse_build(ctx.config.build);
    const std::vector<GraphSearchParams> sets = parse_graph_search(ctx.config.search, kDefaultEfSearch);
    check_keys(ctx.config.update, {"execution", "condition_index"}, "update");
    ctx.environment["build_threads"] = build.threads;

    ctx.query = open_dataset(ctx.args.query, exp.query(), "query", false);
    const size_t count = exp.ops()[0].raw.at("count").get<size_t>();
    const int d = static_cast<int>(exp.base().dim);

    // Untimed input preparation: the base vectors of the built IDs, by ID.
    const std::optional<NpyArray> id_to_row = exp.id_to_row();
    const int64_t* map = id_to_row ? id_to_row->as<int64_t>() : nullptr;
    std::vector<float> x;
    {
        std::unique_ptr<VectorFile> base = open_dataset(ctx.args.base, exp.base(), "base", false);
        x = vectors_by_id(*base, map, 0, count);
    }

    // ACORN reads metadata[id] while linking; it lives as long as the index and
    // grows with the inserts (run_update). The values are never used to filter.
    std::vector<int> metadata(count, 0);
    const faiss::MetricType metric = to_faiss_metric(exp.metric());
    std::unique_ptr<faiss::IndexACORNFlat> index;
    std::unique_ptr<AttributeStore> store;
    omp_set_num_threads(build.threads);
    if (!ctx.args.index_in.empty()) {
        const std::string dir = ctx.args.index_in;
        const json info = read_json_file(dir + "/" + kIndexInfoFile);
        check_index_info(info, version_info(), exp, index_key_of(build));
        const int64_t t0 = now_ns();
        index = load_graph(dir + "/" + kIndexFile, metadata, x.data(), static_cast<int64_t>(count), d, metric);
        // The level generator is not saved: replay the draws of the build, so
        // that later inserts get the levels they get after a fresh build. It
        // is part of restoring the index, so it is in the load time.
        seed_levels(*index, build.seed, count);
        // With inline, the attributes of the built IDs, which the file does
        // not hold.
        if (build.filter == FilterMode::kInline) store = std::make_unique<AttributeStore>(exp, count);
        const int64_t t1 = now_ns();
        report_loaded_build(ctx.summary, info);
        ctx.summary["load_time_sec"] = (t1 - t0) / 1e9;
    } else {
        // Timed: constructing the index, the add() that builds the graph and,
        // with inline, storing the attributes.
        const int64_t t0 = now_ns();
        index = std::make_unique<faiss::IndexACORNFlat>(d, build.M, build.gamma, metadata, build.M_beta, metric);
        index->acorn.efConstruction = build.ef_construction;
        seed_levels(*index, build.seed, 0);
        index->add(static_cast<faiss::idx_t>(count), x.data());
        if (build.filter == FilterMode::kInline) store = std::make_unique<AttributeStore>(exp, count);
        const int64_t t1 = now_ns();
        ctx.summary["index_source"] = "built";
        ctx.summary["build_time_sec"] = (t1 - t0) / 1e9;
        ctx.summary["build_peak_rss_bytes"] = peak_rss_bytes();
        if (!ctx.args.index_out.empty()) {
            // Saving is not part of the build time.
            const std::string dir = ctx.args.index_out;
            std::filesystem::create_directories(dir);
            {
                faiss::FileIOWriter writer((dir + "/" + kIndexFile).c_str());
                save_graph(*index, &writer);
            }
            // FileIOWriter only logs a failed close (the last flush): check
            // the file before index_info.json marks the index as saved.
            const int64_t saved_bytes = index_size_bytes(*index);
            check_saved_file(dir + "/" + kIndexFile, saved_bytes);
            write_json(dir + "/" + kIndexInfoFile,
                       index_info_json(version_info(), exp, index_key_of(build),
                                       {{"build", ctx.config.build},
                                        {"build_time_sec", ctx.summary["build_time_sec"]},
                                        {"index_size_bytes", saved_bytes}}));
        }
    }
    x = std::vector<float>();  // the flat storage holds its own copy

    // Untimed, outside the build: the live IDs and, with bitmap, the shared
    // evaluator's index over the attributes of the built IDs.
    DatasetState state(exp.base().count, count);
    std::unique_ptr<ConditionIndex> cond_index = make_bitmap_condition_index(ctx, count, state, build.filter);
    record_attribute_store(ctx, store.get());
    ctx.summary["index_size_bytes"] = index_size_bytes(*index);
    ctx.summary["vector_mode"] = exp.base().dtype == "float32" ? "native" : "float32";
    // After releasing x: the graph, its vectors, and the attribute store or
    // the evaluator.
    start_search_rss(ctx);

    for (const Operation& op : exp.ops()) {
        if (op.op == "build") continue;
        report_progress(ctx, op);
        if (op.op == "search") {
            run_search(ctx, op, *index, store.get(), cond_index ? &cond_index->get() : nullptr, state.live(), sets);
        } else {
            run_update(ctx, op, *index, metadata, store.get(), state, cond_index.get(), map);
        }
    }
    if (cond_index) ctx.summary["condition_index_update_sec"] = cond_index->update_seconds();
}

}  // namespace

int main(int argc, char** argv) { return runner_main(argc, argv, version_info(), run, index_key); }
