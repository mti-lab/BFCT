// faiss: the HNSW baseline runner.
//
// It builds one faiss::IndexHNSWFlat over the base vectors (or loads a saved
// graph and re-attaches the vectors), then answers every search operation one
// query at a time on one thread. HNSW holds no attributes, and faiss tests
// each query's condition through an ID selector during the graph search. With
// build parameter filter = inline (default), the runner keeps the attributes
// next to the graph (AttributeStore, inline_filter.h) and the selector
// evaluates the condition on each ID it is asked about. With filter = bitmap,
// the shared evaluator (condition.h) first marks the matching live IDs in a
// bitmap, which faiss reads as an IDSelectorBitmap, and the two parts are
// timed apart.
//
// Updates: an insert adds the vectors to the graph (IndexHNSW::add) and, with
// inline, their attributes to the store. HNSW cannot remove a vector, so a
// delete only marks the ID dead in the live bitmap, which both filters test;
// an update_attr changes the value in the store (inline) or the problem's
// value the shared evaluator reads (bitmap). The graph is unchanged by both.
// The shared evaluator's index (bitmap only) is brought up to date outside
// every timed region, before the next search or right after the update
// (run.json update.condition_index).
//
// Only the standard faiss classes are used (IndexHNSWFlat, IndexFlat,
// SearchParametersHNSW, IDSelector, IDSelectorBitmap, index I/O), none of the
// files BFCT adds to its faiss fork.
#include <omp.h>

#include <faiss/IndexFlat.h>
#include <faiss/IndexHNSW.h>
#include <faiss/impl/HNSW.h>
#include <faiss/impl/IDSelector.h>
#include <faiss/impl/io.h>
#include <faiss/index_io.h>
#include <faiss/utils/random.h>
#include <faiss/utils/simd_levels.h>

#include <cstdint>
#include <filesystem>
#include <limits>
#include <memory>
#include <string>
#include <vector>

#include "bfct_bench/condition.h"
#include "bfct_bench/faiss_filter.h"
#include "bfct_bench/faiss_io.h"
#include "bfct_bench/faiss_metric.h"
#include "bfct_bench/inline_filter.h"
#include "bfct_bench/runner.h"

// IDSelectorBitmap reads bit (i % 8) of byte i / 8, which is the bit layout
// of Bitmap's 64-bit words only on a little-endian machine.
static_assert(__BYTE_ORDER__ == __ORDER_LITTLE_ENDIAN__, "the faiss runner needs a little-endian machine");

// faiss links a BLAS for code this runner does not call; keep OpenBLAS from
// starting its own threads. Declared weak so the runner links against any BLAS.
extern "C" void openblas_set_num_threads(int) __attribute__((weak));

using namespace bfct_bench;

namespace {

constexpr const char* kName = "faiss";
constexpr const char* kVersion = "0.1.0";
// The graph file and the facts the runner records next to it (Index cache).
constexpr const char* kIndexFile = "index.faiss";
constexpr const char* kIndexInfoFile = "index_info.json";

// Defaults of the build parameters.
constexpr int kDefaultM = 32;
constexpr int kDefaultEfConstruction = 200;
constexpr int64_t kDefaultSeed = 12345;
// The search default is that of faiss::SearchParametersHNSW.
const int kDefaultEfSearch = faiss::SearchParametersHNSW().efSearch;

json build_info() {
    return {
        {"compiler", FAISS_RUNNER_CXX_COMPILER},
        {"cxx_flags", FAISS_RUNNER_CXX_FLAGS},
        {"build_type", FAISS_RUNNER_BUILD_TYPE},
        // The predefined macros of the flags (part of index_version).
        {"target_hash", FAISS_RUNNER_TARGET_HASH},
        {"faiss_opt_level", FAISS_RUNNER_FAISS_OPT_LEVEL},
        {"blas", FAISS_RUNNER_BLAS},
    };
}

json version_info() {
    return {
        {"name", kName},
        {"version", kVersion},
        {"index_version", FAISS_RUNNER_INDEX_VERSION},
        {"capabilities",
         {{"operations", {"build", "search", "insert", "delete", "update_attr"}},
          {"predicate_kinds", {"range", "label", "label_any"}},
          {"expression", "any"},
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
    int M = kDefaultM;
    int ef_construction = kDefaultEfConstruction;
    int64_t seed = kDefaultSeed;
    int threads = 1;  // resolved: 0 became the available CPU count
    FilterMode filter = FilterMode::kInline;
};

BuildParams parse_build(const json& b) {
    check_keys(b, {"M", "ef_construction", "seed", "build_threads", "filter"}, "build");
    BuildParams p;
    p.filter = parse_filter_mode(b);
    if (b.contains("M")) p.M = int_param(b, "M", "build", 2);
    if (b.contains("ef_construction")) p.ef_construction = int_param(b, "ef_construction", "build", 1);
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
// to it and compared when loading. build_threads is not included: it changes
// how the graph is built, not which parameters it was built with.
json index_params_json(const BuildParams& p) {
    return {{"M", p.M}, {"ef_construction", p.ef_construction}, {"seed", p.seed}};
}

// The index key (runner.h, "Saved indexes"): the graph depends on the build
// parameters only. The filter mode does not shape the graph, but the recorded
// build time includes storing the attributes with inline only, so it is part
// of the key.
json index_key_of(const BuildParams& p) {
    return {{"index_params", index_params_json(p)}, {"filter", filter_mode_name(p.filter)}};
}

json index_key(RunContext& ctx) { return index_key_of(parse_build(ctx.config.build)); }

// ---------------------------------------------------------------------------
// Index

// The base vectors are read with vectors_by_id (runner.h) as one array:
// IndexHNSW::add takes its input as one array, and one add of all the vectors
// builds another graph than several adds of parts of them (each add inserts
// its vectors from the highest level down).

// Size of the graph as saved, without the vectors (IO_FLAG_SKIP_STORAGE).
int64_t index_size_bytes(const faiss::IndexHNSWFlat& index) {
    CountingWriter w;
    faiss::write_index(&index, &w, faiss::IO_FLAG_SKIP_STORAGE);
    return static_cast<int64_t>(w.bytes);
}

// Seed the level generator of the graph. faiss draws one rand_float() per
// added vector to pick its level, in insertion order, on one thread, whatever
// the number of build threads.
void seed_levels(faiss::IndexHNSWFlat& index, int64_t seed, size_t draws) {
    index.hnsw.rng = faiss::RandomGenerator(seed);
    for (size_t i = 0; i < draws; ++i) index.hnsw.rng.rand_float();
}

// ---------------------------------------------------------------------------
// Operations

// Search every evaluated query of one search operation with every search set.
// With inline, `store` holds the attributes and `attrs` is null; with bitmap,
// `attrs` is the shared evaluator's index and `store` is null.
void run_search(RunContext& ctx, const Operation& op, const faiss::IndexHNSWFlat& index, const AttributeStore* store,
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

    // Untimed, once per operation: the inline condition, or the shared
    // evaluator and its match bitmap.
    std::unique_ptr<InlineCondition> inline_cond;
    std::unique_ptr<ConditionEvaluator> evaluator;
    std::unique_ptr<Bitmap> match;
    if (store) {
        inline_cond = std::make_unique<InlineCondition>(exp, *store, &live);
    } else {
        evaluator = std::make_unique<ConditionEvaluator>(exp, *attrs);
        match = std::make_unique<Bitmap>(attrs->count());  // only the known IDs can match
    }

    for (size_t k = 0; k < sets.size(); ++k) {
        std::vector<int64_t> ids(rows.size() * static_cast<size_t>(top_k), -1);
        std::vector<float> distances(static_cast<size_t>(top_k));
        std::vector<faiss::idx_t> labels(static_cast<size_t>(top_k));
        std::vector<double> latency(rows.size());
        const auto search_one = [&](size_t j, const faiss::IDSelector& selector) {
            faiss::SearchParametersHNSW params;
            params.efSearch = sets[k].ef_search;
            params.sel = const_cast<faiss::IDSelector*>(&selector);
            index.search(1, xq.data() + j * dim, top_k, distances.data(), labels.data(), &params);
            for (int r = 0; r < top_k; ++r) ids[j * static_cast<size_t>(top_k) + r] = labels[r];
        };
        if (inline_cond) {
            for (size_t j = 0; j < rows.size(); ++j) {
                const int64_t t0 = now_ns();
                // Converting the condition is part of the query; it cannot be
                // told apart from the search, which evaluates it. A query that
                // matches nothing is searched too: only the search can find
                // that out.
                inline_cond->set(conditions[static_cast<size_t>(rows[j])]);
                InlineSelector selector(*inline_cond);
                search_one(j, selector);
                latency[j] = (now_ns() - t0) / 1e6;
            }
            const json stats = {
                {"filter", "inline"},
                {"searched_queries", static_cast<int64_t>(rows.size())}};
            write_search_outputs(ctx.args.out, checkpoint, k, static_cast<size_t>(top_k), ids, latency, nullptr,
                                 nullptr, &stats);
            continue;
        }

        std::vector<double> filter(rows.size()), search(rows.size(), 0.0);
        int64_t searched = 0;
        for (size_t j = 0; j < rows.size(); ++j) {
            const int64_t t0 = now_ns();
            evaluator->evaluate(conditions[static_cast<size_t>(rows[j])], live, *match);
            const bool any = match->any();
            // The bitmap's words are read in place as bytes: the conversion
            // to faiss's selector is the construction of this object, part of
            // the condition evaluation time.
            faiss::IDSelectorBitmap selector(match->bytes(), reinterpret_cast<const uint8_t*>(match->words()));
            const int64_t t1 = now_ns();
            filter[j] = (t1 - t0) / 1e6;
            latency[j] = filter[j];
            // A query that matches nothing is not searched (the graph search
            // would visit every vector and find none); it returns -1.
            if (!any) continue;
            search_one(j, selector);
            const int64_t t2 = now_ns();
            search[j] = (t2 - t1) / 1e6;
            latency[j] = (t2 - t0) / 1e6;
            ++searched;
        }
        const json stats = {{"filter", "bitmap"},
                            {"searched_queries", searched},
                            {"unsatisfiable_queries", static_cast<int64_t>(rows.size()) - searched}};
        write_search_outputs(ctx.args.out, checkpoint, k, static_cast<size_t>(top_k), ids, latency, &filter, &search,
                             &stats);
    }
}

// Apply one update operation, timed per item (single) or as a whole (batch),
// then note it in the condition index (untimed; ConditionIndex::updated), if
// one is kept. `store` is null with bitmap.
void run_update(RunContext& ctx, const Operation& op, faiss::IndexHNSWFlat& index, AttributeStore* store,
                DatasetState& state, ConditionIndex* cond_index, const int64_t* id_to_row) {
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
        // faiss numbers the vectors in the order they are added; the inserted
        // IDs continue the known IDs (checked above), so they must equal it.
        if (index.ntotal != u.first_id)
            throw std::runtime_error("operation " + u.op_id + ": the graph holds " + std::to_string(index.ntotal) +
                                     " vectors, but the insert starts at ID " + std::to_string(u.first_id));
        std::vector<float> x;
        {
            std::unique_ptr<VectorFile> base = open_dataset(ctx.args.base, exp.base(), "base", false);
            x = vectors_by_id(*base, id_to_row, static_cast<size_t>(u.first_id), n);
        }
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
    if (openblas_set_num_threads) openblas_set_num_threads(1);
    ctx.environment["build_threads"] = build.threads;
    ctx.environment["simd_level"] = faiss::SIMDConfig::get_level_name();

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

    const faiss::MetricType metric = to_faiss_metric(exp.metric());
    std::unique_ptr<faiss::IndexHNSWFlat> index;
    std::unique_ptr<AttributeStore> store;
    omp_set_num_threads(build.threads);
    if (!ctx.args.index_in.empty()) {
        const std::string dir = ctx.args.index_in;
        const json info = read_json_file(dir + "/" + kIndexInfoFile);
        check_index_info(info, version_info(), exp, index_key_of(build));
        const int64_t t0 = now_ns();
        index.reset(dynamic_cast<faiss::IndexHNSWFlat*>(
                faiss::read_index((dir + "/" + kIndexFile).c_str(), faiss::IO_FLAG_SKIP_STORAGE)));
        if (!index) throw std::runtime_error("the saved index is not an IndexHNSWFlat");
        if (index->d != d || index->ntotal != static_cast<faiss::idx_t>(count) || index->storage ||
            index->metric_type != metric)
            throw std::runtime_error("the saved index does not match the build operation");
        // Re-attach the vectors, which the file does not hold.
        auto storage = std::make_unique<faiss::IndexFlat>(d, metric);
        storage->add(static_cast<faiss::idx_t>(count), x.data());
        index->storage = storage.release();
        index->own_fields = true;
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
        // Timed: constructing the graph through add() and, with inline,
        // storing the attributes.
        const int64_t t0 = now_ns();
        index = std::make_unique<faiss::IndexHNSWFlat>(d, build.M, metric);
        index->hnsw.efConstruction = build.ef_construction;
        seed_levels(*index, build.seed, 0);
        index->add(static_cast<faiss::idx_t>(count), x.data());
        if (build.filter == FilterMode::kInline) store = std::make_unique<AttributeStore>(exp, count);
        const int64_t t1 = now_ns();
        ctx.summary["index_source"] = "built";
        ctx.summary["build_time_sec"] = (t1 - t0) / 1e9;
        ctx.summary["build_peak_rss_bytes"] = peak_rss_bytes();
        if (!ctx.args.index_out.empty()) {
            // Saving is not part of the build time. The graph is saved right
            // after the build, so its vectors are those of IDs [0, count),
            // which loading reads again from the base file.
            const std::string dir = ctx.args.index_out;
            std::filesystem::create_directories(dir);
            faiss::write_index(index.get(), (dir + "/" + kIndexFile).c_str(), faiss::IO_FLAG_SKIP_STORAGE);
            // faiss's FileIOWriter only logs a failed close (the last flush):
            // check the file before index_info.json marks the index as saved.
            const int64_t saved_bytes = index_size_bytes(*index);
            check_saved_file(dir + "/" + kIndexFile, saved_bytes);
            write_json(dir + "/" + kIndexInfoFile,
                       index_info_json(version_info(), exp, index_key_of(build),
                                       {{"build", ctx.config.build},
                                        {"build_time_sec", ctx.summary["build_time_sec"]},
                                        {"index_size_bytes", saved_bytes}}));
        }
    }
    x = std::vector<float>();  // the graph's storage holds its own copy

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
            run_update(ctx, op, *index, store.get(), state, cond_index.get(), map);
        }
    }
    if (cond_index) ctx.summary["condition_index_update_sec"] = cond_index->update_seconds();
}

}  // namespace

int main(int argc, char** argv) { return runner_main(argc, argv, version_info(), run, index_key); }
