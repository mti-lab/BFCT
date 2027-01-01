// hnswlib: the HNSW baseline runner.
//
// It builds one hnswlib::HierarchicalNSW over the base vectors (or loads a
// saved graph and writes the vectors back), then answers every search
// operation one query at a time on one thread. HNSW holds no attributes, and
// hnswlib tests each query's condition through a BaseFilterFunctor during the
// graph search. With build parameter filter = inline (default), the runner
// keeps the attributes next to the graph (AttributeStore, inline_filter.h)
// and the functor evaluates the condition on each ID it is asked about. With
// filter = bitmap, the shared evaluator (condition.h) first marks the
// matching live IDs in a bitmap, which the functor reads, and the two parts
// are timed apart.
//
// Updates: an insert adds the vectors to the graph (addPoint) and, with
// inline, their attributes to the store; a delete marks the point deleted in
// the graph (markDelete) and removes the ID from the live bitmap; an
// update_attr changes the value in the store (inline) or the problem's
// value the shared evaluator reads (bitmap). The shared evaluator's index
// (bitmap only) is brought up to date outside every timed region, before the
// next search or right after the update (run.json update.condition_index).
//
// Levels: the runner draws every point's level from the graph's own level
// generator on one thread, in ID order, and passes it to addPoint, which uses
// it without drawing (bfct-bench patch 0002). The levels then depend only on
// the seed and the IDs, whatever the number of threads that add the points.
#include <hnswlib/hnswlib.h>

#include <algorithm>
#include <atomic>
#include <cstdint>
#include <cstring>
#include <exception>
#include <filesystem>
#include <limits>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

#include "bfct_bench/condition.h"
#include "bfct_bench/inline_filter.h"
#include "bfct_bench/hnsw_space.h"
#include "bfct_bench/runner.h"

using namespace bfct_bench;

namespace {

constexpr const char* kName = "hnswlib";
constexpr const char* kVersion = "0.1.0";
// The graph file (saveIndex without the vectors, patch 0001) and the facts the
// runner records next to it (Index cache).
constexpr const char* kIndexFile = "index.hnswlib";
constexpr const char* kIndexInfoFile = "index_info.json";

// Defaults of the parameters.
constexpr int kDefaultM = 16;
constexpr int kDefaultEfConstruction = 200;
constexpr int64_t kDefaultSeed = 100;
constexpr int kDefaultEfSearch = 10;
// The level generator is std::default_random_engine, which in libstdc++ is
// minstd_rand0: it takes the seed modulo 2^31 - 1 and treats 0 as 1. Seeds in
// [1, 2^31 - 2] therefore give distinct sequences.
constexpr int64_t kMaxSeed = 2147483646;

using Index = hnswlib::HierarchicalNSW<float>;

// The distance code hnswlib was compiled with (hnswlib.h picks it from the
// compiler's target flags).
const char* simd_level() {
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
        {"compiler", HNSWLIB_RUNNER_CXX_COMPILER},
        {"cxx_flags", HNSWLIB_RUNNER_CXX_FLAGS},
        {"build_type", HNSWLIB_RUNNER_BUILD_TYPE},
        // The predefined macros of the flags on the building machine (part of
        // index_version): what -march=native resolved to.
        {"target_hash", HNSWLIB_RUNNER_TARGET_HASH},
        {"simd_level", simd_level()},
    };
}

json version_info() {
    return {
        {"name", kName},
        {"version", kVersion},
        {"index_version", HNSWLIB_RUNNER_INDEX_VERSION},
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
    int ef_construction = kDefaultEfConstruction;
    int64_t seed = kDefaultSeed;
    int threads = 1;  // resolved: 0 became the available CPU count
    FilterMode filter = FilterMode::kInline;
};

BuildParams parse_build(const json& b) {
    check_keys(b, {"M", "ef_construction", "seed", "build_threads", "filter"}, "build");
    BuildParams p;
    p.filter = parse_filter_mode(b);
    // M >= 2: hnswlib draws levels with 1 / log(M).
    if (b.contains("M")) p.M = int_param(b, "M", "build", 2);
    if (b.contains("ef_construction")) p.ef_construction = int_param(b, "ef_construction", "build", 1);
    if (b.contains("seed")) p.seed = int_param(b, "seed", "build", 1, kMaxSeed);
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

// The levels of the next `n` points, drawn from the graph's level generator
// on this thread, in order (as upstream's addPoint draws them one by one).
std::vector<int> draw_levels(Index& index, size_t n) {
    std::vector<int> levels(n);
    for (size_t i = 0; i < n; ++i) levels[i] = index.getRandomLevel(index.mult_);
    return levels;
}

// Add the `n` vectors of `x` (row i is ID first_id + i) with their drawn
// levels, on `threads` threads. hnswlib has no parallel code of its own; like
// its Python binding, the threads take the next row in turn and call addPoint
// concurrently. With one thread the rows go in ID order.
void add_points(Index& index, const float* x, size_t first_id, size_t n, const std::vector<int>& levels,
                int threads) {
    const size_t d = *static_cast<const size_t*>(index.dist_func_param_);
    const size_t t = std::min(static_cast<size_t>(std::max(threads, 1)), n);
    if (t <= 1) {
        for (size_t i = 0; i < n; ++i) index.addPoint(x + i * d, first_id + i, levels[i]);
        return;
    }
    std::atomic<size_t> next{0};
    std::exception_ptr error;
    std::mutex error_mutex;
    std::vector<std::thread> pool;
    for (size_t w = 0; w < t; ++w) {
        pool.emplace_back([&] {
            for (size_t i = next++; i < n; i = next++) {
                try {
                    index.addPoint(x + i * d, first_id + i, levels[i]);
                } catch (...) {
                    std::lock_guard<std::mutex> lock(error_mutex);
                    if (!error) error = std::current_exception();
                    next = n;  // stop the other threads
                }
            }
        });
    }
    for (std::thread& th : pool) th.join();
    if (error) std::rethrow_exception(error);
}

// The capacity the graph grows to when `needed` points do not fit: the current
// one grown by half (at least one point) as often as needed. An index in use
// does not know how many points will come, so it grows when it is full; the
// EMA and DIGRA runners grow the same way. Callers time it with the insert.
size_t grown_capacity(size_t capacity, size_t needed) {
    while (capacity < needed) capacity += std::max<size_t>(1, capacity / 2);
    return capacity;
}

void grow_to_fit(Index& index, size_t needed) {
    if (needed > index.max_elements_) index.resizeIndex(grown_capacity(index.max_elements_, needed));
}

// Size of the graph as saveIndex writes it without the vectors (patch 0001):
// upstream's file size less the vector of every element.
int64_t index_size_bytes(const Index& index) {
    return static_cast<int64_t>(index.indexFileSize() - index.cur_element_count * index.data_size_);
}

// The search's view of a query's condition with filter = bitmap: the bitmap
// of the matching live IDs, read by label (hnswlib's label is the ID).
struct BitmapFilter : hnswlib::BaseFilterFunctor {
    explicit BitmapFilter(const Bitmap& match) : match_(match) {}
    bool operator()(hnswlib::labeltype id) override { return match_.test(static_cast<size_t>(id)); }

   private:
    const Bitmap& match_;
};

// The search's view of a query's condition with filter = inline: the
// condition evaluated on the attributes of each ID hnswlib asks about.
struct InlineFilter : hnswlib::BaseFilterFunctor {
    explicit InlineFilter(const InlineCondition& cond) : cond_(cond) {}
    bool operator()(hnswlib::labeltype id) override { return cond_(static_cast<size_t>(id)); }

   private:
    const InlineCondition& cond_;
};

// ---------------------------------------------------------------------------
// Operations

// Copy the result of searchKnn into `row`, nearest first. searchKnn returns
// a max-heap on the distance: the farthest first.
template <typename Heap>
void write_row(Heap& top, int64_t* row) {
    for (size_t r = top.size(); r > 0; --r) {
        row[r - 1] = static_cast<int64_t>(top.top().second);
        top.pop();
    }
}

// Search every evaluated query of one search operation with every search set.
// With inline, `store` holds the attributes and `attrs` is null; with bitmap,
// `attrs` is the shared evaluator's index and `store` is null.
void run_search(RunContext& ctx, const Operation& op, Index& index, const AttributeStore* store,
                const AttributeIndex* attrs, const Bitmap& live, const std::vector<GraphSearchParams>& sets) {
    const Problem& exp = *ctx.problem;
    const VectorFile& query = *ctx.query;
    const size_t dim = query.dim();
    const int top_k = exp.top_k();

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
        // hnswlib never asks the filter about a point marked deleted (it
        // tests the mark first), so the inline condition does not test the
        // live bitmap.
        inline_cond = std::make_unique<InlineCondition>(exp, *store);
    } else {
        evaluator = std::make_unique<ConditionEvaluator>(exp, *attrs);
        match = std::make_unique<Bitmap>(attrs->count());  // only the known IDs can match
    }

    for (size_t k = 0; k < sets.size(); ++k) {
        // setEf changes the index's search setting; it is set once per set,
        // untimed. searchKnn searches with max(ef, top_k).
        index.setEf(static_cast<size_t>(sets[k].ef_search));
        std::vector<int64_t> ids(rows.size() * static_cast<size_t>(top_k), -1);
        std::vector<double> latency(rows.size());
        if (inline_cond) {
            for (size_t j = 0; j < rows.size(); ++j) {
                const int64_t t0 = now_ns();
                // Converting the condition is part of the query; it cannot be
                // told apart from the search, which evaluates it.
                inline_cond->set(conditions[static_cast<size_t>(rows[j])]);
                InlineFilter selector(*inline_cond);
                {
                    // A query that matches nothing is searched too: only the
                    // search can find that out, by visiting every point.
                    auto top = index.searchKnn(xq.data() + j * dim, static_cast<size_t>(top_k), &selector);
                    write_row(top, ids.data() + j * static_cast<size_t>(top_k));
                }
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
            // Constructing the filter hnswlib reads is part of the condition
            // evaluation time, as the selector of the faiss runner.
            BitmapFilter selector(*match);
            const int64_t t1 = now_ns();
            filter[j] = (t1 - t0) / 1e6;
            latency[j] = filter[j];
            // A query that matches nothing is not searched (the filtered
            // search would visit every point and find none); it returns -1.
            if (!any) continue;
            {
                auto top = index.searchKnn(xq.data() + j * dim, static_cast<size_t>(top_k), &selector);
                write_row(top, ids.data() + j * static_cast<size_t>(top_k));
            }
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
void run_update(RunContext& ctx, const Operation& op, Index& index, AttributeStore* store, DatasetState& state,
                ConditionIndex* cond_index, const int64_t* id_to_row) {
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

    if (u.op == "insert") {
        // The graph holds every known ID, deleted ones included (markDelete
        // keeps the point); the inserted IDs continue them (checked above).
        if (index.cur_element_count != static_cast<size_t>(u.first_id))
            throw std::runtime_error("operation " + u.op_id + ": the graph holds " +
                                     std::to_string(index.cur_element_count.load()) +
                                     " points, but the insert starts at ID " + std::to_string(u.first_id));
        std::vector<float> x;
        {
            std::unique_ptr<VectorFile> base = open_dataset(ctx.args.base, exp.base(), "base", false);
            x = vectors_by_id(*base, id_to_row, static_cast<size_t>(u.first_id), n);
        }
        const size_t d = exp.base().dim;
        const size_t first = static_cast<size_t>(u.first_id);
        // Timed: growing a full graph, drawing the levels, adding the points
        // and, with inline, storing their attributes.
        if (single) {
            for (size_t i = 0; i < n; ++i) {
                seconds.push_back(timed([&] {
                    grow_to_fit(index, index.cur_element_count + 1);
                    index.addPoint(x.data() + i * d, first + i, index.getRandomLevel(index.mult_));
                    if (store) store->append(exp, first + i, 1);
                }));
            }
        } else {
            total = timed([&] {
                grow_to_fit(index, index.cur_element_count + n);
                add_points(index, x.data(), first, n, draw_levels(index, n), 1);
                if (store) store->append(exp, first, n);
            });
        }
        state.apply(u, exp);
    } else if (u.op == "delete") {
        // The point is marked deleted in the graph (it still routes searches
        // and is never returned) and leaves the live bitmap.
        const auto remove = [&](size_t i) {
            index.markDelete(static_cast<hnswlib::labeltype>(u.ids[i]));
            state.apply_item(u, i, exp);
        };
        if (single) {
            for (size_t i = 0; i < n; ++i) seconds.push_back(timed([&] { remove(i); }));
        } else {
            total = timed([&] {
                for (size_t i = 0; i < n; ++i) remove(i);
            });
        }
    } else if (store) {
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
        // update_attr with bitmap: the problem's value, which the shared
        // evaluator reads, changes; the graph is unchanged.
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
                         {{"points", index.cur_element_count.load()},
                          {"deleted", index.getDeletedCount()},
                          {"capacity", index.max_elements_},
                          {"live_count", state.live_count()}},
                         rebuild);
}

void run(RunContext& ctx) {
    const Problem& exp = *ctx.problem;
    // Check everything before doing any work.
    const BuildParams build = parse_build(ctx.config.build);
    const std::vector<GraphSearchParams> sets = parse_graph_search(ctx.config.search, kDefaultEfSearch);
    check_keys(ctx.config.update, {"execution", "condition_index"}, "update");
    ctx.environment["build_threads"] = build.threads;
    ctx.environment["simd_level"] = simd_level();

    ctx.query = open_dataset(ctx.args.query, exp.query(), "query", false);
    const size_t count = exp.ops()[0].raw.at("count").get<size_t>();
    if (count == 0) throw std::runtime_error("build: hnswlib needs at least one point");
    const size_t d = exp.base().dim;

    // Untimed input preparation: the base vectors of the built IDs, by ID.
    const std::optional<NpyArray> id_to_row = exp.id_to_row();
    const int64_t* map = id_to_row ? id_to_row->as<int64_t>() : nullptr;
    std::vector<float> x;
    {
        std::unique_ptr<VectorFile> base = open_dataset(ctx.args.base, exp.base(), "base", false);
        x = vectors_by_id(*base, map, 0, count);
    }

    // The space holds the distance function and the dimension; the graph
    // keeps pointers into it, so it outlives the graph.
    const std::unique_ptr<hnswlib::SpaceInterface<float>> space = make_hnsw_space(exp.metric(), d);
    std::unique_ptr<Index> index;
    std::unique_ptr<AttributeStore> store;
    if (!ctx.args.index_in.empty()) {
        const std::string dir = ctx.args.index_in;
        const json info = read_json_file(dir + "/" + kIndexInfoFile);
        check_index_info(info, version_info(), exp, index_key_of(build));
        const int64_t t0 = now_ns();
        // The capacity is that of the build (the built points); later inserts
        // grow it as after a build.
        index = std::make_unique<Index>(space.get());
        index->loadIndex(dir + "/" + kIndexFile, space.get(), count, /*with_vectors=*/false);
        if (index->cur_element_count != count || index->data_size_ != d * sizeof(float))
            throw std::runtime_error("the saved index does not match the build operation");
        // Write back the vectors, which the file does not hold, by label.
        for (size_t i = 0; i < count; ++i) {
            const hnswlib::labeltype label = index->getExternalLabel(static_cast<hnswlib::tableint>(i));
            if (label >= count) throw std::runtime_error("the saved index holds an ID outside the build");
            std::memcpy(index->getDataByInternalId(static_cast<hnswlib::tableint>(i)), x.data() + label * d,
                        d * sizeof(float));
        }
        // The level generator is not saved: replay the draws of the build, so
        // that later inserts get the levels they get after a fresh build. It
        // is part of restoring the index, so it is in the load time.
        index->level_generator_.seed(static_cast<size_t>(build.seed));
        draw_levels(*index, count);
        // With inline, the attributes of the built IDs, which the file does
        // not hold.
        if (build.filter == FilterMode::kInline) store = std::make_unique<AttributeStore>(exp, count);
        const int64_t t1 = now_ns();
        report_loaded_build(ctx.summary, info);
        ctx.summary["load_time_sec"] = (t1 - t0) / 1e9;
    } else {
        // Timed: constructing the graph with room for the built points,
        // drawing their levels, adding them and, with inline, storing their
        // attributes.
        const int64_t t0 = now_ns();
        index = std::make_unique<Index>(space.get(), count, static_cast<size_t>(build.M),
                                        static_cast<size_t>(build.ef_construction), static_cast<size_t>(build.seed));
        add_points(*index, x.data(), 0, count, draw_levels(*index, count), build.threads);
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
            // saveIndex does not check its stream: check the file before
            // index_info.json marks the index as saved.
            index->saveIndex(dir + "/" + kIndexFile, /*with_vectors=*/false);
            const int64_t saved_bytes = index_size_bytes(*index);
            check_saved_file(dir + "/" + kIndexFile, saved_bytes);
            write_json(dir + "/" + kIndexInfoFile,
                       index_info_json(version_info(), exp, index_key_of(build),
                                       {{"build", ctx.config.build},
                                        {"build_time_sec", ctx.summary["build_time_sec"]},
                                        {"index_size_bytes", saved_bytes}}));
        }
    }
    x = std::vector<float>();  // the graph holds its own copy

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
