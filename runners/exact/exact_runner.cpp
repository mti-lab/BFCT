// exact: the brute-force baseline runner.
//
// For each query it evaluates the condition into a bitmap of matching live
// IDs, computes the distance to every one of them and keeps the top_k nearest,
// ordered by (distance, ID). Vectors are used in the file's dtype: float32 in
// double precision, uint8 as integers, with the problem's metric, as the ground
// truth tool computes distances.
//
// Updates change the live IDs and the attribute values only (DatasetState in
// dynamic.h); each item is timed, as the contract asks, although the times say
// nothing about a method. The condition evaluator's index is brought up to
// date outside every timed region, before the next search or right after the
// update (run.json update.condition_index).
#include <cstdint>
#include <string>
#include <utility>
#include <vector>

#include "bfct_bench/condition.h"
#include "bfct_bench/runner.h"
#include "bfct_bench/topk.h"

using namespace bfct_bench;

namespace {

constexpr const char* kName = "exact";
constexpr const char* kVersion = "0.3.0";

json version_info() {
    return {
        {"name", kName},
        {"version", kVersion},
        {"index_version", nullptr},
        {"capabilities",
         {{"operations", {"build", "search", "insert", "delete", "update_attr"}},
          {"predicate_kinds", {"range", "label", "label_any"}},
          {"expression", "any"},
          {"metrics", {"l2", "ip"}},
          {"native_dtypes", {"float32", "uint8"}},
          {"save_index", false}}},
    };
}

// How many candidates ahead the distance loop prefetches.
constexpr size_t kPrefetchDistance = 8;

// Prefetch every cache line of one vector.
inline void prefetch_row(const uint8_t* row, size_t bytes) {
    for (size_t off = 0; off < bytes; off += 64) __builtin_prefetch(row + off, 0, 0);
}

// Search every evaluated query of one search operation with every
// search-parameter set.
template <typename T, Metric M>
void run_search(RunContext& ctx, const Operation& op, const AttributeIndex& index, const Bitmap& live,
                const int64_t* id_to_row) {
    const Problem& exp = *ctx.problem;
    const VectorFile& base = *ctx.base;
    const VectorFile& query = *ctx.query;
    const size_t dim = base.dim();
    const size_t top_k = static_cast<size_t>(exp.top_k());
    ConditionEvaluator evaluator(exp, index);
    Bitmap match(index.count());  // only the known IDs can match
    // Scratch list of (ID, vector) per query; only its capacity survives a query.
    std::vector<std::pair<int64_t, const uint8_t*>> candidates;
    const size_t row_bytes = dim * sizeof(T);

    const std::string checkpoint = op.raw.at("checkpoint").get<std::string>();
    // Reading and expanding the conditions is outside the timed region.
    const std::vector<Condition> conditions = exp.conditions(op.raw.at("workload").get<std::string>());
    const std::vector<int64_t> rows = exp.query_rows(checkpoint);
    for (size_t k = 0; k < ctx.config.search.size(); ++k) {
        std::vector<int64_t> ids(rows.size() * top_k);
        std::vector<double> latency(rows.size()), filter(rows.size()), search(rows.size());
        for (size_t j = 0; j < rows.size(); ++j) {
            const T* q = reinterpret_cast<const T*>(query.row(static_cast<size_t>(rows[j])));
            const int64_t t0 = now_ns();
            evaluator.evaluate(conditions[static_cast<size_t>(rows[j])], live, match);
            const int64_t t1 = now_ns();
            // List the candidate rows first, so that the vectors a few
            // candidates ahead can be prefetched: with few matches they lie
            // far apart in the base file and every read would miss the cache.
            candidates.clear();
            match.for_each([&](size_t id) {
                size_t row = id_to_row ? static_cast<size_t>(id_to_row[id]) : id;
                candidates.emplace_back(static_cast<int64_t>(id), base.row(row));
            });
            TopK topk(top_k);
            for (size_t c = 0; c < candidates.size(); ++c) {
                if (c + kPrefetchDistance < candidates.size())
                    prefetch_row(candidates[c + kPrefetchDistance].second, row_bytes);
                topk.push(distance<M>(reinterpret_cast<const T*>(candidates[c].second), q, dim), candidates[c].first);
            }
            topk.drain(ids.data() + j * top_k);
            const int64_t t2 = now_ns();
            filter[j] = (t1 - t0) / 1e6;
            search[j] = (t2 - t1) / 1e6;
            latency[j] = (t2 - t0) / 1e6;
        }
        write_search_outputs(ctx.args.out, checkpoint, k, top_k, ids, latency, &filter, &search);
    }
}

// Apply one update operation, timed per item (single) or as a whole (batch),
// then note it in the condition index (untimed; ConditionIndex::updated).
void run_update(RunContext& ctx, const Operation& op, DatasetState& state, ConditionIndex& index) {
    // Untimed: reading the inputs and checking them against the state.
    const Update u = read_update(*ctx.problem, op);
    state.check(u);
    std::vector<double> seconds;
    double total = 0.0;
    if (ctx.config.execution == "single") {
        seconds.resize(u.count);
        for (size_t i = 0; i < u.count; ++i) {
            const int64_t t0 = now_ns();
            state.apply_item(u, i, *ctx.problem);
            seconds[i] = (now_ns() - t0) / 1e9;
            total += seconds[i];
        }
    } else {
        const int64_t t0 = now_ns();
        state.apply(u, *ctx.problem);
        total = (now_ns() - t0) / 1e9;
        seconds.assign(1, total / static_cast<double>(u.count));
    }
    const json rebuild = index.updated(u, state.known());
    write_update_outputs(ctx.args.out, u, ctx.config.execution, seconds, total, 0.0, json::object(), rebuild);
}

void run(RunContext& ctx) {
    const Problem& exp = *ctx.problem;
    check_keys(ctx.config.build, {}, "build");
    for (const json& s : ctx.config.search) check_keys(s, {}, "search");
    check_keys(ctx.config.update, {"execution", "condition_index"}, "update");
    if (!ctx.args.index_in.empty() || !ctx.args.index_out.empty())
        throw std::runtime_error("exact cannot save or load an index");

    ctx.query = open_dataset(ctx.args.query, exp.query(), "query", false);
    const size_t count = exp.ops()[0].raw.at("count").get<size_t>();

    // build: map the base vectors (reading them in; untimed, as every runner
    // reads its input untimed), then index the attributes (timed).
    ctx.base = open_dataset(ctx.args.base, exp.base(), "base", true);
    std::optional<NpyArray> id_to_row = exp.id_to_row();
    const int64_t t0 = now_ns();
    DatasetState state(exp.base().count, count);
    ConditionIndex index(exp, count, ctx.config.condition_index);
    const int64_t t_index = now_ns();
    const size_t index_bytes = index.get().bytes() + state.live().bytes();
    const int64_t t1 = now_ns();
    // The lookup structures are exact's whole index: their build is part of
    // build_time_sec, and is also reported on its own.
    ctx.summary["condition_index_build_sec"] = (t1 - t_index) / 1e9;
    ctx.summary["condition_index_bytes"] = index_bytes;

    ctx.summary["index_source"] = "built";
    ctx.summary["build_time_sec"] = (t1 - t0) / 1e9;
    ctx.summary["build_peak_rss_bytes"] = peak_rss_bytes();
    ctx.summary["index_size_bytes"] = index_bytes;
    // The lookup structures are exact's index itself (index_size_bytes).
    ctx.summary["aux_size_bytes"] = 0;
    ctx.summary["vector_mode"] = "native";
    // The mapped base vectors are part of what the searches use.
    start_search_rss(ctx);

    const int64_t* map = id_to_row ? id_to_row->as<int64_t>() : nullptr;
    for (const Operation& op : exp.ops()) {
        if (op.op == "build") continue;
        report_progress(ctx, op);
        if (op.op == "search") {
            // Brings the condition index up to date if an update left it stale.
            const AttributeIndex& current = index.get();
            with_metric(exp.metric(), [&](auto metric) {
                constexpr Metric M = decltype(metric)::value;
                if (ctx.base->dtype() == DType::kFloat32) {
                    run_search<float, M>(ctx, op, current, state.live(), map);
                } else {
                    run_search<uint8_t, M>(ctx, op, current, state.live(), map);
                }
            });
        } else {
            run_update(ctx, op, state, index);
        }
    }
    ctx.summary["condition_index_update_sec"] = index.update_seconds();
}

}  // namespace

int main(int argc, char** argv) { return runner_main(argc, argv, version_info(), run); }
