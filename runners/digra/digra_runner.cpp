// digra: the DIGRA runner.
//
// DIGRA (TreeHNSW.hpp, class RangeHNSW) keeps one integer attribute value per
// point in a B-tree whose nodes hold HNSW graphs, and answers a query for one
// closed interval of that attribute. It evaluates the condition itself, so the
// runner does not use the shared condition evaluator: it turns each query's
// interval into the integer bounds DIGRA takes and calls queryRange().
//
// Updates go through DIGRA's own API: insert is addPoint() and delete is
// erase(). DIGRA has no call that changes the attribute value of a point, so
// a problem with an update_attr is unsupported. DIGRA never reuses the slot of
// an erased point. It is built with room for the built points only
// (maxEleNum = count), and addPoint() grows the room by half when it is full
// (bfct-bench patch 0003), as an index that does not know how many points will
// come must.
//
// DIGRA's random engine picks entry points in the build, the search and the
// tree upkeep of updates. reset_search_state() (bfct-bench patch) re-seeds it
// and clears the search scratch state; the runner calls it before every
// search-parameter set and every update operation, so that neither the
// searches nor a load change what later operations do.
#include <TreeHNSW.hpp>

#include <algorithm>
#include <climits>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <limits>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include "bfct_bench/runner.h"

using namespace bfct_bench;

namespace {

constexpr const char* kName = "digra";
constexpr const char* kVersion = "0.1.0";
// The saved index (RangeHNSW::save) and the facts the runner records next to
// it (Index cache).
constexpr const char* kIndexFile = "index.digra";
constexpr const char* kIndexInfoFile = "index_info.json";

// Defaults of the build parameters.
constexpr int kDefaultM = 16;
constexpr int kDefaultEfConstruction = 400;

json build_info() {
    return {
        {"compiler", DIGRA_RUNNER_CXX_COMPILER},
        {"cxx_flags", DIGRA_RUNNER_CXX_FLAGS},
        {"build_type", DIGRA_RUNNER_BUILD_TYPE},
        // The predefined macros of the flags on the building machine (part of
        // index_version): what -march=native resolved to.
        {"target_hash", DIGRA_RUNNER_TARGET_HASH},
    };
}

json version_info() {
    return {
        {"name", kName},
        {"version", kVersion},
        {"index_version", DIGRA_RUNNER_INDEX_VERSION},
        {"capabilities",
         {{"operations", {"build", "search", "insert", "delete"}},
          {"predicate_kinds", {"range"}},
          {"expression", "one range predicate on an int32 attribute, with at most one interval per query"},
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
    uint32_t seed = RangeHNSW::kDefaultSeed;
};

BuildParams parse_build(const json& b) {
    check_keys(b, {"M", "ef_construction", "seed", "build_threads"}, "build");
    BuildParams p;
    // M >= 2: DIGRA divides by log(M) and takes layer numbers modulo log2(M).
    if (b.contains("M")) p.M = int_param(b, "M", "build", 2);
    if (b.contains("ef_construction")) p.ef_construction = int_param(b, "ef_construction", "build", 1);
    if (b.contains("seed")) {
        const json& v = b.at("seed");
        if (!v.is_number_integer() || v.get<int64_t>() < 0 || v.get<int64_t>() > UINT32_MAX)
            throw std::runtime_error("build.seed must be an int in [0, 2^32)");
        p.seed = static_cast<uint32_t>(v.get<int64_t>());
    }
    // DIGRA builds and updates on one thread; it has no parallel code.
    if (b.contains("build_threads") && (!b.at("build_threads").is_number_integer() || b.at("build_threads") != 1))
        throw std::runtime_error("build.build_threads must be 1: DIGRA builds and updates on one thread");
    return p;
}

int parse_search(const json& s, int top_k) {
    check_keys(s, {"ef_search"}, "search");
    return s.contains("ef_search") ? int_param(s, "ef_search", "search", 1) : std::max(4 * top_k, 64);
}

// The build parameters that shape the saved index, as recorded next to it and
// compared when loading.
json index_params_json(const BuildParams& p, const std::string& attribute) {
    return {{"M", p.M}, {"ef_construction", p.ef_construction}, {"seed", p.seed}, {"attribute", attribute}};
}

// The index key (runner.h, "Saved indexes"): the build parameters with the
// attribute DIGRA's tree is built on.
json index_key_of(const BuildParams& p, const std::string& attribute) {
    return {{"index_params", index_params_json(p, attribute)}};
}

// ---------------------------------------------------------------------------
// What the problem asks of DIGRA, checked before any work

struct Plan {
    int attribute = -1;    // the attribute DIGRA indexes (Problem::attributes)
    size_t points = 0;     // slots the problem fills: build + inserts
};

Plan plan_problem(const Problem& exp) {
    Plan plan;
    const std::vector<Predicate>& preds = exp.predicates();
    if (preds.size() > 1)
        throw Unsupported("digra: DIGRA answers one range predicate; the problem has " +
                          std::to_string(preds.size()));
    if (preds.size() == 1) {
        if (preds[0].kind != PredicateKind::kRange) throw Unsupported("digra: DIGRA answers range predicates only");
        plan.attribute = preds[0].attribute;
    }
    plan.points = exp.ops()[0].raw.at("count").get<size_t>();
    for (const Operation& op : exp.ops()) {
        if (op.op == "update_attr")
            throw Unsupported("digra: DIGRA has no attribute update; the problem has " + op.op_id);
        if (op.op == "insert") plan.points += op.raw.at("count").get<size_t>();
    }
    if (plan.attribute < 0) {
        // No search: DIGRA still needs a value per point, which shapes its
        // tree. Take the only int32 attribute.
        for (size_t i = 0; i < exp.attributes().size(); ++i) {
            const Attribute& a = exp.attributes()[i];
            if (a.kind != AttributeKind::kNumeric || a.dtype != "int32") continue;
            if (plan.attribute >= 0)
                throw Unsupported("digra: the problem has no predicate and several int32 attributes");
            plan.attribute = static_cast<int>(i);
        }
        if (plan.attribute < 0) throw Unsupported("digra: the problem has no int32 attribute");
    }
    const Attribute& a = exp.attributes()[static_cast<size_t>(plan.attribute)];
    if (a.kind != AttributeKind::kNumeric || a.dtype != "int32")
        throw Unsupported("digra: DIGRA holds int values; attribute " + a.name + " is " +
                          (a.kind == AttributeKind::kNumeric ? a.dtype : std::string("a label attribute")));
    // The grown room can exceed the points by half; it must fit in int too.
    if (plan.points + plan.points / 2 + 1 > static_cast<size_t>(std::numeric_limits<int>::max()))
        throw Unsupported("digra: DIGRA numbers points with int; the problem adds " +
                          std::to_string(plan.points));
    // At most one interval per evaluated query: DIGRA searches one interval.
    for (const Operation& op : exp.ops()) {
        if (op.op != "search") continue;
        const std::vector<Condition> conditions = exp.conditions(op.raw.at("workload").get<std::string>());
        for (int64_t row : exp.query_rows(op.raw.at("checkpoint").get<std::string>()))
            if (conditions[static_cast<size_t>(row)].values[0].intervals.size() > 1)
                throw Unsupported("digra: a query of workload " + op.raw.at("workload").get<std::string>() +
                                  " has several intervals; DIGRA searches one");
    }
    return plan;
}

json index_key(RunContext& ctx) {
    const Problem& exp = *ctx.problem;
    const Plan plan = plan_problem(exp);
    return index_key_of(parse_build(ctx.config.build), exp.attributes()[static_cast<size_t>(plan.attribute)].name);
}

// ---------------------------------------------------------------------------
// Conditions

// The integer bounds [lo, hi] DIGRA searches for an interval of an int32
// attribute: ceil of the lower and floor of the upper end, which select the
// same integer values, clamped to the int range. False if no integer lies in
// the interval (also for NaN ends and an empty interval list).
bool integer_bounds(const PredicateValue& v, int& lo, int& hi) {
    if (v.intervals.empty()) return false;
    const double l = std::max(std::ceil(v.intervals[0].first), static_cast<double>(INT_MIN));
    const double h = std::min(std::floor(v.intervals[0].second), static_cast<double>(INT_MAX));
    if (!(l <= h)) return false;
    lo = static_cast<int>(l);
    hi = static_cast<int>(h);
    return true;
}

// ---------------------------------------------------------------------------
// Index

// Size of the index as RangeHNSW::save writes it without the vectors (patch
// 0004). `saved` is a file saved so from the current state, or empty to save
// one into `scratch` and remove it.
int64_t index_size_bytes(const RangeHNSW& index, const std::string& saved, const std::string& scratch) {
    std::string path = saved;
    if (path.empty()) {
        path = scratch;
        index.save(path, /*with_vectors=*/false);
    }
    const int64_t bytes = static_cast<int64_t>(std::filesystem::file_size(path));
    if (saved.empty()) std::filesystem::remove(path);
    return bytes;
}

// ---------------------------------------------------------------------------
// Operations

// Search every evaluated query of one search operation with every ef_search.
void run_search(RunContext& ctx, const Operation& op, RangeHNSW& index, const std::vector<int>& ef_search) {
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

    for (size_t k = 0; k < ef_search.size(); ++k) {
        // Every search-parameter set starts from the same engine state.
        index.reset_search_state();
        std::vector<int64_t> ids(rows.size() * static_cast<size_t>(top_k), -1);
        std::vector<double> latency(rows.size());
        int64_t searched = 0;
        for (size_t j = 0; j < rows.size(); ++j) {
            const PredicateValue& value = conditions[static_cast<size_t>(rows[j])].values[0];
            int64_t* row = ids.data() + j * static_cast<size_t>(top_k);
            // Timed: the integer bounds, DIGRA's search and writing its
            // result nearest first into the output row. Whether a live ID
            // lies in the bounds is not checked: DIGRA gets no help the other
            // methods' own searches would not get. (Given bounds no value lies
            // in, DIGRA returns nothing; patch 0006.)
            const int64_t t0 = now_ns();
            int lo = 0, hi = -1;
            const bool any = integer_bounds(value, lo, hi);
            if (any) {
                std::priority_queue<std::pair<float, hnswlib::labeltype>> top =
                    index.queryRange(xq.data() + j * dim, lo, hi, top_k, ef_search[k]);
                // queryRange returns at most top_k live IDs as a max-heap on
                // the distance: pop it into the row from the back.
                while (top.size() > static_cast<size_t>(top_k)) top.pop();
                for (size_t pos = top.size(); pos-- > 0;) {
                    row[pos] = static_cast<int64_t>(top.top().second);
                    top.pop();
                }
            }
            latency[j] = (now_ns() - t0) / 1e6;
            // Bounds that hold no integer are not searched; they return -1.
            if (any) ++searched;
        }
        const json stats = {{"searched_queries", searched},
                            {"unsatisfiable_queries", static_cast<int64_t>(rows.size()) - searched}};
        write_search_outputs(ctx.args.out, checkpoint, k, static_cast<size_t>(top_k), ids, latency, nullptr, nullptr,
                             &stats);
    }
}

// Apply one update operation, timed per item (single) or as a whole (batch).
void run_update(RunContext& ctx, const Operation& op, RangeHNSW& index, DatasetState& state, const Plan& plan,
                const int64_t* id_to_row) {
    Problem& exp = *ctx.problem;
    // Untimed: reading the inputs, checking them against the state, and the
    // vectors and values DIGRA is given.
    const Update u = read_update(exp, op);
    state.check(u);
    const bool single = ctx.config.execution == "single";
    const size_t n = u.count;
    const size_t dim = static_cast<size_t>(index.getDim());
    const std::vector<double>& values = exp.attributes()[static_cast<size_t>(plan.attribute)].values;
    std::vector<float> x;
    std::vector<int> keys(n), insert_values(n);
    for (size_t i = 0; i < n; ++i) {
        keys[i] = static_cast<int>(u.op == "insert" ? u.first_id + static_cast<int64_t>(i) : u.ids[i]);
        if (u.op == "insert") insert_values[i] = static_cast<int>(values[static_cast<size_t>(keys[i])]);
    }
    if (u.op == "insert") {
        // insert hands DIGRA the base vector of each point and takes a new
        // slot each; addPoint() grows the room when it is full, inside the
        // item's time.
        std::unique_ptr<VectorFile> base = open_dataset(ctx.args.base, exp.base(), "base", false);
        x = vectors_of_ids(*base, id_to_row, n, [&](size_t i) { return keys[i]; });
    }
    index.reset_search_state();

    const auto apply = [&](size_t i) {
        if (u.op == "insert") {
            index.addPoint(keys[i], insert_values[i], reinterpret_cast<char*>(x.data() + i * dim));
        } else {
            index.erase(keys[i]);
        }
    };
    std::vector<double> seconds;
    double total = 0.0;
    if (single) {
        for (size_t i = 0; i < n; ++i) {
            const int64_t t0 = now_ns();
            apply(i);
            seconds.push_back((now_ns() - t0) / 1e9);
            total += seconds.back();
        }
    } else {
        const int64_t t0 = now_ns();
        for (size_t i = 0; i < n; ++i) apply(i);
        total = (now_ns() - t0) / 1e9;
        seconds.assign(1, total / static_cast<double>(n));
    }
    state.apply(u, exp);
    write_update_outputs(ctx.args.out, u, ctx.config.execution, seconds, total, 0.0,
                         {{"points", index.getCount()}, {"live_count", state.live_count()}});
}

void run(RunContext& ctx) {
    const Problem& exp = *ctx.problem;
    // Check everything before doing any work: an unsupported run executes nothing.
    const Plan plan = plan_problem(exp);
    const BuildParams build = parse_build(ctx.config.build);
    std::vector<int> ef_search;
    for (const json& s : ctx.config.search) ef_search.push_back(parse_search(s, exp.top_k()));
    check_keys(ctx.config.update, {"execution"}, "update");
    ctx.environment["build_threads"] = 1;

    ctx.query = open_dataset(ctx.args.query, exp.query(), "query", false);
    const size_t count = exp.ops()[0].raw.at("count").get<size_t>();
    if (count == 0) throw std::runtime_error("build: DIGRA needs at least one point");
    const int d = static_cast<int>(exp.base().dim);
    // The attribute DIGRA's tree is built on, recorded next to a saved index.
    const std::string& attribute_name = exp.attributes()[static_cast<size_t>(plan.attribute)].name;
    const std::optional<NpyArray> id_to_row = exp.id_to_row();
    const int64_t* map = id_to_row ? id_to_row->as<int64_t>() : nullptr;

    const bool inner_product = is_inner_product(exp.metric());
    std::unique_ptr<RangeHNSW> index;
    std::string saved;  // a file saved from the state right after the build or load
    if (!ctx.args.index_in.empty()) {
        const std::string dir = ctx.args.index_in;
        const json info = read_json_file(dir + "/" + kIndexInfoFile);
        check_index_info(info, version_info(), exp, index_key_of(build, attribute_name));
        // The file holds the values, the tree and the graphs, with room for
        // the built points; later operations grow it as in a build. Untimed:
        // reading the vectors of the built IDs from the base file. Timed:
        // the load, which copies them into DIGRA's slots (patch 0004).
        std::vector<float> x;
        {
            std::unique_ptr<VectorFile> base = open_dataset(ctx.args.base, exp.base(), "base", false);
            x = vectors_by_id(*base, map, 0, count);
        }
        const int64_t t0 = now_ns();
        index = std::make_unique<RangeHNSW>(dir + "/" + kIndexFile, build.seed, x.data(), count, d, inner_product);
        const int64_t t1 = now_ns();
        x = std::vector<float>();  // DIGRA holds its own copy
        if (index->getDim() != d || index->getCount() != count)
            throw std::runtime_error("the saved index does not match the build operation");
        report_loaded_build(ctx.summary, info);
        ctx.summary["load_time_sec"] = (t1 - t0) / 1e9;
    } else {
        // Untimed input preparation: the base vectors, keys (the IDs) and
        // values of the built IDs. DIGRA's constructor takes all of them as
        // arrays and copies them.
        std::vector<float> x;
        {
            std::unique_ptr<VectorFile> base = open_dataset(ctx.args.base, exp.base(), "base", false);
            x = vectors_by_id(*base, map, 0, count);
        }
        const std::vector<double>& values = exp.attributes()[static_cast<size_t>(plan.attribute)].values;
        std::vector<int> keys(count), vals(count);
        for (size_t i = 0; i < count; ++i) {
            keys[i] = static_cast<int>(i);
            vals[i] = static_cast<int>(values[i]);
        }
        // Timed: the constructor, which builds the tree and its graphs, with
        // room for the built points only.
        const int64_t t0 = now_ns();
        index = std::make_unique<RangeHNSW>(d, count, count, x.data(), keys.data(), vals.data(), build.M,
                                            build.ef_construction, build.seed, inner_product);
        const int64_t t1 = now_ns();
        ctx.summary["index_source"] = "built";
        ctx.summary["build_time_sec"] = (t1 - t0) / 1e9;
        ctx.summary["build_peak_rss_bytes"] = peak_rss_bytes();
        if (!ctx.args.index_out.empty()) {
            // Saving is not part of the build time.
            const std::string dir = ctx.args.index_out;
            std::filesystem::create_directories(dir);
            saved = dir + "/" + kIndexFile;
            index->save(saved, /*with_vectors=*/false);
            write_json(dir + "/" + kIndexInfoFile,
                       index_info_json(version_info(), exp, index_key_of(build, attribute_name),
                                       {{"build", ctx.config.build},
                                        {"build_time_sec", ctx.summary["build_time_sec"]},
                                        {"index_size_bytes", index_size_bytes(*index, saved, "")}}));
        }
    }  // the input arrays are released here; DIGRA holds its own copies

    // Untimed: the live IDs.
    DatasetState state(exp.base().count, count);
    ctx.summary["index_size_bytes"] = index_size_bytes(*index, saved, ctx.args.out + "/.index_size.digra");
    // DIGRA holds the attribute in its own tree (in index_size_bytes).
    ctx.summary["aux_size_bytes"] = 0;
    ctx.summary["vector_mode"] = exp.base().dtype == "float32" ? "native" : "float32";
    ctx.summary["index_stats"] = {{"attribute", exp.attributes()[static_cast<size_t>(plan.attribute)].name}};
    start_search_rss(ctx);

    for (const Operation& op : exp.ops()) {
        if (op.op == "build") continue;
        report_progress(ctx, op);
        if (op.op == "search") {
            run_search(ctx, op, *index, ef_search);
        } else {
            run_update(ctx, op, *index, state, plan, map);
        }
    }
}

}  // namespace

int main(int argc, char** argv) { return runner_main(argc, argv, version_info(), run, index_key); }
