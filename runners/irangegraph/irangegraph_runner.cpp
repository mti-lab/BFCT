// iRangeGraph: the range-filtering graph runner.
//
// iRangeGraph indexes the base vectors in the order of one numeric attribute:
// position p of its index is the p-th ID when the IDs are sorted by that
// attribute (ties by ID). A segment tree over the positions holds one graph
// per tree level, and a query searches a range of positions [left, right].
//
// The runner sorts the built IDs by the attribute of the problem's only
// range predicate, builds the index over the vectors in that order, and maps
// each query's value interval [low, high] to the positions of the IDs whose
// value lies in it (two binary searches over the sorted values). That set of
// positions is exactly the set of IDs the condition matches, so iRangeGraph
// searches the same IDs as the ground truth. Returned positions are mapped
// back to IDs.
//
// Only what iRangeGraph handles natively is supported: static problems
// (build and search) whose expression is one range predicate, with at most
// one interval per query. Anything else is reported as unsupported before any
// work. The shared condition evaluator (condition.h) is not used.
//
// The upstream search class reads its index from two files (the vectors in
// position order and the neighbour lists), so the runner writes the neighbour
// lists where the index is saved (or into a scratch directory) and the
// vectors into a scratch directory, which it removes once they are loaded.
#include <construction.h>
#include <iRG_search.h>

#include <algorithm>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <limits>
#include <memory>
#include <numeric>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

#include "bfct_bench/runner.h"

using namespace bfct_bench;

namespace {

constexpr const char* kName = "irangegraph";
constexpr const char* kVersion = "0.1.0";
// The neighbour lists (in the format iRangeGraph_Search reads) and the facts
// the runner records next to them (Index cache).
constexpr const char* kIndexFile = "edges.bin";
constexpr const char* kIndexInfoFile = "index_info.json";
// Scratch directory inside the output directory, removed before the first search.
constexpr const char* kScratchDir = "irangegraph_scratch";

// Defaults of the build parameters.
constexpr int kDefaultM = 32;
constexpr int kDefaultEfConstruction = 400;
constexpr int64_t kDefaultSeed = 0;

json build_info() {
    return {
        {"compiler", IRANGEGRAPH_RUNNER_CXX_COMPILER},
        {"cxx_flags", IRANGEGRAPH_RUNNER_CXX_FLAGS},
        {"build_type", IRANGEGRAPH_RUNNER_BUILD_TYPE},
        // The predefined macros of the flags (part of index_version).
        {"target_hash", IRANGEGRAPH_RUNNER_TARGET_HASH},
    };
}

json version_info() {
    return {
        {"name", kName},
        {"version", kVersion},
        {"index_version", IRANGEGRAPH_RUNNER_INDEX_VERSION},
        {"capabilities",
         {{"operations", {"build", "search"}},
          {"predicate_kinds", {"range"}},
          {"expression", "one range predicate, with at most one interval per query"},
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
};

struct SearchParams {
    int ef_search = 0;
    int edge_limit = 0;  // most neighbours taken from one vector during the search
};

BuildParams parse_build(const json& b) {
    check_keys(b, {"M", "ef_construction", "seed", "build_threads"}, "build");
    BuildParams p;
    if (b.contains("M")) p.M = int_param(b, "M", "build", 1);
    if (b.contains("ef_construction")) p.ef_construction = int_param(b, "ef_construction", "build", 1);
    if (b.contains("seed")) {
        // The patch's seeds are unsigned (32 bits).
        const json& v = b.at("seed");
        if (!v.is_number_integer() || v.get<int64_t>() < 0 ||
            v.get<int64_t>() > static_cast<int64_t>(std::numeric_limits<uint32_t>::max()))
            throw std::runtime_error("build.seed must be an int in [0, 2^32 - 1]");
        p.seed = v.get<int64_t>();
    }
    const int threads = b.contains("build_threads") ? int_param(b, "build_threads", "build", 0) : 1;
    p.threads = threads == 0 ? available_cpus() : threads;
    return p;
}

// Defaults: ef_search max(4 * top_k, 64), edge_limit M.
SearchParams parse_search(const json& s, int top_k, int M) {
    check_keys(s, {"ef_search", "edge_limit"}, "search");
    SearchParams p;
    p.ef_search = s.contains("ef_search") ? int_param(s, "ef_search", "search", 1) : std::max(4 * top_k, 64);
    p.edge_limit = s.contains("edge_limit") ? int_param(s, "edge_limit", "search", 1) : M;
    return p;
}

// The build parameters that shape the saved index, resolved, as recorded next
// to it and compared when loading. build_threads is not included: the index
// does not depend on it (patch 0001 seeds every tree node on its own).
json index_params_json(const BuildParams& p, const std::string& attribute) {
    return {{"M", p.M}, {"ef_construction", p.ef_construction}, {"seed", p.seed}, {"attribute", attribute}};
}

// The index key (runner.h, "Saved indexes"): the build parameters with the
// attribute that orders the points.
json index_key_of(const BuildParams& p, const std::string& attribute) {
    return {{"index_params", index_params_json(p, attribute)}};
}

// ---------------------------------------------------------------------------
// Supported problems

// Check that iRangeGraph can run the problem and return the index of the
// numeric attribute that orders the index. Throws Unsupported otherwise.
// Reads the conditions of every search (untimed, before any work).
int check_supported(const Problem& exp) {
    for (const Operation& op : exp.ops())
        if (op.op != "build" && op.op != "search")
            throw Unsupported("iRangeGraph supports static problems only (operation " + op.op_id + " is " + op.op +
                              ")");
    const auto& dnf = exp.dnf();
    if (dnf.size() != 1 || dnf[0].size() != 1 ||
        exp.predicates()[static_cast<size_t>(dnf[0][0])].kind != PredicateKind::kRange)
        throw Unsupported("iRangeGraph supports one range predicate only (expression \"" +
                          exp.manifest().at("expression").get<std::string>() + "\")");
    const int predicate = dnf[0][0];
    for (const Operation& op : exp.ops()) {
        if (op.op != "search") continue;
        const std::vector<Condition> conditions = exp.conditions(op.raw.at("workload").get<std::string>());
        for (int64_t row : exp.query_rows(op.raw.at("checkpoint").get<std::string>()))
            if (conditions[static_cast<size_t>(row)].values[static_cast<size_t>(predicate)].intervals.size() > 1)
                throw Unsupported("iRangeGraph supports one interval per query (workload " +
                                  op.raw.at("workload").get<std::string>() + ", query row " + std::to_string(row) +
                                  ")");
    }
    return exp.predicates()[static_cast<size_t>(predicate)].attribute;
}

// The built IDs sorted by one numeric attribute (ties by ID), with their
// values, compared as double like the condition format.
struct SortedIds {
    std::vector<int64_t> order;  // position -> ID
    std::vector<double> values;  // position -> value

    SortedIds(const Attribute& attr, size_t count) : order(count), values(count) {
        std::iota(order.begin(), order.end(), int64_t{0});
        std::stable_sort(order.begin(), order.end(),
                         [&](int64_t x, int64_t y) { return attr.values[static_cast<size_t>(x)] <
                                                            attr.values[static_cast<size_t>(y)]; });
        for (size_t p = 0; p < count; ++p) values[p] = attr.values[static_cast<size_t>(order[p])];
    }

    // Memory of the two arrays (aux_size_bytes): 16 bytes per ID.
    int64_t bytes() const {
        return static_cast<int64_t>(order.size() * sizeof(int64_t) + values.size() * sizeof(double));
    }

    // Positions [first, last) of the IDs whose value lies in [low, high].
    std::pair<size_t, size_t> positions(double low, double high) const {
        const auto lo = std::lower_bound(values.begin(), values.end(), low);
        auto hi = std::upper_bound(values.begin(), values.end(), high);
        if (hi < lo) hi = lo;
        return {static_cast<size_t>(lo - values.begin()), static_cast<size_t>(hi - values.begin())};
    }
};

// ---------------------------------------------------------------------------
// Index files

// Removes a directory when it goes out of scope, also when the run fails.
struct ScratchDir {
    std::string path;
    explicit ScratchDir(std::string p) : path(std::move(p)) { std::filesystem::create_directories(path); }
    ~ScratchDir() {
        std::error_code ec;
        std::filesystem::remove_all(path, ec);
    }
};

// Write the base vectors of the built IDs in position order, in the format
// iRangeGraph_Search reads: int32 count, int32 dim, then float32 rows.
// `row_of` gives the vector of a position as float32.
template <typename RowOf>
void write_vector_file(const std::string& path, size_t count, size_t dim, RowOf&& row_of) {
    std::ofstream out(path, std::ios::binary);
    if (!out) throw std::runtime_error(path + ": cannot write");
    const int32_t header[2] = {static_cast<int32_t>(count), static_cast<int32_t>(dim)};
    out.write(reinterpret_cast<const char*>(header), sizeof(header));
    std::vector<float> row(dim);
    for (size_t p = 0; p < count; ++p) {
        row_of(p, row.data());
        out.write(reinterpret_cast<const char*>(row.data()), static_cast<std::streamsize>(dim * sizeof(float)));
    }
    out.close();  // flushes; a failed flush sets failbit
    if (!out) throw std::runtime_error(path + ": write failed");
}

// Write the neighbour lists as upstream buildandsave does and as
// iRangeGraph_Search reads them: for each position, for each tree level from
// the root (0) to the deepest, an int32 count followed by that many int32
// neighbour positions. Returns the file size.
int64_t write_edges(const std::string& path, const iRangeGraph::iRangeGraph_Build<float>& build, size_t count) {
    std::ofstream out(path, std::ios::binary);
    if (!out) throw std::runtime_error(path + ": cannot write");
    const int levels = build.tree->max_depth + 1;
    std::vector<int32_t> buf;
    int64_t bytes = 0;
    for (size_t pid = 0; pid < count; ++pid) {
        buf.clear();
        for (int level = 0; level < levels; ++level) {
            const auto& list = build.edges[pid][static_cast<size_t>(level)];
            buf.push_back(static_cast<int32_t>(list.size()));
            for (const auto& entry : list) buf.push_back(entry.second);  // (distance, position)
        }
        out.write(reinterpret_cast<const char*>(buf.data()), static_cast<std::streamsize>(buf.size() * sizeof(int32_t)));
        bytes += static_cast<int64_t>(buf.size() * sizeof(int32_t));
    }
    out.close();  // flushes; a failed flush sets failbit
    if (!out) throw std::runtime_error(path + ": write failed");
    return bytes;
}

// Free what iRangeGraph_Build allocates with new and never frees (its segment
// tree and distance space), so that it does not count in search_rss_bytes.
void release_build(std::unique_ptr<iRangeGraph::iRangeGraph_Build<float>>& build) {
    if (!build) return;
    for (iRangeGraph::TreeNode* node : build->tree->treenodes) delete node;
    delete build->tree;
    delete build->space;
    build.reset();
}

// ---------------------------------------------------------------------------
// Operations

// Search every evaluated query of one search operation with every search set.
void run_search(RunContext& ctx, const Operation& op, iRangeGraph::iRangeGraph_Search<float>& index,
                const SortedIds& sorted, int predicate, const std::vector<SearchParams>& sets) {
    const Problem& exp = *ctx.problem;
    const VectorFile& query = *ctx.query;
    const size_t dim = query.dim();
    const int top_k = exp.top_k();
    const size_t count = sorted.order.size();

    const std::string checkpoint = op.raw.at("checkpoint").get<std::string>();
    // Untimed: reading the conditions and the query vectors as float32.
    const std::vector<Condition> conditions = exp.conditions(op.raw.at("workload").get<std::string>());
    const std::vector<int64_t> rows = exp.query_rows(checkpoint);
    std::vector<float> xq(rows.size() * dim);
    for (size_t j = 0; j < rows.size(); ++j) query.row_as_float(static_cast<size_t>(rows[j]), xq.data() + j * dim);

    for (size_t k = 0; k < sets.size(); ++k) {
        const SearchParams& s = sets[k];
        std::vector<int64_t> ids(rows.size() * static_cast<size_t>(top_k), -1);
        std::vector<double> latency(rows.size());
        std::vector<iRangeGraph::PFI> found;
        int64_t searched = 0;
        index.metric_distance_computations = 0;
        index.metric_hops = 0;
        for (size_t j = 0; j < rows.size(); ++j) {
            const auto& intervals = conditions[static_cast<size_t>(rows[j])].values[static_cast<size_t>(predicate)]
                                            .intervals;
            // Timed: mapping the value interval to a position range, and the
            // search. A query that matches nothing is not searched; it returns
            // -1 and its latency is the mapping.
            const int64_t t0 = now_ns();
            size_t first = 0, last = 0;
            if (!intervals.empty()) std::tie(first, last) = sorted.positions(intervals[0].first, intervals[0].second);
            if (first >= last) {
                latency[j] = (now_ns() - t0) / 1e6;
                continue;
            }
            {
                const int left = static_cast<int>(first), right = static_cast<int>(last - 1);
                std::vector<iRangeGraph::TreeNode*> nodes = index.tree->range_filter(index.tree->root, left, right);
                std::priority_queue<iRangeGraph::PFI> res =
                        index.TopDown_nodeentries_search(nodes, xq.data() + j * dim, s.ef_search, top_k, left, right,
                                                         s.edge_limit);
                // The queue pops the farthest first; return the nearest first,
                // as IDs. Equal distances keep the order of their positions.
                found.clear();
                while (!res.empty()) {
                    found.push_back(res.top());
                    res.pop();
                }
                std::reverse(found.begin(), found.end());
                for (size_t r = 0; r < found.size() && r < static_cast<size_t>(top_k); ++r) {
                    const int pos = found[r].second;
                    if (pos < left || pos > right || static_cast<size_t>(pos) >= count)
                        throw std::runtime_error("iRangeGraph returned position " + std::to_string(pos) +
                                                 " outside the query range");
                    ids[j * static_cast<size_t>(top_k) + r] = sorted.order[static_cast<size_t>(pos)];
                }
            }
            latency[j] = (now_ns() - t0) / 1e6;
            ++searched;
        }
        const json stats = {{"searched_queries", searched},
                            {"unsatisfiable_queries", static_cast<int64_t>(rows.size()) - searched},
                            {"distance_computations", index.metric_distance_computations},
                            {"hops", index.metric_hops}};
        write_search_outputs(ctx.args.out, checkpoint, k, static_cast<size_t>(top_k), ids, latency, nullptr, nullptr,
                             &stats);
    }
}

json index_key(RunContext& ctx) {
    const Problem& exp = *ctx.problem;
    const int attribute = check_supported(exp);
    return index_key_of(parse_build(ctx.config.build), exp.attributes()[static_cast<size_t>(attribute)].name);
}

void run(RunContext& ctx) {
    const Problem& exp = *ctx.problem;
    // Check everything before doing any work.
    const BuildParams build = parse_build(ctx.config.build);
    std::vector<SearchParams> sets;
    for (const json& s : ctx.config.search) sets.push_back(parse_search(s, exp.top_k(), build.M));
    check_keys(ctx.config.update, {"execution"}, "update");
    const int attribute = check_supported(exp);
    const int predicate = exp.dnf()[0][0];
    const std::string attribute_name = exp.attributes()[static_cast<size_t>(attribute)].name;
    ctx.environment["build_threads"] = build.threads;

    ctx.query = open_dataset(ctx.args.query, exp.query(), "query", false);
    const size_t count = exp.ops()[0].raw.at("count").get<size_t>();
    const size_t dim = exp.base().dim;
    if (count == 0 || count > static_cast<size_t>(std::numeric_limits<int32_t>::max()))
        throw std::runtime_error("iRangeGraph needs between 1 and 2^31 - 1 vectors");

    // Timed (part of the build or load time): sorting the built IDs by the
    // attribute. iRangeGraph expects its points in attribute order; the
    // search maps a range of values to a range of positions with it.
    const int64_t t_sort = now_ns();
    const SortedIds sorted(exp.attributes()[static_cast<size_t>(attribute)], count);
    const double sort_seconds = (now_ns() - t_sort) / 1e9;
    const std::optional<NpyArray> id_to_row = exp.id_to_row();
    const int64_t* map = id_to_row ? id_to_row->as<int64_t>() : nullptr;
    std::unique_ptr<VectorFile> base = open_dataset(ctx.args.base, exp.base(), "base", false);
    const auto row_of = [&](size_t pos, float* out) {
        const int64_t id = sorted.order[pos];
        base->row_as_float(map ? static_cast<size_t>(map[id]) : static_cast<size_t>(id), out);
    };

    const ScratchDir scratch(ctx.args.out + "/" + kScratchDir);
    const std::string vector_path = scratch.path + "/vectors.bin";
    std::string edges_path;
    std::unique_ptr<iRangeGraph::iRangeGraph_Search<float>> index;
    iRangeGraph::DataLoader search_storage;  // the search class keeps a pointer to one; unused
    const bool inner_product = is_inner_product(exp.metric());
    const auto load_index = [&] {
        index = std::make_unique<iRangeGraph::iRangeGraph_Search<float>>(vector_path, edges_path, &search_storage,
                                                                          build.M, inner_product);
    };

    if (!ctx.args.index_in.empty()) {
        const std::string dir = ctx.args.index_in;
        const json info = read_json_file(dir + "/" + kIndexInfoFile);
        check_index_info(info, version_info(), exp, index_key_of(build, attribute_name));
        edges_path = dir + "/" + kIndexFile;
        // The search class does not check the file length.
        if (static_cast<int64_t>(std::filesystem::file_size(edges_path)) != info.at("index_size_bytes").get<int64_t>())
            throw std::runtime_error(edges_path + ": the file size does not match index_info.json");
        // Untimed, like reading the base: the vectors in position order.
        write_vector_file(vector_path, count, dim, row_of);
        const int64_t t0 = now_ns();
        load_index();
        const int64_t t1 = now_ns();
        report_loaded_build(ctx.summary, info);
        ctx.summary["load_time_sec"] = sort_seconds + (t1 - t0) / 1e9;
        ctx.summary["index_size_bytes"] = info.at("index_size_bytes");
    } else {
        // The method's API takes the whole base (DataLoader::data_points), so
        // it is held, as float32, until the build has finished (the runner
        // contract's exception). Untimed: reading the vectors in position
        // order.
        auto storage = std::make_unique<iRangeGraph::DataLoader>();
        storage->Dim = static_cast<int>(dim);
        storage->data_nb = static_cast<int>(count);
        storage->data_points.resize(count);
        for (size_t p = 0; p < count; ++p) {
            storage->data_points[p].resize(dim);
            row_of(p, storage->data_points[p].data());
        }
        // Timed, with the sort above: the constructor (which allocates the
        // segment tree and its nodes) and buildindex().
        const int64_t t0 = now_ns();
        auto irg = std::make_unique<iRangeGraph::iRangeGraph_Build<float>>(storage.get(), build.M,
                                                                            build.ef_construction, inner_product);
        irg->max_threads = static_cast<size_t>(build.threads);
        irg->seed = static_cast<unsigned>(build.seed);
        // As buildandsave does before building.
        irg->reverse_edges.resize(count);
        irg->buildindex();
        const int64_t t1 = now_ns();
        ctx.summary["index_source"] = "built";
        ctx.summary["build_time_sec"] = sort_seconds + (t1 - t0) / 1e9;
        ctx.summary["build_peak_rss_bytes"] = peak_rss_bytes();
        // Saving is not part of the build time. Without --index-out, the
        // neighbour lists go to the scratch directory, only to be read back.
        std::string dir = scratch.path;
        if (!ctx.args.index_out.empty()) {
            dir = ctx.args.index_out;
            std::filesystem::create_directories(dir);
        }
        edges_path = dir + "/" + kIndexFile;
        const int64_t size = write_edges(edges_path, *irg, count);
        ctx.summary["index_size_bytes"] = size;
        if (!ctx.args.index_out.empty())
            write_json(dir + "/" + kIndexInfoFile,
                       index_info_json(version_info(), exp, index_key_of(build, attribute_name),
                                       {{"build", ctx.config.build},
                                        {"build_time_sec", ctx.summary["build_time_sec"]},
                                        {"index_size_bytes", size}}));
        write_vector_file(vector_path, count, dim,
                          [&](size_t p, float* out) { std::copy_n(storage->data_points[p].data(), dim, out); });
        // Release the build's structures and vectors before loading the
        // search index, which holds its own copy of the vectors.
        release_build(irg);
        storage.reset();
        load_index();
    }
    index->search_seed = static_cast<unsigned>(build.seed);
    if (index->max_elements_ != count || index->dim_ != dim)
        throw std::runtime_error("the index does not match the build operation");
    std::filesystem::remove_all(scratch.path);
    base.reset();

    // The IDs and values in attribute order, which the runner keeps to map a
    // range of values to positions (iRangeGraph expects sorted points).
    ctx.summary["aux_size_bytes"] = sorted.bytes();
    ctx.summary["vector_mode"] = exp.base().dtype == "float32" ? "native" : "float32";
    // Once the build's buffers are released: the search index (graph and
    // vectors) and the sorted attribute values.
    start_search_rss(ctx);

    for (const Operation& op : exp.ops()) {
        if (op.op != "search") continue;
        report_progress(ctx, op);
        run_search(ctx, op, *index, sorted, predicate, sets);
    }
}

}  // namespace

int main(int argc, char** argv) { return runner_main(argc, argv, version_info(), run, index_key); }
