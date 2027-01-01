// ground_truth: computes gt.npy, the ties (gt_ties.offsets.npy,
// gt_ties.ids.npy), the boundary counts (gt_boundary.npy) and the match counts
// (matches.npy) for every search checkpoint of a problem.
//
// The generator writes the problem directory without them and calls this
// tool. The ground truth of a query is the top_k matching live IDs by
// (distance, ID), computed with the same condition evaluator, distance and
// top-k code as the exact runner, so the exact runner returns exactly gt.npy.
// The ties of a query are the other matching live IDs at the same distance as
// the top_k-th entry (src/bfct_bench/problem.py, "Ground truth"), and the
// boundary count of a query is the number of its ground truth entries at that
// distance. The evaluator's recall_tie works from IDs and these counts alone,
// so this tool is the only place where distances of the ground truth are
// computed.
//
// Unlike the runner, it is not timed: queries are processed in parallel
// (OpenMP), in blocks of queries that share one pass over the base vectors.
// Within a block, the base vectors are visited in chunks small enough to stay
// in the cache while every query of the block reads them. The order in which
// candidates are pushed does not change a top-k by (distance, ID), so neither
// blocking nor threading changes the result (neither the ties: see TopKTies).
//
// In a dynamic problem the operations are replayed in order (DatasetState
// in dynamic.h), so every checkpoint is computed over the IDs live at that
// point and with the attribute values of that point.
//
// Usage:
//   ground_truth --problem <dir> --base <file> --query <file> --out <dir>
//                [--threads <n>] [--query-block <n>]
// writes <out>/<checkpoint>/{gt.npy,gt_ties.offsets.npy,gt_ties.ids.npy,gt_boundary.npy,matches.npy}.
#include <omp.h>

#include <algorithm>
#include <cstdint>
#include <cstdio>
#include <exception>
#include <filesystem>
#include <iostream>
#include <map>
#include <optional>
#include <string>
#include <vector>

#include "bfct_bench/condition.h"
#include "bfct_bench/runner.h"
#include "bfct_bench/topk.h"

using namespace bfct_bench;

namespace {

struct Options {
    std::string problem, base, query, out;
    int threads = 0;          // 0: OpenMP default
    size_t query_block = 32;  // queries sharing one pass over the base vectors
};

Options parse_options(int argc, char** argv) {
    Options o;
    std::map<std::string, std::string*> strings = {
        {"--problem", &o.problem}, {"--base", &o.base}, {"--query", &o.query}, {"--out", &o.out}};
    for (int i = 1; i < argc; ++i) {
        std::string key = argv[i];
        if (i + 1 >= argc) throw std::runtime_error("missing value for " + key);
        std::string value = argv[++i];
        if (strings.count(key)) {
            *strings[key] = value;
        } else if (key == "--threads") {
            o.threads = std::stoi(value);
        } else if (key == "--query-block") {
            o.query_block = static_cast<size_t>(std::stoul(value));
        } else {
            throw std::runtime_error("unknown argument " + key);
        }
    }
    for (const auto& [key, ptr] : strings)
        if (ptr->empty()) throw std::runtime_error("missing argument " + key);
    if (o.query_block == 0) throw std::runtime_error("--query-block must be positive");
    return o;
}

// Number of IDs per chunk of the base pass: about 1 MiB of vectors, a multiple
// of 64 so that a chunk covers whole bitmap words.
size_t chunk_ids(size_t row_bytes) {
    size_t n = (size_t{1} << 20) / std::max<size_t>(row_bytes, 1);
    return std::max<size_t>(64, n / 64 * 64);
}

template <typename T, Metric M>
void compute(const Problem& exp, const VectorFile& base, const VectorFile& query, const AttributeIndex& index,
             const Bitmap& live, const int64_t* id_to_row, const std::vector<Condition>& conditions,
             const std::vector<int64_t>& rows, size_t query_block, std::vector<int64_t>& gt,
             std::vector<std::vector<int64_t>>& ties, std::vector<int64_t>& boundary,
             std::vector<int64_t>& matches) {
    const size_t dim = base.dim();
    const size_t top_k = static_cast<size_t>(exp.top_k());
    // Only the known IDs [0, index.count()) can match; IDs not yet inserted are
    // neither scanned nor given room in the match bitmaps.
    const size_t count = index.count();
    const size_t chunk = chunk_ids(dim * sizeof(T));
    const size_t blocks = (rows.size() + query_block - 1) / query_block;
    gt.assign(rows.size() * top_k, -1);
    ties.assign(rows.size(), {});
    boundary.assign(rows.size(), 0);
    matches.assign(rows.size(), 0);

    // An exception must not leave the parallel region (std::terminate). The
    // first one is kept, the remaining blocks are skipped, and it is rethrown
    // after the region so that main reports it.
    std::exception_ptr error;
#pragma omp parallel
    {
        // Per-thread scratch: the evaluator's bitmaps and one match bitmap per
        // query of a block.
        std::optional<ConditionEvaluator> evaluator;
        std::vector<Bitmap> match;
        try {
            evaluator.emplace(exp, index);
            match.assign(query_block, Bitmap(count));
        } catch (...) {
#pragma omp critical(ground_truth_error)
            if (!error) error = std::current_exception();
        }
#pragma omp for schedule(dynamic, 1)
        for (size_t b = 0; b < blocks; ++b) {
            bool failed;
#pragma omp critical(ground_truth_error)
            failed = static_cast<bool>(error);
            if (failed) continue;
            try {
                const size_t first = b * query_block;
                const size_t n = std::min(query_block, rows.size() - first);
                std::vector<TopKTies> topk(n, TopKTies(top_k));
                std::vector<const T*> q(n);
                for (size_t j = 0; j < n; ++j) {
                    const size_t row = static_cast<size_t>(rows[first + j]);
                    q[j] = reinterpret_cast<const T*>(query.row(row));
                    evaluator->evaluate(conditions[row], live, match[j]);
                    matches[first + j] = static_cast<int64_t>(match[j].count());
                }
                for (size_t begin = 0; begin < count; begin += chunk) {
                    const size_t end = std::min(count, begin + chunk);
                    for (size_t j = 0; j < n; ++j) {
                        match[j].for_each_in(begin, end, [&](size_t id) {
                            const size_t r = id_to_row ? static_cast<size_t>(id_to_row[id]) : id;
                            topk[j].push(distance<M>(reinterpret_cast<const T*>(base.row(r)), q[j], dim),
                                         static_cast<int64_t>(id));
                        });
                    }
                }
                for (size_t j = 0; j < n; ++j)
                    ties[first + j] = topk[j].drain(gt.data() + (first + j) * top_k, &boundary[first + j]);
            } catch (...) {
#pragma omp critical(ground_truth_error)
                if (!error) error = std::current_exception();
            }
        }
    }
    if (error) std::rethrow_exception(error);
}

void run(const Options& opt) {
    if (opt.threads > 0) omp_set_num_threads(opt.threads);
    Problem exp(opt.problem);
    const size_t count = exp.ops()[0].raw.at("count").get<size_t>();
    if (exp.is_static() && count != exp.base().count)
        throw std::runtime_error("ground_truth: a static problem builds from every base vector");

    std::unique_ptr<VectorFile> base = open_dataset(opt.base, exp.base(), "base", true);
    std::unique_ptr<VectorFile> query = open_dataset(opt.query, exp.query(), "query", false);
    std::optional<NpyArray> id_to_row = exp.id_to_row();
    const int64_t* map = id_to_row ? id_to_row->as<int64_t>() : nullptr;
    DatasetState state(exp.base().count, count);
    ConditionIndex index(exp, count);

    for (const Operation& op : exp.ops()) {
        if (op.op == "build") continue;
        if (op.op != "search") {
            const Update u = read_update(exp, op);
            state.check(u);
            state.apply(u, exp);
            index.updated(u, state.known());
            continue;
        }
        const std::string checkpoint = op.raw.at("checkpoint").get<std::string>();
        const std::vector<Condition> conditions = exp.conditions(op.raw.at("workload").get<std::string>());
        const std::vector<int64_t> rows = exp.query_rows(checkpoint);
        const int64_t t0 = now_ns();
        std::vector<int64_t> gt;
        std::vector<std::vector<int64_t>> ties;
        std::vector<int64_t> boundary;
        std::vector<int64_t> matches;
        const AttributeIndex& current = index.get();
        const auto compute_of = [&](auto tag, auto metric) {
            compute<decltype(tag), decltype(metric)::value>(exp, *base, *query, current, state.live(), map, conditions,
                                                            rows, opt.query_block, gt, ties, boundary, matches);
        };
        with_metric(exp.metric(), [&](auto metric) {
            if (base->dtype() == DType::kFloat32) {
                compute_of(float{}, metric);
            } else {
                compute_of(uint8_t{}, metric);
            }
        });
        // The ties in CSR form: the ties of row j are ids[offsets[j]:offsets[j+1]].
        std::vector<int64_t> offsets(rows.size() + 1, 0);
        size_t max_ties = 0;
        for (size_t j = 0; j < rows.size(); ++j) {
            offsets[j + 1] = offsets[j] + static_cast<int64_t>(ties[j].size());
            max_ties = std::max(max_ties, ties[j].size());
        }
        std::vector<int64_t> ids;
        ids.reserve(static_cast<size_t>(offsets.back()));
        for (const std::vector<int64_t>& t : ties) ids.insert(ids.end(), t.begin(), t.end());
        const std::string dir = opt.out + "/" + checkpoint;
        std::filesystem::create_directories(dir);
        write_npy(dir + "/gt.npy", gt.data(), {rows.size(), static_cast<size_t>(exp.top_k())});
        write_npy(dir + "/gt_ties.offsets.npy", offsets.data(), {offsets.size()});
        write_npy(dir + "/gt_ties.ids.npy", ids.data(), {ids.size()});
        write_npy(dir + "/gt_boundary.npy", boundary.data(), {boundary.size()});
        write_npy(dir + "/matches.npy", matches.data(), {matches.size()});
        std::fprintf(stderr, "[ground_truth] %s: %zu queries in %.1f s, ties max %zu total %zu\n",
                     checkpoint.c_str(), rows.size(), (now_ns() - t0) / 1e9, max_ties, ids.size());
    }
}

}  // namespace

int main(int argc, char** argv) {
    try {
        run(parse_options(argc, argv));
    } catch (const std::exception& e) {
        std::cerr << "ground_truth: " << e.what() << std::endl;
        return 1;
    }
    return 0;
}
