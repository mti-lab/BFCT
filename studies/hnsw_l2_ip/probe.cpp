// Probe of the hnswlib graphs of the hnsw_l2_ip study (README.md).
//
// Three subcommands, reading the bfct-bench problem and dataset files:
//
//   build  METRIC BASE OUT_INDEX THREADS M EF_CONSTRUCTION SEED
//       Build the graph as the hnswlib runner does (runners/hnswlib/hnswlib_runner.cpp:
//       levels drawn from the graph's generator on one thread in ID order and
//       passed to addPoint, patch 0002; THREADS threads then add the points
//       concurrently, taking the next ID in turn) and save it without the
//       vectors (patch 0001). Prints one JSON object with the build time.
//   graph  METRIC BASE INDEX OUT_DIR
//       Dump the layer-0 adjacency by ID (adj0.npy, int32, -1 padded), the
//       level of every ID (levels.npy, int32), two layer-0 reachabilities
//       (uint8: 1 when a breadth-first walk over the layer-0 links reaches the
//       ID): reach0.npy from the entry point, reach0_upper.npy from every
//       point of a level above 0 (the layer-0 search of a query starts from
//       one of them, the end of the greedy descent, so an ID outside this set
//       cannot be returned), and graph.json (n, maxM0, maxM, maxlevel, entry).
//   search METRIC PROBLEM BASE QUERY INDEX ROWS EFS OUT_CSV
//       For every workload of PROBLEM (its first checkpoint, s00_<workload>)
//       and every query position in ROWS (one per line, into the
//       checkpoint's queries.npy), search with each ef of EFS (comma
//       separated) through the inline filter, with hnswlib's searchKnn, and
//       write one CSV row per search: the recall@k against the problem's
//       gt.npy (IDs only, no ties), the distance computations (ndis), the
//       filter calls and passes, and the latency. The searches run on all
//       OpenMP threads; the latency is that of one search among concurrent
//       ones, so ndis, not the latency, is the cost to compare.
//
// The graph code is that of the patched hnswlib clone of bfct-bench, compiled
// with the runner's flags (-O3 -march=native): the graph is the runner's.
#include <hnswlib/hnswlib.h>
#include <omp.h>

#include <algorithm>
#include <atomic>
#include <chrono>
#include <deque>
#include <fstream>
#include <iostream>
#include <sstream>
#include <thread>

#include "bfct_bench/hnsw_space.h"
#include "bfct_bench/inline_filter.h"
#include "bfct_bench/npy.h"
#include "bfct_bench/problem.h"
#include "bfct_bench/vectors.h"

// npy.h declares descriptors for the types the runners write; add the two
// this probe writes.
namespace bfct_bench {
template <>
struct NpyDescr<int32_t> {
    static constexpr const char* value = "<i4";
};
template <>
struct NpyDescr<uint8_t> {
    static constexpr const char* value = "|u1";
};
}  // namespace bfct_bench

using namespace bfct_bench;
using Index = hnswlib::HierarchicalNSW<float>;

namespace {

Metric parse_metric(const std::string& s) {
    if (s == "l2") return Metric::kL2;
    if (s == "ip") return Metric::kIp;
    throw std::runtime_error("metric must be l2 or ip");
}

// Per-thread count of distance computations. The wrapped space forwards to
// hnswlib's own L2 or inner-product function (make_hnsw_space, as the runner).
thread_local size_t tl_ndis = 0;
struct CountingSpace : hnswlib::SpaceInterface<float> {
    std::unique_ptr<hnswlib::SpaceInterface<float>> inner;
    hnswlib::DISTFUNC<float> f;
    void* param;
    CountingSpace(Metric m, size_t d) : inner(make_hnsw_space(m, d)) {
        f = inner->get_dist_func();
        param = inner->get_dist_func_param();
    }
    static float distance(const void* a, const void* b, const void* ctx) {
        ++tl_ndis;
        auto* self = static_cast<const CountingSpace*>(ctx);
        return self->f(a, b, self->param);
    }
    size_t get_data_size() override { return inner->get_data_size(); }
    hnswlib::DISTFUNC<float> get_dist_func() override { return distance; }
    void* get_dist_func_param() override { return this; }
};

// Load a graph saved without its vectors and write the vectors back by label,
// as the runner's --index-in does.
std::unique_ptr<Index> load_index(hnswlib::SpaceInterface<float>* space, const std::string& path,
                                  const VectorFile& base, bool with_vectors) {
    const size_t n = base.count();
    auto index = std::make_unique<Index>(space);
    index->loadIndex(path, space, n, /*with_vectors=*/false);
    if (index->cur_element_count != n) throw std::runtime_error("index size differs from the base");
    if (with_vectors) {
#pragma omp parallel for schedule(static)
        for (size_t i = 0; i < n; ++i) {
            const size_t label = index->getExternalLabel(static_cast<hnswlib::tableint>(i));
            base.row_as_float(label, reinterpret_cast<float*>(index->getDataByInternalId(i)));
        }
    }
    return index;
}

int cmd_build(int argc, char** argv) {
    if (argc != 9) throw std::runtime_error("usage: probe build METRIC BASE OUT_INDEX THREADS M EF_CONSTRUCTION SEED");
    const Metric metric = parse_metric(argv[2]);
    VectorFile base(argv[3], "npy");
    const size_t n = base.count(), d = base.dim();
    const int threads = std::stoi(argv[5]);
    const size_t m = std::stoul(argv[6]), ef_construction = std::stoul(argv[7]), seed = std::stoul(argv[8]);
    if (threads < 1) throw std::runtime_error("THREADS must be at least 1");
    auto space = make_hnsw_space(metric, d);
    Index index(space.get(), n, m, ef_construction, seed);
    // The levels as the runner draws them: from the graph's generator, one
    // thread, in ID order.
    std::vector<int> levels(n);
    for (size_t i = 0; i < n; ++i) levels[i] = index.getRandomLevel(index.mult_);
    const auto t0 = std::chrono::steady_clock::now();
    std::atomic<size_t> next{0};
    std::vector<std::thread> pool;
    for (int w = 0; w < threads; ++w) {
        pool.emplace_back([&] {
            std::vector<float> x(d);
            for (size_t i = next++; i < n; i = next++) {
                base.row_as_float(i, x.data());
                index.addPoint(x.data(), i, levels[i]);
                if (i % 100000 == 0) std::cerr << "added " << i << std::endl;
            }
        });
    }
    for (auto& t : pool) t.join();
    const double sec = std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
    index.saveIndex(argv[4], /*with_vectors=*/false);
    std::cout << "{\"metric\": \"" << argv[2] << "\", \"count\": " << n << ", \"M\": " << m
              << ", \"ef_construction\": " << ef_construction << ", \"seed\": " << seed
              << ", \"build_threads\": " << threads << ", \"build_time_sec\": " << sec << "}" << std::endl;
    return 0;
}

int cmd_graph(int argc, char** argv) {
    if (argc != 6) throw std::runtime_error("usage: probe graph METRIC BASE INDEX OUT_DIR");
    const Metric metric = parse_metric(argv[2]);
    VectorFile base(argv[3], "npy");
    const size_t n = base.count();
    auto space = make_hnsw_space(metric, base.dim());
    // The links only: the vectors are not needed.
    auto index = load_index(space.get(), argv[4], base, /*with_vectors=*/false);
    const std::string out = argv[5];
    const size_t m0 = index->maxM0_;
    // Layer-0 adjacency by label (labels equal internal IDs after a build that
    // adds every ID once, but map them anyway).
    std::vector<int32_t> adj(n * m0, -1);
    std::vector<int32_t> levels(n);
    for (size_t i = 0; i < n; ++i) {
        const size_t u = index->getExternalLabel(i);
        levels[u] = index->element_levels_[i];
        auto* ll = index->get_linklist0(i);
        const size_t c = index->getListCount(ll);
        auto* nb = reinterpret_cast<hnswlib::tableint*>(ll + 1);
        for (size_t j = 0; j < c; ++j) adj[u * m0 + j] = static_cast<int32_t>(index->getExternalLabel(nb[j]));
    }
    // Breadth-first reachability on layer 0 from a set of sources.
    auto reachable = [&](const std::vector<size_t>& sources) {
        std::vector<uint8_t> reach(n, 0);
        std::deque<size_t> queue;
        for (size_t s : sources) {
            if (!reach[s]) {
                reach[s] = 1;
                queue.push_back(s);
            }
        }
        while (!queue.empty()) {
            const size_t u = queue.front();
            queue.pop_front();
            for (size_t j = 0; j < m0; ++j) {
                const int32_t v = adj[u * m0 + j];
                if (v < 0) break;
                if (!reach[v]) {
                    reach[v] = 1;
                    queue.push_back(static_cast<size_t>(v));
                }
            }
        }
        return reach;
    };
    const size_t entry = index->getExternalLabel(index->enterpoint_node_);
    // The layer-0 search starts where the greedy descent through the upper
    // layers ends: a point of a level above 0 (the entry point itself when
    // the graph has one layer).
    std::vector<size_t> upper{entry};
    for (size_t u = 0; u < n; ++u) {
        if (levels[u] > 0) upper.push_back(u);
    }
    const std::vector<uint8_t> reach = reachable({entry});
    const std::vector<uint8_t> reach_upper = reachable(upper);
    write_npy(out + "/adj0.npy", adj.data(), {n, m0});
    write_npy(out + "/levels.npy", levels.data(), {n});
    write_npy(out + "/reach0.npy", reach.data(), {n});
    write_npy(out + "/reach0_upper.npy", reach_upper.data(), {n});
    std::ofstream info(out + "/graph.json");
    info << "{\"n\": " << n << ", \"maxM0\": " << m0 << ", \"maxM\": " << index->maxM_
         << ", \"maxlevel\": " << index->maxlevel_ << ", \"entry\": " << entry << "}\n";
    return 0;
}

// The inline filter with counters of its calls and passes.
struct CountingFilter : hnswlib::BaseFilterFunctor {
    const InlineCondition& cond;
    size_t calls = 0, passed = 0;
    explicit CountingFilter(const InlineCondition& c) : cond(c) {}
    bool operator()(hnswlib::labeltype id) override {
        ++calls;
        const bool ok = cond(id);
        passed += ok;
        return ok;
    }
};

int cmd_search(int argc, char** argv) {
    if (argc != 10) throw std::runtime_error("usage: probe search METRIC PROBLEM BASE QUERY INDEX ROWS EFS OUT_CSV");
    const Metric metric = parse_metric(argv[2]);
    Problem problem(argv[3]);
    if (problem.metric() != metric) throw std::runtime_error("metric differs from the problem's");
    VectorFile base(argv[4], "npy"), queries(argv[5], "npy");
    const size_t n = base.count(), d = base.dim();
    CountingSpace space(metric, d);
    auto index = load_index(&space, argv[6], base, /*with_vectors=*/true);
    AttributeStore store(problem, n);
    std::vector<size_t> rows;
    {
        std::ifstream in(argv[7]);
        size_t r;
        while (in >> r) rows.push_back(r);
    }
    std::vector<size_t> efs;
    {
        std::stringstream ss(argv[8]);
        std::string tok;
        while (std::getline(ss, tok, ',')) efs.push_back(std::stoul(tok));
    }
    const size_t k = static_cast<size_t>(problem.top_k());
    std::ofstream out(argv[9]);
    out << "workload,pos,qrow,ef,recall,returned,ndis,filter_calls,filter_passes,ms\n";

    for (const auto& w : problem.manifest().at("workloads")) {
        const std::string wid = w.at("workload_id");
        const auto all_rows = problem.query_rows("s00_" + wid);
        const auto conds = problem.conditions(wid);
        NpyArray g = read_npy(problem.path("checkpoints/s00_" + wid + "/gt.npy"), "<i8");
        const int64_t* gt = g.as<int64_t>();
        for (size_t r : rows) {
            if (r >= all_rows.size()) throw std::runtime_error("query position out of range");
        }
        for (size_t ef : efs) {
            index->setEf(ef);
            std::vector<std::string> lines(rows.size());
#pragma omp parallel
            {
                InlineCondition cond(problem, store);
                std::vector<float> q(d);
#pragma omp for schedule(dynamic, 1)
                for (size_t i = 0; i < rows.size(); ++i) {
                    const size_t r = rows[i];
                    queries.row_as_float(static_cast<size_t>(all_rows[r]), q.data());
                    cond.set(conds[r]);
                    CountingFilter filter(cond);
                    tl_ndis = 0;
                    const auto t0 = std::chrono::steady_clock::now();
                    auto top = index->searchKnn(q.data(), k, &filter);
                    const double ms =
                        std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
                    const int64_t* truth = gt + r * k;
                    size_t nt = 0, hits = 0;
                    for (size_t t = 0; t < k; ++t) nt += truth[t] >= 0;
                    const size_t returned = top.size();
                    while (!top.empty()) {
                        const auto id = static_cast<int64_t>(top.top().second);
                        hits += std::find(truth, truth + k, id) != truth + k;
                        top.pop();
                    }
                    std::ostringstream line;
                    line << wid << ',' << r << ',' << all_rows[r] << ',' << ef << ','
                         << (nt ? static_cast<double>(hits) / nt : 1.0) << ',' << returned << ',' << tl_ndis << ','
                         << filter.calls << ',' << filter.passed << ',' << ms << '\n';
                    lines[i] = line.str();
                }
            }
            for (const auto& l : lines) out << l;
            out.flush();
            std::cerr << "searched " << wid << " ef=" << ef << std::endl;
        }
    }
    return 0;
}

}  // namespace

int main(int argc, char** argv) {
    try {
        if (argc < 2) throw std::runtime_error("usage: probe build|graph|search ...");
        const std::string cmd = argv[1];
        if (cmd == "build") return cmd_build(argc, argv);
        if (cmd == "graph") return cmd_graph(argc, argv);
        if (cmd == "search") return cmd_search(argc, argv);
        throw std::runtime_error("unknown subcommand " + cmd);
    } catch (const std::exception& e) {
        std::cerr << "error: " << e.what() << std::endl;
        return 1;
    }
}
