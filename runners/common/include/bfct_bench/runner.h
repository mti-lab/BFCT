// The shared part of every runner, and the contract a runner follows.
//
// This header holds the command line, run.json, summary.json, environment, peak
// memory, output files, parameter parsing, reading base vectors by ID and the
// facts kept next to a saved index. A runner implements a body that executes
// the operations and fills the method-specific summary fields; runner_main()
// does everything else. A runner that saves indexes also implements the index
// key (--index-key).
//
// ## Contract
//
// A runner is one executable per method. It runs one problem directory (the
// format is in src/bfct_bench/problem.py) with one set of build parameters and
// writes raw outputs; the evaluator computes the metrics.
//
//   <runner> --problem <dir> --base <file> --query <file> --config <run.json>
//            --out <dir> [--index-in <dir> | --index-out <dir>]
//   <runner> --version
//   <runner> --index-key --problem <dir> --config <run.json>
//
// run.json: {"name": ..., "build": {...}, "search": [{...}, ...],
// "update": {"execution": "single" | "batch", ...}}. Every search set runs at
// every search operation; the list may be empty only for a problem without
// searches. A key the runner does not accept fails the run. build_threads sets
// the threads of the build only (0: every available CPU).
//
// Execution. The operations run in file order.
// - Base vectors are read in the file's dtype and converted to float32 only
//   when the method needs it (vector_mode), without a second full copy, except
//   for a method whose API takes the whole base as one float32 array: that
//   array is released once the method no longer needs it.
// - Inserted IDs keep their problem IDs; a method that numbers vectors itself
//   must arrive at the same ones, or the run fails.
// - The runner returns the method's results as they are. A deleted or
//   non-matching ID is not removed: the evaluator marks the run invalid.
// - An operation, condition shape or metric the method lacks ends the run
//   "unsupported" before any work.
//
// Timing. There is no warm-up, and searches and updates run on one thread.
// - The build time starts after the common input preparation (reading the
//   vectors and attributes and converting them to the types the method's API
//   takes) and includes every method-specific step.
// - A query's latency covers converting the condition into the method's own
//   terms, evaluating it, the search and writing the IDs into the output row.
//   Reading filters.jsonl and expanding the expression into DNF are excluded.
//   Nothing derived from a condition is reused across queries.
// - Only a method whose search takes a set of matching IDs built by the runner
//   reports the two parts (filter_ms, search_ms).
// - An update is timed per item (single) or per operation (batch); reading its
//   inputs is not. Work done once at the end of a single operation is
//   extra_seconds.
// - The shared condition evaluator (condition.h) is kept up to date outside
//   every timed region (ConditionIndex in dynamic.h). The attribute store of
//   in-search filtering (inline_filter.h) stands for the method's own
//   attributes, so its upkeep is timed.
//
// Index state. A search must not change any state that affects a later
// operation: running search sets A, B, A at one checkpoint returns the same IDs
// for both runs of A, also after updates.
//
// Outputs, under --out:
//
//   summary.json                                status, parameters, sizes and times (runner_main)
//   progress.jsonl                              one line per operation, when it starts
//   search/<checkpoint>/<k>/ids.npy             int64 (q, top_k), nearest first, padded with -1
//   search/<checkpoint>/<k>/latency_ms.npy      float64 (q,); also filter_ms.npy and search_ms.npy if separable
//   search/<checkpoint>/<k>/stats.json          optional method statistics
//   updates/<op_id>/seconds.npy, summary.json   write_update_outputs
//
// Memory and size fields of summary.json:
//
// - index_size_bytes: everything the method's index holds for the searches,
//   without the base vectors;
// - aux_size_bytes: the structures the benchmark adds to a method for its
//   conditions (the attribute store, the shared evaluator's index, iRangeGraph's
//   sorted IDs and values), right after the build or load; 0 when the method's
//   own index holds the attributes. The live-ID bitmap, per-label counts and
//   per-query scratch are not counted;
// - post_build_rss_bytes, search_rss_bytes: see start_search_rss;
// - peak_rss_bytes: the peak of the whole run (peak_rss_bytes()).
//
// The exit code is 0 for ok and unsupported.
#pragma once

#include <dlfcn.h>
#include <sched.h>
#include <unistd.h>

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <exception>
#include <filesystem>
#include <fstream>
#include <functional>
#include <iostream>
#include <limits>
#include <memory>
#include <optional>
#include <set>
#include <stdexcept>
#include <string>
#include <vector>

#include "bfct_bench/dynamic.h"
#include "bfct_bench/problem.h"
#include "bfct_bench/npy.h"
#include "bfct_bench/sha256.h"
#include "bfct_bench/vectors.h"

namespace bfct_bench {

// Thrown when the problem needs an operation or condition the method lacks.
struct Unsupported : std::runtime_error {
    using std::runtime_error::runtime_error;
};

struct Args {
    std::string problem, base, query, config, out, index_in, index_out;
};

// What the command line asks for.
enum class Mode { kRun, kVersion, kIndexKey };

struct RunConfig {
    json raw;
    std::string name;
    json build;                // one build-parameter set
    std::vector<json> search;  // search-parameter sets, run in this order
    json update;               // update parameters
    std::string execution = "single";
    // When the shared condition evaluator's index is rebuilt after updates
    // (update.condition_index). Only runners that use the shared evaluator
    // accept the key.
    ConditionIndexRefresh condition_index = ConditionIndexRefresh::kBeforeSearch;
};

// Everything a runner body works with. The body fills the method-specific
// summary fields (build_time_sec, index_size_bytes, vector_mode, ...).
struct RunContext {
    Args args;
    RunConfig config;
    std::unique_ptr<Problem> problem;
    std::unique_ptr<VectorFile> base, query;
    json summary;
    json environment = json::object();
    // Set by start_search_rss(): the peak RSS was reset right before the
    // searches of a static problem, so runner_main reports the peak during
    // them as search_rss_bytes.
    bool search_rss_started = false;
};

inline int64_t now_ns() {
    return std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now().time_since_epoch())
        .count();
}

inline std::string cpu_model() {
    std::ifstream in("/proc/cpuinfo");
    std::string line;
    while (std::getline(in, line))
        if (line.rfind("model name", 0) == 0) {
            auto pos = line.find(':');
            return pos == std::string::npos ? "" : line.substr(line.find_first_not_of(' ', pos + 1));
        }
    return "";
}

inline int available_cpus() {
    cpu_set_t set;
    CPU_ZERO(&set);
    if (sched_getaffinity(0, sizeof(set), &set) != 0) return 1;
    return CPU_COUNT(&set);
}

// ---------------------------------------------------------------------------
// Build identity known only at run time
//
// index_version covers the runner's revision, its pinned upstream, the compiler,
// the flags and the code target (runners/cmake/IndexVersion.cmake). Two things a saved index can
// depend on are chosen only when the runner runs: the BLAS library (the
// dynamic linker resolves libblas / libopenblas through the system's
// alternatives) and, for code with run-time dispatch (the faiss library), the
// SIMD level. --version reports them as index_env; the run script puts it into
// the cache key, and loading an index compares it.

// The BLAS library this process has loaded: {"library": <resolved path>,
// "config": ..., "core": ...} (config and core from OpenBLAS, null for other
// libraries), or null when no BLAS is loaded (the runner does not link one).
inline json blas_identity() {
    void* sgemm = dlsym(RTLD_DEFAULT, "sgemm_");
    if (!sgemm) return nullptr;
    json b = {{"library", nullptr}, {"config", nullptr}, {"core", nullptr}};
    Dl_info dl{};
    if (dladdr(sgemm, &dl) != 0 && dl.dli_fname) {
        std::error_code ec;
        const auto path = std::filesystem::canonical(dl.dli_fname, ec);
        b["library"] = ec ? std::string(dl.dli_fname) : path.string();
    }
    using Text = const char* (*)();
    if (auto f = reinterpret_cast<Text>(dlsym(RTLD_DEFAULT, "openblas_get_config"))) b["config"] = f();
    if (auto f = reinterpret_cast<Text>(dlsym(RTLD_DEFAULT, "openblas_get_corename"))) b["core"] = f();
    return b;
}

// The index_env of --version: the BLAS library and `simd_level`, the level
// that run-time dispatch picks (null for code whose target is fixed when it is
// compiled; index_version covers that).
inline json index_env(const json& simd_level = nullptr) {
    return {{"blas", blas_identity()}, {"simd_level", simd_level}};
}

// The machine a run is on, recorded with a saved index: a loaded index
// reports the build time only when it was built on the same machine.
inline json host_identity() {
    char name[256] = {};
    if (gethostname(name, sizeof(name) - 1) != 0) name[0] = '\0';
    return {{"name", std::string(name)}, {"cpu_model", cpu_model()}};
}

// The number of a field of /proc/self/status (e.g. "Threads", or "VmHWM" in
// kB); -1 if absent.
inline int64_t proc_status_value(const std::string& field) {
    std::ifstream in("/proc/self/status");
    std::string line;
    const std::string prefix = field + ":";
    while (std::getline(in, line))
        if (line.rfind(prefix, 0) == 0) return std::stoll(line.substr(prefix.size()));
    return -1;
}

// A memory field of /proc/self/status (e.g. "VmHWM"), in bytes; -1 if absent.
inline int64_t proc_status_bytes(const std::string& field) {
    const int64_t kb = proc_status_value(field);
    return kb < 0 ? -1 : kb * 1024;
}

// How far VmRSS (and so VmHWM) can be from the exact RSS, in bytes. The
// kernel does not sum its RSS counters (file, anon, shmem) exactly when it
// reports them: on Linux >= 6.2 each counter is a per-CPU counter, read with
// up to batch = max(32, 2 * CPUs) pages pending on every CPU; before, each
// thread caches about 64 events per counter. The bound grows with the
// machine: about 6 MiB on 16 CPUs, about 100 MiB on 64. It is a scale, not a
// guarantee (an event of the older kernels can count several pages), so
// reset_peak_rss does not rely on it alone.
inline int64_t rss_counter_slack_bytes() {
    const int64_t cpus = std::max<int64_t>(1, sysconf(_SC_NPROCESSORS_CONF));
    const int64_t threads = std::max<int64_t>(1, proc_status_value("Threads"));
    const int64_t page = std::max<int64_t>(4096, sysconf(_SC_PAGESIZE));
    const int64_t pages = 3 * (std::max<int64_t>(32, 2 * cpus) * cpus + 64 * threads);
    return std::max<int64_t>(int64_t{1} << 20, pages * page);
}

// Largest VmRSS this process has read so far through current_rss_bytes(), in
// bytes; -1 before the first read.
inline int64_t& observed_rss_max() {
    static int64_t value = -1;
    return value;
}

// Largest VmHWM seen before the peak was reset for the searches
// (start_search_rss); -1 if it was never reset. Keeps peak_rss_bytes the
// peak of the whole run.
inline int64_t& hwm_before_reset() {
    static int64_t value = -1;
    return value;
}

// Current resident set size of this process (VmRSS), in bytes. Every read
// also raises observed_rss_max().
inline int64_t current_rss_bytes() {
    const int64_t rss = proc_status_bytes("VmRSS");
    observed_rss_max() = std::max(observed_rss_max(), rss);
    return rss;
}

// Peak resident set size of this process, in bytes: the largest of VmHWM, the
// current VmRSS, every VmRSS read before and the VmHWM before a reset. The
// kernel raises VmHWM only at some events (for example an unmap), so memory
// released in other ways (such as madvise) can leave VmHWM below a VmRSS read
// earlier; the maximum keeps peak_rss_bytes >= every RSS the runner reports.
inline int64_t peak_rss_bytes() {
    const int64_t rss = current_rss_bytes();
    return std::max({proc_status_bytes("VmHWM"), rss, observed_rss_max(), hwm_before_reset()});
}

// Reset the kernel's peak RSS (VmHWM) to the current RSS: write "5" to
// /proc/self/clear_refs (Linux >= 4.0; older kernels reject the value, so the
// write fails). Returns false if the file cannot be written or the reset did
// not take (then a later VmHWM is not the peak since this call).
//
// The reset is taken when VmHWM dropped, or when it is within the counter
// slack (rss_counter_slack_bytes) of VmRSS. VmHWM is the larger of the
// recorded peak, which only a reset lowers, and the current (approximate)
// RSS, so a drop means the recorded peak is now below the old VmHWM. Without
// a drop, VmHWM was already about the current RSS, and an untaken reset could
// overstate the peak by at most the slack. Comparing VmHWM with VmRSS alone
// would fail on machines with many CPUs, where the two can differ by tens of
// MiB right after a reset that did take.
inline bool reset_peak_rss() {
    const int64_t hwm_before = proc_status_bytes("VmHWM");
    hwm_before_reset() = std::max(hwm_before_reset(), peak_rss_bytes());
    {
        std::ofstream f("/proc/self/clear_refs");
        if (!f) return false;
        f << "5";
        f.close();
        if (!f) return false;
    }
    const int64_t hwm = proc_status_bytes("VmHWM"), rss = proc_status_bytes("VmRSS");
    if (hwm < 0 || rss < 0) return false;
    const int64_t slack = rss_counter_slack_bytes();
    if (hwm < hwm_before || hwm <= rss + slack) return true;
    std::cerr << "warning: VmHWM did not come down after the reset (before " << hwm_before << ", after " << hwm
              << ", VmRSS " << rss << ", slack " << slack << " bytes)\n";
    return false;
}

inline void write_json(const std::string& path, const json& j) {
    std::ofstream out(path);
    if (!out) throw std::runtime_error(path + ": cannot write");
    out << j.dump(2) << "\n";
    // close() flushes the buffer; a failed flush (a full disk) leaves the
    // file short and sets failbit.
    out.close();
    if (!out) throw std::runtime_error(path + ": write failed");
}

// Reject keys a runner does not accept.
inline void check_keys(const json& obj, const std::set<std::string>& allowed, const std::string& where) {
    if (!obj.is_object()) throw std::runtime_error(where + " must be an object");
    for (const auto& [key, value] : obj.items())
        if (!allowed.count(key)) throw std::runtime_error(where + ": unknown key " + key);
}

// An int parameter in [min, max]. A float or any other type is rejected
// rather than truncated.
inline int64_t int_param(const json& obj, const char* key, const std::string& where, int64_t min, int64_t max) {
    const json& v = obj.at(key);
    // A JSON integer above INT64_MAX is held unsigned; it is out of range.
    if (!v.is_number_integer() || (v.is_number_unsigned() && v.get<uint64_t>() > static_cast<uint64_t>(max)) ||
        v.get<int64_t>() < min || v.get<int64_t>() > max)
        throw std::runtime_error(where + "." + key + " must be an int in [" + std::to_string(min) + ", " +
                                 std::to_string(max) + "]");
    return v.get<int64_t>();
}

// An int parameter >= `min` that fits in int.
inline int int_param(const json& obj, const char* key, const std::string& where, int min) {
    const json& v = obj.at(key);
    if (!v.is_number_integer() || (v.is_number_unsigned() && v.get<uint64_t>() > std::numeric_limits<int>::max()) ||
        v.get<int64_t>() < min || v.get<int64_t>() > std::numeric_limits<int>::max())
        throw std::runtime_error(where + "." + key + " must be an int >= " + std::to_string(min));
    return v.get<int>();
}

inline RunConfig parse_run_config(const json& j) {
    RunConfig c;
    c.raw = j;
    check_keys(j, {"name", "build", "search", "update"}, "run.json");
    c.name = j.at("name").get<std::string>();
    c.build = j.value("build", json::object());
    if (!c.build.is_object()) throw std::runtime_error("run.json: build must be an object");
    // An empty list is accepted here; runner_main rejects it for an
    // problem that has search operations.
    if (!j.contains("search") || !j.at("search").is_array())
        throw std::runtime_error("run.json: search must be a list");
    for (const json& s : j.at("search")) {
        if (!s.is_object()) throw std::runtime_error("run.json: each search set must be an object");
        c.search.push_back(s);
    }
    c.update = j.value("update", json::object());
    if (!c.update.is_object()) throw std::runtime_error("run.json: update must be an object");
    c.execution = c.update.value("execution", std::string("single"));
    if (c.execution != "single" && c.execution != "batch")
        throw std::runtime_error("run.json: update.execution must be single or batch");
    if (c.update.contains("condition_index")) {
        const json& v = c.update.at("condition_index");
        if (!v.is_string()) throw std::runtime_error("run.json: update.condition_index must be a string");
        c.condition_index = parse_condition_index_refresh(v.get<std::string>());
    }
    return c;
}

// Map the dataset files and check them against manifest.dataset.
inline std::unique_ptr<VectorFile> open_dataset(const std::string& path, const DatasetFile& meta, const char* role,
                                                bool populate) {
    auto f = std::make_unique<VectorFile>(path, meta.format, populate);
    if (dtype_name(f->dtype()) != meta.dtype)
        throw std::runtime_error(std::string(role) + ": file dtype " + dtype_name(f->dtype()) + " != " + meta.dtype);
    if (f->count() != meta.count || f->dim() != meta.dim)
        throw std::runtime_error(std::string(role) + ": " + std::to_string(f->count()) + "x" + std::to_string(f->dim()) +
                                 " != " + std::to_string(meta.count) + "x" + std::to_string(meta.dim));
    return f;
}

// The base vectors of `n` IDs as one contiguous float32 array: row i holds the
// vector of ID id_at(i). `id_to_row` maps an ID to its row of the base file
// (null: the row is the ID).
template <typename IdAt>
std::vector<float> vectors_of_ids(const VectorFile& base, const int64_t* id_to_row, size_t n, IdAt id_at) {
    const size_t dim = base.dim();
    std::vector<float> x(n * dim);
    for (size_t i = 0; i < n; ++i) {
        const size_t id = static_cast<size_t>(id_at(i));
        base.row_as_float(id_to_row ? static_cast<size_t>(id_to_row[id]) : id, x.data() + i * dim);
    }
    return x;
}

// The base vectors of IDs [first, first + count), by ID.
inline std::vector<float> vectors_by_id(const VectorFile& base, const int64_t* id_to_row, size_t first, size_t count) {
    return vectors_of_ids(base, id_to_row, count, [first](size_t i) { return first + i; });
}

// ---------------------------------------------------------------------------
// Saved indexes
//
// Next to a saved index, a runner writes index_info.json: its --version
// object, the input_digest of the build operation, the fields of its index key
// and facts of the build. The index key holds everything else the saved index
// depends on: the resolved build parameters and, for some methods, facts of
// the problem (such as the attribute the index is ordered by). The run
// script puts the key into the cache key (--index-key), and loading compares
// it, so a cached index always passes the check.

// The content of index_info.json: the key's fields at the top level, the
// machine that built it (build_host), then `extra` (build, build_time_sec,
// index_size_bytes, ...).
inline json index_info_json(const json& version, const Problem& exp, const json& index_key, const json& extra) {
    json info = {{"runner", version}, {"input_digest", exp.ops()[0].raw.at("input_digest")},
                 {"build_host", host_identity()}};
    for (const auto& [key, value] : index_key.items()) info[key] = value;
    for (const auto& [key, value] : extra.items()) info[key] = value;
    return info;
}

// Check that a saved index file is complete: a regular file of exactly
// `expected_bytes`, the size the runner computes from the index. Some savers
// (upstream ones, faiss's FileIOWriter when it closes the file) do not report
// a failed write; a short file would otherwise be cached as a good index.
inline void check_saved_file(const std::string& path, int64_t expected_bytes) {
    std::error_code ec;
    if (!std::filesystem::is_regular_file(path, ec))
        throw std::runtime_error(path + ": the index was not saved (not a regular file)");
    const auto bytes = std::filesystem::file_size(path, ec);
    if (ec || static_cast<int64_t>(bytes) != expected_bytes)
        throw std::runtime_error(path + ": the index was not saved completely (" +
                                 (ec ? ec.message() : std::to_string(bytes)) + " bytes, expected " +
                                 std::to_string(expected_bytes) + ")");
}

// Check a saved index's index_info.json against this run: the same
// index_version, index_env (the runner's --version object `version`), build
// input and index key. A runner can be given --index-in directly, without the
// run script's cache.
inline void check_index_info(const json& info, const json& version, const Problem& exp, const json& index_key) {
    const auto expect = [](const std::string& key, const json& saved, const json& wanted) {
        if (saved != wanted)
            throw std::runtime_error("the saved index has " + key + " " + saved.dump() + ", expected " + wanted.dump());
    };
    const json& saved_runner = info.at("runner");
    expect("index_version", saved_runner.at("index_version"), version.at("index_version"));
    expect("index_env", saved_runner.contains("index_env") ? saved_runner.at("index_env") : json(),
           version.at("index_env"));
    expect("input_digest", info.at("input_digest"), exp.ops()[0].raw.at("input_digest"));
    for (const auto& [key, value] : index_key.items()) expect(key, info.contains(key) ? info.at(key) : json(), value);
}

// The summary fields of a loaded index: index_source "loaded", build_host
// (from index_info.json) and build_time_sec, the time recorded when the index
// was built. A build time measured on another machine (another host name or
// CPU model, or an index_info.json without build_host) is not comparable with
// this machine's: build_time_sec is then null and build_host_match false, and
// a warning goes to stderr. The index is still used: it is the same index
// (index_version and index_env match), only its build time is unknown here.
inline void report_loaded_build(json& summary, const json& info) {
    const json saved = info.contains("build_host") ? info.at("build_host") : json();
    const bool same = saved == host_identity();
    summary["index_source"] = "loaded";
    summary["build_host"] = saved;
    summary["build_host_match"] = same;
    summary["build_time_sec"] = same ? info.at("build_time_sec") : json();
    if (!same)
        std::cerr << "warning: the index was built on another machine (" << saved.dump()
                  << "); build_time_sec is null\n";
}

// Write the outputs of one update operation: `seconds` holds one time per item (single) or the operation's
// time divided by its item count (batch). `operation_seconds` is the whole
// operation including `extra_seconds`, the work done once at its end.
// `condition_index_seconds` is the untimed rebuild of the shared condition
// evaluator's index right after the operation (ConditionIndex::updated with
// after_update), or null when the rebuild is deferred to the next search or
// the runner does not use the shared evaluator.
inline void write_update_outputs(const std::string& out, const Update& u, const std::string& execution,
                                 const std::vector<double>& seconds, double operation_seconds,
                                 double extra_seconds, const json& stats = json::object(),
                                 const json& condition_index_seconds = nullptr) {
    const std::string dir = out + "/updates/" + u.op_id;
    std::filesystem::create_directories(dir);
    write_npy(dir + "/seconds.npy", seconds.data(), {seconds.size()});
    write_json(dir + "/summary.json", {{"op", u.op},
                                       {"count", u.count},
                                       {"execution", execution},
                                       {"operation_seconds", operation_seconds},
                                       {"extra_seconds", extra_seconds},
                                       {"condition_index_seconds", condition_index_seconds},
                                       {"stats", stats}});
}

// Write the arrays of one search (one checkpoint, one search-parameter set).
inline void write_search_outputs(const std::string& out, const std::string& checkpoint, size_t k, size_t top_k,
                                 const std::vector<int64_t>& ids, const std::vector<double>& latency_ms,
                                 const std::vector<double>* filter_ms, const std::vector<double>* search_ms,
                                 const json* stats = nullptr) {
    std::string dir = out + "/search/" + checkpoint + "/" + std::to_string(k);
    std::filesystem::create_directories(dir);
    size_t q = latency_ms.size();
    write_npy(dir + "/ids.npy", ids.data(), {q, top_k});
    write_npy(dir + "/latency_ms.npy", latency_ms.data(), {q});
    if (filter_ms) write_npy(dir + "/filter_ms.npy", filter_ms->data(), {q});
    if (search_ms) write_npy(dir + "/search_ms.npy", search_ms->data(), {q});
    if (stats) write_json(dir + "/stats.json", *stats);
}

// ---------------------------------------------------------------------------
// Progress
//
// When an operation starts, the runner appends {"op_id", "op", "started_at"}
// (seconds since the Unix epoch) to <out>/progress.jsonl and flushes it, so
// that the run script can tell which operation is running and stop a build or
// an update that takes too long. runner_main() reports the build (which
// includes loading a saved index) before the body runs; the body reports every
// later operation when it starts it. Progress is best effort: a failed write
// does not fail the run.

inline void report_progress(const std::string& out, const std::string& op_id, const std::string& op) {
    const double now =
        std::chrono::duration<double>(std::chrono::system_clock::now().time_since_epoch()).count();
    std::ofstream f(out + "/progress.jsonl", std::ios::app);
    f << json{{"op_id", op_id}, {"op", op}, {"started_at", now}}.dump() << "\n";
    f.flush();
}

inline void report_progress(const RunContext& ctx, const Operation& op) {
    report_progress(ctx.args.out, op.op_id, op.op);
}

inline Args parse_args(int argc, char** argv, Mode& mode) {
    Args a;
    mode = Mode::kRun;
    for (int i = 1; i < argc; ++i) {
        std::string k = argv[i];
        if (k == "--version" || k == "--index-key") {
            if (mode != Mode::kRun) throw std::runtime_error("--version and --index-key are exclusive");
            mode = k == "--version" ? Mode::kVersion : Mode::kIndexKey;
            continue;
        }
        if (i + 1 >= argc) throw std::runtime_error("missing value for " + k);
        std::string v = argv[++i];
        if (k == "--problem") a.problem = v;
        else if (k == "--base") a.base = v;
        else if (k == "--query") a.query = v;
        else if (k == "--config") a.config = v;
        else if (k == "--out") a.out = v;
        else if (k == "--index-in") a.index_in = v;
        else if (k == "--index-out") a.index_out = v;
        else throw std::runtime_error("unknown argument " + k);
    }
    if (mode == Mode::kIndexKey && (a.problem.empty() || a.config.empty()))
        throw std::runtime_error("--index-key requires --problem --config");
    if (mode == Mode::kRun &&
        (a.problem.empty() || a.base.empty() || a.query.empty() || a.config.empty() || a.out.empty()))
        throw std::runtime_error("required: --problem --base --query --config --out");
    if (!a.index_in.empty() && !a.index_out.empty()) throw std::runtime_error("--index-in and --index-out are exclusive");
    return a;
}

// Read run.json and the problem into `ctx`, and check what every runner
// checks before its body runs. A metric the format does not define fails (when
// the problem is read); one this runner does not declare in
// capabilities.metrics is unsupported.
inline void load_run(RunContext& ctx, const json& version) {
    ctx.config = parse_run_config(read_json_file(ctx.args.config));
    ctx.problem = std::make_unique<Problem>(ctx.args.problem);
    const std::string& metric = ctx.problem->metric_name();
    const json& metrics = version.at("capabilities").at("metrics");
    if (std::find(metrics.begin(), metrics.end(), metric) == metrics.end())
        throw Unsupported("metric " + metric + " is not supported by this runner");
    for (const Operation& op : ctx.problem->ops())
        if (op.op == "search" && ctx.config.search.empty())
            throw std::runtime_error("run.json: search must be a non-empty list for a problem with searches");
}

// --index-key: print the index key of this problem and run.json as
// {"status": "ok", "index_key": {...}}, or {"status": "unsupported" |
// "failed", "error": ...} when the run would end so (exit code 0, 0 and 1).
// Reads no dataset file.
inline int print_index_key(RunContext& ctx, const json& version, const std::function<json(RunContext&)>& index_key) {
    json out;
    int code = 0;
    try {
        if (!index_key) throw std::runtime_error("this runner cannot save indexes");
        load_run(ctx, version);
        out = {{"status", "ok"}, {"index_key", index_key(ctx)}};
    } catch (const Unsupported& e) {
        out = {{"status", "unsupported"}, {"error", e.what()}};
    } catch (const std::exception& e) {
        out = {{"status", "failed"}, {"error", e.what()}};
        code = 1;
    }
    std::cout << out.dump() << "\n";
    return code;
}

// Memory around the searches. A
// runner calls this once, after the build or load, when every buffer only the
// build needed is released, right before the first operation after `build`:
// - post_build_rss_bytes: the current RSS (VmRSS), for every problem;
// - for a static problem, the peak RSS is reset here (reset_peak_rss), and
//   runner_main records the peak from here to the end of the last search as
//   search_rss_bytes. If the reset is not possible (no writable
//   /proc/self/clear_refs), search_rss_bytes stays null rather than holding
//   the peak of the whole run. A dynamic problem does not measure it.
inline void start_search_rss(RunContext& ctx) {
    ctx.summary["post_build_rss_bytes"] = current_rss_bytes();
    if (!ctx.problem->is_static()) return;
    ctx.search_rss_started = reset_peak_rss();
    if (!ctx.search_rss_started)
        std::cerr << "warning: cannot reset the peak RSS (/proc/self/clear_refs); search_rss_bytes is null\n";
}

// Run a runner: handle --version and --index-key, set up the context, call
// `body`, and write summary.json whatever happens. Returns the process exit
// code. `index_key` computes the index key of a runner that saves indexes.
inline int runner_main(int argc, char** argv, const json& version, const std::function<void(RunContext&)>& body,
                       const std::function<json(RunContext&)>& index_key = nullptr) {
    RunContext ctx;
    Mode mode = Mode::kRun;
    try {
        ctx.args = parse_args(argc, argv, mode);
    } catch (const std::exception& e) {
        std::cerr << "error: " << e.what() << "\n";
        return 2;
    }
    if (mode == Mode::kVersion) {
        std::cout << version.dump() << "\n";
        return 0;
    }
    if (mode == Mode::kIndexKey) return print_index_key(ctx, version, index_key);
    namespace fs = std::filesystem;
    const std::string& out = ctx.args.out;
    if (fs::exists(out) && !fs::is_empty(out)) {
        std::cerr << "error: output directory " << out << " is not empty\n";
        return 2;
    }
    fs::create_directories(out);

    json& s = ctx.summary;
    s["status"] = "failed";
    s["error"] = nullptr;
    s["runner"] = version;
    s["config"] = nullptr;
    s["manifest_sha256"] = nullptr;
    s["index_source"] = nullptr;
    s["build_time_sec"] = nullptr;
    s["build_peak_rss_bytes"] = nullptr;
    // The machine the index was built on, and whether it is this one
    // (report_loaded_build); set below for an index built by this run.
    s["build_host"] = nullptr;
    s["build_host_match"] = nullptr;
    s["load_time_sec"] = nullptr;
    s["index_size_bytes"] = nullptr;
    s["post_build_rss_bytes"] = nullptr;
    s["search_rss_bytes"] = nullptr;
    s["vector_mode"] = nullptr;
    // Runners that evaluate conditions with the shared evaluator (condition.h)
    // fill these; the others leave them null.
    s["condition_index_build_sec"] = nullptr;
    s["condition_index_update_sec"] = nullptr;
    s["condition_index_bytes"] = nullptr;
    // Runners that evaluate conditions during the search (inline_filter.h)
    // fill this; the others leave it null.
    s["attribute_store_bytes"] = nullptr;
    // Structures the benchmark adds to a method for its conditions, kept for
    // the searches (see the contract above); every runner fills it.
    s["aux_size_bytes"] = nullptr;
    ctx.environment["cpu_model"] = cpu_model();
    ctx.environment["available_cpus"] = available_cpus();
    ctx.environment["build_threads"] = nullptr;
    int code = 1;
    try {
        // The manifest digest comes first, so that a run failing on its
        // configuration is still tied to its problem.
        s["manifest_sha256"] = sha256_file(ctx.args.problem + "/manifest.json");
        s["config"] = read_json_file(ctx.args.config);
        report_progress(out, "build", "build");
        load_run(ctx, version);
        body(ctx);
        // The peak since start_search_rss: VmHWM, or VmRSS (now or at the
        // start) if the kernel's approximate RSS counters
        // (rss_counter_slack_bytes) left it above VmHWM.
        if (ctx.search_rss_started)
            s["search_rss_bytes"] = std::max({proc_status_bytes("VmHWM"), current_rss_bytes(),
                                              s["post_build_rss_bytes"].get<int64_t>()});
        s["status"] = "ok";
        code = 0;
    } catch (const Unsupported& e) {
        s["status"] = "unsupported";
        s["error"] = e.what();
        code = 0;
    } catch (const std::exception& e) {
        s["status"] = "failed";
        s["error"] = e.what();
        std::cerr << "error: " << e.what() << "\n";
    }
    if (s["index_source"] == "built") {
        s["build_host"] = host_identity();
        s["build_host_match"] = true;
    }
    s["peak_rss_bytes"] = peak_rss_bytes();
    s["environment"] = ctx.environment;
    try {
        write_json(out + "/summary.json", s);
    } catch (const std::exception& e) {
        std::cerr << "error: " << e.what() << "\n";
        return 1;
    }
    return code;
}

}  // namespace bfct_bench
