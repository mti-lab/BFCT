// bfct: the BFCT runner.
//
// It builds one faiss::IndexBFCT over the problem's attributes (or loads a
// saved one), then answers every search operation one query at a time on one
// thread. BFCT evaluates the condition itself while it walks the tree: each
// query's condition is compiled into BFCT's predicate (bins, pruning bitmaps,
// summaries) inside the query's timed region, so there is no separate filter
// time.
//
// Updates (insert, delete, update_attr) go to BFCT's own update functions, one
// call per item (single) or one call per operation (batch), on one thread
// (build_threads sets the build only). BFCT maintains its attribute
// structures itself, so their upkeep is part of the update time.
//
// With build.experimental.rotation the index is a faiss::IndexBFCTPreTransform: a random
// rotation (a faiss VectorTransform) in front of BFCT, which rotates every
// vector of the build, the inserts and the queries (inside their timed regions)
// before BFCT sees it.
#include <omp.h>

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <filesystem>
#include <limits>
#include <map>
#include <memory>
#include <set>
#include <sstream>
#include <string>
#include <utility>
#include <vector>

#include <faiss/IndexBFCTPreTransform.h>
#include <faiss/impl/io.h>
#include <faiss/index_io.h>

#include "bfct_bench/faiss_metric.h"
#include "bfct_bench/runner.h"
#include "bfct_predicates.h"

// OpenBLAS keeps its own thread pool for the k-means sgemm, outside OpenMP.
// Declared weak so the runner also links against another BLAS.
extern "C" void openblas_set_num_threads(int) __attribute__((weak));

using namespace bfct_bench;
using bfct_runner::PredicateBatch;

namespace {

constexpr const char* kName = "bfct";
constexpr const char* kVersion = "0.2.0";
// The index file and the facts the runner records next to it (Index cache).
constexpr const char* kIndexFile = "index.bfct";
constexpr const char* kIndexInfoFile = "index_info.json";
// The rotation of build.experimental.rotation (faiss::write_VectorTransform), next to the index.
constexpr const char* kRotationFile = "rotation.faissvt";
// Defaults of the runner's parameters that BFCT does not have: the build
// threads and the seed of build.experimental.rotation.
constexpr int kDefaultBuildThreads = 0;  // 0: the available CPU count
constexpr uint32_t kDefaultRotationSeed = 12345;
// BFCT's predicate builder accepts at most this many DNF terms.
constexpr int kMaxTerms = faiss::BFCTDNFBuilder::kDefaultMaxTerms;

// Per-query counters of faiss::BFCTSearchStats, summed in stats.json.
const char* const kStatsNames[] = {
    "visited_nodes",           "visited_leaf_nodes",     "centroid_dists_count",         "data_dists_count",
    "pruned_nodes",            "beam_visited_nodes",     "beam_visited_leaf_nodes",      "backtrack_visited_nodes",
    "backtrack_visited_leaf_nodes", "early_terminated",  "termination_phase",            "summary_fallbacks",
};
constexpr size_t kStatsCount = sizeof(kStatsNames) / sizeof(kStatsNames[0]);

json build_info() {
    return {
        {"compiler", BFCT_RUNNER_CXX_COMPILER},
        {"cxx_flags", BFCT_RUNNER_CXX_FLAGS},
        {"build_type", BFCT_RUNNER_BUILD_TYPE},
        // The predefined macros of the flags (part of index_version).
        {"target_hash", BFCT_RUNNER_TARGET_HASH},
        {"faiss_opt_level", BFCT_RUNNER_FAISS_OPT_LEVEL},
        {"blas", BFCT_RUNNER_BLAS},
        // A build that times the search phases inflates the latency.
        {"profile_phases", faiss::bfct_phase_profiling_enabled()},
        // The thresholds of BFCT's node tests (faiss/impl/bfct/Thresholds.h).
        {"node_test_thresholds",
         {
             {"summary_min_total_words", faiss::BFCTAttributeSchema::kSummaryMinTotalWords},
             {"summary_min_span_words", faiss::BFCTAttributeSchema::kSummaryMinSpanWords},
             {"summary_min_full_buckets", faiss::BFCTAttributeSchema::kSummaryMinFullBuckets},
             {"summary_full_exempt_span_words", faiss::BFCTAttributeSchema::kSummaryFullExemptSpanWords},
             {"leaf_rows_min_total_words", faiss::BFCTAttributeSchema::kNoLeafBitmapMinTotalWords},
             {"leaf_coarse_words", faiss::BFCTAttributeSchema::kLeafCoarseWords},
         }},
        // The tree of the inner product this build was compiled with (the
        // BFCT_IP_TREE CMake variable): "capped" is BFCT's tree. Another one
        // changes the indexes and the results of ip.
        {"ip_tree",
         faiss::detail::kBFCTIPTree == faiss::detail::kBFCTIPTreeSpherical ? "spherical"
                 : faiss::detail::kBFCTIPTree == faiss::detail::kBFCTIPTreeL2 ? "l2"
                                                                              : "capped"},
    };
}

// The defaults of the build and search keys, in the layout of run.json, as
// BFCT's BFCTBuildParams, BFCTSearchParams and attribute constants hold them
// (the runner keeps none of its own). The rotation, its seed and the threads
// are the runner's. A value BFCT resolves per index or query is named by its
// rule: "auto", or "2 * top_k" for rerank_k.
// A float parameter as the decimal it was written as (0.01, not 0.0099999998).
double decimal(float v) {
    std::ostringstream os;
    os << v;
    return std::stod(os.str());
}

json bfct_defaults() {
    const faiss::BFCTBuildParams b{};
    const faiss::BFCTSearchParams s{};
    const auto codec = [](faiss::BFCTLeafCodec c) { return c == faiss::BFCTLeafCodec::SQ8 ? "sq8" : "none"; };
    const auto algo = [](faiss::BFCTKmeansAlgo a) { return a == faiss::BFCTKmeansAlgo::Emeans ? "emeans" : "lloyd"; };
    const auto binning = [](faiss::BFCTBinning v) { return v == faiss::BFCTBinning::Quantile ? "quantile" : "uniform"; };
    const auto reject = [](faiss::BFCTPartialReject v) -> json {
        if (v == faiss::BFCTPartialReject::Auto) return "auto";
        return v == faiss::BFCTPartialReject::On;
    };
    const auto partial_dims = [](int d1) -> json { return d1 == faiss::kBFCTPartialDimsAuto ? json("auto") : json(d1); };
    return {
        {"build",
         {{"K", b.K},
          {"max_leaf_size", b.max_leaf_size},
          {"leaf_codec", codec(b.leaf_codec)},
          {"kmeans_algo", algo(b.kmeans.algo)},
          // 0 is the algorithm's default: kBFCTDefaultEmeansEpochs or kBFCTDefaultLloydIters.
          {"kmeans_niter", b.kmeans.niter > 0 ? json(b.kmeans.niter) : json("auto")},
          {"attribute_defaults",
           {{"bins", faiss::kBFCTDefaultNumericBins}, {"binning", binning(faiss::kBFCTDefaultNumericBinning)}}},
          {"build_threads", kDefaultBuildThreads},
          {"experimental",
           {{"rotation", "auto"},
            {"rotation_seed", kDefaultRotationSeed},
            {"partial_dims", partial_dims(b.experimental.partial_dims)},
            {"split_factor", decimal(b.experimental.split_factor)},
            {"ip_sigma_sample_ratio", decimal(b.experimental.ip_sigma_sample_ratio)}}}}},
        {"search",
         {{"beam_width", s.beam_width},
          // No default: a config must set it (with the patience rule).
          {"patience", nullptr},
          // auto: bfct_default_stop_gamma of the metric (1.75 for l2, none for ip).
          {"stop_gamma", s.stop_gamma ? json(decimal(*s.stop_gamma)) : json("auto")},
          {"patience_row_ref", decimal(s.patience_row_ref)},
          {"rerank_k", "2 * top_k"},
          {"ip_score_coef", decimal(s.ip_score_coef)},
          {"experimental",
           {{"stopping", s.experimental.stopping == faiss::BFCTStopping::EfSearch ? "ef_search" : "patience"},
            {"ef_search", "max(top_k, 64)"},
            {"patience_row_exp", decimal(s.experimental.patience_row_exp)},
            {"exact_leaf_scan", s.experimental.exact_leaf_scan},
            {"partial_reject", reject(s.experimental.partial_reject)},
            {"partial_z", s.experimental.partial_z ? json(decimal(*s.experimental.partial_z)) : json("auto")}}}}},
    };
}

json version_info() {
    return {
        {"name", kName},
        {"version", kVersion},
        {"index_version", BFCT_RUNNER_INDEX_VERSION},
        {"capabilities",
         {{"operations", {"build", "search", "insert", "delete", "update_attr"}},
          {"predicate_kinds", {"range", "label", "label_any"}},
          {"expression", "any expression whose DNF has at most " + std::to_string(kMaxTerms) + " terms"},
          {"metrics", {"l2", "ip"}},
          {"native_dtypes", {"float32"}},
          {"save_index", true}}},
        {"build", build_info()},
        // BFCT's defaults of the keys a config may leave out (bfct_defaults()).
        {"defaults", bfct_defaults()},
        // What the run picks (runner.h): the BLAS library and the SIMD level
        // of faiss's dynamic dispatch. Part of the index cache key.
        {"index_env", index_env(faiss::bfct_get_simd_level())},
    };
}

// ---------------------------------------------------------------------------
// Parameters

// BFCT's defaults: the runner takes those of BFCTBuildParams and
// BFCTSearchParams instead of keeping its own (--version reports them).
const faiss::BFCTBuildParams kBfctBuildDefaults{};

struct BuildParams {
    int K = kBfctBuildDefaults.K;
    int max_leaf_size = kBfctBuildDefaults.max_leaf_size;
    faiss::BFCTLeafCodec leaf_codec = kBfctBuildDefaults.leaf_codec;
    // The iterations of Lloyd or the epochs of e-means, resolved: an absent
    // key is the algorithm's default (BFCTKmeansParams::resolved_niter).
    int kmeans_niter = kBfctBuildDefaults.kmeans.resolved_niter();
    faiss::BFCTKmeansAlgo kmeans_algo = kBfctBuildDefaults.kmeans.algo;
    // Written only when set: the index key holds split_factor only then.
    bool has_split_factor = false;
    float split_factor = kBfctBuildDefaults.experimental.split_factor;
    faiss::MetricType metric = faiss::METRIC_L2;
    // Inner product only: the share of the rows sampled for the node score.
    float ip_sigma_sample_ratio = kBfctBuildDefaults.experimental.ip_sigma_sample_ratio;
    std::map<std::string, int> attribute_bins;  // numeric attributes
    int default_bins = faiss::kBFCTDefaultNumericBins;
    // How the bin edges of a numeric attribute are made: equal width over
    // [min, max] (Uniform) or equal frequency over the built values (Quantile).
    std::map<std::string, faiss::BFCTBinning> attribute_binning;
    faiss::BFCTBinning default_binning = faiss::kBFCTDefaultNumericBinning;
    // Label bins of a label attribute (0 or absent: one bit per label), and the
    // query-label prior of the DP that maps its labels to the bins.
    std::map<std::string, int> label_bins;
    std::map<std::string, faiss::BFCTLabelPrior> label_prior;  // absent: Uniform
    // How the leaves hold a label attribute's labels (absent: Auto, bit
    // columns up to BFCTAttributeSchema::kLabelBitmapMaxCategories labels).
    std::map<std::string, faiss::BFCTLabelStorage> label_storage;
    int threads = kDefaultBuildThreads;  // resolved: 0 became the available CPU count
    // The random rotation in front of BFCT, resolved ("auto" became one of
    // the two): "none", "hadamard" (zero-padded to a power of 2) or "dense".
    std::string rotation = "none";
    uint32_t rotation_seed = kDefaultRotationSeed;
    int index_dim = 0;     // BFCT's dimension: the vectors' or the padded one
    int partial_dims = 0;  // sq8 only, resolved: BFCTBuildExperimentalParams::partial_dims (0: none)

    // BFCT's parameters of the index (the rotation stays the runner's).
    faiss::BFCTBuildParams bfct() const {
        faiss::BFCTBuildParams p;
        p.K = K;
        p.max_leaf_size = max_leaf_size;
        p.leaf_codec = leaf_codec;
        p.kmeans = {kmeans_algo, kmeans_niter};
        p.experimental.split_factor = split_factor;
        p.experimental.ip_sigma_sample_ratio = ip_sigma_sample_ratio;
        p.experimental.partial_dims = partial_dims;
        return p;
    }
};

faiss::BFCTRotation rotation_kind(const std::string& rotation) {
    return rotation == "hadamard" ? faiss::BFCTRotation::Hadamard : faiss::BFCTRotation::Dense;
}

int positive_int(const json& obj, const char* key, const std::string& where) { return int_param(obj, key, where, 1); }

// Whether a value is the string "auto", which leaves a key to BFCT's rule as if it were absent.
bool is_auto(const json& v) { return v.is_string() && v.get<std::string>() == "auto"; }

bool bool_param(const json& obj, const char* key, const std::string& where) {
    if (!obj.at(key).is_boolean()) throw std::runtime_error(where + "." + key + " must be true or false");
    return obj.at(key).get<bool>();
}

faiss::BFCTBinning parse_binning(const json& value, const std::string& where) {
    if (!value.is_string() || (value.get<std::string>() != "uniform" && value.get<std::string>() != "quantile"))
        throw std::runtime_error(where + " must be uniform or quantile");
    return value.get<std::string>() == "quantile" ? faiss::BFCTBinning::Quantile : faiss::BFCTBinning::Uniform;
}

// The attribute of the problem called `name`, or nullptr.
const Attribute* find_attribute(const Problem& exp, const std::string& name) {
    auto it = std::find_if(exp.attributes().begin(), exp.attributes().end(),
                           [&](const Attribute& a) { return a.name == name; });
    return it == exp.attributes().end() ? nullptr : &*it;
}

// `experimental` of a section: an object (absent: empty) with only `allowed` keys.
json experimental_of(const json& section, const std::set<std::string>& allowed, const std::string& where) {
    json x = section.contains("experimental") ? section.at("experimental") : json::object();
    check_keys(x, allowed, where + ".experimental");
    return x;
}

// build.attribute_defaults and build.attributes: the bins of every attribute.
// A numeric attribute takes bins and binning (those it does not name come from
// attribute_defaults), a label attribute bins (label bins), label_storage and
// label_prior. label_prior needs label bins fewer than the labels: otherwise
// the attribute has one bit per label and the prior has no effect.
void parse_attributes(const json& b, const Problem& exp, BuildParams& p) {
    if (b.contains("attribute_defaults")) {
        const json& d = b.at("attribute_defaults");
        check_keys(d, {"bins", "binning"}, "build.attribute_defaults");
        if (d.contains("bins")) p.default_bins = positive_int(d, "bins", "build.attribute_defaults");
        if (d.contains("binning")) p.default_binning = parse_binning(d.at("binning"), "build.attribute_defaults.binning");
    }
    if (!b.contains("attributes")) return;
    const json& attrs = b.at("attributes");
    if (!attrs.is_object()) throw std::runtime_error("build.attributes must map attribute names to their settings");
    for (const auto& [name, settings] : attrs.items()) {
        const Attribute* a = find_attribute(exp, name);
        const std::string where = "build.attributes." + name;
        if (a == nullptr) throw std::runtime_error(where + ": " + name + " is not an attribute");
        if (a->kind == AttributeKind::kNumeric) {
            check_keys(settings, {"bins", "binning"}, where);
            if (settings.contains("bins")) p.attribute_bins[name] = positive_int(settings, "bins", where);
            if (settings.contains("binning")) p.attribute_binning[name] = parse_binning(settings.at("binning"), where + ".binning");
            continue;
        }
        check_keys(settings, {"bins", "label_storage", "label_prior"}, where);
        // A label attribute's bins are label bins: several labels share a bit.
        if (settings.contains("bins")) p.label_bins[name] = positive_int(settings, "bins", where);
        if (settings.contains("label_storage")) {
            const json& value = settings.at("label_storage");
            const std::string v = value.is_string() ? value.get<std::string>() : std::string();
            if (v != "auto" && v != "bitmap" && v != "lists")
                throw std::runtime_error(where + ".label_storage must be auto, bitmap or lists");
            p.label_storage[name] = v == "bitmap" ? faiss::BFCTLabelStorage::Bitmap
                    : v == "lists"                ? faiss::BFCTLabelStorage::Lists
                                                  : faiss::BFCTLabelStorage::Auto;
        }
        if (settings.contains("label_prior")) {
            const json& prior = settings.at("label_prior");
            if (!prior.is_string() || (prior.get<std::string>() != "uniform" && prior.get<std::string>() != "frequency"))
                throw std::runtime_error(where + ".label_prior must be uniform or frequency");
            auto bt = p.label_bins.find(name);
            if (bt == p.label_bins.end() || bt->second >= static_cast<int>(a->cardinality))
                throw std::runtime_error(where + ".label_prior needs bins below the cardinality (" +
                                         std::to_string(a->cardinality) + "): without them it has no effect");
            p.label_prior[name] = prior.get<std::string>() == "frequency" ? faiss::BFCTLabelPrior::Frequency
                                                                         : faiss::BFCTLabelPrior::Uniform;
        }
    }
}

BuildParams parse_build(const json& b, const Problem& exp) {
    check_keys(b, {"K", "max_leaf_size", "leaf_codec", "kmeans_niter", "kmeans_algo", "attribute_defaults",
                   "attributes", "build_threads", "experimental"},
               "build");
    const json x = experimental_of(b, {"rotation", "rotation_seed", "partial_dims", "split_factor",
                                       "ip_sigma_sample_ratio"}, "build");
    BuildParams p;
    p.metric = to_faiss_metric(exp.metric());
    if (x.contains("ip_sigma_sample_ratio")) {
        if (p.metric != faiss::METRIC_INNER_PRODUCT)
            throw std::runtime_error("build.experimental.ip_sigma_sample_ratio needs the metric ip");
        p.ip_sigma_sample_ratio = x.at("ip_sigma_sample_ratio").get<float>();
        if (!(p.ip_sigma_sample_ratio > 0.0f && p.ip_sigma_sample_ratio <= 1.0f))
            throw std::runtime_error("build.experimental.ip_sigma_sample_ratio must lie in (0, 1]");
    }
    // BFCT needs K >= 2 (K = 1 would put every row into one leaf).
    if (b.contains("K")) p.K = int_param(b, "K", "build", 2);
    if (b.contains("max_leaf_size")) p.max_leaf_size = positive_int(b, "max_leaf_size", "build");
    if (b.contains("kmeans_algo")) {
        const json& v = b.at("kmeans_algo");
        const std::string algo = v.is_string() ? v.get<std::string>() : std::string();
        if (algo != "lloyd" && algo != "emeans") throw std::runtime_error("build.kmeans_algo must be lloyd or emeans");
        p.kmeans_algo = algo == "emeans" ? faiss::BFCTKmeansAlgo::Emeans : faiss::BFCTKmeansAlgo::Lloyd;
    }
    // An int >= 1 or "auto" (absent: auto, the algorithm's default: 10 epochs
    // of e-means, 30 iterations of Lloyd), resolved here so that the index key
    // holds the number.
    faiss::BFCTKmeansParams kmeans{p.kmeans_algo, 0};
    if (b.contains("kmeans_niter") && !is_auto(b.at("kmeans_niter")))
        kmeans.niter = positive_int(b, "kmeans_niter", "build");
    p.kmeans_niter = kmeans.resolved_niter();
    if (b.contains("leaf_codec")) {
        const std::string codec = b.at("leaf_codec").get<std::string>();
        if (codec != "none" && codec != "sq8") throw std::runtime_error("build.leaf_codec must be none or sq8");
        p.leaf_codec = codec == "sq8" ? faiss::BFCTLeafCodec::SQ8 : faiss::BFCTLeafCodec::None;
    }
    if (x.contains("split_factor")) {
        p.has_split_factor = true;
        p.split_factor = x.at("split_factor").get<float>();
        // BFCT's set_split_factor's range, checked here so that --index-in
        // fails before it loads the index.
        if (!(std::isfinite(p.split_factor) && p.split_factor >= 1.0f))
            throw std::runtime_error("build.experimental.split_factor must be a finite value >= 1");
    }
    parse_attributes(b, exp, p);
    const int threads = b.contains("build_threads") ? int_param(b, "build_threads", "build", 0) : kDefaultBuildThreads;
    p.threads = threads == 0 ? available_cpus() : threads;
    const int dim = static_cast<int>(exp.base().dim);
    // partial_dims: an int (0: none) or "auto". "auto" is BFCT's own rule
    // (faiss/impl/bfct/PartialRejection.h): the partial norms (and so the
    // rejection and the rotation, whose "auto" follows them) only for SQ8 and
    // an index dimension of at least kBFCTAutoPartialMinDim, with a quarter of
    // it, rounded down to a multiple of 16. Both are
    // decided on BFCT's dimension, after the rotation and its padding: the
    // rejection pays by the length of the scored vectors. Resolved here, so
    // the index key holds the number.
    // Absent: auto (BFCTBuildExperimentalParams's default).
    bool auto_partial = kBfctBuildDefaults.experimental.partial_dims == faiss::kBFCTPartialDimsAuto;
    if (x.contains("partial_dims")) {
        auto_partial = false;
        if (x["partial_dims"].is_string()) {
            if (x["partial_dims"].get<std::string>() != "auto")
                throw std::runtime_error("build.experimental.partial_dims must be an int >= 0 or auto");
            auto_partial = true;
        } else {
            p.partial_dims = int_param(x, "partial_dims", "build.experimental", 0);
        }
    }
    // rotation "auto": none without partial norms (the rotation serves only
    // the rejection), else BFCT's BFCTRotation::Auto: hadamard when the
    // dimension is a power of 2 and dense otherwise (zero-padding to a power
    // of 2 costs more than it saves).
    p.rotation = x.value("rotation", std::string("auto"));
    if (p.rotation != "none" && p.rotation != "hadamard" && p.rotation != "dense" && p.rotation != "auto")
        throw std::runtime_error("build.experimental.rotation must be none, hadamard, dense or auto");
    const bool auto_rotation = p.rotation == "auto";
    // The rotation that is drawn if any: "auto" is resolved as if the index
    // kept partial norms, so that the decision below sees its padding (as
    // IndexBFCTPreTransform::auto_partial_plan does).
    std::string rotation = p.rotation;
    if (auto_rotation)
        rotation = faiss::IndexBFCTPreTransform::resolve_rotation(faiss::BFCTRotation::Auto, dim) ==
                                   faiss::BFCTRotation::Hadamard
                           ? "hadamard"
                           : "dense";
    // BFCT's dimension with that rotation.
    const int rotated_dim =
            rotation == "hadamard" ? faiss::IndexBFCTPreTransform::rotated_dim(faiss::BFCTRotation::Hadamard, dim)
                                   : dim;
    const bool with_partial = auto_partial ? faiss::bfct_auto_partial(rotated_dim, p.leaf_codec) : p.partial_dims > 0;
    if (auto_rotation && !with_partial) rotation = "none";
    p.rotation = rotation;
    if (x.contains("rotation_seed")) {
        // A seed with rotation auto that resolved to none is unused (and not
        // in the index key): said on stderr, since a sweep over seeds would
        // measure one index again.
        if (p.rotation == "none" && !auto_rotation)
            throw std::runtime_error("build.experimental.rotation_seed needs a rotation");
        // Checked first, so that an invalid seed fails without the warning.
        p.rotation_seed = static_cast<uint32_t>(int_param(x, "rotation_seed", "build.experimental", 0));
        if (p.rotation == "none")
            std::cerr << "warning: build.experimental.rotation_seed is unused: rotation auto resolved to none"
                      << std::endl;
    }
    p.index_dim = p.rotation == "none" ? dim : rotated_dim;
    // On BFCT's dimension, as IndexBFCT::set_partial_dims(kBFCTPartialDimsAuto)
    // would: a Hadamard rotation that pads 200 dimensions to 256 keeps 64.
    if (auto_partial) p.partial_dims = faiss::bfct_auto_partial_dims(p.index_dim, p.leaf_codec);
    if (p.partial_dims > 0 && p.leaf_codec != faiss::BFCTLeafCodec::SQ8)
        throw std::runtime_error("build.experimental.partial_dims needs leaf_codec sq8");
    if (p.partial_dims >= p.index_dim)
        throw std::runtime_error("build.experimental.partial_dims must be below the index dimension " +
                                 std::to_string(p.index_dim));
    return p;
}

struct SearchParams {
    faiss::BFCTSearchParams params;
    bool partial = false;  // whether the search rejects (faiss::bfct_partial_reject_applies)
    json resolved;         // the values the search runs with (summary.json's resolved_params)
};

SearchParams parse_search(const json& s, int top_k, const BuildParams& build) {
    check_keys(s, {"beam_width", "patience", "stop_gamma", "rerank_k", "ip_score_coef", "patience_row_ref",
                   "experimental"},
               "search");
    const json x = experimental_of(
            s, {"stopping", "ef_search", "patience_row_exp", "exact_leaf_scan", "partial_reject", "partial_z"},
            "search");
    SearchParams out;
    faiss::BFCTSearchParams& p = out.params;
    const bool ip = build.metric == faiss::METRIC_INNER_PRODUCT;
    // A key whose setting has no effect on this search fails: a sweep over it
    // would measure the same search again.
    const auto unused = [](const std::string& key, const std::string& why) {
        throw std::runtime_error("search." + key + " has no effect " + why);
    };
    // The exact leaf scan replaces the SQ8 one; without SQ8 either value is moot.
    if (x.contains("exact_leaf_scan")) {
        if (build.leaf_codec != faiss::BFCTLeafCodec::SQ8) unused("experimental.exact_leaf_scan", "without leaf_codec sq8");
        p.experimental.exact_leaf_scan = bool_param(x, "exact_leaf_scan", "search.experimental");
    }
    const bool sq8_scan = build.leaf_codec == faiss::BFCTLeafCodec::SQ8 && !p.experimental.exact_leaf_scan;
    if (s.contains("beam_width")) p.beam_width = positive_int(s, "beam_width", "search");
    // The stopping rule: patience (BFCT's) or ef_search (the original rule,
    // with a queue of experimental.ef_search entries, absent: max(top_k, 64)).
    if (x.contains("stopping")) {
        const json& v = x.at("stopping");
        const std::string rule = v.is_string() ? v.get<std::string>() : std::string();
        if (rule != "patience" && rule != "ef_search")
            throw std::runtime_error("search.experimental.stopping must be patience or ef_search");
        p.experimental.stopping = rule == "ef_search" ? faiss::BFCTStopping::EfSearch : faiss::BFCTStopping::Patience;
    }
    const bool patience = p.experimental.stopping == faiss::BFCTStopping::Patience;
    if (patience) {
        // No default: the patience sets the recall, so every config chooses it.
        if (!s.contains("patience")) throw std::runtime_error("search.patience is required (an int >= 1)");
        p.patience = positive_int(s, "patience", "search");
        if (x.contains("ef_search")) unused("experimental.ef_search", "with the patience rule");
    } else {
        for (const char* key : {"patience", "stop_gamma", "patience_row_ref"})
            if (s.contains(key)) unused(key, "with experimental.stopping ef_search");
        if (x.contains("patience_row_exp")) unused("experimental.patience_row_exp", "with experimental.stopping ef_search");
        if (x.contains("ef_search")) p.experimental.ef_search = positive_int(x, "ef_search", "search.experimental");
    }
    // A number >= 0 (0: no cap) or "auto" (absent: auto, BFCT's cap of the
    // metric: 1.75 for l2; ip has none).
    if (s.contains("stop_gamma")) {
        const json& v = s.at("stop_gamma");
        if (v.is_string()) {
            if (v.get<std::string>() != "auto") throw std::runtime_error("search.stop_gamma must be a number >= 0 or auto");
        } else {
            if (!v.is_number()) throw std::runtime_error("search.stop_gamma must be a number >= 0 or auto");
            const float g = v.get<float>();
            if (!(g >= 0.0f) || !std::isfinite(g)) throw std::runtime_error("search.stop_gamma must be finite and >= 0");
            if (ip) throw std::runtime_error("search.stop_gamma is not available with the metric ip");
            p.stop_gamma = g;
        }
    }
    if (s.contains("ip_score_coef")) {
        if (!ip) throw std::runtime_error("search.ip_score_coef needs the metric ip (it has no effect with l2)");
        p.ip_score_coef = s.at("ip_score_coef").get<float>();
        if (!(p.ip_score_coef >= 0.0f) || !std::isfinite(p.ip_score_coef))
            throw std::runtime_error("search.ip_score_coef must be finite and >= 0");
    }
    // Stale-leaf weight of the patience rule: a leaf with m distances counts
    // max(1, (m / patience_row_ref)^patience_row_exp); patience_row_ref 0 is off.
    if (s.contains("patience_row_ref")) p.patience_row_ref = s.at("patience_row_ref").get<float>();
    if (x.contains("patience_row_exp")) p.experimental.patience_row_exp = x.at("patience_row_exp").get<float>();
    if (!(p.patience_row_ref >= 0.0f) || !std::isfinite(p.patience_row_ref))
        throw std::runtime_error("search.patience_row_ref must be finite and >= 0");
    if (!(p.experimental.patience_row_exp >= 0.0f) || !std::isfinite(p.experimental.patience_row_exp))
        throw std::runtime_error("search.experimental.patience_row_exp must be finite and >= 0");
    if (x.contains("patience_row_exp") && p.patience_row_ref == 0.0f)
        unused("experimental.patience_row_exp", "with patience_row_ref 0 (no stale-leaf weight)");
    // Absent: 2 * top_k. Only the SQ8 scan of the patience rule reranks that
    // many; the ef_search rule reranks its queue.
    if (s.contains("rerank_k")) {
        if (!sq8_scan) unused("rerank_k", "without the SQ8 leaf scan (leaf_codec sq8, no exact_leaf_scan)");
        if (!patience) unused("rerank_k", "with experimental.stopping ef_search (it reranks its queue)");
        p.rerank_k = int_param(s, "rerank_k", "search", top_k);
    }
    // Partial-dimension rejection (BFCTSearchParams::partial_reject): true, false
    // or "auto" (absent: auto, BFCT's default), which rejects where it applies,
    // that is with partial norms (build.experimental.partial_dims above 0, as resolved), the
    // patience rule and no exact leaf scan.
    if (x.contains("partial_reject")) {
        const json& v = x.at("partial_reject");
        if (v.is_string() && v.get<std::string>() == "auto")
            p.experimental.partial_reject = faiss::BFCTPartialReject::Auto;
        else if (v.is_boolean())
            p.experimental.partial_reject = v.get<bool>() ? faiss::BFCTPartialReject::On : faiss::BFCTPartialReject::Off;
        else
            throw std::runtime_error("search.experimental.partial_reject must be true, false or auto");
    }
    // A number >= 0 or "auto" (absent: auto, BFCT's default of the metric: 2
    // for L2, 3 for ip). auto is no error where the rejection is off.
    if (x.contains("partial_z") && !is_auto(x.at("partial_z"))) {
        if (p.experimental.partial_reject == faiss::BFCTPartialReject::Off)
            throw std::runtime_error("search.experimental.partial_z needs partial_reject true or auto");
        if (!x.at("partial_z").is_number())
            throw std::runtime_error("search.experimental.partial_z must be a number >= 0 or auto");
        const float z = x.at("partial_z").get<float>();
        if (!(z >= 0.0f) || !std::isfinite(z))
            throw std::runtime_error("search.experimental.partial_z must be finite and >= 0");
        p.experimental.partial_z = z;
    }
    out.partial = faiss::bfct_partial_reject_applies(p, build.leaf_codec, build.partial_dims);
    if (p.experimental.partial_reject == faiss::BFCTPartialReject::On) {
        if (build.partial_dims == 0) throw std::runtime_error("search.experimental.partial_reject needs build.experimental.partial_dims");
        if (!patience) throw std::runtime_error("search.experimental.partial_reject needs the patience rule");
        if (p.experimental.exact_leaf_scan)
            throw std::runtime_error("search.experimental.partial_reject cannot be used with exact_leaf_scan");
    }
    const int ef_search = p.experimental.ef_search > 0 ? p.experimental.ef_search : std::max(top_k, 64);
    if (sq8_scan && !patience && ef_search < top_k)
        throw std::runtime_error("SQ8 with the ef_search rule needs experimental.ef_search >= top_k");
    // Every value the search runs with, the defaults resolved (summary.json's
    // resolved_params): the rule's parameters only.
    json& r = out.resolved;
    r["beam_width"] = p.beam_width;
    r["stopping"] = patience ? "patience" : "ef_search";
    if (patience) {
        r["patience"] = p.patience;
        r["stop_gamma"] = decimal(p.stop_gamma.value_or(faiss::bfct_default_stop_gamma(build.metric)));
        r["patience_row_ref"] = decimal(p.patience_row_ref);
        if (p.patience_row_ref > 0.0f) r["patience_row_exp"] = decimal(p.experimental.patience_row_exp);
    } else {
        r["ef_search"] = ef_search;
    }
    if (sq8_scan && patience) r["rerank_k"] = p.rerank_k.value_or(2 * top_k);
    if (ip) r["ip_score_coef"] = decimal(p.ip_score_coef);
    if (build.leaf_codec == faiss::BFCTLeafCodec::SQ8) r["exact_leaf_scan"] = p.experimental.exact_leaf_scan;
    r["partial_reject"] = out.partial;
    if (out.partial) r["partial_z"] = decimal(faiss::bfct_partial_z(p, build.metric));
    return out;
}

// How the updates of one run keep an inner-product index in shape. Not part of
// the saved index or its key: runs with different settings share one index.
struct UpdateParams {
    faiss::BFCTIPUpdatePolicy ip_policy;
    // Inner product only: repairs run at the end of every insert and delete, after
    // what the policy does by itself. They are timed with the operation.
    bool ip_rebuild_capped_subtrees_after_op = false;
    bool ip_grow_sq8_range_after_op = false;
    bool ip_refresh_sigma_after_op = false;
};

UpdateParams parse_update(const json& u, const BuildParams& build) {
    static const std::vector<std::string> capped_subtree_keys = {
            "ip_ceiling_rebuild_divisor", "ip_ceiling_rebuild_min_entries", "ip_rebuild_capped_subtrees_after_op",
            "ip_refresh_sigma_after_op"};
    static const std::vector<std::string> sq8_keys = {"ip_sq8_range_divisor", "ip_sq8_range_min_entries",
                                                      "ip_grow_sq8_range_after_op"};
    std::set<std::string> research(capped_subtree_keys.begin(), capped_subtree_keys.end());
    research.insert(sq8_keys.begin(), sq8_keys.end());
    check_keys(u, {"execution", "experimental"}, "update");
    const json x = experimental_of(u, research, "update");
    const std::string where = "update.experimental";
    const bool ip = build.metric == faiss::METRIC_INNER_PRODUCT;
    for (const std::vector<std::string>* keys : {&capped_subtree_keys, &sq8_keys})
        for (const std::string& key : *keys)
            if (x.contains(key) && !ip) throw std::runtime_error(where + "." + key + " needs the metric ip");
    for (const std::string& key : sq8_keys)
        if (x.contains(key) && build.leaf_codec != faiss::BFCTLeafCodec::SQ8)
            throw std::runtime_error(where + "." + key + " needs leaf_codec sq8");
    UpdateParams p;
    if (x.contains("ip_ceiling_rebuild_divisor"))
        p.ip_policy.ceiling_rebuild_divisor = int_param(x, "ip_ceiling_rebuild_divisor", where, 0);
    if (x.contains("ip_ceiling_rebuild_min_entries"))
        p.ip_policy.ceiling_rebuild_min_entries = int_param(x, "ip_ceiling_rebuild_min_entries", where, 0);
    if (x.contains("ip_sq8_range_divisor"))
        p.ip_policy.sq8_range_divisor = int_param(x, "ip_sq8_range_divisor", where, 0);
    if (x.contains("ip_sq8_range_min_entries"))
        p.ip_policy.sq8_range_min_entries = int_param(x, "ip_sq8_range_min_entries", where, 0);
    if (x.contains("ip_rebuild_capped_subtrees_after_op"))
        p.ip_rebuild_capped_subtrees_after_op = bool_param(x, "ip_rebuild_capped_subtrees_after_op", where);
    if (x.contains("ip_grow_sq8_range_after_op"))
        p.ip_grow_sq8_range_after_op = bool_param(x, "ip_grow_sq8_range_after_op", where);
    if (x.contains("ip_refresh_sigma_after_op"))
        p.ip_refresh_sigma_after_op = bool_param(x, "ip_refresh_sigma_after_op", where);
    return p;
}

// The build parameters that shape the saved index, resolved (defaults filled
// in), as recorded next to it and compared when loading. Not included:
// build_threads (how the index was built, not what it is), split_factor (it
// only affects later updates and is set again after loading) and the bins,
// which the attribute schema holds. ip_sigma_sample_ratio appears only with the
// metric ip: it does not shape an l2 index.
json index_params_json(const BuildParams& p) {
    json out = {
        {"K", p.K},
        {"max_leaf_size", p.max_leaf_size},
        {"leaf_codec", p.leaf_codec == faiss::BFCTLeafCodec::SQ8 ? "sq8" : "none"},
        {"kmeans_niter", p.kmeans_niter},
    };
    if (p.metric == faiss::METRIC_INNER_PRODUCT) out["ip_sigma_sample_ratio"] = p.ip_sigma_sample_ratio;
    // The rotation shapes the whole index; an index without one has no key for it.
    if (p.rotation != "none") {
        out["rotation"] = p.rotation;
        out["rotation_seed"] = p.rotation_seed;
    }
    // The partial norms are in the file; an index without them has no key for them.
    if (p.partial_dims > 0) out["partial_dims"] = p.partial_dims;
    // e-means builds another tree; a Lloyd index has no key for it.
    // kmeans_niter above is its epochs.
    if (p.kmeans_algo == faiss::BFCTKmeansAlgo::Emeans) out["kmeans_algo"] = "emeans";
    return out;
}

// ---------------------------------------------------------------------------
// Attributes

// The schema: every attribute of the manifest, in manifest order. A numeric
// attribute gets its declared dtype and [min, max] (an int32 attribute is an
// Int32 one of BFCT, which compares its values as integers), a bin count and
// how its bin edges are made (equal width, or equal frequency learned by the
// build); a label attribute one bitmap bit per label, or label bins whose
// label -> bin table the build learns (BFCT's DP, with the label prior). Label
// bins of at least the cardinality are one bit per label (BFCT normalizes them).
faiss::BFCTAttributeSchema make_schema(const Problem& exp, const BuildParams& build) {
    faiss::BFCTAttributeSchema schema;
    const json& decls = exp.manifest().at("attributes");
    for (size_t i = 0; i < exp.attributes().size(); ++i) {
        const Attribute& a = exp.attributes()[i];
        if (a.kind == AttributeKind::kNumeric) {
            auto it = build.attribute_bins.find(a.name);
            const int bins = it == build.attribute_bins.end() ? build.default_bins : it->second;
            auto bt = build.attribute_binning.find(a.name);
            const faiss::BFCTBinning binning = bt == build.attribute_binning.end() ? build.default_binning : bt->second;
            if (a.dtype == "int32")
                schema.add_int32(decls[i].at("min").get<int32_t>(), decls[i].at("max").get<int32_t>(), bins, binning);
            else
                schema.add_numerical(decls[i].at("min").get<float>(), decls[i].at("max").get<float>(), bins, binning);
        } else {
            auto it = build.label_bins.find(a.name);
            const int bins = it == build.label_bins.end() ? 0 : it->second;
            auto st = build.label_storage.find(a.name);
            const faiss::BFCTLabelStorage storage =
                    st == build.label_storage.end() ? faiss::BFCTLabelStorage::Auto : st->second;
            auto pt = build.label_prior.find(a.name);
            const faiss::BFCTLabelPrior prior = pt == build.label_prior.end() ? faiss::BFCTLabelPrior::Uniform : pt->second;
            schema.add_categorical(static_cast<int>(a.cardinality), bins, prior, storage);
        }
    }
    schema.finalize();
    return schema;
}

// The schema as recorded next to a saved index, and compared when loading.
// Equal-frequency bins add "binning", label bins "bins" (and "label_prior"
// when it is frequency, which takes effect only with label bins): uniform bins
// and one bit per label have no key. A label attribute always names its
// resolved label storage (bitmap or lists).
json schema_json(const Problem& exp, const faiss::BFCTAttributeSchema& schema) {
    json out = json::array();
    for (size_t i = 0; i < schema.size(); ++i) {
        const auto& spec = schema.spec(static_cast<int>(i));
        json a;
        if (spec.kind == faiss::BFCTAttrKind::Numerical && spec.value_type == faiss::BFCTValueType::Int32) {
            a = {{"name", exp.attributes()[i].name}, {"kind", "numeric"}, {"dtype", "int32"},
                 {"min", spec.int_min}, {"max", spec.int_max}, {"bins", spec.bins}};
        } else if (spec.kind == faiss::BFCTAttrKind::Numerical) {
            a = {{"name", exp.attributes()[i].name}, {"kind", "numeric"}, {"dtype", "float32"},
                 {"min", spec.min_val}, {"max", spec.max_val}, {"bins", spec.bins}};
        } else {
            a = {{"name", exp.attributes()[i].name}, {"kind", "label"}, {"cardinality", spec.num_categories},
                 {"label_storage", spec.label_storage == faiss::BFCTLabelStorage::Bitmap ? "bitmap" : "lists"}};
            if (spec.label_bins > 0) {
                a["bins"] = spec.label_bins;
                if (spec.label_prior == faiss::BFCTLabelPrior::Frequency) a["label_prior"] = "frequency";
                // A table given through C++ (set_label_bins) is not the DP's,
                // so a file holding one must not match a declared schema.
                if (spec.label_binning == faiss::BFCTLabelBinning::Explicit) a["label_binning"] = "explicit";
            }
        }
        // Uniform has no key. Explicit edges come from
        // C++ (set_numerical_edges), never from an experiment, so they are
        // named to make a file holding them differ from every declaration.
        if (spec.kind == faiss::BFCTAttrKind::Numerical && spec.binning == faiss::BFCTBinning::Quantile)
            a["binning"] = "quantile";
        if (spec.kind == faiss::BFCTAttrKind::Numerical && spec.binning == faiss::BFCTBinning::Explicit)
            a["binning"] = "explicit";
        out.push_back(std::move(a));
    }
    return out;
}

// What the build learned of each attribute with learned bins (summary.json's
// attribute_bins): the bins that hold a built value or label, and for label
// bins BFCT's model of the node false positives of a one-label query
// (label_bin_objective). Neither is in BFCT's file, so a loaded index has
// none (null).
json learned_bins_json(const Problem& exp, const faiss::BFCTAttributeSchema& schema) {
    json out = json::object();
    for (size_t i = 0; i < schema.size(); ++i) {
        const int a = static_cast<int>(i);
        const auto& spec = schema.spec(a);
        const bool quantile = spec.kind == faiss::BFCTAttrKind::Numerical && spec.binning == faiss::BFCTBinning::Quantile;
        const bool labels = spec.kind == faiss::BFCTAttrKind::Categorical && spec.label_bins > 0;
        if (!quantile && !labels) continue;
        const int nonempty = schema.nonempty_bins(a);
        json entry = {{"nonempty_bins", nonempty >= 0 ? json(nonempty) : json(nullptr)}};
        if (labels) {
            const double objective = schema.label_bin_objective(a);
            entry["label_bin_objective"] = std::isfinite(objective) ? json(objective) : json(nullptr);
        }
        out[exp.attributes()[i].name] = std::move(entry);
    }
    return out;
}

// BFCT's attribute rows of IDs [0, size()): num (size() x num_numerical
// cells: a float32 value, or the bits of an int32 one) and cat (size() x
// total_cat_words label bits). The build converts the rows of the built IDs
// and an insert those of its IDs (append), each inside its timed region, as
// method-specific preparation of BFCT's input. A dynamic run keeps the rows
// for its updates: an update_attr builds the new row from the current one.
class AttributeRows {
   public:
    AttributeRows() = default;
    AttributeRows(const Problem& exp, const faiss::BFCTAttributeSchema& schema)
        : nn(static_cast<size_t>(schema.num_numerical())),
          wcat(static_cast<size_t>(schema.total_cat_words())),
          exp_(&exp) {
        for (size_t i = 0; i < exp.attributes().size(); ++i)
            slots_.push_back(static_cast<size_t>(schema.spec(static_cast<int>(i)).value_slot));
    }

    size_t size() const { return size_; }

    // Room for the rows of `count` IDs, so that append() does not reallocate
    // (called outside the timed regions).
    void reserve(size_t count) {
        num.reserve(count * nn);
        cat.reserve(count * wcat);
    }

    // Convert and append the rows of IDs [first, first + n); first must be
    // size().
    void append(size_t first, size_t n);

    float* num_row(size_t id) { return nn ? num.data() + id * nn : nullptr; }
    uint64_t* cat_row(size_t id) { return wcat ? cat.data() + id * wcat : nullptr; }

    size_t nn = 0, wcat = 0;  // cells per row in num, words per row in cat
    std::vector<float> num;
    std::vector<uint64_t> cat;

   private:
    const Problem* exp_ = nullptr;
    std::vector<size_t> slots_;  // by attribute: its cell in num or its first word in cat
    size_t size_ = 0;
};

// A numeric attribute value as BFCT stores it: the cell of an int32 value
// (exact over the whole int32 range), or the float32 value of a float32
// attribute. Both are exact for the values the format allows; the check
// guards against a value of the wrong dtype.
float bfct_value(const Attribute& a, double v) {
    if (a.dtype == "int32") {
        if (v != std::floor(v) || v < std::numeric_limits<int32_t>::min() || v > std::numeric_limits<int32_t>::max())
            throw std::runtime_error("attribute " + a.name + ": value " + std::to_string(v) + " is not an int32");
        return faiss::bfct_int32_to_cell(static_cast<int32_t>(v));
    }
    const float f = static_cast<float>(v);
    if (static_cast<double>(f) != v)
        throw std::runtime_error("attribute " + a.name + ": value " + std::to_string(v) +
                                 " is not exactly representable in float32");
    return f;
}

void AttributeRows::append(size_t first, size_t n) {
    if (first != size_) throw std::runtime_error("AttributeRows: appended IDs must continue the rows");
    num.resize((size_ + n) * nn, 0.0f);
    cat.resize((size_ + n) * wcat, 0);
    for (size_t i = 0; i < exp_->attributes().size(); ++i) {
        const Attribute& a = exp_->attributes()[i];
        const size_t slot = slots_[i];
        if (a.kind == AttributeKind::kNumeric) {
            for (size_t id = first; id < first + n; ++id) num[id * nn + slot] = bfct_value(a, a.values[id]);
        } else {
            for (size_t id = first; id < first + n; ++id) {
                auto [b, e] = a.labels_of(static_cast<int64_t>(id));
                for (const int32_t* l = b; l != e; ++l) {
                    if (*l < 0 || *l >= a.cardinality)
                        throw std::runtime_error("attribute " + a.name + ": label " + std::to_string(*l) + " out of range");
                    cat[id * wcat + slot + static_cast<size_t>(*l) / 64] |= uint64_t{1} << (*l % 64);
                }
            }
        }
    }
    size_ += n;
}

// ---------------------------------------------------------------------------
// Conditions

// [lo, hi] rounded inward to float32: lo becomes the smallest float32 >= lo
// and hi the largest float32 <= hi. Over float32 values the interval keeps
// exactly the values the float64 interval holds. Returns false when no
// float32 value is left.
bool float32_inward(double lo, double hi, float& flo, float& fhi) {
    constexpr double kMax = std::numeric_limits<float>::max();
    flo = static_cast<float>(std::clamp(lo, -kMax, kMax));
    fhi = static_cast<float>(std::clamp(hi, -kMax, kMax));
    if (static_cast<double>(flo) < lo) flo = std::nextafter(flo, std::numeric_limits<float>::infinity());
    if (static_cast<double>(fhi) > hi) fhi = std::nextafter(fhi, -std::numeric_limits<float>::infinity());
    return flo <= fhi;
}

// [lo, hi] rounded inward to the integers of the domain [dmin, dmax] of an
// int32 attribute: [max(ceil(lo), dmin), min(floor(hi), dmax)]. Over int32
// values the interval keeps exactly the values the float64 interval holds.
// Returns false when no integer of the domain is left.
bool int32_inward(double lo, double hi, double dmin, double dmax, double& ilo, double& ihi) {
    ilo = std::max(std::ceil(lo), dmin);
    ihi = std::min(std::floor(hi), dmax);
    return ilo <= ihi;
}

// Intersection of two lists of ascending, disjoint, inclusive intervals.
std::vector<std::pair<double, double>> intersect(const std::vector<std::pair<double, double>>& a,
                                                 const std::vector<std::pair<double, double>>& b) {
    std::vector<std::pair<double, double>> out;
    size_t i = 0, j = 0;
    while (i < a.size() && j < b.size()) {
        const double lo = std::max(a[i].first, b[j].first);
        const double hi = std::min(a[i].second, b[j].second);
        if (lo <= hi) out.emplace_back(lo, hi);
        (a[i].second < b[j].second) ? ++i : ++j;
    }
    return out;
}

// The conditions of the evaluated queries in BFCT's terms (bfct_predicates.h).
struct EncodedConditions {
    PredicateBatch batch;
    std::vector<uint8_t> valid;  // 0: the condition matches nothing
};

// Translate each evaluated query's condition into BFCT terms. The DNF of the
// expression is the problem's; within a term the predicates on one
// attribute are merged (ranges intersected, label sets united), since BFCT
// takes one condition per attribute and term. A label predicate with no
// label constrains nothing and is dropped; a label_any predicate with no
// label matches nothing (it is never merged: check_expression rejects a
// second label predicate on its attribute in the same term). Every label lies
// in the label space (Problem::conditions rejects any other). A term left without a condition
// matches every ID, so the query has no filter. A term with a predicate that
// matches nothing is dropped; a query left without a term is invalid.
//
// encode_condition appends one query to `batch` (without counting it in
// num_queries) and returns whether it is valid; the search times it per query.
bool encode_condition(const Problem& exp, const Condition& cond, PredicateBatch& batch) {
    struct AttrCondition {
        bool present = false;
        bool any = false;                                  // label_any: any of the labels
        std::vector<std::pair<double, double>> intervals;  // numeric
        std::vector<int32_t> labels;                       // label
    };
    const size_t n_attrs = exp.attributes().size();
    bool valid = true;
    // Terms of this query, each a list of (attribute, condition).
    std::vector<std::vector<std::pair<size_t, AttrCondition>>> terms;
    bool unfiltered = false;
    for (const auto& term : exp.dnf()) {
        std::vector<AttrCondition> by_attr(n_attrs);
        bool empty = false;
        for (int p : term) {
            const Predicate& pred = exp.predicates()[static_cast<size_t>(p)];
            const PredicateValue& v = cond.values[static_cast<size_t>(p)];
            AttrCondition& c = by_attr[static_cast<size_t>(pred.attribute)];
            if (pred.kind == PredicateKind::kRange) {
                c.intervals = c.present ? intersect(c.intervals, v.intervals) : v.intervals;
                c.present = true;
                if (c.intervals.empty()) empty = true;
            } else if (pred.kind == PredicateKind::kLabelAny) {
                c.labels = v.labels;
                c.any = c.present = true;
                if (c.labels.empty()) empty = true;
            } else if (!v.labels.empty()) {
                c.labels.insert(c.labels.end(), v.labels.begin(), v.labels.end());
                c.present = true;
            }
        }
        std::vector<std::pair<size_t, AttrCondition>> bfct_term;
        for (size_t a = 0; a < n_attrs && !empty; ++a) {
            AttrCondition& c = by_attr[a];
            if (!c.present) continue;
            const Attribute& attr = exp.attributes()[a];
            if (attr.kind == AttributeKind::kNumeric) {
                // Keep the intervals that hold a value of the attribute's
                // dtype, rounded inward to that dtype.
                std::vector<std::pair<double, double>> kept;
                for (const auto& [lo, hi] : c.intervals) {
                    if (attr.dtype == "int32") {
                        double ilo, ihi;
                        if (int32_inward(lo, hi, attr.min, attr.max, ilo, ihi)) kept.emplace_back(ilo, ihi);
                    } else {
                        float flo, fhi;
                        if (float32_inward(lo, hi, flo, fhi)) kept.emplace_back(flo, fhi);
                    }
                }
                if (kept.empty()) empty = true;
                c.intervals = std::move(kept);
            } else {
                std::sort(c.labels.begin(), c.labels.end());
                c.labels.erase(std::unique(c.labels.begin(), c.labels.end()), c.labels.end());
            }
            bfct_term.emplace_back(a, std::move(c));
        }
        if (empty) continue;
        if (bfct_term.empty()) {
            unfiltered = true;
            break;
        }
        terms.push_back(std::move(bfct_term));
    }
    if (unfiltered) {
        terms.clear();
    } else if (terms.empty()) {
        valid = false;
    }
    for (const auto& term : terms) {
        for (const auto& [a, c] : term) {
            if (exp.attributes()[a].kind == AttributeKind::kNumeric && exp.attributes()[a].dtype == "int32") {
                batch.conds.insert(batch.conds.end(), {static_cast<int64_t>(a), bfct_runner::kCondInt32Ranges,
                                                       static_cast<int64_t>(batch.int_ranges.size() / 2),
                                                       static_cast<int64_t>(c.intervals.size())});
                for (const auto& [lo, hi] : c.intervals) {
                    batch.int_ranges.push_back(static_cast<int64_t>(lo));
                    batch.int_ranges.push_back(static_cast<int64_t>(hi));
                }
            } else if (exp.attributes()[a].kind == AttributeKind::kNumeric) {
                batch.conds.insert(batch.conds.end(), {static_cast<int64_t>(a), bfct_runner::kCondRanges,
                                                       static_cast<int64_t>(batch.ranges.size() / 2),
                                                       static_cast<int64_t>(c.intervals.size())});
                for (const auto& [lo, hi] : c.intervals) {
                    batch.ranges.push_back(static_cast<float>(lo));
                    batch.ranges.push_back(static_cast<float>(hi));
                }
            } else {
                batch.conds.insert(batch.conds.end(), {static_cast<int64_t>(a),
                                                       c.any ? bfct_runner::kCondLabelsAny : bfct_runner::kCondLabels,
                                                       static_cast<int64_t>(batch.labels.size()),
                                                       static_cast<int64_t>(c.labels.size())});
                batch.labels.insert(batch.labels.end(), c.labels.begin(), c.labels.end());
            }
        }
        batch.term_conds.push_back(static_cast<int64_t>(batch.conds.size() / bfct_runner::kCondColumns));
    }
    batch.query_terms.push_back(static_cast<int64_t>(batch.term_conds.size()) - 1);
    return valid;
}

EncodedConditions encode_conditions(const Problem& exp, const std::vector<Condition>& conditions,
                                    const std::vector<int64_t>& rows) {
    EncodedConditions out;
    out.batch.num_queries = static_cast<int64_t>(rows.size());
    out.valid.resize(rows.size());
    for (size_t j = 0; j < rows.size(); ++j)
        out.valid[j] = encode_condition(exp, conditions[static_cast<size_t>(rows[j])], out.batch);
    return out;
}

// ---------------------------------------------------------------------------
// Vectors

// The base vectors are read with vectors_by_id (runner.h) as one contiguous
// float32 array, the input of IndexBFCT::build and attach_base_vectors. BFCT
// copies them into its leaves, so the array is released once the index holds
// them.

// Index size without the base vectors: BFCT's file holds none.
// The serialized size without the base vectors, from index statistics already
// computed (get_index_stats() walks the whole tree).
int64_t index_size_bytes(const faiss::BFCTIndexStats& s) {
    return static_cast<int64_t>(s.serialized_total_bytes - s.serialized_vector_bytes);
}

// The bytes of the rotation's file (0 without a rotation): part of the index.
// This serializes the whole transform (d * d floats for a dense rotation), and
// the rotation never changes after the build or the load, so run() computes it
// once and passes the value on.
int64_t rotation_bytes(const faiss::IndexBFCTPreTransform& index) {
    if (!index.transform) return 0;
    faiss::VectorIOWriter writer;
    faiss::write_VectorTransform(index.transform.get(), &writer);
    return static_cast<int64_t>(writer.data.size());
}

json index_stats_json(const faiss::IndexBFCTPreTransform& wrapped, int64_t rotation_size) {
    const auto s = wrapped.bfct().get_index_stats();
    return {
        {"total_nodes", s.total_nodes},
        {"leaf_nodes", s.leaf_nodes},
        {"max_depth", s.max_depth},
        {"avg_leaf_depth", s.avg_leaf_depth},
        {"tree_payload_bytes", s.tree_payload_bytes},
        {"bitmap_payload_bytes", s.bitmap_payload_bytes},
        {"code_payload_bytes", s.code_payload_bytes},
        {"vector_payload_bytes", s.vector_payload_bytes},
        {"payload_total_bytes", s.payload_total_bytes},
        {"serialized_total_bytes", s.serialized_total_bytes},
        {"serialized_vector_bytes", s.serialized_vector_bytes},
        {"auxiliary_payload_bytes", s.auxiliary_payload_bytes},
        {"rotation_bytes", rotation_size},
    };
}

// ---------------------------------------------------------------------------
// Operations

void bind_stats_row(faiss::BFCTSearchStats& stats, int64_t* row) {
    int64_t** fields[] = {&stats.visited_nodes,
                          &stats.visited_leaf_nodes,
                          &stats.centroid_dists_count,
                          &stats.data_dists_count,
                          &stats.pruned_nodes,
                          &stats.beam_visited_nodes,
                          &stats.beam_visited_leaf_nodes,
                          &stats.backtrack_visited_nodes,
                          &stats.backtrack_visited_leaf_nodes,
                          &stats.early_terminated,
                          &stats.termination_phase,
                          &stats.summary_fallbacks};
    static_assert(sizeof(fields) / sizeof(fields[0]) == kStatsCount);
    for (size_t i = 0; i < kStatsCount; ++i) *fields[i] = row + i;
    stats.phase_ticks = nullptr;
}

// Search every evaluated query of one search operation with every
// search-parameter set.
void run_search(RunContext& ctx, const Operation& op, const faiss::IndexBFCTPreTransform& index,
                const std::vector<SearchParams>& search) {
    const Problem& exp = *ctx.problem;
    const VectorFile& query = *ctx.query;
    const faiss::BFCTAttributeSchema& schema = index.bfct().get_attribute_schema();
    const size_t dim = query.dim();
    const int top_k = exp.top_k();
    // One query per call on one thread, so each query has its own latency.
    omp_set_num_threads(1);

    {
        const std::string checkpoint = op.raw.at("checkpoint").get<std::string>();
        // Untimed: reading the conditions, checking the whole batch against
        // the schema, and the query vectors as float32.
        const std::vector<Condition> conditions = exp.conditions(op.raw.at("workload").get<std::string>());
        const std::vector<int64_t> rows = exp.query_rows(checkpoint);
        // Translate and compile the whole batch once only to check it: a
        // condition BFCT rejects fails the run here, before any query is
        // timed. check_predicates compiles one query's predicate at a time
        // and drops it, so the check (which runs after start_search_rss)
        // does not hold every query's predicate at once in search_rss_bytes.
        // Each query translates and compiles its own condition inside its
        // timed region.
        {
            const EncodedConditions enc = encode_conditions(exp, conditions, rows);
            bfct_runner::check_predicates(enc.batch, schema, enc.valid.data(), kMaxTerms);
        }
        std::vector<float> xq(rows.size() * dim);
        for (size_t j = 0; j < rows.size(); ++j) query.row_as_float(static_cast<size_t>(rows[j]), xq.data() + j * dim);

        // One builder and one predicate compile every query: the compiler (and
        // its copy of the schema) is made once, untimed; each query's compile()
        // is timed with its search.
        bfct_runner::QueryCompiler compiler(schema, kMaxTerms);
        for (size_t k = 0; k < search.size(); ++k) {
            std::vector<int64_t> ids(rows.size() * static_cast<size_t>(top_k), -1);
            std::vector<float> distances(static_cast<size_t>(top_k));
            std::vector<double> latency(rows.size(), 0.0);
            std::vector<int64_t> counters(kStatsCount, 0), row(kStatsCount, 0);
            faiss::BFCTSearchStats stats;
            int64_t searched = 0;
            // partial_reject only: the entries scored on every dimension.
            const bool partial = search[k].partial;
            int64_t full_dists = 0, full_row = 0;
            for (size_t j = 0; j < rows.size(); ++j) {
                std::fill(row.begin(), row.end(), 0);
                bind_stats_row(stats, row.data());
                full_row = 0;
                if (partial) stats.full_dists_count = &full_row;
                // Timed: translating the condition into BFCT's terms, compiling
                // them into BFCT's predicate and the search. A query whose
                // condition matches nothing is not searched; its latency is the
                // translation.
                const int64_t t0 = now_ns();
                PredicateBatch one;
                one.num_queries = 1;
                if (!encode_condition(exp, conditions[static_cast<size_t>(rows[j])], one)) {
                    latency[j] = (now_ns() - t0) / 1e6;
                    continue;
                }
                {
                    const faiss::BFCTDNFPredicate* predicate = &compiler.compile(one, 0);
                    index.search_bfct_hybrid(1, xq.data() + j * dim, top_k, distances.data(), ids.data() + j * top_k,
                                             &predicate, 1, search[k].params, &stats);
                }
                latency[j] = (now_ns() - t0) / 1e6;
                for (size_t c = 0; c < kStatsCount; ++c) counters[c] += row[c];
                full_dists += full_row;
                ++searched;
            }
            json st = {{"searched_queries", searched},
                       {"unsatisfiable_queries", static_cast<int64_t>(rows.size()) - searched},
                       {"sum", json::object()}};
            for (size_t c = 0; c < kStatsCount; ++c) st["sum"][kStatsNames[c]] = counters[c];
            if (partial) st["sum"]["full_dists_count"] = full_dists;
            write_search_outputs(ctx.args.out, checkpoint, k, static_cast<size_t>(top_k), ids, latency, nullptr, nullptr,
                                 &st);
        }
    }
}

// Apply one update operation to the index, timed per item (single) or as one
// call (batch). Reading the inputs and the vectors to insert is untimed; so is
// building the new attribute rows of an update_attr. Converting the attribute
// rows of inserted IDs is timed with the insert.
void run_update(RunContext& ctx, const Operation& op, faiss::IndexBFCTPreTransform& wrapped, DatasetState& state,
                AttributeRows& rows, const int64_t* id_to_row, const UpdateParams& update, int64_t rotation_size) {
    // Only the inserts take vectors (through the wrapper, which rotates them);
    // everything else is BFCT's own.
    faiss::IndexBFCT& index = wrapped.bfct();
    Problem& exp = *ctx.problem;
    const Update u = read_update(exp, op);
    state.check(u);
    const bool single = ctx.config.execution == "single";
    const size_t n = u.count;
    const size_t nn = rows.nn, wcat = rows.wcat;
    std::vector<double> seconds;
    double total = 0.0;
    const auto timed = [&](auto&& f) {
        const int64_t t0 = now_ns();
        f();
        return (now_ns() - t0) / 1e9;
    };
    // Updates run on one thread, whatever build_threads is, so update times
    // compare across methods and do not depend on the machine's CPU count.
    omp_set_num_threads(1);

    if (u.op == "insert") {
        std::vector<float> x;
        {
            std::unique_ptr<VectorFile> base = open_dataset(ctx.args.base, exp.base(), "base", false);
            x = vectors_by_id(*base, id_to_row, static_cast<size_t>(u.first_id), n);
        }
        const size_t d = static_cast<size_t>(wrapped.d_in()), first = static_cast<size_t>(u.first_id);
        std::vector<faiss::idx_t> assigned(n, -1);
        // Timed with each add: converting the item's (single) or the
        // operation's (batch) attribute rows. The rows have room for every ID
        // (reserved before the build), so append() does not reallocate.
        if (single) {
            for (size_t i = 0; i < n; ++i) {
                seconds.push_back(timed([&] {
                    rows.append(first + i, 1);
                    assigned[i] = wrapped.add_vector(x.data() + i * d, rows.num_row(first + i), rows.cat_row(first + i));
                }));
            }
        } else {
            total = timed([&] {
                rows.append(first, n);
                wrapped.add_vectors(static_cast<faiss::idx_t>(n), x.data(), rows.num_row(first), rows.cat_row(first),
                                    assigned.data());
            });
        }
        // BFCT assigns external IDs in order; they must be the problem's IDs.
        for (size_t i = 0; i < n; ++i)
            if (assigned[i] != static_cast<faiss::idx_t>(first + i))
                throw std::runtime_error("operation " + u.op_id + ": BFCT assigned ID " + std::to_string(assigned[i]) +
                                         " to ID " + std::to_string(first + i));
    } else if (u.op == "delete") {
        if (single) {
            for (size_t i = 0; i < n; ++i) {
                bool removed = false;
                seconds.push_back(timed([&] { removed = index.remove_vector(u.ids[i]); }));
                if (!removed)
                    throw std::runtime_error("operation " + u.op_id + ": BFCT did not remove ID " + std::to_string(u.ids[i]));
            }
        } else {
            size_t removed = 0;
            total = timed([&] { removed = index.remove_vectors(u.ids.data(), n); });
            if (removed != n) throw std::runtime_error("operation " + u.op_id + ": BFCT removed " + std::to_string(removed) +
                                                       " of " + std::to_string(n) + " IDs");
        }
    } else {
        // The new attribute rows: the current rows with the updated value.
        const Attribute& a = exp.attributes()[static_cast<size_t>(u.attribute)];
        const size_t slot = static_cast<size_t>(index.get_attribute_schema().spec(u.attribute).value_slot);
        std::vector<float> num(n * nn);
        std::vector<uint64_t> cat(n * wcat);
        for (size_t i = 0; i < n; ++i) {
            const size_t id = static_cast<size_t>(u.ids[i]);
            std::copy(rows.num_row(id), rows.num_row(id) + nn, num.begin() + i * nn);
            if (wcat) std::copy(rows.cat_row(id), rows.cat_row(id) + wcat, cat.begin() + i * wcat);
            num[i * nn + slot] = bfct_value(a, u.values[i]);
        }
        float* num_at = num.data();
        uint64_t* cat_at = wcat ? cat.data() : nullptr;
        if (single) {
            for (size_t i = 0; i < n; ++i)
                seconds.push_back(timed([&] {
                    index.update_attribute(u.ids[i], num_at + i * nn, cat_at ? cat_at + i * wcat : nullptr);
                }));
        } else {
            std::vector<faiss::idx_t> ids(u.ids.begin(), u.ids.end());
            total = timed([&] { index.update_attributes_batch(ids.data(), num_at, cat_at, n); });
        }
        for (size_t i = 0; i < n; ++i)
            std::copy(num.begin() + i * nn, num.begin() + (i + 1) * nn, rows.num_row(static_cast<size_t>(u.ids[i])));
    }
    // The repairs asked for at the end of the operation. An attribute update
    // changes neither the tree nor the rows they depend on.
    double maintenance = 0.0;
    if (u.op != "update_attr" &&
        (update.ip_rebuild_capped_subtrees_after_op || update.ip_grow_sq8_range_after_op ||
         update.ip_refresh_sigma_after_op)) {
        maintenance = timed([&] {
            if (update.ip_rebuild_capped_subtrees_after_op) index.rebuild_ip_capped_subtrees();
            if (update.ip_grow_sq8_range_after_op) index.grow_ip_sq8_range();
            if (update.ip_refresh_sigma_after_op) index.refresh_ip_sigma();
        });
    }
    double extra = 0.0;
    if (single) {
        // Work done once cannot be split among the items (runner.h).
        for (double s : seconds) total += s;
        extra = maintenance;
        total += extra;
    } else {
        total += maintenance;
        seconds.assign(1, total / static_cast<double>(n));
    }
    state.apply(u, exp);
    const auto stats = index.get_index_stats();  // one tree walk for both values
    json op_stats = {{"index_size_bytes", index_size_bytes(stats) + rotation_size},
                     {"leaf_nodes", stats.leaf_nodes}};
    if (index.metric_type == faiss::METRIC_INNER_PRODUCT) {
        const faiss::BFCTIPMaintenanceStatus status = index.get_ip_maintenance_status();
        op_stats["ip_subtrees_over_ceiling"] = status.subtrees_over_ceiling;
        op_stats["ip_entries_over_ceiling"] = status.entries_over_ceiling;
        op_stats["ip_sq8_clipped_entries"] = status.sq8_clipped_entries;
        op_stats["ip_subtree_rebuilds"] = status.subtree_rebuilds;
        op_stats["ip_sq8_range_grows"] = status.sq8_range_grows;
    }
    write_update_outputs(ctx.args.out, u, ctx.config.execution, seconds, total, extra, op_stats);
}

// Throws Unsupported for an expression BFCT cannot answer.
void check_expression(const Problem& exp) {
    if (exp.dnf().size() > static_cast<size_t>(kMaxTerms))
        throw Unsupported("bfct: the expression has " + std::to_string(exp.dnf().size()) + " DNF terms (at most " +
                          std::to_string(kMaxTerms) + ")");
    // BFCT takes one label condition per attribute and term, with one mode.
    if (const auto shared = label_any_sharing_attribute(exp))
        throw Unsupported("bfct: predicate " + shared->first->id + " (label_any) shares its attribute with " +
                          shared->second->id + " in one DNF term");
}

// The index key (runner.h, "Saved indexes"): the build parameters and the
// attribute schema (with the bins of each numeric attribute).
json index_key_of(const BuildParams& build, const json& schema_record) {
    return {{"index_params", index_params_json(build)}, {"schema", schema_record}};
}

json index_key(RunContext& ctx) {
    const Problem& exp = *ctx.problem;
    check_expression(exp);
    const BuildParams build = parse_build(ctx.config.build, exp);
    return index_key_of(build, schema_json(exp, make_schema(exp, build)));
}

void run(RunContext& ctx) {
    const Problem& exp = *ctx.problem;
    // Check everything before doing any work: an unsupported run executes nothing.
    check_expression(exp);
    const BuildParams build = parse_build(ctx.config.build, exp);
    std::vector<SearchParams> search;
    for (const json& s : ctx.config.search) search.push_back(parse_search(s, exp.top_k(), build));
    const UpdateParams update = parse_update(ctx.config.update, build);
    // The values the run uses, BFCT's defaults resolved: the index's (as its key
    // holds them, kmeans_algo always written), the threads and each search's.
    {
        json resolved_build = index_params_json(build);
        resolved_build["kmeans_algo"] = build.kmeans_algo == faiss::BFCTKmeansAlgo::Emeans ? "emeans" : "lloyd";
        if (build.rotation == "none") resolved_build["rotation"] = "none";
        if (build.partial_dims == 0) resolved_build["partial_dims"] = 0;
        resolved_build["build_threads"] = build.threads;
        json resolved_search = json::array();
        for (const SearchParams& sp : search) resolved_search.push_back(sp.resolved);
        ctx.summary["resolved_params"] = {{"build", resolved_build}, {"search", resolved_search}};
    }
    // One BLAS thread, so that BLAS and OpenMP do not compete. The L2 k-means
    // computes its inner products on this thread and parallelizes the rest through
    // OpenMP; the inner-product k-means does not use BLAS.
    if (openblas_set_num_threads) openblas_set_num_threads(1);
    ctx.environment["build_threads"] = build.threads;
    ctx.environment["simd_level"] = faiss::bfct_get_simd_level();

    ctx.query = open_dataset(ctx.args.query, exp.query(), "query", false);
    const size_t count = exp.ops()[0].raw.at("count").get<size_t>();
    const faiss::BFCTAttributeSchema schema = make_schema(exp, build);
    const json schema_record = schema_json(exp, schema);

    // Untimed input preparation: the base vectors by ID.
    const std::optional<NpyArray> id_to_row = exp.id_to_row();
    const int64_t* map = id_to_row ? id_to_row->as<int64_t>() : nullptr;
    std::vector<float> x;
    {
        ctx.base = open_dataset(ctx.args.base, exp.base(), "base", false);
        x = vectors_by_id(*ctx.base, map, 0, count);
        ctx.base.reset();  // unmap the file; BFCT works from x (an insert maps it again)
    }
    // BFCT's attribute rows: converted for the built IDs by the build (timed)
    // and kept by a dynamic run, which also converts the rows of inserted
    // IDs in the insert's timed region. Room for every ID is reserved first,
    // untimed, so that an insert does not reallocate.
    AttributeRows attrs(exp, schema);
    if (!exp.is_static()) attrs.reserve(exp.base().count);
    const int dim = static_cast<int>(exp.base().dim);
    const int d = build.index_dim;  // BFCT's: the rotation may zero-pad

    // The index: BFCT behind the rotation of build.experimental.rotation (none: the wrapper
    // only forwards). `index` is BFCT itself.
    std::unique_ptr<faiss::IndexBFCTPreTransform> wrapped;
    int64_t rotation_size = 0;  // rotation_bytes(*wrapped), set once the index exists
    omp_set_num_threads(build.threads);
    if (!ctx.args.index_in.empty()) {
        const std::string dir = ctx.args.index_in;
        const json info = read_json_file(dir + "/" + kIndexInfoFile);
        check_index_info(info, version_info(), exp, index_key_of(build, schema_record));
        const int64_t t0 = now_ns();
        auto loaded = std::make_unique<faiss::IndexBFCT>();
        loaded->read((dir + "/" + kIndexFile).c_str());
        if (loaded->d != d || loaded->get_next_external_id() != static_cast<faiss::idx_t>(count))
            throw std::runtime_error("the saved index does not match the build operation");
        std::unique_ptr<faiss::VectorTransform> rotation;
        if (build.rotation != "none") {
            rotation = faiss::read_VectorTransform_up((dir + "/" + kRotationFile).c_str());
            const bool kind_ok = build.rotation == "hadamard"
                                         ? dynamic_cast<faiss::HadamardRotation*>(rotation.get()) != nullptr
                                         : dynamic_cast<faiss::RandomRotationMatrix*>(rotation.get()) != nullptr;
            if (!kind_ok || rotation->d_in != dim)
                throw std::runtime_error("the saved rotation does not match build.experimental.rotation");
        }
        wrapped = std::make_unique<faiss::IndexBFCTPreTransform>(std::move(rotation), std::move(loaded));
        wrapped->attach_base_vectors(static_cast<faiss::idx_t>(count), x.data());
        const int64_t t1 = now_ns();
        rotation_size = rotation_bytes(*wrapped);
        // The partial norms come with the file.
        if (wrapped->bfct().get_partial_dims() != build.partial_dims)
            throw std::runtime_error("the saved index holds other partial dims than build.experimental.partial_dims");
        if (schema_json(exp, wrapped->bfct().get_attribute_schema()) != schema_record)
            throw std::runtime_error("the saved index file holds another attribute schema");
        if (wrapped->bfct().get_leaf_codec() != build.leaf_codec || wrapped->bfct().metric_type != build.metric)
            throw std::runtime_error("the saved index was built with other parameters");
        // The k-means comes with the file, and so do
        // the epochs of e-means, which shaped its tree.
        if (wrapped->bfct().get_kmeans_algo() != build.kmeans_algo ||
            (build.kmeans_algo == faiss::BFCTKmeansAlgo::Emeans &&
             wrapped->bfct().get_kmeans_niter() != build.kmeans_niter))
            throw std::runtime_error(
                    "the saved index was trained by another k-means than build.kmeans_algo / kmeans_niter");
        // These two only affect later updates of a Lloyd index and are not
        // stored reliably.
        wrapped->bfct().set_kmeans_niter(build.kmeans_niter);
        if (build.has_split_factor) wrapped->bfct().set_split_factor(build.split_factor);
        report_loaded_build(ctx.summary, info);
        ctx.summary["load_time_sec"] = (t1 - t0) / 1e9;
        // The loaded index holds the attributes; a dynamic run converts the
        // rows of the built IDs for its updates, untimed (the load does not
        // need them).
        if (!exp.is_static()) attrs.append(0, count);
    } else {
        // Timed: converting the attributes of the built IDs into BFCT's rows,
        // drawing the rotation, and constructing the index through build()
        // (which rotates the base vectors first).
        const int64_t t0 = now_ns();
        attrs.append(0, count);
        auto built = std::make_unique<faiss::IndexBFCT>(d, build.metric, build.bfct(), schema);
        std::unique_ptr<faiss::VectorTransform> rotation;
        if (build.rotation != "none")
            rotation = faiss::IndexBFCTPreTransform::make_rotation(rotation_kind(build.rotation), dim,
                                                                    build.rotation_seed);
        wrapped = std::make_unique<faiss::IndexBFCTPreTransform>(std::move(rotation), std::move(built));
        wrapped->build(static_cast<faiss::idx_t>(count), x.data(), attrs.num.empty() ? nullptr : attrs.num.data(),
                       attrs.cat.empty() ? nullptr : attrs.cat.data());
        const int64_t t1 = now_ns();
        rotation_size = rotation_bytes(*wrapped);
        ctx.summary["index_source"] = "built";
        ctx.summary["build_time_sec"] = (t1 - t0) / 1e9;
        ctx.summary["build_peak_rss_bytes"] = peak_rss_bytes();
        if (!ctx.args.index_out.empty()) {
            // Saving is not part of the build time.
            const std::string dir = ctx.args.index_out;
            std::filesystem::create_directories(dir);
            wrapped->bfct().write((dir + "/" + kIndexFile).c_str());
            // IndexBFCT::write checks its stream before the last flush, which
            // its destructor does unchecked: check the file before
            // index_info.json marks the index as saved.
            check_saved_file(dir + "/" + kIndexFile, index_size_bytes(wrapped->bfct().get_index_stats()));
            if (wrapped->transform) {
                faiss::write_VectorTransform(wrapped->transform.get(), (dir + "/" + kRotationFile).c_str());
                check_saved_file(dir + "/" + kRotationFile, rotation_size);
            }
            const int64_t saved_bytes = index_size_bytes(wrapped->bfct().get_index_stats()) + rotation_size;
            write_json(dir + "/" + kIndexInfoFile,
                       index_info_json(version_info(), exp, index_key_of(build, schema_record),
                                       {{"build", ctx.config.build},
                                        {"build_time_sec", ctx.summary["build_time_sec"]},
                                        {"index_size_bytes", saved_bytes}}));
        }
    }
    faiss::IndexBFCT* const index = &wrapped->bfct();
    // After saving: a saved index does not depend on the update settings of the
    // run that built it. After loading: the settings of this run hold.
    if (build.metric == faiss::METRIC_INNER_PRODUCT) index->set_ip_update_policy(update.ip_policy);
    x = std::vector<float>();  // the index holds its own copy
    // A static run needs no attribute rows after the build (BFCT holds its
    // own copy); a dynamic run keeps them for its updates.
    if (exp.is_static()) attrs = AttributeRows();
    ctx.summary["index_size_bytes"] = index_size_bytes(wrapped->bfct().get_index_stats()) + rotation_size;
    // BFCT holds the attributes and the SQ8 codes itself (in index_size_bytes).
    ctx.summary["aux_size_bytes"] = 0;
    ctx.summary["vector_mode"] = exp.base().dtype == "float32" ? "native" : "float32";
    ctx.summary["index_stats"] = index_stats_json(*wrapped, rotation_size);
    ctx.summary["attribute_bins"] = learned_bins_json(exp, wrapped->bfct().get_attribute_schema());
    DatasetState state(exp.base().count, count);
    // After releasing x: what the searches need, without the input array that
    // only the build or the attach used.
    start_search_rss(ctx);
    for (const Operation& op : exp.ops()) {
        if (op.op == "build") continue;
        report_progress(ctx, op);
        if (op.op == "search") {
            run_search(ctx, op, *wrapped, search);
        } else {
            run_update(ctx, op, *wrapped, state, attrs, map, update, rotation_size);
        }
    }
}

}  // namespace

int main(int argc, char** argv) { return runner_main(argc, argv, version_info(), run, index_key); }
