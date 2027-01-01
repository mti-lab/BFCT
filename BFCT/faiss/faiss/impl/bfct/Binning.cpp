/*
 * Copyright (c) 2026 The BFCT Authors.
 *
 * This source code is licensed under the MIT license found in the
 * LICENSE file in the root directory of this source tree.
 */

#include <faiss/impl/bfct/Binning.h>

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <limits>

#include <faiss/impl/FaissAssert.h>

namespace faiss {
namespace bfct_binning {

namespace {

template <typename T>
std::vector<T> quantile_edges(std::vector<T> values, int bins, int* nonempty_bins) {
    FAISS_THROW_IF_NOT_MSG(bins > 0, "quantile bins must be > 0");
    FAISS_THROW_IF_NOT_MSG(!values.empty(), "quantile bins need at least one build value");
    std::sort(values.begin(), values.end());

    // Distinct values and their counts.
    std::vector<T> distinct;
    std::vector<int64_t> counts;
    for (size_t i = 0; i < values.size();) {
        size_t j = i + 1;
        while (j < values.size() && values[j] == values[i]) ++j;
        distinct.push_back(values[i]);
        counts.push_back(static_cast<int64_t>(j - i));
        i = j;
    }
    const size_t num_distinct = distinct.size();
    const size_t num_edges = static_cast<size_t>(bins) - 1;
    std::vector<T> edges;
    edges.reserve(num_edges);

    if (num_distinct <= static_cast<size_t>(bins)) {
        // One bin per value; the bins after the last value's stay empty, and
        // the largest value lies in the last bin.
        for (size_t j = 1; j < num_distinct; ++j) edges.push_back(distinct[j]);
        while (edges.size() < num_edges) edges.push_back(distinct.back());
        if (nonempty_bins != nullptr) *nonempty_bins = static_cast<int>(num_distinct);
        return edges;
    }

    // The greedy of the header. The target R / b is compared in integers:
    // m + c / 2 > R / b  <=>  (2 m + c) b > 2 R (all far below 2^63).
    int64_t rows_left = static_cast<int64_t>(values.size()); // R
    int64_t bins_left = bins;                                // b
    int64_t current = 0;                                     // m
    for (size_t j = 0; j < num_distinct; ++j) {
        const int64_t count = counts[j];
        const bool over_target = current > 0 && bins_left > 1 && (2 * current + count) * bins_left > 2 * rows_left;
        const bool forced = static_cast<int64_t>(num_distinct - j) == bins_left - 1;
        if (over_target || forced) {
            edges.push_back(distinct[j]);
            rows_left -= current;
            --bins_left;
            current = 0;
        }
        current += count;
    }
    FAISS_THROW_IF_NOT_MSG(edges.size() == num_edges, "quantile edges: internal error");
    if (nonempty_bins != nullptr) *nonempty_bins = bins;
    return edges;
}

} // namespace

std::vector<float> train_quantile_edges(std::vector<float> values, int bins, int* nonempty_bins) {
    for (float& v : values) {
        FAISS_THROW_IF_NOT_MSG(std::isfinite(v), "quantile bins need finite values");
        if (v == 0.0f) v = 0.0f; // -0.0 -> +0.0, so that the edges do not depend on the input order
    }
    return quantile_edges(std::move(values), bins, nonempty_bins);
}

std::vector<int32_t> train_quantile_edges(std::vector<int32_t> values, int bins, int* nonempty_bins) {
    return quantile_edges(std::move(values), bins, nonempty_bins);
}

// --- Label bins ---

namespace {

// From here on (and below mu_lo) the table is not used; see LabelCoverage.
constexpr double kSaturationExponent = 40.0;
constexpr double kLinearExponent = 1e-6;
// A DP stage splits the split candidates of each D&C task into chunks of at
// most this many, and runs the chunks of one level in parallel when they
// hold at least kParallelWork candidates in all.
constexpr size_t kChunkCandidates = 512;
constexpr size_t kParallelWork = 4096;

} // namespace

LabelCoverage::LabelCoverage(std::vector<int64_t> node_sizes) {
    std::sort(node_sizes.begin(), node_sizes.end());
    for (const int64_t size : node_sizes) {
        if (size <= 0) continue;
        if (!sizes_.empty() && sizes_.back() == size) {
            weights_.back() += 1.0;
        } else {
            sizes_.push_back(size);
            weights_.push_back(1.0);
        }
        total_weight_ += 1.0;
    }
    if (sizes_.empty()) return; // H == 0: mu_hi_ == 0 returns total_weight_ == 0
    mu_hi_ = kSaturationExponent / static_cast<double>(sizes_.front());
    mu_lo_ = kLinearExponent / static_cast<double>(sizes_.back());
    log_lo_ = std::log(mu_lo_);
    const double step = (std::log(mu_hi_) - log_lo_) / (kGridPoints - 1);
    inv_step_ = 1.0 / step;
    table_.resize(kGridPoints);
#pragma omp parallel for if (static_cast<double>(kGridPoints) * static_cast<double>(sizes_.size()) > 1e6)
    for (int k = 0; k < kGridPoints; ++k) {
        table_[static_cast<size_t>(k)] = exact(std::exp(log_lo_ + step * k));
    }
    low_slope_ = table_.front() / mu_lo_;
}

double LabelCoverage::exact(double mu) const {
    double h = 0.0;
    for (size_t s = 0; s < sizes_.size(); ++s) {
        h += weights_[s] * -std::expm1(-static_cast<double>(sizes_[s]) * mu);
    }
    return h;
}

void label_bin_inputs(
        const std::vector<int64_t>& counts,
        int64_t rows,
        bool frequency_prior,
        const LabelCoverage& coverage,
        std::vector<double>& p,
        std::vector<double>& mu) {
    p.assign(counts.size(), 0.0);
    mu.assign(counts.size(), 0.0);
    int64_t present = 0;
    double total = 0.0;
    for (const int64_t c : counts) {
        FAISS_THROW_IF_NOT_MSG(c >= 0 && c <= rows, "label bins: a label count is outside [0, rows]");
        if (c > 0) {
            ++present;
            total += static_cast<double>(c);
        }
    }
    if (present == 0) return;
    const double cap = std::max(coverage.saturation_mu(), std::log(static_cast<double>(rows)) + 1.0);
    for (size_t l = 0; l < counts.size(); ++l) {
        const int64_t c = counts[l];
        if (c == 0) continue;
        mu[l] = c == rows ? cap : -std::log1p(-static_cast<double>(c) / static_cast<double>(rows));
        p[l] = frequency_prior ? static_cast<double>(c) / total : 1.0 / static_cast<double>(present);
    }
}

double label_bin_objective(
        const std::vector<uint32_t>& label_to_bin,
        const std::vector<double>& p,
        const std::vector<double>& mu,
        int bins,
        const LabelCoverage& coverage) {
    FAISS_THROW_IF_NOT_MSG(
            bins > 0 && label_to_bin.size() == p.size() && p.size() == mu.size(),
            "label_bin_objective: the table, p and mu need one entry per label");
    std::vector<double> bin_p(static_cast<size_t>(bins), 0.0), bin_mu(static_cast<size_t>(bins), 0.0);
    double labels = 0.0;
    for (size_t l = 0; l < p.size(); ++l) {
        FAISS_THROW_IF_NOT_MSG(label_to_bin[l] < static_cast<uint32_t>(bins), "label_bin_objective: bin out of range");
        bin_p[label_to_bin[l]] += p[l];
        bin_mu[label_to_bin[l]] += mu[l];
        labels += p[l] * coverage(mu[l]);
    }
    double binned = 0.0;
    for (size_t b = 0; b < bin_p.size(); ++b) binned += bin_p[b] * coverage(bin_mu[b]);
    return binned - labels;
}

namespace {

// One stage of the interval DP: cur[j] = min over i in [opt_lo, j - 1] of
// prev[i] + (sp[j] - sp[i]) H(sm[j] - sm[i]) for every j in [lo, hi], and
// split[j] = the smallest such i. Divide and conquer over j, assuming the
// best split is monotone in j. The tasks of one recursion level are
// independent (distinct j, bounds from the level above); their candidates
// are cut into chunks fixed by kChunkCandidates alone, and each task reduces
// its chunks in order, so every thread count picks the split of a scan in
// order: the smallest i of the least cost.
void interval_dp_stage(
        const std::vector<double>& sp,
        const std::vector<double>& sm,
        const LabelCoverage& h,
        const std::vector<double>& prev,
        size_t lo,
        size_t hi,
        size_t opt_lo,
        std::vector<double>& cur,
        uint32_t* split) {
    struct Task {
        size_t lo, hi, opt_lo, opt_hi;
    };
    struct Chunk {
        size_t task, begin, end; // candidates [begin, end)
        double best;
        size_t arg;
    };
    std::vector<Task> level{{lo, hi, opt_lo, hi - 1}};
    std::vector<Task> next;
    std::vector<Chunk> chunks;
    std::vector<size_t> best_split;
    while (!level.empty()) {
        chunks.clear();
        size_t work = 0;
        for (size_t t = 0; t < level.size(); ++t) {
            const Task& task = level[t];
            const size_t j = task.lo + (task.hi - task.lo) / 2;
            const size_t end = std::min(task.opt_hi, j - 1) + 1; // > task.opt_lo
            for (size_t b = task.opt_lo; b < end; b += kChunkCandidates) {
                chunks.push_back({t, b, std::min(b + kChunkCandidates, end), 0.0, 0});
            }
            work += end - task.opt_lo;
        }
        const int64_t count = static_cast<int64_t>(chunks.size());
#pragma omp parallel for schedule(dynamic) if (count > 1 && work >= kParallelWork)
        for (int64_t c = 0; c < count; ++c) {
            Chunk& chunk = chunks[static_cast<size_t>(c)];
            const Task& task = level[chunk.task];
            const size_t j = task.lo + (task.hi - task.lo) / 2;
            double best = std::numeric_limits<double>::infinity();
            size_t arg = chunk.begin;
            for (size_t i = chunk.begin; i < chunk.end; ++i) {
                const double cost = prev[i] + (sp[j] - sp[i]) * h(sm[j] - sm[i]);
                if (cost < best) {
                    best = cost;
                    arg = i;
                }
            }
            chunk.best = best;
            chunk.arg = arg;
        }
        // The chunks of a task are consecutive and in order of candidates.
        best_split.assign(level.size(), 0);
        for (size_t c = 0; c < chunks.size();) {
            const size_t t = chunks[c].task;
            double best = chunks[c].best;
            size_t arg = chunks[c].arg;
            for (++c; c < chunks.size() && chunks[c].task == t; ++c) {
                if (chunks[c].best < best) {
                    best = chunks[c].best;
                    arg = chunks[c].arg;
                }
            }
            const Task& task = level[t];
            const size_t j = task.lo + (task.hi - task.lo) / 2;
            cur[j] = best;
            if (split != nullptr) split[j] = static_cast<uint32_t>(arg);
            best_split[t] = arg;
        }
        next.clear();
        for (size_t t = 0; t < level.size(); ++t) {
            const Task& task = level[t];
            const size_t j = task.lo + (task.hi - task.lo) / 2;
            if (task.lo < j) next.push_back({task.lo, j - 1, task.opt_lo, best_split[t]});
            if (j < task.hi) next.push_back({j + 1, task.hi, best_split[t], task.opt_hi});
        }
        level.swap(next);
    }
}

} // namespace

LabelBinTable assign_label_bins(
        const std::vector<double>& p,
        const std::vector<double>& mu,
        int bins,
        const LabelCoverage& coverage,
        size_t max_split_entries) {
    FAISS_THROW_IF_NOT_MSG(bins > 0, "label bins must be > 0");
    FAISS_THROW_IF_NOT_MSG(p.size() == mu.size(), "label bins: p and mu need one entry per label");
    FAISS_THROW_IF_NOT_MSG(
            p.size() < std::numeric_limits<uint32_t>::max(), "label bins: too many labels");
    const size_t num_labels = p.size();
    std::vector<uint32_t> order;
    for (size_t l = 0; l < num_labels; ++l) {
        FAISS_THROW_IF_NOT_MSG(
                std::isfinite(p[l]) && std::isfinite(mu[l]) && p[l] >= 0.0 && mu[l] >= 0.0,
                "label bins: p and mu must be finite and >= 0");
        if (mu[l] > 0.0) order.push_back(static_cast<uint32_t>(l));
    }
    LabelBinTable result;
    result.label_to_bin.assign(num_labels, 0);
    const size_t present = order.size();
    if (present == 0) {
        for (size_t l = 0; l < num_labels; ++l) result.label_to_bin[l] = static_cast<uint32_t>(l % bins);
        return result;
    }
    std::sort(order.begin(), order.end(), [&](uint32_t a, uint32_t b) {
        return mu[a] != mu[b] ? mu[a] > mu[b] : a < b;
    });
    // Prefix sums over the sorted labels.
    std::vector<double> sp(present + 1, 0.0), sm(present + 1, 0.0);
    for (size_t r = 0; r < present; ++r) {
        sp[r + 1] = sp[r] + p[order[r]];
        sm[r + 1] = sm[r] + mu[order[r]];
    }

    // Stage b (1..K) puts the first j labels into b non-empty intervals; it
    // needs j in [b, present - (K - b)] (room for the stages after it), and
    // the last stage j == present only.
    const size_t stages = std::min(static_cast<size_t>(bins), present);
    const size_t stride = present + 1;
    const double inf = std::numeric_limits<double>::infinity();
    std::vector<double> prev(stride, inf), cur(stride, inf);
    prev[0] = 0.0;
    auto run_stage = [&](size_t b, uint32_t* split) {
        std::fill(cur.begin(), cur.end(), inf);
        const size_t hi = present - (stages - b);
        const size_t lo = b == stages ? present : b;
        interval_dp_stage(sp, sm, coverage, prev, lo, hi, b - 1, cur, split);
        prev.swap(cur);
    };
    // Segments of `segment` stages; with more than one, the splits of a
    // segment are recomputed from the DP values saved before it.
    size_t segment = stages;
    if (stages * stride > (max_split_entries == 0 ? kMaxLabelBinSplitEntries : max_split_entries)) {
        segment = static_cast<size_t>(std::ceil(std::sqrt(static_cast<double>(stages))));
    }
    const size_t segments = (stages + segment - 1) / segment;
    std::vector<uint32_t> splits(segment * stride);
    std::vector<std::vector<double>> checkpoints;
    for (size_t s = 0; s < segments; ++s) {
        const size_t first = s * segment + 1, last = std::min((s + 1) * segment, stages);
        if (segments > 1) checkpoints.push_back(prev);
        for (size_t b = first; b <= last; ++b) {
            run_stage(b, segments == 1 ? &splits[(b - first) * stride] : nullptr);
        }
    }
    // Walk the splits back from the full prefix.
    size_t j = present;
    for (size_t s = segments; s-- > 0;) {
        const size_t first = s * segment + 1, last = std::min((s + 1) * segment, stages);
        if (segments > 1) {
            prev = checkpoints[s];
            for (size_t b = first; b <= last; ++b) run_stage(b, &splits[(b - first) * stride]);
        }
        for (size_t b = last; b >= first; --b) {
            const size_t i = splits[(b - first) * stride + j];
            for (size_t r = i; r < j; ++r) result.label_to_bin[order[r]] = static_cast<uint32_t>(b - 1);
            j = i;
        }
    }
    FAISS_THROW_IF_NOT_MSG(j == 0, "label bins: internal error in the DP");

    // The labels of no row.
    if (present < static_cast<size_t>(bins)) {
        size_t next_bin = stages;
        for (size_t l = 0; l < num_labels; ++l) {
            if (mu[l] > 0.0) continue;
            result.label_to_bin[l] = static_cast<uint32_t>(next_bin);
            next_bin = next_bin + 1 == static_cast<size_t>(bins) ? stages : next_bin + 1;
        }
    } else {
        std::vector<double> bin_mu(static_cast<size_t>(bins), 0.0);
        for (size_t l = 0; l < num_labels; ++l) bin_mu[result.label_to_bin[l]] += mu[l];
        const uint32_t lightest =
                static_cast<uint32_t>(std::min_element(bin_mu.begin(), bin_mu.end()) - bin_mu.begin());
        for (size_t l = 0; l < num_labels; ++l) {
            if (!(mu[l] > 0.0)) result.label_to_bin[l] = lightest;
        }
    }
    result.nonempty_bins = static_cast<int>(stages);
    result.objective = label_bin_objective(result.label_to_bin, p, mu, bins, coverage);
    return result;
}

LabelBinTable train_label_bins(
        const std::vector<int64_t>& counts,
        int64_t rows,
        int bins,
        bool frequency_prior,
        const LabelCoverage& coverage) {
    std::vector<double> p, mu;
    label_bin_inputs(counts, rows, frequency_prior, coverage, p, mu);
    return assign_label_bins(p, mu, bins, coverage);
}

} // namespace bfct_binning
} // namespace faiss
