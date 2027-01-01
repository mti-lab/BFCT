/*
 * Copyright (c) 2026 The BFCT Authors.
 *
 * This source code is licensed under the MIT license found in the
 * LICENSE file in the root directory of this source tree.
 */

#ifndef FAISS_IMPL_BFCT_BINNING_H
#define FAISS_IMPL_BFCT_BINNING_H

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <vector>

namespace faiss {
namespace bfct_binning {

/** The edges of an equal-frequency split of `values` into `bins` bins.
 *
 * Returns bins - 1 non-decreasing edges taken from the values; a value v lies
 * in bin "number of edges <= v" (std::upper_bound). One value never spans two
 * bins, so a value held by many rows gets a bin to itself and the rest are
 * split evenly, by the following greedy:
 *
 * - With D <= bins distinct values, every value gets a bin of its own (the
 *   edges are the values from the second on, the last one repeated: those bins
 *   stay empty and the largest value lies in the last bin).
 * - Otherwise the values are taken in increasing order; the current bin is
 *   closed before value v (which becomes an edge) when adding v would pass
 *   the target R / b (rows not yet in a closed bin / bins left, the current
 *   one included) by more than half of v's count, or when exactly as many
 *   distinct values are left as bins after the current one. Every bin is then
 *   non-empty.
 *
 * The result depends only on the multiset of values (not their order nor the
 * thread count). Float values must be finite; -0.0 is taken as +0.0.
 * `nonempty_bins` (optional) receives the number of bins holding a value.
 * Throws when values is empty or bins <= 0.
 */
std::vector<float> train_quantile_edges(std::vector<float> values, int bins, int* nonempty_bins = nullptr);
std::vector<int32_t> train_quantile_edges(std::vector<int32_t> values, int bins, int* nonempty_bins = nullptr);

// --- Label bins ---
//
// The independence model: labels go to the rows independently of the tree.
// Label l of row share pi_l has mu_l = -ln(1 - pi_l), and a bin G of
// mu_G = sum_{l in G} mu_l is absent from a node of n rows with probability
// exp(-n mu_G). With p_l the probability that a query asks for l, the
// expected false-positive node passes of a one-label query are
//
//     J_model = sum_b P_b H(mu_b) - sum_l p_l H(mu_l),
//     H(mu) = sum_u w_u (1 - exp(-n_u mu)),
//
// over the nodes u of the model (every node but the root, w_u = 1).

/** H(mu) of a set of nodes of weight 1, tabulated.
 *
 * The node sizes are aggregated into a histogram, and H is tabulated at
 * kGridPoints points evenly spaced in ln(mu) over [mu_lo, mu_hi] and
 * interpolated linearly between them. mu_hi = 40 / n_min (every node then
 * holds the bin up to exp(-40)): above it H is the total weight. mu_lo =
 * 1e-6 / n_max: below it H is proportional to mu, with the slope that meets
 * the table at mu_lo. The result is a non-decreasing function of mu, and the
 * table depends only on the multiset of node sizes. */
class LabelCoverage {
public:
    static constexpr int kGridPoints = 4096;

    // Sizes <= 0 are skipped; without a positive one H is 0 everywhere.
    explicit LabelCoverage(std::vector<int64_t> node_sizes);

    double operator()(double mu) const {
        if (!(mu > 0.0)) return 0.0;
        if (mu >= mu_hi_) return total_weight_;
        if (mu < mu_lo_) return mu * low_slope_;
        const double x = (std::log(mu) - log_lo_) * inv_step_;
        size_t k = static_cast<size_t>(x);
        if (k > table_.size() - 2) k = table_.size() - 2;
        const double frac = x - static_cast<double>(k);
        return table_[k] + frac * (table_[k + 1] - table_[k]);
    }
    // H summed over the histogram, without the table (for tests).
    double exact(double mu) const;
    // The number of nodes (their total weight).
    double total_weight() const { return total_weight_; }
    // mu_hi: from there on H is the total weight.
    double saturation_mu() const { return mu_hi_; }

private:
    std::vector<int64_t> sizes_;  // distinct node sizes, increasing
    std::vector<double> weights_; // nodes of each size
    std::vector<double> table_;   // H at the grid points
    double total_weight_ = 0.0;
    double mu_lo_ = 0.0, mu_hi_ = 0.0, log_lo_ = 0.0, inv_step_ = 0.0, low_slope_ = 0.0;
};

/** A label -> bin table and what the model says of it. */
struct LabelBinTable {
    std::vector<uint32_t> label_to_bin;
    // Bins holding a label with mu_l > 0 (a label of the build).
    int nonempty_bins = 0;
    // J_model of the table (0 when no label has mu_l > 0).
    double objective = 0.0;
};

/** p_l and mu_l of the labels from their row counts over `rows` rows.
 *
 * mu_l = -ln(1 - counts[l] / rows); a label held by every row gets
 * max(coverage.saturation_mu(), ln(rows) + 1), finite and above every other
 * label's. The prior p is uniform over the labels of count >= 1, or
 * (frequency_prior) proportional to the counts; labels of count 0 get
 * p_l = mu_l = 0. */
void label_bin_inputs(
        const std::vector<int64_t>& counts,
        int64_t rows,
        bool frequency_prior,
        const LabelCoverage& coverage,
        std::vector<double>& p,
        std::vector<double>& mu);

/** J_model of `label_to_bin` (one bin in [0, bins) per label). */
double label_bin_objective(
        const std::vector<uint32_t>& label_to_bin,
        const std::vector<double>& p,
        const std::vector<double>& mu,
        int bins,
        const LabelCoverage& coverage);

/** The label -> bin table: the partition of the
 * labels with mu_l > 0, sorted by (mu_l decreasing, l increasing), into
 * min(bins, those labels) contiguous intervals of least J_model, found by the
 * divide-and-conquer DP (O(bins L log L) evaluations of H; ties take the
 * smallest split, so the table is deterministic and does not depend on the
 * thread count). Interval k (in that order) is bin k. The DP assumes that the
 * best split is monotone in the prefix length, which holds when H is linear;
 * for a saturating H it is not guaranteed.
 *
 * The labels with mu_l == 0 go, in increasing order, round-robin into the
 * bins left empty when there are fewer labels with mu_l > 0 than bins, and
 * otherwise into the bin of least mu_b (the smallest on ties): they do not
 * change J_model. Without a label of mu_l > 0, label l goes to bin l % bins.
 *
 * Above `max_split_entries` (stages x labels; 0: kMaxLabelBinSplitEntries)
 * the DP keeps the splits of about sqrt(stages) stages at a time and
 * recomputes them from checkpoints of its values: twice the evaluations, the
 * same table.
 */
constexpr size_t kMaxLabelBinSplitEntries = size_t(1) << 24;
LabelBinTable assign_label_bins(
        const std::vector<double>& p,
        const std::vector<double>& mu,
        int bins,
        const LabelCoverage& coverage,
        size_t max_split_entries = 0);

/** label_bin_inputs then assign_label_bins. */
LabelBinTable train_label_bins(
        const std::vector<int64_t>& counts,
        int64_t rows,
        int bins,
        bool frequency_prior,
        const LabelCoverage& coverage);

} // namespace bfct_binning
} // namespace faiss

#endif // FAISS_IMPL_BFCT_BINNING_H
