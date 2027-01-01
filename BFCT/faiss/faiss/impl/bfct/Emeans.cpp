/*
 * Copyright (c) Meta Platforms, Inc. and affiliates.
 * Copyright (c) 2026 The BFCT Authors.
 *
 * This source code is licensed under the MIT license found in the
 * LICENSE file in the root directory of this source tree.
 */

#include <faiss/impl/bfct/Emeans.h>

#include <algorithm>
#include <cmath>
#include <limits>
#include <numeric>
#include <random>
#include <vector>

#include <faiss/impl/FaissAssert.h>
#include <faiss/utils/random.h>

namespace faiss {
namespace bfct_internal {

namespace {

// The constants of contrib/e_means/base.py (the same names without the leading
// underscore).
constexpr double kAlphaMinFactor = 0.1;
constexpr int kCheckUnusedEvery = 5;
constexpr float kInitUsage = 1.0f / 65536.0f; // 2**-16
constexpr float kSplitEpsilon = 1e-4f;
constexpr float kUnusedThreshold = 0.1f;
constexpr size_t kNoRevivalMaxD = 2;
constexpr size_t kAutoQualityMaxD = 16;

// batch = C * k^a_k * n^a_n * T^a_T, rounded to a power of 2.
struct BatchLaw {
    double coefficient, k_exp, n_exp, t_exp;
};
constexpr BatchLaw kThroughputLaw{0.035134, 0.134749, 0.876473, 0.813344};
constexpr BatchLaw kQualityLaw{0.00439175, 0.134749, 0.876473, 0.813344};
// alpha0 = C * k^a_k * B^a_B * n^a_n * T^a_T, clamped to [1e-4, 1].
constexpr double kAlphaLaw[5] = {0.8244, -0.4617, 0.9003, -0.4498, -0.1057};

size_t round_power_of_two(double value) {
    if (value <= 1) return 1;
    const size_t low = size_t(1) << static_cast<int>(std::floor(std::log2(value)));
    const size_t high = 2 * low;
    return value / static_cast<double>(low) < static_cast<double>(high) / value ? low : high;
}

double scheduled_alpha(double alpha0, size_t step, size_t total_steps) {
    const double fraction =
            static_cast<double>(std::min(step, total_steps)) / static_cast<double>(std::max<size_t>(1, total_steps));
    const double cosine = 0.5 * (1.0 + std::cos(M_PI * fraction));
    return alpha0 * (kAlphaMinFactor + (1.0 - kAlphaMinFactor) * cosine);
}

// base.py, _epoch_seed: (seed * 1000003 + epoch) % 2**32.
int64_t epoch_seed(int64_t seed, int64_t epoch) {
    const int64_t m = int64_t(1) << 32;
    return (((seed * 1000003 + epoch) % m) + m) % m;
}

// Zero-preserving projection to the unit sphere (e_means_spherical.normalize_into):
// prescaled by the largest |coordinate|, so that the norm cannot overflow.
// It normalizes the cluster positions, which are no unit vectors, and follows the
// reference step by step so that the port can be compared with it. The entries of the inner-product
// index, the rows e-means trains on, are made unit vectors before that, by
// ip_unit_vector from their stored norms; the two never normalize the same vector.
void normalize_rows(const float* src, float* dst, size_t rows, size_t d) {
    for (size_t i = 0; i < rows; ++i) {
        const float* s = src + i * d;
        float* t = dst + i * d;
        float maximum = 0;
        for (size_t j = 0; j < d; ++j) maximum = std::max(maximum, std::fabs(s[j]));
        const float m = maximum > 0 ? maximum : 1.0f;
        float sq = 0;
        for (size_t j = 0; j < d; ++j) {
            t[j] = s[j] / m;
            sq += t[j] * t[j];
        }
        const float norm = std::sqrt(sq);
        const float nrm = norm > 0 ? norm : 1.0f;
        for (size_t j = 0; j < d; ++j) t[j] /= nrm;
    }
}

// The state of one training: the positions c_j and masses N_j of the clusters.
class EmeansState {
   public:
    EmeansState(size_t d, size_t k, bool spherical, int64_t seed)
            : d_(d), k_(k), spherical_(spherical), positions_(k * d), usage_(k, kInitUsage), readout_(k * d),
              split_rng_(static_cast<uint64_t>(seed)) {}

    float* positions() {
        return positions_.data();
    }

    // The centroids the rows are assigned to: the positions, projected to the unit
    // sphere in the spherical mode.
    const float* readout() {
        if (!spherical_) return positions_.data();
        if (!readout_valid_) {
            normalize_rows(positions_.data(), readout_.data(), k_, d_);
            readout_valid_ = true;
        }
        return readout_.data();
    }

    void invalidate_readout() {
        readout_valid_ = false;
    }

    // Algorithm 1, line 8 (e_means.py, _apply_statistics):
    //   N_new = decay * N_j + alpha * n_j
    //   c_new = c_j + (alpha * n_j / N_new) * (s_j / n_j - c_j)
    // for the occupied clusters; the others keep their positions and decay their
    // masses. With alpha == 1 the masses are replaced instead of decayed.
    void apply_statistics(const float* sums, const float* counts, float alpha, float decay, bool replace_usage) {
        const size_t d = d_;
        if (!replace_usage) {
            for (float& u : usage_) u *= decay;
        }
        for (size_t j = 0; j < k_; ++j) {
            if (!(counts[j] > 0)) continue;
            const float retained = replace_usage ? 0.0f : usage_[j];
            const float mass = retained + alpha * counts[j];
            const float weight = alpha * counts[j] / mass;
            float* c = positions_.data() + j * d;
            const float* s = sums + j * d;
            for (size_t t = 0; t < d; ++t) {
                const float mean = s[t] / counts[j];
                c[t] = weight == 1.0f ? mean : c[t] + weight * (mean - c[t]);
            }
            usage_[j] = mass;
        }
    }

    // Algorithm 1, line 9 and Appendix J (e_means.py, _choose_splits and
    // _apply_splits): each cluster whose mass is below tau times the mean takes
    // half of a donor, drawn without replacement in proportion to the masses
    // (Gumbel top-k), as a copy moved by +-1e-4 relative per coordinate.
    size_t revive_unused(float tau) {
        const size_t k = k_, d = d_;
        float total = 0;
        for (float u : usage_) total += u;
        const float threshold = total * tau / static_cast<float>(k);
        std::vector<size_t> unused, donors;
        for (size_t j = 0; j < k; ++j) {
            if (usage_[j] < threshold) {
                unused.push_back(j);
            } else if (usage_[j] > 0) {
                donors.push_back(j);
            }
        }
        const size_t nsplit = std::min(unused.size(), donors.size());
        if (nsplit == 0) return 0;
        // The reference draws one uniform per cluster, donor or not.
        std::vector<double> keys(k, -std::numeric_limits<double>::infinity());
        std::vector<double> uniform(k);
        std::uniform_real_distribution<double> draw(0.0, 1.0);
        for (size_t j = 0; j < k; ++j) uniform[j] = std::max(draw(split_rng_), std::numeric_limits<double>::min());
        // The log of the mass in float32, as np.log of the float32 usage.
        for (size_t j : donors) {
            keys[j] = static_cast<double>(std::log(usage_[j])) - std::log(-std::log(uniform[j]));
        }
        std::vector<size_t> by_key(k);
        std::iota(by_key.begin(), by_key.end(), 0);
        // np.argsort(keys)[-nsplit:][::-1]: the largest keys, ties to the higher index.
        std::stable_sort(by_key.begin(), by_key.end(), [&](size_t a, size_t b) { return keys[a] < keys[b]; });
        std::vector<float> donor(d), child(d);
        for (size_t s = 0; s < nsplit; ++s) {
            const size_t src = by_key[k - 1 - s], dst = unused[s];
            const float* c = positions_.data() + src * d;
            bool collapsed = true;
            for (size_t t = 0; t < d; ++t) {
                const float offset = kSplitEpsilon * (t % 2 == 0 ? 1.0f : -1.0f);
                donor[t] = c[t] * (1.0f - offset);
                child[t] = c[t] * (1.0f + offset);
                collapsed = collapsed && donor[t] == child[t];
            }
            // An identical donor and child (e.g. a zero centroid): move the child's
            // first coordinate to the next float (e_means.py, _separate_splits).
            if (collapsed) {
                float next = std::nextafter(child[0], std::numeric_limits<float>::infinity());
                if (!std::isfinite(next)) next = std::nextafter(child[0], -std::numeric_limits<float>::infinity());
                child[0] = next;
            }
            const float half = usage_[src] / 2.0f;
            usage_[src] = half;
            usage_[dst] = half;
            std::copy(donor.begin(), donor.end(), positions_.data() + src * d);
            std::copy(child.begin(), child.end(), positions_.data() + dst * d);
        }
        return nsplit;
    }

   private:
    size_t d_, k_;
    bool spherical_;
    std::vector<float> positions_, usage_, readout_;
    bool readout_valid_ = false;
    std::mt19937_64 split_rng_;
};

} // namespace

BFCTEmeansRecipe bfct_emeans_recipe(size_t n, size_t k, size_t d, int nepochs) {
    FAISS_THROW_IF_NOT_MSG(n >= 1 && k >= 1 && nepochs >= 1, "e-means needs n >= 1, k >= 1 and nepochs >= 1");
    BFCTEmeansRecipe r;
    const double nn = static_cast<double>(n), kk = static_cast<double>(k), tt = nepochs;
    // The "auto" law (base.py, _resolve_recipe): quality for d <= 16, else throughput,
    // each capped in its own way.
    const bool quality = d <= kAutoQualityMaxD;
    const BatchLaw& law = quality ? kQualityLaw : kThroughputLaw;
    const double raw = law.coefficient * std::pow(kk, law.k_exp) * std::pow(nn, law.n_exp) * std::pow(tt, law.t_exp);
    size_t b = round_power_of_two(raw);
    b = quality ? std::min(b, n / 2) : std::min(b, round_power_of_two(nn / 2));
    r.batch_size = std::max<size_t>(1, std::min(b, n));
    const double a = kAlphaLaw[0] * std::pow(kk, kAlphaLaw[1]) * std::pow(static_cast<double>(r.batch_size), kAlphaLaw[2]) *
                     std::pow(nn, kAlphaLaw[3]) * std::pow(tt, kAlphaLaw[4]);
    r.alpha0 = std::min(std::max(a, 1e-4), 1.0);
    r.unused_threshold = d <= kNoRevivalMaxD ? 0.0 : kUnusedThreshold;
    r.total_steps = (n + r.batch_size - 1) / r.batch_size * static_cast<size_t>(nepochs);
    return r;
}

size_t bfct_emeans_train(
        size_t n,
        size_t d,
        size_t k,
        const float* x,
        int nepochs,
        int64_t seed,
        bool spherical,
        const BFCTEmeansAssign& assign,
        float* centroids) {
    FAISS_THROW_IF_NOT_MSG(d >= 1 && k >= 1 && n >= k, "e-means needs d >= 1 and n >= k >= 1");
    FAISS_THROW_IF_NOT_MSG(n <= static_cast<size_t>(std::numeric_limits<int>::max()), "e-means needs n <= INT_MAX");
    const BFCTEmeansRecipe r = bfct_emeans_recipe(n, k, d, nepochs);
    const size_t B = r.batch_size;
    EmeansState state(d, k, spherical, seed);

    // The initial centroids: k distinct rows (Algorithm 1, line 1).
    std::vector<int> perm(n);
    if (n == k) {
        std::iota(perm.begin(), perm.end(), 0);
    } else {
        rand_perm(perm.data(), n, seed);
    }
    for (size_t j = 0; j < k; ++j) {
        std::copy_n(x + static_cast<size_t>(perm[j]) * d, d, state.positions() + j * d);
    }
    if (spherical) normalize_rows(state.positions(), state.positions(), k, d);

    size_t n_splits = 0;
    std::vector<float> sums(k * d), pass_sums(k * d, 0.0f), counts(k), batch_scores(B);
    std::vector<double> pass_counts(k);
    std::vector<const float*> batch_rows(B);
    std::vector<idx_t> batch_labels(B);
    size_t step = 0;
    for (int epoch = 0; epoch < nepochs; ++epoch) {
        const bool last = epoch == nepochs - 1;
        rand_perm(perm.data(), n, epoch_seed(seed, epoch));
        std::fill(pass_counts.begin(), pass_counts.end(), 0.0);
        for (size_t begin = 0; begin < n; begin += B) {
            const size_t m = std::min(B, n - begin);
            // The batch is assigned against one snapshot of the centroids (lines 6-7).
            for (size_t i = 0; i < m; ++i) batch_rows[i] = x + static_cast<size_t>(perm[begin + i]) * d;
            assign(batch_rows.data(), m, state.readout(), batch_labels.data(), batch_scores.data());
            std::fill(sums.begin(), sums.end(), 0.0f);
            std::fill(counts.begin(), counts.end(), 0.0f);
            for (size_t i = 0; i < m; ++i) {
                const size_t j = static_cast<size_t>(batch_labels[i]);
                FAISS_THROW_IF_NOT_MSG(j < k, "e-means assignment returned no centroid");
                counts[j] += 1.0f;
                float* s = sums.data() + j * d;
                const float* row = batch_rows[i];
                for (size_t c = 0; c < d; ++c) s[c] += row[c];
            }
            for (size_t j = 0; j < k; ++j) pass_counts[j] += counts[j];
            if (last) {
                for (size_t c = 0; c < k * d; ++c) pass_sums[c] += sums[c];
            }
            const double alpha = scheduled_alpha(r.alpha0, step, r.total_steps);
            state.apply_statistics(
                    sums.data(), counts.data(), static_cast<float>(alpha), static_cast<float>(1.0 - alpha), alpha == 1.0);
            if ((step + 1) % kCheckUnusedEvery == 0 && r.unused_threshold > 0) {
                n_splits += state.revive_unused(static_cast<float>(r.unused_threshold));
            }
            state.invalidate_readout();
            ++step;
        }
    }

    // The closing means of the last epoch (Algorithm 1, line 12); a centroid no row
    // was assigned to keeps its position.
    for (size_t j = 0; j < k; ++j) {
        float* out = centroids + j * d;
        if (pass_counts[j] > 0) {
            const float c = static_cast<float>(pass_counts[j]);
            for (size_t t = 0; t < d; ++t) out[t] = pass_sums[j * d + t] / c;
        } else {
            std::copy_n(state.positions() + j * d, d, out);
        }
    }
    if (spherical) normalize_rows(centroids, centroids, k, d);
    return n_splits;
}

} // namespace bfct_internal
} // namespace faiss
