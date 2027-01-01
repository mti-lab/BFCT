/*
 * Copyright (c) 2026 The BFCT Authors.
 *
 * This source code is licensed under the MIT license found in the
 * LICENSE file in the root directory of this source tree.
 */

#ifndef FAISS_IMPL_BFCT_TREE_HELPERS_INL_H
#define FAISS_IMPL_BFCT_TREE_HELPERS_INL_H

// Helpers shared by the implementation files of BFCT; not part of its API.

#include <algorithm>
#include <climits>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <numeric>
#include <vector>

#include <faiss/Clustering.h>
#include <faiss/impl/FaissAssert.h>
#include <faiss/impl/bfct/AttributeSchema.h>
#include <faiss/impl/bfct/LeafStorage.h>
#include <faiss/impl/bfct/Tree.h>
#include <faiss/utils/distances.h>
#include <faiss/utils/random.h>

// Force-inlines a function of the search's links path. GCC limits inlining by the
// growth of the translation unit, so whether the links path gets inlined would
// otherwise depend on how much other code shares its file (measured: +4% latency
// at 1% selectivity when the lambda that tests a node stayed a call).
#define BFCT_ALWAYS_INLINE __attribute__((always_inline))

namespace faiss {
namespace bfct_internal {

// Whether `count` entries reach max(min_entries (0: max_leaf_size), entries / divisor).
// A divisor of 0 never does: BFCTIPUpdatePolicy turns the repair off with it.
inline bool ip_repair_due(int64_t count, int32_t min_entries, int32_t divisor, int64_t entries, int max_leaf_size) {
    if (divisor == 0) {
        return false;
    }
    return count >= std::max<int64_t>(min_entries > 0 ? min_entries : max_leaf_size, entries / divisor);
}

// ln|x| as the norm rules use it. A zero vector counts as a very small norm.
inline double ip_log_norm(float norm) {
    return std::log(std::max<double>(norm, 1e-12));
}

// Step of an entry in a norm split: counted down from the node's largest ln(norm),
// the last group taking the rest.
inline int ip_norm_step(double log_norm_max, double ln_norm, int K) {
    return static_cast<int>(std::min<double>(std::floor((log_norm_max - ln_norm) / kBFCTIPNormStep), K - 1));
}

// The ln(norm) range of a set of entries: what the norm rules of a node depend on.
struct IPNormRange {
    double lo = HUGE_VAL;
    double hi = -HUGE_VAL;

    void add(double ln_norm) {
        lo = std::min(lo, ln_norm);
        hi = std::max(hi, ln_norm);
    }

    // The ceiling of a capped subtree holding these entries. A capped subtree holds one norm step, so
    // only an entry that would widen it beyond the step counts, and norms equal up
    // to rounding never trigger a rebuild. The entries it already holds stay below
    // it even when they span more than a step: a leaf too small to split can.
    float ceiling() const {
        return static_cast<float>(std::max(hi, lo + kBFCTIPNormStep));
    }

    // Whether a node with these entries splits by norm: at
    // depth 1 in a build or a leaf split, at any depth in a capped subtree rebuild.
    // Never with the trees of BFCT_IP_TREE that leave out the norm steps (Thresholds.h).
    bool splits_by_norm(int depth, bool rebuild) const {
        return detail::kBFCTIPTree == detail::kBFCTIPTreeCapped && (rebuild || depth == 1) &&
                hi - lo > kBFCTIPNormStep;
    }
};

// An entry scaled to unit norm, given its norm. A zero entry stays zero.
inline void ip_unit_vector(const float* x, float norm, int d, float* unit) {
    const float inv = norm > 0.0f ? 1.0f / norm : 0.0f;
    for (int j = 0; j < d; ++j) {
        unit[j] = x[j] * inv;
    }
}

// ln|x| of a stored entry, the value add_vector compared with the capped subtree's ceiling.
inline float ip_stored_ln_norm(const float* x, int d) {
    return static_cast<float>(ip_log_norm(std::sqrt(fvec_norm_L2sqr(x, d))));
}

// The largest squared norm an entry of an L2 index may have. Every k-means centroid
// is an average of entries, so |c| <= max |x| and |x - c|^2 <= 4 max |x|^2: with
// max |x|^2 <= FLT_MAX / 8 every distance of the assignment and of the leaf scan
// stays finite, with a factor of two left for rounding. A distance that overflowed
// to +inf for every centroid would leave an entry without a cluster (label -1),
// which faiss's compute_centroids rejects inside an OpenMP region (std::terminate).
constexpr float kL2MaxSquaredNorm = std::numeric_limits<float>::max() / 8;

// Throws unless each of the n entries x has a squared norm of at most
// kL2MaxSquaredNorm: no NaN or infinite coordinate, and no coordinates so large
// that an L2 distance would overflow. Nothing has changed yet when it throws:
// callers (build, add_vector, add_vectors of an L2 index) run it before any update.
inline void check_l2_vectors(idx_t n, const float* x, int d) {
    bool bounded = true;
#pragma omp parallel for reduction(&& : bounded) if (n > 1024)
    for (idx_t i = 0; i < n; ++i) {
        const float norm2 = fvec_norm_L2sqr(x + static_cast<size_t>(i) * static_cast<size_t>(d), d);
        bounded = bounded && norm2 <= kL2MaxSquaredNorm; // false for NaN as well
    }
    FAISS_THROW_IF_NOT_MSG(bounded, "BFCT requires finite vectors (with L2, a squared norm of at most FLT_MAX / 8)");
}

// |x| per entry; throws on an entry whose squared norm is not finite (a NaN or
// infinite coordinate, or an overflow), which the norm rules and sigma_u cannot
// use. No entry is changed by a throw: callers run this before any update.
inline std::vector<float> ip_vector_norms(idx_t n, const float* x, int d) {
    std::vector<float> norms(static_cast<size_t>(n));
    bool finite = true;
#pragma omp parallel for reduction(&& : finite) if (n > 1024)
    for (idx_t i = 0; i < n; ++i) {
        const float norm2 = fvec_norm_L2sqr(x + static_cast<size_t>(i) * static_cast<size_t>(d), d);
        finite = finite && std::isfinite(norm2);
        norms[static_cast<size_t>(i)] = std::sqrt(norm2);
    }
    FAISS_THROW_IF_NOT_MSG(finite, "The inner-product metric requires vectors with a finite norm");
    return norms;
}

// ip_vector_norms of one entry, without the vector.
inline float ip_vector_norm(const float* x, int d) {
    const float norm2 = fvec_norm_L2sqr(x, d);
    FAISS_THROW_IF_NOT_MSG(std::isfinite(norm2), "The inner-product metric requires vectors with a finite norm");
    return std::sqrt(norm2);
}

inline void check_finite(float value, const char* name) {
    if (!std::isfinite(value)) {
        FAISS_THROW_FMT("%s must be finite", name);
    }
}

inline void set_bit(uint64_t* words, int bit) {
    words[bit >> 6] |= (1ULL << (bit & 63));
}

// Set bits [lo_bit, hi_bit] (inclusive, lo_bit <= hi_bit) of `words` a word at
// a time: the bits of a numerical interval, which may span most of a wide
// attribute (predicate compilation, BFCTDNFBuilder::build).
inline void set_bit_range(uint64_t* words, int lo_bit, int hi_bit) {
    const int word_lo = lo_bit >> 6;
    const int word_hi = hi_bit >> 6;
    const uint64_t lo_mask = ~uint64_t(0) << (lo_bit & 63);
    const uint64_t hi_mask = ~uint64_t(0) >> (63 - (hi_bit & 63));
    if (word_lo == word_hi) {
        words[word_lo] |= lo_mask & hi_mask;
        return;
    }
    words[word_lo] |= lo_mask;
    std::fill(words + word_lo + 1, words + word_hi, ~uint64_t(0));
    words[word_hi] |= hi_mask;
}

inline int lowest_bit(uint64_t word) {
    return __builtin_ctzll(word);
}

// The single mapping of an attribute's bin (or label) `bit` to its coarse
// bit (BFCTAttributeSpec::coarse_*): bit c of the attribute's coarse words
// holds bins [c * coarse_group, min((c + 1) * coarse_group, bit_width)).
// Every writer of coarse words goes through it or the helpers below.
inline int coarse_bit_of(const BFCTAttributeSpec& spec, int bit) {
    return bit / spec.coarse_group;
}

// OR the bits `bits` of attribute word `local` (relative to the attribute's
// first bitmap word) into the attribute's coarse words `out`.
inline void or_coarse_word(const BFCTAttributeSpec& spec, int local, uint64_t bits, uint64_t* out) {
    if (spec.coarse_group == 1) {
        out[local] |= bits; // an exact copy
        return;
    }
    for (; bits != 0; bits &= bits - 1) {
        set_bit(out, coarse_bit_of(spec, 64 * local + lowest_bit(bits)));
    }
}

// The coarse bits [*c_lo, *c_hi] that cover a bin of attribute word `local`.
inline void coarse_bits_of_word(const BFCTAttributeSpec& spec, int local, int* c_lo, int* c_hi) {
    *c_lo = coarse_bit_of(spec, 64 * local);
    *c_hi = coarse_bit_of(spec, std::min(64 * local + 63, spec.bit_width - 1));
}

// Group m entries by their cluster label: entry i joins group labels[i], as the value
// value_of(i). A label outside [0, K) (k-means has none, but the index would be
// corrupted silently) counts as cluster 0.
template <typename ValueOf>
inline auto group_by_label(const idx_t* labels, size_t m, int K, ValueOf&& value_of) {
    std::vector<std::vector<decltype(value_of(size_t(0)))>> groups(static_cast<size_t>(K));
    for (size_t i = 0; i < m; ++i) {
        const idx_t label = labels[i] < 0 || labels[i] >= K ? 0 : labels[i];
        groups[static_cast<size_t>(label)].push_back(value_of(i));
    }
    return groups;
}

// The rows Clustering::train trains on out of n, in the order it copies them: all n
// up to k * max_points_per_centroid, else the first that many of rand_perm(n, seed)
// (faiss's subsample_training_set without use_faster_subsampling). Training on a
// copy of just these rows gives the same centroids as training on all n, without
// copying all n first: the k-means of a node copies at most 4,096 entries, and the
// final assignment reads the others where they are.
inline std::vector<int> kmeans_training_rows(const Clustering& clus, size_t n) {
    FAISS_THROW_IF_NOT_MSG(
            !clus.use_faster_subsampling && clus.seed >= 0 && n <= static_cast<size_t>(INT_MAX),
            "BFCT reproduces only the standard subsampling of a fixed seed");
    const size_t cap = clus.k * static_cast<size_t>(clus.max_points_per_centroid);
    std::vector<int> rows(n);
    if (n > cap) {
        rand_perm(rows.data(), n, clus.seed);
        rows.resize(cap);
    } else {
        std::iota(rows.begin(), rows.end(), 0);
    }
    return rows;
}

// The training sample of `clus` out of n entries (kmeans_training_rows), as the dim
// floats per row that write_row(r, out) writes for entry r: the rows themselves for
// the L2 k-means, their unit vectors for the spherical one.
template <typename WriteRow>
inline std::vector<float> kmeans_training_sample(const Clustering& clus, size_t n, size_t dim, WriteRow&& write_row) {
    const std::vector<int> train_rows = kmeans_training_rows(clus, n);
    const size_t train_count = train_rows.size();
    std::vector<float> sample(train_count * dim);
#pragma omp parallel for if (train_count > 1024)
    for (idx_t i = 0; i < static_cast<idx_t>(train_count); ++i) {
        write_row(static_cast<size_t>(train_rows[static_cast<size_t>(i)]), sample.data() + static_cast<size_t>(i) * dim);
    }
    return sample;
}

// The batches of e-means (bfct_emeans_train) are assigned in parallel above this
// many rows, which the default of assign_to_best_centroid (256) would mostly
// leave on one thread. The batch of a node's full sample (K = 16, 4,096 rows,
// d > 16) has 256 rows for 3 to 5 epochs and 512 from 7 epochs on, and the
// deeper nodes, with fewer rows, have smaller batches (bfct_emeans_recipe).
constexpr idx_t kEmeansParallelMinRows = 16;

// The centroids (k x dim, row-major) a node's k-means trains on `sample`, the
// training sample of `clus` (kmeans_training_sample), for the L2 and the spherical
// k-means alike (clus.spherical):
// * Lloyd: clus.train with an AssignIndex (BFCTL2AssignIndex or
//   BFCTIPAssignIndex), clus.niter iterations;
// * e-means: bfct_emeans_train with clus.niter epochs and the seed of `clus`,
//   so that it trains on the same sample as Lloyd would.
// assign(centroids, k, n, row_of, scores, labels, parallel_min) is the
// assignment of the metric (l2_assign_entries or ip_assign_entries without the
// dimension), which e-means calls once per batch.
template <typename AssignIndex, typename Assign>
inline std::vector<float> train_node_centroids(
        Clustering& clus,
        BFCTKmeansAlgo algo,
        const std::vector<float>& sample,
        size_t dim,
        Assign&& assign) {
    const size_t n = sample.size() / dim;
    if (algo == BFCTKmeansAlgo::Emeans) {
        std::vector<float> centroids(clus.k * dim);
        bfct_emeans_train(
                n, dim, clus.k, sample.data(), clus.niter, clus.seed, clus.spherical,
                [&](const float* const* batch, size_t m, const float* current, idx_t* labels, float* scores) {
                    assign(current, static_cast<idx_t>(clus.k), static_cast<idx_t>(m),
                           [&](idx_t i, float*) { return batch[i]; }, scores, labels, kEmeansParallelMinRows);
                },
                centroids.data());
        return centroids;
    }
    AssignIndex index(static_cast<int>(dim));
    clus.train(static_cast<idx_t>(n), sample.data(), index);
    const float* xb = index.get_xb();
    return std::vector<float>(xb, xb + static_cast<size_t>(index.ntotal) * dim);
}

// The assignment step shared by the L2 and the spherical k-means (BFCTL2AssignIndex
// in Build.cpp, BFCTIPAssignIndex in InnerProduct.cpp): for each of n entries, the
// first of the k centroids with the smallest score(entry, centroid) (Smaller), or
// the largest (!Smaller). Entry i is row_of(i, scratch), where scratch holds dim
// floats of the calling thread. Each entry is computed on its own, so the result
// does not depend on the number of threads. An entry no centroid beats the initial
// +-inf with (a NaN or overflowing score) would keep label -1; the input checks of
// build and add (check_l2_vectors, ip_vector_norms) keep such entries out.
// The entries are split over the threads when there are more than parallel_min.
template <bool Smaller, typename Score, typename RowOf>
inline void assign_to_best_centroid(
        const float* centroids,
        idx_t k,
        size_t dim,
        idx_t n,
        Score&& score,
        RowOf&& row_of,
        float* best_scores,
        idx_t* labels,
        idx_t parallel_min = 256) {
#pragma omp parallel if (n > parallel_min)
    {
        // Kept per thread across calls: the k-means calls this once per
        // iteration (and e-means once per mini-batch), and most rows need no
        // scratch at all (row_of of the L2 k-means returns the entry itself).
        thread_local std::vector<float> scratch;
        if (scratch.size() < dim) scratch.resize(dim);
#pragma omp for
        for (idx_t i = 0; i < n; ++i) {
            const float* entry = row_of(i, scratch.data());
            idx_t best = -1;
            float best_score = Smaller ? HUGE_VALF : -HUGE_VALF;
            for (idx_t centroid_idx = 0; centroid_idx < k; ++centroid_idx) {
                const float s = score(entry, centroids + static_cast<size_t>(centroid_idx) * dim);
                if (Smaller ? s < best_score : s > best_score) {
                    best_score = s;
                    best = centroid_idx;
                }
            }
            best_scores[i] = best_score;
            labels[i] = best;
        }
    }
}

template <typename T>
inline size_t count_nonempty_groups(const std::vector<std::vector<T>>& groups) {
    size_t count = 0;
    for (const std::vector<T>& group : groups) {
        count += group.empty() ? 0 : 1;
    }
    return count;
}

// Pointer to entry `i` of a flat row-major array with `width` columns, or null
// when the schema has no attribute of that kind.
template <typename T>
inline const T* entry_ptr(const T* base, size_t i, size_t width) {
    return (base != nullptr && width > 0) ? base + i * width : nullptr;
}

// Visit the sparse bitmap ((word, bits) pairs, BFCTAttributeSchema::
// for_each_attr_word) of attribute `attr_idx` of entry `i` of a leaf block,
// reading the numerical columns in place. The labels are read from
// `label_rows` (the leaf's label words in the row-major format,
// BFCTLeafStorage::get_label_rows) when given; otherwise the entry's labels
// are gathered first (one binary search per inverted list of the leaf), so a
// caller that visits every entry of a leaf passes label_rows.
template <typename Visit>
inline void for_each_leaf_attr_word(
        const BFCTAttributeSchema& schema,
        const BFCTLeafStorage& leaf,
        size_t i,
        int attr_idx,
        Visit&& visit,
        const uint64_t* label_rows = nullptr) {
    const uint64_t* labels = nullptr;
    if (schema.spec(attr_idx).kind == BFCTAttrKind::Categorical) {
        if (label_rows != nullptr) {
            labels = label_rows + i * leaf.cat_words();
        } else {
            // Reused across calls (no allocation per entry).
            thread_local std::vector<uint64_t> row;
            row.resize(leaf.cat_words());
            leaf.get_attrs(i, nullptr, row.data());
            labels = row.data();
        }
    }
    schema.for_each_attr_word(
            attr_idx,
            [&leaf, i](int slot) { return leaf.numeric_column(static_cast<size_t>(slot))[i]; },
            [labels](int word_idx) { return labels[word_idx]; },
            visit);
}

// The same over every attribute: the whole sparse bitmap of the entry.
template <typename Visit>
inline void for_each_leaf_entry_word(
        const BFCTAttributeSchema& schema,
        const BFCTLeafStorage& leaf,
        size_t i,
        Visit&& visit,
        const uint64_t* label_rows = nullptr) {
    for (size_t attr_idx = 0; attr_idx < schema.size(); ++attr_idx) {
        for_each_leaf_attr_word(schema, leaf, i, static_cast<int>(attr_idx), visit, label_rows);
    }
}

// The label words of every entry of `leaf` (BFCTLeafStorage::get_label_rows)
// in a per-thread buffer, for a caller that visits every entry; null when
// the leaf has no labels. The buffer is valid until the next call on the
// same thread.
inline const uint64_t* gather_leaf_label_rows(const BFCTLeafStorage& leaf) {
    if (leaf.cat_words() == 0 || leaf.empty()) {
        return nullptr;
    }
    thread_local std::vector<uint64_t> rows;
    rows.resize(leaf.size() * leaf.cat_words());
    leaf.get_label_rows(rows.data());
    return rows.data();
}

// The same for an entry in the caller's row-major input format.
template <typename Visit>
inline void for_each_input_attribute_word(
        const BFCTAttributeSchema& schema,
        const float* num_attrs,
        const uint64_t* cat_masks,
        Visit&& visit) {
    schema.for_each_attribute_word(
            [num_attrs](int slot) { return num_attrs[slot]; },
            [cat_masks](int word_idx) { return cat_masks[word_idx]; },
            visit);
}

} // namespace bfct_internal
} // namespace faiss

#endif // FAISS_IMPL_BFCT_TREE_HELPERS_INL_H
