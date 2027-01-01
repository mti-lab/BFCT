/*
 * Copyright (c) 2026 The BFCT Authors.
 *
 * This source code is licensed under the MIT license found in the
 * LICENSE file in the root directory of this source tree.
 */

#ifndef FAISS_INDEX_BFCT_PRE_TRANSFORM_H
#define FAISS_INDEX_BFCT_PRE_TRANSFORM_H

#include <cstdint>
#include <memory>

#include <faiss/IndexBFCT.h>
#include <faiss/VectorTransform.h>

namespace faiss {

/// Random rotations for IndexBFCTPreTransform::make_rotation.
enum class BFCTRotation {
    // HadamardRotation: three rounds of random signs and the fast
    // Walsh-Hadamard transform, O(d log d) per vector. Zero-pads d to the next
    // power of 2, so only a power of 2 keeps the index dimension.
    Hadamard,
    // RandomRotationMatrix: a dense random orthogonal d x d matrix, O(d^2).
    Dense,
    // Hadamard when d is a power of 2, otherwise Dense (which keeps d).
    Auto,
};

/// The automatic settings of the partial-dimension rejection for vectors of
/// d dimensions (IndexBFCTPreTransform::auto_partial_plan; PartialRejection.h).
struct BFCTPartialPlan {
    // bfct_auto_partial(index_dim, codec) on the dimension the rotation would
    // give: rotate and keep partial norms.
    bool rotate = false;
    // The rotation when `rotate`: resolve_rotation(Auto, d), so Hadamard only
    // for a power of 2 (and the index keeps d dimensions either way today).
    BFCTRotation rotation = BFCTRotation::Dense;
    // The dimension of the index: rotated_dim(rotation, d) when `rotate`, else d.
    int index_dim = 0;
    int partial_dims = 0; // bfct_auto_partial_dims(index_dim, codec), 0 unless `rotate`
};

/** An IndexBFCT whose vectors pass through a VectorTransform first, the way
 * IndexPreTransform does for a plain faiss Index. BFCT itself knows nothing
 * of the transform: the wrapper applies it to every vector of the calls that
 * take vectors (build, add, attach_base_vectors, the searches) and hands the
 * result to the index, which works in the transformed space throughout
 * (centroids, SQ8 parameters, distances). Everything else (attributes,
 * deletes, statistics, set_* and write / read) is the index's own, through
 * bfct().
 *
 * Meant for the orthogonal random rotations of make_rotation, which keep
 * inner products and L2 distances, so the results are those of the original
 * vectors and only the index structure changes; together with
 * IndexBFCT::set_partial_dims and BFCTSearchParams::experimental.partial_reject they make
 * the partial-dimension rejection effective. A null
 * transform is the identity: the wrapper then only forwards.
 *
 * The transform is not part of BFCT's index file: save it with
 * write_VectorTransform (faiss/index_io.h) next to the index.
 */
struct IndexBFCTPreTransform {
    std::unique_ptr<VectorTransform> transform; // null: identity
    std::unique_ptr<IndexBFCT> index;

    // The transform must be trained and map transform->d_in dimensions to
    // index->d; the wrapper owns both.
    IndexBFCTPreTransform(std::unique_ptr<VectorTransform> transform, std::unique_ptr<IndexBFCT> index);

    // A random orthogonal rotation of d-dimensional vectors, seeded (the same
    // seed gives the same rotation). Its d_out is the dimension of the index.
    static std::unique_ptr<VectorTransform> make_rotation(BFCTRotation kind, int d, uint32_t seed);
    // The kind make_rotation draws for `kind` and d: Auto becomes Hadamard
    // when d is a power of 2 and Dense otherwise; the others stay.
    static BFCTRotation resolve_rotation(BFCTRotation kind, int d);
    // The dimension make_rotation(kind, d, ...) yields, that is the index's:
    // the next power of 2 for Hadamard (zero padding), d for Dense. A Hadamard
    // rotation of more than 2^30 dimensions throws (its output would not fit in
    // an int).
    static int rotated_dim(BFCTRotation kind, int d);
    // The automatic settings for vectors of d dimensions and leaves of `codec`.
    // The rotation (Auto) is resolved first; the partial norms and the
    // rotation are then kept only if bfct_auto_partial holds for the dimension
    // that rotation gives (the one the leaf scan scores), with the prefix of
    // bfct_auto_partial_dims on it; otherwise neither, and the index keeps d
    // dimensions. The rotation serves only the rejection, so it goes with the
    // partial norms.
    static BFCTPartialPlan auto_partial_plan(int d, BFCTLeafCodec codec);
    // An empty index with the automatic settings: an IndexBFCT of
    // auto_partial_plan(d, params.leaf_codec)'s dimension, with `params` and
    // `schema` and the plan's partial dims (in place of
    // params.experimental.partial_dims), behind its rotation (drawn with
    // `seed`) or none. The searches reject by default
    // (BFCTSearchParams::experimental.partial_reject Auto).
    static std::unique_ptr<IndexBFCTPreTransform> make_auto(
            int d,
            MetricType metric,
            const BFCTBuildParams& params,
            const BFCTAttributeSchema& schema,
            uint32_t seed);

    // The dimension of the caller's vectors (index->d without a transform).
    int d_in() const {
        return transform ? transform->d_in : index->d;
    }

    IndexBFCT& bfct() {
        return *index;
    }
    const IndexBFCT& bfct() const {
        return *index;
    }

    // IndexBFCT's calls that take vectors, which take d_in() floats per vector
    // here. Batches are transformed into one temporary array first.
    void build(idx_t n, const float* x, const float* num_attrs, const uint64_t* cat_masks);
    idx_t add_vector(const float* x, const float* num_attrs, const uint64_t* cat_masks);
    void add_vectors(
            idx_t n,
            const float* x,
            const float* num_attrs,
            const uint64_t* cat_masks,
            idx_t* out_ids = nullptr);
    void attach_base_vectors(idx_t n, const float* x);
    void search_bfct_hybrid(
            idx_t n,
            const float* x,
            idx_t k,
            float* distances,
            idx_t* labels,
            const BFCTDNFPredicate* const* predicates,
            size_t predicate_count,
            const BFCTSearchParams& params,
            BFCTSearchStats* stats = nullptr) const;
    void search(
            idx_t n,
            const float* x,
            idx_t k,
            float* distances,
            idx_t* labels,
            const SearchParameters* params = nullptr) const;
    // The stored vector in the caller's space: needs a transform with a
    // reverse_transform (RandomRotationMatrix has one, HadamardRotation not).
    void reconstruct(idx_t key, float* recons) const;

private:
    // `x` itself without a transform, else its transform in `buffer`.
    const float* transformed(idx_t n, const float* x, std::vector<float>& buffer) const;
};

} // namespace faiss

#endif // FAISS_INDEX_BFCT_PRE_TRANSFORM_H
