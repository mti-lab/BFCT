/*
 * Copyright (c) 2026 The BFCT Authors.
 *
 * This source code is licensed under the MIT license found in the
 * LICENSE file in the root directory of this source tree.
 */

#include <faiss/IndexBFCTPreTransform.h>

#include <vector>

#include <faiss/impl/FaissAssert.h>

namespace faiss {

IndexBFCTPreTransform::IndexBFCTPreTransform(
        std::unique_ptr<VectorTransform> transform_in,
        std::unique_ptr<IndexBFCT> index_in)
        : transform(std::move(transform_in)), index(std::move(index_in)) {
    FAISS_THROW_IF_NOT_MSG(index != nullptr, "IndexBFCTPreTransform needs an index");
    if (transform) {
        FAISS_THROW_IF_NOT_MSG(transform->is_trained, "IndexBFCTPreTransform needs a trained transform");
        FAISS_THROW_IF_NOT_FMT(
                transform->d_out == index->d,
                "the transform yields %d dimensions, the index has %d",
                transform->d_out,
                index->d);
    }
}

BFCTRotation IndexBFCTPreTransform::resolve_rotation(BFCTRotation kind, int d) {
    if (kind != BFCTRotation::Auto) return kind;
    const bool power_of_2 = d > 0 && (d & (d - 1)) == 0;
    return power_of_2 ? BFCTRotation::Hadamard : BFCTRotation::Dense;
}

std::unique_ptr<VectorTransform> IndexBFCTPreTransform::make_rotation(BFCTRotation kind, int d, uint32_t seed) {
    FAISS_THROW_IF_NOT_MSG(d > 0, "make_rotation needs d > 0");
    if (resolve_rotation(kind, d) == BFCTRotation::Hadamard) {
        return std::make_unique<HadamardRotation>(d, seed);
    }
    auto dense = std::make_unique<RandomRotationMatrix>(d, d);
    dense->init(static_cast<int>(seed));
    return dense;
}

int IndexBFCTPreTransform::rotated_dim(BFCTRotation kind, int d) {
    FAISS_THROW_IF_NOT_MSG(d > 0, "rotated_dim needs d > 0");
    if (resolve_rotation(kind, d) != BFCTRotation::Hadamard) return d;
    // The power of 2 must fit in an int (doubling past 2^30 would overflow).
    FAISS_THROW_IF_NOT_MSG(d <= (1 << 30), "rotated_dim: d is too large for a Hadamard rotation");
    int padded = 1;
    while (padded < d) padded *= 2;
    return padded;
}

BFCTPartialPlan IndexBFCTPreTransform::auto_partial_plan(int d, BFCTLeafCodec codec) {
    BFCTPartialPlan plan;
    // Decided on the dimension the leaf scan works in, which is the rotated
    // one: whether the rejection pays depends on the dimension of the scored
    // vectors. The rotation is resolved first so that the decision sees its
    // padding (none for Auto today, which never pads).
    const BFCTRotation rotation = resolve_rotation(BFCTRotation::Auto, d);
    const int rotated = rotated_dim(rotation, d);
    plan.rotate = bfct_auto_partial(rotated, codec);
    plan.index_dim = plan.rotate ? rotated : d;
    if (plan.rotate) {
        plan.rotation = rotation;
        plan.partial_dims = bfct_auto_partial_dims(rotated, codec);
    }
    return plan;
}

std::unique_ptr<IndexBFCTPreTransform> IndexBFCTPreTransform::make_auto(
        int d,
        MetricType metric,
        const BFCTBuildParams& params,
        const BFCTAttributeSchema& schema,
        uint32_t seed) {
    const BFCTPartialPlan plan = auto_partial_plan(d, params.leaf_codec);
    BFCTBuildParams resolved = params;
    resolved.experimental.partial_dims = plan.partial_dims;
    // The rotation's output dimension (d today: Auto picks Hadamard only for
    // a power of 2).
    auto index = std::make_unique<IndexBFCT>(plan.index_dim, metric, resolved, schema);
    std::unique_ptr<VectorTransform> rotation;
    if (plan.rotate) rotation = make_rotation(plan.rotation, d, seed);
    return std::make_unique<IndexBFCTPreTransform>(std::move(rotation), std::move(index));
}

const float* IndexBFCTPreTransform::transformed(idx_t n, const float* x, std::vector<float>& buffer) const {
    if (!transform || n == 0) return x;
    buffer.resize(static_cast<size_t>(n) * static_cast<size_t>(transform->d_out));
    transform->apply_noalloc(n, x, buffer.data());
    return buffer.data();
}

void IndexBFCTPreTransform::build(idx_t n, const float* x, const float* num_attrs, const uint64_t* cat_masks) {
    std::vector<float> buffer;
    index->build(n, transformed(n, x, buffer), num_attrs, cat_masks);
}

idx_t IndexBFCTPreTransform::add_vector(const float* x, const float* num_attrs, const uint64_t* cat_masks) {
    // Reused across calls, as in the searches: a caller that inserts one vector
    // per call allocates nothing per insert.
    // It holds a single vector, so it never grows large.
    thread_local std::vector<float> buffer;
    return index->add_vector(transformed(1, x, buffer), num_attrs, cat_masks);
}

void IndexBFCTPreTransform::add_vectors(
        idx_t n,
        const float* x,
        const float* num_attrs,
        const uint64_t* cat_masks,
        idx_t* out_ids) {
    std::vector<float> buffer;
    index->add_vectors(n, transformed(n, x, buffer), num_attrs, cat_masks, out_ids);
}

void IndexBFCTPreTransform::attach_base_vectors(idx_t n, const float* x) {
    std::vector<float> buffer;
    index->attach_base_vectors(n, transformed(n, x, buffer));
}

void IndexBFCTPreTransform::search_bfct_hybrid(
        idx_t n,
        const float* x,
        idx_t k,
        float* distances,
        idx_t* labels,
        const BFCTDNFPredicate* const* predicates,
        size_t predicate_count,
        const BFCTSearchParams& params,
        BFCTSearchStats* stats) const {
    // Reused across calls: a caller that searches one query per call allocates
    // nothing per query.
    thread_local std::vector<float> buffer;
    index->search_bfct_hybrid(
            n, transformed(n, x, buffer), k, distances, labels, predicates, predicate_count, params, stats);
}

void IndexBFCTPreTransform::search(
        idx_t n,
        const float* x,
        idx_t k,
        float* distances,
        idx_t* labels,
        const SearchParameters* params) const {
    thread_local std::vector<float> buffer;
    index->search(n, transformed(n, x, buffer), k, distances, labels, params);
}

void IndexBFCTPreTransform::reconstruct(idx_t key, float* recons) const {
    if (!transform) {
        index->reconstruct(key, recons);
        return;
    }
    std::vector<float> stored(static_cast<size_t>(index->d));
    index->reconstruct(key, stored.data());
    transform->reverse_transform(1, stored.data(), recons);
}

} // namespace faiss
