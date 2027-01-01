/*
 * Copyright (c) 2026 The BFCT Authors.
 *
 * This source code is licensed under the MIT license found in the
 * LICENSE file in the root directory of this source tree.
 */

#include <faiss/IndexBFCT.h>

#include <algorithm>
#include <cmath>

#include <faiss/impl/FaissAssert.h>

namespace faiss {

struct IndexBFCT::IndexFieldSync {
    IndexBFCT& index;
    explicit IndexFieldSync(IndexBFCT& index_) : index(index_) {}
    ~IndexFieldSync() {
        index.d = index.tree.d;
        index.ntotal = index.tree.ntotal;
        index.metric_type = index.tree.metric_type;
        index.is_trained = index.tree.is_trained;
    }
};

void BFCTBuildParams::validate(int d, MetricType metric) const {
    // The messages are those of BFCTTree's constructor and setters, which
    // check the same conditions again when the constructor applies them.
    FAISS_THROW_IF_NOT_FMT(d >= 0, "BFCT dimension must be >= 0, got %d", d);
    FAISS_THROW_IF_NOT_MSG(
            metric == METRIC_L2 || metric == METRIC_INNER_PRODUCT,
            "BFCT supports METRIC_L2 and METRIC_INNER_PRODUCT only");
    FAISS_THROW_IF_NOT_FMT(K >= 2, "BFCT branching factor K must be >= 2, got %d", K);
    FAISS_THROW_IF_NOT_FMT(max_leaf_size >= 1, "BFCT max_leaf_size must be >= 1, got %d", max_leaf_size);
    FAISS_THROW_IF_NOT_MSG(
            leaf_codec == BFCTLeafCodec::None || leaf_codec == BFCTLeafCodec::SQ8, "Unknown BFCT leaf codec");
    FAISS_THROW_IF_NOT_MSG(
            kmeans.algo == BFCTKmeansAlgo::Lloyd || kmeans.algo == BFCTKmeansAlgo::Emeans,
            "Unknown BFCT k-means algorithm");
    FAISS_THROW_IF_NOT_MSG(kmeans.niter >= 0, "kmeans_niter must be > 0 (0: the algorithm's default)");
    FAISS_THROW_IF_NOT_MSG(
            experimental.split_factor >= 1.0f && std::isfinite(experimental.split_factor),
            "split_factor must be a finite value >= 1.0");
    FAISS_THROW_IF_NOT_MSG(
            experimental.ip_sigma_sample_ratio > 0.0f && experimental.ip_sigma_sample_ratio <= 1.0f,
            "ip_sigma_sample_ratio must lie in (0, 1]");
    const int d1 = experimental.partial_dims;
    if (d1 != kBFCTPartialDimsAuto) {
        FAISS_THROW_IF_NOT_MSG(d1 >= 0, "partial_dims must be >= 0");
        FAISS_THROW_IF_NOT_MSG(d1 == 0 || leaf_codec == BFCTLeafCodec::SQ8, "partial_dims needs the SQ8 leaf codec");
        FAISS_THROW_IF_NOT_MSG(d1 < d || d1 == 0, "partial_dims must be < d");
    }
}

namespace {
// The dimension, once `params` passed validate(): the tree is a member, so
// the check has to run in its initializer.
int validated_dim(int d, MetricType metric, const BFCTBuildParams& params) {
    params.validate(d, metric);
    return d;
}
} // namespace

IndexBFCT::IndexBFCT(int d, MetricType metric, const BFCTBuildParams& params, const BFCTAttributeSchema& schema)
        : Index(d, metric), tree(validated_dim(d, metric, params), params.K, params.max_leaf_size, metric) {
    // The tree's setters apply the parameters, in the one order that works:
    // the SQ8 codec before the partial norms that live with its codes.
    tree.set_kmeans_niter(params.kmeans.resolved_niter());
    tree.set_kmeans_algo(params.kmeans.algo);
    tree.set_split_factor(params.experimental.split_factor);
    tree.set_ip_sigma_sample_ratio(params.experimental.ip_sigma_sample_ratio);
    if (!schema.empty()) tree.set_schema(schema);
    tree.set_leaf_codec(params.leaf_codec);
    const int d1 = params.experimental.partial_dims;
    const int resolved = d1 == kBFCTPartialDimsAuto ? bfct_auto_partial_dims(d, params.leaf_codec) : d1;
    // 0 is the tree's state already (and the only value an index of d = 0, to
    // be read from a file, can take).
    if (resolved > 0) tree.set_partial_dims(resolved);
    is_trained = tree.is_trained;
}

BFCTBuildParams IndexBFCT::get_build_params() const {
    BFCTBuildParams params;
    params.K = tree.K;
    params.max_leaf_size = tree.max_leaf_size;
    params.leaf_codec = tree.leaf_codec;
    params.kmeans.algo = tree.kmeans_algo;
    params.kmeans.niter = tree.kmeans_niter;
    params.experimental.split_factor = tree.split_factor;
    params.experimental.ip_sigma_sample_ratio = tree.ip_sigma_sample_ratio;
    params.experimental.partial_dims = tree.partial_dims;
    return params;
}

void IndexBFCT::build(idx_t n, const float* x, const float* num_attrs, const uint64_t* cat_masks) {
    IndexFieldSync sync(*this);
    tree.build(n, x, num_attrs, cat_masks);
}

idx_t IndexBFCT::add_vector(const float* x, const float* num_attrs, const uint64_t* cat_masks) {
    IndexFieldSync sync(*this);
    return tree.add_vector(x, num_attrs, cat_masks);
}

void IndexBFCT::add_vectors(
        idx_t n,
        const float* x,
        const float* num_attrs,
        const uint64_t* cat_masks,
        idx_t* out_ids) {
    IndexFieldSync sync(*this);
    tree.add_vectors(n, x, num_attrs, cat_masks, out_ids);
}

bool IndexBFCT::remove_vector(idx_t vector_id) {
    IndexFieldSync sync(*this);
    return tree.remove_vector(vector_id);
}

size_t IndexBFCT::remove_vectors(const idx_t* vector_ids, size_t size) {
    IndexFieldSync sync(*this);
    return tree.remove_vectors(vector_ids, size);
}

void IndexBFCT::read(const char* fname) {
    IndexFieldSync sync(*this);
    tree.read(fname);
}

void IndexBFCT::read_impl(std::istream& is) {
    IndexFieldSync sync(*this);
    tree.read_impl(is);
}

void IndexBFCT::add(idx_t /*n*/, const float* /*x*/) {
    FAISS_THROW_MSG(
            "Standard add is not supported (attributes are required). "
            "Use build(n, x, num_attrs, cat_masks) or add_vector(x, num_attrs, cat_masks) instead.");
}

void IndexBFCT::reset() {
    IndexFieldSync sync(*this);
    tree.reset();
}

void IndexBFCT::search(
        idx_t n,
        const float* x,
        idx_t k,
        float* distances,
        idx_t* labels,
        const SearchParameters* /*params*/) const {
    // Unfiltered search to satisfy the pure virtual interface: a predicate
    // with no terms lets every live vector through. The inner product has no
    // such entry point: faiss' convention for this call is the larger score
    // first with the score returned as is, and search_bfct_hybrid returns the
    // negated inner product. Fail rather than hand back values of the other sign.
    FAISS_THROW_IF_NOT_MSG(
            !tree.is_ip(),
            "IndexBFCT::search does not support the inner-product metric; call search_bfct_hybrid");
    const BFCTDNFPredicate no_filter;
    const BFCTDNFPredicate* predicate = &no_filter;
    // The original rule with a queue of max(k, 64) entries and a beam of 4: a
    // plain search has no target recall to set a patience from.
    BFCTSearchParams search_params;
    search_params.experimental.stopping = BFCTStopping::EfSearch;
    search_params.experimental.ef_search = std::max(static_cast<int>(k), 64);
    search_params.beam_width = 4;
    tree.search(n, x, k, distances, labels, &predicate, 1, search_params, nullptr);
}

} // namespace faiss
