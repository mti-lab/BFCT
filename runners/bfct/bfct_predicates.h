// Per-query DNF predicates in BFCT's terms, and their compilation.
//
// The runner translates every evaluated query's condition into DNF terms over
// BFCT's attributes (bfct_runner.cpp, encode_conditions) and stores the whole
// query batch as one CSR structure:
//
//   query_terms  [q + 1]   terms of query i: [query_terms[i], query_terms[i + 1])
//   term_conds   [T + 1]   conditions of term t: [term_conds[t], term_conds[t + 1])
//   conds        [C, 4]    one row per condition: (attribute index, kind, value offset, value count)
//   ranges       [2 * R]   lo, hi pairs of the float32 numeric conditions (inclusive)
//   int_ranges   [2 * RI]  lo, hi pairs of the int32 numeric conditions (int64, inclusive)
//   labels       [L]       labels of the label conditions
//
// A kCondRanges condition reads `count` intervals starting at interval
// `offset` of `ranges` (ORed together), a kCondInt32Ranges condition the same
// of `int_ranges` (integer bounds, which the builder clamps to the domain);
// a kCondLabels condition reads `count`
// labels starting at `offset` of `labels`, all of which must be present
// (kCondLabelsAny: at least one of which must be present). A
// query with no term has no filter; a query that matches nothing is marked
// invalid instead (valid[i] == 0) and never searched.
//
// Values are compiled with faiss::BFCTDNFBuilder, which owns every value check
// (kind and value type of the attribute, finite ordered bounds, label range). This file only
// checks the CSR shape, and rejects the two inputs the builder would accept
// with a different meaning: a numeric condition with no interval (it would
// leave the attribute unconstrained) and one attribute constrained twice in a
// term (the builder would merge the two conditions).
#pragma once

#include <faiss/IndexBFCT.h>

#include <cstdint>
#include <vector>

namespace bfct_runner {

// Condition kinds (column 1 of `conds`).
constexpr int64_t kCondRanges = 0;  // numeric: OR of intervals
constexpr int64_t kCondLabels = 1;     // label: all of the labels
constexpr int64_t kCondLabelsAny = 2;  // label_any: any of the labels
constexpr int64_t kCondInt32Ranges = 3;  // int32 numeric: OR of intervals
constexpr int kCondColumns = 4;

struct PredicateBatch {
    int64_t num_queries = 0;
    std::vector<int64_t> query_terms{0};  // [num_queries + 1]
    std::vector<int64_t> term_conds{0};   // [num_terms + 1]
    std::vector<int64_t> conds;           // [num_conds * kCondColumns]
    std::vector<float> ranges;            // [2 * num_ranges]
    std::vector<int64_t> int_ranges;      // [2 * num_int_ranges]
    std::vector<int32_t> labels;          // [num_labels]
};

// Check the batch: its CSR shape, and every valid query's predicate compiled
// against `schema`. Each predicate is compiled and discarded in turn, so at
// most one is alive at a time (the whole batch's predicates would hold one
// set of pruning bitmaps per query and term). Throws std::runtime_error for
// a malformed batch and faiss::FaissException for a value the builder
// rejects. `valid` holds num_queries entries; an invalid query must have no
// term.
void check_predicates(const PredicateBatch& batch, const faiss::BFCTAttributeSchema& schema, const uint8_t* valid,
                      int max_terms = faiss::BFCTDNFBuilder::kDefaultMaxTerms);

// Compile query `query`'s predicate alone, without checking the batch: the
// predicate check_predicates() compiles for that query. The query must have
// passed check_predicates() with the same schema and max_terms, so that
// nothing here can fail: either in this batch, or as the same query of a
// batch encoded the same way (the BFCT runner checks the whole search
// operation once, then encodes and compiles each query in a one-query batch
// of its own). The timed search loop does not call this function: it uses
// QueryCompiler below, which builds the same predicate with a reused builder.
// This function is the reference form of that step (and the entry point the
// tests use). Translating a condition into BFCT's own form (bins, bitmaps,
// summaries) is part of answering it, so the search times the compilation.
faiss::BFCTDNFPredicate compile_query_predicate(const PredicateBatch& batch,
                                                const faiss::BFCTAttributeSchema& schema,
                                                int64_t query,
                                                int max_terms = faiss::BFCTDNFBuilder::kDefaultMaxTerms);

// compile_query_predicate() for one query after another with one builder and
// one predicate (BFCTDNFBuilder::reset / build_into): the same predicates,
// without making the builder (its copy of the schema) and the predicate's
// arrays again for each query. compile() returns the compiler's predicate,
// which the next compile() overwrites. `schema` must outlive the compiler.
class QueryCompiler {
public:
    explicit QueryCompiler(const faiss::BFCTAttributeSchema& schema,
                           int max_terms = faiss::BFCTDNFBuilder::kDefaultMaxTerms);
    const faiss::BFCTDNFPredicate& compile(const PredicateBatch& batch, int64_t query);

private:
    const faiss::BFCTAttributeSchema* schema_;
    faiss::BFCTDNFBuilder builder_;
    faiss::BFCTDNFPredicate predicate_;
};

}  // namespace bfct_runner
