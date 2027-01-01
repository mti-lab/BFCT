#include "bfct_predicates.h"

#include <algorithm>
#include <stdexcept>
#include <string>
#include <type_traits>

namespace bfct_runner {

// BFCTDNFBuilder::add_labels takes const int*; the batch holds int32.
static_assert(std::is_same_v<int32_t, int>, "labels are passed to add_labels as int");

namespace {

[[noreturn]] void malformed(const std::string& what) {
    throw std::runtime_error("malformed predicate batch: " + what);
}

// Check that `offsets` is a non-decreasing prefix array from 0 to `total`.
void check_offsets(const std::vector<int64_t>& offsets, const char* name, int64_t total) {
    if (offsets.empty() || offsets.front() != 0 || offsets.back() != total)
        malformed(std::string(name) + " must start at 0 and end at " + std::to_string(total));
    for (size_t i = 1; i < offsets.size(); ++i)
        if (offsets[i] < offsets[i - 1]) malformed(std::string(name) + " must be non-decreasing");
}

// Feed query i's terms to a builder that holds no term. With `checked`,
// every condition row is checked against the batch and the schema first;
// without it the batch must already have passed check_predicates().
void add_query_terms(faiss::BFCTDNFBuilder& builder, const PredicateBatch& batch,
                     const faiss::BFCTAttributeSchema& schema, int64_t i, bool checked, std::vector<uint8_t>& seen) {
    const int64_t num_attrs = static_cast<int64_t>(schema.size());
    const int64_t num_ranges = static_cast<int64_t>(batch.ranges.size() / 2);
    const int64_t num_int_ranges = static_cast<int64_t>(batch.int_ranges.size() / 2);
    const int64_t num_labels = static_cast<int64_t>(batch.labels.size());
    for (int64_t t = batch.query_terms[i]; t < batch.query_terms[i + 1]; ++t) {
        const int64_t c_begin = batch.term_conds[t];
        const int64_t c_end = batch.term_conds[t + 1];
        if (checked && c_begin == c_end) malformed("term " + std::to_string(t) + " has no condition");
        const int term = builder.begin_term();
        if (checked) std::fill(seen.begin(), seen.end(), uint8_t(0));
        for (int64_t c = c_begin; c < c_end; ++c) {
            const int64_t* row = batch.conds.data() + c * kCondColumns;
            const int64_t attr = row[0], kind = row[1], offset = row[2], count = row[3];
            if (checked) {
                if (attr < 0 || attr >= num_attrs)
                    malformed("condition " + std::to_string(c) + " names attribute " + std::to_string(attr));
                if (seen[attr]) malformed("term " + std::to_string(t) + " constrains attribute " + std::to_string(attr) + " twice");
                seen[attr] = 1;
                if (count <= 0 || offset < 0) malformed("condition " + std::to_string(c) + " has no value");
            }
            if (kind == kCondRanges) {
                if (checked && offset + count > num_ranges) malformed("condition " + std::to_string(c) + " reads past ranges");
                for (int64_t r = offset; r < offset + count; ++r)
                    builder.add_range(term, static_cast<int>(attr), batch.ranges[2 * r], batch.ranges[2 * r + 1]);
            } else if (kind == kCondInt32Ranges) {
                if (checked && offset + count > num_int_ranges)
                    malformed("condition " + std::to_string(c) + " reads past int_ranges");
                for (int64_t r = offset; r < offset + count; ++r)
                    builder.add_int32_range(term, static_cast<int>(attr), batch.int_ranges[2 * r],
                                            batch.int_ranges[2 * r + 1]);
            } else if (kind == kCondLabels || kind == kCondLabelsAny) {
                if (checked && offset + count > num_labels) malformed("condition " + std::to_string(c) + " reads past labels");
                builder.add_labels(term, static_cast<int>(attr), batch.labels.data() + offset, static_cast<size_t>(count),
                                   kind == kCondLabels ? faiss::kBFCTMatchAll : faiss::kBFCTMatchAny);
            } else {
                malformed("condition " + std::to_string(c) + " has unknown kind " + std::to_string(kind));
            }
        }
    }
}

// Query i's predicate, from a builder of its own.
faiss::BFCTDNFPredicate compile_query(const PredicateBatch& batch, const faiss::BFCTAttributeSchema& schema,
                                      int64_t i, int max_terms, bool checked, std::vector<uint8_t>& seen) {
    faiss::BFCTDNFBuilder builder(schema, max_terms);
    add_query_terms(builder, batch, schema, i, checked, seen);
    return builder.build();
}

}  // namespace

void check_predicates(const PredicateBatch& batch, const faiss::BFCTAttributeSchema& schema, const uint8_t* valid,
                      int max_terms) {
    const int64_t q = batch.num_queries;
    if (q < 0 || batch.query_terms.size() != static_cast<size_t>(q) + 1)
        malformed("query_terms must hold num_queries + 1 entries");
    if (batch.term_conds.empty()) malformed("term_conds must hold num_terms + 1 entries");
    if (batch.conds.size() % kCondColumns != 0) malformed("conds must hold 4 columns per condition");
    if (batch.ranges.size() % 2 != 0) malformed("ranges must hold lo, hi pairs");
    if (batch.int_ranges.size() % 2 != 0) malformed("int_ranges must hold lo, hi pairs");
    const int64_t num_terms = static_cast<int64_t>(batch.term_conds.size()) - 1;
    const int64_t num_conds = static_cast<int64_t>(batch.conds.size() / kCondColumns);
    check_offsets(batch.query_terms, "query_terms", num_terms);
    check_offsets(batch.term_conds, "term_conds", num_conds);

    std::vector<uint8_t> seen(schema.size(), 0);  // attributes the current term constrains
    for (int64_t i = 0; i < q; ++i) {
        if (valid[i] == 0) {
            if (batch.query_terms[i + 1] != batch.query_terms[i])
                malformed("invalid query " + std::to_string(i) + " must have no term");
            continue;
        }
        // Compile and drop each predicate at once: only one query's
        // predicate (the bitmaps of its terms) is alive at a time,
        // so the check adds no more than one query's predicate to the peak
        // RSS of the search (search_rss_bytes).
        (void)compile_query(batch, schema, i, max_terms, /*checked=*/true, seen);
    }
}

faiss::BFCTDNFPredicate compile_query_predicate(const PredicateBatch& batch, const faiss::BFCTAttributeSchema& schema,
                                                int64_t query, int max_terms) {
    std::vector<uint8_t> unused;
    return compile_query(batch, schema, query, max_terms, /*checked=*/false, unused);
}

QueryCompiler::QueryCompiler(const faiss::BFCTAttributeSchema& schema, int max_terms)
    : schema_(&schema), builder_(schema, max_terms) {}

const faiss::BFCTDNFPredicate& QueryCompiler::compile(const PredicateBatch& batch, int64_t query) {
    std::vector<uint8_t> unused;
    builder_.reset();
    add_query_terms(builder_, batch, *schema_, query, /*checked=*/false, unused);
    builder_.build_into(predicate_);
    return predicate_;
}

}  // namespace bfct_runner
