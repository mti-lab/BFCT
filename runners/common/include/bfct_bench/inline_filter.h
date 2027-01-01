// In-search condition evaluation.
//
// The graph-based baselines (faiss, hnswlib, ACORN) can test a condition on
// each ID their search visits instead of reading a bitmap built before the
// search. AttributeStore keeps the attribute values of the IDs in the index,
// as the method's own copy next to the graph; InlineCondition holds one
// query's condition and tells whether one ID satisfies it. Nothing is built
// over all IDs per query.
//
// The shared evaluator (condition.h) is the other way: it marks every
// matching ID in a bitmap before the search, from the sorted attribute views
// of AttributeIndex. Both give the same answer for every ID. The way is a
// build parameter (filter): a run keeps the AttributeStore (inline) or the
// shared evaluator's index (bitmap), never both, so the two ways are measured
// as two methods.
#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "bfct_bench/condition.h"
#include "bfct_bench/dynamic.h"
#include "bfct_bench/problem.h"
#include "bfct_bench/runner.h"

namespace bfct_bench {

// How a runner evaluates a query's condition (build parameter "filter").
// kInline: during the search, on each visited ID, from the AttributeStore.
// kBitmap: before the search, into a bitmap of the matching live IDs, with the
// shared evaluator (condition.h).
enum class FilterMode { kInline, kBitmap };

// The filter mode of the build parameters (default inline).
inline FilterMode parse_filter_mode(const json& build) {
    if (!build.contains("filter")) return FilterMode::kInline;
    const json& v = build.at("filter");
    if (v == "inline") return FilterMode::kInline;
    if (v == "bitmap") return FilterMode::kBitmap;
    throw std::runtime_error("build.filter must be inline or bitmap");
}

inline const char* filter_mode_name(FilterMode m) { return m == FilterMode::kInline ? "inline" : "bitmap"; }

// One search-parameter set of a graph baseline that filters inline or with a
// bitmap (faiss, hnswlib, ACORN).
struct GraphSearchParams {
    int ef_search = 0;
};

// The search sets of the run (key ef_search, >= 1, default `default_ef`), in
// order.
inline std::vector<GraphSearchParams> parse_graph_search(const std::vector<json>& sets, int default_ef) {
    std::vector<GraphSearchParams> out;
    for (const json& s : sets) {
        check_keys(s, {"ef_search"}, "search");
        GraphSearchParams p;
        p.ef_search = s.contains("ef_search") ? int_param(s, "ef_search", "search", 1) : default_ef;
        out.push_back(p);
    }
    return out;
}

// The shared evaluator's index over the attributes of the built IDs, built
// untimed with filter = bitmap (null with inline). Its build time and size
// (with the live bitmap) go to the summary, and its size without the live
// bitmap is aux_size_bytes (runner.h).
inline std::unique_ptr<ConditionIndex> make_bitmap_condition_index(RunContext& ctx, size_t count,
                                                                   const DatasetState& state, FilterMode filter) {
    if (filter != FilterMode::kBitmap) return nullptr;
    auto cond_index = std::make_unique<ConditionIndex>(*ctx.problem, count, ctx.config.condition_index);
    const int64_t t0 = now_ns();
    cond_index->get();
    ctx.summary["condition_index_build_sec"] = (now_ns() - t0) / 1e9;
    ctx.summary["condition_index_bytes"] = cond_index->get().bytes() + state.live().bytes();
    ctx.summary["aux_size_bytes"] = cond_index->get().bytes();
    return cond_index;
}

// The attribute values of IDs [0, size()), in the declared types, all held in
// memory: a numeric attribute as int32 or float32, a label attribute as a row
// of ceil(cardinality / 64) 64-bit words per ID, with bit (l % 64) of word
// l / 64 set if the ID carries label l. A label is then tested by one read at
// a fixed position, at the price of a memory that grows with the cardinality.
// The values are copied from the problem; an insert appends the values of its
// IDs and an update_attr overwrites one value, as the method's own upkeep.
class AttributeStore {
   public:
    // One attribute's values; InlineCondition reads them directly.
    struct Column {
        AttributeKind kind = AttributeKind::kNumeric;
        bool int32 = false;
        std::vector<int32_t> ints;    // numeric int32
        std::vector<float> floats;    // numeric float32
        size_t words_per_id = 0;      // label: words of one ID
        size_t cardinality = 0;       // label: labels are below this
        std::vector<uint64_t> words;  // label: the rows of every ID, concatenated
    };

    AttributeStore(const Problem& exp, size_t count) {
        if (count > static_cast<size_t>(std::numeric_limits<int32_t>::max()))
            throw std::runtime_error("AttributeStore: more than 2^31 - 1 IDs are not supported");
        for (const Attribute& a : exp.attributes()) {
            Column c;
            c.kind = a.kind;
            c.int32 = a.dtype == "int32";
            if (c.kind == AttributeKind::kLabel) {
                c.cardinality = static_cast<size_t>(a.cardinality);
                c.words_per_id = (c.cardinality + 63) / 64;
            }
            columns_.push_back(std::move(c));
        }
        append(exp, 0, count);
    }

    size_t size() const { return size_; }

    // Append the values of IDs [first_id, first_id + n) from the problem;
    // first_id must be size().
    void append(const Problem& exp, size_t first_id, size_t n) {
        if (first_id != size_) throw std::runtime_error("AttributeStore: appended IDs must continue the stored IDs");
        for (size_t a = 0; a < columns_.size(); ++a) {
            const Attribute& attr = exp.attributes()[a];
            Column& c = columns_[a];
            if (c.kind == AttributeKind::kNumeric) {
                for (size_t id = first_id; id < first_id + n; ++id) {
                    if (c.int32) {
                        c.ints.push_back(static_cast<int32_t>(attr.values[id]));
                    } else {
                        c.floats.push_back(static_cast<float>(attr.values[id]));
                    }
                }
            } else {
                c.words.resize((first_id + n) * c.words_per_id, 0);
                for (size_t id = first_id; id < first_id + n; ++id) {
                    uint64_t* row = c.words.data() + id * c.words_per_id;
                    auto [b, e] = attr.labels_of(static_cast<int64_t>(id));
                    for (const int32_t* l = b; l != e; ++l) {
                        // A row has no bit for a label outside the attribute's cardinality.
                        if (*l < 0 || static_cast<size_t>(*l) >= c.cardinality)
                            throw std::runtime_error("attribute " + attr.name + ": ID " + std::to_string(id) +
                                                     " has label " + std::to_string(*l) + " outside [0, " +
                                                     std::to_string(c.cardinality) + ")");
                        row[static_cast<size_t>(*l) >> 6] |= uint64_t{1} << (*l & 63);
                    }
                }
            }
        }
        size_ += n;
    }

    // Overwrite one numeric value (update_attr). `value` is exact in the
    // attribute's type (read_update checks the declared range).
    void set_value(int attribute, int64_t id, double value) {
        Column& c = columns_[static_cast<size_t>(attribute)];
        const size_t i = static_cast<size_t>(id);
        if (c.int32) {
            c.ints[i] = static_cast<int32_t>(value);
        } else {
            c.floats[i] = static_cast<float>(value);
        }
    }

    // Apply item `i` of an update_attr.
    void apply_item(const Update& u, size_t i) { set_value(u.attribute, u.ids[i], u.values[i]); }

    const Column& column(int attribute) const { return columns_[static_cast<size_t>(attribute)]; }

    // Memory of the stored values (by element count, not capacity).
    size_t bytes() const {
        size_t total = 0;
        for (const Column& c : columns_)
            total += c.ints.size() * sizeof(int32_t) + c.floats.size() * sizeof(float) +
                     c.words.size() * sizeof(uint64_t);
        return total;
    }

   private:
    std::vector<Column> columns_;
    size_t size_ = 0;
};

// The summary's sizes of the attribute store (filter = inline; null with
// bitmap): attribute_store_bytes and, as a structure the benchmark adds to the
// method, aux_size_bytes (runner.h). With bitmap,
// make_bitmap_condition_index sets aux_size_bytes.
inline void record_attribute_store(RunContext& ctx, const AttributeStore* store) {
    ctx.summary["attribute_store_bytes"] = store ? json(store->bytes()) : json(nullptr);
    if (store) ctx.summary["aux_size_bytes"] = store->bytes();
}

// One query's condition, checked on one ID at a time during a graph search.
//
// set() compiles the condition into one flat step per predicate; the caller
// times it with the query. The intervals of a range predicate with several
// intervals are read in place from the Condition, which must outlive the
// searches of that query. operator() tells whether an ID satisfies the
// condition: the DNF terms are tried in order, each stopping at the first step
// that fails. Within a term the range predicates come first, in expression
// order, then the label predicates: a range predicate is one read and one
// comparison, and the order changes the cost only, never the answer. With a
// live bitmap, an ID outside it never passes (for methods that keep deleted
// vectors in the graph).
class InlineCondition {
   public:
    InlineCondition(const Problem& exp, const AttributeStore& store, const Bitmap* live = nullptr)
        : exp_(exp), store_(store), live_(live), masks_(exp.predicates().size()) {
        for (const auto& term : exp.dnf()) {
            for (bool range : {true, false})
                for (int p : term)
                    if ((exp.predicates()[static_cast<size_t>(p)].kind == PredicateKind::kRange) == range)
                        predicates_.push_back(p);
            term_ends_.push_back(predicates_.size());
        }
        steps_.resize(predicates_.size());
        for (size_t p = 0; p < masks_.size(); ++p) {
            const Predicate& pred = exp.predicates()[p];
            if (pred.kind != PredicateKind::kRange) masks_[p].resize(store.column(pred.attribute).words_per_id);
        }
    }

    void set(const Condition& cond) {
        for (size_t s = 0; s < steps_.size(); ++s) steps_[s] = compile(predicates_[s], cond);
    }

    // Whether `id` satisfies the condition.
    bool operator()(size_t id) const {
        size_t s = 0;
        for (const size_t end : term_ends_) {
            while (s < end && test(steps_[s], id)) ++s;
            if (s == end) return !live_ || live_->test(id);
            s = end;
        }
        return false;
    }

   private:
    struct Step {
        enum Kind {
            kNever,     // an int32 interval that holds no integer
            kInt32,     // one interval of an int32 attribute
            kFloat32,   // one interval of a float32 attribute
            kIntervals, // no interval, or several
            kOneLabel,  // label with one label, label_any with one label
            kAllLabels, // label: all bits of the mask
            kAnyLabel,  // label_any: any bit of the mask
        };
        Kind kind = kNever;
        bool int32 = false;  // kIntervals: which of the two arrays holds the values
        const int32_t* ints = nullptr;
        const float* floats = nullptr;
        int32_t int_low = 0;
        uint32_t int_width = 0;  // the values in int_low + [0, int_width]
        double low = 0.0, high = 0.0;
        const std::vector<std::pair<double, double>>* intervals = nullptr;
        const uint64_t* words = nullptr;  // the rows of the label attribute
        size_t words_per_id = 0;
        const uint64_t* mask = nullptr;  // the query's labels, as a row
        size_t label_word = 0;           // kOneLabel: the label's word in a row
        uint64_t label_bit = 0;          // kOneLabel: the label's bit in that word
    };

    // Whether the values of an int32 attribute in [low, high] are an interval
    // of integers; if so, its ends as int32.
    static bool int32_interval(double low, double high, int32_t& first, int32_t& last) {
        constexpr double kMin = std::numeric_limits<int32_t>::min(), kMax = std::numeric_limits<int32_t>::max();
        const double lo = std::max(std::ceil(low), kMin), hi = std::min(std::floor(high), kMax);
        if (!(lo <= hi)) return false;
        first = static_cast<int32_t>(lo);
        last = static_cast<int32_t>(hi);
        return true;
    }

    Step compile(int p, const Condition& cond) {
        const size_t pi = static_cast<size_t>(p);
        const Predicate& pred = exp_.predicates()[pi];
        const AttributeStore::Column& c = store_.column(pred.attribute);
        const PredicateValue& v = cond.values[pi];
        Step st;
        if (pred.kind == PredicateKind::kRange) {
            st.int32 = c.int32;
            st.ints = c.ints.data();
            st.floats = c.floats.data();
            st.intervals = &v.intervals;
            if (v.intervals.size() != 1) {
                st.kind = Step::kIntervals;
            } else if (c.int32) {
                int32_t first = 0, last = 0;
                if (int32_interval(v.intervals[0].first, v.intervals[0].second, first, last)) {
                    st.kind = Step::kInt32;
                    st.int_low = first;
                    st.int_width = static_cast<uint32_t>(last) - static_cast<uint32_t>(first);
                }
            } else {
                st.kind = Step::kFloat32;
                st.low = v.intervals[0].first;
                st.high = v.intervals[0].second;
            }
            return st;
        }
        st.words = c.words.data();
        st.words_per_id = c.words_per_id;
        const std::vector<int32_t>& labels = v.labels;
        if (labels.size() == 1) {
            st.kind = Step::kOneLabel;
            st.label_word = static_cast<size_t>(labels[0]) >> 6;
            st.label_bit = uint64_t{1} << (labels[0] & 63);
            return st;
        }
        // Labels may repeat or come in any order: the mask does not depend on it.
        std::vector<uint64_t>& mask = masks_[pi];
        std::fill(mask.begin(), mask.end(), 0);
        for (int32_t l : labels) mask[static_cast<size_t>(l) >> 6] |= uint64_t{1} << (l & 63);
        st.kind = pred.kind == PredicateKind::kLabel ? Step::kAllLabels : Step::kAnyLabel;
        st.mask = mask.data();
        return st;
    }

    // Whether `id` passes one step; the same rule as
    // ConditionEvaluator::matches (condition.h).
    static bool test(const Step& st, size_t id) {
        switch (st.kind) {
            case Step::kNever:
                return false;
            case Step::kInt32:
                // One unsigned comparison: a value below int_low wraps above int_width.
                return static_cast<uint32_t>(st.ints[id]) - static_cast<uint32_t>(st.int_low) <= st.int_width;
            case Step::kFloat32: {
                const double x = st.floats[id];
                return st.low <= x && x <= st.high;
            }
            case Step::kIntervals: {
                const double x = st.int32 ? static_cast<double>(st.ints[id]) : static_cast<double>(st.floats[id]);
                for (const auto& [low, high] : *st.intervals)
                    if (low <= x && x <= high) return true;
                return false;
            }
            case Step::kOneLabel:
                return st.words[id * st.words_per_id + st.label_word] & st.label_bit;
            case Step::kAllLabels: {
                const uint64_t* row = st.words + id * st.words_per_id;
                for (size_t w = 0; w < st.words_per_id; ++w)
                    if ((row[w] & st.mask[w]) != st.mask[w]) return false;
                return true;
            }
            case Step::kAnyLabel: {
                const uint64_t* row = st.words + id * st.words_per_id;
                for (size_t w = 0; w < st.words_per_id; ++w)
                    if (row[w] & st.mask[w]) return true;
                return false;
            }
        }
        return false;
    }

    const Problem& exp_;
    const AttributeStore& store_;
    const Bitmap* live_;
    std::vector<int> predicates_;   // by step: the predicate; ranges first in every term
    std::vector<size_t> term_ends_;  // by term: the end of its steps
    std::vector<Step> steps_;       // the query's steps, from set()
    std::vector<std::vector<uint64_t>> masks_;  // by predicate: the query's labels, as a row (label predicates)
};

}  // namespace bfct_bench
