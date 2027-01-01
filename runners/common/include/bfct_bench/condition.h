// Condition evaluation over IDs (src/bfct_bench/problem.py, "Conditions").
//
// AttributeIndex is built once, with the index: a sorted view of every numeric
// attribute and a posting list of every label. ConditionEvaluator turns one
// query's condition into a bitmap of the matching live IDs; nothing derived
// from a condition is kept between queries.
#pragma once

#include <algorithm>
#include <cstdint>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <utility>
#include <vector>

#include "bfct_bench/problem.h"

namespace bfct_bench {

// A set of IDs [0, n) as 64-bit words.
class Bitmap {
   public:
    explicit Bitmap(size_t n = 0) : n_(n), words_((n + 63) / 64, 0) {}

    size_t size() const { return n_; }
    void clear() { std::fill(words_.begin(), words_.end(), 0); }
    void fill() {
        std::fill(words_.begin(), words_.end(), ~uint64_t{0});
        trim();
    }
    void set(size_t i) { words_[i >> 6] |= uint64_t{1} << (i & 63); }
    void reset(size_t i) { words_[i >> 6] &= ~(uint64_t{1} << (i & 63)); }
    bool test(size_t i) const { return (words_[i >> 6] >> (i & 63)) & 1; }
    size_t bytes() const { return words_.size() * sizeof(uint64_t); }
    // The 64-bit words; bit i is bit (i % 64) of word i / 64. On a
    // little-endian machine this is also bit (i % 8) of byte i / 8.
    const uint64_t* words() const { return words_.data(); }
    // Whether the set has a member (stops at the first non-zero word).
    bool any() const {
        for (uint64_t w : words_)
            if (w) return true;
        return false;
    }
    // Number of members.
    size_t count() const {
        size_t c = 0;
        for (uint64_t w : words_) c += static_cast<size_t>(__builtin_popcountll(w));
        return c;
    }

    // Call f(id) for every member, ascending.
    template <typename F>
    void for_each(F&& f) const {
        for_each_in(0, n_, std::forward<F>(f));
    }

    // Call f(id) for every member in [begin, end), ascending. `begin` and
    // `end` must be multiples of 64, or `end` must be size().
    template <typename F>
    void for_each_in(size_t begin, size_t end, F&& f) const {
        const size_t last = std::min(words_.size(), (end + 63) / 64);
        for (size_t w = begin / 64; w < last; ++w) {
            uint64_t bits = words_[w];
            while (bits) {
                f((w << 6) + static_cast<size_t>(__builtin_ctzll(bits)));
                bits &= bits - 1;
            }
        }
    }

   private:
    void trim() {
        if (n_ % 64 && !words_.empty()) words_.back() &= (uint64_t{1} << (n_ % 64)) - 1;
    }
    size_t n_;
    std::vector<uint64_t> words_;
};

// A read-only run of IDs, such as one label's posting list.
class IdSpan {
   public:
    IdSpan(const int32_t* begin, const int32_t* end) : begin_(begin), end_(end) {}
    const int32_t* begin() const { return begin_; }
    const int32_t* end() const { return end_; }
    size_t size() const { return static_cast<size_t>(end_ - begin_); }

   private:
    const int32_t* begin_;
    const int32_t* end_;
};

// Per-attribute lookup structures over IDs [0, count), with the attribute
// values of the Problem at construction. In a dynamic problem it is
// rebuilt after an insert, and the updated attribute after an update_attr
// (ConditionIndex in dynamic.h).
//
// IDs are stored as int32 to halve the memory, so count must be below 2^31.
// The posting lists of a label attribute are one CSR array (offsets by label),
// sized exactly by a counting pass.
class AttributeIndex {
   public:
    AttributeIndex(const Problem& exp, size_t count) : count_(count) {
        if (count > static_cast<size_t>(std::numeric_limits<int32_t>::max()))
            throw std::runtime_error("AttributeIndex: more than 2^31 - 1 IDs are not supported");
        for (const Attribute& a : exp.attributes()) entries_.push_back(make_entry(a, count));
    }

    // Rebuild the structures of one attribute from its current values, over
    // the same IDs (after an update_attr of that attribute).
    void rebuild(const Problem& exp, int attribute) {
        entries_[static_cast<size_t>(attribute)] = make_entry(exp.attributes()[static_cast<size_t>(attribute)], count_);
    }

    size_t count() const { return count_; }

    // Positions [first, last) in the sorted view of the IDs whose value lies
    // in [low, high] (compared as double).
    std::pair<size_t, size_t> range_positions(int attribute, double low, double high) const {
        const Entry& e = entries_[attribute];
        auto lo = std::lower_bound(e.sorted.begin(), e.sorted.end(), low);
        auto hi = std::upper_bound(e.sorted.begin(), e.sorted.end(), high);
        if (hi < lo) hi = lo;
        return {static_cast<size_t>(lo - e.sorted.begin()), static_cast<size_t>(hi - e.sorted.begin())};
    }

    // The ID at a position of the sorted view.
    int64_t ordered_id(int attribute, size_t position) const { return entries_[attribute].order[position]; }

    // The ascending IDs that carry `label`.
    IdSpan posting(int attribute, int32_t label) const {
        const Entry& e = entries_[attribute];
        const size_t l = static_cast<size_t>(label);
        if (label < 0 || l + 1 >= e.posting_offsets.size()) throw std::out_of_range("AttributeIndex: label out of range");
        return {e.posting_ids.data() + e.posting_offsets[l], e.posting_ids.data() + e.posting_offsets[l + 1]};
    }

    size_t bytes() const {
        size_t total = 0;
        for (const Entry& e : entries_) {
            total += e.order.size() * sizeof(int32_t) + e.sorted.size() * sizeof(double) +
                     e.posting_offsets.size() * sizeof(size_t) + e.posting_ids.size() * sizeof(int32_t);
        }
        return total;
    }

   private:
    struct Entry {
        std::vector<int32_t> order;           // numeric: IDs sorted by value (ties by ID)
        std::vector<double> sorted;           // numeric: values in that order
        std::vector<size_t> posting_offsets;  // label: posting list of label l is [offsets[l], offsets[l + 1])
        std::vector<int32_t> posting_ids;     // label: the posting lists, concatenated by label
    };

    static Entry make_entry(const Attribute& a, size_t count) {
        Entry e;
        if (a.kind == AttributeKind::kNumeric) {
            e.order.resize(count);
            std::iota(e.order.begin(), e.order.end(), int32_t{0});
            std::stable_sort(e.order.begin(), e.order.end(),
                             [&](int32_t x, int32_t y) { return a.values[x] < a.values[y]; });
            e.sorted.resize(count);
            for (size_t i = 0; i < count; ++i) e.sorted[i] = a.values[e.order[i]];
        } else {
            // Count the IDs of every label, then place them. IDs are visited
            // in ascending order, so every posting list is ascending.
            const size_t cardinality = static_cast<size_t>(a.cardinality);
            e.posting_offsets.assign(cardinality + 1, 0);
            for (size_t id = 0; id < count; ++id) {
                auto [b, end] = a.labels_of(static_cast<int64_t>(id));
                for (const int32_t* l = b; l != end; ++l) ++e.posting_offsets[static_cast<size_t>(*l) + 1];
            }
            std::partial_sum(e.posting_offsets.begin(), e.posting_offsets.end(), e.posting_offsets.begin());
            e.posting_ids.resize(e.posting_offsets.back());
            std::vector<size_t> cursor(e.posting_offsets.begin(), e.posting_offsets.end() - 1);
            for (size_t id = 0; id < count; ++id) {
                auto [b, end] = a.labels_of(static_cast<int64_t>(id));
                for (const int32_t* l = b; l != end; ++l)
                    e.posting_ids[cursor[static_cast<size_t>(*l)]++] = static_cast<int32_t>(id);
            }
        }
        return e;
    }
    size_t count_;
    std::vector<Entry> entries_;
};

// Evaluates conditions into bitmaps.
//
// For each AND term of the DNF, the IDs of the predicate expected to match the
// fewest IDs (the driver) are enumerated from the AttributeIndex. Each other
// predicate of the term is checked on those IDs in one of two ways, whichever
// is expected to be cheaper:
// - marked: all its IDs are first set in a scratch bitmap, read in index order
//   (cost about one unit per matching ID), and each driver ID tests a bit;
// - checked: each driver ID reads its attribute value directly, a random
//   access that costs about kCheckCost units per driver ID.
// kCheckCost was measured on SIFT1M (about 145 ns per checked ID against about
// 1.2 ns per marked ID). The choice changes the cost only, never the result.
class ConditionEvaluator {
   public:
    static constexpr size_t kCheckCost = 100;

    ConditionEvaluator(const Problem& exp, const AttributeIndex& index) : exp_(exp), index_(index) {
        for (size_t i = 0; i < exp.predicates().size(); ++i) scratch_.emplace_back(index.count());
    }

    // out = IDs that are live and satisfy `cond`.
    void evaluate(const Condition& cond, const Bitmap& live, Bitmap& out) {
        out.clear();
        for (const auto& term : exp_.dnf()) {
            std::vector<size_t> sizes(term.size());
            size_t d = 0;
            for (size_t i = 0; i < term.size(); ++i) {
                sizes[i] = estimate(term[i], cond.values[term[i]]);
                if (sizes[i] < sizes[d]) d = i;
            }
            const int driver = term[d];
            marked_.clear();
            checked_.clear();
            for (size_t i = 0; i < term.size(); ++i) {
                if (i == d) continue;
                const int p = term[i];
                if (sizes[i] <= sizes[d] * kCheckCost) {
                    Bitmap& bits = scratch_[static_cast<size_t>(p)];
                    bits.clear();
                    for_each_match(p, cond.values[p], [&](int64_t id) { bits.set(static_cast<size_t>(id)); });
                    marked_.push_back(&bits);
                } else {
                    checked_.push_back(p);
                }
            }
            for_each_match(driver, cond.values[driver], [&](int64_t id) {
                const size_t i = static_cast<size_t>(id);
                if (!live.test(i)) return;
                for (const Bitmap* bits : marked_)
                    if (!bits->test(i)) return;
                for (int p : checked_)
                    if (!matches(p, cond.values[p], id)) return;
                out.set(i);
            });
        }
    }

   private:
    // Upper bound on the number of IDs predicate `p` matches.
    size_t estimate(int p, const PredicateValue& v) const {
        const Predicate& pred = exp_.predicates()[p];
        if (pred.kind == PredicateKind::kRange) {
            size_t n = 0;
            for (const auto& [low, high] : v.intervals) {
                auto [first, last] = index_.range_positions(pred.attribute, low, high);
                n += last - first;
            }
            return n;
        }
        if (pred.kind == PredicateKind::kLabelAny) {
            size_t n = 0;
            for (int32_t label : v.labels) n += index_.posting(pred.attribute, label).size();
            return std::min(n, index_.count());
        }
        if (v.labels.empty()) return index_.count();
        size_t n = index_.posting(pred.attribute, v.labels[0]).size();
        for (int32_t label : v.labels) n = std::min(n, index_.posting(pred.attribute, label).size());
        return n;
    }

    // Call f(id) for every ID that predicate `p` matches (each ID once).
    template <typename F>
    void for_each_match(int p, const PredicateValue& v, F&& f) const {
        const Predicate& pred = exp_.predicates()[p];
        if (pred.kind == PredicateKind::kRange) {
            // Intervals are disjoint, so no ID is visited twice.
            for (const auto& [low, high] : v.intervals) {
                auto [first, last] = index_.range_positions(pred.attribute, low, high);
                for (size_t i = first; i < last; ++i) f(index_.ordered_id(pred.attribute, i));
            }
            return;
        }
        if (pred.kind == PredicateKind::kLabelAny) {
            // Each ID is visited under the smallest of its labels that is wanted.
            std::vector<int32_t> wanted(v.labels);
            std::sort(wanted.begin(), wanted.end());
            wanted.erase(std::unique(wanted.begin(), wanted.end()), wanted.end());
            const Attribute& attr = exp_.attributes()[pred.attribute];
            for (int32_t label : wanted) {
                for (int32_t id : index_.posting(pred.attribute, label)) {
                    auto [b, e] = attr.labels_of(id);
                    const int32_t* l = b;
                    while (l != e && !std::binary_search(wanted.begin(), wanted.end(), *l)) ++l;
                    if (*l == label) f(static_cast<int64_t>(id));
                }
            }
            return;
        }
        if (v.labels.empty()) {  // no label required: every ID matches
            for (size_t id = 0; id < index_.count(); ++id) f(static_cast<int64_t>(id));
            return;
        }
        // Walk the shortest posting list; the other labels are checked per ID.
        size_t best = 0;
        for (size_t i = 1; i < v.labels.size(); ++i)
            if (index_.posting(pred.attribute, v.labels[i]).size() < index_.posting(pred.attribute, v.labels[best]).size())
                best = i;
        const IdSpan posting = index_.posting(pred.attribute, v.labels[best]);
        if (v.labels.size() == 1) {
            for (int32_t id : posting) f(static_cast<int64_t>(id));
            return;
        }
        const Attribute& attr = exp_.attributes()[pred.attribute];
        for (int32_t id : posting) {
            auto [b, e] = attr.labels_of(id);
            bool all = true;
            for (size_t i = 0; i < v.labels.size() && all; ++i)
                if (i != best) all = std::binary_search(b, e, v.labels[i]);
            if (all) f(static_cast<int64_t>(id));
        }
    }

    // Whether `id` satisfies predicate `p`.
    bool matches(int p, const PredicateValue& v, int64_t id) const {
        const Predicate& pred = exp_.predicates()[p];
        const Attribute& attr = exp_.attributes()[pred.attribute];
        if (pred.kind == PredicateKind::kRange) {
            double x = attr.values[static_cast<size_t>(id)];
            for (const auto& [low, high] : v.intervals)
                if (low <= x && x <= high) return true;
            return false;
        }
        auto [b, e] = attr.labels_of(id);
        if (pred.kind == PredicateKind::kLabelAny) {
            for (int32_t label : v.labels)
                if (std::binary_search(b, e, label)) return true;
            return false;
        }
        for (int32_t label : v.labels)
            if (!std::binary_search(b, e, label)) return false;
        return true;
    }

    const Problem& exp_;
    const AttributeIndex& index_;
    std::vector<Bitmap> scratch_;  // one per predicate; contents never outlive evaluate()
    std::vector<const Bitmap*> marked_;
    std::vector<int> checked_;
};

}  // namespace bfct_bench
