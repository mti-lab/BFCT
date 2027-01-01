// Reading a problem directory (src/bfct_bench/problem.py): the manifest,
// the operations, the attributes and the per-query conditions.
//
// Numeric attribute values are held in memory, so that the update_attr
// operations of a dynamic problem can change them (dynamic.h).
//
// Conditions are parsed and expanded into disjunctive normal form here, before
// any timed region; condition.h evaluates them.
#pragma once

#include <cctype>
#include <cmath>
#include <cstdint>
#include <fstream>
#include <map>
#include <nlohmann/json.hpp>
#include <optional>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "bfct_bench/npy.h"
#include "bfct_bench/vectors.h"

namespace bfct_bench {

using json = nlohmann::json;

inline json read_json_file(const std::string& path) {
    std::ifstream in(path);
    if (!in) throw std::runtime_error(path + ": cannot open");
    return json::parse(in);
}

// ---------------------------------------------------------------------------
// Attributes

enum class AttributeKind { kNumeric, kLabel };

struct Attribute {
    std::string name;
    AttributeKind kind = AttributeKind::kNumeric;
    // Numeric: the declared dtype ("int32" or "float32") and value range, and
    // the values by ID widened to double (exact for int32 and float32).
    std::string dtype;
    double min = 0.0, max = 0.0;
    std::vector<double> values;
    // Label: CSR arrays mapped from the problem directory.
    NpyArray offsets, labels;
    int64_t cardinality = 0;

    // Labels of `id`, ascending.
    std::pair<const int32_t*, const int32_t*> labels_of(int64_t id) const {
        const int64_t* off = offsets.as<int64_t>();
        const int32_t* lab = labels.as<int32_t>();
        return {lab + off[id], lab + off[id + 1]};
    }
};

// ---------------------------------------------------------------------------
// Conditions

// kLabel: the ID holds every label of the value; kLabelAny: at least one of them.
enum class PredicateKind { kRange, kLabel, kLabelAny };

struct Predicate {
    std::string id;
    int attribute = -1;  // index into Problem::attributes
    PredicateKind kind = PredicateKind::kRange;
};

// The value of one predicate for one query.
struct PredicateValue {
    std::vector<std::pair<double, double>> intervals;  // range: inclusive, ascending, disjoint
    std::vector<int32_t> labels;                       // label: all of them; label_any: any of them
};

// One query's condition. `values` is indexed like Problem::predicates; the
// expression's DNF is shared by every query (Problem::dnf).
struct Condition {
    std::vector<PredicateValue> values;
};

namespace detail {

// Expression parser: predicate IDs, `and`, `or` and parentheses; `and` binds
// tighter. Produces DNF directly: a list of terms, each a list of predicate
// indices.
class ExpressionParser {
   public:
    ExpressionParser(const std::string& text, const std::map<std::string, int>& ids) : ids_(ids) {
        size_t i = 0;
        while (i < text.size()) {
            char c = text[i];
            if (std::isspace(static_cast<unsigned char>(c))) {
                ++i;
            } else if (c == '(' || c == ')') {
                tokens_.emplace_back(1, c);
                ++i;
            } else if (std::isalpha(static_cast<unsigned char>(c)) || c == '_') {
                size_t j = i;
                while (j < text.size() && (std::isalnum(static_cast<unsigned char>(text[j])) || text[j] == '_')) ++j;
                tokens_.push_back(text.substr(i, j - i));
                i = j;
            } else {
                throw std::runtime_error("expression " + text + ": unexpected character");
            }
        }
        text_ = text;
    }

    std::vector<std::vector<int>> parse() {
        auto dnf = parse_or();
        if (pos_ != tokens_.size()) throw std::runtime_error("expression " + text_ + ": trailing tokens");
        for (const auto& [id, index] : ids_)
            if (leaf_count_[index] != 1)
                throw std::runtime_error("expression " + text_ + ": predicate " + id + " must appear exactly once");
        return dnf;
    }

   private:
    using Dnf = std::vector<std::vector<int>>;

    const std::string* peek() const { return pos_ < tokens_.size() ? &tokens_[pos_] : nullptr; }
    std::string take() {
        if (pos_ >= tokens_.size()) throw std::runtime_error("expression " + text_ + ": unexpected end");
        return tokens_[pos_++];
    }

    Dnf parse_or() {
        Dnf out = parse_and();
        while (peek() && *peek() == "or") {
            take();
            Dnf rhs = parse_and();
            out.insert(out.end(), rhs.begin(), rhs.end());
        }
        return out;
    }

    Dnf parse_and() {
        Dnf out = parse_primary();
        while (peek() && *peek() == "and") {
            take();
            Dnf rhs = parse_primary();
            Dnf product;
            for (const auto& l : out)
                for (const auto& r : rhs) {
                    auto term = l;
                    term.insert(term.end(), r.begin(), r.end());
                    product.push_back(std::move(term));
                }
            out = std::move(product);
        }
        return out;
    }

    Dnf parse_primary() {
        std::string tok = take();
        if (tok == "(") {
            Dnf inner = parse_or();
            if (take() != ")") throw std::runtime_error("expression " + text_ + ": missing ')'");
            return inner;
        }
        auto it = ids_.find(tok);
        if (it == ids_.end()) throw std::runtime_error("expression " + text_ + ": unknown predicate " + tok);
        leaf_count_[it->second]++;
        return {{it->second}};
    }

    const std::map<std::string, int>& ids_;
    std::vector<std::string> tokens_;
    std::string text_;
    size_t pos_ = 0;
    std::map<int, int> leaf_count_;
};

}  // namespace detail

// ---------------------------------------------------------------------------
// Problem

struct DatasetFile {
    std::string format, dtype;
    size_t count = 0, dim = 0;
};

struct Operation {
    json raw;
    std::string op, op_id;
    int stage = 0;
};

class Problem {
   public:
    explicit Problem(const std::string& root) : root_(root) {
        manifest_ = read_json_file(path("manifest.json"));
        if (manifest_.at("format_version").get<int>() != 1) throw std::runtime_error("format_version is not 1");
        name_ = manifest_.at("name").get<std::string>();
        metric_name_ = manifest_.at("dataset").at("metric").get<std::string>();
        metric_ = parse_metric(metric_name_);  // a metric the format does not define is an error
        for (const char* role : {"base", "query"}) {
            const json& m = manifest_.at("dataset").at(role);
            DatasetFile f{m.at("format").get<std::string>(), m.at("dtype").get<std::string>(),
                          m.at("count").get<size_t>(), m.at("dim").get<size_t>()};
            (std::string(role) == "base" ? base_ : query_) = f;
        }
        // The runners search the base vectors with the query vectors.
        if (base_.dim != query_.dim)
            throw std::runtime_error("the base vectors have dimension " + std::to_string(base_.dim) +
                                     " but the query vectors " + std::to_string(query_.dim));
        top_k_ = manifest_.at("top_k").get<int>();

        std::map<std::string, int> attr_index;
        for (const json& decl : manifest_.at("attributes")) {
            Attribute a;
            a.name = decl.at("name").get<std::string>();
            std::string kind = decl.at("kind").get<std::string>();
            if (kind == "numeric") {
                a.kind = AttributeKind::kNumeric;
                std::string dtype = decl.at("dtype").get<std::string>();
                a.dtype = dtype;
                a.min = decl.at("min").get<double>();
                a.max = decl.at("max").get<double>();
                NpyArray arr = read_npy(path("attributes/" + a.name + ".npy"));
                if (arr.shape != std::vector<size_t>{base_.count})
                    throw std::runtime_error("attribute " + a.name + ": wrong shape");
                a.values.resize(base_.count);
                if (dtype == "int32" && arr.descr == "<i4") {
                    for (size_t i = 0; i < base_.count; ++i) a.values[i] = arr.as<int32_t>()[i];
                } else if (dtype == "float32" && arr.descr == "<f4") {
                    for (size_t i = 0; i < base_.count; ++i) a.values[i] = arr.as<float>()[i];
                    // A NaN fails every comparison, so it would break the sorted
                    // orders the runners keep; the format requires every value
                    // to lie in [min, max].
                    for (size_t i = 0; i < base_.count; ++i)
                        if (std::isnan(a.values[i]))
                            throw std::runtime_error("attribute " + a.name + ": NaN at ID " + std::to_string(i));
                } else {
                    throw std::runtime_error("attribute " + a.name + ": dtype " + arr.descr + " does not match " + dtype);
                }
            } else if (kind == "label") {
                a.kind = AttributeKind::kLabel;
                a.cardinality = decl.at("cardinality").get<int64_t>();
                a.offsets = read_npy(path("attributes/" + a.name + ".offsets.npy"), "<i8");
                a.labels = read_npy(path("attributes/" + a.name + ".labels.npy"), "<i4");
                if (a.offsets.shape != std::vector<size_t>{base_.count + 1} ||
                    a.labels.count() != static_cast<size_t>(a.offsets.as<int64_t>()[base_.count]))
                    throw std::runtime_error("attribute " + a.name + ": bad CSR arrays");
            } else {
                throw std::runtime_error("attribute " + a.name + ": unknown kind " + kind);
            }
            attr_index[a.name] = static_cast<int>(attributes_.size());
            attributes_.push_back(std::move(a));
        }

        std::map<std::string, int> pred_index;
        for (const auto& [id, decl] : manifest_.at("predicates").items()) {
            Predicate p;
            p.id = id;
            std::string attr = decl.at("attribute").get<std::string>();
            if (!attr_index.count(attr)) throw std::runtime_error("predicate " + id + ": unknown attribute " + attr);
            p.attribute = attr_index[attr];
            std::string kind = decl.at("kind").get<std::string>();
            AttributeKind ak = attributes_[p.attribute].kind;
            if (kind == "range" && ak == AttributeKind::kNumeric) {
                p.kind = PredicateKind::kRange;
            } else if (kind == "label" && ak == AttributeKind::kLabel) {
                p.kind = PredicateKind::kLabel;
            } else if (kind == "label_any" && ak == AttributeKind::kLabel) {
                p.kind = PredicateKind::kLabelAny;
            } else {
                throw std::runtime_error("predicate " + id + ": kind " + kind + " does not fit attribute " + attr);
            }
            pred_index[id] = static_cast<int>(predicates_.size());
            predicates_.push_back(p);
        }
        // A problem without search operations may declare no predicate;
        // its expression is then empty and its DNF has no term.
        const std::string expression = manifest_.at("expression").get<std::string>();
        if (!predicates_.empty() || !expression.empty())
            dnf_ = detail::ExpressionParser(expression, pred_index).parse();

        std::ifstream ops(path("ops.jsonl"));
        if (!ops) throw std::runtime_error("ops.jsonl: cannot open");
        std::string line;
        while (std::getline(ops, line)) {
            if (line.empty()) continue;
            Operation op;
            op.raw = json::parse(line);
            op.op = op.raw.at("op").get<std::string>();
            op.op_id = op.raw.at("op_id").get<std::string>();
            op.stage = op.raw.at("stage").get<int>();
            ops_.push_back(std::move(op));
        }
        if (ops_.empty() || ops_[0].op != "build") throw std::runtime_error("the first operation must be build");
        if (ops_[0].raw.at("count").get<size_t>() > base_.count)
            throw std::runtime_error("the build operation has more IDs than the base vectors");
        for (size_t i = 1; i < ops_.size(); ++i) {
            if (ops_[i].op == "build") throw std::runtime_error("build must appear exactly once");
            // Reject an unknown operation here, before a runner does any work.
            if (ops_[i].op != "search" && ops_[i].op != "insert" && ops_[i].op != "delete" &&
                ops_[i].op != "update_attr")
                throw std::runtime_error("operation " + ops_[i].op_id + ": unknown operation " + ops_[i].op);
            if (ops_[i].op == "search" && predicates_.empty())
                throw std::runtime_error("a search operation needs at least one predicate");
        }
    }

    std::string path(const std::string& rel) const { return root_ + "/" + rel; }
    const json& manifest() const { return manifest_; }
    const std::string& name() const { return name_; }
    Metric metric() const { return metric_; }
    const std::string& metric_name() const { return metric_name_; }
    const DatasetFile& base() const { return base_; }
    const DatasetFile& query() const { return query_; }
    int top_k() const { return top_k_; }
    const std::vector<Attribute>& attributes() const { return attributes_; }
    // Index of the attribute called `name` in attributes().
    int attribute_index(const std::string& name) const {
        for (size_t i = 0; i < attributes_.size(); ++i)
            if (attributes_[i].name == name) return static_cast<int>(i);
        throw std::runtime_error("unknown attribute " + name);
    }
    // Set one numeric attribute value (update_attr; see dynamic.h).
    void set_value(int attribute, int64_t id, double value) {
        attributes_[static_cast<size_t>(attribute)].values[static_cast<size_t>(id)] = value;
    }
    // Whether the problem changes the index after the build.
    bool is_static() const {
        for (const Operation& op : ops_)
            if (op.op != "build" && op.op != "search") return false;
        return true;
    }
    const std::vector<Predicate>& predicates() const { return predicates_; }
    const std::vector<std::vector<int>>& dnf() const { return dnf_; }
    const std::vector<Operation>& ops() const { return ops_; }

    // ID -> base-file row, or empty for the identity mapping.
    std::optional<NpyArray> id_to_row() const {
        std::ifstream probe(path("id_to_row.npy"));
        if (!probe) return std::nullopt;
        NpyArray arr = read_npy(path("id_to_row.npy"), "<i8");
        if (arr.shape != std::vector<size_t>{base_.count}) throw std::runtime_error("id_to_row.npy: wrong shape");
        return arr;
    }

    // Query rows evaluated at a checkpoint (all rows if queries.npy is absent).
    std::vector<int64_t> query_rows(const std::string& checkpoint) const {
        std::string p = path("checkpoints/" + checkpoint + "/queries.npy");
        std::ifstream probe(p);
        std::vector<int64_t> rows;
        if (!probe) {
            for (size_t i = 0; i < query_.count; ++i) rows.push_back(static_cast<int64_t>(i));
            return rows;
        }
        NpyArray arr = read_npy(p, "<i8");
        rows.assign(arr.as<int64_t>(), arr.as<int64_t>() + arr.count());
        return rows;
    }

    // The conditions of every query row of a workload. A label outside
    // [0, cardinality) of its attribute is an error, so that every runner
    // either reads the same condition or fails (no runner drops such a label).
    std::vector<Condition> conditions(const std::string& workload) const {
        std::string p = path("workloads/" + workload + "/filters.jsonl");
        std::ifstream in(p);
        if (!in) throw std::runtime_error(p + ": cannot open");
        std::vector<Condition> out;
        std::string line;
        while (std::getline(in, line)) {
            if (line.empty()) continue;
            json j = json::parse(line);
            Condition c;
            c.values.resize(predicates_.size());
            for (size_t i = 0; i < predicates_.size(); ++i) {
                const Predicate& pred = predicates_[i];
                const json& v = j.at(pred.id);
                if (pred.kind == PredicateKind::kRange) {
                    for (const json& iv : v.at("intervals"))
                        c.values[i].intervals.emplace_back(iv.at(0).get<double>(), iv.at(1).get<double>());
                } else {
                    const int64_t cardinality = attributes_[static_cast<size_t>(pred.attribute)].cardinality;
                    for (const json& l : v.at("labels")) {
                        // Read as int64 so that a value beyond int32 is reported, not truncated.
                        const int64_t label = l.get<int64_t>();
                        if (label < 0 || label >= cardinality)
                            throw std::runtime_error(p + ": line " + std::to_string(out.size() + 1) + ": predicate " +
                                                     pred.id + ": label " + std::to_string(label) +
                                                     " outside [0, " + std::to_string(cardinality) + ")");
                        c.values[i].labels.push_back(static_cast<int32_t>(label));
                    }
                }
            }
            out.push_back(std::move(c));
        }
        if (out.size() != query_.count) throw std::runtime_error(p + ": one line per query row is required");
        return out;
    }

   private:
    std::string root_;
    json manifest_;
    std::string name_, metric_name_;
    Metric metric_ = Metric::kL2;
    DatasetFile base_, query_;
    int top_k_ = 0;
    std::vector<Attribute> attributes_;
    std::vector<Predicate> predicates_;
    std::vector<std::vector<int>> dnf_;
    std::vector<Operation> ops_;
};

// For runners that take one label condition per attribute and DNF term (BFCT,
// EMA): the first label_any predicate that shares its attribute with another
// predicate of the same term, and that other predicate; nullopt if none.
inline std::optional<std::pair<const Predicate*, const Predicate*>> label_any_sharing_attribute(
    const Problem& exp) {
    for (const auto& term : exp.dnf()) {
        for (int p : term) {
            const Predicate& any = exp.predicates()[static_cast<size_t>(p)];
            if (any.kind != PredicateKind::kLabelAny) continue;
            for (int q : term) {
                const Predicate& other = exp.predicates()[static_cast<size_t>(q)];
                if (q != p && other.attribute == any.attribute) return std::make_pair(&any, &other);
            }
        }
    }
    return std::nullopt;
}

}  // namespace bfct_bench
