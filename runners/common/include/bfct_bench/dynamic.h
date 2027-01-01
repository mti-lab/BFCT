// Replaying the update operations of a dynamic problem
// (src/bfct_bench/problem.py, "Operations").
//
// read_update() reads one operation's input files and checks them against the
// format. DatasetState holds which IDs are known and which are live, checks
// that an update fits the current state, and applies it to the live IDs and to
// the problem's attribute values. A runner reads and checks an update
// before its timed region and applies it to its method inside; the exact
// runner and the ground truth tool apply it to DatasetState only.
//
// ConditionIndex keeps the condition evaluator's AttributeIndex (condition.h)
// in step with the updates. It is benchmark infrastructure, not part of a
// method: it is rebuilt before the next search (default) or right after each
// update operation, outside every timed region.
#pragma once

#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

#include "bfct_bench/condition.h"
#include "bfct_bench/problem.h"
#include "bfct_bench/npy.h"

namespace bfct_bench {

// One update operation with its inputs.
struct Update {
    std::string op, op_id;  // op: insert, delete or update_attr
    int stage = 0;
    size_t count = 0;  // number of items
    // insert: the IDs [first_id, first_id + count).
    int64_t first_id = 0;
    // delete, update_attr: the target IDs, in file order.
    std::vector<int64_t> ids;
    // update_attr: the attribute (index into Problem::attributes) and the
    // new value of each target, widened to double (exact for int32 and float32).
    int attribute = -1;
    std::vector<double> values;
};

inline bool is_update_op(const std::string& op) { return op == "insert" || op == "delete" || op == "update_attr"; }

// Read the inputs of an update operation and check what the files alone
// decide: shapes, dtypes, ID range, the order of delete targets and the value
// range of update_attr. Whether the IDs are live is checked by DatasetState.
inline Update read_update(const Problem& exp, const Operation& op) {
    Update u;
    u.op = op.op;
    u.op_id = op.op_id;
    u.stage = op.stage;
    const std::string where = "operation " + op.op_id;
    const int64_t n = static_cast<int64_t>(exp.base().count);
    const json& count = op.raw.at("count");
    if (!count.is_number_integer() || count.get<int64_t>() < 1) throw std::runtime_error(where + ": count must be >= 1");
    u.count = count.get<size_t>();
    if (op.op == "insert") {
        u.first_id = op.raw.at("first_id").get<int64_t>();
        if (u.first_id < 0 || u.first_id + static_cast<int64_t>(u.count) > n)
            throw std::runtime_error(where + ": IDs out of range");
        return u;
    }
    if (op.op != "delete" && op.op != "update_attr") throw std::runtime_error(where + ": not an update operation");
    const std::string dir = exp.path("updates/" + op.op_id + "/");
    NpyArray ids = read_npy(dir + "ids.npy", "<i8");
    if (ids.shape != std::vector<size_t>{u.count}) throw std::runtime_error(where + ": ids.npy does not hold count IDs");
    u.ids.assign(ids.as<int64_t>(), ids.as<int64_t>() + u.count);
    for (size_t i = 0; i < u.count; ++i) {
        if (u.ids[i] < 0 || u.ids[i] >= n) throw std::runtime_error(where + ": ID out of range");
        if (op.op == "delete" && i > 0 && u.ids[i] <= u.ids[i - 1])
            throw std::runtime_error(where + ": delete IDs must be strictly ascending");
    }
    if (op.op == "delete") return u;

    u.attribute = exp.attribute_index(op.raw.at("attribute").get<std::string>());
    const Attribute& a = exp.attributes()[static_cast<size_t>(u.attribute)];
    if (a.kind != AttributeKind::kNumeric) throw std::runtime_error(where + ": update_attr needs a numeric attribute");
    const bool int32 = a.dtype == "int32";
    NpyArray values = read_npy(dir + "values.npy", int32 ? "<i4" : "<f4");
    if (values.shape != std::vector<size_t>{u.count})
        throw std::runtime_error(where + ": values.npy does not hold count values");
    u.values.resize(u.count);
    for (size_t i = 0; i < u.count; ++i) {
        const double v = int32 ? values.as<int32_t>()[i] : values.as<float>()[i];
        if (!std::isfinite(v) || v < a.min || v > a.max)
            throw std::runtime_error(where + ": value outside the declared range of " + a.name);
        u.values[i] = v;
    }
    return u;
}

// The IDs known so far (insert adds them in order) and the live ones among
// them, as a bitmap over every ID of the base file.
class DatasetState {
   public:
    DatasetState(size_t n, size_t initial) : live_(n), known_(initial), live_count_(initial) {
        if (initial > n) throw std::runtime_error("build: count exceeds the base vectors");
        for (size_t id = 0; id < initial; ++id) live_.set(id);
    }

    const Bitmap& live() const { return live_; }
    size_t known() const { return known_; }
    size_t live_count() const { return live_count_; }

    // Check that `u` can be applied now: inserted IDs continue the known IDs,
    // and the targets of delete and update_attr are live (and, for
    // update_attr, unique). Throws otherwise, before anything is applied.
    void check(const Update& u) const {
        const std::string where = "operation " + u.op_id;
        if (u.op == "insert") {
            if (u.first_id != static_cast<int64_t>(known_))
                throw std::runtime_error(where + ": first_id must equal the number of known IDs");
            return;
        }
        Bitmap seen(live_.size());
        for (int64_t id : u.ids) {
            const size_t i = static_cast<size_t>(id);
            if (!live_.test(i)) throw std::runtime_error(where + ": ID " + std::to_string(id) + " is not live");
            if (seen.test(i)) throw std::runtime_error(where + ": ID " + std::to_string(id) + " appears twice");
            seen.set(i);
        }
    }

    // Apply item `i` of a checked update to the live IDs and the attributes.
    void apply_item(const Update& u, size_t i, Problem& exp) {
        if (u.op == "insert") {
            live_.set(static_cast<size_t>(u.first_id) + i);
            ++known_;
            ++live_count_;
        } else if (u.op == "delete") {
            live_.reset(static_cast<size_t>(u.ids[i]));
            --live_count_;
        } else {
            exp.set_value(u.attribute, u.ids[i], u.values[i]);
        }
    }

    void apply(const Update& u, Problem& exp) {
        for (size_t i = 0; i < u.count; ++i) apply_item(u, i, exp);
    }

   private:
    Bitmap live_;
    size_t known_;
    size_t live_count_;
};

// When the shared condition evaluator's index is brought up to date after an
// update (run.json update.condition_index):
// - kBeforeSearch ("before_search", the default): an update only marks what
//   it made stale, and the next get() rebuilds it once, however many updates
//   came before. A problem without searches never rebuilds.
// - kAfterUpdate ("after_update"): every insert and update_attr rebuilds
//   right away, so each operation reports the time of its own rebuild.
// Searches see the same index either way.
enum class ConditionIndexRefresh { kBeforeSearch, kAfterUpdate };

inline ConditionIndexRefresh parse_condition_index_refresh(const std::string& name) {
    if (name == "before_search") return ConditionIndexRefresh::kBeforeSearch;
    if (name == "after_update") return ConditionIndexRefresh::kAfterUpdate;
    throw std::runtime_error("run.json: update.condition_index must be before_search or after_update");
}

// The condition evaluator's AttributeIndex over the known IDs, with the
// current attribute values. An insert makes all of it stale (the IDs change),
// an update_attr only the updated attribute, a delete nothing (the live
// bitmap excludes deleted IDs). Callers call get() and updated() outside
// their timed regions.
class ConditionIndex {
   public:
    ConditionIndex(const Problem& exp, size_t known,
                   ConditionIndexRefresh refresh = ConditionIndexRefresh::kBeforeSearch)
        : exp_(exp), known_(known), refresh_(refresh), stale_attributes_(exp.attributes().size(), false) {}

    // Note an applied update; `known` is the number of known IDs after it.
    // Returns the seconds of the rebuild it caused with kAfterUpdate (0 for a
    // delete), and null with kBeforeSearch, where the rebuild is deferred.
    json updated(const Update& u, size_t known) {
        known_ = known;
        if (u.op == "insert") stale_all_ = true;
        if (u.op == "update_attr") stale_attributes_[static_cast<size_t>(u.attribute)] = true;
        if (refresh_ == ConditionIndexRefresh::kBeforeSearch) return nullptr;
        const double before = update_seconds_;
        get();
        return update_seconds_ - before;
    }

    // The index, brought up to date. The first call builds it (callers time
    // that themselves); every later rebuild adds to update_seconds().
    const AttributeIndex& get() {
        if (!index_) {
            index_ = std::make_unique<AttributeIndex>(exp_, known_);
            clear_stale();
            return *index_;
        }
        if (!stale_all_ && std::find(stale_attributes_.begin(), stale_attributes_.end(), true) == stale_attributes_.end())
            return *index_;
        const auto t0 = std::chrono::steady_clock::now();
        if (stale_all_) {
            index_.reset();  // release the old index before building the new one
            index_ = std::make_unique<AttributeIndex>(exp_, known_);
        } else {
            for (size_t a = 0; a < stale_attributes_.size(); ++a)
                if (stale_attributes_[a]) index_->rebuild(exp_, static_cast<int>(a));
        }
        clear_stale();
        update_seconds_ += std::chrono::duration<double>(std::chrono::steady_clock::now() - t0).count();
        return *index_;
    }

    // Seconds spent rebuilding the index after updates so far (not counting
    // the first build).
    double update_seconds() const { return update_seconds_; }

   private:
    void clear_stale() {
        stale_all_ = false;
        std::fill(stale_attributes_.begin(), stale_attributes_.end(), false);
    }

    const Problem& exp_;
    size_t known_;
    ConditionIndexRefresh refresh_;
    std::unique_ptr<AttributeIndex> index_;
    bool stale_all_ = false;
    std::vector<bool> stale_attributes_;
    double update_seconds_ = 0.0;
};

}  // namespace bfct_bench
