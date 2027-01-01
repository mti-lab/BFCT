// Top-k selection by (distance, ID), shared by the exact runner and the
// ground truth tool so that both return the same IDs.
//
// (distance, ID) is a total order, so the kept set and its order do not depend
// on the order in which candidates are pushed.
#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <queue>
#include <utility>
#include <vector>

namespace bfct_bench {

// A max-heap whose top is the current worst entry.
class TopK {
   public:
    explicit TopK(size_t k) : k_(k) {}
    void push(double d, int64_t id) {
        std::pair<double, int64_t> e{d, id};
        if (heap_.size() < k_) {
            heap_.push(e);
        } else if (e < heap_.top()) {
            heap_.pop();
            heap_.push(e);
        }
    }
    // Write the IDs nearest first, padded with -1. Leaves the heap empty.
    void drain(int64_t* out) {
        size_t n = heap_.size();
        for (size_t i = k_; i > n; --i) out[i - 1] = -1;
        for (size_t i = n; i > 0; --i) {
            out[i - 1] = heap_.top().second;
            heap_.pop();
        }
    }

   private:
    size_t k_;
    std::priority_queue<std::pair<double, int64_t>> heap_;
};

// TopK that also collects the ties of the ground truth (src/bfct_bench/problem.py):
// once k entries are kept, the IDs outside them at the same distance as the
// k-th entry. Used by the ground truth tool only; the exact runner uses TopK.
//
// The kept set is the top k by (distance, ID), and the ties are every pushed
// ID at the final k-th distance that is not kept, so neither depends on the
// push order. Invariant while the heap is full: ties_ holds exactly the pushed,
// unkept IDs at the distance of the heap top.
class TopKTies {
   public:
    explicit TopKTies(size_t k) : k_(k) {}
    void push(double d, int64_t id) {
        std::pair<double, int64_t> e{d, id};
        if (heap_.size() < k_) {
            heap_.push(e);
            return;
        }
        if (k_ == 0) return;
        const std::pair<double, int64_t> top = heap_.top();
        if (d > top.first) return;
        if (!(e < top)) {
            // Same distance as the k-th entry, larger ID: a tie.
            ties_.push_back(id);
            return;
        }
        heap_.pop();
        heap_.push(e);
        if (heap_.top().first < top.first) {
            // The k-th distance shrank: the evicted entry and the old ties are
            // farther than the new k-th entry.
            ties_.clear();
        } else {
            // The k-th distance is unchanged: the evicted entry becomes a tie.
            ties_.push_back(top.second);
        }
    }
    // Write the IDs nearest first, padded with -1, and return the ties in
    // ascending ID order. *boundary is set to the number of written entries at
    // the distance of the farthest one (they are the last ones), or to 0 when
    // fewer than k entries were kept. Leaves the object empty.
    std::vector<int64_t> drain(int64_t* out, int64_t* boundary) {
        size_t n = heap_.size();
        for (size_t i = k_; i > n; --i) out[i - 1] = -1;
        *boundary = 0;
        const double farthest = n ? heap_.top().first : 0.0;
        for (size_t i = n; i > 0; --i) {
            if (n == k_ && heap_.top().first == farthest) ++*boundary;
            out[i - 1] = heap_.top().second;
            heap_.pop();
        }
        std::vector<int64_t> ties;
        ties.swap(ties_);
        std::sort(ties.begin(), ties.end());
        return ties;
    }

   private:
    size_t k_;
    std::priority_queue<std::pair<double, int64_t>> heap_;
    std::vector<int64_t> ties_;
};

}  // namespace bfct_bench
