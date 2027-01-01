// The inline filter of the faiss runner. Only runners built on a faiss tree
// may include this header; it needs the faiss headers of the tree the runner
// builds with. (The ACORN runner keeps its own selector, which also remembers
// each ID's verdict; acorn_runner.cpp, MemoSelector.)
#pragma once

#include <faiss/impl/IDSelector.h>

#include <cstddef>

#include "bfct_bench/inline_filter.h"

namespace bfct_bench {

// The search's view of a query's condition with filter = inline: the
// condition evaluated on the attributes of each ID the search asks about (the
// live bitmap included, since the graph keeps deleted vectors).
struct InlineSelector : faiss::IDSelector {
    explicit InlineSelector(const InlineCondition& cond) : cond_(cond) {}
    bool is_member(faiss::idx_t id) const override { return cond_(static_cast<size_t>(id)); }

   private:
    const InlineCondition& cond_;
};

}  // namespace bfct_bench
