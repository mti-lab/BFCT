// The hnswlib distance space of a metric, for the runners whose method takes
// the space as an argument. Include it after the method's own hnswlib.h: each
// method brings its own copy of the library.
//
// hnswlib's inner-product space uses the distance 1 - <a, b>, which can be
// negative; the graph code only compares distances.
#pragma once

#include <cstddef>
#include <memory>
#include <stdexcept>

#include "bfct_bench/vectors.h"

namespace bfct_bench {

inline std::unique_ptr<hnswlib::SpaceInterface<float>> make_hnsw_space(Metric metric, size_t dim) {
    switch (metric) {
        case Metric::kL2:
            return std::make_unique<hnswlib::L2Space>(dim);
        case Metric::kIp:
            return std::make_unique<hnswlib::InnerProductSpace>(dim);
    }
    throw std::logic_error("make_hnsw_space: unhandled metric");
}

}  // namespace bfct_bench
