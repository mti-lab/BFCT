// The faiss metric of a Metric, for the runners built on a faiss tree (faiss,
// ACORN, EMA). Only those runners include this header; it needs the faiss
// headers of the tree the runner builds with.
#pragma once

#include <faiss/MetricType.h>

#include <stdexcept>

#include "bfct_bench/vectors.h"

namespace bfct_bench {

inline faiss::MetricType to_faiss_metric(Metric metric) {
    switch (metric) {
        case Metric::kL2:
            return faiss::METRIC_L2;
        case Metric::kIp:
            return faiss::METRIC_INNER_PRODUCT;
    }
    throw std::logic_error("to_faiss_metric: unhandled metric");
}

}  // namespace bfct_bench
