// Dataset vector files and distances (src/bfct_bench/problem.py, "Vectors").
//
// Files are mapped and read in their own dtype. Every distance a runner
// computes itself goes through distance<M>() below, with M chosen by the
// manifest's `metric`, so that a metric is defined in one place.
#pragma once

#include <cstdint>
#include <cstring>
#include <memory>
#include <stdexcept>
#include <string>
#include <type_traits>

#include "bfct_bench/npy.h"

namespace bfct_bench {

enum class DType { kFloat32, kUint8 };

inline DType parse_dtype(const std::string& s) {
    if (s == "float32") return DType::kFloat32;
    if (s == "uint8") return DType::kUint8;
    throw std::runtime_error("unknown vector dtype " + s);
}

inline const char* dtype_name(DType d) { return d == DType::kFloat32 ? "float32" : "uint8"; }

inline size_t dtype_size(DType d) { return d == DType::kFloat32 ? 4 : 1; }

// A mapped vector file. Row i starts at data() + i * stride().
class VectorFile {
   public:
    VectorFile(const std::string& path, const std::string& format, bool populate = false) {
        file_ = std::make_shared<MappedFile>(path, populate);
        const uint8_t* p = file_->data();
        size_t size = file_->size();
        auto read_u32 = [&](size_t off) {
            if (off + 4 > size) throw std::runtime_error(path + ": truncated");
            uint32_t v;
            std::memcpy(&v, p + off, 4);
            return v;
        };
        if (format == "fvecs" || format == "bvecs") {
            dtype_ = format == "fvecs" ? DType::kFloat32 : DType::kUint8;
            dim_ = read_u32(0);
            stride_ = 4 + dim_ * dtype_size(dtype_);
            if (dim_ == 0 || size % stride_ != 0) throw std::runtime_error(path + ": size is not a multiple of the row size");
            count_ = size / stride_;
            for (size_t i = 0; i < count_; ++i)
                if (read_u32(i * stride_) != dim_) throw std::runtime_error(path + ": rows of different dimensions");
            data_ = p + 4;
        } else if (format == "fbin" || format == "u8bin") {
            dtype_ = format == "fbin" ? DType::kFloat32 : DType::kUint8;
            count_ = read_u32(0);
            dim_ = read_u32(4);
            stride_ = dim_ * dtype_size(dtype_);
            if (size != 8 + count_ * stride_) throw std::runtime_error(path + ": size does not match its header");
            data_ = p + 8;
        } else if (format == "npy") {
            // Parse the mapping made above: a second mapping of the same file
            // would count its pages twice in the resident memory.
            npy_ = std::make_shared<NpyArray>(parse_npy(file_));
            if (npy_->shape.size() != 2) throw std::runtime_error(path + ": not a 2-D array");
            if (npy_->descr == "<f4") {
                dtype_ = DType::kFloat32;
            } else if (npy_->descr == "<u1") {
                dtype_ = DType::kUint8;
            } else {
                throw std::runtime_error(path + ": unsupported dtype " + npy_->descr);
            }
            count_ = npy_->shape[0];
            dim_ = npy_->shape[1];
            stride_ = dim_ * dtype_size(dtype_);
            data_ = npy_->data;
        } else {
            throw std::runtime_error("unknown vector format " + format);
        }
    }

    DType dtype() const { return dtype_; }
    size_t count() const { return count_; }
    size_t dim() const { return dim_; }
    size_t stride() const { return stride_; }
    const uint8_t* row(size_t i) const { return data_ + i * stride_; }

    // Copy row i into `out` as float32 (exact for uint8 values).
    void row_as_float(size_t i, float* out) const {
        const uint8_t* r = row(i);
        if (dtype_ == DType::kFloat32) {
            std::memcpy(out, r, dim_ * sizeof(float));
        } else {
            for (size_t j = 0; j < dim_; ++j) out[j] = static_cast<float>(r[j]);
        }
    }

   private:
    std::shared_ptr<MappedFile> file_;
    std::shared_ptr<NpyArray> npy_;
    DType dtype_ = DType::kFloat32;
    size_t count_ = 0, dim_ = 0, stride_ = 0;
    const uint8_t* data_ = nullptr;
};

// The metrics of the format.
enum class Metric { kL2, kIp };

inline Metric parse_metric(const std::string& metric) {
    if (metric == "l2") return Metric::kL2;
    if (metric == "ip") return Metric::kIp;
    throw std::runtime_error("metric " + metric + " is not defined (defined: l2, ip)");
}

// Squared Euclidean distance.
//
// float32: each value is widened to double before subtracting. The squares are
// summed into kLanes partial sums (lane l takes elements l, l + kLanes, ...),
// which are then added in lane order. The order of every addition is fixed by
// this code, so the result does not depend on the instruction set, while the
// independent lanes let the compiler use SIMD. This order is the definition
// of the format: the ground truth tool
// decides equal distances (the ties of the ground truth) with it.
//
// uint8: differences are squared and summed as integers, which is exact in any
// order; int32 partial sums are flushed into an int64 total every kBlock values.
constexpr size_t kLanes = 8;

inline double l2_distance(const float* a, const float* b, size_t dim) {
    double acc[kLanes] = {};
    size_t j = 0;
    for (; j + kLanes <= dim; j += kLanes)
        for (size_t l = 0; l < kLanes; ++l) {
            double d = static_cast<double>(a[j + l]) - static_cast<double>(b[j + l]);
            acc[l] += d * d;
        }
    for (size_t l = 0; j < dim; ++j, ++l) {
        double d = static_cast<double>(a[j]) - static_cast<double>(b[j]);
        acc[l] += d * d;
    }
    double sum = 0.0;
    for (size_t l = 0; l < kLanes; ++l) sum += acc[l];
    return sum;
}

inline double l2_distance(const uint8_t* a, const uint8_t* b, size_t dim) {
    // 4096 * 255^2 < 2^31, so a block's int32 sum cannot overflow.
    constexpr size_t kBlock = 4096;
    int64_t total = 0;
    for (size_t start = 0; start < dim; start += kBlock) {
        size_t end = start + kBlock < dim ? start + kBlock : dim;
        int32_t sum = 0;
        for (size_t j = start; j < end; ++j) {
            int32_t d = static_cast<int32_t>(a[j]) - static_cast<int32_t>(b[j]);
            sum += d * d;
        }
        total += sum;
    }
    return static_cast<double>(total);
}

// Negated inner product, so that a smaller distance is nearer under every
// metric. It is negative for most near pairs, and the top-k code only compares
// distances.
//
// float32: the products are exact in double and are summed in the lanes and
// the order of l2_distance, which define equal distances in the same way.
//
// uint8: products are summed as integers, exact in any order; a block's int32
// sum cannot overflow, as in l2_distance.
inline double ip_distance(const float* a, const float* b, size_t dim) {
    double acc[kLanes] = {};
    size_t j = 0;
    for (; j + kLanes <= dim; j += kLanes)
        for (size_t l = 0; l < kLanes; ++l) acc[l] += static_cast<double>(a[j + l]) * static_cast<double>(b[j + l]);
    for (size_t l = 0; j < dim; ++j, ++l) acc[l] += static_cast<double>(a[j]) * static_cast<double>(b[j]);
    double sum = 0.0;
    for (size_t l = 0; l < kLanes; ++l) sum += acc[l];
    return -sum;
}

inline double ip_distance(const uint8_t* a, const uint8_t* b, size_t dim) {
    constexpr size_t kBlock = 4096;
    int64_t total = 0;
    for (size_t start = 0; start < dim; start += kBlock) {
        size_t end = start + kBlock < dim ? start + kBlock : dim;
        int32_t sum = 0;
        for (size_t j = start; j < end; ++j) sum += static_cast<int32_t>(a[j]) * static_cast<int32_t>(b[j]);
        total += sum;
    }
    return -static_cast<double>(total);
}

// The distance of metric M. A template, so that the choice is made once per
// search and not for every pair.
template <Metric M, typename T>
inline double distance(const T* a, const T* b, size_t dim) {
    if constexpr (M == Metric::kL2) {
        return l2_distance(a, b, dim);
    } else if constexpr (M == Metric::kIp) {
        return ip_distance(a, b, dim);
    } else {
        static_assert(M == Metric::kL2, "distance<M>: this metric has no definition");
    }
}

// Call f with the metric as a compile-time value: decltype(arg)::value is the
// Metric, to pick a template such as distance<M>.
//
// This switch and the others over a Metric have no default, so that -Wswitch
// names each one a new metric must extend, and they throw after the switch, so
// that a value they miss cannot run as another metric.
template <typename F>
inline void with_metric(Metric metric, F&& f) {
    switch (metric) {
        case Metric::kL2:
            f(std::integral_constant<Metric, Metric::kL2>{});
            return;
        case Metric::kIp:
            f(std::integral_constant<Metric, Metric::kIp>{});
            return;
    }
    throw std::logic_error("with_metric: unhandled metric");
}

// For a method that takes the choice of its inner-product space as a flag.
inline bool is_inner_product(Metric metric) {
    switch (metric) {
        case Metric::kL2:
            return false;
        case Metric::kIp:
            return true;
    }
    throw std::logic_error("is_inner_product: unhandled metric");
}

}  // namespace bfct_bench
