// I/O helpers for runners built on a faiss tree (faiss, ACORN). Only those
// runners include this header; it needs the faiss headers of the tree the
// runner builds with.
#pragma once

#include <faiss/impl/io.h>

#include <cstddef>

namespace bfct_bench {

// A faiss IOWriter that only counts bytes, for the size of an index as saved
// without writing it anywhere.
struct CountingWriter : faiss::IOWriter {
    size_t bytes = 0;
    size_t operator()(const void*, size_t size, size_t nitems) override {
        bytes += size * nitems;
        return nitems;
    }
};

}  // namespace bfct_bench
