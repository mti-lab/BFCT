# BFCT

BFCT (Bitmap-Filtered Clustering Tree) is an index for filtered approximate nearest neighbor search: a k-means tree whose nodes summarize the attributes of their vectors in bitmaps, so that a search skips the subtrees that hold no vector passing the filter.
It is implemented inside a fork of [faiss](https://github.com/facebookresearch/faiss), in [`faiss/`](faiss), because its SIMD kernels use faiss's per-file SIMD flags and dynamic dispatch.

## The faiss fork

| Item | Value |
|---|---|
| Upstream | <https://github.com/facebookresearch/faiss> |
| Base | `v1.16.0` (commit `6ccfd5f9be2283ebc037564bb45c6ba63b71e96a`) |
| License | MIT. Upstream's files keep their copyright notices and [`faiss/LICENSE`](faiss/LICENSE); the files that BFCT adds are `Copyright (c) 2026 The BFCT Authors`, under the MIT license too. `faiss/faiss/impl/bfct/Emeans.{h,cpp}` carry both notices: they port upstream's `contrib/e_means` to C++ |

Files that BFCT adds to faiss:

- `faiss/faiss/IndexBFCT.{h,cpp}`: the index
- `faiss/faiss/impl/bfct/`: the implementation
- `faiss/faiss/utils/simd_impl/bfct_*`: the SIMD kernels
- `faiss/faiss/IndexBFCTPreTransform.{h,cpp}`: BFCT behind a faiss `VectorTransform`

The one upstream file that the fork changes:

- `faiss/faiss/CMakeLists.txt`: adds the BFCT sources and their per-file SIMD flags to the `faiss` library

## Build

BFCT is part of the fork's `faiss` library, so it is built like upstream faiss's C++ library, for example:

```bash
cmake -S faiss -B build -DCMAKE_BUILD_TYPE=Release -DFAISS_ENABLE_GPU=OFF -DFAISS_ENABLE_PYTHON=OFF -DBUILD_TESTING=OFF -DFAISS_OPT_LEVEL=dd
cmake --build build --target faiss -j
```

`FAISS_OPT_LEVEL=dd` builds the SIMD kernels for AVX2 and AVX-512 and picks one at run time. A project can instead add `faiss/` with `add_subdirectory` and link the `faiss` target.
BFCT has no Python bindings. The fork's Python package is upstream faiss's unchanged, so do not install it: it would replace an installed `faiss-cpu`.

## Using BFCT from C++

The headers document the API. [`IndexBFCT.h`](faiss/faiss/IndexBFCT.h) is the entry point: an index is constructed with its dimension, metric, build parameters ([`impl/bfct/BuildParams.h`](faiss/faiss/impl/bfct/BuildParams.h)) and attribute schema ([`impl/bfct/AttributeSchema.h`](faiss/faiss/impl/bfct/AttributeSchema.h)), built with `build()`, updated with `add_vector`, `remove_vector` and `update_attribute`, and searched with `search_bfct_hybrid`, which takes the filters as `BFCTDNFPredicate` objects ([`impl/bfct/Predicate.h`](faiss/faiss/impl/bfct/Predicate.h)) and the search parameters ([`impl/bfct/SearchTypes.h`](faiss/faiss/impl/bfct/SearchTypes.h)).
