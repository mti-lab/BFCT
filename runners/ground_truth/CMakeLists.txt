# The ground truth tool uses the exact runner's distance and top-k code, with
# the same compile options (bfct_bench_common), plus OpenMP.
find_package(OpenMP REQUIRED)
add_executable(ground_truth ground_truth.cpp)
target_link_libraries(ground_truth PRIVATE bfct_bench_common OpenMP::OpenMP_CXX)
target_compile_options(ground_truth PRIVATE -Wall -Wextra)
