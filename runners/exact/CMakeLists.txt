add_executable(exact_runner exact_runner.cpp)
target_link_libraries(exact_runner PRIVATE bfct_bench_common)
target_compile_options(exact_runner PRIVATE -Wall -Wextra)
