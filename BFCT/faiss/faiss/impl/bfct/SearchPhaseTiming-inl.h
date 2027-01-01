/*
 * Copyright (c) 2026 The BFCT Authors.
 *
 * This source code is licensed under the MIT license found in the
 * LICENSE file in the root directory of this source tree.
 */

#ifndef FAISS_IMPL_BFCT_SEARCH_PHASE_TIMING_INL_H
#define FAISS_IMPL_BFCT_SEARCH_PHASE_TIMING_INL_H

// Timers of the search phases (BFCTSearchPhase); not part of BFCT's API.

#include <chrono>
#include <cstdint>

#if defined(BFCT_PROFILE_PHASES) && (defined(__x86_64__) || defined(_M_X64))
#include <x86intrin.h>
#define BFCT_PHASE_CLOCK_TSC 1
#endif

namespace faiss {
namespace bfct_internal {

// Phase timing is compiled in only with BFCT_PROFILE_PHASES. Every use is a
// PhaseScope<false> (empty), an `if constexpr` or an #ifdef, and no function
// signature depends on it, so a default build carries no trace of it.
#ifdef BFCT_PROFILE_PHASES
constexpr bool kProfilePhases = true;
#else
constexpr bool kProfilePhases = false;
#endif

inline int64_t phase_clock() {
#ifdef BFCT_PHASE_CLOCK_TSC
    // rdtsc alone is not ordered with the loads before it: a cache miss
    // issued inside a phase would retire after the closing read and be
    // charged to whatever runs next. The fences make every earlier
    // instruction (loads included) complete before the read, and keep later
    // ones from starting before it, so each stall is charged to the phase
    // that caused it. The price is the memory-level parallelism across phase
    // boundaries, so a profiling build is slower than the fence cost alone.
    _mm_lfence();
    const uint64_t t = __rdtsc();
    _mm_lfence();
    return static_cast<int64_t>(t);
#else
    return std::chrono::duration_cast<std::chrono::nanoseconds>(
                   std::chrono::steady_clock::now().time_since_epoch())
            .count();
#endif
}

/** Adds the time between its construction and destruction to
 * ticks[phase]; does nothing when `ticks` is null. The disabled
 * specialization is empty, so the scope compiles away. */
template <bool Enabled>
struct PhaseScope {
    PhaseScope(int64_t* /*ticks*/, int /*phase*/) {}
};

template <>
struct PhaseScope<true> {
    int64_t* acc;
    int64_t start = 0;
    PhaseScope(int64_t* ticks, int phase) : acc(ticks ? ticks + phase : nullptr) {
        if (acc) {
            start = phase_clock();
        }
    }
    ~PhaseScope() {
        if (acc) {
            *acc += phase_clock() - start;
        }
    }
    PhaseScope(const PhaseScope&) = delete;
    PhaseScope& operator=(const PhaseScope&) = delete;
};

// Phase buffer of the query the calling thread is searching, or null. The
// timed search sets it for the duration of one query, so the leaf scan can
// time its two steps without a parameter that would exist in every build.
#ifdef BFCT_PROFILE_PHASES
inline thread_local int64_t* t_phase_ticks = nullptr;
inline int64_t* current_phase_ticks() {
    return t_phase_ticks;
}
#else
inline int64_t* current_phase_ticks() {
    return nullptr;
}
#endif

} // namespace bfct_internal
} // namespace faiss

#endif // FAISS_IMPL_BFCT_SEARCH_PHASE_TIMING_INL_H
