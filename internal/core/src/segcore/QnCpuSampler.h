// SPDX-License-Identifier: Apache-2.0
// Temporary benchmark build only. Collect anonymous native CPU instruction
// samples on Linux/arm64. No endpoint, request fields or stack contents.
#pragma once
#if defined(__linux__) && defined(__aarch64__)
#include <dirent.h>
#include <link.h>
#include <signal.h>
#include <sys/resource.h>
#include <sys/syscall.h>
#include <time.h>
#include <ucontext.h>
#include <unistd.h>
#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <cstdio>
#include <map>
#include <set>
#include <string>
#include <thread>
#include <vector>

namespace qn_bench_profile {
namespace {
constexpr unsigned slots = 65536;
constexpr int sampleTag = 12018;
constexpr long periodNs = 21316067;  // 46.9 Hz per CPU second
struct Record {
    std::atomic<uint64_t> pc{0}, link{0}, done{0};
};
static_assert(std::atomic<uint64_t>::is_always_lock_free);
Record records[slots];
std::atomic<uint64_t> ticket{0};

void
sample(int, siginfo_t* info, void* ctx) noexcept {
    if (info == nullptr || info->si_code != SI_TIMER ||
        info->si_value.sival_int != sampleTag || ctx == nullptr) {
        return;
    }
    const auto& reg = static_cast<ucontext_t*>(ctx)->uc_mcontext;
    auto n = ticket.fetch_add(1, std::memory_order_relaxed);
    Record& r = records[n % slots];
    r.link.store(reg.regs[30], std::memory_order_relaxed);
    r.pc.store(reg.pc, std::memory_order_relaxed);
    r.done.store(n + 1, std::memory_order_release);
}

struct Image {
    uintptr_t lo, hi, base;
    std::string name;
};
int
image(struct dl_phdr_info* info, size_t, void* arg) {
    auto& v = *static_cast<std::vector<Image>*>(arg);
    const char* path = info->dlpi_name;
    if (!path || !*path) {
        path = "milvus";
    }
    auto* slash = std::strrchr(path, '/');
    for (size_t i = 0; i < info->dlpi_phnum; ++i) {
        const auto& ph = info->dlpi_phdr[i];
        if (ph.p_type == PT_LOAD && (ph.p_flags & PF_X) != 0) {
            auto lo = info->dlpi_addr + ph.p_vaddr;
            v.push_back({lo, lo + ph.p_memsz, info->dlpi_addr,
                         slash ? slash + 1 : path});
        }
    }
    return 0;
}

// Drop ASLR bases. The ARM link register gives context, not an unwound stack.
uint64_t
locate(const std::vector<Image>& v, uintptr_t pc) {
    for (unsigned i = 0; i < v.size(); ++i) {
        if (v[i].lo <= pc && pc < v[i].hi) {
            return (uint64_t(i + 1) << 32) | uint32_t(pc - v[i].base);
        }
    }
    return 0;
}
int64_t
millis() {
    return std::chrono::duration_cast<std::chrono::milliseconds>(
               std::chrono::system_clock::now().time_since_epoch()).count();
}
int64_t
us(timeval tv) {
    return int64_t(tv.tv_sec) * 1000000 + tv.tv_usec;
}
struct Timers {
    std::map<int, timer_t> timers;
    ~Timers() {
        for (auto& p : timers) {
            timer_delete(p.second);
        }
    }
    void
    refresh(int signum) {
        DIR* d = opendir("/proc/self/task");
        if (!d) {
            return;
        }
        std::set<int> tids;
        while (auto* e = readdir(d)) {
            int tid = std::atoi(e->d_name);
            if (tid > 0) {
                tids.insert(tid);
            }
        }
        closedir(d);
        for (auto it = timers.begin(); it != timers.end();) {
            if (!tids.count(it->first)) {
                timer_delete(it->second);
                it = timers.erase(it);
            } else {
                ++it;
            }
        }
        for (int tid : tids) {
            if (timers.count(tid) || timers.size() >= 4096) {
                continue;
            }
            // Linux CPUCLOCK_SCHED | CPUCLOCK_PERTHREAD, for a local TID.
            clockid_t clk = static_cast<clockid_t>((~uint32_t(tid) << 3) | 6u);
            struct sigevent sev {};
            sev.sigev_notify = SIGEV_THREAD_ID;
            sev._sigev_un._tid = tid;
            sev.sigev_signo = signum;
            sev.sigev_value.sival_int = sampleTag;
            timer_t timer;
            if (timer_create(clk, &sev, &timer) != 0) {
                continue;
            }
            itimerspec ts{};
            ts.it_value.tv_nsec = 1 + (uint64_t(tid) * 2654435761u) % periodNs;
            ts.it_interval.tv_nsec = periodNs;
            if (timer_settime(timer, 0, &ts, nullptr) == 0) {
                timers.emplace(tid, timer);
            } else {
                timer_delete(timer);
            }
        }
    }
};

void
run() {
    // Dedicated test signal. Leave SIGPROF and the Go profiler untouched.
    int signum = SIGRTMAX - 4;
    struct sigaction sa {};
    sa.sa_flags = SA_SIGINFO | SA_RESTART | SA_ONSTACK;
    sa.sa_sigaction = &sample;
    sigemptyset(&sa.sa_mask);
    if (sigaction(signum, &sa, nullptr) != 0) {
        return;
    }
    Timers timers;
    uint64_t cur = 0;
    auto start = millis();
    struct rusage before {};
    getrusage(RUSAGE_SELF, &before);
    // Stop all timers after 90 minutes. This build is only for one test run.
    for (int round = 0; round < 270; ++round) {
        for (int tick = 0; tick < 5; ++tick) {
            timers.refresh(signum);
            std::this_thread::sleep_for(std::chrono::seconds(4));
        }
        struct rusage after {};
        getrusage(RUSAGE_SELF, &after);
        const auto end = millis();
        const uint64_t stop = ticket.load();
        std::vector<Image> v;
        dl_iterate_phdr(image, &v);
        std::map<std::pair<uint64_t, uint64_t>, unsigned> counts;
        unsigned n = 0;
        std::set<unsigned> seen;
        for (auto j = std::max(cur, stop - std::min<uint64_t>(stop, slots)); j < stop; ++j) {
            auto& r = records[j % slots];
            if (r.done.load(std::memory_order_acquire) != j + 1) {
                continue;
            }
            auto pc = locate(v, r.pc.load(std::memory_order_relaxed));
            auto lr = locate(v, (r.link.load(std::memory_order_relaxed) &
                                  0x0000ffffffffffffULL) - 4);
            ++counts[{pc, lr}];
            seen.insert(pc >> 32);
            seen.insert(lr >> 32);
            ++n;
        }
        std::vector<std::string> parts(1);
        for (auto i : seen) {
            if (i) {
                parts[0] += std::to_string(i) + "=" + v[i-1].name + ",";
            }
        }
        parts.emplace_back();
        for (auto& p : counts) {
            char buf[64];
            std::snprintf(buf, sizeof(buf), "%llx.%llx.%u,",
                          static_cast<unsigned long long>(p.first.first),
                          static_cast<unsigned long long>(p.first.second), p.second);
            if (parts.back().size() > 1320) {
                parts.emplace_back();
            }
            parts.back() += buf;
        }
        LOG_INFO("QnCpuSummary {} {} {} {} {} {} {} {} {}",
                 start, end, timers.timers.size(), stop - cur, n, parts.size(),
                 us(after.ru_utime) - us(before.ru_utime),
                 us(after.ru_stime) - us(before.ru_stime), periodNs);
        for (size_t i = 0; i < parts.size(); ++i) {
            LOG_INFO("QnCpuSlice {} {} {}", start, i, parts[i]);
        }
        cur = stop;
        before = after;
        start = end;
    }
}
}  // namespace
static void
begin() {
    static const bool started = [] {
        auto* host = std::getenv("HOSTNAME");
        if (host && std::strstr(host, "-milvus-querynode-")) {
            std::thread([] {
                try {
                    run();
                } catch (...) {
                    LOG_INFO("QnCpuSampler stopped");
                }
            }).detach();
        }
        return true;
    }();
    (void)started;
}
}  // namespace qn_bench_profile
#else
namespace qn_bench_profile {
static void
begin() {}
}
#endif
