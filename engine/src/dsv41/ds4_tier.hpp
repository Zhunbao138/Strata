#pragma once

#include "ds4_slotmeta.hpp"

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <iterator>
#include <list>
#include <memory>
#include <new>
#include <string>
#include <vector>
#ifdef __linux__
#include <fcntl.h>
#include <sys/statvfs.h>
#include <unistd.h>
#endif

namespace strata::ds4 {

// One owner, the same admission loop that binds live GPU sequences. A parked
// text conversation lives in RAM or in one anonymous file until promotion.
class SequenceTiers {
    using Clock = std::chrono::steady_clock;
    using Bytes = std::vector<uint8_t>;
    static constexpr uint64_t MiB = 1ull << 20;
    static constexpr uint64_t alignment = 4096;
    static uint64_t align_io(uint64_t n) { return (n + alignment - 1) & ~(alignment - 1); }
    static double ms(Clock::time_point t) {
        return std::chrono::duration<double, std::milli>(Clock::now() - t).count();
    }
    struct Entry {
        std::vector<int32_t> ids;
        std::vector<int64_t> marks;
        Bytes data;
        uint64_t size = 0, sum = 0;
        int fd = -1;
        Entry() = default;
        Entry(const Entry&) = delete;
        Entry& operator=(const Entry&) = delete;
        ~Entry() {
#ifdef __linux__
            if (fd >= 0) close(fd);
#endif
        }
    };
    std::list<Entry> store;  // oldest first
    uint64_t ram = 0, disk = 0, limit = 0, max_disk = 0, reserve = 0;
    const size_t min_tokens;
    uint64_t (*available)();
    std::string dir;

    static uint64_t budget(const char* key, uint64_t fallback = 0) {
        const char* s = std::getenv(key);
        if (!s) return fallback * MiB;
        if (!*s || std::strspn(s, "0123456789") != std::strlen(s)) return 0;
        const uint64_t n = std::strtoull(s, nullptr, 10);
        return n <= (1ull << 24) ? n * MiB : 0;
    }
    // Detect accidental corruption before any device state is overwritten.
    static uint64_t checksum(const Bytes& v) {
        uint64_t a = 1, b = 0;
        size_t i = 0;
        for (; i + 8 <= v.size(); i += 8) {
            uint64_t w;
            std::memcpy(&w, v.data() + i, 8);
            a += w;
            b += a;
        }
        for (; i < v.size(); ++i) {
            a += v[i];
            b += a;
        }
        return a + 0x9e3779b97f4a7c15ull * b;
    }
    using It = std::list<Entry>::iterator;
    It drop(It i) {
        if (i->fd >= 0) disk -= align_io(i->size);
        else ram -= i->size;
        return store.erase(i);
    }
    static bool transfer(int fd, Bytes& data, bool writing) {
#ifdef __linux__
        constexpr size_t chunk = 4 * MiB;
        void* p = nullptr;
        if (posix_memalign(&p, alignment, chunk)) return false;
        std::unique_ptr<void, decltype(&std::free)> cleanup(p, std::free);
        for (size_t off = 0; off < data.size(); off += chunk) {
            const size_t n = std::min(chunk, data.size() - off), z = align_io(n);
            if (writing) {
                std::memcpy(p, data.data() + off, n);
                if (z > n) std::memset(static_cast<char*>(p) + n, 0, z - n);
                if (pwrite(fd, p, z, off) != ssize_t(z)) return false;
            } else {
                if (pread(fd, p, z, off) != ssize_t(z)) return false;
                std::memcpy(data.data() + off, p, n);
            }
        }
        return true;
#else
        return false;
#endif
    }
    bool spill(Entry& e) {
#if defined(__linux__) && defined(O_TMPFILE) && defined(O_DIRECT)
        const uint64_t padded = align_io(e.size);
        if (padded > max_disk) return false;
        const auto t = Clock::now();
        const int fd = open(dir.c_str(), O_TMPFILE | O_RDWR | O_CLOEXEC | O_DIRECT, 0600);
        if (fd < 0) return false;
        struct statvfs st{};
        if (fstatvfs(fd, &st) || uint64_t(st.f_bavail) * st.f_frsize < padded + 32768 * MiB) {
            close(fd);
            return false;
        }
        while (disk > max_disk - padded) {
            auto old = std::find_if(store.begin(), store.end(), [](const Entry& x) { return x.fd >= 0; });
            if (old == store.end()) {
                close(fd);
                return false;
            }
            drop(old);
        }
        e.sum = checksum(e.data);
        if (!transfer(fd, e.data, true) || fdatasync(fd)) {
            close(fd);
            return false;
        }
        e.fd = fd;
        ram -= e.size;
        disk += padded;
        Bytes().swap(e.data);
        std::fprintf(stderr, "TIER spill bytes=%llu ms=%.3f direct=1\n", (unsigned long long) padded, ms(t));
        return true;
#else
        return false;
#endif
    }

public:
    SequenceTiers(bool allow, size_t minimum, uint64_t (*headroom)()) : min_tokens(minimum), available(headroom) {
#ifdef __linux__
        if (!allow) return;
        limit = budget("DS4_TIER_RAM_MIB");
        if (!limit) return;
        reserve = std::max<uint64_t>(8192 * MiB, budget("DS4_TIER_RESERVE_MIB", 8192));
        if (const char* path = std::getenv("DS4_TIER_DIR"); path && *path == '/') {
            dir = path;
            max_disk = budget("DS4_TIER_SSD_MIB");
        }
#endif
    }
    bool active() const { return limit != 0; }
    uint64_t ram_bytes() const { return ram; }
    uint64_t disk_bytes() const { return disk; }

    void trim() {
        while (store.size() > 512) drop(store.begin());
        // A new snapshot larger than the entire RAM budget can never fit.
        // Send it straight to disk instead of displacing every smaller entry.
        if (!store.empty() && store.back().fd < 0 && store.back().size > limit && !spill(store.back())) {
            std::fprintf(stderr, "TIER drop bytes=%llu\n", (unsigned long long) store.back().size);
            drop(std::prev(store.end()));
        }
        while (ram && (ram > limit || available() < reserve)) {
            auto i = std::find_if(store.begin(), store.end(), [](const Entry& e) { return e.fd < 0; });
            if (i == store.end()) break;
            if (!spill(*i)) {
                std::fprintf(stderr, "TIER drop bytes=%llu\n", (unsigned long long) i->size);
                drop(i);
            }
        }
    }

    template<class M> void park(M& m) {
        if (!active() || m.tokens().size() < min_tokens) return;
        const auto t = Clock::now();
        try {
            const uint64_t need = m.snapshot_bytes();
            if (need > limit && align_io(need) > max_disk) return;
            if (available() < reserve + need + 8 * MiB) return;
            Bytes data;
            std::string err;
            const uint64_t n = m.slot_save(data, err);
            if (!n || n != data.size()) return;
            auto ids = m.tokens();
            auto marks = m.check_positions();
            store.emplace_back();
            auto& e = store.back();
            e.ids.swap(ids);
            e.marks.swap(marks);
            e.data.swap(data);
            e.size = n;
            ram += n;
            // Supersede an older snapshot of the same conversation.
            for (auto i = store.begin(); i != std::prev(store.end());) {
                if (i->ids.size() <= e.ids.size() && std::equal(i->ids.begin(), i->ids.end(), e.ids.begin()))
                    i = drop(i);
                else ++i;
            }
            std::fprintf(stderr, "TIER park tokens=%zu bytes=%llu ms=%.3f\n", e.ids.size(), (unsigned long long) n, ms(t));
        } catch (const std::bad_alloc&) {
            std::fprintf(stderr, "TIER skip allocation failed\n");
        }
    }

    // A hit consumes its backing copy. The next eviction will save the updated sequence.
    template<class M> size_t take(M& m, const std::vector<int>& ids, size_t floor, bool& whole, bool& failed) {
        whole = failed = false;
        if (store.empty()) return 0;
        const auto t = Clock::now();
        size_t len = 0;
        auto it = store.end();
        double io = 0;
        bool ok = false;
        try {
            std::vector<slotmeta::Cand> c;
            for (auto& e : store) c.push_back({&e.ids, &e.marks});
            const auto k = slotmeta::pick(c, ids, floor, &len);
            if (k == SIZE_MAX || len < min_tokens) return 0;
            it = std::next(store.begin(), k);
            auto& e = *it;
            ok = true;
            if (e.fd >= 0) {
                if (available() < reserve + e.size + 8 * MiB) return 0;
                e.data.resize(e.size);
                ok = transfer(e.fd, e.data, false) && checksum(e.data) == e.sum;
                io = ms(t);
            }
            std::string err;
            if (ok) ok = m.slot_load(e.data.data(), e.size, e.ids.size(), err) && m.tokens() == e.ids;
            whole = len == e.ids.size();
            if (ok && !whole) ok = m.restore(len);
            ok = ok && size_t(m.pos()) == len;
        } catch (const std::bad_alloc&) {
            if (it == store.end()) return 0;
            ok = false;
        }
        failed = !ok;
        if (failed) whole = false;
        std::fprintf(stderr, "TIER restore tier=%s ok=%d tokens=%zu bytes=%llu io_ms=%.3f ms=%.3f\n",
                     it->fd >= 0 ? "ssd" : "ram", int(ok), len, (unsigned long long) it->size, io, ms(t));
        drop(it);
        return ok ? len : 0;
    }
};

}  // namespace strata::ds4
