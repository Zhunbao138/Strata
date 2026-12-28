// Linux host test. No model, CUDA context or persistent conversation files.
#include "ds4_tier.hpp"

#include <filesystem>

using strata::ds4::SequenceTiers;

#define CHECK(expr) do { if (!(expr)) { std::fprintf(stderr, "failed line %d: %s\n", __LINE__, #expr); return 1; } } while (0)

namespace {
constexpr uint64_t MiB = 1ull << 20;
uint64_t free_ram = 16384 * MiB;
uint64_t headroom() { return free_ram; }

struct Model {
    std::vector<int> ids;
    size_t n = 640007;
    bool bad_load = false, bad_mark = false;
    int loads = 0;

    const auto& tokens() const { return ids; }
    size_t snapshot_bytes() const { return n; }
    std::vector<int64_t> check_positions() const { return {2}; }
    size_t pos() const { return ids.size(); }
    size_t slot_save(std::vector<uint8_t>& out, std::string&) {
        out.assign(n, 63);
        std::memcpy(out.data(), ids.data(), ids.size() * sizeof(int));
        return n;
    }
    bool slot_load(const uint8_t* p, size_t bytes, size_t count, std::string&) {
        ++loads;
        if (bad_load || bytes != n || p[bytes - 1] != 63) return false;
        ids.resize(count);
        std::memcpy(ids.data(), p, count * sizeof(int));
        return true;
    }
    bool restore(size_t k) {
        ids.resize(k);
        return !bad_mark;
    }
    void park(SequenceTiers& tiers, int user) {
        ids = {user, 1, 2, 3};
        tiers.park(*this);
    }
};

int memory_test() {
    Model m;
    bool whole, failed;
    unsetenv("DS4_TIER_DIR");
    unsetenv("DS4_TIER_RAM_MIB");
    CHECK(!SequenceTiers(true, 1, headroom).active());
    setenv("DS4_TIER_RAM_MIB", "-1", 1);
    CHECK(!SequenceTiers(true, 1, headroom).active());
    setenv("DS4_TIER_RAM_MIB", "1", 1);
    CHECK(!SequenceTiers(false, 1, headroom).active());
    SequenceTiers cache(true, 2, headroom);
    m.park(cache, 1);
    m.park(cache, 1);
    CHECK(cache.ram_bytes() == m.n);
    m.park(cache, 2);
    // A one-snapshot budget still permits switching back to the oldest conversation.
    CHECK(!cache.take(m, {1, 9}, 0, whole, failed) && !failed);
    CHECK(!cache.take(m, {1, 1, 2, 3, 9}, 4, whole, failed) && !failed);
    CHECK(cache.take(m, {1, 1, 2, 3, 9}, 0, whole, failed) == 4 && !failed && whole);
    cache.trim();
    CHECK(m.ids.front() == 1 && cache.ram_bytes() == m.n);
    CHECK(cache.take(m, {2, 1, 9}, 0, whole, failed) == 2 && !failed && !whole);
    CHECK(m.ids.front() == 2 && !cache.ram_bytes());
    m.park(cache, 3);
    m.bad_load = true;
    CHECK(!cache.take(m, {3, 1, 9}, 0, whole, failed) && failed && !cache.ram_bytes());
    m.bad_load = false;
    m.park(cache, 4);
    m.bad_mark = true;
    CHECK(!cache.take(m, {4, 1, 9}, 0, whole, failed) && failed && !cache.ram_bytes());
    m.park(cache, 5);
    m.park(cache, 6);
    cache.trim();
    CHECK(cache.ram_bytes() == m.n && !cache.disk_bytes());
    free_ram = 8192 * MiB - 1;
    cache.trim();
    m.park(cache, 7);
    CHECK(!cache.ram_bytes());
    std::puts("PASS admission, replacement, promotion, rollback, failed loads and memory pressure");
    return 0;
}

int disk_test(const char* dir) {
    Model m;
    bool whole, failed;
    setenv("DS4_TIER_RAM_MIB", "1", 1);
    setenv("DS4_TIER_SSD_MIB", "5", 1);
    setenv("DS4_TIER_DIR", dir, 1);
    SequenceTiers cache(true, 1, headroom);
    m.park(cache, 0);
    cache.trim();
    const auto resident = m.n;
    m.n = 4 * MiB + 17;  // two transfers and a partial final block
    m.park(cache, 1);
    cache.trim();
    CHECK(cache.ram_bytes() == resident && cache.disk_bytes() == 4 * MiB + 4096);
    m.park(cache, 2);
    cache.trim();
    CHECK(cache.disk_bytes() == 4 * MiB + 4096);
    CHECK(!cache.take(m, {1, 1, 2, 3, 9}, 0, whole, failed) && !failed);
    CHECK(cache.take(m, {2, 1, 2, 3, 9}, 0, whole, failed) == 4 && whole && !failed);
    CHECK(m.loads == 1 && m.ids.front() == 2 && !cache.disk_bytes());
    CHECK(cache.ram_bytes() == resident && std::filesystem::is_empty(dir));
    const auto missing = std::string(dir) + "/missing";
    setenv("DS4_TIER_DIR", missing.c_str(), 1);
    SequenceTiers unavailable(true, 1, headroom);
    m.park(unavailable, 3);
    unavailable.trim();
    CHECK(!unavailable.disk_bytes() && !unavailable.ram_bytes());
    std::puts("PASS anonymous direct I/O, padding, disk budget, eviction and promotion");
    return 0;
}
}  // namespace

int main(int argc, char** argv) {
    setenv("DS4_TIER_RESERVE_MIB", "8192", 1);
    if (argc == 1) return memory_test();
    CHECK(argc == 2);
    std::string path = std::filesystem::absolute(argv[1]).string() + "/ds4-test-XXXXXX";
    CHECK(mkdtemp(path.data()));
    const int result = disk_test(path.c_str());
    CHECK(std::filesystem::remove(path));
    return result;
}
