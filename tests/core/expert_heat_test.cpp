// tests/core/expert_heat_test.cpp - the experts' use counts across runs: the ranking, the file, and what is refused (CPU).
#include "basalt/core/expert_heat.hpp"

#include <cstdio>
#include <filesystem>
#include <fstream>

using basalt::core::ExpertHeat;

static int g_fail = 0;
#define CHECK(c) do { if (!(c)) { std::fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #c); ++g_fail; } } while (0)

int main() {
    const std::string path = std::string(BASALT_TEST_TMPDIR) + "/expert_heat_test.heat";
    std::filesystem::remove(path);
    std::string why;
    ExpertHeat a;
    CHECK(!a.active());
    a.open(2, 4, 77);
    CHECK(a.active() && !a.dirty());
    CHECK(!a.load(path, why));                                             // the first run has no file
    CHECK(a.rank({}) == (std::vector<int32_t>{0, 1, 2, 3, 0, 1, 2, 3}));   // nothing counted: the file's order
    for (int i = 0; i < 6; ++i) a.count(2);
    for (int i = 0; i < 3; ++i) a.count(1);
    a.count(3);
    CHECK(a.dirty());
    CHECK(a.rank({}) == (std::vector<int32_t>{2, 1, 3, 0, 0, 1, 2, 3}));
    CHECK(a.rank({3, 2, 1, 0, 3, 2, 1, 0}) == (std::vector<int32_t>{2, 1, 3, 0, 3, 2, 1, 0}));   // ties keep the prior
    a.decay();
    CHECK(a.at(0, 2) == 3.f && a.at(0, 1) == 1.5f);
    CHECK(a.save(path, why) && !a.dirty());
    CHECK(!std::filesystem::exists(path + ".tmp"));
    ExpertHeat b;
    b.open(2, 4, 77);
    CHECK(b.load(path, why) && b.at(0, 2) == 3.f && b.rank({}) == a.rank({}));
    b.count(0);
    CHECK(b.save(path, why));                                              // over the file of the run before
    ExpertHeat other;
    other.open(2, 4, 78);
    CHECK(!other.load(path, why) && other.at(0, 2) == 0.f);                // another model
    other.open(4, 2, 77);
    CHECK(!other.load(path, why));                                         // another shape
    { std::ofstream f(path, std::ios::binary | std::ios::app); f << 'x'; }
    CHECK(!a.load(path, why) && a.at(0, 2) == 3.f);                        // too long: refused, the counts stay
    std::filesystem::resize_file(path, 30);
    CHECK(!a.load(path, why) && a.at(0, 2) == 3.f);                        // cut off
    std::filesystem::remove(path);
    // the mark: another size, place or content differs, the same pack does not, a failed read gives none
    {
        std::vector<unsigned char> pack(40000, 7);
        const auto mark = [&](const std::vector<unsigned char>& p, std::vector<std::pair<uint64_t, uint64_t>> first) {
            uint64_t m = 0;
            const bool ok = basalt::core::expert_heat_mark(p.size(), first, [&](void* dst, size_t n, uint64_t off) {
                if (off + n > p.size()) return false;
                std::memcpy(dst, p.data() + off, n);
                return true;
            }, m);
            return ok ? m : 0;
        };
        const std::vector<std::pair<uint64_t, uint64_t>> at{{0, 10000}, {20000, 10000}, {30000, 100}};
        const uint64_t m = mark(pack, at);
        CHECK(m != 0 && m == mark(pack, at));
        auto tuned = pack;
        tuned[25000] = 8;                                                  // the same shape, other weights
        CHECK(mark(tuned, at) != m);
        auto longer = pack;
        longer.push_back(0);
        CHECK(mark(longer, at) != m);
        CHECK(mark(pack, {{0, 10000}, {20001, 10000}, {30000, 100}}) != m);
        CHECK(mark(pack, {{39999, 10000}}) == 0);
    }
    std::printf("expert_heat_test: %d failed\n", g_fail);
    return g_fail ? 1 : 0;
}
