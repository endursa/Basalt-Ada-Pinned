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
    std::printf("expert_heat_test: %d failed\n", g_fail);
    return g_fail ? 1 : 0;
}
