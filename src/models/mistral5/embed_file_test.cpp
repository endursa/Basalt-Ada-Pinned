// src/models/mistral5/embed_file_test.cpp - the runs a prompt chunk's embedding rows are split into (embed_file.hpp).
#include "models/mistral5/embed_file.hpp"

#include <cstdio>
#include <random>

using basalt::models::mistral5::EmbedRuns;
using basalt::models::mistral5::SpareRows;

namespace {
int fails = 0;
void expect(bool ok, const char* what) {
    if (!ok) ++fails, std::printf("FAIL %s\n", what);
}

// Every row's place names its own token, no run holds more than `cap`, and a run stops only where it is full.
void runs(int vocab, int cap, const std::vector<int32_t>& t, const char* what) {
    EmbedRuns r;
    r.init(vocab, cap);
    std::vector<int32_t> idx(t.size() + 1);
    int slot = 0;
    for (int a = 0; a < (int) t.size();) {
        const int base = slot * cap, n = (int) t.size() - a, k = r.take(t.data() + a, n, base, idx.data());
        expect(k > 0 && k <= n, what);
        if (k <= 0) return;
        expect((int) r.uniq().size() <= cap, what);
        for (int i = 0; i < k; ++i) {
            const int at = idx[(size_t) i] - base;
            expect(at >= 0 && at < (int) r.uniq().size() && r.uniq()[(size_t) at] == t[(size_t) (a + i)], what);
        }
        if (k < n) {
            expect((int) r.uniq().size() == cap, what);
            for (int32_t u : r.uniq()) expect(u != t[(size_t) (a + k)], what);
        }
        a += k;
        slot ^= 1;
    }
}

// Conversations taking the spare rows from the start again: every token a row still holds is named by the index with a row
// that holds it, whichever order the changes of one call land in.
void spare(std::mt19937& rng, int rows, int vocab) {
    SpareRows s;
    s.init(rows);
    std::vector<int32_t> held((size_t) rows, -1), index((size_t) vocab, -1), puts((size_t) rows * 4);
    for (int turn = 0; turn < 200; ++turn) {
        std::vector<int32_t> perm((size_t) vocab);
        for (int i = 0; i < vocab; ++i) perm[(size_t) i] = i;
        std::shuffle(perm.begin(), perm.end(), rng);
        const int want = 1 + (int) (rng() % (unsigned) rows);
        for (int at = 0; at < want;) {
            const int k = std::min(want - at, 1 + (int) (rng() % 7));
            s.put(perm.data() + at, at, k, puts.data() + 4 * at);
            for (int i = 0; i < k; ++i) held[(size_t) (at + i)] = perm[(size_t) (at + i)];
            for (int i = 0; i < 2 * k; ++i) {
                const int32_t* p = puts.data() + 4 * at + 2 * i;
                expect(p[0] >= 0 && p[0] < vocab && p[1] >= 0 && p[1] < rows, "a change inside the index");
                if (p[0] < 0 || p[0] >= vocab) return;
                for (int j = i + 1; j < 2 * k; ++j) {
                    const int32_t* q = puts.data() + 4 * at + 2 * j;
                    if (p[0] == q[0]) expect(p[1] == q[1], "same token in one put never contradicts");
                }
            }
            for (int i = 0; i < 2 * k; ++i) {
                const int j = turn % 2 ? 2 * k - 1 - i : i;
                index[(size_t) puts[(size_t) (4 * at + 2 * j)]] = puts[(size_t) (4 * at + 2 * j + 1)];
            }
            for (int32_t t : held)
                if (t >= 0) expect(index[(size_t) t] >= 0 && held[(size_t) index[(size_t) t]] == t, "a pickable token's row");
            at += k;
        }
    }
}
}  // namespace

int main() {
    std::mt19937 rng(7);
    runs(10, 3, {4}, "one row");
    runs(10, 3, {4, 4, 4, 4, 4}, "one token");
    runs(10, 3, {0, 1, 2, 0, 1, 2, 9, 0}, "a run ends at the fourth token");
    runs(10, 1, {1, 2, 1, 2}, "one place");
    for (int cap : {2, 64, 3072})
        for (int n : {1, 63, 3072, 3073, 16384}) {
            std::vector<int32_t> t((size_t) n);
            for (auto& v : t) v = (int32_t) (rng() % 262144);
            runs(262144, cap, t, "random");
            for (auto& v : t) v = (int32_t) (rng() % 50);
            runs(262144, cap, t, "few tokens");
        }
    spare(rng, 16, 20);
    spare(rng, 16, 200);
    // Out-of-range token IDs must throw rather than index past the host vocabulary table.
    {
        EmbedRuns r;
        r.init(10, 4);
        int32_t idx[2] = {};
        for (int32_t bad : {-1, 10}) {
            bool threw = false;
            try {
                (void) r.take(&bad, 1, 0, idx);
            } catch (const std::out_of_range&) {
                threw = true;
            }
            expect(threw, "out-of-range token rejected");
        }
    }
    std::printf(fails ? "%d failures\n" : "ok\n", fails);
    return fails != 0;
}
