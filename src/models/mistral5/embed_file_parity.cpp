// src/models/mistral5/embed_file_parity.cpp - the embedding rows read from a file (embed_file.hpp) against the table itself,
// bit for bit: windows, prompt chunks of more distinct tokens than a run holds, and the drafter's rows as conversations
// take its spare ones.
#include "models/mistral5/embed_file.hpp"

#include "basalt/models/mistral5/kernels.hpp"

#include <cuda_runtime.h>

#include <cstdio>
#include <cstring>
#include <exception>
#include <filesystem>
#include <fstream>
#include <random>

using namespace basalt::models::mistral5;

namespace {
constexpr int kVocab = 12000, kWidth = 3072, kChunk = 16384, kBase = 1000, kSpare = 64;
constexpr uint64_t kOff = 4096 + 512;   // no page boundary, as in a pack
int fails = 0;

void same(const std::vector<uint16_t>& table, const std::vector<int32_t>& tokens, int copies, const std::vector<float>& got, const char* what) {
    size_t wrong = 0;
    for (size_t r = 0; r < tokens.size(); ++r)
        for (int c = 0; c < copies; ++c)
            for (int i = 0; i < kWidth; ++i) {
                uint32_t b;
                std::memcpy(&b, &got[(r * (size_t) copies + (size_t) c) * kWidth + (size_t) i], 4);
                wrong += b != (uint32_t) table[(size_t) tokens[r] * kWidth + (size_t) i] << 16;
            }
    std::printf("%-52s %s", what, wrong ? "WRONG" : "ok");
    if (wrong) ++fails, std::printf(" (%zu values)", wrong);
    std::printf("\n");
}

int run(const std::string& path) {
    std::mt19937 rng(11);
    std::vector<uint16_t> table((size_t) kVocab * kWidth);
    for (auto& v : table) v = (uint16_t) rng();
    {
        std::ofstream f(path, std::ios::binary);
        const std::vector<char> head((size_t) kOff, 1);
        f.write(head.data(), (std::streamsize) head.size());
        f.write(reinterpret_cast<const char*>(table.data()), (std::streamsize) (table.size() * 2));
        if (!f) return std::printf("cannot write %s\n", path.c_str()), 1;
    }
    std::string err;
    EmbedFile e;
    if (!e.open(path, kOff, kVocab, kWidth, kChunk, err)) return std::printf("%s\n", err.c_str()), 1;
    cudaStream_t st = nullptr;
    float* out = nullptr;
    int32_t* io = nullptr;
    if (cudaStreamCreate(&st) != cudaSuccess || cudaMalloc(&out, (size_t) kChunk * kStreams * kWidth * 4) != cudaSuccess ||
        cudaMalloc(&io, (size_t) kChunk * 4) != cudaSuccess)
        return std::printf("no device memory\n"), 1;
    const auto read = [&](size_t rows) {
        std::vector<float> h(rows * kWidth);
        if (cudaMemcpyAsync(h.data(), out, h.size() * 4, cudaMemcpyDeviceToHost, st) != cudaSuccess || cudaStreamSynchronize(st) != cudaSuccess)
            throw std::runtime_error("the read-back failed");
        return h;
    };
    std::vector<int32_t> t;
    for (const int n : {1, 700, kChunk})
        for (const int range : {50, kVocab})
            for (const int copies : {1, kStreams}) {
                t.resize((size_t) n);
                for (auto& v : t) v = (int32_t) (rng() % (unsigned) range);
                e.launch(t.data(), n, io, copies, out, st);
                char what[64];
                std::snprintf(what, sizeof what, "chunk of %d rows, %d tokens, %d streams", n, range, copies);
                same(table, t, copies, read((size_t) n * copies), what);
            }
    t.resize(32);
    std::vector<uint16_t> rows(t.size() * kWidth);
    e.gather(t.data(), (int) t.size(), rows.data());
    std::vector<float> wide(rows.size());
    for (size_t i = 0; i < rows.size(); ++i) {
        const uint32_t b = (uint32_t) rows[i] << 16;
        std::memcpy(&wide[i], &b, 4);
    }
    same(table, t, 1, wide, "a window's rows");

    std::vector<void*> card;
    std::vector<int32_t> base((size_t) kBase);
    for (int i = 0; i < kBase; ++i) base[(size_t) i] = (i * 7 + 3) % kVocab;
    std::vector<uint8_t> in_base((size_t) kVocab, 0);
    for (int32_t b : base) in_base[(size_t) b] = 1;
    if (!e.draft_init(base.data(), kBase, kSpare, [&](uint64_t b) {
            void* p = nullptr;
            if (cudaMalloc(&p, (size_t) b) != cudaSuccess) return (void*) nullptr;
            card.push_back(p);
            return p;
        }, err))
        return std::printf("%s\n", err.c_str()), 1;
    std::vector<int32_t> others;
    for (int i = 0; i < kVocab && (int) others.size() < 90; ++i)
        if (!in_base[(size_t) i]) others.push_back(i);   // few, so that they come back in other rows
    std::vector<int32_t> held((size_t) kSpare, -1);
    std::vector<int32_t> asked;
    std::vector<float> got;
    for (int turn = 0; turn < 40; ++turn) {
        std::shuffle(others.begin(), others.end(), rng);
        const int want = 1 + (int) (rng() % kSpare);
        for (int at = 0; at < want;) {
            const int k = std::min(want - at, 1 + (int) (rng() % 9));
            e.draft_put(others.data() + at, at, k, st);
            std::copy(others.begin() + at, others.begin() + at + k, held.begin() + at);
            at += k;
        }
        t.clear();
        for (int32_t h : held)
            if (h >= 0) t.push_back(h);
        for (int i = 0; i < 20; ++i) t.push_back(base[rng() % kBase]);
        if (cudaMemcpyAsync(io, t.data(), t.size() * 4, cudaMemcpyHostToDevice, st) != cudaSuccess) return std::printf("a copy failed\n"), 1;
        e.draft_rows(io, (int) t.size(), out, st);
        const std::vector<float> h = read(t.size());
        asked.insert(asked.end(), t.begin(), t.end());
        got.insert(got.end(), h.begin(), h.end());
    }
    same(table, asked, 1, got, "the drafter's rows over 40 conversations");
    // Back-to-back draft_put wraparounds without intermediate sync: host staging must wait for prior GPU reads.
    for (int wrap = 0; wrap < 12; ++wrap) {
        std::shuffle(others.begin(), others.end(), rng);
        for (int at = 0; at < kSpare; at += 8) {
            const int k = std::min(8, kSpare - at);
            e.draft_put(others.data() + at, at, k, st);
            std::copy(others.begin() + at, others.begin() + at + k, held.begin() + at);
        }
    }
    if (cudaMemcpyAsync(io, held.data(), held.size() * 4, cudaMemcpyHostToDevice, st) != cudaSuccess)
        return std::printf("a copy failed\n"), 1;
    e.draft_rows(io, (int) held.size(), out, st);
    same(table, held, 1, read(held.size()), "the drafter's rows after async wraparounds");
    for (void* p : card) cudaFree(p);
    cudaFree(out), cudaFree(io), cudaStreamDestroy(st);
    std::printf(fails ? "%d checks WRONG\n" : "all checks ok\n", fails);
    return fails != 0;
}
}  // namespace

int main() {
    int n = 0;
    if (cudaGetDeviceCount(&n) != cudaSuccess || n < 1) return std::printf("no CUDA device\n"), 77;
    const std::string path = (std::filesystem::temp_directory_path() / "basalt_embed_file_parity.bin").string();
    int rc = 1;
    try {
        rc = run(path);
    } catch (const std::exception& e) {
        std::printf("%s\n", e.what());
    }
    std::error_code ec;
    std::filesystem::remove(path, ec);
    return rc;
}
