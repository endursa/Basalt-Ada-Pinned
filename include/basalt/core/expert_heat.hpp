// include/basalt/core/expert_heat.hpp - how often each routed expert was used, kept across runs: a start fills its VRAM
// copies with the experts the runs before used most instead of the file's first ones.
#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <numeric>
#include <string>
#include <system_error>
#include <utility>
#include <vector>

namespace basalt::core {

/// The mark of the pack the counts belong to: its size, every layer's first expert's place and a sample of that expert's
/// bytes, so another model of the same shape differs. `read(dst, n, off)` reads the pack; false when it fails.
template <class Read>
bool expert_heat_mark(uint64_t pack_bytes, const std::vector<std::pair<uint64_t, uint64_t>>& first, Read&& read, uint64_t& mark) {
    mark = 14695981039346656037ull;
    const auto mix = [&](const unsigned char* p, size_t n) {
        for (size_t i = 0; i < n; ++i) mark = (mark ^ p[i]) * 1099511628211ull;
    };
    const auto mix64 = [&](uint64_t x) { mix(reinterpret_cast<const unsigned char*>(&x), sizeof x); };
    mix64(pack_bytes);
    unsigned char sample[4096];
    for (const auto& [off, bytes] : first) {
        const size_t n = (size_t) std::min<uint64_t>(bytes, sizeof sample);
        if (!read(sample, n, off + (bytes - n) / 2)) return false;
        mix64(off), mix64(bytes), mix(sample, n);
    }
    return true;
}

/// The file: "BHEAT1\0\0", layers and experts (uint32), a mark of the model (uint64), then layers x experts floats.
class ExpertHeat {
public:
    static constexpr uint64_t kHalfLife = 65536;   ///< tokens until a use counts half
    static constexpr uint64_t kSaveEvery = 8192;   ///< tokens between two saves: a killed server loses at most these

    void open(int n_layers, int n_expert, uint64_t mark) {
        layers_ = n_layers, experts_ = n_expert, mark_ = mark;
        heat_.assign((size_t) n_layers * (size_t) n_expert, 0.f);
        dirty_ = false;
    }
    bool active() const { return !heat_.empty(); }
    bool dirty() const { return dirty_; }
    void count(size_t index) { heat_[index] += 1.f; dirty_ = true; }
    void decay() { for (float& h : heat_) h *= 0.5f; }
    float at(int layer, int e) const { return heat_[(size_t) layer * (size_t) experts_ + (size_t) e]; }

    /// False with `why` when the file is missing, damaged or another model's; the counts then stay at zero.
    bool load(const std::string& path, std::string& why) {
        std::FILE* f = std::fopen(path.c_str(), "rb");
        if (f == nullptr) { why = "no file yet"; return false; }
        Header h{};
        std::vector<float> in(heat_.size());
        char more;
        const bool whole = std::fread(&h, sizeof h, 1, f) == 1 && h.same(header()) &&
                           std::fread(in.data(), sizeof(float), in.size(), f) == in.size() && std::fread(&more, 1, 1, f) == 0;
        std::fclose(f);
        if (!whole) { why = "damaged or another model's"; return false; }
        for (float v : in)
            if (!std::isfinite(v) || v < 0.f) { why = "damaged"; return false; }
        heat_ = std::move(in);
        dirty_ = false;
        return true;
    }

    /// Through a second file, so a stop in the middle keeps the last whole one.
    bool save(const std::string& path, std::string& why) {
        const std::string tmp = path + ".tmp";
        std::FILE* f = std::fopen(tmp.c_str(), "wb");
        if (f == nullptr) { why = "cannot create " + tmp; return false; }
        const Header h = header();
        bool ok = std::fwrite(&h, sizeof h, 1, f) == 1 && std::fwrite(heat_.data(), sizeof(float), heat_.size(), f) == heat_.size();
        ok = std::fclose(f) == 0 && ok;
        std::error_code ec;
        if (ok) std::filesystem::rename(tmp, path, ec);
        if (!ok || ec) {
            std::filesystem::remove(tmp, ec);
            why = "cannot write " + path;
            return false;
        }
        dirty_ = false;
        return true;
    }

    /// [layer * experts + rank] expert, the most used first; equal counts (a layer never counted) keep `prior`'s order,
    /// or the file's when it is empty.
    std::vector<int32_t> rank(const std::vector<int32_t>& prior) const {
        std::vector<int32_t> out(heat_.size());
        for (int l = 0; l < layers_; ++l) {
            const auto from = out.begin() + (std::ptrdiff_t) l * experts_;
            if (prior.size() == out.size()) std::copy_n(prior.begin() + (std::ptrdiff_t) l * experts_, experts_, from);
            else std::iota(from, from + experts_, 0);
            std::stable_sort(from, from + experts_, [&](int32_t a, int32_t b) { return at(l, a) > at(l, b); });
        }
        return out;
    }

private:
    struct Header {
        char magic[8];
        uint32_t layers, experts;
        uint64_t mark;
        bool same(const Header& o) const { return std::memcmp(this, &o, sizeof o) == 0; }
    };
    Header header() const {
        Header h{};
        std::memcpy(h.magic, "BHEAT1", 6);
        h.layers = (uint32_t) layers_, h.experts = (uint32_t) experts_, h.mark = mark_;
        return h;
    }
    int layers_ = 0, experts_ = 0;
    uint64_t mark_ = 0;
    std::vector<float> heat_;
    bool dirty_ = false;
};

}  // namespace basalt::core
