// src/models/mistral5/vision.hpp - Mistral 5 image input: the release's preprocessing and its image encoder (a 2D-rotary
// transformer over 14-pixel patches, a 2x2 patch merger and a two-layer adapter to the text model's width).
//
// A picture is scaled so its longer side is at most the encoder's image size, then resized (bicubic, a = -0.75, the
// release's cv2 INTER_CUBIC on float pixels) to whole 28-pixel cells and normalised with the CLIP mean and std. Its
// prompt block is a row of [IMG] per cell column and an [IMG_BREAK] per cell row, the last one [IMG_END]; the encoder's
// rows stand in for the [IMG] tokens' embeddings, the break and end tokens keep their own. The engine hands the whole
// block's rows back (the break and end rows from the token embedding), so the prompt holds one [IMG] per row.
#pragma once

#include "basalt/platform/memory.hpp"
#include "basalt/vision/preprocess.hpp"

#include "models/mistral5/pack.hpp"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <memory>
#include <string>
#include <vector>

namespace basalt::models::mistral5 {

struct Pack;

/// A picture's cells across and down, and the pixel size it is read at (28 pixels a cell).
struct ImagePlan {
    int cols = 0, rows = 0;
    int w() const { return cols * 28; }
    int h() const { return rows * 28; }
    int block_rows() const { return rows * (cols + 1); }   ///< its prompt block: a row a cell, a break a cell row
};

/// The release's plan of a w x h picture for an encoder of `image_size` pixels a side at most (28-pixel cells).
ImagePlan plan_image(int w, int h, int image_size);
/// The picture as planar float [3][h][w] at the plan's size: cv2-style bicubic (a = -0.75, replicated border) of the
/// 0-255 values, then (v / 255 - mean) / std with the CLIP statistics.
void preprocess(const vision::Image& src, const ImagePlan& p, std::vector<float>& planar);

/// --vision: the encoder's weights (Q8_0 matrices, or BF16 in a pack made before they were quantized) staged in
/// page-locked RAM once; an encode streams them through the card a layer at a time, decoding a layer's matrices to BF16 in
/// its staging buffer, and takes its work buffers for the picture, then gives them back.
class ImageEncoder {
public:
    ImageEncoder();
    ~ImageEncoder();
    ImageEncoder(const ImageEncoder&) = delete;
    ImageEncoder& operator=(const ImageEncoder&) = delete;

    /// Stages the pack's v.* tensors (read from `fd`).
    bool stage(const Pack& pack, int fd, std::string& err, uint64_t ram_reserve = 0,
               const platform::HostMemory* hm_override = nullptr);
    bool staged() const { return impl_ != nullptr; }
    uint64_t weights_bytes() const;
    /// Full pinned size (all layers) and minimum 2-layer streaming ring size.
    static uint64_t staged_bytes_full(const Geometry& g) { return host_bytes(g, (uint64_t) g.v_layers); }
    static uint64_t staged_bytes_ring(const Geometry& g) { return host_bytes(g, std::min<uint64_t>(2, (uint64_t) std::max(g.v_layers, 0))); }
    /// Whether host memory (including leaf/cgroup cap and `ram_reserve` via `platform::ram_usable`) allows pinning all layers.
    static bool can_pin_all(const Geometry& g, const platform::HostMemory& hm, uint64_t ram_reserve) {
        if (g.v_layers <= 2) return false;
        // BASALT_MISTRAL5_VISION_STREAM=1: always the ring, so on a machine whose RAM the experts fill the encoder takes none of it
        if (const char* v = std::getenv("BASALT_MISTRAL5_VISION_STREAM"); v && *v && *v != '0') return false;
        const uint64_t full = staged_bytes_full(g);
        constexpr uint64_t kPinHeadroom = 4ull << 30;
        const uint64_t usable = platform::ram_usable(hm, ram_reserve, /*page_locked=*/true);
        return usable >= full + kPinHeadroom;
    }
    /// The page-locked bytes `stage` plans for this geometry and host memory state.
    static uint64_t staged_bytes(const Geometry& g);
    static uint64_t staged_bytes(const Geometry& g, const platform::HostMemory& hm, uint64_t ram_reserve) {
        return can_pin_all(g, hm, ram_reserve) ? staged_bytes_full(g) : staged_bytes_ring(g);
    }
    /// The device bytes an encode of the largest picture takes.
    uint64_t region_bytes() const;

    /// A picture file's prompt block rows [block_rows][text width]: the [IMG] rows the encoder's, the [IMG_BREAK] and
    /// [IMG_END] rows `brk` and `end` (those tokens' embeddings).
    bool encode(const uint8_t* data, size_t bytes, const float* brk, const float* end, std::vector<float>& rows, int& n_rows,
                int& w, int& h, std::string& err);
    /// The encoder's rows of a planar picture at a plan's size ([rows * cols][text width], cells in raster order).
    bool run(const std::vector<float>& planar, const ImagePlan& p, std::vector<float>& rows, std::string& err);

private:
    /// The page-locked bytes of the globals and `layers` layers as the pack stores them (Q8_0: 34 bytes per 32 values).
    static uint64_t host_bytes(const Geometry& g, uint64_t layers) {
        auto align256 = [](uint64_t n) { return (n + 255) & ~uint64_t{255}; };
        auto matrix = [&](uint64_t rows, uint64_t cols) { return align256(g.v_q8 ? rows * (cols / 32) * 34 : rows * cols * 2); };
        const uint64_t W = (uint64_t) g.v_width, F = (uint64_t) g.v_ff, E = (uint64_t) g.n_embd,
                       pp = 3ull * g.v_patch * g.v_patch, norm = align256(W * 4);
        const uint64_t globals = align256(W * pp * 4) + 2 * norm + matrix(W, 4 * W) + matrix(E, W) + matrix(E, E);
        const uint64_t layer = matrix(3 * W, W) + matrix(W, W) + matrix(2 * F, W) + matrix(W, F) + 2 * norm;
        return globals + layers * layer;
    }
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

}  // namespace basalt::models::mistral5
