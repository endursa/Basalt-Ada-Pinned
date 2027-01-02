// src/models/mistral5/embed_file.hpp - BASALT_MISTRAL5_EMBED_FILE=1: the token embedding left in the pack file instead of
// page-locked RAM, for a machine whose RAM the experts fill. A window's rows are gathered by the host and copied beside its
// tokens, a prompt chunk's go through a small page-locked ring; only the rows the drafter's chain picks on the card (its
// vocabulary's) stay page-locked. The rows' bits are the file's either way.
#pragma once

#include "basalt/platform/mapped_file.hpp"

#include <cuda_runtime_api.h>

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <functional>
#include <stdexcept>
#include <string>
#include <vector>

namespace basalt::models::mistral5 {

inline bool embed_file_asked() {
    const char* v = std::getenv("BASALT_MISTRAL5_EMBED_FILE");
    return v && *v && *v != '0';
}
/// Whether a one-card or peer start leaves the table in the file: asked for, and no drafter that picks from the whole
/// vocabulary (its chain reads any row on the card).
inline bool embed_from_file(bool mtp, size_t draft_ids) { return embed_file_asked() && (!mtp || draft_ids > 0); }

/// Splits a chunk's tokens into runs of at most `cap` distinct ones and numbers each run's distinct tokens in the order they
/// come (host bookkeeping only).
class EmbedRuns {
public:
    void init(int64_t n_vocab, int cap) { at_.assign((size_t) n_vocab, -1), cap_ = cap, uniq_.clear(); }
    /// The rows of tokens[0 .. n) the next run takes: row i reads place idx[i] = base + its token's number.
    int take(const int32_t* tokens, int n, int32_t base, int32_t* idx) {
        for (int32_t t : uniq_) at_[(size_t) t] = -1;
        uniq_.clear();
        int i = 0;
        for (; i < n; ++i) {
            const int32_t t = tokens[i];
            if (t < 0 || (size_t) t >= at_.size())
                throw std::out_of_range("mistral5: token " + std::to_string(t) + " is out of the vocabulary");
            if (at_[(size_t) t] < 0) {
                if ((int) uniq_.size() == cap_) break;
                at_[(size_t) t] = (int32_t) uniq_.size();
                uniq_.push_back(t);
            }
            idx[i] = base + at_[(size_t) t];
        }
        return i;
    }
    const std::vector<int32_t>& uniq() const { return uniq_; }

private:
    std::vector<int32_t> at_, uniq_;
    int cap_ = 1;
};

/// Which spare row the drafter's index names for a token (host bookkeeping only). A token can sit in two rows: its row of an
/// earlier conversation stays pickable until it is given away, so a token losing the row the index names falls back to its other.
class SpareRows {
public:
    void init(int64_t spare) { held_.assign((size_t) spare, -1); }
    /// Rows at .. at + k take `tokens`; out[2k][2]: the index's changes as (token, spare row), later ones never contradict.
    void put(const int32_t* tokens, int64_t at, int64_t k, int32_t* out) {
        const std::vector<int32_t> old(held_.begin() + at, held_.begin() + at + k);
        std::copy(tokens, tokens + k, held_.begin() + at);
        for (int64_t i = 0; i < k; ++i) {
            int32_t* o = out + 4 * i;
            o[0] = o[2] = tokens[i];
            o[1] = o[3] = at_of(tokens[i], at);
            if (old[(size_t) i] < 0) continue;   // a row not given out yet
            if (const int32_t r = at_of(old[(size_t) i], at); r >= 0) o[2] = old[(size_t) i], o[3] = r;
        }
    }

private:
    // the token's row, the first from `from` on (then from the start); -1: none
    int32_t at_of(int32_t t, int64_t from) const {
        auto it = std::find(held_.begin() + from, held_.end(), t);
        if (it == held_.end()) it = std::find(held_.begin(), held_.end(), t);
        return it == held_.end() ? -1 : (int32_t) (it - held_.begin());
    }
    std::vector<int32_t> held_;
};

class EmbedFile {
public:
    static constexpr int kRingRows = 3072, kRings = 2;   ///< distinct rows a run holds, and the runs in flight

    ~EmbedFile();
    /// Maps the table's `n_vocab` rows of `width` BF16 values at `off`; `max_rows`: a prompt chunk's most.
    bool open(const std::string& path, uint64_t off, int64_t n_vocab, int width, int max_rows, std::string& err);
    /// Page-locked RAM beside the file, for the start's plan: the ring and the drafter's rows.
    static uint64_t host_bytes(int width, size_t draft_ids, int64_t spare) {
        const uint64_t rb = (uint64_t) width * 2;
        return (uint64_t) kRings * kRingRows * rb + (draft_ids ? ((uint64_t) draft_ids + (uint64_t) spare) * rb : 0);
    }
    /// The card's bytes for the drafter's index and spare rows.
    static uint64_t card_bytes(int64_t n_vocab, int width, int64_t spare) {
        return (uint64_t) n_vocab * 4 + (uint64_t) spare * (uint64_t) width * 2;
    }
    uint64_t pinned_bytes() const { return pinned_; }

    /// Rows of `tokens` side by side into `dst` [n][width].
    void gather(const int32_t* tokens, int n, uint16_t* dst);
    /// A prompt chunk's rows into out [n][copies][width]; `io` [n] on the card takes their places in the ring. Throws on a
    /// CUDA failure as the kernels do.
    void launch(const int32_t* tokens, int n, int32_t* io, int copies, float* out, cudaStream_t st);

    /// The drafter's rows: `ids` its vocabulary's tokens (page-locked), then `spare` rows on the card draft_put fills.
    bool draft_init(const int32_t* ids, int64_t n, int64_t spare, const std::function<void*(uint64_t)>& card, std::string& err);
    /// Spare rows at .. at + k get `tokens`, in the order of `st`.
    void draft_put(const int32_t* tokens, int64_t at, int64_t k, cudaStream_t st);
    /// Rows of tokens the chain picked on the card, into out [rows][width].
    void draft_rows(const int32_t* tokens, int rows, float* out, cudaStream_t st) const;

private:
    const uint16_t* row(int32_t t) const { return table_ + (size_t) t * (size_t) width_; }
    void* pin(uint64_t bytes, void** dev);
    void ask_ahead(const std::vector<int32_t>& tokens);

    platform::MappedFile file_;
    const uint16_t* table_ = nullptr;
    int64_t n_vocab_ = 0, n_draft_ = 0, n_spare_ = 0;
    int width_ = 0, max_rows_ = 0, next_ = 0;
    uint64_t pinned_ = 0, reclaim_gen_ = 0;
    std::vector<void*> host_;
    std::vector<uint8_t> asked_;   // tokens whose pages were asked for once
    EmbedRuns runs_;
    uint16_t *ring_ = nullptr, *ring_dev_ = nullptr;   // [kRings][kRingRows][width]
    int32_t* ids_ = nullptr;                           // [kRings][max_rows]
    cudaEvent_t done_[kRings] = {};
    cudaEvent_t draft_done_ = nullptr;
    std::vector<uint8_t> draft_pending_;   // spare slots written in spare_h_/puts_ since last draft_done_ sync
    uint16_t *draft_dev_ = nullptr, *spare_ = nullptr, *spare_h_ = nullptr;
    int32_t* index_ = nullptr;   // on the card [n_vocab]: a draft token's row
    SpareRows held_;
    int32_t *puts_ = nullptr, *puts_dev_ = nullptr;   // page-locked [spare][2][2]: the index's changes, at their rows' offset
};

}  // namespace basalt::models::mistral5
