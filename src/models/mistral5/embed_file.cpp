// src/models/mistral5/embed_file.cpp - the token embedding read from the pack file (embed_file.hpp).
#include "models/mistral5/embed_file.hpp"

#include "basalt/models/mistral5/kernels.hpp"
#include "basalt/platform/memory.hpp"

#include <algorithm>
#include <cstring>
#include <stdexcept>

namespace basalt::models::mistral5 {

EmbedFile::~EmbedFile() {
    if (table_) platform::ram_guard_reclaim_view(file_.data(), 0);   // before the view is unmapped
    if (draft_done_) cudaEventDestroy(draft_done_);
    for (cudaEvent_t e : done_)
        if (e) cudaEventDestroy(e);
    for (void* p : host_) cudaFreeHost(p);
}

void* EmbedFile::pin(uint64_t bytes, void** dev) {
    void* p = nullptr;
    const unsigned flags = dev ? cudaHostAllocMapped : cudaHostAllocDefault;
    if (cudaHostAlloc(&p, (size_t) bytes, flags) != cudaSuccess) {
        (void) cudaGetLastError();
        return nullptr;
    }
    host_.push_back(p);
    pinned_ += bytes;
    if (dev && cudaHostGetDevicePointer(dev, p, 0) != cudaSuccess) {
        (void) cudaGetLastError();
        return nullptr;
    }
    return p;
}

bool EmbedFile::open(const std::string& path, uint64_t off, int64_t n_vocab, int width, int max_rows, std::string& err) {
    platform::MapOptions opt;
    opt.offset = off;
    opt.bytes = (uint64_t) n_vocab * (uint64_t) width * 2;
    std::string why;
    auto map = platform::MappedFile::open_ro(path, &why, opt);
    if (!map || map->size() < opt.bytes) {
        err = "cannot map the token embedding: " + why;
        return false;
    }
    file_ = std::move(*map);
    table_ = reinterpret_cast<const uint16_t*>(file_.data());
    n_vocab_ = n_vocab, width_ = width, max_rows_ = max_rows;
    platform::ram_guard_reclaim_view(file_.data(), file_.size());
    reclaim_gen_ = platform::ram_guard_reclaim_gen();
    asked_.assign((size_t) n_vocab, 0);
    runs_.init(n_vocab, kRingRows);
    void* dev = nullptr;
    ring_ = static_cast<uint16_t*>(pin((uint64_t) kRings * kRingRows * (uint64_t) width * 2, &dev));
    ring_dev_ = static_cast<uint16_t*>(dev);
    ids_ = static_cast<int32_t*>(pin((uint64_t) kRings * (uint64_t) max_rows * 4, nullptr));
    if (!ring_ || !ids_) {
        err = "cannot pin the token embedding's staging";
        return false;
    }
    for (cudaEvent_t& e : done_)
        if (cudaEventCreateWithFlags(&e, cudaEventDisableTiming) != cudaSuccess) {
            err = "cannot create the token embedding's events";
            return false;
        }
    return true;
}

// The pages of tokens read for the first time, asked for side by side: one at a time they would fault in one after the other.
void EmbedFile::ask_ahead(const std::vector<int32_t>& tokens) {
    const uint64_t gen = platform::ram_guard_reclaim_gen();
    if (gen != reclaim_gen_) {
        std::fill(asked_.begin(), asked_.end(), 0);
        reclaim_gen_ = gen;
    }
    std::vector<const void*> at;
    std::vector<uint64_t> size;
    for (int32_t t : tokens) {
        if (t < 0 || t >= n_vocab_)
            throw std::out_of_range("mistral5: token " + std::to_string(t) + " is out of the vocabulary");
        if (asked_[(size_t) t]) continue;
        asked_[(size_t) t] = 1;
        at.push_back(row(t));
        size.push_back((uint64_t) width_ * 2);
    }
    if (at.size() > 8) platform::advise_willneed(at.data(), size.data(), at.size());
}

void EmbedFile::gather(const int32_t* tokens, int n, uint16_t* dst) {
    for (int i = 0; i < n; ++i) {
        const int32_t t = tokens[i];
        if (t < 0 || t >= n_vocab_)
            throw std::out_of_range("mistral5: token " + std::to_string(t) + " is out of the vocabulary");
        std::memcpy(dst + (size_t) i * width_, row(t), (size_t) width_ * 2);
    }
}

void EmbedFile::launch(const int32_t* tokens, int n, int32_t* io, int copies, float* out, cudaStream_t st) {
    if (n > max_rows_) throw std::runtime_error("mistral5: more embedding rows than a chunk holds");
    for (int a = 0; a < n;) {
        const int s = next_;
        next_ = (next_ + 1) % kRings;
        if (cudaEventSynchronize(done_[s]) != cudaSuccess) throw std::runtime_error("mistral5: the embedding's ring failed");
        int32_t* idx = ids_ + (size_t) s * max_rows_;
        const int k = runs_.take(tokens + a, n - a, s * kRingRows, idx);
        ask_ahead(runs_.uniq());
        gather(runs_.uniq().data(), (int) runs_.uniq().size(), ring_ + (size_t) s * kRingRows * width_);
        cudaMemcpyAsync(io + a, idx, (size_t) k * 4, cudaMemcpyHostToDevice, st);
        float* o = out + (size_t) a * copies * width_;
        if (copies == 1) embed_rows(ring_dev_, io + a, k, width_, o, st);
        else embed_streams(ring_dev_, io + a, k, width_, o, st);
        cudaEventRecord(done_[s], st);
        a += k;
    }
}

bool EmbedFile::draft_init(const int32_t* ids, int64_t n, int64_t spare, const std::function<void*(uint64_t)>& card, std::string& err) {
    const uint64_t rb = (uint64_t) width_ * 2;
    void* dev = nullptr;
    auto* h = static_cast<uint16_t*>(pin((uint64_t) n * rb, &dev));
    spare_h_ = static_cast<uint16_t*>(pin((uint64_t) spare * rb, nullptr));
    void* puts = nullptr;
    puts_ = static_cast<int32_t*>(pin((uint64_t) spare * 16, &puts));
    puts_dev_ = static_cast<int32_t*>(puts);
    held_.init(spare);
    index_ = static_cast<int32_t*>(card((uint64_t) n_vocab_ * 4));
    spare_ = static_cast<uint16_t*>(card((uint64_t) spare * rb));
    if (!h || !spare_h_ || !puts_ || !index_ || !spare_) {
        err = "no room for the drafter's embedding rows";
        return false;
    }
    draft_dev_ = static_cast<uint16_t*>(dev);
    n_draft_ = n;
    n_spare_ = spare;
    draft_pending_.assign((size_t) spare, 0);
    if (!draft_done_ && cudaEventCreateWithFlags(&draft_done_, cudaEventDisableTiming) != cudaSuccess) {
        err = "cannot create the drafter's embedding event";
        return false;
    }
    ask_ahead(std::vector<int32_t>(ids, ids + n));
    gather(ids, (int) n, h);
    (void) platform::drop_mapped_view(file_.data(), file_.size(), 0, file_.size());   // read once: not this process's RAM any more
    // Pages were dropped from the working set, so allow future prompts to batch-prefetch them again.
    std::fill(asked_.begin(), asked_.end(), 0);
    std::vector<int32_t> index((size_t) n_vocab_, 0);
    for (int64_t i = 0; i < n; ++i) index[(size_t) ids[i]] = (int32_t) i;
    if (cudaMemcpy(index_, index.data(), index.size() * 4, cudaMemcpyHostToDevice) != cudaSuccess ||
        cudaMemset(spare_, 0, (size_t) spare * rb) != cudaSuccess) {
        err = "cannot fill the drafter's embedding index";
        return false;
    }
    return true;
}

void EmbedFile::draft_put(const int32_t* tokens, int64_t at, int64_t k, cudaStream_t st) {
    if (!index_ || k <= 0) return;
    if (at < 0 || at + k > n_spare_) throw std::runtime_error("mistral5: draft embedding spare row out of range");
    // Wait before overwriting host-staged spare rows or index deltas that an earlier async draft_put may still be reading.
    bool overlap = false;
    for (int64_t i = at; i < at + k; ++i)
        if (draft_pending_[(size_t) i]) {
            overlap = true;
            break;
        }
    if (overlap && draft_done_) {
        if (cudaEventSynchronize(draft_done_) != cudaSuccess)
            throw std::runtime_error("mistral5: the drafter's embedding sync failed");
        std::fill(draft_pending_.begin(), draft_pending_.end(), 0);
    }
    uint16_t* h = spare_h_ + (size_t) at * width_;   // staged at the rows' own offset, as the head rows' tokens are
    gather(tokens, (int) k, h);
    cudaMemcpyAsync(spare_ + (size_t) at * width_, h, (size_t) k * width_ * 2, cudaMemcpyHostToDevice, st);
    held_.put(tokens, at, k, puts_ + 4 * at);
    embed_index_put(index_, puts_dev_ + 4 * at, (int32_t) n_draft_, (int) (2 * k), st);
    for (int64_t i = at; i < at + k; ++i) draft_pending_[(size_t) i] = 1;
    if (draft_done_) cudaEventRecord(draft_done_, st);
}

void EmbedFile::draft_rows(const int32_t* tokens, int rows, float* out, cudaStream_t st) const {
    embed_draft_rows(draft_dev_, spare_, (int32_t) n_draft_, index_, tokens, rows, width_, out, st);
}

}  // namespace basalt::models::mistral5
