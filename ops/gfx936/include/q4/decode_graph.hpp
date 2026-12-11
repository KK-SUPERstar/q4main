// Decode HIP Graph 执行器（生产路径，gfx936 / DTK 26.04）
//
// 目的：把 decode 一步里的 1038 次细粒度发射压成 1 次 graph launch。
// 约束（缺一不可，否则是错的实现）：
//   1. 捕获期间所有 kernel 参数必须是**已固定的地址**。KV cache、GDN state、
//      workspace 都在捕获前分配好，捕获后不许 realloc —— 本类只接受
//      调用方传入的持久缓冲，自己不做任何 malloc。
//   2. 形状变了要重新捕获。按 bucket 缓存，bucket 语义是 (batch, seq_lens[])，
//      实际用 seq_len 上取整到 64 的桶，避免每个 token 一步都重建。
//   3. 捕获池按 bucket 预估并显式上报，便于和 KV 容量一起做显存预算。
//   4. 捕获失败（如内部出现不允许的同步调用）必须回滚到直发模式，不能静默吞掉。
//
// 这个文件只做 graph 的装载/重放/回收；kernel 本体在 ops 层。
#pragma once

#include <hip/hip_runtime.h>

#include <cstdint>
#include <cstdio>
#include <memory>
#include <string>
#include <unordered_map>
#include <vector>

namespace q4::graph {

struct Bucket {
    int batch = 1;
    int seq_bucket = 0;   // seq_len 上取整到 64
    bool operator==(const Bucket& o) const {
        return batch == o.batch && seq_bucket == o.seq_bucket;
    }
};

struct BucketHash {
    size_t operator()(const Bucket& b) const {
        return (static_cast<size_t>(b.batch) << 32) ^ static_cast<size_t>(b.seq_bucket);
    }
};

inline int seq_to_bucket(int seq_len) { return (seq_len + 63) / 64 * 64; }

struct GraphEntry {
    hipGraph_t graph = nullptr;
    hipGraphExec_t exec = nullptr;
    uint64_t replays = 0;
    uint64_t captures = 0;
};

// 一次 decode 的重放器。capture 阶段调用方通过 body 回调把 kernel 排进 stream。
class DecodeGraphRunner {
public:
    using Body = void (*)(void* ctx, hipStream_t stream);

    DecodeGraphRunner() = default;
    ~DecodeGraphRunner() { clear(); }

    DecodeGraphRunner(const DecodeGraphRunner&) = delete;
    DecodeGraphRunner& operator=(const DecodeGraphRunner&) = delete;

    void set_capture_pool_bytes(size_t bytes) { capture_pool_bytes_ = bytes; }
    void set_enabled(bool on) { enabled_ = on; }

    // 返回 true 表示本步走 graph；false 表示调用方应直发。
    // status 里给出原因，便于在日志里区分“没开”“形状变了重捕”“捕获失败”。
    bool run(const Bucket& bucket, void* ctx, Body body, hipStream_t stream,
             std::string* status) {
        if (!enabled_) {
            if (status) *status = "disabled";
            return false;
        }
        auto it = entries_.find(bucket);
        if (it == entries_.end()) {
            GraphEntry e;
            const char* why = nullptr;
            if (!capture_(bucket, ctx, body, stream, &e, &why)) {
                if (status) *status = std::string("capture_failed:") + (why ? why : "?");
                decay_to_direct_++;
                return false;
            }
            it = entries_.emplace(bucket, e).first;
        }
        hipError_t err = hipGraphLaunch(it->second.exec, stream);
        if (err != hipSuccess) {
            if (status) *status = std::string("launch_failed:") + hipGetErrorString(err);
            return false;
        }
        it->second.replays++;
        if (status) *status = "graph";
        return true;
    }

    // 捕获池经验值：graph 内部节点所需的设备侧临时内存。真机首跑后按实测回填。
    size_t capture_pool_bytes() const { return capture_pool_bytes_; }
    uint64_t decay_to_direct() const { return decay_to_direct_; }
    size_t buckets() const { return entries_.size(); }

    void report(FILE* f) const {
        std::fprintf(f, "graph_buckets=%zu capture_pool_bytes=%zu decay_to_direct=%llu\n",
                     entries_.size(), capture_pool_bytes_,
                     static_cast<unsigned long long>(decay_to_direct_));
        for (const auto& kv : entries_) {
            std::fprintf(f, "  bucket batch=%d seq=%d captures=%llu replays=%llu\n",
                         kv.first.batch, kv.first.seq_bucket,
                         static_cast<unsigned long long>(kv.second.captures),
                         static_cast<unsigned long long>(kv.second.replays));
        }
    }

    void clear() {
        for (auto& kv : entries_) {
            if (kv.second.exec) { (void)hipGraphExecDestroy(kv.second.exec); }
            if (kv.second.graph) { (void)hipGraphDestroy(kv.second.graph); }
        }
        entries_.clear();
    }

private:
    bool capture_(const Bucket& bucket, void* ctx, Body body, hipStream_t stream,
                  GraphEntry* out, const char** why) {
        hipError_t err = hipStreamBeginCapture(stream, hipStreamCaptureModeThreadLocal);
        if (err != hipSuccess) { *why = "begin_capture"; return false; }
        body(ctx, stream);
        hipGraph_t g = nullptr;
        err = hipStreamEndCapture(stream, &g);
        if (err != hipSuccess || g == nullptr) {
            *why = "end_capture";
            // 捕获中途失败时 stream 处于不可用状态，必须让调用方重建 stream。
            return false;
        }
        hipGraphExec_t exec = nullptr;
        err = hipGraphInstantiate(&exec, g, nullptr, nullptr, 0);
        if (err != hipSuccess || exec == nullptr) {
            (void)hipGraphDestroy(g);
            *why = "instantiate";
            return false;
        }
        out->graph = g;
        out->exec = exec;
        out->captures = 1;
        out->replays = 0;
        (void)bucket;
        return true;
    }

    std::unordered_map<Bucket, GraphEntry, BucketHash> entries_;
    size_t capture_pool_bytes_ = 0;
    uint64_t decay_to_direct_ = 0;
    bool enabled_ = false;
};

}  // namespace q4::graph
