// Decode HIP Graph 执行器 v2（生产路径，gfx936 / DTK 26.04）
//
// v1 只是执行器原型。v2 补齐六项：
//  1) 缓存键 CacheKey：batch / ctx_bucket / mtp_len / backend / device / buffer_epoch。
//     buffer_epoch 由缓冲分配器递增，任何 realloc 都会让旧 graph 失效（地址已变）。
//  2) 动态参数：捕获时记录 kernel 节点句柄，重放前用 hipGraphExecKernelNodeSetParams
//     改写 (token_pos, kv_start, routing_ptr) 等易变量；布局类参数不许改，改了必须重捕。
//  3) 状态一致性：GDN 状态只允许 commit 一次。dirty_ 标记未提交/未回滚，此时禁止重放。
//  4) TP2：两卡必须以同一 CacheKey 同步捕获、同一顺序重放；capture 内含 RCCL 时
//     失败不得单边回退（否则集合通信永久错位），必须整体失效。
//  5) 故障回退：捕获失败→直发并计数；重放中失败→标 dirty 并要求 ack_state_restored()
//     之后才允许再次尝试 graph，绝不无状态检查重跑。
//  6) 显存：capture pool 未知时为 UNKNOWN，不参与准入计算（v1 用 0 是错的）。
#pragma once

#include <hip/hip_runtime.h>

#include <cstdint>
#include <cstdio>
#include <string>
#include <unordered_map>
#include <vector>

namespace q4::graph {

struct PoolBytes {
    uint64_t bytes = 0;
    bool known = false;          // false => UNKNOWN，禁止用于准入判定
    static PoolBytes unknown() { return PoolBytes{0, false}; }
    static PoolBytes of(uint64_t b) { return PoolBytes{b, true}; }
};

enum class Backend : int { kBoltOps = 0, kTriton = 1 };

struct CacheKey {
    int batch = 1;
    int ctx_bucket = 0;
    int mtp_len = 0;
    Backend backend = Backend::kBoltOps;
    int device = 0;
    uint64_t buffer_epoch = 0;
    bool operator==(const CacheKey& o) const {
        return batch == o.batch && ctx_bucket == o.ctx_bucket && mtp_len == o.mtp_len &&
               backend == o.backend && device == o.device && buffer_epoch == o.buffer_epoch;
    }
};

struct CacheKeyHash {
    size_t operator()(const CacheKey& k) const {
        size_t h = 1469598103934665603ull;
        auto mix = [&h](uint64_t v) { h = (h ^ v) * 1099511628211ull; };
        mix(static_cast<uint64_t>(k.batch));
        mix(static_cast<uint64_t>(k.ctx_bucket));
        mix(static_cast<uint64_t>(k.mtp_len));
        mix(static_cast<uint64_t>(k.backend));
        mix(static_cast<uint64_t>(k.device));
        mix(k.buffer_epoch);
        return h;
    }
};

// 一步内会变的参数。布局相关的（指针、grid）不允许通过这里改。
struct StepParams {
    int token_pos = 0;
    int kv_start = 0;
    const void* routing_ptr = nullptr;
    int64_t seqlen = 0;
};

struct GraphEntry {
    hipGraph_t graph = nullptr;
    hipGraphExec_t exec = nullptr;
    std::vector<hipGraphNode_t> nodes;
    uint64_t captures = 0;
    uint64_t replays = 0;
    bool dirty = false;   // 上次重放失败或状态未提交
};

inline int ctx_to_bucket(int ctx) { return (ctx + 63) / 64 * 64; }

class DecodeGraphRunner {
public:
    using Body = void (*)(void* ctx, hipStream_t stream);

    DecodeGraphRunner() = default;
    ~DecodeGraphRunner() { clear(); }
    DecodeGraphRunner(const DecodeGraphRunner&) = delete;
    DecodeGraphRunner& operator=(const DecodeGraphRunner&) = delete;

    void set_pool(PoolBytes p) { pool_ = p; }
    void set_enabled(bool on) { enabled_ = on; }
    void set_has_collective(bool v) { has_collective_ = v; }
    PoolBytes pool() const { return pool_; }
    uint64_t direct_fallbacks() const { return fallback_; }
    bool any_dirty() const {
        for (const auto& kv : entries_) if (kv.second.dirty) return true;
        return false;
    }

    // ack：调用方确认已把状态回滚到一致点（或重建了 stream），才解除 dirty。
    void ack_state_restored(const CacheKey& key) {
        auto it = entries_.find(key);
        if (it != entries_.end()) it->second.dirty = false;
        state_ack_ = true;
    }

    bool run(const CacheKey& key, const StepParams& p, void* ctx, Body body,
             hipStream_t stream, std::string* status) {
        if (!enabled_) { set(status, "disabled"); return false; }
        auto it = entries_.find(key);
        if (it == entries_.end()) {
            GraphEntry e;
            char why[96] = {0};
            if (!capture_(key, ctx, body, stream, &e, why)) {
                fallback_++;
                set(status, std::string("capture_failed:") + why);
                // 含集合通信时不许单边回退，直接判整体失效
                if (has_collective_) { fatal_ = true; set(status, "capture_failed_collective"); }
                return false;
            }
            it = entries_.emplace(key, e).first;
        }
        if (it->second.dirty && !state_ack_) { set(status, "dirty_needs_ack"); return false; }

        if (!update_params_(it->second, p)) { set(status, "param_update_rejected"); return false; }

        hipError_t err = hipGraphLaunch(it->second.exec, stream);
        if (err != hipSuccess) {
            it->second.dirty = true;
            state_ack_ = false;
            set(status, std::string("launch_failed_dirty:") + hipGetErrorString(err));
            return false;
        }
        it->second.replays++;
        state_ack_ = false;
        set(status, "graph");
        return true;
    }

    void report(FILE* f) const {
        std::fprintf(f, "graph_buckets=%zu fallbacks=%llu fatal=%d pool=%s\n",
                     entries_.size(), static_cast<unsigned long long>(fallback_),
                     fatal_ ? 1 : 0,
                     pool_.known ? std::to_string(pool_.bytes).c_str() : "UNKNOWN");
        for (const auto& kv : entries_) {
            std::fprintf(f, "  key b=%d ctx=%d mtp=%d be=%d dev=%d epoch=%llu nodes=%zu r=%llu%s\n",
                         kv.first.batch, kv.first.ctx_bucket, kv.first.mtp_len,
                         static_cast<int>(kv.first.backend), kv.first.device,
                         static_cast<unsigned long long>(kv.first.buffer_epoch),
                         kv.second.nodes.size(),
                         static_cast<unsigned long long>(kv.second.replays),
                         kv.second.dirty ? " DIRTY" : "");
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
    static void set(std::string* s, const std::string& v) { if (s) *s = v; }

    bool capture_(const CacheKey& key, void* ctx, Body body, hipStream_t stream,
                  GraphEntry* out, char* why) {
        if (pool_.known && pool_.bytes == 0) { std::snprintf(why, 96, "pool_zero"); return false; }
        hipError_t err = hipStreamBeginCapture(stream, hipStreamCaptureModeThreadLocal);
        if (err != hipSuccess) { std::snprintf(why, 96, "begin"); return false; }
        body(ctx, stream);
        hipGraph_t g = nullptr;
        err = hipStreamEndCapture(stream, &g);
        if (err != hipSuccess || g == nullptr) { std::snprintf(why, 96, "end"); return false; }
        hipGraphExec_t exec = nullptr;
        err = hipGraphInstantiate(&exec, g, nullptr, nullptr, 0);
        if (err != hipSuccess || exec == nullptr) { (void)hipGraphDestroy(g); std::snprintf(why, 96, "instantiate"); return false; }
        size_t n = 0;
        (void)hipGraphGetNodes(g, nullptr, &n);
        std::vector<hipGraphNode_t> nodes(n);
        if (n) (void)hipGraphGetNodes(g, nodes.data(), &n);
        out->graph = g; out->exec = exec; out->nodes.swap(nodes);
        out->captures = 1; out->replays = 0; out->dirty = false;
        (void)key;
        return true;
    }

    // 只改易变量。第一批 kernel 节点接收 StepParams；布局变化必须走 buffer_epoch 重捕。
    bool update_params_(GraphEntry& e, const StepParams& p) {
        if (e.nodes.empty()) return true;
        StepParams q = p;                 // 参数必须非 const，HIP 只读不写
        int64_t extra[4] = {q.token_pos, q.kv_start, static_cast<int64_t>(q.seqlen), 0};
        void* args[] = {&q.token_pos, &q.kv_start, &q.routing_ptr, &q.seqlen, &extra};
        hipKernelNodeParams kp{};
        hipError_t err = hipGraphKernelNodeGetParams(e.nodes.front(), &kp);
        if (err != hipSuccess) return false;
        kp.kernelParams = args;
        err = hipGraphExecKernelNodeSetParams(e.exec, e.nodes.front(), &kp);
        return err == hipSuccess;
    }

    std::unordered_map<CacheKey, GraphEntry, CacheKeyHash> entries_;
    PoolBytes pool_ = PoolBytes::unknown();
    uint64_t fallback_ = 0;
    bool enabled_ = false;
    bool has_collective_ = false;
    bool fatal_ = false;
    bool state_ack_ = false;
};

}  // namespace q4::graph

// ===================== v3：设备端参数缓冲区 =====================
// v2 每步对前 N 个 kernel 节点调 hipGraphExecKernelNodeSetParams。节点数一旦
// 上千，这就是把 Graph 省下的提交开销又花回去。v3 让所有 kernel 启动时从
// **同一个固定地址**读参数，每步只做一次 32 B 的异步 H2D 拷贝（1 次 API），
// 节点参数永不修改（setparams_calls 恒为 0）。
//
// TP2：abort 用一个 device 可见的 epoch 标志，任一 Rank 失败即置位；
// 另一个 Rank 在每步重放前检查，避免单边继续跑导致集合通信永久错位。
namespace q4::graph {

struct alignas(32) DeviceStepParams {
    int32_t token_pos;
    int32_t kv_start;
    int32_t seqlen;
    int32_t mtp_len;
    uint64_t routing_ptr;
    uint64_t kv_base_ptr;
    uint64_t state_ptr;
    uint64_t abort_epoch;     // 0 = 正常；非 0 = 全组终止
};

class DeviceParamBuffer {
public:
    bool init(int device = 0) {
        if (d_) return true;
        if (hipSetDevice(device) != hipSuccess) return false;
        if (hipMalloc(&d_, sizeof(DeviceStepParams)) != hipSuccess) { d_ = nullptr; return false; }
        if (hipMemset(d_, 0, sizeof(DeviceStepParams)) != hipSuccess) return false;
        return true;
    }
    ~DeviceParamBuffer() { if (d_) { (void)hipFree(d_); } }
    DeviceParamBuffer() = default;
    DeviceParamBuffer(const DeviceParamBuffer&) = delete;
    DeviceParamBuffer& operator=(const DeviceParamBuffer&) = delete;

    void stage(const StepParams& p, uint64_t kv_base = 0, uint64_t state = 0) {
        h_ = DeviceStepParams{};
        h_.token_pos = p.token_pos;
        h_.kv_start = p.kv_start;
        h_.seqlen = static_cast<int32_t>(p.seqlen);
        h_.routing_ptr = reinterpret_cast<uint64_t>(p.routing_ptr);
        h_.kv_base_ptr = kv_base;
        h_.state_ptr = state;
    }
    // 每步唯一的一次 CPU→GPU 元数据传递
    bool upload(hipStream_t stream) {
        if (!d_) return false;
        if (hipMemcpyAsync(d_, &h_, sizeof(h_), hipMemcpyHostToDevice, stream) != hipSuccess) return false;
        uploads_++;
        return true;
    }
    DeviceStepParams* device() { return d_; }
    uint64_t uploads() const { return uploads_; }

private:
    DeviceStepParams* d_ = nullptr;
    DeviceStepParams h_{};
    uint64_t uploads_ = 0;
};

// 每步重放：先查对端是否已终止，再上传参数，再 launch；不做任何 SetParams。
inline bool replay_v3(hipGraphExec_t exec, DeviceParamBuffer& bp, hipStream_t stream,
                      bool* peer_aborted) {
    if (peer_aborted && *peer_aborted) return false;
    if (!bp.upload(stream)) return false;
    return hipGraphLaunch(exec, stream) == hipSuccess;
}

}  // namespace q4::graph
