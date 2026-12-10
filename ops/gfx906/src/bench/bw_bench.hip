// gfx906 microbenchmark: HBM copy/read/write, PCIe H2D/D2H, kernel launch overhead
// Build: hipcc --offload-arch=gfx906 -O3 -std=c++17
#include <hip/hip_runtime.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cstdint>
#include <vector>
#include <algorithm>
#include <string>

#define CK(x) do { hipError_t _e=(x); if(_e!=hipSuccess){ \
  printf("{\"error\":\"%s\",\"line\":%d,\"msg\":\"%s\"}\n", #x, __LINE__, hipGetErrorString(_e)); \
  exit(1);} } while(0)

// ---------------- kernels ----------------
__global__ void k_copy(const float4* __restrict__ a, float4* __restrict__ b, size_t n4) {
  size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x;
  size_t stride = (size_t)gridDim.x * blockDim.x;
  for (; i < n4; i += stride) b[i] = a[i];
}

__global__ void k_read(const float4* __restrict__ a, float* out, size_t n4) {
  float4 acc = make_float4(0.f, 0.f, 0.f, 0.f);
  size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x;
  size_t stride = (size_t)gridDim.x * blockDim.x;
  for (; i < n4; i += stride) {
    float4 v = a[i];
    acc.x += v.x; acc.y += v.y; acc.z += v.z; acc.w += v.w;
  }
  float s = acc.x + acc.y + acc.z + acc.w;
  if (s == 1.2345678e30f) out[0] = s;   // never true, prevents DCE
}

__global__ void k_write(float4* __restrict__ b, size_t n4, float val) {
  float4 v = make_float4(val, val, val, val);
  size_t i = blockIdx.x * (size_t)blockDim.x + threadIdx.x;
  size_t stride = (size_t)gridDim.x * blockDim.x;
  for (; i < n4; i += stride) b[i] = v;
}

__global__ void k_empty() {}

// ---------------- helpers ----------------
static double median(std::vector<double>& v) {
  if (v.empty()) return 0.0;
  std::sort(v.begin(), v.end());
  return v[v.size() / 2];
}

struct Res { std::string name; double gbps; double ms; };

int main(int argc, char** argv) {
  int dev = 0;
  size_t gib = 2;                 // buffer size per array
  if (argc > 1) dev = atoi(argv[1]);
  if (argc > 2) gib = (size_t)atoi(argv[2]);

  CK(hipSetDevice(dev));
  hipDeviceProp_t prop;
  CK(hipGetDeviceProperties(&prop, dev));

  char gcn[64] = {0};
  CK(hipDeviceGetName(gcn, sizeof(gcn), dev));

  printf("{\"device\":%d,\"name\":\"%s\",\"gcnArch\":\"%s\",\"totalMemGiB\":%.2f,"
         "\"clockRateKHz\":%d,\"memClockKHz\":%d,\"busWidth\":%d,\"L2MiB\":%.2f,"
         "\"cuCount\":%d,\"warpSize\":%d,\"hbmGiB\":%zu}\n",
         dev, prop.name, prop.gcnArchName, prop.totalGlobalMem / 1073741824.0,
         prop.clockRate, prop.memoryClockRate, prop.memoryBusWidth,
         prop.l2CacheSize / 1048576.0, prop.multiProcessorCount, prop.warpSize, gib);

  size_t bytes = gib * 1024ull * 1024ull * 1024ull;
  size_t n4 = bytes / sizeof(float4);

  float *dA = nullptr, *dB = nullptr, *dOut = nullptr;
  CK(hipMalloc(&dA, bytes));
  CK(hipMalloc(&dB, bytes));
  CK(hipMalloc(&dOut, 4096));

  int block = 256;
  int grid = prop.multiProcessorCount * 32;   // 32 blocks/CU for BW saturation

  hipEvent_t e0, e1;
  CK(hipEventCreate(&e0)); CK(hipEventCreate(&e1));

  std::vector<double> samples;

  // ---- copy ----
  for (int i = 0; i < 3; i++) k_copy<<<grid, block>>>(reinterpret_cast<const float4*>(dA), reinterpret_cast<float4*>(dB), n4);
  CK(hipDeviceSynchronize());
  samples.clear();
  for (int r = 0; r < 8; r++) {
    CK(hipEventRecord(e0));
    for (int i = 0; i < 5; i++) k_copy<<<grid, block>>>(reinterpret_cast<const float4*>(dA), reinterpret_cast<float4*>(dB), n4);
    CK(hipEventRecord(e1)); CK(hipEventSynchronize(e1));
    float ms = 0; CK(hipEventElapsedTime(&ms, e0, e1));
    samples.push_back(ms / 5.0);
  }
  {
    double ms = median(samples);
    printf("{\"bench\":\"hbm_copy\",\"ms\":%.4f,\"gbps\":%.2f,\"trafficGiB\":%.2f}\n",
           ms, (2.0 * bytes) / (ms * 1e6), 2.0 * gib);
  }

  // ---- read ----
  CK(hipMemset(dA, 0, bytes));
  for (int i = 0; i < 3; i++) k_read<<<grid, block>>>(reinterpret_cast<const float4*>(dA), dOut, n4);
  CK(hipDeviceSynchronize());
  samples.clear();
  for (int r = 0; r < 8; r++) {
    CK(hipEventRecord(e0));
    for (int i = 0; i < 5; i++) k_read<<<grid, block>>>(reinterpret_cast<const float4*>(dA), dOut, n4);
    CK(hipEventRecord(e1)); CK(hipEventSynchronize(e1));
    float ms = 0; CK(hipEventElapsedTime(&ms, e0, e1));
    samples.push_back(ms / 5.0);
  }
  {
    double ms = median(samples);
    printf("{\"bench\":\"hbm_read\",\"ms\":%.4f,\"gbps\":%.2f,\"trafficGiB\":%.2f}\n",
           ms, (double)bytes / (ms * 1e6), (double)gib);
  }

  // ---- write ----
  samples.clear();
  for (int r = 0; r < 8; r++) {
    CK(hipEventRecord(e0));
    for (int i = 0; i < 5; i++) k_write<<<grid, block>>>(reinterpret_cast<float4*>(dB), n4, 1.0f);
    CK(hipEventRecord(e1)); CK(hipEventSynchronize(e1));
    float ms = 0; CK(hipEventElapsedTime(&ms, e0, e1));
    samples.push_back(ms / 5.0);
  }
  {
    double ms = median(samples);
    printf("{\"bench\":\"hbm_write\",\"ms\":%.4f,\"gbps\":%.2f,\"trafficGiB\":%.2f}\n",
           ms, (double)bytes / (ms * 1e6), (double)gib);
  }

  // ---- D2D memcpy (hipMemcpyAsync same device) ----
  samples.clear();
  for (int r = 0; r < 8; r++) {
    CK(hipEventRecord(e0));
    CK(hipMemcpyAsync(dB, dA, bytes, hipMemcpyDeviceToDevice, 0));
    CK(hipEventRecord(e1)); CK(hipEventSynchronize(e1));
    float ms = 0; CK(hipEventElapsedTime(&ms, e0, e1));
    samples.push_back(ms);
  }
  {
    double ms = median(samples);
    printf("{\"bench\":\"d2d_memcpy\",\"ms\":%.4f,\"gbps\":%.2f,\"trafficGiB\":%.2f}\n",
           ms, (2.0 * bytes) / (ms * 1e6), 2.0 * gib);
  }

  // ---- PCIe H2D / D2H, pinned vs pageable, size sweep ----
  const size_t sizes[] = {1u<<20, 4u<<20, 16u<<20, 64u<<20, 256u<<20, 1024u<<20};
  void* hPage = nullptr;
  void* hPin = nullptr;
  CK(hipHostMalloc(&hPin, 1024u<<20, hipHostMallocDefault));
  hPage = malloc(1024u<<20);
  memset(hPin, 1, 1024u<<20);
  memset(hPage, 2, 1024u<<20);

  for (int mode = 0; mode < 2; mode++) {
    void* h = mode == 0 ? hPin : hPage;
    const char* tag = mode == 0 ? "pinned" : "pageable";
    for (size_t si = 0; si < sizeof(sizes)/sizeof(sizes[0]); si++) {
      size_t sz = sizes[si];
      // warmup
      CK(hipMemcpy(dB, h, sz, hipMemcpyHostToDevice));
      CK(hipDeviceSynchronize());
      samples.clear();
      double lat_us_sum = 0; int lat_n = 0;
      for (int r = 0; r < 9; r++) {
        CK(hipEventRecord(e0));
        CK(hipMemcpyAsync(dB, h, sz, hipMemcpyHostToDevice, 0));
        CK(hipEventRecord(e1)); CK(hipEventSynchronize(e1));
        float ms = 0; CK(hipEventElapsedTime(&ms, e0, e1));
        samples.push_back(ms);
      }
      {
        double ms = median(samples);
        printf("{\"bench\":\"h2d\",\"mode\":\"%s\",\"sizeMiB\":%.0f,\"ms\":%.4f,\"gbps\":%.2f,\"us\":%.1f}\n",
               tag, sz / 1048576.0, ms, sz / (ms * 1e6), ms * 1000.0);
      }
      samples.clear();
      for (int r = 0; r < 9; r++) {
        CK(hipEventRecord(e0));
        CK(hipMemcpyAsync(h, dB, sz, hipMemcpyDeviceToHost, 0));
        CK(hipEventRecord(e1)); CK(hipEventSynchronize(e1));
        float ms = 0; CK(hipEventElapsedTime(&ms, e0, e1));
        samples.push_back(ms);
      }
      {
        double ms = median(samples);
        printf("{\"bench\":\"d2h\",\"mode\":\"%s\",\"sizeMiB\":%.0f,\"ms\":%.4f,\"gbps\":%.2f,\"us\":%.1f}\n",
               tag, sz / 1048576.0, ms, sz / (ms * 1e6), ms * 1000.0);
      }
    }
  }

  // ---- launch overhead: back-to-back empty kernels ----
  const int N = 20000;
  for (int i = 0; i < 100; i++) k_empty<<<1, 64>>>();
  CK(hipDeviceSynchronize());
  samples.clear();
  for (int r = 0; r < 7; r++) {
    CK(hipEventRecord(e0));
    for (int i = 0; i < N; i++) k_empty<<<1, 64>>>();
    CK(hipEventRecord(e1)); CK(hipEventSynchronize(e1));
    float ms = 0; CK(hipEventElapsedTime(&ms, e0, e1));
    samples.push_back(ms);
  }
  {
    double ms = median(samples);
    printf("{\"bench\":\"launch_empty\",\"n\":%d,\"totalMs\":%.3f,\"usPerLaunch\":%.3f}\n",
           N, ms, ms * 1000.0 / N);
  }

  // ---- launch overhead: 256 blocks x 256 threads ----
  {
    samples.clear();
    const int M = 2000;
    for (int r = 0; r < 5; r++) {
      CK(hipEventRecord(e0));
      for (int i = 0; i < M; i++) k_empty<<<256, 256>>>();
      CK(hipEventRecord(e1)); CK(hipEventSynchronize(e1));
      float ms = 0; CK(hipEventElapsedTime(&ms, e0, e1));
      samples.push_back(ms);
    }
    double ms = median(samples);
    printf("{\"bench\":\"launch_256blk\",\"n\":2000,\"totalMs\":%.3f,\"usPerLaunch\":%.3f}\n",
           ms, ms * 1000.0 / 2000);
  }

  CK(hipHostFree(hPin));
  free(hPage);
  CK(hipFree(dA)); CK(hipFree(dB)); CK(hipFree(dOut));
  CK(hipEventDestroy(e0)); CK(hipEventDestroy(e1));
  printf("{\"status\":\"done\"}\n");
  return 0;
}
