// A06 probe: does the DCU-native matrix builtin lower to v_mmac on gfx936?
//
// Audit-only minimal kernel, not part of the product operator path. Calls the
// DTK builtin declared in BuiltinsAMDGPU.def:
//   __builtin_amdgcn_mmac_f32_16x16x8f32 : V4f V2f V2f V4f (mmop2-insts)
// The offline pipeline records whether the object carries v_mmac; no device is
// opened. If the C ABI cannot be wired without the DTK wrapper headers, the
// compiler errors are kept as evidence and the MMAC route is marked pending
// real-card validation.
#include <hip/hip_runtime.h>
#include <hip/hip_fp16.h>

typedef __attribute__((ext_vector_type(2))) float f2;
typedef __attribute__((ext_vector_type(4))) float f4;

__global__ void mmac_f32x8_probe(const f2* a, const f2* b, f4* c) {
  f4 d = (f4){0.f, 0.f, 0.f, 0.f};
  f2 av = a[threadIdx.x];
  f2 bv = b[threadIdx.x];
  d = __builtin_amdgcn_mmac_f32_16x16x8f32(av, bv, d);
  c[threadIdx.x] = d;
}
