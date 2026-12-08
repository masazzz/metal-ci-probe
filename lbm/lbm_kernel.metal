// SPDX-License-Identifier: Apache-2.0
// D3Q19 BGK + Guo forcing, fused pull-stream + collide, one thread per cell.
// Apple Metal Shading Language (MSL). Prototype for docs/design/apple-silicon-metal-lbm-2026-12-08.md.
//
// Written from the Metal Shading Language Specification and OpenRheo's own
// lbm_d3q19.hpp conventions only (clean room): velocity ordering, weights and
// opposite table are those of lbm_d3q19.hpp (kCx/kCy/kCz/kW/kOpp, ORHEO_Q=19).
//
// Storage: populations are stored SHIFTED, df_i = f_i - w_i, as in the CUDA
// LBM_FP32 path (forest_cuda_lat.hpp) and the FP16S/FP16C formats
// (fstore_fp16.hpp). Arithmetic is FP32 throughout (Metal has no FP64).
//   STORE_MODE 0: float             (4 B/pop)
//   STORE_MODE 1: half  (IEEE fp16) (2 B/pop)
//   STORE_MODE 2: short fixed point (2 B/pop), df = q * s_inv, |df| <= 32767*s_inv
// Layout: SoA, f[i * ncell + c], c = x + nx*(y + ny*z) (lbm_d3q19.hpp State).
// Flags: 0 fluid, 1 resting wall, 2 moving wall (velocity lid_u). Walls use
// half-way bounce-back with the moving-wall momentum term 6 w_i rho_w (c_i.u_w),
// rho_w = 1. Domain edges are periodic (walls are made with flag layers).
//
// The host compiles this file at run time (MTLDevice newLibraryWithSource) with
// STORE_MODE as a preprocessor macro, so no offline `metal` compiler is needed
// (the Command Line Tools ship the Metal framework headers but not `metal`).

#include <metal_stdlib>
using namespace metal;

#ifndef STORE_MODE
#define STORE_MODE 0
#endif

constant int CX[19] = {0, 1, -1, 0, 0, 0, 0, 1, -1, 1, -1, 1, -1, 1, -1, 0, 0, 0, 0};
constant int CY[19] = {0, 0, 0, 1, -1, 0, 0, 1, -1, -1, 1, 0, 0, 0, 0, 1, -1, 1, -1};
constant int CZ[19] = {0, 0, 0, 0, 0, 1, -1, 0, 0, 0, 0, 1, -1, -1, 1, 1, -1, -1, 1};
constant int OPP[19] = {0, 2, 1, 4, 3, 6, 5, 8, 7, 10, 9, 12, 11, 14, 13, 16, 15, 18, 17};
constant float W[19] = {1.0f / 3.0f,  1.0f / 18.0f, 1.0f / 18.0f, 1.0f / 18.0f, 1.0f / 18.0f,
                        1.0f / 18.0f, 1.0f / 18.0f, 1.0f / 36.0f, 1.0f / 36.0f, 1.0f / 36.0f,
                        1.0f / 36.0f, 1.0f / 36.0f, 1.0f / 36.0f, 1.0f / 36.0f, 1.0f / 36.0f,
                        1.0f / 36.0f, 1.0f / 36.0f, 1.0f / 36.0f, 1.0f / 36.0f};

struct Params {
  uint nx, ny, nz, ncell;
  uint c0, c1;  // cell range [c0, c1) updated by this dispatch (CPU+GPU split)
  float omega;
  float fx, fy, fz;
  float lux, luy, luz;
  float s_scale, s_inv;  // STORE_MODE 2 quantisation
};

#if STORE_MODE == 0
typedef float st_t;
static inline float ld(st_t v, constant Params& p) { return v; }
static inline st_t sv(float x, constant Params& p) { return x; }
#elif STORE_MODE == 1
typedef half st_t;
static inline float ld(st_t v, constant Params& p) { return float(v); }
static inline st_t sv(float x, constant Params& p) { return half(x); }
#else
typedef short st_t;
static inline float ld(st_t v, constant Params& p) { return float(v) * p.s_inv; }
static inline st_t sv(float x, constant Params& p) {
  return short(clamp(rint(x * p.s_scale), -32767.0f, 32767.0f));
}
#endif

kernel void lbm_step(device const st_t* src [[buffer(0)]], device st_t* dst [[buffer(1)]],
                     device const uchar* flag [[buffer(2)]], constant Params& p [[buffer(3)]],
                     uint gid [[thread_position_in_grid]]) {
  const uint c = p.c0 + gid;
  if (c >= p.c1) return;
  if (flag[c] != 0) return;
  const uint n = p.ncell;
  const int x = int(c % p.nx);
  const uint t = c / p.nx;
  const int y = int(t % p.ny);
  const int z = int(t / p.ny);
  const int nx = int(p.nx), ny = int(p.ny), nz = int(p.nz);

  float df[19];
  for (int i = 0; i < 19; ++i) {
    int sx = x - CX[i], sy = y - CY[i], sz = z - CZ[i];
    sx += (sx < 0) ? nx : 0; sx -= (sx >= nx) ? nx : 0;
    sy += (sy < 0) ? ny : 0; sy -= (sy >= ny) ? ny : 0;
    sz += (sz < 0) ? nz : 0; sz -= (sz >= nz) ? nz : 0;
    const uint s = uint(sx) + p.nx * (uint(sy) + p.ny * uint(sz));
    const uchar fs = flag[s];
    if (fs == 0) {
      df[i] = ld(src[uint(i) * n + s], p);
    } else {
      float v = ld(src[uint(OPP[i]) * n + c], p);
      if (fs == 2) v += 6.0f * W[i] * (float(CX[i]) * p.lux + float(CY[i]) * p.luy + float(CZ[i]) * p.luz);
      df[i] = v;
    }
  }

  float rp = 0.0f, jx = 0.0f, jy = 0.0f, jz = 0.0f;
  for (int i = 0; i < 19; ++i) {
    rp += df[i];
    jx += float(CX[i]) * df[i];
    jy += float(CY[i]) * df[i];
    jz += float(CZ[i]) * df[i];
  }
  const float rho = 1.0f + rp;
  const float inv = 1.0f / rho;
  const float ux = (jx + 0.5f * p.fx) * inv, uy = (jy + 0.5f * p.fy) * inv, uz = (jz + 0.5f * p.fz) * inv;
  const float usq = 1.5f * (ux * ux + uy * uy + uz * uz);
  const float om = p.omega, gf = 1.0f - 0.5f * om;

  for (int i = 0; i < 19; ++i) {
    const float cx = float(CX[i]), cy = float(CY[i]), cz = float(CZ[i]);
    const float cu = 3.0f * (cx * ux + cy * uy + cz * uz);
    const float feq = W[i] * (rp + rho * (cu + 0.5f * cu * cu - usq));  // f_eq - w_i
    const float cf = cx * p.fx + cy * p.fy + cz * p.fz;
    const float uf = ux * p.fx + uy * p.fy + uz * p.fz;
    const float fi = gf * W[i] * (3.0f * (cf - uf) + 3.0f * cu * cf);  // Guo
    dst[uint(i) * n + c] = sv(df[i] + om * (feq - df[i]) + fi, p);
  }
}

// Plain copy for the achievable-bandwidth roofline.
kernel void copy4(device const float4* a [[buffer(0)]], device float4* b [[buffer(1)]],
                  uint gid [[thread_position_in_grid]]) {
  b[gid] = a[gid];
}
