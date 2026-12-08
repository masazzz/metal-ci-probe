// SPDX-License-Identifier: Apache-2.0
// Apple Silicon (Metal) D3Q19 LBM prototype: GPU MLUPS, CPU comparison,
// accuracy checks, CPU+GPU concurrency on unified memory.
// See docs/design/apple-silicon-metal-lbm-2026-12-08.md.
//
// Build (Command Line Tools are enough; no Xcode, no `metal` compiler):
//   clang++ -std=c++20 -O3 -fobjc-arc -mcpu=apple-m1 metal_lbm_proto.mm \
//       -framework Metal -framework Foundation -o metal_lbm_proto
// The MSL kernel (lbm_kernel.metal) is compiled at run time; its path is taken
// from ORHEO_METAL_SRC or, by default, from next to this source file.
//
// Subcommands:  info | bw | perf N steps | tgv | pois | cavity N steps | concur N secs | split N steps
//
// All populations live in MTLStorageModeShared buffers: the CPU kernels work on
// the same memory (contents pointer) as the GPU, so nothing is ever copied.
// Clean room: Apple Metal documentation + OpenRheo's own lbm_d3q19.hpp only.

#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include <atomic>
#include <barrier>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <functional>
#include <string>
#include <thread>
#include <vector>

namespace {

using clk = std::chrono::steady_clock;
double now() { return std::chrono::duration<double>(clk::now().time_since_epoch()).count(); }

constexpr int Q = 19;
constexpr int CX[Q] = {0, 1, -1, 0, 0, 0, 0, 1, -1, 1, -1, 1, -1, 1, -1, 0, 0, 0, 0};
constexpr int CY[Q] = {0, 0, 0, 1, -1, 0, 0, 1, -1, -1, 1, 0, 0, 0, 0, 1, -1, 1, -1};
constexpr int CZ[Q] = {0, 0, 0, 0, 0, 1, -1, 0, 0, 0, 0, 1, -1, -1, 1, 1, -1, -1, 1};
constexpr int OPP[Q] = {0, 2, 1, 4, 3, 6, 5, 8, 7, 10, 9, 12, 11, 14, 13, 16, 15, 18, 17};
constexpr double WD[Q] = {1.0 / 3,  1.0 / 18, 1.0 / 18, 1.0 / 18, 1.0 / 18, 1.0 / 18, 1.0 / 18,
                          1.0 / 36, 1.0 / 36, 1.0 / 36, 1.0 / 36, 1.0 / 36, 1.0 / 36, 1.0 / 36,
                          1.0 / 36, 1.0 / 36, 1.0 / 36, 1.0 / 36, 1.0 / 36};

// Must match struct Params in lbm_kernel.metal.
struct Params {
  uint32_t nx, ny, nz, ncell;
  uint32_t c0, c1;
  float omega;
  float fx, fy, fz;
  float lux, luy, luz;
  float s_scale, s_inv;
};

enum class Be { GPU_F32, GPU_F16, GPU_I16, CPU_F32, CPU_F64 };
const char* be_name(Be b) {
  switch (b) {
    case Be::GPU_F32: return "GPU fp32";
    case Be::GPU_F16: return "GPU fp16 (half, shifted)";
    case Be::GPU_I16: return "GPU i16 fixed (shifted)";
    case Be::CPU_F32: return "CPU fp32";
    case Be::CPU_F64: return "CPU fp64";
  }
  return "?";
}
size_t be_bytes(Be b) {
  switch (b) {
    case Be::GPU_F32: case Be::CPU_F32: return 4;
    case Be::CPU_F64: return 8;
    default: return 2;
  }
}
bool be_gpu(Be b) { return b == Be::GPU_F32 || b == Be::GPU_F16 || b == Be::GPU_I16; }
int be_mode(Be b) { return b == Be::GPU_F16 ? 1 : (b == Be::GPU_I16 ? 2 : 0); }

// ---------------------------------------------------------------- thread pool
// Persistent workers; run(job) hands out work and returns when all are done.
struct Pool {
  int n;
  std::vector<std::thread> th;
  std::function<void(int)> job;
  std::barrier<> start, done;
  bool quit = false;
  explicit Pool(int nt) : n(nt), start(nt + 1), done(nt + 1) {
    for (int k = 0; k < n; ++k)
      th.emplace_back([this, k] {
        for (;;) {
          start.arrive_and_wait();
          if (quit) return;
          job(k);
          done.arrive_and_wait();
        }
      });
  }
  void run(std::function<void(int)> j) {
    job = std::move(j);
    start.arrive_and_wait();
    done.arrive_and_wait();
  }
  ~Pool() {
    quit = true;
    start.arrive_and_wait();
    for (auto& t : th) t.join();
  }
};
int g_threads = 8;
Pool& pool() {
  static Pool p(g_threads);
  return p;
}

// ------------------------------------------------------------------ CPU kernel
// Same math as lbm_step in lbm_kernel.metal, arithmetic in R, storage in R.
template <class R>
inline void cpu_cell(const R* __restrict src, R* __restrict dst, const uint8_t* flag, const Params& p,
                     int x, int y, int z) {
  const size_t n = p.ncell;
  const int nx = p.nx, ny = p.ny, nz = p.nz;
  const size_t c = size_t(x) + size_t(nx) * (size_t(y) + size_t(ny) * size_t(z));
  if (flag[c]) return;
  R df[Q];
  for (int i = 0; i < Q; ++i) {
    int sx = x - CX[i], sy = y - CY[i], sz = z - CZ[i];
    sx += (sx < 0) ? nx : 0; sx -= (sx >= nx) ? nx : 0;
    sy += (sy < 0) ? ny : 0; sy -= (sy >= ny) ? ny : 0;
    sz += (sz < 0) ? nz : 0; sz -= (sz >= nz) ? nz : 0;
    const size_t s = size_t(sx) + size_t(nx) * (size_t(sy) + size_t(ny) * size_t(sz));
    const uint8_t fs = flag[s];
    if (!fs) {
      df[i] = src[size_t(i) * n + s];
    } else {
      R v = src[size_t(OPP[i]) * n + c];
      if (fs == 2) v += R(6) * R(WD[i]) * (R(CX[i]) * R(p.lux) + R(CY[i]) * R(p.luy) + R(CZ[i]) * R(p.luz));
      df[i] = v;
    }
  }
  R rp = 0, jx = 0, jy = 0, jz = 0;
  for (int i = 0; i < Q; ++i) {
    rp += df[i];
    jx += R(CX[i]) * df[i];
    jy += R(CY[i]) * df[i];
    jz += R(CZ[i]) * df[i];
  }
  const R fx = p.fx, fy = p.fy, fz = p.fz;
  const R rho = R(1) + rp, inv = R(1) / rho;
  const R ux = (jx + R(0.5) * fx) * inv, uy = (jy + R(0.5) * fy) * inv, uz = (jz + R(0.5) * fz) * inv;
  const R usq = R(1.5) * (ux * ux + uy * uy + uz * uz);
  const R om = p.omega, gf = R(1) - R(0.5) * om;
  for (int i = 0; i < Q; ++i) {
    const R cx = CX[i], cy = CY[i], cz = CZ[i], w = R(WD[i]);
    const R cu = R(3) * (cx * ux + cy * uy + cz * uz);
    const R feq = w * (rp + rho * (cu + R(0.5) * cu * cu - usq));
    const R cf = cx * fx + cy * fy + cz * fz;
    const R uf = ux * fx + uy * fy + uz * fz;
    const R fi = gf * w * (R(3) * (cf - uf) + R(3) * cu * cf);
    dst[size_t(i) * n + c] = df[i] + om * (feq - df[i]) + fi;
  }
}

// Vectorisable path for interior x of a row whose 3x3 neighbour rows are all
// fluid: blocks of B cells along x, every loop over the block is contiguous.
template <class R>
inline void cpu_row_fast(const R* __restrict src, R* __restrict dst, const Params& p, int y, int z) {
  constexpr int B = 16;
  const size_t n = p.ncell;
  const int nx = p.nx, ny = p.ny, nz = p.nz;
  const R* srow[Q];
  for (int i = 0; i < Q; ++i) {
    int sy = y - CY[i], sz = z - CZ[i];
    sy += (sy < 0) ? ny : 0; sy -= (sy >= ny) ? ny : 0;
    sz += (sz < 0) ? nz : 0; sz -= (sz >= nz) ? nz : 0;
    srow[i] = src + size_t(i) * n + size_t(nx) * (size_t(sy) + size_t(ny) * sz) - CX[i];
  }
  const size_t row = size_t(nx) * (size_t(y) + size_t(ny) * z);
  const R fx = p.fx, fy = p.fy, fz = p.fz, om = p.omega, gf = R(1) - R(0.5) * om;
  for (int x0 = 1; x0 + B <= nx - 1; x0 += B) {
    R d[Q][B], rp[B], jx[B], jy[B], jz[B], rho[B], ux[B], uy[B], uz[B], usq[B];
    for (int i = 0; i < Q; ++i)
      for (int k = 0; k < B; ++k) d[i][k] = srow[i][x0 + k];
    for (int k = 0; k < B; ++k) rp[k] = jx[k] = jy[k] = jz[k] = 0;
    for (int i = 0; i < Q; ++i)
      for (int k = 0; k < B; ++k) {
        rp[k] += d[i][k]; jx[k] += R(CX[i]) * d[i][k]; jy[k] += R(CY[i]) * d[i][k]; jz[k] += R(CZ[i]) * d[i][k];
      }
    for (int k = 0; k < B; ++k) {
      rho[k] = R(1) + rp[k];
      const R inv = R(1) / rho[k];
      ux[k] = (jx[k] + R(0.5) * fx) * inv; uy[k] = (jy[k] + R(0.5) * fy) * inv; uz[k] = (jz[k] + R(0.5) * fz) * inv;
      usq[k] = R(1.5) * (ux[k] * ux[k] + uy[k] * uy[k] + uz[k] * uz[k]);
    }
    for (int i = 0; i < Q; ++i) {
      const R cx = CX[i], cy = CY[i], cz = CZ[i], w = R(WD[i]);
      R* __restrict o = dst + size_t(i) * n + row + x0;
      for (int k = 0; k < B; ++k) {
        const R cu = R(3) * (cx * ux[k] + cy * uy[k] + cz * uz[k]);
        const R feq = w * (rp[k] + rho[k] * (cu + R(0.5) * cu * cu - usq[k]));
        const R cf = cx * fx + cy * fy + cz * fz;
        const R uf = ux[k] * fx + uy[k] * fy + uz[k] * fz;
        const R fi = gf * w * (R(3) * (cf - uf) + R(3) * cu * cf);
        o[k] = d[i][k] + om * (feq - d[i][k]) + fi;
      }
    }
  }
}
inline bool rows_all_fluid(const uint8_t* flag, const Params& p, int y, int z) {
  const int nx = p.nx, ny = p.ny, nz = p.nz;
  for (int dz = -1; dz <= 1; ++dz)
    for (int dy = -1; dy <= 1; ++dy) {
      const int yy = (y + dy + ny) % ny, zz = (z + dz + nz) % nz;
      const uint8_t* r = flag + size_t(nx) * (size_t(yy) + size_t(ny) * zz);
      for (int x = 0; x < nx; ++x) if (r[x]) return false;
    }
  return true;
}
bool g_fast = true;

// Update z-planes [z0, z1) with the pool; rows (y,z) handed out dynamically so
// the 4 efficiency cores do not hold up the 4 performance cores.
template <class R>
void cpu_step(const R* src, R* dst, const uint8_t* flag, const Params& p, int z0, int z1) {
  if (z1 <= z0) return;
  std::atomic<int> next{0};
  const int nrows = (z1 - z0) * int(p.ny), chunk = 4;
  pool().run([&](int) {
    for (;;) {
      const int r0 = next.fetch_add(chunk);
      if (r0 >= nrows) break;
      const int r1 = std::min(nrows, r0 + chunk);
      for (int r = r0; r < r1; ++r) {
        const int z = z0 + r / int(p.ny), y = r % int(p.ny);
        if (g_fast && p.nx >= 18 && rows_all_fluid(flag, p, y, z)) {
          constexpr int B = 16;
          const int xe = 1 + ((int(p.nx) - 2) / B) * B;  // fast path covers [1, xe)
          cpu_row_fast<R>(src, dst, p, y, z);
          cpu_cell<R>(src, dst, flag, p, 0, y, z);
          for (int x = xe; x < int(p.nx); ++x) cpu_cell<R>(src, dst, flag, p, x, y, z);
        } else {
          for (int x = 0; x < int(p.nx); ++x) cpu_cell<R>(src, dst, flag, p, x, y, z);
        }
      }
    }
  });
}

// ------------------------------------------------------------------ Metal side
struct Gpu {
  id<MTLDevice> dev;
  id<MTLCommandQueue> q;
  id<MTLComputePipelineState> pso[3];
  id<MTLComputePipelineState> copy;
  NSUInteger tg = 256;
};
Gpu& gpu() {
  static Gpu* g = [] {
    auto* G = new Gpu;
    G->dev = MTLCreateSystemDefaultDevice();
    // A command-line tool that does not link CoreGraphics can get nil here
    // (seen on macOS 14.5 from a non-GUI parent); the device list still works.
    if (!G->dev) {
      NSArray<id<MTLDevice>>* all = MTLCopyAllDevices();
      if (all.count > 0) G->dev = all[0];
    }
    if (!G->dev) { std::fprintf(stderr, "no Metal device\n"); std::exit(1); }
    G->q = [G->dev newCommandQueue];
    std::string path;
    if (const char* e = std::getenv("ORHEO_METAL_SRC")) path = e;
    else {
      std::string f = __FILE__;
      path = f.substr(0, f.find_last_of('/') + 1) + "lbm_kernel.metal";
    }
    NSError* err = nil;
    NSString* srcs = [NSString stringWithContentsOfFile:[NSString stringWithUTF8String:path.c_str()]
                                               encoding:NSUTF8StringEncoding error:&err];
    if (!srcs) { std::fprintf(stderr, "cannot read %s\n", path.c_str()); std::exit(1); }
    for (int m = 0; m < 3; ++m) {
      MTLCompileOptions* o = [MTLCompileOptions new];
      o.preprocessorMacros = @{@"STORE_MODE" : @(m)};
      // Keep FP32 arithmetic IEEE-like (no fast-math reassociation): the
      // accuracy checks compare against the CPU kernel.
      o.fastMathEnabled = NO;  // (macOS 15 SDK: mathMode = MTLMathModeSafe)
      double t0 = now();
      id<MTLLibrary> lib = [G->dev newLibraryWithSource:srcs options:o error:&err];
      if (!lib) { std::fprintf(stderr, "MSL compile: %s\n", err.localizedDescription.UTF8String); std::exit(1); }
      G->pso[m] = [G->dev newComputePipelineStateWithFunction:[lib newFunctionWithName:@"lbm_step"] error:&err];
      if (m == 0) G->copy = [G->dev newComputePipelineStateWithFunction:[lib newFunctionWithName:@"copy4"] error:&err];
      if (std::getenv("ORHEO_VERBOSE")) std::printf("  [MSL mode %d compiled in %.0f ms]\n", m, 1e3 * (now() - t0));
    }
    if (const char* e = std::getenv("ORHEO_TG")) G->tg = std::atoi(e);
    G->tg = std::min<NSUInteger>(G->tg, G->pso[0].maxTotalThreadsPerThreadgroup);
    return G;
  }();
  return *g;
}
id<MTLBuffer> shared_buf(size_t bytes) {
  id<MTLBuffer> b = [gpu().dev newBufferWithLength:bytes options:MTLResourceStorageModeShared];
  if (!b) { std::fprintf(stderr, "alloc %zu failed\n", bytes); std::exit(1); }
  return b;
}

// --------------------------------------------------------------- simulation
struct Sim {
  Be be;
  Params p{};
  id<MTLBuffer> A, B, F;  // populations (ping-pong) and flags, all shared memory
  double range = 0.05;    // i16 fixed-point range |df| <= range

  Sim(Be b, int nx, int ny, int nz, double tau) : be(b) {
    p.nx = nx; p.ny = ny; p.nz = nz; p.ncell = uint32_t(size_t(nx) * ny * nz);
    p.c0 = 0; p.c1 = p.ncell;
    p.omega = float(1.0 / tau);
    if (const char* e = std::getenv("ORHEO_I16_RANGE")) range = std::atof(e);
    p.s_scale = float(32767.0 / range); p.s_inv = float(range / 32767.0);
    const size_t bytes = size_t(Q) * p.ncell * be_bytes(be);
    A = shared_buf(bytes); B = shared_buf(bytes); F = shared_buf(p.ncell);
    std::memset(F.contents, 0, p.ncell);
  }
  uint8_t* flag() { return (uint8_t*)F.contents; }
  size_t idx(int x, int y, int z) const { return size_t(x) + size_t(p.nx) * (size_t(y) + size_t(p.ny) * z); }

  void put(void* buf, size_t k, double df) {
    switch (be) {
      case Be::CPU_F64: ((double*)buf)[k] = df; break;
      case Be::GPU_F32: case Be::CPU_F32: ((float*)buf)[k] = float(df); break;
      case Be::GPU_F16: ((__fp16*)buf)[k] = __fp16(float(df)); break;
      case Be::GPU_I16: {
        double v = std::nearbyint(df * 32767.0 / range);
        v = std::fmax(-32767.0, std::fmin(32767.0, v));
        ((int16_t*)buf)[k] = int16_t(v);
      } break;
    }
  }
  double get(const void* buf, size_t k) const {
    switch (be) {
      case Be::CPU_F64: return ((const double*)buf)[k];
      case Be::GPU_F32: case Be::CPU_F32: return ((const float*)buf)[k];
      case Be::GPU_F16: return float(((const __fp16*)buf)[k]);
      case Be::GPU_I16: return ((const int16_t*)buf)[k] * (range / 32767.0);
    }
    return 0;
  }
  // f = f_eq(rho, u), stored shifted.
  void init(const std::function<void(int, int, int, double&, double*)>& fn) {
    for (int z = 0; z < int(p.nz); ++z)
      for (int y = 0; y < int(p.ny); ++y)
        for (int x = 0; x < int(p.nx); ++x) {
          double rho = 1, u[3] = {0, 0, 0};
          fn(x, y, z, rho, u);
          const size_t c = idx(x, y, z);
          const double usq = 1.5 * (u[0] * u[0] + u[1] * u[1] + u[2] * u[2]);
          for (int i = 0; i < Q; ++i) {
            const double cu = 3 * (CX[i] * u[0] + CY[i] * u[1] + CZ[i] * u[2]);
            const double feq = WD[i] * rho * (1 + cu + 0.5 * cu * cu - usq);
            put(A.contents, size_t(i) * p.ncell + c, feq - WD[i]);
            put(B.contents, size_t(i) * p.ncell + c, feq - WD[i]);
          }
        }
  }
  void macro(size_t c, double& rho, double u[3]) const {
    double rp = 0, j[3] = {0, 0, 0};
    for (int i = 0; i < Q; ++i) {
      const double d = get(A.contents, size_t(i) * p.ncell + c);
      rp += d; j[0] += CX[i] * d; j[1] += CY[i] * d; j[2] += CZ[i] * d;
    }
    rho = 1 + rp;
    u[0] = (j[0] + 0.5 * p.fx) / rho; u[1] = (j[1] + 0.5 * p.fy) / rho; u[2] = (j[2] + 0.5 * p.fz) / rho;
  }

  // Encode `steps` GPU steps over cells [c0,c1) into one command buffer.
  id<MTLCommandBuffer> gpu_encode(int steps, uint32_t c0, uint32_t c1) {
    Gpu& g = gpu();
    id<MTLCommandBuffer> cb = [g.q commandBuffer];
    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    [enc setComputePipelineState:g.pso[be_mode(be)]];
    [enc setBuffer:F offset:0 atIndex:2];
    Params pp = p; pp.c0 = c0; pp.c1 = c1;
    id<MTLBuffer> a = A, b = B;
    for (int s = 0; s < steps; ++s) {
      [enc setBuffer:a offset:0 atIndex:0];
      [enc setBuffer:b offset:0 atIndex:1];
      [enc setBytes:&pp length:sizeof(pp) atIndex:3];
      [enc dispatchThreads:MTLSizeMake(c1 - c0, 1, 1) threadsPerThreadgroup:MTLSizeMake(g.tg, 1, 1)];
      std::swap(a, b);
    }
    [enc endEncoding];
    return cb;
  }
  void cpu_slab(int z0, int z1) {
    if (be == Be::CPU_F64) cpu_step<double>((const double*)A.contents, (double*)B.contents, flag(), p, z0, z1);
    else cpu_step<float>((const float*)A.contents, (float*)B.contents, flag(), p, z0, z1);
  }
  // Advance n steps; returns GPU-reported kernel seconds (0 for CPU).
  double step(int n, int per_cb = 50) {
    if (!be_gpu(be)) {
      for (int s = 0; s < n; ++s) { cpu_slab(0, p.nz); std::swap(A, B); }
      return 0;
    }
    double gsec = 0;
    for (int done = 0; done < n;) {
      const int k = std::min(per_cb, n - done);
      id<MTLCommandBuffer> cb = gpu_encode(k, 0, p.ncell);
      [cb commit];
      [cb waitUntilCompleted];
      if (cb.status != MTLCommandBufferStatusCompleted) { std::fprintf(stderr, "GPU error\n"); std::exit(1); }
      gsec += cb.GPUEndTime - cb.GPUStartTime;
      if (k % 2) std::swap(A, B);
      done += k;
    }
    return gsec;
  }
};

// ------------------------------------------------------------------ commands
void cmd_info() {
  Gpu& g = gpu();
  std::printf("device              : %s\n", g.dev.name.UTF8String);
  std::printf("unified memory      : %s\n", g.dev.hasUnifiedMemory ? "yes" : "no");
  std::printf("recommended WS size : %.2f GB\n", g.dev.recommendedMaxWorkingSetSize / 1e9);
  std::printf("max buffer length   : %.2f GB\n", g.dev.maxBufferLength / 1e9);
  std::printf("threadExecutionWidth: %lu, maxThreads/TG(lbm_step): %lu, TG used: %lu\n",
              (unsigned long)g.pso[0].threadExecutionWidth, (unsigned long)g.pso[0].maxTotalThreadsPerThreadgroup,
              (unsigned long)g.tg);
  std::printf("supports Apple7/Metal3: %d/%d\n", (int)[g.dev supportsFamily:MTLGPUFamilyApple7],
              (int)[g.dev supportsFamily:MTLGPUFamilyMetal3]);
  std::printf("CPU threads (pool)  : %d\n", g_threads);
}

// Peak achievable bandwidth: GPU copy kernel and a CPU STREAM-triad-like loop.
double gpu_copy_gbs(size_t bytes, int reps) {
  Gpu& g = gpu();
  id<MTLBuffer> a = shared_buf(bytes), b = shared_buf(bytes);
  std::memset(a.contents, 1, bytes);
  double best = 0;
  for (int r = 0; r < reps; ++r) {
    id<MTLCommandBuffer> cb = [g.q commandBuffer];
    id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
    [e setComputePipelineState:g.copy];
    [e setBuffer:a offset:0 atIndex:0];
    [e setBuffer:b offset:0 atIndex:1];
    [e dispatchThreads:MTLSizeMake(bytes / 16, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    [e endEncoding];
    [cb commit];
    [cb waitUntilCompleted];
    best = std::max(best, 2.0 * bytes / (cb.GPUEndTime - cb.GPUStartTime) / 1e9);
  }
  return best;
}
struct CpuStream {
  std::vector<float> a, b, c;
  explicit CpuStream(size_t n) : a(n, 1.f), b(n, 2.f), c(n, 3.f) {}
  // One pass of a[i] = b[i] + s*c[i] split over the pool; returns bytes moved.
  double pass() {
    const size_t n = a.size(), T = g_threads;
    pool().run([&](int k) {
      const size_t i0 = n * k / T, i1 = n * (k + 1) / T;
      float* __restrict A = a.data();
      const float* __restrict B = b.data();
      const float* __restrict C = c.data();
      for (size_t i = i0; i < i1; ++i) A[i] = B[i] + 0.5f * C[i];
    });
    return 12.0 * n;
  }
};
void cmd_bw() {
  std::printf("GPU copy kernel (2 x 512 MB): %.1f GB/s (best of 10)\n", gpu_copy_gbs(512u << 20, 10));
  CpuStream s(64u << 20);  // 3 x 256 MB
  s.pass();
  double best = 0;
  for (int r = 0; r < 10; ++r) {
    const double t0 = now(), by = s.pass();
    best = std::max(best, by / (now() - t0) / 1e9);
  }
  std::printf("CPU triad %d threads (3 x 256 MB): %.1f GB/s (best of 10)\n", g_threads, best);
}

// Uniform periodic TGV-like field for throughput runs.
void seed_tgv(Sim& s, double u0) {
  const double k = 2 * M_PI / s.p.nx;
  s.init([&](int x, int y, int z, double& rho, double* u) {
    u[0] = u0 * std::sin(k * x) * std::cos(k * y);
    u[1] = -u0 * std::cos(k * x) * std::sin(k * y);
    u[2] = 0.1 * u0 * std::sin(k * z);
    rho = 1 - 0.75 * u0 * u0 * (std::cos(2 * k * x) + std::cos(2 * k * y));
  });
}

double perf_one(Be be, int N, int steps) {
  Sim s(be, N, N, N, 0.6);
  seed_tgv(s, 0.05);
  s.step(be_gpu(be) ? 10 : 1);  // warm-up
  const double t0 = now();
  const double gsec = s.step(steps);
  const double wall = now() - t0;
  const double cells = double(s.p.ncell) * steps;
  const double mlups = cells / wall / 1e6;
  const double bytes = 2.0 * Q * be_bytes(be) + 1;  // read+write pops, flag (neighbour flag reads cached)
  std::printf("  %-26s N=%3d  %8.1f MLUPS (wall)", be_name(be), N, mlups);
  if (gsec > 0) std::printf("  %8.1f MLUPS (GPU time)", cells / gsec / 1e6);
  std::printf("  ~%.1f GB/s effective\n", mlups * 1e6 * bytes / 1e9);
  return mlups;
}
void cmd_perf(int N, int steps) {
  std::printf("D3Q19 BGK fused pull-stream, periodic N^3, %d steps\n", steps);
  for (Be be : {Be::GPU_F32, Be::GPU_F16, Be::GPU_I16}) perf_one(be, N, steps);
  const int cs = std::max(5, steps / 10);
  for (Be be : {Be::CPU_F32, Be::CPU_F64}) perf_one(be, N, cs);
}

// ---- Taylor-Green vortex (2D in x-y, periodic, nz = 4): decay rate vs nu.
void cmd_tgv() {
  const int N = 64, nz = 4;
  const double u0 = 0.02, tau = 0.56, nu = (tau - 0.5) / 3, k = 2 * M_PI / N;
  const int steps = 2000;
  const double decay = std::exp(-2 * nu * k * k * steps);
  std::printf("TGV N=%d u0=%.3f nu=%.4f, %d steps; analytic amplitude ratio %.6f\n", N, u0, nu, steps, decay);
  for (Be be : {Be::CPU_F64, Be::CPU_F32, Be::GPU_F32, Be::GPU_F16, Be::GPU_I16}) {
    Sim s(be, N, N, nz, tau);
    s.init([&](int x, int y, int, double& rho, double* u) {
      u[0] = u0 * std::sin(k * x) * std::cos(k * y);
      u[1] = -u0 * std::cos(k * x) * std::sin(k * y);
      rho = 1 - 0.75 * u0 * u0 * (std::cos(2 * k * x) + std::cos(2 * k * y));
    });
    s.step(steps);
    double e2 = 0, r2 = 0, num = 0, den = 0;
    for (int y = 0; y < N; ++y)
      for (int x = 0; x < N; ++x) {
        double rho, u[3];
        s.macro(s.idx(x, y, 1), rho, u);
        const double ax = u0 * decay * std::sin(k * x) * std::cos(k * y);
        const double ay = -u0 * decay * std::cos(k * x) * std::sin(k * y);
        e2 += (u[0] - ax) * (u[0] - ax) + (u[1] - ay) * (u[1] - ay);
        r2 += ax * ax + ay * ay;
        num += u[0] * ax + u[1] * ay;
        den += ax * ax + ay * ay;
      }
    const double amp = decay * num / den;  // fitted amplitude ratio
    const double nu_eff = -std::log(amp) / (2 * k * k * steps);
    std::printf("  %-26s L2rel=%.3e  nu_eff/nu-1=%+.3e\n", be_name(be), std::sqrt(e2 / r2), nu_eff / nu - 1);
  }
}

// ---- Body-force Poiseuille between half-way bounce-back walls.
void cmd_pois() {
  const int ny = 34, nx = 4, nz = 4;  // fluid y=1..32, walls at y=0.5, 32.5 -> H = 32
  const double tau = 0.8, nu = (tau - 0.5) / 3, H = ny - 2, umax = 0.05;
  const double F = 8 * nu * umax / (H * H);
  const int steps = 40000;
  std::printf("Poiseuille H=%.0f tau=%.2f umax=%.3f F=%.3e, %d steps\n", H, tau, umax, F, steps);
  for (Be be : {Be::CPU_F64, Be::CPU_F32, Be::GPU_F32, Be::GPU_F16, Be::GPU_I16}) {
    Sim s(be, nx, ny, nz, tau);
    s.p.fx = float(F);
    for (int z = 0; z < nz; ++z)
      for (int x = 0; x < nx; ++x) { s.flag()[s.idx(x, 0, z)] = 1; s.flag()[s.idx(x, ny - 1, z)] = 1; }
    s.init([](int, int, int, double&, double*) {});
    s.step(steps, 1000);
    double e2 = 0, r2 = 0, emax = 0;
    for (int y = 1; y < ny - 1; ++y) {
      double rho, u[3];
      s.macro(s.idx(1, y, 1), rho, u);
      const double yy = y - 0.5, ua = F / (2 * nu) * yy * (H - yy);
      e2 += (u[0] - ua) * (u[0] - ua); r2 += ua * ua; emax = std::max(emax, std::fabs(u[0] - ua) / umax);
    }
    std::printf("  %-26s L2rel=%.3e  max|err|/umax=%.3e\n", be_name(be), std::sqrt(e2 / r2), emax);
  }
}

// ---- 3D lid-driven cavity: precision variants vs the CPU fp64 run.
void cmd_cavity(int N, int steps) {
  const int n = N + 2;  // one wall layer each side
  const double ulid = 0.05, Re = 100, nu = ulid * N / Re, tau = 3 * nu + 0.5;
  std::printf("3D lid-driven cavity N=%d Re=%.0f tau=%.4f, %d steps (vs CPU fp64)\n", N, Re, tau, steps);
  std::vector<double> ref;
  for (Be be : {Be::CPU_F64, Be::GPU_F32, Be::GPU_F16, Be::GPU_I16}) {
    Sim s(be, n, n, n, tau);
    s.p.lux = float(ulid);
    for (int z = 0; z < n; ++z)
      for (int y = 0; y < n; ++y)
        for (int x = 0; x < n; ++x) {
          const bool wall = x == 0 || y == 0 || z == 0 || x == n - 1 || y == n - 1 || z == n - 1;
          if (wall) s.flag()[s.idx(x, y, z)] = (y == n - 1) ? 2 : 1;
        }
    s.init([](int, int, int, double&, double*) {});
    const double t0 = now();
    s.step(steps, 500);
    const double wall = now() - t0;
    // centre-line u_x(y) and u_y(x) in the mid plane z = n/2
    std::vector<double> line;
    for (int y = 1; y < n - 1; ++y) { double r, u[3]; s.macro(s.idx(n / 2, y, n / 2), r, u); line.push_back(u[0]); }
    for (int x = 1; x < n - 1; ++x) { double r, u[3]; s.macro(s.idx(x, n / 2, n / 2), r, u); line.push_back(u[1]); }
    if (ref.empty()) {
      ref = line;
      double umin = 1;
      for (int y = 0; y < N; ++y) umin = std::min(umin, ref[y]);
      std::printf("  %-26s %.1f s  min u_x/u_lid on centre line = %.4f\n", be_name(be), wall, umin / ulid);
      continue;
    }
    double e2 = 0, r2 = 0, emax = 0;
    for (size_t i = 0; i < line.size(); ++i) {
      e2 += (line[i] - ref[i]) * (line[i] - ref[i]); r2 += ref[i] * ref[i];
      emax = std::max(emax, std::fabs(line[i] - ref[i]) / ulid);
    }
    std::printf("  %-26s %.1f s  centre lines vs fp64: L2rel=%.3e  max|du|/u_lid=%.3e\n", be_name(be), wall,
                std::sqrt(e2 / r2), emax);
  }
}

// ---- Pattern A: GPU LBM + independent CPU load at the same time.
void cmd_concur(int N, double secs) {
  std::printf("Pattern A: GPU fp32 LBM N=%d with CPU load (%d threads), %.0f s windows\n", N, g_threads, secs);
  Sim g(Be::GPU_F32, N, N, N, 0.6);
  seed_tgv(g, 0.05);
  g.step(20);
  auto gpu_run = [&](double T) {
    const double t0 = now();
    long steps = 0;
    while (now() - t0 < T) { g.step(20, 20); steps += 20; }
    return double(steps) * g.p.ncell / (now() - t0) / 1e6;
  };
  const int Nc = 96;
  Sim c64(Be::CPU_F64, Nc, Nc, Nc, 0.6);
  seed_tgv(c64, 0.05);
  CpuStream st(32u << 20);
  struct Load { const char* name; const char* unit; std::function<double()> unit_of_work; };
  std::vector<float> acc(g_threads * 64, 1.f);
  std::vector<Load> loads = {
      {"CPU STREAM triad (memory-bound)", "GB/s", [&] { return st.pass() / 1e9; }},
      {"CPU FMA loop (compute-bound)", "GFLOP/s",
       [&] {
         const long it = 2000000;
         pool().run([&](int k) {
           float a[32];
           for (int j = 0; j < 32; ++j) a[j] = acc[k * 64 + j];
           for (long r = 0; r < it; ++r)
             for (int j = 0; j < 32; ++j) a[j] = a[j] * 0.999999f + 1e-7f;
           for (int j = 0; j < 32; ++j) acc[k * 64 + j] = a[j];
         });
         return 2.0 * 32 * it * g_threads / 1e9;
       }},
      {"CPU fp64 LBM N=96 (OpenRheo-like)", "MLUPS", [&] { c64.step(1); return double(c64.p.ncell) / 1e6; }},
  };
  auto cpu_run = [&](Load& L, double T, std::atomic<bool>* stop) {
    const double t0 = now();
    double work = 0;
    while (stop ? !stop->load() : (now() - t0 < T)) work += L.unit_of_work();
    return work / (now() - t0);
  };
  const double g_alone = gpu_run(secs);
  std::printf("  GPU alone: %.1f MLUPS\n", g_alone);
  for (auto& L : loads) {
    const double c_alone = cpu_run(L, secs, nullptr);
    std::atomic<bool> stop{false};
    double c_conc = 0;
    std::thread t([&] { c_conc = cpu_run(L, 0, &stop); });
    const double g_conc = gpu_run(secs);
    stop = true;
    t.join();
    std::printf("  %-36s CPU alone %8.1f %s -> together %8.1f (%+5.1f %%) | GPU %6.1f MLUPS (%+5.1f %%)\n", L.name,
                c_alone, L.unit, c_conc, 100 * (c_conc / c_alone - 1), g_conc, 100 * (g_conc / g_alone - 1));
  }
}

// ---- Pattern B: one lattice, z-split between GPU and CPU on shared memory.
void cmd_split(int N, int steps) {
  std::printf("Pattern B: one fp32 lattice N=%d split in z, GPU gets the lower planes; sync every step\n", N);
  Sim s(Be::GPU_F32, N, N, N, 0.6);
  std::vector<double> rho_ref;
  for (double frac : {1.0, 0.95, 0.9, 0.85, 0.8, 0.75, 0.7, 0.5, 0.0}) {
    seed_tgv(s, 0.05);
    const int kz = int(std::lround(frac * N));
    const uint32_t cz = uint32_t(size_t(kz) * N * N);
    auto one = [&] {
      id<MTLCommandBuffer> cb = nil;
      if (kz > 0) { cb = s.gpu_encode(1, 0, cz); [cb commit]; }
      if (kz < N) cpu_step<float>((const float*)s.A.contents, (float*)s.B.contents, s.flag(), s.p, kz, N);
      if (cb) [cb waitUntilCompleted];
      std::swap(s.A, s.B);
    };
    for (int w = 0; w < 3; ++w) one();
    const double t0 = now();
    for (int k = 0; k < steps; ++k) one();
    const double wall = now() - t0;
    // checksum vs the pure-GPU run (same number of steps)
    double r = 0, u[3], dmax = 0;
    std::vector<double> rho(64);
    for (int j = 0; j < 64; ++j) { s.macro(size_t(j) * (s.p.ncell / 64) + 7, r, u); rho[j] = u[0]; }
    if (rho_ref.empty()) rho_ref = rho;
    for (int j = 0; j < 64; ++j) dmax = std::max(dmax, std::fabs(rho[j] - rho_ref[j]));
    std::printf("  GPU share %4.0f %% (%3d planes): %7.1f MLUPS  (%.2f ms/step)  max|du| vs GPU-only %.1e\n",
                100 * frac, kz, double(s.p.ncell) * steps / wall / 1e6, 1e3 * wall / steps, dmax);
  }
  // Sync cost: same GPU-only run, 1 step per command buffer vs 50.
  seed_tgv(s, 0.05);
  double t0 = now();
  s.step(steps, 1);
  const double t1 = now() - t0;
  t0 = now();
  s.step(steps, 50);
  const double t50 = now() - t0;
  std::printf("  GPU-only, 1 step/command buffer: %.1f MLUPS; 50 steps/command buffer: %.1f MLUPS\n",
              double(s.p.ncell) * steps / t1 / 1e6, double(s.p.ncell) * steps / t50 / 1e6);
}

}  // namespace

int main(int argc, char** argv) {
  @autoreleasepool {
    if (const char* e = std::getenv("ORHEO_THREADS")) g_threads = std::atoi(e);
    if (std::getenv("ORHEO_CPU_SLOW")) g_fast = false;
    const std::string cmd = argc > 1 ? argv[1] : "info";
    auto ia = [&](int k, int d) { return argc > k ? std::atoi(argv[k]) : d; };
    if (cmd == "info") cmd_info();
    else if (cmd == "bw") cmd_bw();
    else if (cmd == "perf") cmd_perf(ia(2, 128), ia(3, 200));
    else if (cmd == "tgv") cmd_tgv();
    else if (cmd == "pois") cmd_pois();
    else if (cmd == "cavity") cmd_cavity(ia(2, 48), ia(3, 10000));
    else if (cmd == "concur") cmd_concur(ia(2, 128), ia(3, 6));
    else if (cmd == "split") cmd_split(ia(2, 128), ia(3, 100));
    else { std::fprintf(stderr, "unknown command %s\n", cmd.c_str()); return 2; }
  }
  return 0;
}
