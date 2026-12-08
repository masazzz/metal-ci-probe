# Apple Silicon (Metal) LBM prototype

A minimal D3Q19 BGK lattice-Boltzmann solver on the Apple GPU through Metal, used to
measure what OpenRheo could get on a Mac mini. It is **not** part of the CMake build
and not wired into ctest; the design and the numbers are in
[`docs/design/apple-silicon-metal-lbm-2026-12-08.md`](../../../docs/design/apple-silicon-metal-lbm-2026-12-08.md).

| File | What |
|---|---|
| `lbm_kernel.metal` | MSL kernel: fused pull-stream + BGK + Guo forcing, FP32 arithmetic; storage FP32 / FP16 / i16 fixed point, all shifted (f_i − w_i) |
| `metal_lbm_proto.mm` | Objective-C++ host: Metal setup, the same kernel on the CPU (FP32/FP64, 8 threads), accuracy cases, CPU+GPU concurrency tests |

## Build and run (Command Line Tools are enough)

```sh
xcode-select --install          # once; Xcode itself is not needed
mkdir -p /tmp/build-metal-lbm && cd /tmp/build-metal-lbm
clang++ -std=c++20 -O3 -fobjc-arc -mcpu=apple-m1 \
  <repo>/native/proto/apple_metal/metal_lbm_proto.mm \
  -framework Metal -framework Foundation -o metal_lbm_proto
./metal_lbm_proto info            # device, unified memory, working-set size
./metal_lbm_proto bw              # GPU copy / CPU triad bandwidth
./metal_lbm_proto perf 128 200    # MLUPS: GPU fp32/fp16/i16, CPU fp32/fp64
./metal_lbm_proto tgv             # Taylor-Green decay vs analytic
./metal_lbm_proto pois            # body-force Poiseuille vs analytic
./metal_lbm_proto cavity 48 10000 # 3D lid-driven cavity, precisions vs CPU fp64
./metal_lbm_proto concur 128 6    # pattern A: GPU LBM + CPU load at the same time
./metal_lbm_proto split 128 100   # pattern B: one lattice split CPU/GPU, zero copy
```

The kernel source is compiled at run time (`newLibraryWithSource`), so the offline
`metal` compiler (Xcode only) is not needed. The source path defaults to the directory
of the `.mm` file at build time; override with `ORHEO_METAL_SRC=/path/lbm_kernel.metal`.

Environment knobs: `ORHEO_THREADS` (CPU pool, default 8), `ORHEO_TG` (threadgroup
size, default 256), `ORHEO_I16_RANGE` (i16 fixed-point range for |f_i − w_i|, default
0.05), `ORHEO_VERBOSE=1` (MSL compile times).

Notes:
- `MTLCreateSystemDefaultDevice()` returned nil when the tool ran from a non-GUI
  parent process (macOS 14.5); the host falls back to `MTLCopyAllDevices()`.
- Clean room: written from Apple's Metal documentation and OpenRheo's own
  `lbm_d3q19.hpp` conventions only.
