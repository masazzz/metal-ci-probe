// SPDX-License-Identifier: Apache-2.0
// Metal CI probe: can this machine (a hosted CI runner VM, say) run Metal
// compute kernels? Self-contained on purpose (no OpenRheo code), so it can be
// dropped into any CI job. Prints what it finds and exits
//   0  a device exists, an MSL kernel compiled at run time, ran, and gave the right answer
//   1  no Metal device
//   2  device present but the kernel failed to compile, run, or verify
//
//   clang++ -std=c++17 -O2 -fobjc-arc metal_probe.mm -framework Metal -framework Foundation -o metal_probe
//   ./metal_probe
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include <chrono>
#include <cmath>
#include <cstdio>
#include <vector>

static const char* kSrc = R"MSL(
#include <metal_stdlib>
using namespace metal;
kernel void triad(device const float* a [[buffer(0)]], device const float* b [[buffer(1)]],
                  device float* c [[buffer(2)]], uint i [[thread_position_in_grid]]) {
  c[i] = a[i] + 0.5f * b[i];
}
)MSL";

int main() {
  @autoreleasepool {
    std::printf("macOS %s\n", NSProcessInfo.processInfo.operatingSystemVersionString.UTF8String);
    id<MTLDevice> def = MTLCreateSystemDefaultDevice();
    NSArray<id<MTLDevice>>* all = MTLCopyAllDevices();
    std::printf("MTLCreateSystemDefaultDevice: %s\n", def ? def.name.UTF8String : "nil");
    std::printf("MTLCopyAllDevices: %lu device(s)\n", (unsigned long)all.count);
    for (id<MTLDevice> d in all) {
      std::printf("  - %s | unified=%d lowPower=%d removable=%d | WS=%.2f GB maxBuf=%.2f GB\n", d.name.UTF8String,
                  (int)d.hasUnifiedMemory, (int)d.isLowPower, (int)d.isRemovable,
                  d.recommendedMaxWorkingSetSize / 1e9, d.maxBufferLength / 1e9);
      std::printf("    families: Apple7=%d Apple8=%d Apple9=%d Mac2=%d Metal3=%d\n",
                  (int)[d supportsFamily:MTLGPUFamilyApple7], (int)[d supportsFamily:MTLGPUFamilyApple8],
                  (int)[d supportsFamily:MTLGPUFamilyApple9], (int)[d supportsFamily:MTLGPUFamilyMac2],
                  (int)[d supportsFamily:MTLGPUFamilyMetal3]);
    }
    id<MTLDevice> dev = def ? def : (all.count ? all[0] : nil);
    if (!dev) { std::printf("RESULT: NO_DEVICE\n"); return 1; }

    NSError* err = nil;
    id<MTLLibrary> lib = [dev newLibraryWithSource:[NSString stringWithUTF8String:kSrc] options:nil error:&err];
    if (!lib) { std::printf("RESULT: COMPILE_FAILED %s\n", err.localizedDescription.UTF8String); return 2; }
    id<MTLComputePipelineState> pso =
        [dev newComputePipelineStateWithFunction:[lib newFunctionWithName:@"triad"] error:&err];
    if (!pso) { std::printf("RESULT: PIPELINE_FAILED %s\n", err.localizedDescription.UTF8String); return 2; }

    const size_t n = size_t(1) << 25;  // 32 Mi floats = 128 MB per array
    id<MTLBuffer> A = [dev newBufferWithLength:n * 4 options:MTLResourceStorageModeShared];
    id<MTLBuffer> B = [dev newBufferWithLength:n * 4 options:MTLResourceStorageModeShared];
    id<MTLBuffer> C = [dev newBufferWithLength:n * 4 options:MTLResourceStorageModeShared];
    if (!A || !B || !C) { std::printf("RESULT: ALLOC_FAILED\n"); return 2; }
    float *a = (float*)A.contents, *b = (float*)B.contents, *c = (float*)C.contents;
    for (size_t i = 0; i < n; ++i) { a[i] = float(i % 1000); b[i] = 2.0f; c[i] = -1.0f; }

    id<MTLCommandQueue> q = [dev newCommandQueue];
    double best = 0;
    for (int r = 0; r < 5; ++r) {
      id<MTLCommandBuffer> cb = [q commandBuffer];
      id<MTLComputeCommandEncoder> e = [cb computeCommandEncoder];
      [e setComputePipelineState:pso];
      [e setBuffer:A offset:0 atIndex:0];
      [e setBuffer:B offset:0 atIndex:1];
      [e setBuffer:C offset:0 atIndex:2];
      [e dispatchThreads:MTLSizeMake(n, 1, 1) threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
      [e endEncoding];
      [cb commit];
      [cb waitUntilCompleted];
      if (cb.status != MTLCommandBufferStatusCompleted) {
        std::printf("RESULT: RUN_FAILED status=%ld %s\n", (long)cb.status,
                    cb.error ? cb.error.localizedDescription.UTF8String : "");
        return 2;
      }
      const double t = cb.GPUEndTime - cb.GPUStartTime;
      if (t > 0) best = std::max(best, 12.0 * n / t / 1e9);
    }
    size_t bad = 0;
    for (size_t i = 0; i < n; ++i)
      if (c[i] != float(i % 1000) + 1.0f) ++bad;
    std::printf("triad: %zu wrong of %zu, best GPU triad bandwidth %.1f GB/s\n", bad, n, best);
    if (bad) { std::printf("RESULT: WRONG_ANSWER\n"); return 2; }
    std::printf("RESULT: OK\n");
  }
  return 0;
}
