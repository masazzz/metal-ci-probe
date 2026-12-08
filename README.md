# metal-ci-probe

Throwaway check: can Metal compute kernels run on GitHub-hosted macOS runners?
`metal_probe.mm` (Apache-2.0) lists Metal devices, runs a run-time-compiled triad
kernel on 128 MB arrays, verifies every element and prints `RESULT: ...`.

`lbm/` adds the OpenRheo Metal D3Q19 LBM prototype (Apache-2.0) to check that the
LBM kernel itself runs and passes its accuracy cases on these runners.
