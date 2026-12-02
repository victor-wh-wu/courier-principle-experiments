# Results log

Platform: NVIDIA GeForce RTX 4060 (Ada, sm_89), 8 GB VRAM, PCIe 4.0 x8,
driver 580.126.09, CUDA 12.0 toolkit, Ubuntu 24.04. Emulation runs: best of 3
(1 warmup + 3 timed). Canonical runs: GPU clocks locked at 2460 MHz
(`nvidia-smi -lgc 2460,2460`).

## Experiment B — "the convention is not consulted" (2026-10-13)

| Test | Procedure | Outcome |
|---|---|---|
| B1 launch protocol | Kernel launched carrying a deliberately false kind annotation; result verified | No error; kernel executed correctly |
| B3 cache-policy hint | Persisting-L2 window declared on region A; kernel touched only region B | No error; hint silently accepted |
| B2a wrong transfer kind | H->D copy declared D->D; destination poisoned and verified | No error; **correct data delivered** |
| B2b control | Same copy with cudaMemcpyDefault | No error; correct data delivered |

Interpretation: the driver infers direction from pointer attributes and never reads the
declared kind. The convention of the paper's Section 1.2 is not merely unchecked; it is
unread.

## Courier emulation v1 (hand-rolled kernels, 2026-10-14)

Time per 32 layer-steps, ms (best of 3). Pool: 256 experts x 4 MB = 1 GB pinned+mapped.

| batch | BASELINE | NATIVE | MEDIATED | native/base | mediated/native |
|---|---|---|---|---|---|
| 1   | 7.32  | 49.03  | 64.83  | 6.69  | 1.32 |
| 8   | 7.35  | 50.00  | 64.52  | 6.80  | 1.29 |
| 64  | 22.39 | 190.84 | 206.32 | 8.52  | 1.08 |
| 512 | 143.99| 1513.29| 1529.46| 10.51 | 1.01 |

## Courier emulation v2 (cuBLAS + stream-ordered requests, 2026-10-14)

| batch | BASELINE | NATIVE | MEDIATED | native/base | mediated/native |
|---|---|---|---|---|---|
| 1   | 5.06  | 46.59  | 62.45  | 9.21  | 1.34 |
| 8   | 4.76  | 87.94  | 103.64 | 18.47 | 1.18 |
| 64  | 12.48 | 52.53  | 68.00  | 4.21  | 1.29 |
| 512 | 78.75 | 267.22 | 280.95 | 3.39  | 1.05 |

## v2 FINAL — locked clocks at 2460 MHz (canonical, 2026-10-14)

| batch | BASELINE | NATIVE | MEDIATED | native/base | mediated/native |
|---|---|---|---|---|---|
| 1   | 4.52  | 47.09  | 62.19  | 10.43 | 1.32 |
| 8   | 4.77  | 88.43  | 104.07 | 18.55 | 1.18 |
| 64  | 12.70 | 55.03  | 69.81  | 4.33  | 1.27 |
| 512 | 87.20 | 275.69 | 289.35 | 3.16  | 1.05 |

Notes:
- The thesis's prediction (largest tax at batch 1, ~1.0 at batch 512) holds in all runs.
- The batch-8 anomaly (native slower than batch 64) reproduced exactly under locked
  clocks: skinny GEMMs cannot hide remote-read latency — vendor kernels are not built
  for remote weights (paper Section 5.3, finding 3).
- mediated/native <= ~1.34 in every configuration across two independent compute stacks:
  the courier tax is bounded and small; native/base of 3.2-18.6 is the wound the paper
  attributes to direct addressing.
