# Courier Principle — Experiments

Replication package for the experiments in **"The Courier Principle: Requests, Not
Addresses, at the Boundary of Heterogeneous Systems"** (V. W. H. Wu, independent
researcher; arXiv submission pending — cs.AR/cs.PL).

**The claim these programs test.** Heterogeneous systems let accelerators hold addresses
into host memory; an elaborate apparatus (host-space TLBs, page-fault handlers, address
translation services, offload schedulers, IOMMU) exists to make those "reaches"
survivable. The paper proposes the **Courier Principle**: a processor may *request* data
across the boundary but never *address* it — crossings become named, kind-tagged parcels
executed by a boundary engine under a compile-time contract. This repository lets anyone
verify the paper's two experimental claims on consumer hardware:

- **Experiment B** (`experiments/experiment_b.cu`) — the boundary is not merely
  unchecked but *unread*: kernel launches carry no kind; cache-policy hints are advisory;
  a deliberately wrong transfer-kind field is never even read by the driver.
- **Courier emulation** (`experiments/courier_emulation.cu`, `courier_emulation_v2.cu`) —
  a simplified MoE-style demand loop with three arms (resident baseline / today's
  zero-copy "long arm" / mediated courier). The courier's worst-case tax over the long
  arm is **at most ~1.3x** (batch 1, latency-bound demand) and **~1.05x** in the bulk
  regime, while the long arm itself costs **3-19x** over resident access. See
  `results/RESULTS.md` for the canonical locked-clocks tables.

## Requirements

- NVIDIA GPU, compute capability >= 8.0 (tested: RTX 4060, sm_89; the narrow PCIe
  x8 link of that card makes bandwidth effects *more* visible, not less)
- CUDA toolkit >= 12.0, recent driver
- Linux (tested: Ubuntu 24.04). Root needed only for clock locking (optional).

## Build and run

```bash
# Experiment B
nvcc -O2 -arch=sm_89 -o expB experiments/experiment_b.cu
./expB

# Emulation v1 (hand-rolled kernels)
nvcc -O2 -arch=sm_89 -o courier experiments/courier_emulation.cu
./courier

# Emulation v2 (cuBLAS; canonical)
nvcc -O2 -arch=sm_89 -o courier2 experiments/courier_emulation_v2.cu -lcublas
sudo nvidia-smi -lgc 2460,2460   # optional but recommended: lock clocks
./courier2
sudo nvidia-smi -rgc            # release clocks afterwards
```

`-arch=sm_89` matches the tested card; use `-arch=native` or your device's compute
capability otherwise. Expected outputs are reproduced in `results/RESULTS.md`.

## Honest limitations

- The demand loop is a *simplification*: batch-level (not per-token) routing; the courier
  is simulated in host code; mapped-memory reads approximate device addressing.
- Both arms are deliberately naive in places (no speculation; v2's mediated arm does one
  event-sync per step). Every simplification either applies equally to all arms or makes
  the mediated arm *slower* than a real implementation would be — i.e., the measured
  1.3x is an upper bound on the courier tax for this workload class.
- The experiment measures the *tax* of the replacement; it cannot measure the *savings*
  of the deleted machinery (that requires silicon). See the paper, Section 5.4.

## Tool use declaration

The programs in this repository were drafted and debugged with AI assistance (Kimi,
Moonshot AI) and verified by the author on the hardware described above. All results
reported in `results/RESULTS.md` were produced by the author on his own machine.

## Citation

If you use these programs, please cite the paper. A `CITATION.cff` is provided. Until the
arXiv number exists, cite as: V. W. H. Wu, "The Courier Principle: Requests, Not
Addresses, at the Boundary of Heterogeneous Systems," 2026 (in preparation).

## License

MIT (see LICENSE) — run, modify, and verify freely; attribution appreciated.
