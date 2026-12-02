// courier_emulation.cu — Courier emulation harness (measures wound A4)
//
// Simulates the MoE-style demand loop in simplified form:
//   - E "expert" weight matrices (E x D x D floats) live in HOST DRAM,
//     pinned and mapped. This is the CAPACITY POOL.
//   - A loop of L layers x T steps. Each step, a router computed ON THE GPU
//     selects K experts (data-dependent). The selected experts' weights must
//     reach the GPU before the matmul ("compute") can run.
//   - Sweep over batch sizes: 1, 8, 64, 512  (walks reuse from 0 to high)
//
// THREE ARMS:
//   BASELINE  no movement at all; weights come from a fixed VRAM buffer.
//             Timing lower bound only; numerics are not meaningful.
//   NATIVE    today's world: GPU kernels read the host pool DIRECTLY through
//             the mapped pointer (zero-copy). No host involvement; the GPU
//             even reads the selected expert's index from device memory.
//   MEDIATED  the Courier Principle: the routing decision is copied to the
//             host; the host stages the selected experts into a small
//             staging buffer (the parcel); the GPU reads ONLY the staging
//             buffer, never the general pool. Host staging is pipelined
//             (double-buffered) to give mediation its fair best case.
//
// What the table tells you:
//   native/baseline  = what zero-copy movement already costs (today's wound)
//   mediated/native  = the price of the Courier Principle (A4 measurement)
// Prediction of the thesis: mediated/native is largest at batch=1 (the wound
// regime) and approaches 1.0 at batch=512 (bulk absorbs the courier).
//
// Simplifications (to be disclosed in any paper): routing is batch-level,
// not per-token; the courier's name-resolution and per-kind channels are
// simulated in host code; mapped-memory reads approximate direct addressing.

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <algorithm>
#include <cuda_runtime.h>

#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { \
    printf("FATAL %s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(e_)); \
    exit(1); } } while (0)

static const int D = 1024;      // expert dimension (expert = D*D floats = 4 MB)
static const int K = 2;         // experts selected per step
static const int L = 4;         // layers
static const int T = 8;         // steps per measurement
static int       E = 256;       // experts in the capacity pool (fallback shrinks)

// ------------------------- kernels -------------------------

__device__ __forceinline__ void matmul_body(const float* A, const float* W,
                                            float* C, int batch) {
    __shared__ float As[16][17], Ws[16][17];
    int j = blockIdx.x * 16 + threadIdx.x;
    int i = blockIdx.y * 16 + threadIdx.y;
    float acc = 0.f;
    for (int k0 = 0; k0 < D; k0 += 16) {
        int kk = k0 + threadIdx.x;
        As[threadIdx.y][threadIdx.x] = (i < batch && kk < D) ? A[(size_t)i*D + kk] : 0.f;
        Ws[threadIdx.y][threadIdx.x] = (kk < D && j < D) ? W[(size_t)(k0+threadIdx.y)*D + j] : 0.f;
        __syncthreads();
        #pragma unroll
        for (int u = 0; u < 16; u++) acc += As[threadIdx.y][u] * Ws[u][threadIdx.x];
        __syncthreads();
    }
    if (i < batch && j < D) C[(size_t)i*D + j] = acc;
}

// explicit weights (mediated arm: staging buffer)
__global__ void matmul(const float* A, const float* W, float* C, int batch) {
    matmul_body(A, W, C, batch);
}

// weights selected on-device from the pool (native arm): no host round trip
__global__ void matmul_idx(const float* A, const float* pool, const int* idx,
                           int which, float* C, int batch) {
    int e = idx[which];
    matmul_body(A, pool + (size_t)e * D * D, C, batch);
}

// fixed weights (baseline arm): movement-free lower bound
__global__ void matmul_fixed(const float* A, const float* W, float* C, int batch) {
    matmul_body(A, W, C, batch);
}

// scores[t][e] = dot(act[t], R[e])
__global__ void router_scores(const float* act, const float* R, float* scores,
                              int batch, int E_) {
    int e = blockIdx.x * blockDim.x + threadIdx.x;
    int t = blockIdx.y;
    if (e >= E_ || t >= batch) return;
    float s = 0.f;
    const float* a = act + (size_t)t * D;
    const float* r = R + (size_t)e * D;
    for (int k = 0; k < D; k++) s += a[k] * r[k];
    scores[(size_t)t * E_ + e] = s;
}

// batch-level routing: out[e] = sum_t scores[t][e]
__global__ void router_reduce(const float* scores, float* out, int batch, int E_) {
    int e = blockIdx.x * blockDim.x + threadIdx.x;
    if (e >= E_) return;
    float s = 0.f;
    for (int t = 0; t < batch; t++) s += scores[(size_t)t * E_ + e];
    out[e] = s;
}

// top-2 experts over out[E] -> idx[K]  (single thread; E is small)
__global__ void topk2(const float* s, int* idx, int E_) {
    if (blockIdx.x != 0 || threadIdx.x != 0) return;
    int b1 = 0, b2 = (E_ > 1) ? 1 : 0;
    float v1 = s[0], v2 = (E_ > 1) ? s[1] : -1e30f;
    if (v2 > v1) { float tv = v1; v1 = v2; v2 = tv; int tb = b1; b1 = b2; b2 = tb; }
    for (int e = 2; e < E_; e++) {
        float v = s[e];
        if (v > v1)      { v2 = v1; b2 = b1; v1 = v; b1 = e; }
        else if (v > v2) { v2 = v;  b2 = e; }
    }
    idx[0] = b1; idx[1] = b2;
}

// ------------------------- main -------------------------

enum Arm { BASELINE = 0, NATIVE = 1, MEDIATED = 2 };
static const char* armName[] = { "BASELINE", "NATIVE  ", "MEDIATED" };

int main() {
    // ---- capacity pool: pinned + mapped, with size fallback ----
    float *poolHost = nullptr, *poolDev = nullptr;
    size_t poolBytes = 0;
    for (E = 256; E >= 32; E /= 2) {
        poolBytes = (size_t)E * D * D * sizeof(float);
        if (cudaHostAlloc(&poolHost, poolBytes, cudaHostAllocMapped) == cudaSuccess) break;
        cudaGetLastError();
    }
    if (!poolHost) { printf("FATAL: could not pin the capacity pool\n"); return 1; }
    CK(cudaHostGetDevicePointer(&poolDev, poolHost, 0));
    printf("capacity pool: %d experts x %zu MB = %zu MB (pinned+mapped)\n",
           E, (size_t)D*D*sizeof(float)/1048576, poolBytes/1048576);
    for (size_t i = 0; i < poolBytes/sizeof(float); i++)
        poolHost[i] = 0.5f + 0.001f * (float)(i % 7);   // values are timing-only

    // ---- staging buffers (the courier's parcel): 2 x K experts ----
    float *stageHost[2], *stageDev[2];
    size_t stageBytes = (size_t)K * D * D * sizeof(float);
    for (int b = 0; b < 2; b++) {
        CK(cudaHostAlloc(&stageHost[b], stageBytes, cudaHostAllocMapped));
        CK(cudaHostGetDevicePointer(&stageDev[b], stageHost[b], 0));
    }

    // ---- device state ----
    const int maxBatch = 512;
    float *act[2], *R, *scores, *scoreSum, *dummyW;
    int *idxDev;
    CK(cudaMalloc(&act[0], (size_t)maxBatch * D * sizeof(float)));
    CK(cudaMalloc(&act[1], (size_t)maxBatch * D * sizeof(float)));
    CK(cudaMalloc(&R,        (size_t)E * D * sizeof(float)));
    CK(cudaMalloc(&scores,   (size_t)maxBatch * E * sizeof(float)));
    CK(cudaMalloc(&scoreSum, (size_t)E * sizeof(float)));
    CK(cudaMalloc(&dummyW,   (size_t)D * D * sizeof(float)));
    CK(cudaMalloc(&idxDev,   K * sizeof(int)));
    {
        float* h = (float*)malloc((size_t)D * D * sizeof(float));  // big enough for R and dummyW
        for (size_t i = 0; i < (size_t)E * D; i++) h[i] = 0.001f * (float)((i * 37) % 11);
        CK(cudaMemcpy(R, h, (size_t)E * D * sizeof(float), cudaMemcpyHostToDevice));
        for (size_t i = 0; i < (size_t)D * D; i++) h[i] = 0.5f;
        CK(cudaMemcpy(dummyW, h, (size_t)D * D * sizeof(float), cudaMemcpyHostToDevice));
        free(h);
    }

    // pinned host copy of the routing decision (mediated arm's request)
    int* idxHostPinned;
    CK(cudaHostAlloc(&idxHostPinned, K * sizeof(int), cudaHostAllocDefault));

    // activation init template
    float* actInit = (float*)malloc((size_t)maxBatch * D * sizeof(float));
    for (size_t i = 0; i < (size_t)maxBatch * D; i++)
        actInit[i] = 0.01f * (float)((i * 13) % 5);

    cudaEvent_t ev0, ev1, bufFree[2], staged[2];
    CK(cudaEventCreate(&ev0)); CK(cudaEventCreate(&ev1));
    for (int b = 0; b < 2; b++) {
        CK(cudaEventCreateWithFlags(&bufFree[b], cudaEventDisableTiming));
        CK(cudaEventCreateWithFlags(&staged[b], cudaEventDisableTiming));
        CK(cudaEventRecord(bufFree[b]));   // both buffers initially free
    }

    int batches[] = {1, 8, 64, 512};
    double resultMs[3][4];

    for (int arm = 0; arm < 3; arm++) {
        for (int bi = 0; bi < 4; bi++) {
            int batch = batches[bi];
            double best = 1e30;
            for (int iter = 0; iter < 4; iter++) {   // 1 warmup + 3 timed
                CK(cudaMemcpy(act[0], actInit,
                              (size_t)batch * D * sizeof(float),
                              cudaMemcpyHostToDevice));
                CK(cudaEventRecord(ev0));
                int cur = 0, step = 0;
                for (int l = 0; l < L; l++) {
                    for (int t = 0; t < T; t++, step++) {
                        // route (on GPU; data-dependent via evolving activations)
                        router_scores<<<dim3((E+255)/256, batch), 256>>>(
                            act[cur], R, scores, batch, E);
                        router_reduce<<<(E+255)/256, 256>>>(scores, scoreSum, batch, E);
                        topk2<<<1, 1>>>(scoreSum, idxDev, E);

                        if (arm == MEDIATED) {
                            // GPU -> host: the request crosses as a name
                            CK(cudaMemcpyAsync(idxHostPinned, idxDev, K * sizeof(int),
                                               cudaMemcpyDeviceToHost));
                            CK(cudaDeviceSynchronize());      // wait the request
                            int p = step & 1;
                            if (step >= 2) CK(cudaEventSynchronize(bufFree[p]));
                            // the courier stages the parcel (host-side copy)
                            memcpy(stageHost[p],
                                   poolHost + (size_t)idxHostPinned[0] * D * D,
                                   (size_t)D * D * sizeof(float));
                            memcpy(stageHost[p] + (size_t)D * D,
                                   poolHost + (size_t)idxHostPinned[1] * D * D,
                                   (size_t)D * D * sizeof(float));
                            CK(cudaEventRecord(staged[p]));
                            CK(cudaStreamWaitEvent(0, staged[p], 0));
                            for (int kk = 0; kk < K; kk++) {
                                matmul<<<dim3(D/16, (batch+15)/16), dim3(16,16)>>>(
                                    act[cur], stageDev[p] + (size_t)kk*D*D,
                                    act[cur^1], batch);
                                cur ^= 1;
                            }
                            CK(cudaEventRecord(bufFree[p]));
                        } else if (arm == NATIVE) {
                            // GPU reads the mapped pool directly; index stays on device
                            for (int kk = 0; kk < K; kk++) {
                                matmul_idx<<<dim3(D/16, (batch+15)/16), dim3(16,16)>>>(
                                    act[cur], poolDev, idxDev, kk, act[cur^1], batch);
                                cur ^= 1;
                            }
                        } else {
                            for (int kk = 0; kk < K; kk++) {
                                matmul_fixed<<<dim3(D/16, (batch+15)/16), dim3(16,16)>>>(
                                    act[cur], dummyW, act[cur^1], batch);
                                cur ^= 1;
                            }
                        }
                    }
                }
                CK(cudaEventRecord(ev1));
                CK(cudaEventSynchronize(ev1));
                float ms = 0.f;
                CK(cudaEventElapsedTime(&ms, ev0, ev1));
                if (iter > 0) best = std::min(best, (double)ms);
            }
            resultMs[arm][bi] = best;
        }
    }

    // ---- report ----
    printf("\n=== Courier emulation: time per %d layer-steps (ms, best of 3) ===\n", L*T);
    printf("%-9s", "batch");
    for (int arm = 0; arm < 3; arm++) printf(" %10s", armName[arm]);
    printf("   native/base  mediated/native\n");
    for (int bi = 0; bi < 4; bi++) {
        printf("%-9d", batches[bi]);
        for (int arm = 0; arm < 3; arm++) printf(" %10.2f", resultMs[arm][bi]);
        printf("   %8.2f      %8.2f\n",
               resultMs[1][bi] / resultMs[0][bi],
               resultMs[2][bi] / resultMs[1][bi]);
    }
    printf("\nInterpretation:\n");
    printf("  native/base     >1 = what zero-copy movement costs today\n");
    printf("  mediated/native >1 = the price of the Courier Principle (A4)\n");
    printf("  Thesis predicts: mediated/native largest at batch=1, ~1.0 at 512.\n");
    return 0;
}
