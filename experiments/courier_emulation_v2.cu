// courier_emulation_v2.cu — Courier emulation harness v2 (sharpens A4 measurement)
//
// Changes from v1:
//   1. Compute via cuBLAS (baseline reaches near-peak; memory effects dominate).
//   2. Stream-ordered request path: the routing index crosses on a copy
//      stream with event sync (no per-step cudaDeviceSynchronize).
//   3. Fairness: ALL arms copy the 8-byte routing index to the host before
//      issuing the GEMM (cuBLAS needs the weight pointer host-side). The
//      architectural difference measured is unchanged: NATIVE reads the pool
//      directly; MEDIATED reads only the staged parcel.
//
// Arms and interpretation identical to v1 — see its header. Simplifications
// (batch-level routing, host-code courier, mapped-memory reads) still apply.
//
// Compile: nvcc -O2 -arch=sm_89 -o courier2 courier_emulation_v2.cu -lcublas

#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <algorithm>
#include <cuda_runtime.h>
#include <cublas_v2.h>

#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { \
    printf("FATAL %s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(e_)); \
    exit(1); } } while (0)
#define CKB(x) do { cublasStatus_t s_ = (x); if (s_ != CUBLAS_STATUS_SUCCESS) { \
    printf("FATAL %s:%d: cuBLAS status %d\n", __FILE__, __LINE__, (int)s_); \
    exit(1); } } while (0)

static const int D = 1024;      // expert = 4 MB
static const int K = 2;
static const int L = 4;
static const int T = 8;
static int       E = 256;

// routing kernels (unchanged from v1)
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
__global__ void router_reduce(const float* scores, float* out, int batch, int E_) {
    int e = blockIdx.x * blockDim.x + threadIdx.x;
    if (e >= E_) return;
    float s = 0.f;
    for (int t = 0; t < batch; t++) s += scores[(size_t)t * E_ + e];
    out[e] = s;
}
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

enum Arm { BASELINE = 0, NATIVE = 1, MEDIATED = 2 };
static const char* armName[] = { "BASELINE", "NATIVE  ", "MEDIATED" };

int main() {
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
        poolHost[i] = 0.5f + 0.001f * (float)(i % 7);

    float *stageHost[2], *stageDev[2];
    size_t stageBytes = (size_t)K * D * D * sizeof(float);
    for (int b = 0; b < 2; b++) {
        CK(cudaHostAlloc(&stageHost[b], stageBytes, cudaHostAllocMapped));
        CK(cudaHostGetDevicePointer(&stageDev[b], stageHost[b], 0));
    }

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

    int* idxHostPinned;
    CK(cudaHostAlloc(&idxHostPinned, K * sizeof(int), cudaHostAllocDefault));

    float* actInit = (float*)malloc((size_t)maxBatch * D * sizeof(float));
    for (size_t i = 0; i < (size_t)maxBatch * D; i++)
        actInit[i] = 0.01f * (float)((i * 13) % 5);

    // streams and events
    cudaStream_t sMain, sCopy;
    CK(cudaStreamCreate(&sMain)); CK(cudaStreamCreate(&sCopy));
    cudaEvent_t ev0, ev1, routeDone, idxReady, bufFree[2], staged[2];
    CK(cudaEventCreate(&ev0)); CK(cudaEventCreate(&ev1));
    CK(cudaEventCreateWithFlags(&routeDone, cudaEventDisableTiming));
    CK(cudaEventCreateWithFlags(&idxReady, cudaEventDisableTiming));
    for (int b = 0; b < 2; b++) {
        CK(cudaEventCreateWithFlags(&bufFree[b], cudaEventDisableTiming));
        CK(cudaEventCreateWithFlags(&staged[b], cudaEventDisableTiming));
        CK(cudaEventRecord(bufFree[b], sMain));
    }

    cublasHandle_t blas;
    CKB(cublasCreate(&blas));
    CKB(cublasSetStream(blas, sMain));
    const float alpha = 1.0f, beta = 0.0f;

    int batches[] = {1, 8, 64, 512};
    double resultMs[3][4];

    for (int arm = 0; arm < 3; arm++) {
        for (int bi = 0; bi < 4; bi++) {
            int batch = batches[bi];
            double best = 1e30;
            for (int iter = 0; iter < 4; iter++) {
                CK(cudaMemcpyAsync(act[0], actInit,
                                   (size_t)batch * D * sizeof(float),
                                   cudaMemcpyHostToDevice, sMain));
                CK(cudaEventRecord(ev0, sMain));
                int cur = 0, step = 0;
                for (int l = 0; l < L; l++) {
                    for (int t = 0; t < T; t++, step++) {
                        router_scores<<<dim3((E+255)/256, batch), 256, 0, sMain>>>(
                            act[cur], R, scores, batch, E);
                        router_reduce<<<(E+255)/256, 256, 0, sMain>>>(
                            scores, scoreSum, batch, E);
                        topk2<<<1, 1, 0, sMain>>>(scoreSum, idxDev, E);

                        // request: idx crosses to the host (all arms, for fairness)
                        CK(cudaEventRecord(routeDone, sMain));
                        CK(cudaStreamWaitEvent(sCopy, routeDone, 0));
                        CK(cudaMemcpyAsync(idxHostPinned, idxDev, K * sizeof(int),
                                           cudaMemcpyDeviceToHost, sCopy));
                        CK(cudaEventRecord(idxReady, sCopy));
                        CK(cudaEventSynchronize(idxReady));   // wait the REQUEST only

                        for (int kk = 0; kk < K; kk++) {
                            const float* W;
                            if (arm == MEDIATED) {
                                int p = step & 1;
                                if (kk == 0) {
                                    if (step >= 2) CK(cudaEventSynchronize(bufFree[p]));
                                    memcpy(stageHost[p],
                                           poolHost + (size_t)idxHostPinned[0] * D * D,
                                           (size_t)D * D * sizeof(float));
                                    memcpy(stageHost[p] + (size_t)D * D,
                                           poolHost + (size_t)idxHostPinned[1] * D * D,
                                           (size_t)D * D * sizeof(float));
                                    CK(cudaEventRecord(staged[p], sMain));
                                    CK(cudaStreamWaitEvent(sMain, staged[p], 0));
                                }
                                W = stageDev[p] + (size_t)kk * D * D;
                            } else if (arm == NATIVE) {
                                W = poolDev + (size_t)idxHostPinned[kk] * D * D;
                            } else {
                                W = dummyW;
                            }
                            // C(batch x D) = A(batch x D) x W(D x D), row-major
                            CKB(cublasSgemm(blas, CUBLAS_OP_N, CUBLAS_OP_N,
                                            D, batch, D,
                                            &alpha, W, D, act[cur], D,
                                            &beta, act[cur^1], D));
                            cur ^= 1;
                        }
                        if (arm == MEDIATED)
                            CK(cudaEventRecord(bufFree[step & 1], sMain));
                    }
                }
                CK(cudaEventRecord(ev1, sMain));
                CK(cudaEventSynchronize(ev1));
                float ms = 0.f;
                CK(cudaEventElapsedTime(&ms, ev0, ev1));
                if (iter > 0) best = std::min(best, (double)ms);
            }
            resultMs[arm][bi] = best;
        }
    }

    printf("\n=== Courier emulation v2: time per %d layer-steps (ms, best of 3) ===\n", L*T);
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
    cublasDestroy(blas);
    return 0;
}
