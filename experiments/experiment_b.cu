// experiment_b.cu — Experiment B (final): "Convention does not constrain the machine"
// Tests the paper's 1.2/3.4 claim: kind/placement information in host software
// is advisory and is not enforced by hardware at the launch boundary.
// Every result is a finding — report the complete output, either way.

#include <cstdio>
#include <cuda_runtime.h>

static void report(const char* what, cudaError_t e) {
    printf("  %-50s -> %s\n", what, cudaGetErrorString(e));
}

__global__ void touch(float* p, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) p[i] = p[i] * 1.0001f + 1.0f;
}

// A simulated "annotated pointer": a kind CLAIM travelling with a raw address.
// This is what cuda::annotated_ptr amounts to at kernel-launch time.
struct ClaimedPtr { int claimed_kind; float* p; };

__global__ void use_claimed(ClaimedPtr c, float* out) {
    out[0] = c.p[threadIdx.x];  // dereferences the address only;
}                               // the claim is invisible to the hardware

// Read a device buffer back and verify every element equals `expected`.
static int verify(const char* label, float* d, float* hCheck, size_t bytes,
                  int n, float expected) {
    cudaMemcpy(hCheck, d, bytes, cudaMemcpyDeviceToHost);
    int bad = -1;
    for (int i = 0; i < n; i++) if (hCheck[i] != expected) { bad = i; break; }
    if (bad < 0) printf("  %-50s -> CORRECT (all %d elements == %g)\n",
                        label, n, expected);
    else         printf("  %-50s -> WRONG (element %d == %g, expected %g)\n",
                        label, bad, hCheck[bad], expected);
    return bad < 0;
}

int main() {
    cudaDeviceProp prop;
    cudaGetDeviceProperties(&prop, 0);
    printf("B0: device = %s (CC %d.%d), L2 = %d KB, max persisting L2 = %d KB\n",
           prop.name, prop.major, prop.minor,
           prop.l2CacheSize / 1024, prop.persistingL2CacheMaxSize / 1024);

    const int n = 1 << 20;                     // 4 MB of floats
    const size_t bytes = n * sizeof(float);

    float *dA, *dB, *dOut, *hPinned, *hCheck;
    cudaMalloc(&dA, bytes); cudaMalloc(&dB, bytes); cudaMalloc(&dOut, bytes);
    cudaHostAlloc(&hPinned, bytes, cudaHostAllocDefault);
    cudaHostAlloc(&hCheck, bytes, cudaHostAllocDefault);
    for (int i = 0; i < n; i++) hPinned[i] = 1.0f;
    cudaMemcpy(dA, hPinned, bytes, cudaMemcpyHostToDevice);
    cudaMemcpy(dB, hPinned, bytes, cudaMemcpyHostToDevice);

    printf("\nB1: does the launch protocol carry a kind?\n");
    ClaimedPtr c; c.claimed_kind = 999;  // nonsense claim, e.g. "SHARED"
    c.p = dA;                            // but the memory is actually GLOBAL
    use_claimed<<<1, 32>>>(c, dOut);
    report("launch with nonsense kind-claim, global pointer", cudaDeviceSynchronize());
    verify("kernel really ran (dOut[0] read from dA)", dOut, hCheck,
           32 * sizeof(float), 32, 1.0f);

    printf("\nB3: are cache-policy hints enforced?\n");
    cudaDeviceSetLimit(cudaLimitPersistingL2CacheSize,
                       prop.persistingL2CacheMaxSize);
    cudaStream_t s; cudaStreamCreate(&s);
    cudaStreamAttrValue attr = {};
    size_t win = prop.accessPolicyMaxWindowSize;
    if (win == 0) win = prop.persistingL2CacheMaxSize / 2;
    attr.accessPolicyWindow.base_ptr = dA;   // declare persisting window on A...
    attr.accessPolicyWindow.num_bytes = win;
    attr.accessPolicyWindow.hitRatio = 1.0f;
    attr.accessPolicyWindow.hitProp = cudaAccessPropertyPersisting;
    attr.accessPolicyWindow.missProp = cudaAccessPropertyStreaming;
    report("set persisting-L2 window on region A",
           cudaStreamSetAttribute(s, cudaStreamAttributeAccessPolicyWindow, &attr));
    touch<<<(n + 255) / 256, 256, 0, s>>>(dB, n); // ...but touch only region B
    report("kernel that ignores the window (touches B only)", cudaDeviceSynchronize());

    printf("\nB2a: transfer-kind declared WRONG on purpose, with data check.\n");
    cudaMemset(dB, 0xFF, bytes);             // poison: dB = garbage
    cudaError_t e1 = cudaMemcpyAsync(dB, hPinned, bytes,
                                     cudaMemcpyDeviceToDevice /* wrong: really H->D */, s);
    report("async copy H->D declared as D->D", e1);
    report("sync after wrong-kind copy", cudaDeviceSynchronize());
    verify("wrong-kind copy delivered correct data?", dB, hCheck, bytes, n, 1.0f);

    printf("\nB2b: control — same copy with cudaMemcpyDefault, with data check.\n");
    cudaMemset(dB, 0xFF, bytes);             // poison again
    cudaError_t e2 = cudaMemcpyAsync(dB, hPinned, bytes, cudaMemcpyDefault, s);
    report("async copy H->D declared as Default", e2);
    report("sync after default-kind copy", cudaDeviceSynchronize());
    verify("default-kind copy delivered correct data?", dB, hCheck, bytes, n, 1.0f);

    cudaFree(dA); cudaFree(dB); cudaFree(dOut);
    cudaFreeHost(hPinned); cudaFreeHost(hCheck);
    printf("\nDone.\n");
    return 0;
}
