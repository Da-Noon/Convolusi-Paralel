// Compile : nvcc -O2 conv2d.cu -o conv2d
// Run     : ./conv2d [lebar tinggi] [ukuran]
//           ./conv2d                  (default: 3840x2160, filter 5x5)
//           ./conv2d 1920 1080        (resolusi lain, filter 5x5)
//           ./conv2d 3840 2160 9      (resolusi + filter 9x9)
//           ./conv2d 3840 2160 15     (resolusi + filter 15x15)
//           ./conv2d 15               (resolusi default, filter 15x15)
// Ukuran  : bilangan ganjil 3..31. "9" dan "9x9" sama-sama diterima.
#include <cstdio>
#include <cstdlib>
#include <cmath>
#include <cctype>
#include <cuda_runtime.h>

// Timer CPU tanpa <chrono>
#ifdef _WIN32
#define NOMINMAX
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
static double now_ms() {
    LARGE_INTEGER f, c;
    QueryPerformanceFrequency(&f);
    QueryPerformanceCounter(&c);
    return 1000.0 * (double)c.QuadPart / (double)f.QuadPart;
}
#else
#include <time.h>
static double now_ms() {
    timespec t; clock_gettime(CLOCK_MONOTONIC, &t);
    return t.tv_sec * 1e3 + t.tv_nsec / 1e6;
}
#endif

// NVTX opsional: aktif hanya jika dicompile dengan -DUSE_NVTX
#ifdef USE_NVTX
#include <nvtx3/nvToolsExt.h>
#else
#define nvtxRangePushA(x) ((void)0)
#define nvtxRangePop()    ((void)0)
#endif

#define MAX_K 31                // ukuran filter maksimum (31x31)
#define TILE  16                // 1 block = 16x16 = 256 thread
#define ITER  20                // jumlah pengulangan kernel untuk rata-rata waktu

#define CHECK(call) do { cudaError_t e = (call); if (e != cudaSuccess) { \
    printf("CUDA error: %s (%s:%d)\n", cudaGetErrorString(e), __FILE__, __LINE__); exit(1); } } while (0)

__constant__ float d_filter[MAX_K * MAX_K];  // filter disimpan di constant memory GPU

__host__ __device__ inline int clampi(int v, int lo, int hi) {
    return v < lo ? lo : (v > hi ? hi : v);  // tepi gambar: piksel terdekat dipakai ulang
}

// Filter Gaussian blur K x K dari koefisien binomial (K=5 -> {1,4,6,4,1}/16, sama seperti sebelumnya)
static void build_gaussian(int K, float* f) {
    double b[MAX_K], c = 1.0, sum = 0.0;
    for (int i = 0; i < K; i++) {
        b[i] = c; sum += c;
        c = c * (K - 1 - i) / (i + 1);
    }
    for (int i = 0; i < K; i++)
        for (int j = 0; j < K; j++)
            f[i * K + j] = (float)((b[i] / sum) * (b[j] / sum));
}

// ---------------- 1. CPU Serial ----------------
void conv2d_cpu(const float* in, float* out, const float* f, int W, int H, int R) {
    const int K = 2 * R + 1;
    for (int y = 0; y < H; y++)
        for (int x = 0; x < W; x++) {
            float s = 0.0f;
            for (int i = -R; i <= R; i++)
                for (int j = -R; j <= R; j++)
                    s += in[clampi(y + i, 0, H - 1) * W + clampi(x + j, 0, W - 1)] * f[(i + R) * K + (j + R)];
            out[y * W + x] = s;
        }
}

// ---------------- 2. CUDA Naive : 1 thread = 1 piksel, baca langsung dari global memory ----------------
__global__ void conv2d_naive_kernel(const float* in, float* out, int W, int H, int R) {
    const int K = 2 * R + 1;
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= W || y >= H) return;

    float s = 0.0f;
    for (int i = -R; i <= R; i++)
        for (int j = -R; j <= R; j++)
            s += in[clampi(y + i, 0, H - 1) * W + clampi(x + j, 0, W - 1)] * d_filter[(i + R) * K + (j + R)];
    out[y * W + x] = s;
}

// ---------------- 3. CUDA Tiled : salin tile + halo ke shared memory dulu, baru hitung ----------------
// Ukuran tile (TILE + 2R)^2 tergantung R, jadi shared memory dialokasikan dinamis saat launch.
__global__ void conv2d_tiled_kernel(const float* in, float* out, int W, int H, int R) {
    extern __shared__ float tile[];
    const int K = 2 * R + 1;
    const int SH = TILE + 2 * R;             // lebar tile + halo
    int tx = threadIdx.x, ty = threadIdx.y;
    int x0 = blockIdx.x * TILE - R;          // pojok kiri-atas tile (termasuk halo)
    int y0 = blockIdx.y * TILE - R;

    // Fase 1: 256 thread bekerja sama menyalin SH x SH piksel dari global -> shared
    for (int i = ty; i < SH; i += TILE)
        for (int j = tx; j < SH; j += TILE)
            tile[i * SH + j] = in[clampi(y0 + i, 0, H - 1) * W + clampi(x0 + j, 0, W - 1)];
    __syncthreads();                         // tunggu sampai seluruh tile selesai disalin

    // Fase 2: hitung konvolusi, semua bacaan dari shared memory
    int x = blockIdx.x * TILE + tx;
    int y = blockIdx.y * TILE + ty;
    if (x < W && y < H) {
        float s = 0.0f;
        for (int i = 0; i < K; i++)
            for (int j = 0; j < K; j++)
                s += tile[(ty + i) * SH + (tx + j)] * d_filter[i * K + j];
        out[y * W + x] = s;
    }
}

float max_error(const float* a, const float* b, int n) {
    float m = 0.0f;
    for (int i = 0; i < n; i++) m = fmaxf(m, fabsf(a[i] - b[i]));
    return m;
}

int main(int argc, char** argv) {
    // ----- Baca argumen: [lebar tinggi] [ukuran] -----
    int W = 3840, H = 2160, K = 5;
    if (argc > 2) {
        W = atoi(argv[1]);
        H = atoi(argv[2]);
        if (argc > 3) K = atoi(argv[3]);            
    }
    else if (argc == 2) {
        K = atoi(argv[1]);                          
    }

    if (W <= 0 || H <= 0) {
        printf("Resolusi tidak valid: %d x %d\n", W, H);
        printf("Pemakaian : %s [lebar tinggi] [ukuran]   contoh: %s 3840 2160 9\n", argv[0], argv[0]);
        return 1;
    }
    if (K < 3 || K > MAX_K || K % 2 == 0) {
        printf("Ukuran filter harus bilangan ganjil antara 3 dan %d (diberikan: %d)\n", MAX_K, K);
        printf("Pemakaian : %s [lebar tinggi] [ukuran]   contoh: %s 3840 2160 9\n", argv[0], argv[0]);
        return 1;
    }
    const int R = K / 2;

    int N = W * H;
    size_t bytes = (size_t)N * sizeof(float);
    printf("Ukuran gambar : %d x %d (%d piksel), filter %dx%d\n\n", W, H, N, K, K);

    float* h_in = (float*)malloc(bytes);
    float* h_cpu = (float*)malloc(bytes);
    float* h_gpu = (float*)malloc(bytes);
    srand(42);
    for (int i = 0; i < N; i++) h_in[i] = (float)(rand() % 256);   // gambar grayscale 0..255

    float h_filter[MAX_K * MAX_K];
    build_gaussian(K, h_filter);                                    // Gaussian blur K x K

    // ----- 1. CPU Serial -----
    nvtxRangePushA("CPU Serial");
    double t0 = now_ms();
    conv2d_cpu(h_in, h_cpu, h_filter, W, H, R);
    double cpu_ms = now_ms() - t0;
    nvtxRangePop();

    // ----- Siapkan GPU -----
    float* d_in, * d_out;
    cudaEvent_t start, stop;
    float ms, h2d_ms, d2h_ms, naive_ms, tiled_ms;
    CHECK(cudaEventCreate(&start));
    CHECK(cudaEventCreate(&stop));

    CHECK(cudaMalloc(&d_in, bytes));                                  
    CHECK(cudaMalloc(&d_out, bytes));
    CHECK(cudaMemcpyToSymbol(d_filter, h_filter, (size_t)K * K * sizeof(float)));

    nvtxRangePushA("H2D Copy");
    cudaEventRecord(start);
    CHECK(cudaMemcpy(d_in, h_in, bytes, cudaMemcpyHostToDevice));   // RAM -> VRAM lewat PCIe
    cudaEventRecord(stop); cudaEventSynchronize(stop);
    cudaEventElapsedTime(&h2d_ms, start, stop);
    nvtxRangePop();

    dim3 block(TILE, TILE);
    dim3 grid((W + TILE - 1) / TILE, (H + TILE - 1) / TILE);
    size_t shBytes = (size_t)(TILE + 2 * R) * (TILE + 2 * R) * sizeof(float);   // shared memory per block

    // Warm-up (launch pertama biasanya lebih lambat)
    conv2d_naive_kernel << <grid, block >> > (d_in, d_out, W, H, R);
    conv2d_tiled_kernel << <grid, block, shBytes >> > (d_in, d_out, W, H, R);
    CHECK(cudaDeviceSynchronize());

    // ----- 2. CUDA Naive -----
    nvtxRangePushA("CUDA Naive");
    cudaEventRecord(start);
    for (int it = 0; it < ITER; it++)
        conv2d_naive_kernel << <grid, block >> > (d_in, d_out, W, H, R);
    cudaEventRecord(stop); cudaEventSynchronize(stop);
    cudaEventElapsedTime(&ms, start, stop);
    naive_ms = ms / ITER;
    nvtxRangePop();
    CHECK(cudaGetLastError());
    CHECK(cudaMemcpy(h_gpu, d_out, bytes, cudaMemcpyDeviceToHost));
    float err_naive = max_error(h_cpu, h_gpu, N);

    // ----- 3. CUDA Tiled -----
    CHECK(cudaMemset(d_out, 0, bytes));
    nvtxRangePushA("CUDA Tiled");
    cudaEventRecord(start);
    for (int it = 0; it < ITER; it++)
        conv2d_tiled_kernel << <grid, block, shBytes >> > (d_in, d_out, W, H, R);
    cudaEventRecord(stop); cudaEventSynchronize(stop);
    cudaEventElapsedTime(&ms, start, stop);
    tiled_ms = ms / ITER;
    nvtxRangePop();
    CHECK(cudaGetLastError());

    nvtxRangePushA("D2H Copy");
    cudaEventRecord(start);
    CHECK(cudaMemcpy(h_gpu, d_out, bytes, cudaMemcpyDeviceToHost));  // VRAM -> RAM
    cudaEventRecord(stop); cudaEventSynchronize(stop);
    cudaEventElapsedTime(&d2h_ms, start, stop);
    nvtxRangePop();
    float err_tiled = max_error(h_cpu, h_gpu, N);

    // ----- Hasil -----
    printf("%-14s %12s %12s %10s\n", "Versi", "Waktu (ms)", "Speedup", "Max Error");
    printf("%-14s %12.3f %12s %10s\n", "CPU Serial", cpu_ms, "1.00x", "-");
    printf("%-14s %12.3f %11.2fx %10.2e\n", "CUDA Naive", naive_ms, cpu_ms / naive_ms, err_naive);
    printf("%-14s %12.3f %11.2fx %10.2e\n", "CUDA Tiled", tiled_ms, cpu_ms / tiled_ms, err_tiled);
    printf("\nTransfer H2D : %.3f ms | Transfer D2H : %.3f ms\n", h2d_ms, d2h_ms);
    printf("Tiled vs Naive : %.2fx lebih cepat\n", naive_ms / tiled_ms);
    printf("Total GPU Tiled (H2D + kernel + D2H) : %.3f ms -> speedup end-to-end %.2fx\n",
        h2d_ms + tiled_ms + d2h_ms, cpu_ms / (h2d_ms + tiled_ms + d2h_ms));
    printf("Hasil benar? %s\n", (err_naive < 1e-3f && err_tiled < 1e-3f) ? "YA" : "TIDAK");

    cudaFree(d_in); cudaFree(d_out);
    cudaEventDestroy(start); cudaEventDestroy(stop);
    free(h_in); free(h_cpu); free(h_gpu);
    return 0;
}