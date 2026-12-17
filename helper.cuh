#ifndef FLUID_DYNAMICS_GPU_HELPER_H
#define FLUID_DYNAMICS_GPU_HELPER_H

#define HD __device__ __host__
#define IX(i, j) ((i) + (N + 2) * (j))
#define SWAP(x0, x) {float* temp = x0; x0 = x; x = temp;}
#define N 256
#include <fstream>

__global__ void update(float* v_prev, float* dens_prev)
{
    int cx = N / 2;
    int cy = N - 10;
    for (int i = cx - 4; i <= cx + 4; i++) {
        for (int j = cy - 4; j <= cy + 4; j++) {
            v_prev[IX(i, j)] = -15.0f;    // Push fluid upward
            dens_prev[IX(i, j)] = 10.0f;  // Optional: continuously emit smoke
        }
    }
}

__global__ void set_bnd_step(int b, float* x)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x + 1;

    x[IX(0, i)] = b == 1 ? -x[IX(1, i)] : x[IX(1, i)];
    x[IX(N+1, i)] = b == 1 ? -x[IX(N, i)] : x[IX(N, i)];
    x[IX(i, 0)] = b == 2 ? -x[IX(i, 1)] : x[IX(i, 1)];
    x[IX(i, N+1)] = b == 2 ? -x[IX(i, N)] : x[IX(i, N)];
}

__global__ void set_bnd_fixed(float* x)
{
    x[IX(0, 0)] = 0.5 * (x[IX(1, 0)] + x[IX(0, 1)]);
    x[IX(0, N+1)] = 0.5 * (x[IX(1, N+1)] + x[IX(0, N)]);
    x[IX(N+1, 0)] = 0.5 * (x[IX(N, 0)] + x[IX(N+1, 1)]);
    x[IX(N+1, N+1)] = 0.5 * (x[IX(N, N+1)] + x[IX(N+1, N)]);
}

__host__ void set_bnd(int b, float* x) {
    int blockSize = N;
    int gridSize = (N + blockSize - 1) / blockSize;
    set_bnd_step<<<gridSize, blockSize>>>(b, x);
    set_bnd_fixed<<<1, 1>>>(x);
}

__global__ void add_source(float* x_arr, float* s, float dt) {
    int x = blockIdx.x * blockDim.x + threadIdx.x;
    int y = blockIdx.y * blockDim.y + threadIdx.y;
    if (x >= N + 2 || y >= N + 2) return;

    int idx = y * (N+2) + x;
    x_arr[idx] += dt * s[idx];
}

__host__ void saveToPPM(const std::vector<float>& data, int width, int height, const std::string& filename) {
    std::ofstream file(filename);
    if (!file) return;

    file << "P3\n" << width << " " << height << "\n255\n";

    for (int i = 0; i < width * height; ++i) {
        float clamped = fminf(fmaxf(data[i], 0.0f), 1.0f);
        int val = static_cast<int>(clamped * 255.0f + 0.5f);
        file << val << " " << val << " " << val << "\n";
    }
}

__global__ void clear(float* x0, float* u0, float* v0)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int j = blockIdx.y * blockDim.y + threadIdx.y;
    if (i >= N + 2 || j >= N + 2) return;
    int idx = j * (N+2) + i;

    x0[idx] = 0.0f;
    u0[idx] = 0.0f;
    v0[idx] = 0.0f;
}

#endif //FLUID_DYNAMICS_GPU_HELPER_H