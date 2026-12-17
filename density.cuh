#ifndef FLUID_DYNAMICS_GPU_DENSITY_CUH
#define FLUID_DYNAMICS_GPU_DENSITY_CUH

#include "helper.cuh"

__global__ void diffuse_step(float* x, float* x0, float a){
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int j = blockIdx.y * blockDim.y + threadIdx.y;
    if (i < 1 || i > N || i < 1 || j > N)
        return;
    x[IX(i, j)] = (x0[IX(i, j)] + a * (x[IX(i-1, j)] + x[IX(i+1, j)] + x[IX(i, j-1)] + x[IX(i, j+1)])) / (1+4*a);
}

__host__ void diffuse(int b, float* x, float* x0, float diff, float dt, dim3 grid, dim3 block) {
    float a = dt * diff * N * N;
    for (int k = 0; k < 20; k++) {
        diffuse_step<<<grid, block>>>(x, x0, a);
        set_bnd(b, x);
    }
}

__global__ void advect(float* d, float* d0, float* u, float* v, float dt) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int j = blockIdx.y * blockDim.y + threadIdx.y;

    if (i < 1 || i > N || i < 1 || j > N)
        return;

    int i0, j0, i1, j1;
    float x, y, s0, t0, s1, t1, dt0;

    dt0 = dt*N;

    x = i - dt0 * u[IX(i, j)];
    y = j - dt0 * v[IX(i, j)];

    if (x < 0.5)
        x = 0.5;
    if (x > N + 0.5)
        x = N + 0.5;
    i0 = (int) x;
    i1 = i0 + 1;

    if (y < 0.5)
        y = 0.5;
    if (y > N + 0.5)
        y = N + 0.5;
    j0 = (int) y;
    j1 = j0 + 1;

    s1 = x - i0;
    s0 = 1 - s1;

    t1 = y - j0;
    t0 = 1 - t1;

    d[IX(i, j)] = s0 * (t0 * d0[IX(i0, j0)] + t1 * d0[IX(i0, j1)]) +
        s1 * (t0 * d0[IX(i1, j0)] + t1 * d0[IX(i1, j1)]);
}

__host__ void dense_step(float* x, float* x0, float* u, float* v, float diff, float dt, dim3 grid, dim3 block) {
    add_source<<<grid, block>>>(x, x0, dt);
    SWAP(x0, x);
    diffuse(0, x, x0, diff, dt, grid, block);
    SWAP(x0, x);
    advect<<<grid, block>>>(x, x0, u, v, dt);
    set_bnd(0, x);
}


#endif //FLUID_DYNAMICS_GPU_DENSITY_CUH
