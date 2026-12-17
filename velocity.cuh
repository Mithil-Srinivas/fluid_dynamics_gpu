#ifndef FLUID_DYNAMICS_GPU_VELOCITY_CUH
#define FLUID_DYNAMICS_GPU_VELOCITY_CUH

#include "density.cuh"

__global__ void divergence(float* u, float* v, float* p, float* div, float h)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int j = blockIdx.y * blockDim.y + threadIdx.y;

    if (i < 1 || i > N || i < 1 || j > N)
        return;
    div[IX(i, j)] = -0.5 * h * (u[IX(i + 1, j)] - u[IX(i - 1, j)] + v[IX(i, j + 1)] - v[IX(i, j - 1)]);
    p[IX(i, j)] = 0;
}

__global__ void pressure(float* p, float* div)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int j = blockIdx.y * blockDim.y + threadIdx.y;

    if (i < 1 || i > N || i < 1 || j > N)
        return;
    p[IX(i, j)] = (div[IX(i, j)] + p[IX(i-1, j)] + p[IX(i, j-1)] + p[IX(i+1, j)] + p[IX(i, j+1)])/4;
}

__global__ void velocity(float* u, float* v, float* p, float h)
{
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    int j = blockIdx.y * blockDim.y + threadIdx.y;

    if (i < 1 || i > N || i < 1 || j > N)
        return;
    u[IX(i, j)] -= 0.5 * (p[IX(i + 1, j)] - p[IX(i - 1, j)]) / h;
    v[IX(i, j)] -= 0.5 * (p[IX(i, j + 1)] - p[IX(i, j - 1)]) / h;
}

__host__ void project(float* u, float* v, float* p, float* div, dim3 grid, dim3 block) {
    float h = 1.0 / N;

    divergence<<<grid, block>>>(u, v, p, div, h);

    set_bnd(0, div);
    set_bnd(0, p);

    for (int k = 0; k < 20; k++) {
        pressure<<<grid, block>>>(p, div);
        set_bnd(0, p);
    }

    velocity<<<grid, block>>>(u, v, p, h);

    set_bnd(1, u);
    set_bnd(2, v);
}

__host__ void vel_step(float* u, float* v, float* u0, float* v0, float visc, float dt, dim3 grid, dim3 block) {
    add_source<<<grid, block>>>(u, u0, dt);
    add_source<<<grid, block>>>(v, v0, dt);
    SWAP(u0, u);
    diffuse(1, u, u0, visc, dt, grid, block);
    SWAP(v0, v);
    diffuse(2, v, v0, visc, dt, grid, block);
    project(u, v, u0, v0, grid, block);
    SWAP(u0, u); SWAP(v0, v);
    advect<<<grid, block>>>(u, u0, u0, v0, dt);
    set_bnd(1, u);
    advect<<<grid, block>>>(v, v0, u0, v0, dt);
    set_bnd(2, v);
    project(u, v, u0, v0, grid, block);
}



#endif //FLUID_DYNAMICS_GPU_VELOCITY_CUH
