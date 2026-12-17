#include <iostream>
#include <vector>
#include <chrono>
#define SDL_MAIN_HANDLED
// #include <glad/glad.h>
// #include <SDL2/SDL.h>

#include "density.cuh"
#include "helper.cuh"
#include "velocity.cuh"


int main()
{
    float dt = 0.1;
    float visc = 0.0001;
    float diff = 0.0001;

    dim3 block(16, 16);
    dim3 grid(((N+2) + block.x - 1) / block.x, ((N+2) + block.y - 1) / block.y);

    int size = (N+2) * (N+2);

    std::vector<float> x(size);
    std::fill(x.begin(), x.end(), 0.0f);
    // saveToPPM(x, N+2, N+2, "out.ppm");

    float* x_ptr;
    cudaMalloc(&x_ptr, size * sizeof(float));
    cudaMemcpy(x_ptr, x.data(), size * sizeof(float), cudaMemcpyHostToDevice);

    std::vector<float> x0(size);
    std::fill(x0.begin(), x0.end(), 0.0f);

    // for (int i = 100; i < 150; i++)
    // {
    //     for (int j = 100; j < 150; j++)
    //     {
    //         x0[i * (N+2) + j] = 10.0f;
    //     }
    // }

    float* x0_ptr;
    cudaMalloc(&x0_ptr, size * sizeof(float));
    cudaMemcpy(x0_ptr, x0.data(), size * sizeof(float), cudaMemcpyHostToDevice);

    std::vector<float> u(size);
    std::fill(u.begin(), u.end(), 0.0f);
    float* u_ptr;
    cudaMalloc(&u_ptr, size * sizeof(float));
    cudaMemcpy(u_ptr, u.data(), size * sizeof(float), cudaMemcpyHostToDevice);

    std::vector<float> v(size);
    std::fill(v.begin(), v.end(), 0.0f);
    float* v_ptr;
    cudaMalloc(&v_ptr, size * sizeof(float));
    cudaMemcpy(v_ptr, v.data(), size * sizeof(float), cudaMemcpyHostToDevice);

    std::vector<float> u0(size);
    std::fill(u0.begin(), u0.end(), 0.0f);
    float* u0_ptr;
    cudaMalloc(&u0_ptr, size * sizeof(float));
    cudaMemcpy(u0_ptr, u0.data(), size * sizeof(float), cudaMemcpyHostToDevice);

    std::vector<float> v0(size);
    std::fill(v0.begin(), v0.end(), 0.0f);
    float* v0_ptr;
    cudaMalloc(&v0_ptr, size * sizeof(float));
    cudaMemcpy(v0_ptr, v0.data(), size * sizeof(float), cudaMemcpyHostToDevice);

    cudaDeviceSynchronize();
    auto cpu_start = std::chrono::high_resolution_clock::now();

    for (int i = 0; i < 100; i++)
    {
        update<<<1, 1>>>(v0_ptr, x0_ptr);
        vel_step(u_ptr, v_ptr, u0_ptr, v0_ptr, visc, dt, grid, block);
        dense_step(x_ptr, x0_ptr, u_ptr, v_ptr, diff, dt, grid, block);
        clear<<<grid, block>>>(x0_ptr, u0_ptr, v0_ptr);
    }

    cudaDeviceSynchronize();
    auto cpu_end = std::chrono::high_resolution_clock::now();

    std::chrono::duration<double, std::milli> total_wall_ms = cpu_end - cpu_start;

    std::cout << "Execution time taken: " << total_wall_ms.count() << " ms" << std::endl;

    std::vector<float> output(size);
    cudaMemcpy(output.data(), x_ptr, (N+2)*(N+2)*sizeof(float), cudaMemcpyDeviceToHost);
    saveToPPM(output, (N+2), (N+2), "out.ppm");
    return 0;
}

// int main(int argc, char* argv[]) {
//     // 1. Initialize SDL Video
//     if (SDL_Init(SDL_INIT_VIDEO) < 0) {
//         std::cerr << "SDL init failed: " << SDL_GetError() << "\n";
//         return -1;
//     }
//
//     // 2. Set OpenGL 3.3 Core attributes BEFORE creating the window
//     SDL_GL_SetAttribute(SDL_GL_CONTEXT_MAJOR_VERSION, 4);
//     SDL_GL_SetAttribute(SDL_GL_CONTEXT_MINOR_VERSION, 6);
//     SDL_GL_SetAttribute(SDL_GL_CONTEXT_PROFILE_MASK, SDL_GL_CONTEXT_PROFILE_CORE);
//     SDL_GL_SetAttribute(SDL_GL_DOUBLEBUFFER, 1);
//
//     // 3. Create window with SDL_WINDOW_OPENGL flag
//     SDL_Window* window = SDL_CreateWindow(
//         "SDL2 + GLAD + OpenGL",
//         SDL_WINDOWPOS_CENTERED, SDL_WINDOWPOS_CENTERED,
//         800, 600,
//         SDL_WINDOW_OPENGL | SDL_WINDOW_SHOWN
//     );
//
//     if (!window) {
//         std::cerr << "Window creation failed: " << SDL_GetError() << "\n";
//         SDL_Quit();
//         return -1;
//     }
//
//     // 4. Create OpenGL context
//     SDL_GLContext glContext = SDL_GL_CreateContext(window);
//     if (!glContext) {
//         std::cerr << "OpenGL context creation failed: " << SDL_GetError() << "\n";
//         SDL_DestroyWindow(window);
//         SDL_Quit();
//         return -1;
//     }
//
//     // 5. Initialize GLAD using SDL's loader
//     if (!gladLoadGLLoader((GLADloadproc)SDL_GL_GetProcAddress)) {
//         std::cerr << "Failed to initialize GLAD\n";
//         SDL_GL_DeleteContext(glContext);
//         SDL_DestroyWindow(window);
//         SDL_Quit();
//         return -1;
//     }
//
//     std::cout << "OpenGL Version: " << glGetString(GL_VERSION) << "\n";
//
//     // 6. Main render loop
//     bool running = true;
//     SDL_Event event;
//     while (running) {
//         while (SDL_PollEvent(&event)) {
//             if (event.type == SDL_QUIT) {
//                 running = false;
//             }
//         }
//
//         // Clear screen
//         glViewport(0, 0, 800, 600);
//         glClearColor(0.2f, 0.3f, 0.3f, 1.0f);
//         glClear(GL_COLOR_BUFFER_BIT);
//
//         // Swap front and back buffers
//         SDL_GL_SwapWindow(window);
//     }
//
//     // 7. Cleanup
//     SDL_GL_DeleteContext(glContext);
//     SDL_DestroyWindow(window);
//     SDL_Quit();
//     return 0;
// }
