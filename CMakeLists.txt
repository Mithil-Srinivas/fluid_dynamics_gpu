cmake_minimum_required(VERSION 4.4)
project(fluid_dynamics_gpu C CXX CUDA)


set(CMAKE_CUDA_STANDARD 26)

#find_package(SDL2 REQUIRED)
#find_package(OpenGL REQUIRED)
#
#add_library(glad STATIC glad/src/glad.c)
#target_include_directories(glad PUBLIC glad/include)

add_executable(fluid_dynamics_gpu main.cu
        density.cuh
        helper.cuh
        velocity.cuh)

target_compile_options(fluid_dynamics_gpu PRIVATE
        $<$<COMPILE_LANGUAGE:CUDA>:-lineinfo --use_fast_math>
)

set_target_properties(fluid_dynamics_gpu PROPERTIES
        CUDA_SEPARABLE_COMPILATION ON)

#target_link_libraries(${PROJECT_NAME} PRIVATE
#        glad
#        ${SDL2_LIBRARIES}
#        OpenGL::GL
#)
#
#target_link_directories(${PROJECT_NAME} PRIVATE ${SDL2_INCLUDE_DIRS})
