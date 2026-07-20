cmake_minimum_required(VERSION 3.18)
project(rope_swiglu_kernels LANGUAGES CXX CUDA)

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CUDA_STANDARD 17)

find_package(Torch REQUIRED)
find_package(pybind11 REQUIRED)

set(CMAKE_CUDA_ARCHITECTURES 80 86 89 90)

add_library(rope_swiglu_kernels SHARED
    csrc/rope.cu
    csrc/rmsnorm.cu
    csrc/swiglu.cu
    csrc/bindings.cpp
)

target_include_directories(rope_swiglu_kernels PRIVATE ${TORCH_INCLUDE_DIRS})
target_link_libraries(rope_swiglu_kernels PRIVATE ${TORCH_LIBRARIES} pybind11::module)
target_compile_options(rope_swiglu_kernels PRIVATE
    $<$<COMPILE_LANGUAGE:CUDA>:--use_fast_math -O3>
)
set_target_properties(rope_swiglu_kernels PROPERTIES
    PREFIX ""
    SUFFIX "${PYTHON_MODULE_EXTENSION}"
)
