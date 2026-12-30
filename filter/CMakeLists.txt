cmake_minimum_required(VERSION 3.24)
project(FilmFI VERSION 0.9.13 LANGUAGES CXX CUDA)  # the version of filmfi.ax and of the release (tools/release.ps1)

# For the release ZIP: no paths of this computer in filmfi.ax, neither the development fallbacks
# (SDK and source tree) nor source file and PDB paths.
option(FILMFI_RELEASE "Build for distribution" OFF)

# x64 only: CUDA and TensorRT exist for x64 only. 32-bit players could later be served by a
# 64-bit helper process.
if(NOT CMAKE_SIZEOF_VOID_P EQUAL 8)
    message(FATAL_ERROR "FilmFI is x64 only")
endif()

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_MSVC_RUNTIME_LIBRARY "MultiThreaded$<$<CONFIG:Debug>:Debug>")  # no VC++ redistributable needed

# Release builds keep debug information (PDB next to the binaries) for crash reports.
add_compile_options($<$<AND:$<CONFIG:Release>,$<COMPILE_LANGUAGE:CXX>>:/Zi>)
add_link_options($<$<CONFIG:Release>:/DEBUG> $<$<CONFIG:Release>:/OPT:REF> $<$<CONFIG:Release>:/OPT:ICF>)

if(FILMFI_RELEASE)
    get_filename_component(TRIM_ROOT ${CMAKE_CURRENT_SOURCE_DIR}/.. ABSOLUTE)
    file(TO_NATIVE_PATH "${TRIM_ROOT}/" TRIM_ROOT_NATIVE)
    add_compile_options("$<$<COMPILE_LANGUAGE:CXX>:/d1trimfile:${TRIM_ROOT_NATIVE}>")
    add_link_options(/PDBALTPATH:%_PDB%)
endif()

set(THIRD_PARTY ${CMAKE_CURRENT_SOURCE_DIR}/../third_party)

# DirectShow BaseClasses (Microsoft, MIT), compiled unchanged.
file(GLOB BASECLASSES_SRC ${THIRD_PARTY}/baseclasses/*.cpp)
add_library(baseclasses STATIC ${BASECLASSES_SRC})
target_include_directories(baseclasses PUBLIC ${THIRD_PARTY}/baseclasses)
target_compile_definitions(baseclasses PUBLIC UNICODE _UNICODE
    $<$<CONFIG:Debug>:DEBUG>)
target_compile_options(baseclasses PRIVATE /W0 /permissive)
target_link_libraries(baseclasses PUBLIC strmiids winmm)

# GPU core: CUDA kernels + TensorRT for RTX. Needs the CUDA toolkit (configure with
# -T cuda=<toolkit dir>) and the TensorRT-RTX SDK zip package.
find_package(CUDAToolkit REQUIRED)
set(TENSORRT_ROOT "$ENV{TENSORRT_ROOT}" CACHE PATH "TensorRT-RTX SDK (Windows zip package), e.g. C:/SDK/TensorRT-RTX-1.8")
if(NOT EXISTS "${TENSORRT_ROOT}/include/NvInfer.h")
    message(FATAL_ERROR "TensorRT not found in TENSORRT_ROOT=${TENSORRT_ROOT}")
endif()
# Native code for Turing to Blackwell; no PTX (it would need a driver at least as new as the toolkit).
set(CMAKE_CUDA_ARCHITECTURES 75-real 80-real 86-real 89-real 120-real)
get_filename_component(FILMFI_SOURCE_ROOT ${CMAKE_CURRENT_SOURCE_DIR}/.. ABSOLUTE)

add_library(filmfi_core STATIC
    core/film_core.cpp core/film_core.h
    core/frame_download.cpp core/frame_download.h
    core/kernels.cu core/kernels.h
    core/plane_device.cpp core/plane_device.h
    core/texture_reader.cpp core/texture_reader.h
    core/texture_writer.cpp core/texture_writer.h
    core/trt_engine.cpp core/trt_engine.h
    core/cuda_util.h)
set_target_properties(filmfi_core PROPERTIES CUDA_RUNTIME_LIBRARY Static)
target_include_directories(filmfi_core PUBLIC core)
target_include_directories(filmfi_core SYSTEM PUBLIC ${TENSORRT_ROOT}/include)
target_compile_options(filmfi_core PRIVATE $<$<COMPILE_LANGUAGE:CXX>:/W4>)
target_compile_definitions(filmfi_core PRIVATE NOMINMAX)
target_link_libraries(filmfi_core PUBLIC CUDA::cudart_static d3d11 d3dcompiler dxgi dxguid
    ${TENSORRT_ROOT}/lib/tensorrt_rtx_1_8.lib ${TENSORRT_ROOT}/lib/tensorrt_onnxparser_rtx_1_8.lib)

# Binaries that may load TensorRT: delay loading, so they start without TensorRT (the filter then
# repeats frames) and the DLLs can be loaded from the filter's own folder (see interpolator.cpp).
function(filmfi_delay_load_tensorrt target)
    target_link_options(${target} PRIVATE /DELAYLOAD:tensorrt_rtx_1_8.dll /DELAYLOAD:tensorrt_onnxparser_rtx_1_8.dll)
    target_link_libraries(${target} PRIVATE delayimp)
endfunction()

# Version for the file properties, the property page and the log. Two or three numbers ("0.9", "0.9.1").
set(FILMFI_VERSION_PATCH 0)
if(PROJECT_VERSION_PATCH)
    set(FILMFI_VERSION_PATCH ${PROJECT_VERSION_PATCH})
endif()
configure_file(src/version.h.in ${CMAKE_CURRENT_BINARY_DIR}/generated/version.h)

# Filter code shared by filmfi.ax and the test programs.
add_library(filmfi_filter STATIC
    src/filmfi_filter.cpp src/filmfi_filter.h
    src/side_data.cpp src/side_data.h
    src/native_output.cpp src/native_output.h
    src/build_overlay.cpp src/build_overlay.h
    src/display_rate.cpp src/display_rate.h
    src/gpu_check.cpp src/gpu_check.h
    src/scheduler.cpp src/scheduler.h
    src/clock_sync.cpp src/clock_sync.h
    src/interpolator.cpp src/interpolator.h
    src/policy.cpp src/policy.h
    src/settings.cpp src/settings.h)
target_include_directories(filmfi_filter PUBLIC src ${CMAKE_CURRENT_BINARY_DIR}/generated)
target_link_libraries(filmfi_filter PUBLIC baseclasses user32 gdi32 advapi32 ole32 filmfi_core)
# Development fallbacks when filmfi.ax has no TensorRT DLLs / models next to it.
if(NOT FILMFI_RELEASE)
    target_compile_definitions(filmfi_filter PRIVATE
        FILMFI_TENSORRT_DEV_DIR="${TENSORRT_ROOT}/bin"
        FILMFI_MODELS_DEV_DIR="${FILMFI_SOURCE_ROOT}/models/onnx")
endif()
# BaseClasses headers need the permissive mode; NOMINMAX keeps std::min/std::max usable.
target_compile_options(filmfi_filter PUBLIC /permissive)
target_compile_options(filmfi_filter PRIVATE /W4)
target_compile_definitions(filmfi_filter PUBLIC NOMINMAX)

add_library(filmfi MODULE src/dllmain.cpp src/filmfi.def src/property_page.cpp src/property_page.h src/filmfi.rc src/resource.h)
set_target_properties(filmfi PROPERTIES SUFFIX ".ax" OUTPUT_NAME "filmfi")
target_link_libraries(filmfi PRIVATE filmfi_filter shell32 comctl32)
filmfi_delay_load_tensorrt(filmfi)

add_executable(filmfi_graphtest tools/graphtest.cpp)
target_link_libraries(filmfi_graphtest PRIVATE filmfi_filter ole32 oleaut32 user32 psapi dbghelp)
add_dependencies(filmfi_graphtest filmfi)
filmfi_delay_load_tensorrt(filmfi_graphtest)


add_executable(filmfi_scheduler_test tools/scheduler_test.cpp src/scheduler.cpp src/display_rate.cpp src/clock_sync.cpp)
target_link_libraries(filmfi_scheduler_test PRIVATE user32 dxgi ole32 advapi32)
target_compile_definitions(filmfi_scheduler_test PRIVATE NOMINMAX)

add_executable(filmfi_policy_test tools/policy_test.cpp src/policy.cpp)
target_include_directories(filmfi_policy_test PRIVATE src)
target_link_libraries(filmfi_policy_test PRIVATE filmfi_core)
target_compile_definitions(filmfi_policy_test PRIVATE FILMFI_SOURCE_ROOT="${FILMFI_SOURCE_ROOT}")

add_executable(filmfi_core_test tools/core_test.cpp)
target_link_libraries(filmfi_core_test PRIVATE filmfi_core)
target_compile_definitions(filmfi_core_test PRIVATE FILMFI_SOURCE_ROOT="${FILMFI_SOURCE_ROOT}")
