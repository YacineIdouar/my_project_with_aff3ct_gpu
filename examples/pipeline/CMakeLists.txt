cmake_minimum_required(VERSION 3.18)
cmake_policy(SET CMP0054 NEW)

option(DECODER_CUDA "Enabling Nvidia CUDA of LDPC decoder" OFF)
option(DECODER_HIP "Enabling Nvidia HIP of LDPC decoder" OFF)
option(DECODER_SYCL "Enabling SYCL of LDPC decoder" OFF)
option(DECODER_VULKAN "Enabling Vulkan of LDPC decoder" OFF)

set(PROJECT_LANGUAGES CXX)

# Jetson / Tegra (integrated GPU): socket memory must be HOST, not MANAGED.
if(CMAKE_SYSTEM_NAME STREQUAL "Linux" AND CMAKE_SYSTEM_PROCESSOR MATCHES "aarch64")
    set(TEGRA_MODEL "")
    if(EXISTS "/proc/device-tree/model")
        file(READ "/proc/device-tree/model" TEGRA_MODEL LIMIT 256)
    endif()
    if(EXISTS "/etc/nv_tegra_release" OR TEGRA_MODEL MATCHES "Orin|Xavier|Tegra|Jetson")
        message(WARNING "pipeline - integrated Tegra GPU: fix the socket memory type to HOST "
                        "(StreamPU's SYCL backend uses MANAGED and will crash).")
    endif()
endif()

# ---------------------------------------------------------------------------
# -fsycl must not be a global flag.
#
# It turns on a second, SPIR-V device compilation pass over *every* translation unit it is
# applied to. Any TU that includes aff3ct.hpp transitively pulls in MIPP, and on aarch64 MIPP
# includes <arm_neon.h>: the device target (spir64) has no Neon vector types, so clang aborts
# while mangling them —
#     unexpected Neon vector element type
#     UNREACHABLE executed at .../clang/lib/AST/ItaniumMangle.cpp
# which is what a Jetson Orin AGX build hits on obj-module.
#
# Nothing outside obj-sycl needs the flag at compile time: StreamPU's SYCL headers are all
# guarded by SYCL_LANGUAGE_VERSION, and the SYCL handlers in include/Sycl only forward-declare
# spu::executor::SYCL_executor. obj-sycl gets -fsycl from its own target_compile_options below,
# and the executables get it at link time from their target_link_options, so stripping it here
# loses nothing.
# ---------------------------------------------------------------------------
if(CMAKE_CXX_FLAGS MATCHES "-fsycl")
    string(REGEX REPLACE "-fsycl(-targets=[^ ]*)?" "" CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS}")
    string(STRIP "${CMAKE_CXX_FLAGS}" CMAKE_CXX_FLAGS)
    message(STATUS "pipeline - stripped '-fsycl' from CMAKE_CXX_FLAGS; it is applied per-target "
                   "instead (obj-sycl at compile time, the executables at link time)")
endif()

# ---------------------------------------------------------------------------
# CUDA object library — compiled separately so NVCC flags are isolated
# ---------------------------------------------------------------------------

# Creating the object file for modules
file(GLOB_RECURSE module_source_files ${CMAKE_CURRENT_SOURCE_DIR}/src/Module/*)
add_library(obj-module OBJECT ${module_source_files})
target_include_directories(obj-module PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include/Module/Channel)
target_include_directories(obj-module PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include/Module/Decoder_gpu)
set_target_properties(obj-module PROPERTIES
    POSITION_INDEPENDENT_CODE ON 
)
target_link_libraries(obj-module PUBLIC aff3ct::aff3ct-static-lib)


if(DECODER_CUDA)
    list(APPEND PROJECT_LANGUAGES CUDA)
    file(GLOB_RECURSE cuda_source_files ${CMAKE_CURRENT_SOURCE_DIR}/src/cuda/*)
    add_library(obj-cuda OBJECT ${cuda_source_files})
    target_include_directories(obj-cuda PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include/Cuda)
    set_target_properties(obj-cuda PROPERTIES
        POSITION_INDEPENDENT_CODE ON 
    )
    target_link_libraries(obj-cuda PUBLIC aff3ct::aff3ct-static-lib)

    # --- ADDED: Guard definitions for CUDA targets ---
    target_compile_definitions(obj-cuda PRIVATE DECODER_CUDA)
    target_compile_definitions(obj-module PRIVATE DECODER_CUDA)
endif()


if(DECODER_HIP)
    # The AMD GPU architecture(s) the HIP kernels are compiled for -- required, as StreamPU requires
    # its own HIP_ARCH. Left unset, the compiler embeds code for its default target only (gfx906), and
    # on any other GPU every launch fails with "invalid device function": the runtime finds no code
    # object matching the device. Detection at configure time is no substitute, since on a cluster the
    # machine that builds is often not the one with the GPU. Use the value `rocminfo | grep gfx`
    # prints on the machine that runs, e.g. -DHIP_ARCH=gfx90a, or -DHIP_ARCH="gfx90a;gfx942" to cover
    # several. It should match the HIP_ARCH StreamPU was built with.
    set(HIP_ARCH "" CACHE STRING "AMD GPU architecture(s) for the HIP kernels, e.g. gfx90a or \"gfx90a;gfx942\"")
    if(HIP_ARCH STREQUAL "")
        message(FATAL_ERROR "pipeline - DECODER_HIP needs -DHIP_ARCH=<gfx...>, the architecture of the GPU "
                            "the binary will run on (see `rocminfo | grep gfx` on that machine).")
    endif()

    file(GLOB_RECURSE hip_source_files ${CMAKE_CURRENT_SOURCE_DIR}/src/hip/*)
    # Stated rather than inferred from the .hip extension, as StreamPU does for its own HIP sources:
    # HIP_ARCHITECTURES below only reaches sources compiled as HIP.
    set_source_files_properties(${hip_source_files} PROPERTIES LANGUAGE HIP)
    add_library(obj-hip OBJECT ${hip_source_files})
    target_include_directories(obj-hip PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include)
    # On the target itself, not through CMAKE_HIP_ARCHITECTURES: this target is created before
    # project() enables HIP further down, so it would never pick up the variable.
    set_target_properties(obj-hip PROPERTIES
        POSITION_INDEPENDENT_CODE ON
        HIP_ARCHITECTURES "${HIP_ARCH}"
    )
    target_link_libraries(obj-hip PUBLIC aff3ct::aff3ct-static-lib)
    list(APPEND PROJECT_LANGUAGES HIP)

    # --- ADDED: Guard definitions for HIP targets ---
    target_compile_definitions(obj-hip PRIVATE DECODER_HIP)
    target_compile_definitions(obj-module PRIVATE DECODER_HIP)
endif()


# ---------------------------------------------------------------------------
# SYCL object library — plain C++ compiled with a SYCL-aware compiler.
# Unlike CUDA/HIP, SYCL is not a separate CMake LANGUAGE: the whole
# CMAKE_CXX_COMPILER must already be a SYCL compiler (icpx for oneAPI, or
# acpp/syclcc for AdaptiveCpp), matching how StreamPU itself is configured
# (see SPU_ENABLE_OAPI_SYCL / SPU_ENABLE_ACPP_SYCL in streampu's CMakeLists).
# ---------------------------------------------------------------------------
if(DECODER_SYCL)
    set(SYCL_COMPILER "oneapi" CACHE STRING "SYCL compiler to target: oneapi or acpp")
    set(SYCL_BACKEND "" CACHE STRING "oneAPI -fsycl-targets backend (e.g. nvptx64-nvidia-cuda), required when SYCL_COMPILER=oneapi")

    file(GLOB_RECURSE sycl_source_files ${CMAKE_CURRENT_SOURCE_DIR}/src/sycl/*)
    add_library(obj-sycl OBJECT ${sycl_source_files})
    target_include_directories(obj-sycl PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include)
    set_target_properties(obj-sycl PROPERTIES
        POSITION_INDEPENDENT_CODE ON
    )
    target_link_libraries(obj-sycl PUBLIC aff3ct::aff3ct-static-lib)

    if(SYCL_COMPILER STREQUAL "oneapi")
        if(SYCL_BACKEND STREQUAL "")
            message(FATAL_ERROR "SYCL_BACKEND is needed for the oneAPI SYCL_COMPILER (e.g. -DSYCL_BACKEND=nvptx64-nvidia-cuda)")
        endif()
        # PRIVATE, not PUBLIC: the compile flag must stay on obj-sycl's own sources. PUBLIC would
        # propagate the SPIR-V device pass to every target linking obj-sycl (the executables),
        # whose main*.cpp include aff3ct.hpp -> MIPP -> <arm_neon.h> and would then hit the same
        # aarch64 mangling crash described at the top of this file. The link options stay PUBLIC:
        # linking is where -fsycl is genuinely needed downstream.
        target_compile_options(obj-sycl PRIVATE -fsycl -fsycl-targets=${SYCL_BACKEND})
        target_link_options(obj-sycl PUBLIC -fsycl -fsycl-targets=${SYCL_BACKEND})
    elseif(SYCL_COMPILER STREQUAL "acpp")
        # PRIVATE for the same reason as the oneAPI branch above.
        target_compile_options(obj-sycl PRIVATE --acpp-targets=generic)
        target_link_options(obj-sycl PUBLIC --acpp-targets=generic)
    else()
        message(FATAL_ERROR "Unknown SYCL_COMPILER '${SYCL_COMPILER}': expected 'oneapi' or 'acpp'")
    endif()

    # --- Guard definitions for SYCL targets ---
    target_compile_definitions(obj-sycl PRIVATE DECODER_SYCL)
    target_compile_definitions(obj-module PRIVATE DECODER_SYCL)
endif()

project(pipeline_cpu ${PROJECT_LANGUAGES})

set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)

set(EXECUTABLE_OUTPUT_PATH bin/)

set(CMAKE_THREAD_PREFER_PTHREAD ON)
set(THREADS_PREFER_PTHREAD_FLAG ON)
find_package(Threads REQUIRED)

if(DECODER_VULKAN)
    # StreamPU's exported config links spu::spu-*-lib against Vulkan::Vulkan without calling
    # find_dependency(Vulkan) itself (same issue fixed in aff3ct's own top-level CMakeLists.txt),
    # so Vulkan must be resolved here, before StreamPU/AFF3CT are, or their imported targets fail.
    find_package(Vulkan REQUIRED)
endif()

find_package(cpptrace CONFIG 0.4.1)
find_package(StreamPU REQUIRED)
find_package(AFF3CT  REQUIRED)

if(DECODER_HIP)
    # hipRAND, for the device API of Channel_AWGN_LLR_hiprand_batched (hiprand_kernel.h). Looked for here, after
    # project() has enabled HIP, rather than next to obj-hip: its package config pulls in HIP's own. Only the headers
    # are used -- the device API is header-only on both HIP platforms (rocRAND on AMD, cuRAND on NVIDIA) -- so
    # nothing reaches the link of the executables, which take obj-hip's objects and not its link interface.
    find_package(hiprand CONFIG QUIET HINTS "${CMAKE_HIP_COMPILER_ROCM_ROOT}" "$ENV{ROCM_PATH}" /opt/rocm)
    if(NOT hiprand_FOUND)
        message(FATAL_ERROR "pipeline - DECODER_HIP needs hipRAND (the hipRAND channel, --chn-api HIP_BATCHED): "
                            "install hiprand and rocrand from ROCm, or add their prefix to CMAKE_PREFIX_PATH.")
    endif()
    target_link_libraries(obj-hip PRIVATE hip::hiprand)
endif()

# The copies of StreamPU's adaptors between the CPU and the GPU stages (SPU_GPU_TRANSFER) are counted
# in spu::device_interface::gpu_transfer_stats() since the TidePU branches that have them. Look for it
# in the installed headers, so that an older StreamPU still builds: the copy report then says it has
# nothing (see include/Module/Decoder_gpu/gpu_transfer_report.hpp).
set(HAS_SPU_TRANSFER_STATS OFF)
foreach(spu_target spu::spu-static-lib spu::spu-shared-lib)
    if(TARGET ${spu_target})
        get_target_property(spu_include_dirs ${spu_target} INTERFACE_INCLUDE_DIRECTORIES)
        foreach(spu_include_dir ${spu_include_dirs})
            if(EXISTS "${spu_include_dir}/Device/Gpu_batch.hpp")
                file(STRINGS "${spu_include_dir}/Device/Gpu_batch.hpp" spu_transfer_stats REGEX "gpu_transfer_stats\\(\\)")
                if(spu_transfer_stats)
                    set(HAS_SPU_TRANSFER_STATS ON)
                endif()
            endif()
        endforeach()
    endif()
endforeach()
message(STATUS "StreamPU - Copy costs at the adaptors: ${HAS_SPU_TRANSFER_STATS}")

# The CUDA decoder builds its kernels as one chain and hands it to StreamPU's launch(), which is
# unconditional API now -- there is no per-kernel fallback to probe for, and no compile definition to
# set. --gpu-dispatch chooses how that chain is issued (graph vs one-by-one) through
# SPU_CUDA_DISPATCH_MODE; see include/Module/Decoder_gpu/gpu_dispatch_mode.hpp.

include_directories(${CMAKE_CURRENT_SOURCE_DIR}/include)

# ---------------------------------------------------------------------------
# Vulkan object library — compiles the LDPC compute shaders (.comp) to SPIR-V
# with glslc and embeds them as C++ headers, same pattern StreamPU itself uses
# for the Matmul module's shader (see lib/aff3ct/lib/streampu/CMakeLists.txt).
# ---------------------------------------------------------------------------
if(DECODER_VULKAN)
    find_program(GLSLC_EXECUTABLE glslc HINTS "$ENV{VULKAN_SDK}/bin")
    if(NOT GLSLC_EXECUTABLE)
        message(FATAL_ERROR "pipeline - 'glslc' (Vulkan shader compiler) not found; install the Vulkan SDK "
                            "or make sure 'glslc' is available in the PATH")
    endif()

    set(VULKAN_GENERATED_DIR "${CMAKE_CURRENT_BINARY_DIR}/generated/vulkan")
    set(VULKAN_EMBED_SCRIPT "${CMAKE_CURRENT_SOURCE_DIR}/cmake/embed_spirv.cmake")
    set(VULKAN_SHADER_DIR "${CMAKE_CURRENT_SOURCE_DIR}/src/vulkan/Shaders")
    set(VULKAN_SHADER_NAMES ldpc_clip_channel ldpc_update_cn ldpc_update_vn ldpc_hard_decision
                            awgn_philox
                            # batched modules (Decoder_LDPC_BP_flooding_vulkan_batched, Channel_AWGN_LLR_prng_vulkan_batched)
                            ldpc_clip_channel_batched ldpc_update_cn_batched ldpc_update_vn_batched
                            ldpc_hard_decision_batched philox_counter_step
                            # frame-loop variant of the batched decoder (--dec-api VULKAN_LOOP)
                            ldpc_clip_channel_loop ldpc_update_cn_loop ldpc_update_vn_loop
                            ldpc_hard_decision_loop)
    # .glsl files are not compiled on their own: they are #include'd by the .comp shaders above
    # (GL_GOOGLE_include_directive, resolved by glslc -I). Listed here only so that editing one
    # re-triggers the shaders that include it.
    file(GLOB VULKAN_SHADER_INCLUDES "${VULKAN_SHADER_DIR}/*.glsl")
    set(VULKAN_SHADER_HEADERS "")
    foreach(shader_name ${VULKAN_SHADER_NAMES})
        set(shader_src "${VULKAN_SHADER_DIR}/${shader_name}.comp")
        set(shader_spv "${VULKAN_GENERATED_DIR}/${shader_name}.spv")
        set(shader_header "${VULKAN_GENERATED_DIR}/${shader_name}_spv.hpp")
        add_custom_command(
            OUTPUT "${shader_header}"
            COMMAND ${CMAKE_COMMAND} -E make_directory "${VULKAN_GENERATED_DIR}"
            COMMAND ${GLSLC_EXECUTABLE} -I "${VULKAN_SHADER_DIR}" "${shader_src}" -o "${shader_spv}"
            COMMAND ${CMAKE_COMMAND} -DSPV_FILE=${shader_spv} -DOUT_FILE=${shader_header}
                    -DSYMBOL=${shader_name}_spv -P "${VULKAN_EMBED_SCRIPT}"
            DEPENDS "${shader_src}" "${VULKAN_EMBED_SCRIPT}" ${VULKAN_SHADER_INCLUDES}
            COMMENT "Compiling and embedding Vulkan shader ${shader_name}.comp"
        )
        list(APPEND VULKAN_SHADER_HEADERS "${shader_header}")
    endforeach()
    add_custom_target(pipeline-vulkan-shaders DEPENDS ${VULKAN_SHADER_HEADERS})

    file(GLOB_RECURSE vulkan_source_files ${CMAKE_CURRENT_SOURCE_DIR}/src/vulkan/*.cpp)
    add_library(obj-vulkan OBJECT ${vulkan_source_files})
    target_include_directories(obj-vulkan PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include/Vulkan "${VULKAN_GENERATED_DIR}")
    add_dependencies(obj-vulkan pipeline-vulkan-shaders)
    set_target_properties(obj-vulkan PROPERTIES
        POSITION_INDEPENDENT_CODE ON
    )
    target_link_libraries(obj-vulkan PUBLIC aff3ct::aff3ct-static-lib Vulkan::Vulkan)

    target_compile_definitions(obj-vulkan PRIVATE DECODER_VULKAN)
    target_compile_definitions(obj-module PRIVATE DECODER_VULKAN)
endif()


# ---------------------------------------------------------------------------
# Executable
# ---------------------------------------------------------------------------
set(link-objects $<TARGET_OBJECTS:obj-module>)

if(DECODER_CUDA)
    list(APPEND link-objects $<TARGET_OBJECTS:obj-cuda>)
endif()

if(DECODER_HIP)
    list(APPEND link-objects $<TARGET_OBJECTS:obj-hip>)
endif()

if(DECODER_SYCL)
    list(APPEND link-objects $<TARGET_OBJECTS:obj-sycl>)
endif()

if(DECODER_VULKAN)
    list(APPEND link-objects $<TARGET_OBJECTS:obj-vulkan>)
endif()

add_executable(pipeline_cpu
    ${link-objects}
    ${CMAKE_CURRENT_SOURCE_DIR}/src/main.cpp
)


add_executable(pipeline_gpu
    ${link-objects}
    ${CMAKE_CURRENT_SOURCE_DIR}/src/main_gpu.cpp
)

add_executable(pipeline_6st
    ${link-objects}
    ${CMAKE_CURRENT_SOURCE_DIR}/src/main_6st.cpp
)

target_include_directories(pipeline_cpu PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_include_directories(pipeline_gpu PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include)
target_include_directories(pipeline_6st PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include)

target_link_libraries(pipeline_cpu PRIVATE
    aff3ct::aff3ct-static-lib
    Threads::Threads
)

target_link_libraries(pipeline_gpu PRIVATE
    aff3ct::aff3ct-static-lib
    Threads::Threads
)

target_link_libraries(pipeline_6st PRIVATE
    aff3ct::aff3ct-static-lib
    Threads::Threads
)

# --- ADDED: Guard definitions for the main executable ---
if(DECODER_CUDA)
    target_compile_definitions(pipeline_cpu PRIVATE DECODER_CUDA)
    target_compile_definitions(pipeline_gpu PRIVATE DECODER_CUDA)
    target_compile_definitions(pipeline_6st PRIVATE DECODER_CUDA)
endif()

if(DECODER_HIP)
    target_compile_definitions(pipeline_cpu PRIVATE DECODER_HIP)
    target_compile_definitions(pipeline_gpu PRIVATE DECODER_HIP)
    target_compile_definitions(pipeline_6st PRIVATE DECODER_HIP)
endif()

if(DECODER_SYCL)
    target_compile_definitions(pipeline_cpu PRIVATE DECODER_SYCL)
    target_compile_definitions(pipeline_gpu PRIVATE DECODER_SYCL)
    target_compile_definitions(pipeline_6st PRIVATE DECODER_SYCL)
    target_link_libraries(pipeline_cpu PRIVATE obj-sycl)
    target_link_libraries(pipeline_gpu PRIVATE obj-sycl)
    target_link_libraries(pipeline_6st PRIVATE obj-sycl)
    if(SYCL_COMPILER STREQUAL "oneapi")
        target_link_options(pipeline_cpu PRIVATE -fsycl -fsycl-targets=${SYCL_BACKEND})
        target_link_options(pipeline_gpu PRIVATE -fsycl -fsycl-targets=${SYCL_BACKEND})
        target_link_options(pipeline_6st PRIVATE -fsycl -fsycl-targets=${SYCL_BACKEND})
    elseif(SYCL_COMPILER STREQUAL "acpp")
        target_link_options(pipeline_cpu PRIVATE --acpp-targets=generic)
        target_link_options(pipeline_gpu PRIVATE --acpp-targets=generic)
        target_link_options(pipeline_6st PRIVATE --acpp-targets=generic)
    endif()
endif()

if(DECODER_VULKAN)
    target_compile_definitions(pipeline_cpu PRIVATE DECODER_VULKAN)
    target_compile_definitions(pipeline_gpu PRIVATE DECODER_VULKAN)
    target_compile_definitions(pipeline_6st PRIVATE DECODER_VULKAN)
    target_link_libraries(pipeline_cpu PRIVATE Vulkan::Vulkan)
    target_link_libraries(pipeline_gpu PRIVATE Vulkan::Vulkan)
    target_link_libraries(pipeline_6st PRIVATE Vulkan::Vulkan)
endif()

# the copy report of the GPU pipelines (see above, after find_package(StreamPU))
if(HAS_SPU_TRANSFER_STATS)
    target_compile_definitions(pipeline_gpu PRIVATE HAS_SPU_TRANSFER_STATS)
    target_compile_definitions(pipeline_6st PRIVATE HAS_SPU_TRANSFER_STATS)
endif()

# ---------------------------------------------------------------------------
# Check of the batched channels and LDPC decoders against the original modules, for each backend that has them
# (CUDA, HIP, SYCL, Vulkan)
# ---------------------------------------------------------------------------
if(DECODER_CUDA OR DECODER_HIP OR DECODER_SYCL OR DECODER_VULKAN)
    add_executable(pipeline_tidepu_check
        ${link-objects}
        ${CMAKE_CURRENT_SOURCE_DIR}/src/main_tidepu_check.cpp
    )
    target_include_directories(pipeline_tidepu_check PRIVATE ${CMAKE_CURRENT_SOURCE_DIR}/include)
    target_link_libraries(pipeline_tidepu_check PRIVATE
        aff3ct::aff3ct-static-lib
        Threads::Threads
    )
    # Every enabled backend, as for the other executables: the original modules it includes have one member per
    # compiled backend, so their layout has to match the one obj-module was compiled with.
    foreach(backend DECODER_CUDA DECODER_HIP DECODER_SYCL DECODER_VULKAN)
        if(${backend})
            target_compile_definitions(pipeline_tidepu_check PRIVATE ${backend})
        endif()
    endforeach()
    if(DECODER_SYCL)
        target_link_libraries(pipeline_tidepu_check PRIVATE obj-sycl)
        if(SYCL_COMPILER STREQUAL "oneapi")
            target_link_options(pipeline_tidepu_check PRIVATE -fsycl -fsycl-targets=${SYCL_BACKEND})
        elseif(SYCL_COMPILER STREQUAL "acpp")
            target_link_options(pipeline_tidepu_check PRIVATE --acpp-targets=generic)
        endif()
    endif()
    if(DECODER_VULKAN)
        target_link_libraries(pipeline_tidepu_check PRIVATE Vulkan::Vulkan)
    endif()
endif()
