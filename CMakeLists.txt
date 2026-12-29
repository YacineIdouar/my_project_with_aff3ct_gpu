# Builds StreamPU, AFF3CT and the pipeline executables in a single build tree:
#
#     cmake -S . -B build -DDECODER_CUDA=ON -DCUDA_ARCH=89
#     cmake --build build -j 16
#
# The options below are the only ones to set: those of StreamPU and AFF3CT are deduced from them. See build.md, and
# CMakePresets.json for ready-made configurations.
cmake_minimum_required(VERSION 3.18)

# ---------------------------------------------------------------------------------------------------------------------
# Options
# ---------------------------------------------------------------------------------------------------------------------
option(DECODER_CUDA   "Enable the CUDA channels and LDPC decoders"   OFF)
option(DECODER_HIP    "Enable the HIP channels and LDPC decoders"    OFF)
option(DECODER_SYCL   "Enable the SYCL channels and LDPC decoders"   OFF)
option(DECODER_VULKAN "Enable the Vulkan channels and LDPC decoders" OFF)

# The GPU architectures are asked for rather than detected: on a cluster, the machine that builds is often not the one
# with the GPU.
set(CUDA_ARCH "" CACHE STRING "Compute capability of the NVIDIA GPU without the dot, e.g. 89")
set(HIP_ARCH "" CACHE STRING "AMD GPU architecture(s), e.g. gfx90a or \"gfx90a;gfx942\"")
set(SYCL_COMPILER "oneapi" CACHE STRING "SYCL implementation of CMAKE_CXX_COMPILER: oneapi or acpp")
set(SYCL_BACKEND "" CACHE STRING "oneAPI -fsycl-targets, e.g. nvptx64-nvidia-cuda (SYCL_COMPILER=oneapi only)")

set(AFF3CT_SRC "${CMAKE_CURRENT_SOURCE_DIR}/lib/aff3ct")
set(SPU_SOURCE_DIR "${AFF3CT_SRC}/lib/streampu" CACHE PATH "StreamPU sources to build with")

# Defaults that apply to StreamPU, AFF3CT and the project alike
if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
    set(CMAKE_BUILD_TYPE RelWithDebInfo CACHE STRING "Build type" FORCE)
endif()
set(CMAKE_CXX_FLAGS "-Wall -funroll-loops -march=native" CACHE STRING "C++ flags")

project(pipeline CXX)

# ---------------------------------------------------------------------------------------------------------------------
# Backends: checks and languages
# ---------------------------------------------------------------------------------------------------------------------
if(DECODER_CUDA)
    if(NOT CUDA_ARCH)
        message(FATAL_ERROR "pipeline - DECODER_CUDA needs -DCUDA_ARCH=<sm>, e.g. 89 for the compute capability 8.9 "
                            "(`nvidia-smi --query-gpu=compute_cap --format=csv,noheader` on the machine that runs).")
    endif()
    set(CMAKE_CUDA_ARCHITECTURES "${CUDA_ARCH}")
    enable_language(CUDA)
endif()

if(DECODER_HIP)
    # Left unset, the compiler embeds code for its default target only (gfx906), and on any other GPU every launch fails
    # with "invalid device function".
    if(NOT HIP_ARCH)
        message(FATAL_ERROR "pipeline - DECODER_HIP needs -DHIP_ARCH=<gfx...>, the architecture of the GPU the binary "
                            "will run on (see `rocminfo | grep gfx` on that machine).")
    endif()
    set(CMAKE_HIP_ARCHITECTURES "${HIP_ARCH}")
    enable_language(HIP)
endif()

if(DECODER_SYCL)
    # SYCL is not a CMake language: CMAKE_CXX_COMPILER itself has to be a SYCL compiler.
    if(SYCL_COMPILER STREQUAL "oneapi")
        if(NOT SYCL_BACKEND)
            message(FATAL_ERROR "pipeline - SYCL_COMPILER=oneapi needs -DSYCL_BACKEND=<targets>, "
                                "e.g. nvptx64-nvidia-cuda.")
        endif()
        set(sycl_flags -fsycl -fsycl-targets=${SYCL_BACKEND})
        include(CheckCXXCompilerFlag)
        check_cxx_compiler_flag(-fsycl CXX_COMPILER_HAS_SYCL)
        if(NOT CXX_COMPILER_HAS_SYCL)
            message(FATAL_ERROR "pipeline - ${CMAKE_CXX_COMPILER} is not a SYCL compiler: set CMAKE_CXX_COMPILER to "
                                "Intel's clang++ (or icpx).")
        endif()
    elseif(SYCL_COMPILER STREQUAL "acpp")
        set(sycl_flags --acpp-targets=generic)
    else()
        message(FATAL_ERROR "pipeline - unknown SYCL_COMPILER '${SYCL_COMPILER}': expected 'oneapi' or 'acpp'.")
    endif()

    # The SYCL link goes through temporary objects in /tmp. Taken as dependencies from the linker's list of inputs, they
    # would make every build relink the executables.
    set(CMAKE_LINK_DEPENDS_USE_LINKER OFF)

    # Jetson / Tegra (integrated GPU): socket memory must be HOST, not MANAGED.
    if(CMAKE_SYSTEM_NAME STREQUAL "Linux" AND CMAKE_SYSTEM_PROCESSOR MATCHES "aarch64")
        set(tegra_model "")
        if(EXISTS "/proc/device-tree/model")
            file(READ "/proc/device-tree/model" tegra_model LIMIT 256)
        endif()
        if(EXISTS "/etc/nv_tegra_release" OR tegra_model MATCHES "Orin|Xavier|Tegra|Jetson")
            message(WARNING "pipeline - integrated Tegra GPU: fix the socket memory type to HOST "
                            "(StreamPU's SYCL backend uses MANAGED and will crash).")
        endif()
    endif()
endif()

# -fsycl must not be a global flag: it adds a device compilation pass to every translation unit, and on aarch64 clang
# crashes on those that include aff3ct.hpp (MIPP pulls in <arm_neon.h>, and the SPIR-V target has no Neon types). Only
# obj-sycl gets it at compile time, and the executables at link time.
if(CMAKE_CXX_FLAGS MATCHES "-fsycl")
    string(REGEX REPLACE "-fsycl(-targets=[^ ]*)?" "" CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS}")
    string(STRIP "${CMAKE_CXX_FLAGS}" CMAKE_CXX_FLAGS)
    message(STATUS "pipeline - '-fsycl' removed from CMAKE_CXX_FLAGS: it is applied to the SYCL sources only")
endif()

# ---------------------------------------------------------------------------------------------------------------------
# StreamPU and AFF3CT
# ---------------------------------------------------------------------------------------------------------------------
set(CMAKE_THREAD_PREFER_PTHREAD ON)
set(THREADS_PREFER_PTHREAD_FLAG ON)
find_package(Threads REQUIRED)

# StreamPU looks for Vulkan too, but only for itself: its targets link with Vulkan::Vulkan, which has to be known here.
if(DECODER_VULKAN)
    find_package(Vulkan REQUIRED)
endif()

if(NOT EXISTS "${AFF3CT_SRC}/CMakeLists.txt" OR NOT EXISTS "${SPU_SOURCE_DIR}/CMakeLists.txt")
    message(FATAL_ERROR "pipeline - AFF3CT or StreamPU sources not found, get them with:\n"
                        "$ git submodule update --init --recursive")
endif()
if(NOT EXISTS "${SPU_SOURCE_DIR}/include/Module/Generic/Generic.hpp")
    message(FATAL_ERROR "pipeline - the StreamPU in ${SPU_SOURCE_DIR} has no Generic module, which the batched modules "
                        "need. Use its tidepu_generic_module branch, or the version recorded in AFF3CT:\n"
                        "$ git submodule update --init --recursive")
endif()

# Makes the option() calls of the two libraries keep the values set here.
set(CMAKE_POLICY_DEFAULT_CMP0077 NEW)

# StreamPU: static library, with the backends of the project. CUDA_ARCH and HIP_ARCH have the same name there.
set(SPU_COMPILE_STATIC_LIB ON)
set(SPU_COMPILE_SHARED_LIB OFF)
set(SPU_TESTS OFF)
set(SPU_ENABLE_CUDA ${DECODER_CUDA})
set(SPU_ENABLE_HIP ${DECODER_HIP})
set(SPU_ENABLE_VULKAN ${DECODER_VULKAN})
set(SPU_ENABLE_OAPI_SYCL OFF)
set(SPU_ENABLE_ACPP_SYCL OFF)
if(DECODER_SYCL AND SYCL_COMPILER STREQUAL "oneapi")
    set(SPU_ENABLE_OAPI_SYCL ON)
    set(BACKEND "${SYCL_BACKEND}" CACHE INTERNAL "StreamPU's name for SYCL_BACKEND")
elseif(DECODER_SYCL)
    set(SPU_ENABLE_ACPP_SYCL ON)
endif()
message(STATUS "pipeline - Building StreamPU from ${SPU_SOURCE_DIR}")
add_subdirectory("${SPU_SOURCE_DIR}" streampu EXCLUDE_FROM_ALL)

# AFF3CT: static library, on top of the StreamPU above instead of its own copy.
set(AFF3CT_COMPILE_EXE OFF)
set(AFF3CT_COMPILE_STATIC_LIB ON)
set(AFF3CT_COMPILE_SHARED_LIB OFF)
set(AFF3CT_INCLUDE_SPU_LIB OFF)
add_subdirectory("${AFF3CT_SRC}" aff3ct EXCLUDE_FROM_ALL)

# No warnings from their headers when compiling the project.
foreach(lib spu-static-lib aff3ct-static-lib)
    get_target_property(lib_include_dirs ${lib} INTERFACE_INCLUDE_DIRECTORIES)
    set_property(TARGET ${lib} PROPERTY INTERFACE_SYSTEM_INCLUDE_DIRECTORIES "${lib_include_dirs}")
endforeach()

# ---------------------------------------------------------------------------------------------------------------------
# Object libraries: the modules, and the kernels of each backend
# ---------------------------------------------------------------------------------------------------------------------
set(CMAKE_CXX_STANDARD 17)
set(CMAKE_CXX_STANDARD_REQUIRED ON)
set(CMAKE_RUNTIME_OUTPUT_DIRECTORY "${CMAKE_CURRENT_BINARY_DIR}/bin")

include_directories("${CMAKE_CURRENT_SOURCE_DIR}/include")

# What the modules and the executables share. The DECODER_* definitions have to be the same in all of them: the modules
# have one member per compiled backend, so their layout depends on these definitions.
add_library(pipeline-common INTERFACE)
target_link_libraries(pipeline-common INTERFACE aff3ct-static-lib Threads::Threads)

file(GLOB_RECURSE module_sources CONFIGURE_DEPENDS src/Module/*.cpp)
add_library(obj-module OBJECT ${module_sources})
set_target_properties(obj-module PROPERTIES POSITION_INDEPENDENT_CODE ON)
target_include_directories(obj-module PRIVATE include/Module/Channel include/Module/Decoder_gpu)
target_link_libraries(obj-module PRIVATE pipeline-common)
set(pipeline_objects $<TARGET_OBJECTS:obj-module>)

# add_backend(<CUDA|HIP|SYCL|VULKAN> <sources>...): the object library obj-<backend>, and DECODER_<BACKEND> everywhere
macro(add_backend api)
    string(TOLOWER "${api}" api_lower)
    add_library(obj-${api_lower} OBJECT ${ARGN})
    set_target_properties(obj-${api_lower} PROPERTIES POSITION_INDEPENDENT_CODE ON)
    target_link_libraries(obj-${api_lower} PRIVATE aff3ct-static-lib)
    target_compile_definitions(obj-${api_lower} PRIVATE DECODER_${api})
    target_compile_definitions(pipeline-common INTERFACE DECODER_${api})
    list(APPEND pipeline_objects $<TARGET_OBJECTS:obj-${api_lower}>)
endmacro()

if(DECODER_CUDA)
    file(GLOB cuda_sources CONFIGURE_DEPENDS src/cuda/*.cu)
    add_backend(CUDA ${cuda_sources})
    target_include_directories(obj-cuda PRIVATE include/Cuda)
endif()

if(DECODER_HIP)
    file(GLOB hip_sources CONFIGURE_DEPENDS src/hip/*.hip)
    set_source_files_properties(${hip_sources} PROPERTIES LANGUAGE HIP)
    add_backend(HIP ${hip_sources})

    # hipRAND, for the device API of Channel_AWGN_LLR_hiprand_batched (hiprand_kernel.h). Only its headers are used, so
    # it does not reach the link of the executables, which take the objects of obj-hip and not its link interface.
    find_package(hiprand CONFIG QUIET HINTS "${CMAKE_HIP_COMPILER_ROCM_ROOT}" "$ENV{ROCM_PATH}" /opt/rocm)
    if(NOT hiprand_FOUND)
        message(FATAL_ERROR "pipeline - DECODER_HIP needs hipRAND (the hipRAND channel, --chn-api HIP_BATCHED): "
                            "install hiprand and rocrand from ROCm, or add their prefix to CMAKE_PREFIX_PATH.")
    endif()
    target_link_libraries(obj-hip PRIVATE hip::hiprand)
endif()

if(DECODER_SYCL)
    file(GLOB sycl_sources CONFIGURE_DEPENDS src/sycl/*.cpp)
    add_backend(SYCL ${sycl_sources})
    target_compile_options(obj-sycl PRIVATE ${sycl_flags})
    target_link_options(pipeline-common INTERFACE ${sycl_flags})
endif()

if(DECODER_VULKAN)
    find_program(GLSLC_EXECUTABLE glslc HINTS "$ENV{VULKAN_SDK}/bin")
    if(NOT GLSLC_EXECUTABLE)
        message(FATAL_ERROR "pipeline - 'glslc' (Vulkan shader compiler) not found; install the Vulkan SDK "
                            "or make sure 'glslc' is available in the PATH")
    endif()

    # Each compute shader <name>.comp is compiled to SPIR-V and embedded in the header <name>_spv.hpp. The .glsl files
    # are only #include'd by the shaders.
    set(shader_dir "${CMAKE_CURRENT_SOURCE_DIR}/src/vulkan/Shaders")
    set(shader_gen_dir "${CMAKE_CURRENT_BINARY_DIR}/generated/vulkan")
    set(embed_script "${CMAKE_CURRENT_SOURCE_DIR}/cmake/embed_spirv.cmake")
    file(MAKE_DIRECTORY "${shader_gen_dir}")
    file(GLOB shaders CONFIGURE_DEPENDS "${shader_dir}/*.comp")
    file(GLOB shader_includes CONFIGURE_DEPENDS "${shader_dir}/*.glsl")
    set(shader_headers "")
    foreach(shader ${shaders})
        get_filename_component(name "${shader}" NAME_WE)
        set(spv "${shader_gen_dir}/${name}.spv")
        set(header "${shader_gen_dir}/${name}_spv.hpp")
        add_custom_command(
            OUTPUT "${header}"
            COMMAND ${GLSLC_EXECUTABLE} -I "${shader_dir}" "${shader}" -o "${spv}"
            COMMAND ${CMAKE_COMMAND} -DSPV_FILE=${spv} -DOUT_FILE=${header} -DSYMBOL=${name}_spv -P "${embed_script}"
            DEPENDS "${shader}" "${embed_script}" ${shader_includes}
            COMMENT "Compiling and embedding Vulkan shader ${name}.comp"
        )
        list(APPEND shader_headers "${header}")
    endforeach()
    add_custom_target(pipeline-vulkan-shaders DEPENDS ${shader_headers})

    file(GLOB vulkan_sources CONFIGURE_DEPENDS src/vulkan/*.cpp)
    add_backend(VULKAN ${vulkan_sources})
    add_dependencies(obj-vulkan pipeline-vulkan-shaders)
    target_include_directories(obj-vulkan PRIVATE include/Vulkan "${shader_gen_dir}")
    target_link_libraries(obj-vulkan PRIVATE Vulkan::Vulkan)
    target_link_libraries(pipeline-common INTERFACE Vulkan::Vulkan)
endif()

# ---------------------------------------------------------------------------------------------------------------------
# Executables
# ---------------------------------------------------------------------------------------------------------------------
# AFF3CT looks for the files named by relative paths (conf/...) in AFF3CT_CLI_PATH, then in ../share/<executable>/, and
# for the text of its --help in ../share/aff3ct/doc/strings/. These links to its sources make AFF3CT_CLI_PATH optional.
set(share_dir "${CMAKE_CURRENT_BINARY_DIR}/share")
file(MAKE_DIRECTORY "${share_dir}/aff3ct/doc")
file(CREATE_LINK "${AFF3CT_SRC}/doc" "${share_dir}/aff3ct/doc/strings" SYMBOLIC)

function(add_pipeline_executable name main)
    add_executable(${name} ${main} ${pipeline_objects})
    target_link_libraries(${name} PRIVATE pipeline-common)
    file(CREATE_LINK "${AFF3CT_SRC}" "${share_dir}/${name}" SYMBOLIC)
endfunction()

add_pipeline_executable(pipeline_cpu src/main.cpp)
add_pipeline_executable(pipeline_gpu src/main_gpu.cpp)
add_pipeline_executable(pipeline_6st src/main_6st.cpp)

# Check of the batched channels and LDPC decoders against the original modules of their backend
if(DECODER_CUDA OR DECODER_HIP OR DECODER_SYCL OR DECODER_VULKAN)
    add_pipeline_executable(pipeline_tidepu_check src/main_tidepu_check.cpp)
endif()

# StreamPU counts the copies of its adaptors between the CPU and the GPU stages (SPU_GPU_TRANSFER) in
# spu::device_interface::gpu_transfer_stats(), since the TidePU branches that have them. With an older StreamPU, the
# copy report of the GPU pipelines says it has nothing (see include/Module/Decoder_gpu/gpu_transfer_report.hpp).
file(STRINGS "${SPU_SOURCE_DIR}/include/Device/Gpu_batch.hpp" HAS_SPU_TRANSFER_STATS REGEX "gpu_transfer_stats\\(\\)")
if(HAS_SPU_TRANSFER_STATS)
    target_compile_definitions(pipeline_gpu PRIVATE HAS_SPU_TRANSFER_STATS)
    target_compile_definitions(pipeline_6st PRIVATE HAS_SPU_TRANSFER_STATS)
endif()
