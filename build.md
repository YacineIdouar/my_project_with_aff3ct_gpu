# Building and running

StreamPU (TidePU), AFF3CT and the project are compiled in one build tree:

```bash
git submodule update --init --recursive
cmake --preset cuda
cmake --build build -j 16
```

The project's options are the only ones to set. The top [`CMakeLists.txt`](CMakeLists.txt) deduces those of StreamPU
and AFF3CT from them, so the three always agree on the backends, the GPU architecture, the compiler and its flags.
After any change, in the project or in the libraries, `cmake --build build` recompiles what depends on it.

## Configurations

| Preset | Backends | Needs |
| --- | --- | --- |
| `cpu` | none | a C++17 compiler |
| `cuda` | CUDA, for the compute capability 8.9 | the CUDA toolkit |
| `nvidia` | CUDA, Vulkan and SYCL | the CUDA toolkit, the Vulkan loader, headers and `glslc`, and Intel's LLVM in `/opt/llvm/build` |
| `hip` | HIP: add `-DHIP_ARCH=<gfx...>` | ROCm, with hipRAND (the `hiprand` and `rocrand` packages) |

A preset only names a set of options, which can be changed or completed on the command line:

```bash
cmake --preset cuda -DCUDA_ARCH=90        # another GPU
cmake --preset cuda -DDECODER_VULKAN=ON   # one more backend
```

Presets need CMake 3.21. With an older one (3.18 at least), give the options directly:

```bash
cmake -S . -B build -DDECODER_CUDA=ON -DCUDA_ARCH=89
```

Your own presets can go in `CMakeUserPresets.json`, which Git ignores.

## Options

| Option | Meaning |
| --- | --- |
| `DECODER_CUDA`, `CUDA_ARCH` | CUDA backend, and the compute capability of the GPU without the dot: `nvidia-smi --query-gpu=compute_cap --format=csv,noheader` prints `8.9` for `89` |
| `DECODER_HIP`, `HIP_ARCH` | HIP backend, and the architecture(s) of the GPU, e.g. `gfx90a`: `rocminfo \| grep gfx` |
| `DECODER_VULKAN` | Vulkan backend |
| `DECODER_SYCL`, `SYCL_COMPILER`, `SYCL_BACKEND` | SYCL backend. `CMAKE_CXX_COMPILER` has to be the SYCL compiler. `SYCL_COMPILER` is `oneapi` (default), which needs `SYCL_BACKEND`, the `-fsycl-targets` (e.g. `spir64,nvptx64-nvidia-cuda`), or `acpp` for AdaptiveCpp |
| `CMAKE_CXX_FLAGS` | `-Wall -funroll-loops -march=native` by default. On a cluster, build on the type of machine that runs, or change `-march`. Do not add `-fsycl`: it is applied to the SYCL sources only |
| `CMAKE_BUILD_TYPE` | `RelWithDebInfo` by default |
| `SPU_LINK_HWLOC` | Thread pinning in StreamPU, with hwloc (`OFF` by default) |
| `SPU_STACKTRACE` | Stack traces in the exceptions of StreamPU, with cpptrace (`ON` by default) |
| `SPU_SOURCE_DIR` | StreamPU sources to use instead of `lib/aff3ct/lib/streampu`, e.g. `-DSPU_SOURCE_DIR=$HOME/streampu` to work on StreamPU in its own clone |

## Executables

They are written to `build/bin/`:

| Executable | Source | Notes |
| --- | --- | --- |
| `pipeline_cpu` | `src/main.cpp` | |
| `pipeline_gpu` | `src/main_gpu.cpp` | takes the GPU options below |
| `pipeline_6st` | `src/main_6st.cpp` | same as `pipeline_gpu`, with the channel in a stage of its own (6 stages, so `--pip-threads` takes 6 counts) |
| `pipeline_tidepu_check` | `src/main_tidepu_check.cpp` | checks the batched channels and decoders against the original modules of their backend (the hipRAND channel has no original to match: it is checked against a second instance of itself and on the noise statistics); only built with a GPU backend |

## Running

Run the executables from the build tree: they find the files that the command line names by relative paths (matrices,
`conf/…`) in `lib/aff3ct`, through the links in `build/share/`. To use another folder, or a binary copied elsewhere,
set `AFF3CT_CLI_PATH` to an AFF3CT folder.

Sanity check (arguments: `[K] [N] [n_ite]`, default `1000 2000 10`). It must end with
`# All the checks passed.`:

```bash
./build/bin/pipeline_tidepu_check
```

A simulation with the batched CUDA channel and decoder, 8 frames per firing:

```bash
./build/bin/pipeline_gpu -K 4000 -N 8000 --enc-type LDPC_5G --dec-type BP_FLOODING --dec-implem OMS --dec-off 0.5 \
                         --snr-min 2.5 --snr-max 2.51 -e 100000 -n 4000 \
                         --chn-api CUDA_BATCHED --dec-api CUDA_BATCHED --n-frames 8
```

The same with the batched HIP modules (hipRAND channel): `--chn-api HIP_BATCHED --dec-api HIP_BATCHED`.

The same with the batched Vulkan modules: `--chn-api VULKAN_BATCHED --dec-api VULKAN_BATCHED`.
The channel and the decoder must run on the same API (StreamPU does not bind a Vulkan task to a
CUDA one), and Vulkan numbers its devices in loader order, so `--dev-id 0` may be an integrated
GPU: `vulkaninfo --summary` lists them, and `VK_DRIVER_FILES=<icd.json>` keeps only one driver.

The GPU options (`--help` lists them all):

| Option | Meaning |
| --- | --- |
| `--n-frames <int>` | Frames per firing, for every module (default 1). `*_BATCHED` modules process them in one launch (the frames on grid y); `*_LOOP` decoders too, with the threads of one frame each looping over the frames; the others call their kernel once per frame. |
| `--chn-api <api>` | Channel implementation: `CPU`, `CUDA`, `CUDA_BATCHED`, `CUDA_PRNG`, `HIP_PRNG`, `HIP_BATCHED`, `SYCL_PRNG`, `VULKAN_PRNG`, `VULKAN_BATCHED`. `CUDA_BATCHED` runs cuRAND, `HIP_BATCHED` hipRAND, `VULKAN_BATCHED` the Philox generator. |
| `--dec-api <api>` | Decoder backend, among those compiled in (`CUDA`, `CUDA_BATCHED`, `CUDA_LOOP`, `HIP`, `HIP_BATCHED`, `HIP_LOOP`, `SYCL`, `VULKAN`, `VULKAN_BATCHED`, `VULKAN_LOOP`). `*_LOOP` is the batched decoder with frame-loop kernels: same decoded bits; meant for codes where one frame already fills the GPU. |
| `--dev-id`, `--plt-id` | GPU device id, and platform id (SYCL only). |
| `--pip-threads <list>` | Threads per pipeline stage, e.g. `1,4,1,1,1` (`pipeline_gpu`) or `1,4,1,1,1,1` (`pipeline_6st`). |

## Troubleshooting

| Symptom | Cause / fix |
| --- | --- |
| `AFF3CT or StreamPU sources not found`, or `the StreamPU in … has no Generic module` | The submodules are missing or out of date: `git submodule update --init --recursive`. |
| `… is not a SYCL compiler` | Add `-DCMAKE_CXX_COMPILER=<Intel's clang++>`. |
| `DECODER_HIP needs hipRAND` | Install ROCm's `hiprand` and `rocrand`, or add their prefix to `CMAKE_PREFIX_PATH`. |
| `invalid device function` with HIP | `HIP_ARCH` is not the architecture of this GPU. |
| `Illegal instruction` at startup | Built with `-march=native` on another type of machine: see `CMAKE_CXX_FLAGS`. |
| `'filename' couldn't be opened` | The binary was moved out of the build tree: set `AFF3CT_CLI_PATH` to an AFF3CT folder. |
| Deprecation warnings of CMake about `cmake_minimum_required` | They come from the libraries and are harmless: `-Wno-deprecated` hides them. |
