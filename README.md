# 5G LDPC pipeline on GPU

A 5G LDPC communication chain (source, encoder, modem, channel, decoder, monitor) built with
[AFF3CT](https://github.com/aff3ct/aff3ct) and run as a pipeline by StreamPU / TidePU. The channel and the decoder run
on the CPU or on a GPU with CUDA, HIP, SYCL or Vulkan.

## Quick start

```bash
git submodule update --init --recursive
cmake --preset cuda            # or cpu, nvidia (CUDA + Vulkan + SYCL), hip
cmake --build build -j 16
./build/bin/pipeline_tidepu_check
```

StreamPU and AFF3CT are compiled along with the project, with matching options: there is nothing to build or install
beforehand. See [`build.md`](build.md) for the options, the backends and how to run the executables.

## Contents

| Path | |
| --- | --- |
| `src/`, `include/` | the executables, the GPU modules and their kernels |
| `lib/aff3ct` | AFF3CT, with StreamPU in `lib/aff3ct/lib/streampu` |
| `scripts/` | [`explore_tidepu.py`](scripts/README.md): sweeps TidePU's GPU runtime switches on `pipeline_6st` (chains, K, frames, replicas, dispatch and async modes) |
| `minifec.py`, `minifec_tf.py` | the same chain simulated with Sionna |
