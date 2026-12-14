#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>

#include <streampu.hpp>

namespace sp_sycl
{
/**
 * Philox4x32-10 AWGN channel on SYCL (the generator and the kernel of Sycl_channel_prng,
 * src/sycl/Channel_AWGN_LLR_prng_sycl.cpp), launched once over all the samples of a firing.
 *
 * The generator is counter-based: its whole state is its key (the seed) and a 64-bit counter, advanced once per call,
 * and both live on the host. The counter reaches the kernel by value. Unlike HIP's graphs and Vulkan's recorded
 * command buffers, SYCL caches no recording of a launch keyed on its arguments (see the note in StreamPU's
 * Sycl_executor.hpp), so an argument that changes at every call costs nothing; and a kernel still queued (an
 * asynchronous stage) keeps the value it was submitted with.
 *
 * For the same seed, call number and number of samples, the noise of Sycl_channel_prng: same samples per work-item,
 * same counter, same launch geometry.
 *
 * Holds no SYCL type and no device memory: a plain value, copied with the module into each replica.
 */
class Sycl_channel_batched
{
  private:
    uint64_t seed;
    uint64_t counter = 0; // calls since the last set_seed(): the sub-stream the next call draws

  public:
    explicit Sycl_channel_batched(const uint64_t seed) { this->set_seed(seed); }

    // Re-keys the generator and rewinds the counter: the next call draws the first sub-stream of 'seed'.
    void set_seed(const uint64_t seed)
    {
        this->seed = seed;
        this->counter = 0;
    }

    // y[i] = x[i] + sigma * N(0,1) for i < n, on the queue of the task's stream.
    std::vector<spu::device_interface::launch_timing> add_noise(const float* x,
                                                                float* y,
                                                                size_t n,
                                                                float sigma,
                                                                spu::device_interface::GpuStream* stream);
};
}
