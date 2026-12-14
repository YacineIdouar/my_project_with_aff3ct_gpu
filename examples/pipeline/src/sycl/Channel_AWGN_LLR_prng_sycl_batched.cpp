/*
Channel_AWGN_LLR_prng_sycl_batched.cpp
--------------------------------------
SYCL part of Channel_AWGN_LLR_prng_sycl_batched: the Philox AWGN kernel of Channel_AWGN_LLR_prng_sycl.cpp over all the
samples of a firing, the module handing it all the frames at once, as one array.

The launch geometry and the per-work-item samples are those of Sycl_channel_prng::add_noise(), on purpose: the noise a
sample gets depends on them (its draw is keyed by the work-item index, and a work-item's four samples are strided by
the number of work-items), so this kernel draws the same noise as SYCL_PRNG.

Through StreamPU's dispatch_native(), as Sycl_channel_prng: the kernel has work-groups, which SYCL_executor::launch()
does not take. In a fused SYCL run the kernel joins the run's queue, in an asynchronous stage the stage's queue,
otherwise StreamPU waits for it.
*/

#include <sycl/sycl.hpp>

#include <climits>
#include <cstdint>
#include <sstream>
#include <vector>

#include "Device/Sycl/Sycl_dispatch.hpp"
#include "Rng/Philox4x32.hpp"
#include "Sycl/Channel_AWGN_LLR_prng_sycl_batched.hpp"

namespace
{
// Must match Channel_AWGN_LLR_prng_sycl.cpp (and the HIP and Vulkan Philox channels): the noise a sample gets depends
// on the launch geometry.
constexpr int THREADS_PER_GROUP = 256;
constexpr int SAMPLES_PER_THREAD = 4; // one Philox4x32 draw feeds exactly four samples
}

std::vector<spu::device_interface::launch_timing>
sp_sycl::Sycl_channel_batched::add_noise(const float* d_x,
                                         float* d_y,
                                         const size_t n_samples,
                                         const float sigma,
                                         spu::device_interface::GpuStream* stream)
{
    if (n_samples == 0) return {};
    // the index arithmetic is the int one of Sycl_channel_prng, so that the two draw the same noise
    if (n_samples > (size_t)INT_MAX)
    {
        std::stringstream message;
        message << "A firing holds " << n_samples << " samples, more than the kernel indexes (" << INT_MAX << ").";
        throw spu::tools::runtime_error(__FILE__, __LINE__, __func__, message.str());
    }

    const int n = (int)n_samples;
    const int active_threads = (n + SAMPLES_PER_THREAD - 1) / SAMPLES_PER_THREAD;
    const int groups = (active_threads + THREADS_PER_GROUP - 1) / THREADS_PER_GROUP;
    const int global_size = groups * THREADS_PER_GROUP;

    // one counter value per call: the next call draws the next sub-stream
    const uint64_t counter = this->counter++;
    const uint32_t seed_lo = (uint32_t)(this->seed & 0xFFFFFFFFull);
    const uint32_t seed_hi = (uint32_t)(this->seed >> 32);
    const uint32_t ctr_lo = (uint32_t)(counter & 0xFFFFFFFFull);
    const uint32_t ctr_hi = (uint32_t)(counter >> 32);

    const sycl::nd_range<1> ndr{ sycl::range<1>{ (size_t)global_size }, sycl::range<1>{ (size_t)THREADS_PER_GROUP } };

    return spu::sp_sycl::dispatch_native(
      stream,
      [&](sycl::queue& q)
      {
          q.parallel_for(ndr,
                         [=](sycl::nd_item<1> item)
                         {
                             const int idx = (int)item.get_global_id(0);
                             const int stride = (int)item.get_global_range(0);
                             if (idx >= n) return;

                             float noise[SAMPLES_PER_THREAD];
                             philox_awgn_noise4((uint32_t)idx, ctr_lo, ctr_hi, seed_lo, seed_hi, noise);

#pragma unroll
                             for (int k = 0; k < SAMPLES_PER_THREAD; k++)
                             {
                                 const int i = idx + k * stride;
                                 if (i < n) d_y[i] = d_x[i] + sigma * noise[k];
                             }
                         });
      });
}
