#ifndef Channel_AWGN_LLR_PRNG_SYCL_BATCHED_HPP_
#define Channel_AWGN_LLR_PRNG_SYCL_BATCHED_HPP_

#include <cstddef>
#include <cstdint>
#include <vector>

#include <streampu.hpp>

#include "Sycl/Channel_AWGN_LLR_prng_sycl_batched.hpp"

namespace aff3ct
{
namespace module
{
/**
 * Philox AWGN channel on SYCL (port of Channel_AWGN_LLR_prng_gpu's SYCL backend) written with TidePU's Generic
 * module, the SYCL counterpart of Channel_AWGN_LLR_prng_vulkan_batched: same seed, same counter sequence, same launch,
 * so the same noisy frames as --chn-api SYCL_PRNG.
 *
 * Same task and sockets as the other channels of this example ('add_noise_gpu': 'CP', 'X_N', 'Y_N'). The noise is
 * element-wise and the frames do not depend on each other, so the implementation is registered with
 * 'gpu_batched()': it receives the n_f frames of a firing stored back to back and adds noise to all of them in one
 * launch, on the (platform, device) of the task.
 *
 * The generator is counter-based and its state (seed, counter) lives on the host (see sp_sycl::Sycl_channel_batched):
 * no device state, nothing to build per device or per number of frames. A replica gets a copy of it; main's
 * Interface_set_seed loop then gives every replica its own seed.
 */
class Channel_AWGN_LLR_prng_sycl_batched final : public spu::module::Generic<Channel_AWGN_LLR_prng_sycl_batched>
{
  private:
    int N; // samples per frame
    sp_sycl::Sycl_channel_batched gen;

  public:
    Channel_AWGN_LLR_prng_sycl_batched(const int N, const uint64_t seed = 42);

    int get_N() const;

    void set_seed(const int seed) override;

    // The n_f frames of the firing in one launch. 'CP' holds one sigma per frame; the frames of a firing come from
    // the same SNR point, so one value is passed to the kernel (checked).
    std::vector<launch_timing> add_noise_sycl(span<const float> CP, span<const float> X_N, span<float> Y_N, call c);
};
}
}

#endif /* Channel_AWGN_LLR_PRNG_SYCL_BATCHED_HPP_ */
