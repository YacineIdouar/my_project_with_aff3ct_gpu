// SYCL-only module: its SYCL part is in src/sycl, only compiled into obj-sycl, hence the DECODER_SYCL guard.
#ifdef DECODER_SYCL

#include <sstream>
#include <string>

#include "Module/Channel/Channel_AWGN_LLR_prng_sycl_batched.hpp"

using namespace aff3ct;
using namespace aff3ct::module;

Channel_AWGN_LLR_prng_sycl_batched::Channel_AWGN_LLR_prng_sycl_batched(const int N, const uint64_t seed)
  : Generic("Channel_prng_sycl_batched")
  , N(N)
  , gen(seed)
{
    if (N <= 0)
    {
        std::stringstream message;
        message << "'N' has to be greater than 0 ('N' = " << N << ").";
        throw spu::tools::invalid_argument(__FILE__, __LINE__, __func__, message.str());
    }

    task("add_noise_gpu", in<float>("CP", 1), in<float>("X_N", N), out<float>("Y_N", N))
      .gpu_batched(api::SYCL, &Channel_AWGN_LLR_prng_sycl_batched::add_noise_sycl);

    // A replica gets a copy of the generator (host state only); main's Interface_set_seed loop then gives every
    // replica its own seed.
    replicable(true);
}

int
Channel_AWGN_LLR_prng_sycl_batched::get_N() const
{
    return this->N;
}

void
Channel_AWGN_LLR_prng_sycl_batched::set_seed(const int seed)
{
    this->gen.set_seed((uint64_t)(uint32_t)seed);
}

std::vector<spu::device_interface::launch_timing>
Channel_AWGN_LLR_prng_sycl_batched::add_noise_sycl(span<const float> CP,
                                                   span<const float> X_N,
                                                   span<float> Y_N,
                                                   call c)
{
    const float sigma = CP[0];
    for (size_t f = 1; f < CP.size(); f++)
        if (CP[f] != sigma)
        {
            std::stringstream message;
            message << "The frames of a firing must share the same sigma (frame 0: " << sigma << ", frame " << f
                    << ": " << CP[f] << ").";
            throw spu::tools::runtime_error(__FILE__, __LINE__, __func__, message.str());
        }

    return this->gen.add_noise(X_N.data(), Y_N.data(), X_N.size(), sigma, c.stream);
}

#endif // DECODER_SYCL
