#pragma once

#include <chrono> // before streampu.hpp on purpose: see Hip/Channel_AWGN_LLR_prng_hip.hpp

#include <streampu.hpp>
#include "Module/Decoder_gpu/gpu_decoder_profiling.hpp"

namespace spu { namespace executor { class HIP_executor; } }

namespace sp_hip
{

/**
 * AWGN channel handler backed by hipRAND (src/hip/Channel_AWGN_LLR_hiprand_hip.hip): the HIP port of Cuda_channel
 * (cuRAND), behind --chn-api HIP. Same XORWOW states, one per pair of samples, seeded the same way, and the same
 * kernel, so it draws the same noise as Channel_AWGN_LLR_hiprand_batched (--chn-api HIP_BATCHED) for the same seed.
 *
 * The states are a void*, so that hipcc and the host compiler agree on the class layout (see Cuda_channel).
 */
class Hip_channel
{
private:
	int dev_id;
	spu::executor::HIP_executor* executor;
	// Per-handler profiling totals, registered process-wide; see
	// Module/Decoder_gpu/gpu_decoder_profiling.hpp.
	gpu_prof::accumulator prof{ "CHANNEL", "HIP" };

	void* d_states; // hiprandStateXORWOW_t[(max_samples + 1) / 2]

public:
	Hip_channel(int dev_id);

	// (Re-)allocates and seeds the states for up to 'max_samples' samples per call: each state starts its own sequence.
	void init_rand_state(int max_samples, int seed = 42, int threads = 256);

	// y[i] = x[i] + sigma * N(0,1) for i < n_samples, on the task's stream, waited for before returning.
	void add_noise(const float* d_x,
	               float*       d_y,
	               int          n_samples,
	               float        sigma,
	               spu::device_interface::GpuStream* stream);
};

}
