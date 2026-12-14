#include <algorithm>
#include <string>

#include "Module/Channel/Channel_AWGN_LLR_gpu.hpp"

// cuRAND / hipRAND module: everything below calls Cuda_channel or sp_hip::Hip_channel, whose definitions live in
// src/cuda/Channel_AWGN_LLR_cuda.cu and src/hip/Channel_AWGN_LLR_hiprand_hip.hip and are therefore only compiled into
// obj-cuda and obj-hip. This file sits in obj-module, which every build compiles, so without this guard a build with
// neither backend still instantiates Channel_AWGN_LLR_gpu<float> (the explicit instantiation at the bottom) and fails
// to link on the missing handler symbols. The mains only reference this module under the same guard, and --chn-api
// CUDA / HIP are only accepted when their backend is compiled in.
#if defined(DECODER_CUDA) || defined(DECODER_HIP)

using namespace aff3ct;
using namespace aff3ct::module;

template <typename R>
Channel_AWGN_LLR_gpu<R>
::Channel_AWGN_LLR_gpu(const int N, const size_t seed, const int dev_id, const int platform_id)
: spu::module::Stateful(), N(N), total_size(N), seed(seed), noised_data(this->N * this->n_frames, 0)
, dev_id(dev_id), platform_id(platform_id)
{
	const std::string name = "Channel_gpu";
	this->set_name(name);
	this->set_short_name(name);

	this->set_single_wave(true);

	if (N <= 0)
	{
		std::stringstream message;
		message << "'N' has to be greater than 0 ('N' = " << N << ").";
		throw spu::tools::invalid_argument(__FILE__, __LINE__, __func__, message.str());
	}

	if (N % 2)
	{
		std::stringstream message;
		message << "'N' has to be divisible by 2 ('N' = " << N << ").";
		throw spu::tools::invalid_argument(__FILE__, __LINE__, __func__, message.str());
	}

	auto &p1 = this->create_task("add_noise_gpu");
	auto p1s_CP  = this->template create_socket_in <float>(p1, "CP",        1);
	auto p1s_X_N = this->template create_socket_in <R    >(p1, "X_N", this->N);
	auto p1s_Y_N = this->template create_socket_out<R    >(p1, "Y_N", this->N);

	// One codelet per compiled backend on the same task (CUDA, HIP), as Decoder_LDPC_BP_flooding_gpu does: the caller
	// selects one with set_execution_device_info() (see --chn-api).
#ifdef DECODER_CUDA
	size_t p1_cuda_stream = this->create_gpu_stream(p1, spu::device_interface::compute_api::CUDA, this->dev_id, this->platform_id);
	this->cuda_handler = new Cuda_channel(this->dev_id);
	this->cuda_handler->init_rand_state(this->N, this->seed);

	this->register_codelet(p1, [p1s_CP, p1s_X_N, p1s_Y_N, p1_cuda_stream](Module &m, spu::runtime::Task &t, const size_t frame_id) -> int
	{
		auto &chn2 = static_cast<Channel_AWGN_LLR_gpu<R>&>(m);

		chn2.cuda_handler->add_noise(static_cast<const float*>(t[p1s_X_N ].get_dataptr()),
		                              static_cast<float*>(t[p1s_Y_N].get_dataptr()),
		                              chn2.total_size,
		                              *static_cast<const float*>(t[p1s_CP].get_dataptr()),
		                               t.get_gpu_stream(p1_cuda_stream));

		return spu::runtime::status_t::SUCCESS;
	}, spu::device_interface::compute_api::CUDA);
#endif
#ifdef DECODER_HIP
	size_t p1_hip_stream = this->create_gpu_stream(p1, spu::device_interface::compute_api::HIP, this->dev_id, this->platform_id);
	this->hip_handler = new sp_hip::Hip_channel(this->dev_id);
	this->hip_handler->init_rand_state(this->N, this->seed);

	this->register_codelet(p1, [p1s_CP, p1s_X_N, p1s_Y_N, p1_hip_stream](Module &m, spu::runtime::Task &t, const size_t frame_id) -> int
	{
		auto &chn2 = static_cast<Channel_AWGN_LLR_gpu<R>&>(m);

		chn2.hip_handler->add_noise(static_cast<const float*>(t[p1s_X_N ].get_dataptr()),
		                             static_cast<float*>(t[p1s_Y_N].get_dataptr()),
		                             chn2.total_size,
		                             *static_cast<const float*>(t[p1s_CP].get_dataptr()),
		                              t.get_gpu_stream(p1_hip_stream));

		return spu::runtime::status_t::SUCCESS;
	}, spu::device_interface::compute_api::HIP);
#endif
}

template <typename R>
Channel_AWGN_LLR_gpu<R>* Channel_AWGN_LLR_gpu<R>
::clone() const
{
	auto m = new Channel_AWGN_LLR_gpu(*this);
	m->deep_copy(*this);

	// A replica gets its own handler, as Decoder_LDPC_BP_flooding_gpu::clone() does: the copy
	// constructor above only copied the pointer, leaving every replicated thread of the channel
	// stage sharing one handler, one executor and -- here -- one buffer of cuRAND states, which
	// several threads would then draw from at once.
	//
	// Unlike the Philox handler this one really does hold device state, so the replica allocates
	// and initialises its own. main()'s Interface_set_seed loop re-seeds every replica afterwards
	// (set_seed() re-runs init_rand_state()), which is what makes their streams independent.
#ifdef DECODER_CUDA
	m->cuda_handler = new Cuda_channel(m->dev_id);
	m->cuda_handler->init_rand_state(m->total_size, m->seed);
#endif
#ifdef DECODER_HIP
	m->hip_handler = new sp_hip::Hip_channel(m->dev_id);
	m->hip_handler->init_rand_state(m->total_size, m->seed);
#endif

	return m;
}

template <typename R>
int Channel_AWGN_LLR_gpu<R>
::get_N() const
{
	return this->N;
}

template <typename R>
void Channel_AWGN_LLR_gpu<R>
::set_seed(const int seed)
{
	this->seed = seed;
	// Every compiled handler is re-seeded: which one actually runs is decided independently, by
	// the execution device info set on the task.
#ifdef DECODER_CUDA
	this->cuda_handler->init_rand_state(this->total_size, this->seed);
#endif
#ifdef DECODER_HIP
	this->hip_handler->init_rand_state(this->total_size, this->seed);
#endif
}

template <typename R>
const std::vector<R>& Channel_AWGN_LLR_gpu<R>
::get_noised_data() const
{
	return this->noised_data;
}

template<typename R>
void Channel_AWGN_LLR_gpu<R>
::set_n_frames(const size_t n_frames)
{
	const auto old_n_frames = this->get_n_frames();
	if (old_n_frames != n_frames)
	{
		Module::set_n_frames(n_frames);

		const auto old_noised_data_size = this->noised_data.size();
		const auto new_noised_data_size = (old_noised_data_size / old_n_frames) * n_frames;
		this->noised_data.resize(new_noised_data_size);

		// Changing internal buffers size in the GPU handlers
		this->total_size = this->N * n_frames;
#ifdef DECODER_CUDA
		this->cuda_handler->init_rand_state(this->total_size, this->seed);
#endif
#ifdef DECODER_HIP
		this->hip_handler->init_rand_state(this->total_size, this->seed);
#endif
	}
}




// ==================================================================================== explicit template instantiation
template class aff3ct::module::Channel_AWGN_LLR_gpu<float>;
//template class aff3ct::module::Channel_AWGN_LLR_gpu<double>;

#endif // DECODER_CUDA || DECODER_HIP
// ==================================================================================== explicit template instantiation
