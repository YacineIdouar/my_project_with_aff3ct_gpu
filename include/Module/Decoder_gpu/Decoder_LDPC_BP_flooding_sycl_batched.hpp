#ifndef DECODER_LDPC_BP_FLOODING_SYCL_BATCHED_HPP_
#define DECODER_LDPC_BP_FLOODING_SYCL_BATCHED_HPP_

#include <cstddef>
#include <cstdint>
#include <vector>

#include <streampu.hpp>

#include "Sycl/Decoder_LDPC_sycl_batched_kernel.hpp"

namespace aff3ct
{
namespace module
{
/**
 * 5G LDPC BP flooding (offset min-sum) decoder on SYCL (port of Decoder_LDPC_BP_flooding_gpu's SYCL backend) written
 * with TidePU's Generic module: same kernels and arithmetic, so the same decoded bits. The SYCL counterpart of
 * Decoder_LDPC_BP_flooding_cuda_batched and Decoder_LDPC_BP_flooding_hip_batched.
 *
 * Same task and sockets ('decode_siho_gpu': 'Y_N', 'CWD', 'V_K'). The frames of a firing are decoded independently,
 * so the implementation is registered with 'gpu_batched()': one chain of kernels decodes the n_f frames, with the
 * frame strides given by the call ('call::frame_elmts()'). Two variants, with the same decoded bits:
 * - batched (default): each kernel has the frame as one more dimension of its range (n_f times the work-items of one
 *   frame);
 * - frame loop ('frame_loop' = true): each kernel has the range of one frame, and each work-item loops over the n_f
 *   frames. It pays off when one frame already fills the GPU.
 *
 * The base graph tables and the work buffers of n_f frames are device state of each replica ('per_device'), on the
 * (platform, device) of the task: created by on_device(), re-sized by on_n_frames(). As in the HIP module, a replica
 * builds its state when it is cloned (on_clone()), on the thread that builds the pipeline, rather than at its first
 * firing as StreamPU would: the allocations and the upload of the tables (waited for) then stay out of the run, and out
 * of the latency of its first firings.
 */
class Decoder_LDPC_BP_flooding_sycl_batched final : public spu::module::Generic<Decoder_LDPC_BP_flooding_sycl_batched>
{
  private:
    const int K;      // information bits per frame (size of 'V_K')
    const int N_LDPC; // LLRs per frame at the input (size of 'Y_N', the depunctured codeword)
    const int N_cw;   // transmitted length: selects the 5G base graph with K
    const int n_ite;
    const bool frame_loop; // frame-loop kernels instead of the frames as a dimension of the range
    spu::module::per_device<sp_sycl::Sycl_decoder_batched> dev;

  public:
    Decoder_LDPC_BP_flooding_sycl_batched(const int K,
                                          const int N_LDPC,
                                          const int N_cw,
                                          const int n_ite,
                                          const bool frame_loop = false);

    void on_device(const api exec_api, const int device_id, const int platform_id) override;
    void on_n_frames(const size_t n_frames) override;
    void on_clone(const size_t replica_id) override;

    // The n_f frames of the firing in one chain. 'CWD' is not written, as in the original decoder.
    std::vector<launch_timing> decode_sycl(span<const float> Y_N, span<int8_t> CWD, span<int> V_K, call c);
};
}
}

#endif /* DECODER_LDPC_BP_FLOODING_SYCL_BATCHED_HPP_ */
