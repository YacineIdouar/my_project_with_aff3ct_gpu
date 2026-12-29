#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <vector>

#include <streampu.hpp>

#include "Tools/Code/LDPC/Standard/5G/5G_base_graph.hpp"

namespace sp_sycl
{
/**
 * State of Decoder_LDPC_BP_flooding_sycl_batched on one device: the base graph tables and the work buffers of n_f
 * frames (the Sycl_decoder of Decoder_LDPC_sycl_kernel.hpp, with the frames of a firing decoded in one chain). SYCL
 * port of sp_hip::Hip_decoder_batched.
 *
 * Two variants of the same chain, with the same decoded bits:
 * - batched (default): each kernel has the frames as one more dimension of its nd_range, so n_f times the work-items
 *   of one frame;
 * - frame loop: each kernel has the nd_range of one frame, and each work-item loops over the n_f frames.
 *
 * The memory is USM device memory, allocated from a queue of its own on the (platform, device) of the task. That
 * queue is built from the device alone, as StreamPU builds its queues (SyclStream, SYCL_device), so all of them share
 * the platform's default context and the kernels of the task's queue can read these buffers.
 *
 * Holds no SYCL type, so that the module's translation unit (obj-module, compiled without -fsycl) can include it.
 */
class Sycl_decoder_batched
{
  private:
    struct Native; // the setup queue, defined in src/sycl/Decoder_LDPC_sycl_batched_kernel.cpp

    int dev_id;
    int plt_id;
    aff3ct::tools::Std_5G_base_graph bg; // with the device copies of its tables: cn, vn, cn_degree, vn_degree
    bool frame_loop;                     // frame-loop kernels instead of the frames as an nd_range dimension
    std::unique_ptr<Native> native;
    float* llr_msg = nullptr;   // n_f frames of num_rows * num_cols * Zc messages
    float* llr_total = nullptr; // n_f frames of num_cols * Zc totals
    size_t n_frames = 0;        // frames the buffers hold

  public:
    // Base graph of the (K, N) 5G code ('N': transmitted length), uploaded to the device 'dev_id' of the SYCL
    // platform 'plt_id' (StreamPU's numbering: the platforms that have a GPU).
    Sycl_decoder_batched(int dev_id, int plt_id, int K, int N, size_t n_frames, bool frame_loop = false);
    ~Sycl_decoder_batched();
    Sycl_decoder_batched(const Sycl_decoder_batched&) = delete;
    Sycl_decoder_batched& operator=(const Sycl_decoder_batched&) = delete;

    const aff3ct::tools::Std_5G_base_graph& get_base_graph() const { return this->bg; }
    int get_device_id() const { return this->dev_id; }
    int get_platform_id() const { return this->plt_id; }

    // Work buffers for 'n_frames' frames (re-allocated when it changes). Setup only: nothing may be running on them.
    void reserve(size_t n_frames);

    bool is_frame_loop() const { return this->frame_loop; }

    // Decodes 'n_frames' frames in one chain of kernels: frame f reads 'llr_in + f * in_stride' (num_cols * Zc LLRs)
    // and writes 'bits + f * bits_stride' (K bits).
    std::vector<spu::device_interface::launch_timing> decode(const float* llr_in,
                                                             uint32_t in_stride,
                                                             int* bits,
                                                             uint32_t bits_stride,
                                                             uint32_t n_frames,
                                                             uint32_t K,
                                                             uint32_t n_ite,
                                                             spu::device_interface::GpuStream* stream);
};
}
