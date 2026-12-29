/*
Decoder_LDPC_sycl_batched_kernel.cpp
------------------------------------
SYCL part of Decoder_LDPC_BP_flooding_sycl_batched (port of Decoder_LDPC_hip_batched_kernel.hip): the kernels of
Decoder_LDPC_sycl_kernel.cpp for the n_f frames of a firing, in two variants:
- batched (default): the frame is one more dimension of the range, so n_f times the work-items of one frame;
- frame loop: the range of one frame, and each work-item loops over the n_f frames.
Both variants run the same per-frame bodies (update_cn() and update_vn() below are the bodies of the per-frame
kernels), with the pointers offset by 'frame * stride', so the decoded bits are the same in both variants and the same
as Decoder_LDPC_BP_flooding_gpu's on SYCL.

Dimension order: as in Decoder_LDPC_sycl_kernel.cpp (see its header comment), SYCL's last dimension is the
fastest-varying one (threadIdx.x on the CUDA/HIP backends), so 'tid' stays last, UNROLL_NODES before it, and the frame
is the first dimension, which no work-group spans (blockIdx.z on the CUDA/HIP backends: the CUDA/HIP batched kernels'
blockIdx.y).

Strides (in elements): the input LLRs and the output bits use the frame strides of the sockets, the work buffers
'num_cols * Zc' (totals) and 'num_rows * num_cols * Zc' (messages).

The chain goes through StreamPU's dispatch_native(), as the per-frame decoder does: its node kernels have work-groups,
which SYCL_executor::launch() does not take. In a fused SYCL run the kernels join the run's queue, in an asynchronous
stage the stage's queue, otherwise StreamPU waits for them.
*/

#include <sycl/sycl.hpp>

#include <cstdint>
#include <sstream>
#include <vector>

#include "Device/Sycl/Sycl_device.hpp"
#include "Device/Sycl/Sycl_dispatch.hpp"
#include "Device/Sycl/Sycl_executor.hpp"
#include "Module/Decoder_gpu/ldpc_tables_bg1.hpp"
#include "Module/Decoder_gpu/ldpc_tables_bg2.hpp"
#include "Sycl/Decoder_LDPC_sycl_batched_kernel.hpp"

using aff3ct::tools::Std_5G_base_graph;

// The queue the tables are uploaded with and the buffers allocated and freed with: built from the device alone, so in
// the platform's default context, which the queues of StreamPU share (see the header).
struct sp_sycl::Sycl_decoder_batched::Native
{
    sycl::queue queue;
};

namespace
{
constexpr float MAX_CHANNEL_LLR = 128.0f;
constexpr float OMS_OFFSET = 0.5f;
constexpr uint32_t NODE_KERNEL_BLOCK = 128;
constexpr uint32_t UNROLL_NODES = 1;

inline uint32_t
blocks_for(const uint32_t n, const uint32_t bs)
{
    return (n + bs - 1) / bs;
}

// Work-items along the last dimension of a node kernel: 'n' rounded up to whole work-groups.
inline size_t
node_global(const uint32_t n)
{
    return (size_t)blocks_for(n, NODE_KERNEL_BLOCK) * NODE_KERNEL_BLOCK;
}

// ------------------------------------------------------------------------------------------ the per-frame bodies
// update_cn_kernel and update_vn_kernel of Decoder_LDPC_sycl_kernel.cpp for element 'i' of one row (column), on the
// buffers of one frame. 'ty' is the UNROLL_NODES index (the local id of the dimension before the last).

// 'total' is the channel LLRs on the first iteration, the totals afterwards
inline void
update_cn(const float* total,
          float* msg,
          const uint32_t i,
          const uint32_t idx_row,
          const uint32_t ty,
          const uint32_t Zc,
          const uint32_t* check_nodes,
          const uint32_t cn_degree,
          const uint32_t num_rows,
          const bool first_iter)
{
    float min_1 = 1e38f;
    float min_2 = 1e38f;
    int idx_min = -1;
    int node_sign = 1;
    uint32_t msg_signs = 0;

    for (uint32_t ii = ty; ii < cn_degree; ii += UNROLL_NODES)
    {
        const uint32_t cn = check_nodes[ii];
        const uint32_t idx_col = cn & 0xffffu;
        const uint32_t s = cn >> 16;
        const uint32_t msg_offset = idx_row + idx_col * num_rows;
        const uint32_t msg_idx = msg_offset * Zc + i;

        float t = total[idx_col * Zc + (i + s) % Zc];
        if (!first_iter) t -= msg[msg_idx];

        const int sign = (t >= 0 ? 1 : -1);
        node_sign *= sign;
        msg_signs |= (t < 0) << ii;

        const float t_abs = sycl::fabs(t);
        if (t_abs < min_1)
        {
            min_2 = min_1;
            min_1 = t_abs;
            idx_min = msg_idx;
        }
        else if (t_abs < min_2)
            min_2 = t_abs;
    }

    min_1 = sycl::fmax(0.f, min_1 - OMS_OFFSET);
    min_2 = sycl::fmax(0.f, min_2 - OMS_OFFSET);

    for (uint32_t ii = ty; ii < cn_degree; ii += UNROLL_NODES)
    {
        const uint32_t cn = check_nodes[ii];
        const uint32_t idx_col = cn & 0xffffu;
        const uint32_t msg_offset = idx_row + idx_col * num_rows;
        const uint32_t msg_idx = msg_offset * Zc + i;
        const float min_val = (msg_idx == (uint32_t)idx_min) ? min_2 : min_1;
        const int msg_sign = (msg_signs >> ii) & 0x1 ? -1 : 1;
        msg[msg_idx] = min_val * node_sign * msg_sign;
    }
}

inline void
update_vn(const float* msg,
          const float* ch,
          float* total,
          const uint32_t i,
          const uint32_t idx_col,
          const uint32_t ty,
          const uint32_t Zc,
          const uint32_t* variable_nodes,
          const uint32_t vn_degree,
          const uint32_t num_rows)
{
    float msg_sum = 0;
    for (uint32_t j = ty; j < vn_degree; j += UNROLL_NODES)
    {
        const uint32_t vn = variable_nodes[j];
        const uint32_t idx_row = vn & 0xffffu;
        const uint32_t s = vn >> 16;
        const uint32_t msg_offset = idx_row + idx_col * num_rows;
        const uint32_t msg_idx = msg_offset * Zc + (i - s + (Zc << 8)) % Zc;
        msg_sum += msg[msg_idx];
    }
    if (ty == 0) msg_sum += ch[idx_col * Zc + i];

    total[idx_col * Zc + i] = msg_sum;
}

// ---------------------------------------------------------------------------------------------------- the kernels
// One submission each, in the variant of the decoder: batched (the frames as the first dimension of the range) or
// frame loop (the range of one frame, 'n_frames' as the loop bound).

void
clip_channel_kernel(sycl::queue& q,
                    const float* in,
                    const uint32_t in_stride,
                    float* out,
                    const uint32_t out_stride,
                    const uint32_t n,
                    const uint32_t n_frames,
                    const bool frame_loop)
{
    if (frame_loop)
        q.parallel_for(sycl::range<1>(n),
                       [=](sycl::id<1> idx)
                       {
                           const uint32_t tid = idx[0];
                           for (size_t f = 0; f < n_frames; f++)
                               out[f * out_stride + tid] =
                                 sycl::fmax(-MAX_CHANNEL_LLR, sycl::fmin(MAX_CHANNEL_LLR, in[f * in_stride + tid]));
                       });
    else
        q.parallel_for(sycl::range<2>(n_frames, n),
                       [=](sycl::id<2> idx)
                       {
                           const size_t f = idx[0];
                           const uint32_t tid = idx[1];
                           out[f * out_stride + tid] =
                             sycl::fmax(-MAX_CHANNEL_LLR, sycl::fmin(MAX_CHANNEL_LLR, in[f * in_stride + tid]));
                       });
}

void
update_cn_kernel(sycl::queue& q,
                 const float* llr_total,
                 const uint32_t total_stride,
                 float* llr_msg,
                 const uint32_t msg_stride,
                 const Std_5G_base_graph& bg,
                 const bool first_iter,
                 const uint32_t n_frames,
                 const bool frame_loop)
{
    const uint32_t Zc = bg.Zc;
    const uint32_t num_rows = bg.num_rows;
    const uint32_t cn_stride = bg.cn_stride;
    const uint32_t* bg_cn = bg.cn;
    const uint32_t* bg_cn_degree = bg.cn_degree;
    const size_t gx = node_global(num_rows * Zc);

    if (frame_loop)
        q.parallel_for(sycl::nd_range<2>(sycl::range<2>(UNROLL_NODES, gx), sycl::range<2>(UNROLL_NODES, NODE_KERNEL_BLOCK)),
                       [=](sycl::nd_item<2> item)
                       {
                           const uint32_t tid = item.get_global_id(1);
                           const uint32_t ty = item.get_local_id(0);
                           const uint32_t i = tid % Zc;
                           const uint32_t idx_row = tid / Zc;
                           if (idx_row >= num_rows) return;

                           // the same for every frame: read once, then from the cache
                           const uint32_t cn_degree = bg_cn_degree[idx_row];
                           const uint32_t* check_nodes = &bg_cn[idx_row * cn_stride];
                           for (size_t f = 0; f < n_frames; f++)
                               update_cn(llr_total + f * total_stride,
                                         llr_msg + f * msg_stride,
                                         i,
                                         idx_row,
                                         ty,
                                         Zc,
                                         check_nodes,
                                         cn_degree,
                                         num_rows,
                                         first_iter);
                       });
    else
        q.parallel_for(
          sycl::nd_range<3>(sycl::range<3>(n_frames, UNROLL_NODES, gx), sycl::range<3>(1, UNROLL_NODES, NODE_KERNEL_BLOCK)),
          [=](sycl::nd_item<3> item)
          {
              const size_t f = item.get_global_id(0);
              const uint32_t ty = item.get_local_id(1);
              const uint32_t tid = item.get_global_id(2);
              const uint32_t i = tid % Zc;
              const uint32_t idx_row = tid / Zc;
              if (idx_row >= num_rows) return;

              update_cn(llr_total + f * total_stride,
                        llr_msg + f * msg_stride,
                        i,
                        idx_row,
                        ty,
                        Zc,
                        &bg_cn[idx_row * cn_stride],
                        bg_cn_degree[idx_row],
                        num_rows,
                        first_iter);
          });
}

void
update_vn_kernel(sycl::queue& q,
                 const float* llr_msg,
                 const uint32_t msg_stride,
                 const float* llr_ch,
                 const uint32_t ch_stride,
                 float* llr_total,
                 const uint32_t total_stride,
                 const Std_5G_base_graph& bg,
                 const uint32_t n_frames,
                 const bool frame_loop)
{
    const uint32_t Zc = bg.Zc;
    const uint32_t num_rows = bg.num_rows;
    const uint32_t num_cols = bg.num_cols;
    const uint32_t vn_stride = bg.vn_stride;
    const uint32_t* bg_vn = bg.vn;
    const uint32_t* bg_vn_degree = bg.vn_degree;
    const size_t gx = node_global(num_cols * Zc);

    if (frame_loop)
        q.parallel_for(sycl::nd_range<2>(sycl::range<2>(UNROLL_NODES, gx), sycl::range<2>(UNROLL_NODES, NODE_KERNEL_BLOCK)),
                       [=](sycl::nd_item<2> item)
                       {
                           const uint32_t tid = item.get_global_id(1);
                           const uint32_t ty = item.get_local_id(0);
                           const uint32_t i = tid % Zc;
                           const uint32_t idx_col = tid / Zc;
                           if (idx_col >= num_cols) return;

                           // the same for every frame: read once, then from the cache
                           const uint32_t vn_degree = bg_vn_degree[idx_col];
                           const uint32_t* variable_nodes = &bg_vn[idx_col * vn_stride];
                           for (size_t f = 0; f < n_frames; f++)
                               update_vn(llr_msg + f * msg_stride,
                                         llr_ch + f * ch_stride,
                                         llr_total + f * total_stride,
                                         i,
                                         idx_col,
                                         ty,
                                         Zc,
                                         variable_nodes,
                                         vn_degree,
                                         num_rows);
                       });
    else
        q.parallel_for(
          sycl::nd_range<3>(sycl::range<3>(n_frames, UNROLL_NODES, gx), sycl::range<3>(1, UNROLL_NODES, NODE_KERNEL_BLOCK)),
          [=](sycl::nd_item<3> item)
          {
              const size_t f = item.get_global_id(0);
              const uint32_t ty = item.get_local_id(1);
              const uint32_t tid = item.get_global_id(2);
              const uint32_t i = tid % Zc;
              const uint32_t idx_col = tid / Zc;
              if (idx_col >= num_cols) return;

              update_vn(llr_msg + f * msg_stride,
                        llr_ch + f * ch_stride,
                        llr_total + f * total_stride,
                        i,
                        idx_col,
                        ty,
                        Zc,
                        &bg_vn[idx_col * vn_stride],
                        bg_vn_degree[idx_col],
                        num_rows);
          });
}

void
hard_decision_kernel(sycl::queue& q,
                     const float* llr_total,
                     const uint32_t total_stride,
                     int* bits,
                     const uint32_t bits_stride,
                     const uint32_t block_length,
                     const uint32_t n_frames,
                     const bool frame_loop)
{
    if (frame_loop)
        q.parallel_for(sycl::range<1>(block_length),
                       [=](sycl::id<1> idx)
                       {
                           const uint32_t tid = idx[0];
                           for (size_t f = 0; f < n_frames; f++)
                               bits[f * bits_stride + tid] = (llr_total[f * total_stride + tid] < 0) ? 1 : 0;
                       });
    else
        q.parallel_for(sycl::range<2>(n_frames, block_length),
                       [=](sycl::id<2> idx)
                       {
                           const size_t f = idx[0];
                           const uint32_t tid = idx[1];
                           bits[f * bits_stride + tid] = (llr_total[f * total_stride + tid] < 0) ? 1 : 0;
                       });
}

// Uploads the four tables of the (Bg, index_list) variant and fills the pointer and stride fields of 'bg' (same
// selection as upload_tables() in Decoder_LDPC_sycl_kernel.cpp).
void
upload_tables(Std_5G_base_graph& bg, sycl::queue& q)
{
    const uint32_t ils = bg.index_list;
    const uint32_t* h_cn_degree[2][8] = { { BG1_CN_DEGREE_TABLE() }, { BG2_CN_DEGREE_TABLE() } };
    const uint32_t* h_vn_degree[2][8] = { { BG1_VN_DEGREE_TABLE() }, { BG2_VN_DEGREE_TABLE() } };
    const void* h_cn[2][8] = { { BG1_CN_TABLE() }, { BG2_CN_TABLE() } };
    const void* h_vn[2][8] = { { BG1_VN_TABLE() }, { BG2_VN_TABLE() } };
    const uint32_t sz_cn_degree[2][8] = { { BG1_CN_DEGREE_TABLE(sizeof) }, { BG2_CN_DEGREE_TABLE(sizeof) } };
    const uint32_t sz_vn_degree[2][8] = { { BG1_VN_DEGREE_TABLE(sizeof) }, { BG2_VN_DEGREE_TABLE(sizeof) } };
    const uint32_t sz_cn[2][8] = { { BG1_CN_TABLE(sizeof) }, { BG2_CN_TABLE(sizeof) } };
    const uint32_t sz_vn[2][8] = { { BG1_VN_TABLE(sizeof) }, { BG2_VN_TABLE(sizeof) } };
    const uint32_t b = bg.Bg - 1;

    auto upload = [&q](const uint32_t*& dst, const void* src, const size_t bytes)
    {
        uint32_t* ptr = sycl::malloc_device<uint32_t>((bytes + sizeof(uint32_t) - 1) / sizeof(uint32_t), q);
        if (ptr == nullptr)
            throw spu::tools::runtime_error(__FILE__, __LINE__, __func__, "sycl::malloc_device (LDPC tables) failed.");
        dst = ptr;
        q.memcpy(ptr, src, bytes);
    };
    upload(bg.cn_degree, h_cn_degree[b][ils], sz_cn_degree[b][ils]);
    upload(bg.vn_degree, h_vn_degree[b][ils], sz_vn_degree[b][ils]);
    upload(bg.cn, h_cn[b][ils], sz_cn[b][ils]);
    upload(bg.vn, h_vn[b][ils], sz_vn[b][ils]);
    q.wait_and_throw();
    bg.cn_stride = sz_cn[b][ils] / (sizeof(uint32_t) * bg.num_rows);
    bg.vn_stride = sz_vn[b][ils] / (sizeof(uint32_t) * bg.num_cols);
}
}

sp_sycl::Sycl_decoder_batched::Sycl_decoder_batched(const int dev_id,
                                                     const int plt_id,
                                                     const int K,
                                                     const int N,
                                                     const size_t n_frames,
                                                     const bool frame_loop)
  : dev_id(dev_id)
  , plt_id(plt_id)
  , bg(aff3ct::tools::build_5G_base_graph(K, N))
  , frame_loop(frame_loop)
  // GPU-only platform numbering, validated: see spu::sp_sycl::gpu_platforms()
  , native(new Native{ sycl::queue(spu::sp_sycl::get_gpu_device(plt_id, dev_id)) })
{
    // build_5G_base_graph() leaves the device pointers unset: only what upload_tables() allocates is freed
    this->bg.cn_degree = nullptr;
    this->bg.vn_degree = nullptr;
    this->bg.cn = nullptr;
    this->bg.vn = nullptr;
    try
    {
        upload_tables(this->bg, this->native->queue);
        this->reserve(n_frames);
    }
    catch (const sycl::exception& e)
    {
        std::stringstream message;
        message << "The setup of the SYCL decoder failed: " << e.what() << ".";
        throw spu::tools::runtime_error(__FILE__, __LINE__, __func__, message.str());
    }
}

sp_sycl::Sycl_decoder_batched::~Sycl_decoder_batched()
{
    sycl::queue& q = this->native->queue;
    for (const void* ptr : { (const void*)this->llr_msg,
                             (const void*)this->llr_total,
                             (const void*)this->bg.cn_degree,
                             (const void*)this->bg.vn_degree,
                             (const void*)this->bg.cn,
                             (const void*)this->bg.vn })
        if (ptr != nullptr) sycl::free(const_cast<void*>(ptr), q);
}

void
sp_sycl::Sycl_decoder_batched::reserve(const size_t n_frames)
{
    if (n_frames == this->n_frames) return;
    sycl::queue& q = this->native->queue;
    if (this->llr_msg != nullptr) sycl::free(this->llr_msg, q);
    if (this->llr_total != nullptr) sycl::free(this->llr_total, q);
    this->llr_msg = nullptr;
    this->llr_total = nullptr;
    this->n_frames = 0;

    const size_t num_vns = (size_t)this->bg.num_cols * this->bg.Zc;
    const size_t num_msgs = (size_t)this->bg.num_rows * this->bg.num_cols * this->bg.Zc;
    this->llr_msg = sycl::malloc_device<float>(n_frames * num_msgs, q);
    this->llr_total = sycl::malloc_device<float>(n_frames * num_vns, q);
    if (this->llr_msg == nullptr || this->llr_total == nullptr)
    {
        std::stringstream message;
        message << "sycl::malloc_device (LDPC work buffers of " << n_frames << " frame(s)) failed.";
        throw spu::tools::runtime_error(__FILE__, __LINE__, __func__, message.str());
    }
    this->n_frames = n_frames;
}

std::vector<spu::device_interface::launch_timing>
sp_sycl::Sycl_decoder_batched::decode(const float* llr_in,
                                      const uint32_t in_stride,
                                      int* bits,
                                      const uint32_t bits_stride,
                                      const uint32_t n_frames,
                                      const uint32_t K,
                                      const uint32_t n_ite,
                                      spu::device_interface::GpuStream* stream)
{
    // only if the buffers were sized for fewer frames (on_n_frames() keeps them right): the work still queued for
    // this task may use them, so it completes before they are freed
    if (n_frames > this->n_frames)
    {
        spu::sp_sycl::target_stream(static_cast<spu::sp_sycl::SyclStream*>(stream))->handle().wait_and_throw();
        this->reserve(n_frames);
    }

    const uint32_t num_vns = this->bg.num_cols * this->bg.Zc;
    const uint32_t msg_stride = this->bg.num_rows * this->bg.num_cols * this->bg.Zc;
    const bool loop = this->frame_loop;

    return spu::sp_sycl::dispatch_native(
      stream,
      [&](sycl::queue& q)
      {
          // kept as in the original chain: iteration 0 reads the raw channel LLRs, not the clipped ones
          clip_channel_kernel(q, llr_in, in_stride, this->llr_total, num_vns, num_vns, n_frames, loop);

          const float* llr_total = llr_in;
          uint32_t total_stride = in_stride;
          for (uint32_t iter = 0; iter < n_ite; ++iter)
          {
              update_cn_kernel(
                q, llr_total, total_stride, this->llr_msg, msg_stride, this->bg, iter == 0, n_frames, loop);
              update_vn_kernel(
                q, this->llr_msg, msg_stride, llr_in, in_stride, this->llr_total, num_vns, this->bg, n_frames, loop);
              llr_total = this->llr_total;
              total_stride = num_vns;
          }

          hard_decision_kernel(q, llr_total, total_stride, bits, bits_stride, K, n_frames, loop);
      });
}
