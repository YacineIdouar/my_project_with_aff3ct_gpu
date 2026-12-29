// SYCL-only module: its SYCL part is in src/sycl, only compiled into obj-sycl, hence the DECODER_SYCL guard.
#ifdef DECODER_SYCL

#include <memory>
#include <sstream>
#include <string>

#include "Module/Decoder_gpu/Decoder_LDPC_BP_flooding_sycl_batched.hpp"

using namespace aff3ct;
using namespace aff3ct::module;

Decoder_LDPC_BP_flooding_sycl_batched::Decoder_LDPC_BP_flooding_sycl_batched(const int K,
                                                                             const int N_LDPC,
                                                                             const int N_cw,
                                                                             const int n_ite,
                                                                             const bool frame_loop)
  : Generic(frame_loop ? "Decoder_LDPC_BP_flooding_sycl_loop" : "Decoder_LDPC_BP_flooding_sycl_batched")
  , K(K)
  , N_LDPC(N_LDPC)
  , N_cw(N_cw)
  , n_ite(n_ite)
  , frame_loop(frame_loop)
{
    task("decode_siho_gpu", in<float>("Y_N", N_LDPC), out<int8_t>("CWD", 1), out<int>("V_K", K))
      .gpu_batched(api::SYCL, &Decoder_LDPC_BP_flooding_sycl_batched::decode_sycl);

    // nothing is carried from one frame to the next: the replicas of a stage each build their own buffers
    replicable(true);
}

void
Decoder_LDPC_BP_flooding_sycl_batched::on_device(const api exec_api, const int device_id, const int platform_id)
{
    if (exec_api != api::SYCL) return;
    // Already built for this device, by on_clone(): StreamPU still calls this at the replica's first firing, on the
    // pipeline thread, and building again there is what on_clone() avoids.
    if (this->dev && this->dev->get_device_id() == device_id && this->dev->get_platform_id() == platform_id) return;
    this->dev = std::make_unique<sp_sycl::Sycl_decoder_batched>(
      device_id, platform_id, this->K, this->N_cw, this->get_n_frames(), this->frame_loop);

    const auto& bg = this->dev->get_base_graph();
    if (bg.num_cols * bg.Zc > (uint32_t)this->N_LDPC)
    {
        std::stringstream message;
        message << "The base graph reads " << bg.num_cols * bg.Zc << " LLRs per frame, but 'Y_N' holds only "
                << this->N_LDPC << " ('N_LDPC').";
        throw spu::tools::invalid_argument(__FILE__, __LINE__, __func__, message.str());
    }
}

void
Decoder_LDPC_BP_flooding_sycl_batched::on_n_frames(const size_t n_frames)
{
    if (this->dev) this->dev->reserve(n_frames);
}

void
Decoder_LDPC_BP_flooding_sycl_batched::on_clone(const size_t /*replica_id*/)
{
    // The device state of the replica, built now -- on the thread that builds the pipeline, before it runs -- rather
    // than at the replica's first firing (see the class comment). The clone's task carries the API, device and
    // platform of the module it was cloned from.
    auto& t = (*this)("decode_siho_gpu");
    if (t.get_compute_api() == api::SYCL)
        this->on_device(api::SYCL, t.get_execution_device_id(), t.get_execution_platform_id());
}

std::vector<spu::device_interface::launch_timing>
Decoder_LDPC_BP_flooding_sycl_batched::decode_sycl(span<const float> Y_N, span<int8_t> /*CWD*/, span<int> V_K, call c)
{
    return this->dev->decode(Y_N.data(),
                             (uint32_t)c.frame_elmts(0),
                             V_K.data(),
                             (uint32_t)c.frame_elmts(2),
                             (uint32_t)c.n_frames,
                             (uint32_t)this->K,
                             (uint32_t)this->n_ite,
                             c.stream);
}

#endif // DECODER_SYCL
