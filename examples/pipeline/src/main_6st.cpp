#include <type_traits>
#include <functional>
#include <exception>
#include <algorithm>
#include <iostream>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <vector>
#include <sstream>
#include <string>
#include <thread>
#include <random>

#include <aff3ct.hpp>
#include "Module/Decoder_gpu/Decoder_LDPC_BP_flooding_gpu.hpp"
#include "Module/Decoder_gpu/gpu_decoder_profiling.hpp"
#include "Module/Decoder_gpu/gpu_dispatch_mode.hpp"
#include "Module/Decoder_gpu/gpu_transfer_report.hpp"
#include "Module/Channel/Channel_AWGN_LLR_gpu.hpp"
#include "Module/Channel/Channel_AWGN_LLR_prng_gpu.hpp"
#include "rt_options.hpp"
#ifdef DECODER_CUDA // batched CUDA modules: all the frames of a firing in one launch
#include "Module/Channel/Channel_AWGN_LLR_curand_batched.hpp"
#include "Module/Decoder_gpu/Decoder_LDPC_BP_flooding_cuda_batched.hpp"
#endif
#ifdef DECODER_HIP // batched HIP modules: all the frames of a firing in one launch
#include "Module/Channel/Channel_AWGN_LLR_hiprand_batched.hpp"
#include "Module/Decoder_gpu/Decoder_LDPC_BP_flooding_hip_batched.hpp"
#endif
#ifdef DECODER_SYCL // batched SYCL modules: all the frames of a firing in one launch
#include "Module/Channel/Channel_AWGN_LLR_prng_sycl_batched.hpp"
#include "Module/Decoder_gpu/Decoder_LDPC_BP_flooding_sycl_batched.hpp"
#endif
#ifdef DECODER_VULKAN // batched Vulkan modules: all the frames of a firing in one dispatch chain
#include "Module/Channel/Channel_AWGN_LLR_prng_vulkan_batched.hpp"
#include "Module/Decoder_gpu/Decoder_LDPC_BP_flooding_vulkan_batched.hpp"
#endif
using namespace aff3ct;

// ---------------------------------------------------------------------------
// Runtime GPU configuration.
//
// Which backend the decoder task runs on, and which device/platform every GPU module targets, used
// to be baked into the source: a literal '{VULKAN, 0, 0}' at the set_execution_device_info() call
// sites and a literal 0 in each module constructor. Both are runtime choices now, mirroring the
// per-task API selection of the motion project. Only backends actually compiled in (the DECODER_*
// CMake options) are accepted, so requesting one that was not built fails loudly rather than
// silently falling back to another.
// ---------------------------------------------------------------------------

static std::string compiled_decoder_apis()
{
    std::string list;
    auto add = [&list](const char* name) { list += list.empty() ? name : std::string(", ") + name; };
#ifdef DECODER_CUDA
    add("CUDA");
    add("CUDA_BATCHED");
    add("CUDA_LOOP");
#endif
#ifdef DECODER_HIP
    add("HIP");
    add("HIP_BATCHED");
    add("HIP_LOOP");
#endif
#ifdef DECODER_SYCL
    add("SYCL");
    add("SYCL_BATCHED");
    add("SYCL_LOOP");
#endif
#ifdef DECODER_VULKAN
    add("VULKAN");
    add("VULKAN_BATCHED");
    add("VULKAN_LOOP");
#endif
    return list.empty() ? std::string("<none>") : list;
}

// VULKAN is tried first so that the default matches the backend this main was previously pinned to.
static std::string default_decoder_api()
{
#if   defined(DECODER_VULKAN)
    return "VULKAN";
#elif defined(DECODER_CUDA)
    return "CUDA";
#elif defined(DECODER_HIP)
    return "HIP";
#elif defined(DECODER_SYCL)
    return "SYCL";
#else
    return "<none>";
#endif
}

static spu::device_interface::compute_api str_to_compute_api(const std::string& s, const char* opt)
{
#ifdef DECODER_CUDA
    if (s == "CUDA")   return spu::device_interface::compute_api::CUDA;
#endif
#ifdef DECODER_HIP
    if (s == "HIP")    return spu::device_interface::compute_api::HIP;
#endif
#ifdef DECODER_SYCL
    if (s == "SYCL")   return spu::device_interface::compute_api::SYCL;
#endif
#ifdef DECODER_VULKAN
    if (s == "VULKAN") return spu::device_interface::compute_api::VULKAN;
#endif
    std::cerr << "(EE) unsupported '" << opt << "' value '" << s << "' (compiled backends: "
              << compiled_decoder_apis() << ")" << std::endl;
    std::exit(1);
}

// The channel module exists in three unrelated flavours: the AFF3CT factory one (CPU),
// Channel_AWGN_LLR_gpu, whose vendor generator is dispatched through CUDA (CUDA, cuRAND) or HIP
// (HIP, hipRAND), and Channel_AWGN_LLR_prng_gpu, whose hand-written Philox4x32-10 generator is
// dispatched through HIP (HIP_PRNG), SYCL (SYCL_PRNG) or Vulkan (VULKAN_PRNG) -- one codelet per
// backend on a single task, exactly like the decoder, so the values of one module differ only by
// the compute_api set on the task. All flavours share their socket names, and all
// the GPU ones share their task name, but the CPU one does not, so the choice has to be carried
// around at bind time.
enum class channel_impl { CPU, CUDA, CUDA_BATCHED, HIP, HIP_PRNG, HIP_BATCHED, SYCL_PRNG, SYCL_BATCHED, VULKAN_PRNG,
                          VULKAN_BATCHED };

static const char* channel_task_name(const channel_impl impl)
{
    return impl == channel_impl::CPU ? "add_noise" : "add_noise_gpu";
}

// Which codelet of the chosen module to run. Channel_AWGN_LLR_gpu has one for CUDA and one for HIP,
// Channel_AWGN_LLR_prng_gpu one per *_PRNG backend; the batched modules run on the one API they have.
static spu::device_interface::compute_api channel_compute_api(const channel_impl impl)
{
    switch (impl)
    {
        case channel_impl::HIP:         return spu::device_interface::compute_api::HIP;
        case channel_impl::HIP_PRNG:    return spu::device_interface::compute_api::HIP;
        case channel_impl::HIP_BATCHED: return spu::device_interface::compute_api::HIP;
        case channel_impl::SYCL_PRNG:   return spu::device_interface::compute_api::SYCL;
        case channel_impl::SYCL_BATCHED: return spu::device_interface::compute_api::SYCL;
        case channel_impl::VULKAN_PRNG:    return spu::device_interface::compute_api::VULKAN;
        case channel_impl::VULKAN_BATCHED: return spu::device_interface::compute_api::VULKAN;
        default:                        return spu::device_interface::compute_api::CUDA;
    }
}

// Only backends actually compiled in are accepted, mirroring str_to_compute_api(): asking for one
// that was not built fails loudly rather than silently falling back to another.
static channel_impl str_to_channel_impl(const std::string& s, const char* opt)
{
    if (s == "CPU")            return channel_impl::CPU;
#ifdef DECODER_CUDA
    if (s == "CUDA")           return channel_impl::CUDA;
    if (s == "CUDA_BATCHED")   return channel_impl::CUDA_BATCHED;
#endif
#ifdef DECODER_HIP
    if (s == "HIP")            return channel_impl::HIP;
    if (s == "HIP_PRNG")       return channel_impl::HIP_PRNG;
    if (s == "HIP_BATCHED")    return channel_impl::HIP_BATCHED;
#endif
#ifdef DECODER_SYCL
    if (s == "SYCL_PRNG")      return channel_impl::SYCL_PRNG;
    if (s == "SYCL_BATCHED")   return channel_impl::SYCL_BATCHED;
#endif
#ifdef DECODER_VULKAN
    if (s == "VULKAN_PRNG")    return channel_impl::VULKAN_PRNG;
    if (s == "VULKAN_BATCHED") return channel_impl::VULKAN_BATCHED;
#endif

    std::cerr << "(EE) unsupported '" << opt << "' value '" << s
              << "' (expected CPU, CUDA, HIP, <API>_PRNG or <API>_BATCHED among the compiled backends: "
              << compiled_decoder_apis() << ")" << std::endl;
    std::exit(1);
}

// Pulls "--opt <value>" out of argv, erasing both tokens. The AFF3CT factory parser only knows the
// factory arguments, so leaving ours in place would make it report them as unknown.
static bool extract_option(std::vector<char*>& args, const char* opt, std::string& out)
{
    for (size_t i = 1; i < args.size(); i++)
    {
        if (std::strcmp(args[i], opt) != 0) continue;
        if (i + 1 >= args.size())
        {
            std::cerr << "(EE) '" << opt << "' expects a value." << std::endl;
            std::exit(1);
        }
        out = args[i + 1];
        args.erase(args.begin() + i, args.begin() + i + 2);
        return true;
    }
    return false;
}

// Same idea for a valueless switch: present or absent, one token to erase.
static bool extract_flag(std::vector<char*>& args, const char* opt)
{
    for (size_t i = 1; i < args.size(); i++)
        if (std::strcmp(args[i], opt) == 0)
        {
            args.erase(args.begin() + i);
            return true;
        }
    return false;
}

// The pipeline's stages, in the order init_utils() builds them. Named here so that --pip-threads
// can say which position is which when a list of the wrong length turns up.
//
// Unlike main_gpu.cpp, the channel has a stage of its own instead of heading the demodulate ->
// depuncture one, so it can be widened (or kept on a single thread) independently of the CPU-side
// demodulation, and its timing shows up on its own line in the stage statistics.
static const char* const stage_names[] = { "generate",
                                           "encode -> modulate",
                                           "add_noise",
                                           "demodulate -> depuncture",
                                           "decode_siho_gpu",
                                           "check_errors + send_count" };
static constexpr size_t n_stages = sizeof(stage_names) / sizeof(stage_names[0]);

// These are consumed before the factory parser runs, so they never appear in its own help output.
static void print_gpu_options_help()
{
    std::cout << "GPU parameter(s):" << std::endl;
    std::cout << "  --dev-id  <int>   Device id used by every GPU module                     [0]"
              << std::endl;
    std::cout << "  --plt-id  <int>   Platform id (only SYCL indexes devices by platform)    [0]"
              << std::endl;
    std::cout << "  --n-frames <int>  Frames per firing, for every module                    [1]"
              << std::endl;
    std::cout << "                    The *_BATCHED channels and decoders process all of them" << std::endl;
    std::cout << "                    in one launch; the others call their kernel per frame"   << std::endl;
    std::cout << "                    The *_LOOP decoders too, with the threads of one frame"   << std::endl;
    std::cout << "                    each looping over the frames of the launch"               << std::endl;
    std::cout << "  --dec-api <api>   Backend running the decoder task, one of {"
              << compiled_decoder_apis() << "}  [" << default_decoder_api() << "]" << std::endl;
    std::cout << "  --chn-api <api>   Channel implementation, one of                          [CUDA]"
              << std::endl;
    std::cout << "                    {CPU, CUDA, CUDA_BATCHED, HIP, HIP_PRNG, HIP_BATCHED," << std::endl;
    std::cout << "                     SYCL_PRNG, SYCL_BATCHED, VULKAN_PRNG, VULKAN_BATCHED};"     << std::endl;
    std::cout << "                    CUDA_BATCHED runs cuRAND, HIP_BATCHED hipRAND,"              << std::endl;
    std::cout << "                    SYCL_BATCHED and VULKAN_BATCHED the Philox generator,"       << std::endl;
    std::cout << "                    on all the frames of a firing in one launch"                 << std::endl;
    std::cout << "                    CUDA runs cuRAND and HIP hipRAND; HIP_PRNG, SYCL_PRNG"   << std::endl;
    std::cout << "                    and VULKAN_PRNG run the hand-written Philox4x32-10"      << std::endl;
    std::cout << "                    generator"                                                << std::endl;
    std::cout << "  --pip-threads <list>  Threads per pipeline stage           [1,4,1,1,1,1]"
              << std::endl;
    std::cout << "                    One comma-separated count per stage, in order:"                << std::endl;
    for (size_t i = 0; i < n_stages; i++)
        std::cout << "                      " << i << ": " << stage_names[i] << std::endl;
    std::cout << "                    Widening a stage replicates its modules, one per thread"       << std::endl;
    std::cout << "  --pip-buffers <int>  Slots of each inter-stage synchronization buffer   [3]"
              << std::endl;
    std::cout << "                    One firing per slot: how many firings a stage can hand"       << std::endl;
    std::cout << "                    over before the next stage takes them (at least 1)"           << std::endl;
    std::cout << "  --snr-min  <flt>  First Eb/N0 (dB) of the sweep                          [5.40]"
              << std::endl;
    std::cout << "  --snr-max  <flt>  Sweep runs while Eb/N0 < this value (dB)               [5.41]"
              << std::endl;
    std::cout << "  --snr-step <flt>  Eb/N0 increment (dB) between points                    [0.25]"
              << std::endl;
    std::cout << "  --dec-stage-copy  Run the decoder stage's adaptors in copy mode instead   [off]"
              << std::endl;
    std::cout << "                    of no-copy, so its Y_N/V_K socket buffers stop rotating"      << std::endl;
    std::cout << "                    from one frame to the next (see init_utils())"                << std::endl;
    std::cout << "  --no-stats        Do not collect nor print the per-task statistics        [off]"
              << std::endl;
    std::cout << "                    (with them, StreamPU keeps the GPU tasks synchronous and"     << std::endl;
    std::cout << "                    unfused: needed to measure SPU_GPU_ASYNC or SPU_GPU_FUSION)"  << std::endl;
    std::cout << std::endl;
    rt_options::print_help(std::cout);
    std::cout << std::endl;

    // These select *how* the work reaches the device rather than what runs, and they are set from
    // the environment only -- there is deliberately no command-line equivalent, so there is exactly
    // one place the choice can be made and no way for two of them to disagree.
    std::cout << "environment variables:" << std::endl;
    std::cout << "  SPU_GPU_DISPATCH_MODE  'cached' (default) or 'one_shot'"                        << std::endl;
    std::cout << "                    'cached' records the chain of kernels once and replays it -"   << std::endl;
    std::cout << "                    a VkCommandBuffer on Vulkan, a CUDA graph on CUDA - so a"      << std::endl;
    std::cout << "                    steady-state frame costs one submit. 'one_shot' reissues"      << std::endl;
    std::cout << "                    every kernel each frame. Same output either way; they differ"  << std::endl;
    std::cout << "                    in host-side launch cost. Sets StreamPU's own"                 << std::endl;
    std::cout << "                    SPU_{CUDA,VULKAN,HIP}_DISPATCH_MODE, each of which still"      << std::endl;
    std::cout << "                    overrides it for its backend"                                  << std::endl;
    std::cout << "  SPU_LDPC_PROFILE=1     Time each decode's host-side launch cost and, where the"  << std::endl;
    std::cout << "                    backend can report it, its device time; print a summary"      << std::endl;
    std::cout << "                    at the end of the run. Works on every decoder backend"        << std::endl;
    std::cout << "                    (SYCL reports the host side only, see the report's note)"     << std::endl;
#ifdef DECODER_VULKAN
    std::cout << "  SPU_LDPC_VULKAN_CHAIN  Vulkan decoder implementation, 'cached' (default) or"    << std::endl;
    std::cout << "                    'rebuilt'. 'cached' describes the dispatch chain once and"    << std::endl;
    std::cout << "                    reuses it (hits StreamPU's recorded-dispatch cache);"         << std::endl;
    std::cout << "                    'rebuilt' rebuilds it on every decode. Same output, they"     << std::endl;
    std::cout << "                    differ in host-side launch cost only"                         << std::endl;
#endif
    std::cout << std::endl;
}

static int extract_int_option(std::vector<char*>& args, const char* opt, const int def_value)
{
    std::string raw;
    if (!extract_option(args, opt, raw)) return def_value;

    try
    {
        size_t consumed = 0;
        const int value = std::stoi(raw, &consumed);
        if (consumed != raw.size() || value < 0) throw std::invalid_argument(raw);
        return value;
    }
    catch (const std::exception&)
    {
        std::cerr << "(EE) '" << opt << "' expects a non-negative integer (got '" << raw << "')."
                  << std::endl;
        std::exit(1);
    }
}

// Parses "--pip-threads 1,4,1,3,1" into one count per stage. One option rather than one per stage:
// the widths are only ever interesting as a set -- moving a thread from one stage to another is the
// experiment -- and a single list is what a sweep script can vary in one place.
static std::vector<int> extract_threads_list(std::vector<char*>& args,
                                             const char* opt,
                                             const std::vector<int>& def_value)
{
    std::string raw;
    if (!extract_option(args, opt, raw)) return def_value;

    std::vector<int> values;
    std::string field;
    std::istringstream stream(raw);
    while (std::getline(stream, field, ','))
    {
        // Tolerate the spaces a quoted "1, 4, 1, 3, 1" leaves behind.
        const size_t b = field.find_first_not_of(" \t");
        const size_t e = field.find_last_not_of(" \t");
        const std::string trimmed = (b == std::string::npos) ? "" : field.substr(b, e - b + 1);

        int value = 0;
        try
        {
            size_t consumed = 0;
            value = std::stoi(trimmed, &consumed);
            if (consumed != trimmed.size()) throw std::invalid_argument(trimmed);
        }
        catch (const std::exception&)
        {
            std::cerr << "(EE) '" << opt << "' expects comma-separated integers (got '" << field
                      << "')." << std::endl;
            std::exit(1);
        }

        // A stage cannot run on zero threads: the pipeline builds, then hangs with nothing executing
        // that stage, which is a much worse way to find out than an error here.
        if (value < 1)
        {
            std::cerr << "(EE) '" << opt << "' expects at least 1 thread per stage (got " << value
                      << " for stage " << values.size() << ", " << stage_names[values.size() % n_stages]
                      << ")." << std::endl;
            std::exit(1);
        }

        values.push_back(value);
    }

    if (values.size() != n_stages)
    {
        std::cerr << "(EE) '" << opt << "' expects " << n_stages << " comma-separated counts, one per "
                  << "pipeline stage (got " << values.size() << "):" << std::endl;
        for (size_t i = 0; i < n_stages; i++)
            std::cerr << "       stage " << i << ": " << stage_names[i] << std::endl;
        std::exit(1);
    }

    return values;
}

static float extract_float_option(std::vector<char*>& args, const char* opt, const float def_value)
{
    std::string raw;
    if (!extract_option(args, opt, raw)) return def_value;

    try
    {
        size_t consumed = 0;
        const float value = std::stof(raw, &consumed);
        if (consumed != raw.size()) throw std::invalid_argument(raw);
        return value;
    }
    catch (const std::exception&)
    {
        std::cerr << "(EE) '" << opt << "' expects a real number (got '" << raw << "')." << std::endl;
        std::exit(1);
    }
}

struct params
{
    // --pip-threads: one count per pipeline stage, in the order init_utils() builds them. Replicating
    // a stage clones its modules, so a GPU stage widened here gets one handler -- and one stream --
    // per thread.
    std::vector<int> pip_threads = { 1, 4, 1, 1, 1, 1 };
    // --pip-buffers: slots of every inter-stage synchronization buffer (Synchro_builder::set_buffer_size), one
    // firing per slot.
    int pip_buffers = 3;

    float  ebn0      = 5.40f; // SNR value (single point, kept for reference)
    float  ebn0_min  = 5.40f; // --snr-min:  first Eb/N0 of the sweep
    float  ebn0_max  = 5.41f; // --snr-max:  loop runs while ebn0 < ebn0_max
    float  ebn0_step = 0.25f; // --snr-step: Eb/N0 increment between points
    float  R;                  // code rate (R=K/N)

    bool dec_stage_copy = false; // --dec-stage-copy: copy adaptors around the decoder stage
    bool stats          = true;  // --no-stats: no per-task statistics (they keep the GPU tasks synchronous and unfused)
    rt_options::Options rt;      // --rt-stats, --pace and StreamPU's GPU runtime switches (rt_options.hpp)

#ifdef DECODER_VULKAN
    // SPU_LDPC_VULKAN_CHAIN: which of the two Vulkan decoder implementations decoders are built from.
    // Only read when the decoder actually runs on Vulkan; both are always compiled.
    sp_vulkan::decoder_impl dec_vk_chain = sp_vulkan::Vulkan_decoder::get_default_impl();
#endif

    // SPU_LDPC_PROFILE: time every decode's launch cost and, where the backend can report it, its
    // device time; a summary is printed once the pipeline has stopped. Backend independent.
    bool dec_profile = gpu_prof::enabled();

    // SPU_GPU_DISPATCH_MODE: replay a recorded chain (Vulkan command buffer / CUDA graph) or reissue
    // kernels every frame. Backend independent.
    gpu_dispatch::mode dispatch = gpu_dispatch::get();

    int dev_id      = 0;       // --dev-id:  GPU device id used by every GPU module
    int platform_id = 0;       // --plt-id:  GPU platform id (only SYCL indexes by platform)
    int n_frames    = 1;       // --n-frames: frames per firing, for every module
    bool dec_batched = false;  // --dec-api <API>_BATCHED: batched decoder module (of dec_api: CUDA, HIP, SYCL or VULKAN)
    bool dec_frame_loop = false; // --dec-api <API>_LOOP: the batched decoder module, frame-loop variant
    int dec_n_ite   = 10;      // --dec-ite: decoder iterations (read back from the codec factory)
    spu::device_interface::compute_api dec_api = // --dec-api: backend the decoder task executes on
        spu::device_interface::compute_api::NATIVE;
    channel_impl chn_api = channel_impl::CUDA; // --chn-api: CPU or CUDA channel module

    std::unique_ptr<factory::Source          > source;
    std::unique_ptr<factory::Codec_LDPC      > codec;
    std::unique_ptr<factory::Modem           > modem;
    std::unique_ptr<factory::Channel         > channel;
    std::unique_ptr<factory::Monitor_BFER    > monitor;
    std::unique_ptr<factory::Sink            > sink;
    std::unique_ptr<factory::Terminal        > terminal;
	std::unique_ptr<factory::Puncturer       > puncturer;
};
void init_params(int argc, char** argv, params &p);

struct modules
{
    std::unique_ptr<spu::module::Source<>>       source;
    std::unique_ptr<     module::Modem<>>        modem;
    // Exactly one of the three channels below is built (see --chn-api); 'channel' aliases it and
    // 'channel_task' names its single task, all flavours exposing the same CP/X_N/Y_N sockets.
    // channel_gpu serves CUDA and HIP, channel_gpu_prng HIP_PRNG, SYCL_PRNG and VULKAN_PRNG -- the
    // values of one module differ only by the codelet the task is told to execute.
    std::unique_ptr<     module::Channel<>>                     channel_cpu;
#if defined(DECODER_CUDA) || defined(DECODER_HIP) // cuRAND / hipRAND module (see Channel_AWGN_LLR_gpu.cpp)
	std::unique_ptr<     module::Channel_AWGN_LLR_gpu<float>>   channel_gpu;
#endif
	std::unique_ptr<module::Channel_AWGN_LLR_prng_gpu<float>>   channel_gpu_prng;
                    spu::module::Module*                        channel = nullptr;
                         std::string                            channel_task;
    std::unique_ptr<     module::Monitor_BFER<>> monitor;
    std::unique_ptr<spu::module::Sink<>>         sink;
    std::unique_ptr<     tools ::Codec_SIHO<>>   codec;
                         module::Encoder<>*      encoder;
                    spu::module::Module*        decoder = nullptr; // the decoder built (see --dec-api)
    std::unique_ptr<module::Decoder_LDPC_BP_flooding_gpu<float, int>> decoder_gpu; // per-frame GPU decoder: owns it
#ifdef DECODER_CUDA // batched CUDA modules (--chn-api / --dec-api CUDA_BATCHED)
    std::unique_ptr<module::Channel_AWGN_LLR_curand_batched>       channel_gpu_batched;
    std::unique_ptr<module::Decoder_LDPC_BP_flooding_cuda_batched> decoder_gpu_batched;
#endif
#ifdef DECODER_HIP // batched HIP modules (--chn-api HIP_BATCHED / --dec-api HIP_BATCHED, HIP_LOOP)
    std::unique_ptr<module::Channel_AWGN_LLR_hiprand_batched>     channel_hip_batched;
    std::unique_ptr<module::Decoder_LDPC_BP_flooding_hip_batched> decoder_hip_batched;
#endif
#ifdef DECODER_SYCL // batched SYCL modules (--chn-api SYCL_BATCHED / --dec-api SYCL_BATCHED, SYCL_LOOP)
    std::unique_ptr<module::Channel_AWGN_LLR_prng_sycl_batched>    channel_sycl_batched;
    std::unique_ptr<module::Decoder_LDPC_BP_flooding_sycl_batched> decoder_sycl_batched;
#endif
#ifdef DECODER_VULKAN // batched Vulkan modules (--chn-api / --dec-api VULKAN_BATCHED)
    std::unique_ptr<module::Channel_AWGN_LLR_prng_vulkan_batched>    channel_vk_batched;
    std::unique_ptr<module::Decoder_LDPC_BP_flooding_vulkan_batched> decoder_vk_batched;
#endif
						 //module::Decoder_SIHO<>* decoder;
	std::unique_ptr<     module::Puncturer_5G<>> puncturer;
};
void init_modules(const params &p, modules &m);

struct utils
{
                std::unique_ptr<     tools  ::Sigma<>  > noise;     // a sigma noise type
    std::vector<std::unique_ptr<spu::tools  ::Reporter>> reporters; // list of reporters displayed in the terminal
                std::unique_ptr<spu::tools  ::Terminal > terminal;  // manage the output text in the terminal
                std::unique_ptr<spu::runtime::Pipeline>  pipeline;
};
void init_utils(const params &p, const modules &m, utils &u);

int main(int argc, char** argv)
{
    // StreamPU will catch and manage sigint
    spu::tools::Signal_handler::init();
	spu::Devices_manager::explore_gpu_devices();

    // get the AFF3CT version
    const std::string v = "v" + std::to_string(tools::version_major()) + "." +
                                std::to_string(tools::version_minor()) + "." +
                                std::to_string(tools::version_release());

    std::cout << "#----------------------------------------------------------"      << std::endl;
    std::cout << "# This is a basic program using the AFF3CT library (" << v << ")" << std::endl;
    std::cout << "# Feel free to improve it as you want to fit your needs."         << std::endl;
    std::cout << "#----------------------------------------------------------"      << std::endl;
    std::cout << "#"                                                                << std::endl;

    params  p; init_params (argc, argv, p); // create and initialize the parameters from the command line with factories
    rt_options::apply_runtime(p.rt);       // before the pipeline is built (transfer mode, async stages...)
    modules m; init_modules(p, m         ); // create and initialize the modules

    // sockets binding (connect the sockets of the tasks = fill the input sockets with the output sockets)
    (*m.encoder)[      "encode::U_K"     ] = (*m.source )[   "generate::out_data" ];
	(*m.puncturer)[    "puncture::X_N1" ]  = (*m.encoder)[     "encode::X_N"      ];
    (*m.modem  )[    "modulate::X_N1"    ] = (*m.puncturer)[      "puncture::X_N2" ];
	(*m.channel)[ m.channel_task + "::X_N" ] = (*m.modem  )[   "modulate::X_N2"     ];
    (*m.modem  )[  "demodulate::Y_N1"    ] = (*m.channel)[ m.channel_task + "::Y_N" ];
	(*m.puncturer)[ "depuncture::Y_N1"   ] = (*m.modem  )[ "demodulate::Y_N2"     ];
    (*m.decoder)[ "decode_siho_gpu::Y_N" ]  = (*m.puncturer)[ "depuncture::Y_N2"    ];
    (*m.monitor)["check_errors::U"       ] = (*m.source )[   "generate::out_data" ];
    (*m.monitor)["check_errors::V"       ] = (*m.decoder)["decode_siho_gpu::V_K"      ];
    (*m.sink   )[  "send_count::in_count"] = (*m.source )[   "generate::out_count"];
    (*m.sink   )[  "send_count::in_data" ] = (*m.decoder)["decode_siho_gpu::V_K"      ];
    std::vector<float> sigma(p.n_frames); // one sigma per frame of a firing
    (*m.channel)[ m.channel_task + "::CP" ] = sigma;
    (*m.modem  )[  "demodulate::CP"      ] = sigma;

	// The GPU channels register one codelet per backend they support, so --chn-api picks between
	// them (channel_compute_api()); the CPU one has no device info to set at all. The decoder
	// registers one codelet per compiled backend, so --dec-api picks between them.
	if (p.chn_api != channel_impl::CPU)
		(*m.channel)(m.channel_task).set_execution_device_info({channel_compute_api(p.chn_api), p.dev_id, p.platform_id}, true);
	(*m.decoder)("decode_siho_gpu").set_execution_device_info({p.dec_api, p.dev_id, p.platform_id}, true);
#ifdef DECODER_VULKAN
	// The Vulkan codelet of the Philox channel writes its counter into a host-visible buffer that its previous dispatch
	// reads (src/vulkan/Channel_AWGN_LLR_prng_vulkan.cpp). In an asynchronous stage (--gpu-async) that dispatch may
	// still run: host feedback makes the task wait for it before the next call.
	if (p.chn_api == channel_impl::VULKAN_PRNG)
		m.channel->set_host_feedback(true);
#endif

    utils u; init_utils(p, m, u); // create and initialize the utils
    rt_options::apply(p.rt, *u.pipeline); // --rt-stats and --pace on the built pipeline

    // set the noise
    m.codec->set_noise(*u.noise);
    for (auto &m : u.pipeline->get_modules<tools::Interface_get_set_noise>())
        m->set_noise(*u.noise);

    // registering to noise updates
    u.noise->record_callback_update([&m](){ m.codec->notify_noise_update(); });
    for (auto &m : u.pipeline->get_modules<tools::Interface_notify_noise_update>())
        u.noise->record_callback_update([m](){ m->notify_noise_update(); });

    // set different seeds in the modules that uses PRNG
    std::mt19937 prng;
    for (auto &m : u.pipeline->get_modules<spu::tools::Interface_set_seed>())
        m->set_seed(prng());

    // display the BER/FER legend once, before sweeping the SNRs
    u.terminal->legend();

    // loop over the various SNRs (Eb/N0), simulating the BER/FER at each point
    for (auto ebn0 = p.ebn0_min; ebn0 < p.ebn0_max; ebn0 += p.ebn0_step)
    {
        // compute the current sigma for the channel noise
        const auto esn0 = tools::ebn0_to_esn0(ebn0, p.R, p.modem->bps);
        std::fill(sigma.begin(), sigma.end(), tools::esn0_to_sigma(esn0, p.modem->cpm_upf));

        // set_values fires the recorded callbacks, propagating the new noise to every module
        u.noise->set_values(sigma[0], ebn0, esn0);

        // display the performance (BER and FER) in real time (in a separate thread)
        u.terminal->start_temp_report();

        // run the pipeline until the monitor has gathered enough errors (is_done()) for this SNR,
        // the input file ends, or the user presses Ctrl+c
        u.pipeline->exec([&m]() -> bool
            {
                return m.monitor->is_done();
            });

        // display the performance (BER and FER) for this SNR in the terminal
        u.terminal->final_report();

        // the real-time statistics of this SNR point (--rt-stats, --pace), then a fresh count for the next one
        rt_options::show(p.rt, *u.pipeline);
        if (p.rt.rt_stats)
            u.pipeline->reset_rt_stats();

        // reset the monitor error counters before moving on to the next SNR
        m.monitor->reset();

        // stop the whole sweep if the user requested an interruption (Ctrl+c); otherwise the
        // remaining SNRs would be skipped through instantly as exec() keeps returning on the signal
        if (spu::tools::Signal_handler::is_sigint())
            break;
    }

    // display the statistics of the tasks (if enabled)
    if (p.stats)
    {
        auto stages = u.pipeline->get_stages();
        for (size_t s = 0; s < stages.size(); s++)
        {
            const int n_threads = stages[s]->get_n_threads();
            std::cout << "#" << std::endl << "# Pipeline stage " << s << " (" << n_threads << " thread(s)): " << std::endl;
            spu::tools::Stats::show(stages[s]->get_tasks_per_types(), true);
        }
    }
    // After the stage statistics, and after pipeline->exec() returned: the counters it reads are
    // written by the decoding threads without synchronisation, so they are only stable once those
    // threads have joined. Prints nothing when no decode was profiled.
    gpu_prof::print_report(std::cout);
    // The copies of StreamPU's adaptors between the CPU and the GPU stages, over the whole sweep
    // (also complete only once pipeline->exec() has returned). Prints nothing without copies.
    gpu_transfer::print_report(std::cout);

#ifdef DECODER_CUDA
    // launch timings of the batched CUDA modules, one entry per firing (nothing when they are not used)
    for (auto* chn : u.pipeline->get_modules<module::Channel_AWGN_LLR_curand_batched>())
        chn->dump_profiling(std::cout);
    for (auto* dec : u.pipeline->get_modules<module::Decoder_LDPC_BP_flooding_cuda_batched>())
        dec->dump_profiling(std::cout);
#endif
#ifdef DECODER_HIP
    // same for the batched HIP modules
    for (auto* chn : u.pipeline->get_modules<module::Channel_AWGN_LLR_hiprand_batched>())
        chn->dump_profiling(std::cout);
    for (auto* dec : u.pipeline->get_modules<module::Decoder_LDPC_BP_flooding_hip_batched>())
        dec->dump_profiling(std::cout);
#endif
#ifdef DECODER_SYCL
    // same for the batched SYCL modules
    for (auto* chn : u.pipeline->get_modules<module::Channel_AWGN_LLR_prng_sycl_batched>())
        chn->dump_profiling(std::cout);
    for (auto* dec : u.pipeline->get_modules<module::Decoder_LDPC_BP_flooding_sycl_batched>())
        dec->dump_profiling(std::cout);
#endif
#ifdef DECODER_VULKAN
    // same for the batched Vulkan modules
    for (auto* chn : u.pipeline->get_modules<module::Channel_AWGN_LLR_prng_vulkan_batched>())
        chn->dump_profiling(std::cout);
    for (auto* dec : u.pipeline->get_modules<module::Decoder_LDPC_BP_flooding_vulkan_batched>())
        dec->dump_profiling(std::cout);
#endif
    rt_options::print_runtime(std::cout);
    std::cout << "#" << std::endl << "# End of the simulation" << std::endl;

    return 0;
}

void init_params(int argc, char** argv, params &p)
{
    // Consume our GPU options first, then hand what is left to the AFF3CT factory parser.
    std::vector<char*> args(argv, argv + argc);
    p.dev_id      = extract_int_option(args, "--dev-id", p.dev_id);
    p.platform_id = extract_int_option(args, "--plt-id", p.platform_id);
    p.n_frames    = extract_int_option(args, "--n-frames", p.n_frames);
    if (p.n_frames < 1)
    {
        std::cerr << "(EE) '--n-frames' must be at least 1." << std::endl;
        std::exit(1);
    }

    std::string api_str = default_decoder_api();
    extract_option(args, "--dec-api", api_str);
    // <API>_BATCHED: the batched decoder module of that API, which runs on it; <API>_LOOP: the same module, with its
    // frame-loop kernels (the threads of one frame, each looping over the frames of the launch)
#ifdef DECODER_CUDA
    if (api_str == "CUDA_BATCHED")   { p.dec_batched = true; p.dec_api = spu::device_interface::compute_api::CUDA;   }
    if (api_str == "CUDA_LOOP")      { p.dec_batched = true; p.dec_frame_loop = true; p.dec_api = spu::device_interface::compute_api::CUDA; }
#endif
#ifdef DECODER_HIP
    if (api_str == "HIP_BATCHED")    { p.dec_batched = true; p.dec_api = spu::device_interface::compute_api::HIP;    }
    if (api_str == "HIP_LOOP")       { p.dec_batched = true; p.dec_frame_loop = true; p.dec_api = spu::device_interface::compute_api::HIP; }
#endif
#ifdef DECODER_SYCL
    if (api_str == "SYCL_BATCHED")   { p.dec_batched = true; p.dec_api = spu::device_interface::compute_api::SYCL;   }
    if (api_str == "SYCL_LOOP")      { p.dec_batched = true; p.dec_frame_loop = true; p.dec_api = spu::device_interface::compute_api::SYCL; }
#endif
#ifdef DECODER_VULKAN
    if (api_str == "VULKAN_BATCHED") { p.dec_batched = true; p.dec_api = spu::device_interface::compute_api::VULKAN; }
    if (api_str == "VULKAN_LOOP")    { p.dec_batched = true; p.dec_frame_loop = true; p.dec_api = spu::device_interface::compute_api::VULKAN; }
#endif
    if (!p.dec_batched) p.dec_api = str_to_compute_api(api_str, "--dec-api");

    std::string chn_str = "CUDA";
    extract_option(args, "--chn-api", chn_str);
    p.chn_api = str_to_channel_impl(chn_str, "--chn-api");

    p.pip_threads = extract_threads_list(args, "--pip-threads", p.pip_threads);
    p.pip_buffers = extract_int_option(args, "--pip-buffers", p.pip_buffers);
    if (p.pip_buffers < 1) // StreamPU's adaptors throw on an empty buffer
    {
        std::cerr << "(EE) '--pip-buffers' must be at least 1." << std::endl;
        std::exit(1);
    }

    p.ebn0_min  = extract_float_option(args, "--snr-min",  p.ebn0_min);
    p.ebn0_max  = extract_float_option(args, "--snr-max",  p.ebn0_max);
    p.ebn0_step = extract_float_option(args, "--snr-step", p.ebn0_step);
    if (p.ebn0_step <= 0.f)
    {
        std::cerr << "(EE) '--snr-step' must be strictly positive (got " << p.ebn0_step << ")."
                  << std::endl;
        std::exit(1);
    }

    p.dec_stage_copy = extract_flag(args, "--dec-stage-copy");
    p.stats          = !extract_flag(args, "--no-stats");
    p.rt             = rt_options::extract(args);

    // No parsing for the dispatch mode, the decoder profiling or the Vulkan chain implementation:
    // all three are read from the environment where 'p' was initialised, and the environment is the
    // only place they can be set. See print_help() for the variable names.

    p.source   = std::unique_ptr<factory::Source          >(new factory::Source          ());
    p.codec    = std::unique_ptr<factory::Codec_LDPC      >(new factory::Codec_LDPC      ());
    p.modem    = std::unique_ptr<factory::Modem           >(new factory::Modem           ());
    p.channel  = std::unique_ptr<factory::Channel         >(new factory::Channel         ());
    p.monitor  = std::unique_ptr<factory::Monitor_BFER    >(new factory::Monitor_BFER    ());
    p.sink     = std::unique_ptr<factory::Sink            >(new factory::Sink            ());
    p.terminal = std::unique_ptr<factory::Terminal        >(new factory::Terminal        ());
	p.puncturer = std::unique_ptr<factory::Puncturer      >(new factory::Puncturer       ());

    std::vector<factory::Factory*> params_list = { p.source  .get(), p.codec  .get(), p.puncturer.get(), p.modem.get(),
                                                   p.channel .get(), p.monitor.get(), p.sink .get(),
                                                   p.terminal.get()                                  };

    // parse the command for the given parameters and fill them
    tools::Command_parser cp((int)args.size(), args.data(), params_list, true);
    if (cp.parsing_failed())
    {
        cp.print_help    ();
        print_gpu_options_help();
        cp.print_warnings();
        cp.print_errors  ();
        std::exit(1);
    }

    std::cout << "# Simulation parameters: " << std::endl;
    tools::Header::print_parameters(params_list); // display the headers (= print the AFF3CT parameters on the screen)
    std::cout << "# * GPU ---------------------------------------------" << std::endl;
    std::cout << "#    ** Pipeline threads / stage      = ";
    for (size_t i = 0; i < p.pip_threads.size(); i++)
        std::cout << (i ? "," : "") << p.pip_threads[i];
    std::cout << std::endl;
    std::cout << "#    ** Pipeline buffer slots         = " << p.pip_buffers << std::endl;
    std::cout << "#    ** SNR min  (Eb/N0, dB)          = " << p.ebn0_min  << std::endl;
    std::cout << "#    ** SNR max  (Eb/N0, dB)          = " << p.ebn0_max  << std::endl;
    std::cout << "#    ** SNR step (Eb/N0, dB)          = " << p.ebn0_step << std::endl;
    std::cout << "#    ** Device id                     = " << p.dev_id      << std::endl;
    std::cout << "#    ** Platform id                   = " << p.platform_id << std::endl;
    std::cout << "#    ** Frames per firing             = " << p.n_frames    << std::endl;
    std::cout << "#    ** Decoder API                   = " << api_str
              << " (compiled: " << compiled_decoder_apis() << ")" << std::endl;
    std::cout << "#    ** Channel API                   = " << chn_str << std::endl;
    std::cout << "#    ** Decoder stage adaptors        = " << (p.dec_stage_copy ? "copy" : "no-copy")
              << std::endl;
    std::cout << "#    ** Task statistics               = " << (p.stats ? "on" : "off") << std::endl;
#ifdef DECODER_VULKAN
    if (p.dec_api == spu::device_interface::compute_api::VULKAN && !p.dec_batched) // per-frame decoder only
    {
        std::cout << "#    ** Vulkan dispatch chain         = "
                  << sp_vulkan::Vulkan_decoder::impl_to_str(p.dec_vk_chain) << std::endl;
    }
#endif
    std::cout << "#    ** Decode profiling              = " << (p.dec_profile ? "on" : "off") << std::endl;
    std::cout << "#    ** GPU dispatch                  = " << gpu_dispatch::describe() << std::endl;
    std::cout << "#    ** GPU transfer                  = " << gpu_transfer::describe() << std::endl;
    rt_options::print_params(p.rt, std::cout);
    std::cout << "#" << std::endl;
    cp.print_warnings();

    // The GPU decoder is built by hand rather than through the codec factory, so take the iteration
    // count from the factory (i.e. from --dec-ite) instead of repeating a literal at its call site.
    if (auto* dec_ldpc = dynamic_cast<const factory::Decoder_LDPC*>(p.codec->dec.get()))
        p.dec_n_ite = dec_ldpc->n_ite;

     p.R = (float)p.codec->enc->K / (float)p.puncturer->N; // compute the code rate
}

void init_modules(const params &p, modules &m)
{
    m.source  = std::unique_ptr<spu::module::Source      <>>(p.source ->build());
    m.codec   = std::unique_ptr<     tools ::Codec_SIHO  <>>(p.codec  ->build());
    m.modem   = std::unique_ptr<     module::Modem       <>>(p.modem  ->build());
#ifdef DECODER_CUDA
	// Unreachable without CUDA anyway -- str_to_channel_impl() only accepts "CUDA" when it is compiled
	// in -- but the module itself only exists then, so naming it has to be guarded too.
	if (p.chn_api == channel_impl::CUDA_BATCHED)
	{
		m.channel_gpu_batched.reset(new aff3ct::module::Channel_AWGN_LLR_curand_batched(p.channel.get()->N, p.channel.get()->seed));
		m.channel             = m.channel_gpu_batched.get();
	}
	else if (p.chn_api == channel_impl::CUDA)
	{
		m.channel_gpu = std::unique_ptr<module::Channel_AWGN_LLR_gpu<float>>(new aff3ct::module::Channel_AWGN_LLR_gpu<float> (p.channel.get()->N, p.channel.get()->seed, p.dev_id, p.platform_id));
		m.channel     = m.channel_gpu.get();
	}
	else
#endif
#ifdef DECODER_HIP
	if (p.chn_api == channel_impl::HIP_BATCHED)
	{
		m.channel_hip_batched.reset(new aff3ct::module::Channel_AWGN_LLR_hiprand_batched(p.channel.get()->N, p.channel.get()->seed));
		m.channel             = m.channel_hip_batched.get();
	}
	else if (p.chn_api == channel_impl::HIP) // the hipRAND codelet of the cuRAND module
	{
		m.channel_gpu = std::unique_ptr<module::Channel_AWGN_LLR_gpu<float>>(new aff3ct::module::Channel_AWGN_LLR_gpu<float> (p.channel.get()->N, p.channel.get()->seed, p.dev_id, p.platform_id));
		m.channel     = m.channel_gpu.get();
	}
	else
#endif
#ifdef DECODER_SYCL
	if (p.chn_api == channel_impl::SYCL_BATCHED)
	{
		m.channel_sycl_batched.reset(new aff3ct::module::Channel_AWGN_LLR_prng_sycl_batched(p.channel.get()->N, p.channel.get()->seed));
		m.channel              = m.channel_sycl_batched.get();
	}
	else
#endif
#ifdef DECODER_VULKAN
	if (p.chn_api == channel_impl::VULKAN_BATCHED)
	{
		m.channel_vk_batched.reset(new aff3ct::module::Channel_AWGN_LLR_prng_vulkan_batched(p.channel.get()->N, p.channel.get()->seed, p.dev_id));
		m.channel            = m.channel_vk_batched.get();
	}
	else
#endif
	if (p.chn_api != channel_impl::CPU) // any of the *_PRNG flavours: one module, one codelet each
	{
		m.channel_gpu_prng = std::unique_ptr<module::Channel_AWGN_LLR_prng_gpu<float>>(new aff3ct::module::Channel_AWGN_LLR_prng_gpu<float> (p.channel.get()->N, p.channel.get()->seed, p.dev_id, p.platform_id));
		m.channel          = m.channel_gpu_prng.get();
	}
	else
	{
		m.channel_cpu = std::unique_ptr<module::Channel<>>(p.channel->build());
		m.channel     = m.channel_cpu.get();
	}
	m.channel_task = channel_task_name(p.chn_api);
    m.monitor = std::unique_ptr<     module::Monitor_BFER<>>(p.monitor->build());
    m.sink    = std::unique_ptr<spu::module::Sink        <>>(p.sink   ->build());
    m.encoder = &m.codec->get_encoder();
#ifdef DECODER_CUDA
    if (p.dec_batched && p.dec_api == spu::device_interface::compute_api::CUDA)
    {
        m.decoder_gpu_batched.reset(new aff3ct::module::Decoder_LDPC_BP_flooding_cuda_batched(p.codec.get()->K, p.codec->enc.get()->N_cw, p.puncturer.get()->N, p.dec_n_ite, p.dec_frame_loop));
        m.decoder = m.decoder_gpu_batched.get();
    }
    else
#endif
#ifdef DECODER_HIP
    if (p.dec_batched && p.dec_api == spu::device_interface::compute_api::HIP)
    {
        m.decoder_hip_batched.reset(new aff3ct::module::Decoder_LDPC_BP_flooding_hip_batched(p.codec.get()->K, p.codec->enc.get()->N_cw, p.puncturer.get()->N, p.dec_n_ite, p.dec_frame_loop));
        m.decoder = m.decoder_hip_batched.get();
    }
    else
#endif
#ifdef DECODER_SYCL
    if (p.dec_batched && p.dec_api == spu::device_interface::compute_api::SYCL)
    {
        m.decoder_sycl_batched.reset(new aff3ct::module::Decoder_LDPC_BP_flooding_sycl_batched(p.codec.get()->K, p.codec->enc.get()->N_cw, p.puncturer.get()->N, p.dec_n_ite, p.dec_frame_loop));
        m.decoder = m.decoder_sycl_batched.get();
    }
    else
#endif
#ifdef DECODER_VULKAN
    if (p.dec_batched && p.dec_api == spu::device_interface::compute_api::VULKAN)
    {
        m.decoder_vk_batched.reset(new aff3ct::module::Decoder_LDPC_BP_flooding_vulkan_batched(p.codec.get()->K, p.codec->enc.get()->N_cw, p.puncturer.get()->N, p.dec_n_ite, p.dev_id, p.dec_frame_loop));
        m.decoder = m.decoder_vk_batched.get();
    }
    else
#endif
    {
        m.decoder_gpu.reset(new aff3ct::module::Decoder_LDPC_BP_flooding_gpu<float, int>(p.codec.get()->K, p.codec->enc.get()->N_cw, p.puncturer.get()->N, p.dec_n_ite, p.dev_id, p.platform_id));
        m.decoder = m.decoder_gpu.get();
    }
	//m.decoder = &m.codec->get_decoder_siho();
	// Building the puncturer
	std::vector<bool> pct_pattern;
    m.puncturer = std::unique_ptr<module::Puncturer_5G<>> (new module::Puncturer_5G <int, float> (p.puncturer.get()->K, p.puncturer.get()->N,  p.codec->enc.get()->N_cw,  pct_pattern));

    // --n-frames: set before the sockets are bound and the pipeline is built, which are sized from it
    for (spu::module::Module* mod : std::vector<spu::module::Module*>{ m.source.get(), m.encoder, m.puncturer.get(),
                                                                         m.modem.get(), m.channel, m.decoder,
                                                                         m.monitor.get(), m.sink.get() })
        mod->set_n_frames((size_t)p.n_frames);

    // prevent the monitor to stop the pipeline
    //m.monitor->disable_is_done(true);
}

void init_utils(const params &p, const modules &m, utils &u)
{
    u.pipeline.reset(spu::tools::Pipeline_builder()
        .add_task_for_checking((*m.source)("generate")) //     first task to build the sequence and check with pipeline
        // ------------------------------------------------------------------------------------------------------------
        .add_stage(spu::tools::Pipeline_builder::Stage_builder() // ------------------------------------------- STAGE 0
            .add_first_task((*m.source)("generate")) //                                         first task of the stage
            .add_last_task((*m.source)("generate")) //                                          last  task of the stage
            .set_n_threads(p.pip_threads[0])) //                                       --pip-threads[0]
        // ------------------------------------------------------------------------------------------------------------
        .configure_interstage_synchro(spu::tools::Pipeline_builder::Synchro_builder() // ---------- INTER-STAGE 0 <-> 1
            .set_buffer_size((size_t)p.pip_buffers) //                                                    --pip-buffers
            .set_active_waiting(false)) //                                          passive waiting for synchronization
        // ------------------------------------------------------------------------------------------------------------
        .add_stage(spu::tools::Pipeline_builder::Stage_builder() // ------------------------------------------- STAGE 1
            .add_first_task((*m.encoder)("encode")) //                                          first task of the stage
            .add_last_task((*m.modem)("modulate"))  //                                      last  task of the stage
            .set_n_threads(p.pip_threads[1])) //                                       --pip-threads[1]
        // ------------------------------------------------------------------------------------------------------------
        .configure_interstage_synchro(spu::tools::Pipeline_builder::Synchro_builder() // ---------- INTER-STAGE 1 <-> 2
            .set_buffer_size((size_t)p.pip_buffers) //                                                    --pip-buffers
            .set_active_waiting(false)) //                                          passive waiting for synchronization

        .add_stage(spu::tools::Pipeline_builder::Stage_builder() // ------------------------------------------- STAGE 2
            .add_first_task((*m.channel)(m.channel_task)) //                                    first task of the stage
            .add_last_task((*m.channel)(m.channel_task)) //                                     last  task of the stage
            .set_n_threads(p.pip_threads[2])) //                                       --pip-threads[2]
        // ------------------------------------------------------------------------------------------------------------
        .configure_interstage_synchro(spu::tools::Pipeline_builder::Synchro_builder() // ---------- INTER-STAGE 2 <-> 3
            .set_buffer_size((size_t)p.pip_buffers) //                                                    --pip-buffers
            .set_active_waiting(false)) //                                          passive waiting for synchronization
        // ------------------------------------------------------------------------------------------------------------
        .add_stage(spu::tools::Pipeline_builder::Stage_builder() // ------------------------------------------- STAGE 3
            .add_first_task((*m.modem)("demodulate")) //                                        first task of the stage
            .add_last_task((*m.puncturer)("depuncture")) //                                     last  task of the stage
            .set_n_threads(p.pip_threads[3])) //                                       --pip-threads[3]
        // ------------------------------------------------------------------------------------------------------------
        .configure_interstage_synchro(spu::tools::Pipeline_builder::Synchro_builder() // ---------- INTER-STAGE 3 <-> 4
            .set_buffer_size((size_t)p.pip_buffers) //                                                    --pip-buffers
            .set_active_waiting(false)) //                                          passive waiting for synchronization
        // ------------------------------------------------------------------------------------------------------------
        .add_stage(spu::tools::Pipeline_builder::Stage_builder() // ------------------------------------------- STAGE 4
            .add_first_task((*m.decoder)("decode_siho_gpu")) //                                 first task of the stage
            .add_last_task((*m.decoder)("decode_siho_gpu")) //                                  last  task of the stage
            .set_n_threads(p.pip_threads[4])) //                                       --pip-threads[4]
        // ------------------------------------------------------------------------------------------------------------
        .configure_interstage_synchro(spu::tools::Pipeline_builder::Synchro_builder() // ---------- INTER-STAGE 4 <-> 5
            .set_buffer_size((size_t)p.pip_buffers) //                                                    --pip-buffers
            .set_active_waiting(false)) //                                          passive waiting for synchronization
        // ------------------------------------------------------------------------------------------------------------
        .add_stage(spu::tools::Pipeline_builder::Stage_builder() // ------------------------------------------- STAGE 5
            .set_first_tasks({&(*m.monitor)("check_errors"), //                            two first tasks of the stage
                              &(*m.sink)("send_count")}) //                  (and NO need for a last task in this case)
            .set_n_threads(p.pip_threads[5])) //                                       --pip-threads[5]
        // ------------------------------------------------------------------------------------------------------------
        .build_ptr()); //               finally allocate and initialize a new pipeline from all the previous parameters

	// Setting the number of frames 
	//u.pipeline->set_n_frames(2);

	// --dec-stage-copy: take the decoder stage out of no-copy mode.
	//
	// In no-copy mode an Adaptor_m_to_n hands the stage a buffer out of its pool and takes it back
	// on push, so the decode task sees a *different* Y_N (and V_K) allocation almost every frame.
	// That is free on the CPU side, but it is death for anything keyed on the buffer identity: the
	// Vulkan backend's recorded command buffers bake the descriptor sets -- hence the buffers --
	// into the recording, so a rotating socket is a cache miss per frame in
	// VulkanStream::find_recorded_dispatch(), and once its 8 entries are full every frame pays a
	// full re-record. In copy mode the adaptor memcpy's in and out of the stage's own sockets
	// instead, which keeps a single pair of allocations alive for the whole run and turns those
	// misses into hits.
	//
	// Worth measuring both ways: the copy is two memcpy per frame (N_cw floats in, K ints out)
	// against a full descriptor-set + command-buffer rebuild per frame.
	if (p.dec_stage_copy)
	{
		bool found = false;
		for (auto* stage : u.pipeline->get_stages())
		{
			for (auto& type : stage->get_tasks_per_types())
				for (auto& tsk : type)
					if (tsk->get_name().find("decode_siho_gpu") != std::string::npos) found = true;

			if (found)
			{
				stage->set_no_copy_mode(false);
				break;
			}
		}
		if (!found)
			std::cerr << "(WW) '--dec-stage-copy': no pipeline stage holds 'decode_siho_gpu'." << std::endl;
	}

    std::ofstream f("pipeline.dot");
    u.pipeline->export_dot(f);

    // create a sigma noise type
    u.noise = std::unique_ptr<tools::Sigma<>>(new tools::Sigma<>());
    // report the noise values (Es/N0 and Eb/N0)
    u.reporters.push_back(std::unique_ptr<spu::tools::Reporter>(new tools::Reporter_noise<>(*u.noise)));
    // report the bit/frame error rates
    u.reporters.push_back(std::unique_ptr<spu::tools::Reporter>(new tools::Reporter_BFER<>(*m.monitor)));
    // report the simulation throughputs
    u.reporters.push_back(std::unique_ptr<spu::tools::Reporter>(new tools::Reporter_throughput<>(*m.monitor)));
    // create a terminal that will display the collected data from the reporters
    u.terminal = std::unique_ptr<spu::tools::Terminal>(p.terminal->build(u.reporters));

    // configuration of the pipeline tasks
    for (auto& type : u.pipeline->get_tasks_per_types()) for (auto& tsk : type)
    {
        tsk->set_debug      (false); // disable the debug mode
        tsk->set_debug_limit(16   ); // display only the 16 first bits if the debug mode is enabled
        tsk->set_stats      (p.stats); // enable the statistics, unless '--no-stats'

        // enable the fast mode (= disable the useless verifs in the tasks) if there is no debug and stats modes
        if (!tsk->is_debug() && !tsk->is_stats())
            tsk->set_fast(true);
    }
}