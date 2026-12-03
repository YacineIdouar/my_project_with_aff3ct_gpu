/*!
 * \file
 * \brief Options of the pipeline mains for real-time (RT) statistics, pacing, and StreamPU's GPU runtime switches.
 *
 * Each option calls StreamPU's API (Device/Gpu_batch.hpp, Pipeline::set_rt_stats / set_rt_pacing, Stats::show_rt).
 * When an option is not given, StreamPU's environment variables still apply (SPU_GPU_FUSION, SPU_GPU_ASYNC,
 * SPU_GPU_WAIT, SPU_GPU_TRANSFER, SPU_GPU_TRANSFER_DEPTH).
 *
 * Use in a main (the options are taken out of argv before AFF3CT's parser sees them):
 *   1. 'auto rto = rt_options::extract(args)' with the other GPU options;
 *   2. 'rt_options::apply_runtime(rto)' before the pipeline is built;
 *   3. 'rt_options::apply(rto, pipeline)' after it is built, before 'exec()';
 *   4. 'rt_options::show(rto, pipeline)' after an 'exec()' (then 'pipeline.reset_rt_stats()' for the next one).
 */

#pragma once

#include <cstdlib>
#include <cstring>
#include <iostream>
#include <string>
#include <vector>

#include <streampu.hpp>

namespace rt_options
{
struct Options
{
    bool rt_stats = false;       // --rt-stats (or --pace)
    int rt_skip = 0;             // --rt-skip: first executions per stage thread not recorded
    double pace = 0.;            // --pace: firings per second at the source, 0 = as fast as possible
    std::string gpu_transfer;    // --gpu-transfer: "", "auto", "swap" or "copy"
    int gpu_transfer_depth = 0;  // --gpu-transfer-depth: 0 = StreamPU's default
    bool gpu_async = false;      // --gpu-async
    std::string gpu_wait;        // --gpu-wait: "", "block" or "poll"
    bool gpu_fusion_off = false; // --gpu-fusion-off
};

namespace detail
{
inline bool
take_value(std::vector<char*>& args, const char* opt, std::string& out)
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

inline bool
take_flag(std::vector<char*>& args, const char* opt)
{
    for (size_t i = 1; i < args.size(); i++)
        if (std::strcmp(args[i], opt) == 0)
        {
            args.erase(args.begin() + i);
            return true;
        }
    return false;
}

inline double
to_number(const std::string& raw, const char* opt)
{
    try
    {
        size_t consumed = 0;
        const double v = std::stod(raw, &consumed);
        if (consumed != raw.size() || v < 0.) throw std::invalid_argument(raw);
        return v;
    }
    catch (const std::exception&)
    {
        std::cerr << "(EE) '" << opt << "' expects a non-negative number (got '" << raw << "')." << std::endl;
        std::exit(1);
    }
}
}

//! Takes the options out of 'args' (argv) and returns them; exits with a message on a wrong value.
inline Options
extract(std::vector<char*>& args)
{
    Options o;
    std::string raw;
    if (detail::take_value(args, "--pace", raw)) o.pace = detail::to_number(raw, "--pace");
    o.rt_stats = detail::take_flag(args, "--rt-stats") || o.pace > 0.;
    if (detail::take_value(args, "--rt-skip", raw)) o.rt_skip = (int)detail::to_number(raw, "--rt-skip");
    if (detail::take_value(args, "--gpu-transfer", o.gpu_transfer) && o.gpu_transfer != "auto" &&
        o.gpu_transfer != "swap" && o.gpu_transfer != "copy")
    {
        std::cerr << "(EE) '--gpu-transfer' expects auto, swap or copy (got '" << o.gpu_transfer << "')." << std::endl;
        std::exit(1);
    }
    if (detail::take_value(args, "--gpu-transfer-depth", raw))
        o.gpu_transfer_depth = (int)detail::to_number(raw, "--gpu-transfer-depth");
    o.gpu_async = detail::take_flag(args, "--gpu-async");
    if (detail::take_value(args, "--gpu-wait", o.gpu_wait) && o.gpu_wait != "block" && o.gpu_wait != "poll")
    {
        std::cerr << "(EE) '--gpu-wait' expects block or poll (got '" << o.gpu_wait << "')." << std::endl;
        std::exit(1);
    }
    o.gpu_fusion_off = detail::take_flag(args, "--gpu-fusion-off");
    return o;
}

inline void
print_help(std::ostream& out)
{
    out << "real-time statistics and StreamPU's GPU runtime (an option not given leaves StreamPU's SPU_GPU_*"
        << std::endl
        << "environment variable in charge):" << std::endl;
    out << "  --rt-stats        Per-firing latency percentiles of each stage and end to end, after each   [off]"
        << std::endl
        << "                    SNR point (StreamPU's RT statistics)" << std::endl;
    out << "  --rt-skip <int>   Warm-up executions per stage thread left out of --rt-stats               [0]"
        << std::endl;
    out << "  --pace <flt>      Firings per second entering the pipeline (one firing = --n-frames      [0]"
        << std::endl
        << "                    frames), like a radio's slot rate; implies --rt-stats" << std::endl;
    out << "  --gpu-transfer <mode>  Buffers between CPU and GPU stages: auto, swap (shared or managed  [env]"
        << std::endl
        << "                    memory) or copy (device memory, copies on a separate stream)" << std::endl;
    out << "  --gpu-transfer-depth <int>  Device buffers per copied socket                         [env]"
        << std::endl;
    out << "  --gpu-async       An all-GPU stage launches a firing and goes on without waiting          [off]"
        << std::endl;
    out << "  --gpu-wait <mode> How a thread waits for the GPU: block or poll                         [env]"
        << std::endl;
    out << "  --gpu-fusion-off  One launch and one wait per GPU task, no fused run per stage           [off]"
        << std::endl;
    out << "                    Note: the per-task statistics (on unless --no-stats) take every task" << std::endl
        << "                    out of the fused runs and the asynchronous stages" << std::endl;
}

//! The values, for the simulation's parameter header.
inline void
print_params(const Options& o, std::ostream& out)
{
    out << "#    ** RT statistics                 = "
        << (o.rt_stats ? "on (skip " + std::to_string(o.rt_skip) + ")" : std::string("off")) << std::endl;
    out << "#    ** Pace (firings/s)              = " << (o.pace > 0. ? std::to_string(o.pace) : std::string("none"))
        << std::endl;
    out << "#    ** GPU fusion / async / wait     = " << (o.gpu_fusion_off ? "off" : "env") << " / "
        << (o.gpu_async ? "on" : "env") << " / " << (o.gpu_wait.empty() ? "env" : o.gpu_wait) << std::endl;
    out << "#    ** GPU transfer (depth)          = " << (o.gpu_transfer.empty() ? "env" : o.gpu_transfer) << " ("
        << (o.gpu_transfer_depth ? std::to_string(o.gpu_transfer_depth) : std::string("env")) << ")" << std::endl;
}

//! Before the pipeline is built: StreamPU reads the transfer mode when it allocates the buffers between the stages.
inline void
apply_runtime(const Options& o)
{
    namespace di = spu::device_interface;
    if (o.gpu_fusion_off) setenv("SPU_GPU_FUSION", "0", 1);
    if (o.gpu_transfer == "auto") di::gpu_transfer_set_mode(di::gpu_transfer::AUTO);
    if (o.gpu_transfer == "swap") di::gpu_transfer_set_mode(di::gpu_transfer::SWAP);
    if (o.gpu_transfer == "copy") di::gpu_transfer_set_mode(di::gpu_transfer::COPY);
    if (o.gpu_transfer_depth > 0) di::gpu_transfer_set_depth((size_t)o.gpu_transfer_depth);
    if (o.gpu_async) di::gpu_async_set_enabled(true);
    if (o.gpu_wait == "block") di::gpu_wait_set_mode(di::gpu_wait::BLOCK);
    if (o.gpu_wait == "poll") di::gpu_wait_set_mode(di::gpu_wait::POLL);
}

//! After the pipeline is built, before 'exec()'. Pacing is only active with the RT statistics on.
template<class Runtime>
void
apply(const Options& o, Runtime& r)
{
    if (!o.rt_stats) return;
    r.set_rt_stats(true, (size_t)o.rt_skip);
    if (o.pace > 0.) r.set_rt_pacing(1e9 / o.pace);
}

//! After an 'exec()': the RT statistics table (nothing without --rt-stats).
template<class Runtime>
void
show(const Options& o, const Runtime& r, std::ostream& out = std::cout)
{
    if (!o.rt_stats) return;
    out << "#" << std::endl << "# Real-time statistics";
    if (o.pace > 0.) out << " (paced at " << o.pace << " firings/s)";
    out << ":" << std::endl;
    spu::tools::Stats::show_rt(r, true, true, out);
}

//! The GPU runtime settings the run used, once at the end.
inline void
print_runtime(std::ostream& out = std::cout)
{
    namespace di = spu::device_interface;
    out << "# GPU runtime: fusion " << (di::gpu_fusion_enabled() ? "on" : "off") << ", async stages "
        << (di::gpu_async_enabled() ? "on" : "off") << ", wait " << di::gpu_wait_to_string(di::gpu_wait_mode())
        << ", transfer " << di::gpu_transfer_to_string(di::gpu_transfer_mode()) << " (depth "
        << di::gpu_transfer_depth() << ")" << std::endl;
}
}
