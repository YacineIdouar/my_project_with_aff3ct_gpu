/**
 * Channel_AWGN_LLR_hiprand_hip.hip
 * --------------------------------
 * hipRAND AWGN channel of Channel_AWGN_LLR_gpu (--chn-api HIP): the HIP port of Channel_AWGN_LLR_cuda.cu (cuRAND),
 * kernel for kernel.
 *
 *  - One hiprandStateXORWOW per pair of samples, allocated and seeded once, then reused from call to call: each
 *    call writes the states back, so the next one continues their sequences.
 *  - hiprand_normal2() returns two samples per call (Box-Muller pair), so each thread handles two samples.
 *  - The kernel works in place (y can alias x) or out of place.
 *
 * Only the device API of hipRAND is used (hiprand_kernel.h). It is header-only on both HIP platforms (rocRAND on AMD,
 * cuRAND on NVIDIA), so nothing has to be linked.
 */

#include <stdexcept>
#include <cstdio>

#include <hip/hip_runtime.h>
#include <hiprand/hiprand_kernel.h>

#include "Hip/Channel_AWGN_LLR_hiprand_hip.hpp"

#include "Device/Hip/Hip_executor.hpp"

/* ------------------------------------------------------------------ */
/*  Internal helpers                                                    */
/* ------------------------------------------------------------------ */

#define HIP_CHECK(call)                                                   \
    do {                                                                  \
        hipError_t _e = (call);                                           \
        if (_e != hipSuccess) {                                           \
            fprintf(stderr, "HIP error %s:%d  %s\n",                      \
                    __FILE__, __LINE__, hipGetErrorString(_e));           \
            throw std::runtime_error(hipGetErrorString(_e));              \
        }                                                                 \
    } while (0)

static const int THREADS_PER_BLOCK = 256;

/* ------------------------------------------------------------------ */
/*  Kernels                                                             */
/* ------------------------------------------------------------------ */

/**
 * init_rng_states
 * ---------------
 * One-time initialisation of one hiprandStateXORWOW per thread. Each thread gets its own subsequence through its
 * global index, so the streams are statistically independent.
 */
static __global__ void init_rng_states(hiprandStateXORWOW_t* __restrict__ states,
                                       int                                n_states,
                                       unsigned long long                 seed)
{
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= n_states) return;
    /* subsequence = idx ensures independence; offset = 0 */
    hiprand_init(seed, (unsigned long long)idx, 0ULL, &states[idx]);
}

/**
 * awgn_add_noise
 * --------------
 * Adds AWGN to the input vector:  y[i] = x[i] + sigma * n[i],  n~N(0,1).
 *
 * Two samples per thread, from one hiprand_normal2() call (Box-Muller pair); the second is skipped when n is odd.
 *
 * @param x       Input samples (device pointer, read-only)
 * @param y       Output samples (device pointer, may equal x)
 * @param n       Number of samples
 * @param sigma   Noise standard deviation
 * @param states  Persistent RNG states (one per thread)
 */
static __global__ void awgn_add_noise(const float* __restrict__ x,
                                      float*       __restrict__ y,
                                      int                       n,
                                      float                     sigma,
                                      hiprandStateXORWOW_t*     states)
{
    int idx  = blockIdx.x * blockDim.x + threadIdx.x;
    int base = idx * 2;          /* each thread owns two samples */
    if (base >= n) return;

    /* Load local copy of RNG state for speed (avoids repeated global loads) */
    hiprandStateXORWOW_t local_state = states[idx];

    float2 noise = hiprand_normal2(&local_state); /* paired Box-Muller */

    y[base]     = x[base]     + sigma * noise.x;
    if (base + 1 < n)
        y[base + 1] = x[base + 1] + sigma * noise.y;

    /* Write state back so next call continues the same stream */
    states[idx] = local_state;
}

/* ------------------------------------------------------------------ */
/*  Public C++ API                                                      */
/* ------------------------------------------------------------------ */

sp_hip::Hip_channel::Hip_channel(int dev_id)
  : dev_id(dev_id), executor(new spu::executor::HIP_executor(dev_id)), d_states(nullptr)
{
}

/**
 * Allocate and initialise RNG states for up to max_samples samples. Called at construction, and again at every
 * seeding and resize.
 */
void
sp_hip::Hip_channel::init_rand_state(int max_samples, int seed, int threads)
{
    HIP_CHECK(hipSetDevice(this->dev_id));
    /* We need ceil(max_samples/2) threads */
    const int n_states = (max_samples + 1) / 2;
    /* The previous states are freed first */
    if (this->d_states) HIP_CHECK(hipFree(this->d_states));
    this->d_states = nullptr;
    HIP_CHECK(hipMalloc(&this->d_states, (size_t)n_states * sizeof(hiprandStateXORWOW_t)));

    // Setup, not part of a firing: launched directly and waited for -- on a non-blocking stream of its own, not on the
    // null stream with a hipDeviceSynchronize() as the CUDA original does. While a stream capture is in flight anywhere
    // in the process (another GPU task recording its HIP graph), the HIP runtime fails a device synchronisation or a
    // null-stream operation and invalidates every capture in flight, whatever its mode (see
    // Channel_AWGN_LLR_hiprand_batched_hip.hip).
    hipStream_t setup = nullptr;
    HIP_CHECK(hipStreamCreateWithFlags(&setup, hipStreamNonBlocking));
    const int blocks = (n_states + threads - 1) / threads;
    init_rng_states<<<blocks, threads, 0, setup>>>(static_cast<hiprandStateXORWOW_t*>(this->d_states), n_states,
                                                   (unsigned long long)seed);
    const hipError_t launch_error = hipGetLastError();
    const hipError_t sync_error = launch_error == hipSuccess ? hipStreamSynchronize(setup) : hipSuccess;
    (void)hipStreamDestroy(setup);
    HIP_CHECK(launch_error);
    HIP_CHECK(sync_error);
}

/**
 * Add AWGN to d_x and write result to d_y (may be the same pointer).
 *
 * @param d_x        Device input vector
 * @param d_y        Device output vector (in-place OK)
 * @param n_samples  Number of float samples
 * @param sigma      Noise standard deviation
 * @param stream     StreamPU GPU stream the launch is queued on
 */
void
sp_hip::Hip_channel::add_noise(const float* d_x,
                               float*       d_y,
                               int          n_samples,
                               float        sigma,
                               spu::device_interface::GpuStream* stream)
{
    auto native_stream = stream->cast<hipStream_t>();
    // launch() takes no stream argument -- it issues onto whichever stream the executor holds, and
    // that stream owns the graph cache -- so the task's stream has to be handed over here.
    executor->set_stream(static_cast<spu::sp_hip::HipStream*>(stream));
    const int active_threads = (n_samples + 1) / 2;
    const int blocks = (active_threads + THREADS_PER_BLOCK - 1) / THREADS_PER_BLOCK;

    // --dec-profile / SPU_LDPC_PROFILE. The timing launch_profiled() records covers the same
    // stream as the kernel, so profiling changes what is measured, not where the work runs. No lock:
    // clone() gives every replica of the channel module its own handler, hence its own executor.
    if (!gpu_prof::enabled())
    {
        executor->launch(awgn_add_noise, blocks, THREADS_PER_BLOCK, 0, d_x, d_y, n_samples, sigma,
                         static_cast<hiprandStateXORWOW_t*>(this->d_states));
        executor->synchronize(native_stream);
        return;
    }

    executor->launch_profiled(awgn_add_noise, blocks, THREADS_PER_BLOCK, 0, d_x, d_y, n_samples, sigma,
                              static_cast<hiprandStateXORWOW_t*>(this->d_states));
    executor->synchronize(native_stream);

    // After the sync: the events only hold a time once the kernel completed. Clearing is mandatory,
    // or the records (and their events) pile up and every call replays the whole history.
    this->prof.add(executor->get_timings());
    executor->clear_timings();
}
