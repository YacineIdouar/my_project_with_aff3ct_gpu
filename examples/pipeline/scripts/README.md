# `explore_tidepu.py`: sweep TidePU's GPU runtime switches on `pipeline_6st`

`explore_tidepu.py` runs the 6-stage pipeline (`pipeline_6st`) many times for one GPU API (CUDA, HIP,
SYCL or Vulkan). Each run uses a different combination of chain, code size, frames per firing, decoder
replicas, inter-stage buffer slots and TidePU runtime switches. It records throughput, BER/FER and latencies in a CSV file. It
then writes a summary of the best settings and the effect of each switch.

The full option list is always available with:

```bash
scripts/explore_tidepu.py --help
```

All commands below are run from `examples/pipeline/`.

## Requirements

- Python 3.8 or later (standard library only).
- A `pipeline_6st` binary built with the decoder APIs you want to test. By default the script uses the
  first one it finds in `build/bin/`, `build-generic/bin/` and `build_tidepu/bin/`. Use `--bin` to
  choose another one.
- An AFF3CT folder whose `conf/enc/LDPC/5G/` holds the 5G LDPC generator matrices. The script uses
  `--cli-path`, then `$AFF3CT_CLI_PATH`, then `<repo>/lib/aff3ct`.

## Quick start

```bash
# 1. Check what would run: prints the sweep plan and every command, runs nothing (no GPU needed)
scripts/explore_tidepu.py --api CUDA --K-min 1000 --K-max 2000 --K-step 1000 \
    --frames-min 8 --frames-max 16 --max-replicas 2 --max-time 15 --dry-run

# 2. Run it (same arguments, without --dry-run)
scripts/explore_tidepu.py --api CUDA --K-min 1000 --K-max 2000 --K-step 1000 \
    --frames-min 8 --frames-max 16 --max-replicas 2 --max-time 15

# 3. Print the summary of a finished (or interrupted) sweep again
scripts/explore_tidepu.py --summary-only --out tidepu_explore/CUDA_20261214-101500
```

`--api`, `--frames-min`, `--frames-max` and `--max-replicas` are required. Everything else has a default.

Always do a `--dry-run` first: the header gives the number of runs and an upper bound on the duration.

## What is swept

Every combination of the following is run (`--repeat` times):

| Dimension | Options | Values |
| --- | --- | --- |
| Chain (decoder + channel modules) | `--variants` | `nonbatched`, `batched` (default), and `loop` on request |
| Information bits K | `--K-min`, `--K-max`, `--K-step` | from 12 to 8448; N = 2K (rate 1/2) |
| Frames per firing (`--n-frames`) | `--frames-min`, `--frames-max`, `--frames-step` | |
| Replicas of the GPU stage | `--min-replicas`, `--max-replicas`, `--replicas-step` | threads of stage 4 (or of `--replicated-stages`) |
| Inter-stage buffer slots (`--pip-buffers`) | `--buffers` | comma-separated list, `3` by default |
| Dispatch mode (`SPU_*_DISPATCH_MODE`) | `--dispatch` | `cached`, `one_shot` |
| Asynchronous stages (`SPU_GPU_ASYNC`) | `--async` | `off`, `on` |

The chains of each API:

| `--api` | `nonbatched` (dec / chn) | `batched` (dec / chn) | `loop` (dec / chn) |
| --- | --- | --- | --- |
| CUDA | `CUDA` / `CUDA` | `CUDA_BATCHED` / `CUDA_BATCHED` | `CUDA_LOOP` / `CUDA_BATCHED` |
| HIP | `HIP` / `HIP_PRNG` | `HIP_BATCHED` / `HIP_BATCHED` | `HIP_LOOP` / `HIP_BATCHED` |
| SYCL | `SYCL` / `SYCL_PRNG` | `SYCL_BATCHED` / `SYCL_BATCHED` | `SYCL_LOOP` / `SYCL_BATCHED` |
| VULKAN | `VULKAN` / `VULKAN_PRNG` | `VULKAN_BATCHED` / `VULKAN_BATCHED` | `VULKAN_LOOP` / `VULKAN_BATCHED` |

`--chn-api` (for example `--chn-api CPU`) replaces the channel of every chain.

**Fixed for every run:**

- Code: 5G LDPC, rate 1/2.
- Decoder: BP flooding, OMS with offset 0.5, `--dec-ite` iterations (10 by default).
- TidePU: fusion off (`SPU_GPU_FUSION=0`) and wait mode `poll` (`SPU_GPU_WAIT=poll`).

**Dispatch `n/a`:** the dispatch mode only exists for CUDA, HIP and Vulkan. When no task of the chains
runs on one of them (for example SYCL with a SYCL or CPU channel), it is not swept and shows up as `n/a`.

### How ranges are expanded

All three ranges (K, frames, replicas) follow the same rule. With a step `s > 0` they give
`min, min+s, min+2s, …`. With a step of `0` they double: `min, 2·min, 4·min, …`. The max is always
included, even when the step does not land on it.

| Range | Default step | Example | Values |
| --- | --- | --- | --- |
| K | none: needed when `--K-max > --K-min` | `--K-min 1000 --K-max 3000 --K-step 1000` | 1000, 2000, 3000 |
| frames | `0` (doubling) | `--frames-min 1 --frames-max 48` | 1, 2, 4, 8, 16, 32, 48 |
| replicas | `1` (linear) | `--max-replicas 4 --replicas-step 0` | 1, 2, 4 |

Lower-case aliases are accepted (`--k-min`, `--frame-min`, …).

### Number of runs

```text
runs = chains × (dispatch values × async values) × #K × #frames × #replicas × #buffers × repeat
```

A default sweep with 2 chains, 2 K, 2 frame counts and 2 replica counts already makes
2 × 4 × 2 × 2 × 2 = 64 runs. Each run lasts at most `--max-time` seconds, plus `--pause` between runs.
To reduce the sweep, restrict the switches (for example `--async on` or `--dispatch cached`) or the
chains (`--variants batched`).

### Threads per stage

`--pip-threads` gives the thread count of the 6 stages (default `1,4,1,1,x,1`). The stages are:

| Index | Stage |
| --- | --- |
| 0 | generate |
| 1 | encode → modulate |
| 2 | add_noise (channel) |
| 3 | demodulate → depuncture |
| 4 | decode_siho_gpu |
| 5 | check_errors + send_count |

At each stage of `--replicated-stages` (default `4`), the swept replica count replaces the value given
in `--pip-threads`. Write `x` there to make this clear. `x` at a stage that is not replicated is an
error. For example, `--replicated-stages 2,4 --pip-threads 1,6,x,2,x,1` sweeps the channel and the
decoder together.

### Inter-stage buffers

Between two stages, StreamPU keeps a synchronization buffer. Each slot of that buffer holds one firing,
so the slot count is how many firings a stage can hand over before the next stage takes them.
`pipeline_6st --pip-buffers <int>` sets it for every inter-stage buffer (default 3, at least 1).
`pipeline_gpu` and `pipeline_cpu` take the same option.

`--buffers` gives the values to sweep, in any order and without duplicates. For example, `--buffers 1,2,3,8`
runs every combination 4 times, once per slot count. With the default (`--buffers 3`), the runs match
the pipeline's own default.

More slots absorb more jitter between stages. They also let more firings wait in the queues, so the
end-to-end latency (`e2e_p99_us`) usually grows with them.

A binary built before `--pip-buffers` existed still works with the default `--buffers 3`: the script
then does not pass the option. Any other value stops the script with a message asking you to rebuild.

## How a run ends

Each run simulates the Eb/N0 points `--snr-min`, `--snr-min + --snr-step`, … while they are below
`--snr-max` (exclusive, as in the binary's loop). By default `--snr-max` is `--snr-min + 0.01`, which
gives a single point at 2.5 dB.

There are two ways to use it:

- **Time-only runs (default):** without `--max-fe` and `--max-fra`, each run lasts `--max-time` seconds
  on a single SNR point. Use this to compare throughput.
- **Error-limited runs:** with `--max-fe` (frame errors, AFF3CT's `-e`) and/or `--max-fra` (frames,
  AFF3CT's `-n`), each point ends at the first limit reached. You need at least one of them when there is more than
  one SNR point. `--max-time` is then a safety limit for the whole run.

When `--max-time` is reached, the run receives one `SIGINT`. StreamPU then ends it cleanly: final
report and RT statistics of the current point. The points not reached are not simulated. If the run is
still alive `--grace` seconds (5 by default) later, it is killed.

## Checks before the sweep

The script stops with an `(EE)` message, before running anything long, if one of these checks fails:

- **Generator matrices:** a matrix needed by one of the K values is missing from
  `conf/enc/LDPC/5G/`. The binary would crash on that K. The message lists the missing files.
- **Compiled APIs:** the binary was not built with a decoder API of the chains (read from
  `pipeline_6st -h`).
- **Buffer option:** `--buffers` asks for a value other than 3, but the binary does not list
  `--pip-buffers` in its help.
- **First short run:** one run per chain, 64 frames per SNR point, with the smallest K, frame and
  replica counts. It must exit normally, with fusion off and wait `poll`. Its log is
  `logs/probe_<chain>.log`.

The script also removes `SPU_GPU_FUSION`, `SPU_GPU_ASYNC`, `SPU_GPU_WAIT` and the
`SPU_*_DISPATCH_MODE` variables from your environment before each run, so that a run never inherits a
setting. Your other `SPU_*` variables are passed through, and each log records them.

After each run, the script checks the `# GPU runtime:` and `** GPU dispatch =` lines printed by the
binary against the requested settings. If they differ, the run's status is `mismatch`.

## Output

Everything goes to `--out`, by default `./tidepu_explore/<API>_<YYYYmmdd-HHMMSS>/`:

```text
tidepu_explore/CUDA_20261214-101500/
├── config.json     command line, fixed settings and sweep values (used by --resume)
├── results.csv     one row per run and per SNR point
├── summary.txt     the summary printed at the end
└── logs/
    ├── probe_nonbatched.log
    ├── probe_batched.log
    └── r1_batched_K1000_nf8_rep2_buf3_fusion-off_dispatch-cached_async-on_wait-poll.log
```

Each log starts with the exact command, environment variables included, so you can copy and rerun it by
hand.

### `results.csv`

| Columns | Content |
| --- | --- |
| `run_id`, `repeat`, `log` | identification of the run and path of its log |
| `api`, `variant`, `dec_api`, `chn_api`, `K`, `N`, `n_frames`, `replicas`, `buffers`, `pip_threads` | sweep point |
| `fusion`, `dispatch`, `async`, `wait` | TidePU switches |
| `ebn0` | Eb/N0 point (dB) |
| `status`, `exit_code`, `wall_s` | outcome (see below) and duration of the run |
| `fra`, `be`, `fe`, `ber`, `fer`, `sim_thr_mbps` | AFF3CT's final report of the point (`SIM_THR` in Mb/s) |
| `e2e_avg_us`, `e2e_p50_us`, `e2e_p99_us`, `e2e_p999_us`, `e2e_max_us`, `e2e_thr_fps` | `PIPELINE E2E` line of the RT statistics |
| `chn_stage_avg_us`, `chn_stage_p99_us` | RT statistics of stage 2 (channel) |
| `dec_stage_avg_us`, `dec_stage_p99_us` | RT statistics of stage 4 (decoder) |
| `runtime` | the `# GPU runtime:` line printed by the binary |

The latency columns are empty with `--no-rt-stats`. The first `--rt-skip` firings of each stage thread
(100 by default) are left out of the RT statistics as warm-up.

Status of a row:

| Status | Meaning |
| --- | --- |
| `ok` | the point reached `--max-fe` or `--max-fra` (or, for time-only runs, the run ended normally) |
| `timeout` | the point reached neither limit within `--max-time`, or was never reached |
| `mismatch` | the binary did not apply a requested switch |
| `exit N` / `signal X` | the binary failed |
| `hang` | still running `--grace` seconds after the `SIGINT`, then killed |

### `summary.txt`

Only `ok` rows are used. Throughputs are the median over the repeats. A combination is written
`chain/fusion/dispatch/async/wait`, for example `batched/off/cached/on/poll`.

The **reference** ("default") is `nonbatched/off/cached/off/poll`. When one of these values was not
swept (for example with `--async on`), the first swept value replaces it.

The summary has four parts:

1. **Counts and failures:** the number of runs, of SNR points and of `ok` points, then every row that is
   not `ok`, with its log.
2. **Best per point:** for each (K, frames, replicas, buffers, Eb/N0), the combination with the highest
   throughput and its gain over the reference, and the combination with the lowest end-to-end P99
   latency. To see the effect of the buffer count, compare the rows that differ only in the `buf`
   column.
3. **Effect of each setting:** for the chain and for each switch, the throughput ratio of each value
   against the reference value, all else being equal. It gives the geometric mean, min and max over
   all the matching pairs of points. A geomean above 1 means the value is faster on average.
4. **Top 10:** the 10 highest throughputs.

## Interrupting and resuming

**Ctrl+C:** the current run gets a single `SIGINT` and ends cleanly, but it is not recorded. The script
then writes `summary.txt` from the finished runs and prints the command that completes the sweep:

```bash
scripts/explore_tidepu.py <same arguments> --resume --out tidepu_explore/CUDA_20261214-101500
```

Behaviour of `--resume`:

- **Skipped runs:** it skips every run whose SNR points are all `ok`. Failed or partial runs are run
  again, and their new rows are appended. The old rows stay in `results.csv`, so the failure list of the
  summary still shows them.
- **Fixed settings:** it refuses to mix runs made with different fixed settings: binary, API,
  `--chn-api`, `--dec-ite`, `--pip-threads`, `--replicated-stages`, SNR range, `--max-fe`, `--max-fra`,
  `--max-time`, statistics options and the extra arguments after `--`. `config.json` holds the values to
  compare.
- **Extending a sweep:** the sweep ranges (K, frames, replicas, buffers, chains, switches, `--repeat`)
  can change. Use this to extend a sweep, for example with a larger `--K-max` or more `--buffers`.
- **Older results:** a `results.csv` written before `--buffers` existed has no `buffers` column.
  `--summary-only` still reads it, as 3 buffers, but `--resume` refuses to add to it.

Without `--resume`, an existing `results.csv` in `--out` is never overwritten: the script stops with an
error.

## Measurement hygiene

- **`--shuffle`** (with `--seed`) randomizes the order of the runs within each repeat. A slow drift (GPU
  warming up, clocks dropping) then does not favour the settings that run first. With `--repeat`, all
  the runs of repeat 1 come before those of repeat 2, and so on.
- **`--pause`** (1 s by default) waits between two runs.
- **`--task-stats`** keeps StreamPU's per-task statistics, which are disabled by default
  (`--no-stats`). They take the tasks out of the asynchronous stages, so `--async` then changes nothing.

## Passing options to `pipeline_6st`

Everything after `--` is appended as is to every `pipeline_6st` command:

```bash
scripts/explore_tidepu.py --api VULKAN --frames-min 4 --frames-max 32 --max-replicas 2 \
    --async on -- --dev-id 1
scripts/explore_tidepu.py --api CUDA --frames-min 8 --frames-max 64 --max-replicas 4 \
    -- --gpu-transfer copy
```

## More examples

```bash
# Throughput over K and frames, decoder replicas 1 to 4, 15 s per run
scripts/explore_tidepu.py --api CUDA --K-min 1000 --K-max 8000 --K-step 1000 \
    --frames-min 1 --frames-max 64 --max-replicas 4 --max-time 15

# Batched and loop chains over 5 SNR points, each point limited to 500 frame errors or 100000 frames
scripts/explore_tidepu.py --api CUDA --variants batched,loop --K-min 2000 --K-max 8448 --K-step 2000 \
    --frames-min 8 --frames-max 32 --max-replicas 3 --pip-threads 1,6,1,2,x,1 \
    --snr-min 1 --snr-max 3.01 --snr-step 0.5 --max-fe 500 --max-fra 100000

# Inter-stage buffers 1, 2, 3 and 8, on the batched chain only
scripts/explore_tidepu.py --api CUDA --variants batched --K-min 4000 --frames-min 8 --frames-max 32 \
    --max-replicas 2 --buffers 1,2,3,8 --max-time 15

# 3 shuffled repeats, async on only, channel on the CPU
scripts/explore_tidepu.py --api HIP --frames-min 8 --frames-max 64 --max-replicas 4 --replicas-step 0 \
    --async on --chn-api CPU --repeat 3 --shuffle
```

## Running on a Slurm cluster

[`explore_tidepu.sbatch`](explore_tidepu.sbatch) runs the script as an exclusive one-node job. To use it:

1. Edit the `exec python3 …` line at the end and the `#SBATCH` header: partition, `--time`.
2. Submit it from `examples/pipeline/`:

   ```bash
   sbatch scripts/explore_tidepu.sbatch
   ```

The output goes to `tidepu_explore/CUDA_<job id>/`, and the script's console output to
`tidepu_explore_<job id>.log`.

Choose `--time` larger than the duration printed by a `--dry-run` of the same command.

> [!warning]
> The job asks Slurm for a `SIGUSR1` 3 minutes before its time limit (`--signal=B:USR1@180`), but
> `explore_tidepu.py` does not handle that signal yet. Python's default action ends the script at once:
> `summary.txt` is not written, and the running `pipeline_6st` is left until Slurm ends the job. The
> rows of the finished runs are already in `results.csv`. To recover, rebuild the summary with
> `--summary-only --out …`, and complete the sweep in a new job with `--resume --out …`.
