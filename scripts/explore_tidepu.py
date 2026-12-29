#!/usr/bin/env python3
"""Explore TidePU's GPU runtime switches on the 6-stage pipeline (pipeline_6st).

For one API (CUDA, HIP, SYCL or VULKAN), runs pipeline_6st on every combination of:
  - chain                  the channel and decoder modules of the API, per --variants: nonbatched (CUDA:
                           --chn-api CUDA --dec-api CUDA), batched (CUDA_BATCHED for both) and, on request,
                           loop (--dec-api CUDA_LOOP with the batched channel)
  - information bits      K, from --K-min to --K-max by --K-step (or doubling); the code is the 5G LDPC at rate 1/2
                           (N = 2K), decoded with BP flooding (OMS)
  - frames per firing      --n-frames, from --frames-min to --frames-max (doubling, or --frames-step)
  - replicas of GPU stage  threads of the decoder stage (stage 4, or the stages of --replicated-stages), from
                           --min-replicas to --max-replicas by --replicas-step (or doubling); the other
                           stages keep the counts of --pip-threads
  - buffers                slots of each inter-stage synchronization buffer (pipeline_6st --pip-buffers), the
                           values of --buffers (3 by default)
  - dispatch mode          SPU_GPU_DISPATCH_MODE     cached | one_shot  (n/a when no task runs on CUDA,
                                                     HIP or Vulkan: SYCL has no cached path)
  - asynchronous stages    SPU_GPU_ASYNC             off | on
Fusion and the wait mode are not swept: every run has the GPU fusion off (SPU_GPU_FUSION=0) and waits for
the GPU in poll mode (SPU_GPU_WAIT=poll).

Every run simulates the Eb/N0 points from --snr-min to --snr-max, --snr-step apart. Each point ends after
--max-fe frame errors or --max-fra frames (AFF3CT's -e and -n). A run never lasts more than --max-time
seconds (60 by default): it then gets one SIGINT, which StreamPU turns into a clean end of the run (final
report and RT statistics of the current point), and the points left are not simulated. Without --max-fe
and --max-fra, a run lasts --max-time and simulates a single SNR point.

A first short run per chain (a few frames) checks that the binary runs with it, with the fusion off and the
poll wait.

Each switch is set through its environment variable. The SPU_GPU_* and SPU_*_DISPATCH_MODE variables of
the caller's environment are removed first, so a run never inherits a setting. The '# GPU runtime:' line
and the dispatch line that the binary prints are checked against the requested settings.

Output, in --out:
  results.csv   one row per run and SNR point: settings, status, throughput (SIM_THR), BER/FER, latencies
  logs/*.log    the full output of each run, headed by the exact command (environment included)
  summary.txt   best chain and switches per (K, frames, replicas, buffers, Eb/N0) point, the effect of the
                chain and of each switch, top 10
Status of a row: ok; timeout (the point reached neither --max-fe nor --max-fra within --max-time, or was
not reached); mismatch (the binary did not apply a setting); exit N or signal X (the binary failed); hang
(still running --grace seconds after the SIGINT, then killed).

Examples:
  scripts/explore_tidepu.py --api CUDA --K-min 1000 --K-max 8000 --K-step 1000 \\
      --frames-min 1 --frames-max 64 --max-replicas 4 --max-time 15
  scripts/explore_tidepu.py --api CUDA --variants batched,loop --K-min 2000 --K-max 8448 --K-step 2000 \\
      --frames-min 8 --frames-max 32 --max-replicas 3 --pip-threads 1,6,1,2,x,1 \\
      --snr-min 1 --snr-max 3.01 --snr-step 0.5 --max-fe 500 --max-fra 100000
  scripts/explore_tidepu.py --api VULKAN --frames-min 4 --frames-max 32 --max-replicas 2 \\
      --async on -- --dev-id 1
  scripts/explore_tidepu.py --summary-only --out tidepu_explore/CUDA_20261214-101500

Arguments after '--' go to pipeline_6st as they are (e.g. --dev-id, --plt-id, --gpu-transfer copy).
"""

import argparse
import csv
import datetime
import itertools
import json
import os
import random
import re
import shlex
import signal
import statistics
import struct
import subprocess
import sys
import time
from collections import Counter, defaultdict
from pathlib import Path

SCRIPT_DIR = Path(__file__).resolve().parent
PIPELINE_DIR = SCRIPT_DIR.parent
REPO_ROOT = PIPELINE_DIR.parent.parent

STAGE_NAMES = ("generate", "encode -> modulate", "add_noise", "demodulate -> depuncture", "decode_siho_gpu",
               "check_errors + send_count")
CHN_STAGE, DEC_STAGE = 2, 4

# --api -> its chains, per variant: (--dec-api, --chn-api). A chain keeps the channel and the decoder on the same
# kind of module; the *_LOOP decoders (the batched module with frame-loop kernels) take the batched channel.
CHAINS = {
    "CUDA": {"nonbatched": ("CUDA", "CUDA"), "batched": ("CUDA_BATCHED", "CUDA_BATCHED"),
             "loop": ("CUDA_LOOP", "CUDA_BATCHED")},
    "HIP": {"nonbatched": ("HIP", "HIP_PRNG"), "batched": ("HIP_BATCHED", "HIP_BATCHED"),
            "loop": ("HIP_LOOP", "HIP_BATCHED")},
    "SYCL": {"nonbatched": ("SYCL", "SYCL_PRNG"), "batched": ("SYCL_BATCHED", "SYCL_BATCHED"),
             "loop": ("SYCL_LOOP", "SYCL_BATCHED")},
    "VULKAN": {"nonbatched": ("VULKAN", "VULKAN_PRNG"), "batched": ("VULKAN_BATCHED", "VULKAN_BATCHED"),
               "loop": ("VULKAN_LOOP", "VULKAN_BATCHED")},
}
VARIANTS = ("nonbatched", "batched", "loop")
DEFAULT_VARIANTS = ["nonbatched", "batched"]
CHN_APIS = ("CPU", "CUDA", "CUDA_BATCHED", "HIP", "HIP_PRNG", "HIP_BATCHED", "SYCL_PRNG", "SYCL_BATCHED",
            "VULKAN_PRNG", "VULKAN_BATCHED")
DISPATCH_BACKENDS = {"CUDA", "HIP", "VULKAN"}  # the backends with a cached path (Device_interface.hpp)

FEATURES = ("fusion", "dispatch", "async", "wait")
SETTINGS = ("variant",) + FEATURES  # what the summary compares at each point
CHOICES = {
    "variant": VARIANTS,
    "fusion": ("off",),  # one value: not swept, no option
    "dispatch": ("cached", "one_shot"),
    "async": ("off", "on"),
    "wait": ("poll",),  # one value: not swept, no option
}
# The reference of the summary: the per-frame modules with StreamPU's own defaults (but no fusion, and the poll wait).
DEFAULTS = {"variant": "nonbatched", "fusion": "off", "dispatch": "cached", "async": "off", "wait": "poll"}
PROBE_FRAMES = 64  # frames per SNR point of the first short run (-n)
DEFAULT_BUFFERS = 3  # pipeline_6st's --pip-buffers default, and the buffers of every run before that option

CLEARED_ENV = ("SPU_GPU_FUSION", "SPU_GPU_ASYNC", "SPU_GPU_WAIT", "SPU_GPU_DISPATCH_MODE",
               "SPU_CUDA_DISPATCH_MODE", "SPU_HIP_DISPATCH_MODE", "SPU_VULKAN_DISPATCH_MODE")
NO_FE_LIMIT = "2000000000"  # -e must be > 0: large enough that the error count never ends a point

K_LIMITS = (12, 8448)  # what AFF3CT's 5G base graphs accept (Tools/Code/LDPC/Standard/5G/5G_base_graph.cpp)
# The lifting sizes Zc of the 5G standard, one row per index list (same file)
Z_LIST = ((2, 4, 8, 16, 32, 64, 128, 256), (3, 6, 12, 24, 48, 96, 192, 384), (5, 10, 20, 40, 80, 160, 320),
          (7, 14, 28, 56, 112, 224), (9, 18, 36, 72, 144, 288), (11, 22, 44, 88, 176, 352), (13, 26, 52, 104, 208),
          (15, 30, 60, 120, 240))

FIELDS = ["run_id", "repeat", "api", "variant", "dec_api", "chn_api", "K", "N", "n_frames", "replicas", "buffers",
          "pip_threads", "fusion", "dispatch", "async", "wait", "ebn0", "status", "exit_code", "wall_s",
          "fra", "be", "fe", "ber", "fer", "sim_thr_mbps",
          "e2e_avg_us", "e2e_p50_us", "e2e_p99_us", "e2e_p999_us", "e2e_max_us", "e2e_thr_fps",
          "chn_stage_avg_us", "chn_stage_p99_us", "dec_stage_avg_us", "dec_stage_p99_us",
          "runtime", "log"]
# The columns of a results.csv written before --buffers: its runs all had DEFAULT_BUFFERS. --summary-only reads it,
# --resume does not add to it (its run ids have no buffer count).
LEGACY_FIELDS = [f for f in FIELDS if f != "buffers"]

# A row of AFF3CT's BER/FER report: Es/N0 | Eb/N0 || FRA | BE | FE | BER | FER || SIM_THR | ET/RT
ROW_RE = re.compile(r"^\s*(-?\d+\.\d+)\s*\|\s*(-?\d+\.\d+)\s*\|\|\s*(\d+)\s*\|\s*(\d+)\s*\|\s*(\d+)\s*\|"
                    r"\s*(\S+)\s*\|\s*(\S+)\s*\|\|\s*(\S+)\s*\|")
RUNTIME_RE = re.compile(r"# GPU runtime: fusion (\w+), async stages (\w+), wait (\w+)[^\r\n]*")
DISPATCH_RE = re.compile(r"\*\* GPU dispatch\s*=\s*([^\r\n]+)")
COMPILED_RE = re.compile(r"--dec-api <api>.*?one of \{([^}]*)\}")


# ------------------------------------------------------------------------------------------------ arguments
def comma_choices(name):
    def parse(raw):
        values = list(dict.fromkeys(v.strip() for v in raw.split(",") if v.strip()))
        bad = [v for v in values if v not in CHOICES[name]]
        if not values or bad:
            raise argparse.ArgumentTypeError(f"expects a comma-separated subset of {','.join(CHOICES[name])}")
        return values
    return parse


def stage_list(raw):
    """--replicated-stages: stage indexes."""
    try:
        values = sorted({int(v) for v in raw.split(",") if v.strip()})
    except ValueError:
        raise argparse.ArgumentTypeError("expects comma-separated stage indexes")
    if not values or any(v < 0 or v >= len(STAGE_NAMES) for v in values):
        raise argparse.ArgumentTypeError(f"expects stage indexes in [0, {len(STAGE_NAMES) - 1}]")
    return values


def thread_list(raw):
    """--pip-threads: one count per stage; 'x' where the replica count goes."""
    fields = [v.strip() for v in raw.split(",")]
    if len(fields) != len(STAGE_NAMES):
        raise argparse.ArgumentTypeError(f"expects {len(STAGE_NAMES)} comma-separated counts, one per stage")
    values = []
    for v in fields:
        if v.lower() in ("x", "*"):
            values.append(None)
            continue
        try:
            n = int(v)
        except ValueError:
            n = 0
        if n < 1:
            raise argparse.ArgumentTypeError(f"expects counts >= 1 or 'x' (got '{v}')")
        values.append(n)
    return values


def count_list(raw):
    """--buffers: comma-separated counts >= 1, in increasing order."""
    try:
        values = sorted({int(v) for v in raw.split(",") if v.strip()})
    except ValueError:
        raise argparse.ArgumentTypeError(f"expects comma-separated integers (got '{raw}')")
    if not values or values[0] < 1:
        raise argparse.ArgumentTypeError(f"expects counts >= 1 (got '{raw}')")
    return values


def positive(kind):
    def parse(raw):
        try:
            v = kind(raw)
        except ValueError:
            raise argparse.ArgumentTypeError(f"expects a number (got '{raw}')")
        if v <= 0:
            raise argparse.ArgumentTypeError(f"expects a number > 0 (got '{raw}')")
        return v
    return parse


def parse_args(argv):
    extra = []
    if "--" in argv:
        cut = argv.index("--")
        argv, extra = argv[:cut], argv[cut + 1:]

    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)

    g = p.add_argument_group("sweep")
    g.add_argument("--api", type=str.upper, choices=sorted(CHAINS),
                   help="GPU API: each chain of --variants runs on it (CUDA: CUDA and CUDA_BATCHED)")
    g.add_argument("--variants", type=comma_choices("variant"), metavar=",".join(VARIANTS),
                   help="chains to test: nonbatched (the per-frame modules), batched (the *_BATCHED modules), "
                   "loop (the *_LOOP decoder with the batched channel) [nonbatched,batched]")
    g.add_argument("--chn-api", type=str.upper, choices=CHN_APIS, help="channel implementation for every chain, "
                   "instead of the one of the chain (e.g. CPU)")
    g.add_argument("--K-min", "--k-min", dest="K_min", type=positive(int), default=4000, help="smallest number of information "
                   f"bits; N = 2K (rate 1/2), K in [{K_LIMITS[0]}, {K_LIMITS[1]}] [%(default)s]")
    g.add_argument("--K-max", "--k-max", dest="K_max", type=positive(int), help="largest K [--K-min]")
    g.add_argument("--K-step", "--k-step", dest="K_step", type=int, help="step between two K, needed when --K-max > --K-min; "
                   "0 doubles them (min, 2*min, 4*min, ..., max); --K-max is always in the sweep")
    g.add_argument("--frames-min", "--frame-min", dest="frames_min", type=positive(int), help="smallest --n-frames (frames per firing)")
    g.add_argument("--frames-max", "--frame-max", dest="frames_max", type=positive(int), help="largest --n-frames")
    g.add_argument("--frames-step", "--frame-step", dest="frames_step", type=int, default=0, help="linear step between frame counts; 0 doubles them "
                   "(min, 2*min, 4*min, ..., max) [%(default)s]")
    g.add_argument("--max-replicas", type=positive(int), help="largest number of threads (replicas) of the GPU "
                   "stage")
    g.add_argument("--min-replicas", type=positive(int), default=1, help="smallest number of replicas "
                   "[%(default)s]")
    g.add_argument("--replicas-step", type=int, default=1, help="step between replica counts; 0 doubles them "
                   "(min, 2*min, 4*min, ..., max); --max-replicas is always in the sweep [%(default)s]")
    g.add_argument("--replicated-stages", type=stage_list, default=[DEC_STAGE],
                   help="stages that get the replica count, e.g. 2,4 for the channel and the decoder "
                   "[4: decode_siho_gpu]")
    g.add_argument("--pip-threads", type=thread_list, default=thread_list("1,4,1,1,x,1"),
                   help="threads of the 6 stages, fixed for the whole sweep; 'x' (or any count) at the "
                   "replicated stage(s) is replaced by the swept replica count. Stages: "
                   + ", ".join(f"{i} {n}" for i, n in enumerate(STAGE_NAMES)) + " [1,4,1,1,x,1]")
    g.add_argument("--buffers", type=count_list, default=[DEFAULT_BUFFERS], metavar="N[,N...]",
                   help="slots of each inter-stage synchronization buffer (pipeline_6st --pip-buffers), one "
                   f"firing per slot; several values are swept [{DEFAULT_BUFFERS}]")

    g = p.add_argument_group("TidePU switches (comma-separated subsets; all values by default; the fusion is "
                             "always off and the wait mode always poll)")
    for name in FEATURES:
        if len(CHOICES[name]) > 1:
            g.add_argument(f"--{name}", dest=f"feat_{name}", type=comma_choices(name), default=None,
                           metavar=",".join(CHOICES[name]))

    g = p.add_argument_group("SNR points and end of a run")
    g.add_argument("--snr-min", type=float, default=2.5, help="first Eb/N0 (dB) [%(default)s]")
    g.add_argument("--snr-max", type=float, help="the points go while Eb/N0 < this value (dB) [--snr-min + 0.01: "
                   "one point]")
    g.add_argument("--snr-step", type=positive(float), default=0.25, help="Eb/N0 step (dB) [%(default)s]")
    g.add_argument("--max-fe", type=positive(int), help="an SNR point ends after this many frame errors (-e)")
    g.add_argument("--max-fra", type=positive(int), help="an SNR point ends after this many frames (-n)")
    g.add_argument("--max-time", type=positive(float), default=60., help="a run gets a SIGINT after this many "
                   "seconds, whatever its points; without --max-fe and --max-fra, it is the length of every run "
                   "[%(default)s]")
    g.add_argument("--grace", type=positive(float), default=5., help="seconds a run has to end after the SIGINT "
                   "before it is killed [%(default)s]")

    g = p.add_argument_group("runs")
    g.add_argument("--repeat", type=positive(int), default=1, help="runs per combination [%(default)s]")
    g.add_argument("--shuffle", action="store_true", help="random order within each repeat, so that a slow drift "
                   "(GPU heating up, clocks going down) does not favour the settings that run first")
    g.add_argument("--seed", type=int, default=0, help="seed of --shuffle [%(default)s]")
    g.add_argument("--pause", type=float, default=1., help="seconds between two runs [%(default)s]")

    g = p.add_argument_group("decoder (BP flooding, OMS)")
    g.add_argument("--dec-ite", type=positive(int), default=10, help="decoder iterations [%(default)s]")

    g = p.add_argument_group("measurements")
    g.add_argument("--no-rt-stats", action="store_true", help="do not ask for the RT statistics (no latencies)")
    g.add_argument("--rt-skip", type=int, default=100, help="warm-up firings per stage thread left out of the RT "
                   "statistics [%(default)s]")
    g.add_argument("--task-stats", action="store_true", help="keep the per-task statistics (no --no-stats). "
                   "They take the tasks out of the asynchronous stages: async then changes nothing")

    g = p.add_argument_group("files")
    g.add_argument("--bin", type=Path, help="pipeline_6st binary [first of build, build-generic, build_tidepu]")
    g.add_argument("--cli-path", type=Path, help="AFF3CT_CLI_PATH [$AFF3CT_CLI_PATH, else <repo>/lib/aff3ct]")
    g.add_argument("--out", type=Path, help="output folder [./tidepu_explore/<API>_<date>]")
    g.add_argument("--resume", action="store_true", help="skip the runs already 'ok' in --out/results.csv")
    g.add_argument("--dry-run", action="store_true", help="print the commands, run nothing")
    g.add_argument("--summary-only", action="store_true", help="print the summary of --out/results.csv")

    a = p.parse_args(argv)
    a.extra = extra

    if a.summary_only:
        if a.out is None:
            p.error("--summary-only needs --out")
        return a

    for opt in ("api", "frames_min", "frames_max", "max_replicas"):
        if getattr(a, opt) is None:
            p.error(f"--{opt.replace('_', '-')} is required")
    if a.K_max is None:
        a.K_max = a.K_min
    if not K_LIMITS[0] <= a.K_min <= a.K_max <= K_LIMITS[1]:
        p.error(f"expects {K_LIMITS[0]} <= --K-min <= --K-max <= {K_LIMITS[1]} (5G LDPC)")
    if a.K_max > a.K_min and a.K_step is None:
        p.error("--K-step is needed when --K-max > --K-min (0 doubles K)")
    if a.K_step is not None and a.K_step < 0:
        p.error("--K-step must be >= 0")
    if a.frames_max < a.frames_min:
        p.error("expects --frames-min <= --frames-max")
    if a.frames_step < 0:
        p.error("--frames-step must be >= 0")
    if a.max_replicas < a.min_replicas:
        p.error("expects --min-replicas <= --max-replicas")
    if a.replicas_step < 0:
        p.error("--replicas-step must be >= 0")
    missing = [i for i, n in enumerate(a.pip_threads) if n is None and i not in a.replicated_stages]
    if missing:
        p.error(f"--pip-threads: 'x' at stage(s) {', '.join(map(str, missing))}, which are not in "
                f"--replicated-stages: give them a thread count")
    if a.snr_max is None:
        a.snr_max = a.snr_min + 0.01
    a.snr_points = snr_points(a.snr_min, a.snr_max, a.snr_step)
    if not a.snr_points:
        p.error("no SNR point: expects --snr-min < --snr-max")
    if len(a.snr_points) > 1 and a.max_fe is None and a.max_fra is None:
        p.error(f"{len(a.snr_points)} SNR points ({', '.join(a.snr_points)}): give --max-fe and/or --max-fra to end "
                f"each of them (the SIGINT at --max-time ends the whole run)")
    return a


# ------------------------------------------------------------------------------------------------ the sweep
def f32(x):
    return struct.unpack("f", struct.pack("f", x))[0]


def snr_points(lo, hi, step):
    """The Eb/N0 values of the binary's loop 'for (ebn0 = min; ebn0 < max; ebn0 += step)' on floats, as it
    prints them (2 decimals)."""
    points = []
    e, hi, step = f32(lo), f32(hi), f32(step)
    while e < hi and len(points) < 1000:
        points.append(f"{e:.2f}")
        e = f32(e + step)
    return points


def g_matrix(K):
    """The generator matrix that AFF3CT's LDPC_5G encoder loads for K at rate 1/2:
    conf/enc/LDPC/5G/NR_<base graph>_<index list>_<Zc>.txt (same choice as build_5G_base_graph()). A missing
    file makes the binary crash (SIGSEGV), hence the check before the sweep."""
    R = f32(K) / f32(2 * K)
    if K <= 292 or (K <= 3824 and R <= 0.67) or R <= 0.25:
        bg, Kb = 2, (10 if K > 640 else 8 if K > 192 else 6)
    else:
        bg, Kb = 1, 22
    best = None  # (Kb * Zc, index list, Zc): the smallest Kb * Zc >= K, the first one on a tie
    for i, row in enumerate(Z_LIST):
        for z in row:
            if Kb * z >= K and (best is None or Kb * z < best[0]):
                best = (Kb * z, i, z)
    return f"NR_{bg}_{best[1]}_{best[2]}.txt"


def sweep_values(lo, hi, step):
    """lo, lo+step, ..., and hi; with step 0: lo, 2*lo, 4*lo, ..., and hi."""
    values = []
    v = lo
    while v <= hi:
        values.append(v)
        v = v + step if step else v * 2
    if values[-1] != hi:
        values.append(hi)
    return values


def stage_threads(a, replicas):
    threads = list(a.pip_threads)
    for s in a.replicated_stages:
        threads[s] = replicas
    return threads


def threads_label(a):
    """e.g. '1,4,1,1,R,1': R where the replica count goes."""
    return ",".join("R" if i in a.replicated_stages else str(n) for i, n in enumerate(a.pip_threads))


def backend(api):
    return api.split("_")[0]


def find_binary(given):
    if given is not None:
        return given.resolve()
    for build in ("build", "build-generic", "build_tidepu"):
        candidate = PIPELINE_DIR / build / "bin" / "pipeline_6st"
        if candidate.is_file():
            return candidate
    sys.exit(f"(EE) no pipeline_6st in {PIPELINE_DIR}/{{build,build-generic,build_tidepu}}/bin: use --bin")


def binary_help(binary, base_env):
    """The help that the binary prints with -h (None if it cannot be read)."""
    try:
        out = subprocess.run([str(binary), "-h"], env=base_env, capture_output=True, text=True, timeout=60,
                             errors="replace")
    except (OSError, subprocess.TimeoutExpired):
        return None
    return out.stdout + out.stderr


def compiled_dec_apis(help_text):
    """The --dec-api values the binary was built with, from its help (None if it cannot be read)."""
    m = COMPILED_RE.search(help_text or "")
    return [v.strip() for v in m.group(1).split(",")] if m else None


def feature_env(combo):
    env = {
        "SPU_GPU_FUSION": "1" if combo["fusion"] == "on" else "0",
        "SPU_GPU_ASYNC": "1" if combo["async"] == "on" else "0",
        "SPU_GPU_WAIT": combo["wait"],
    }
    if combo["dispatch"] != "n/a":
        for var in ("SPU_GPU_DISPATCH_MODE", "SPU_CUDA_DISPATCH_MODE", "SPU_HIP_DISPATCH_MODE",
                    "SPU_VULKAN_DISPATCH_MODE"):
            env[var] = combo["dispatch"]
    return env


def build_command(a, binary, dec_api, chn_api, K, n_frames, threads, buffers, max_fra=None):
    max_fra = a.max_fra if max_fra is None else max_fra
    cmd = [str(binary),
           "-K", str(K), "-N", str(2 * K),  # rate 1/2
           "--enc-type", "LDPC_5G", "--dec-type", "BP_FLOODING", "--dec-implem", "OMS", "--dec-off", "0.5",
           "--dec-ite", str(a.dec_ite),
           "--dec-api", dec_api, "--chn-api", chn_api,
           "--n-frames", str(n_frames),
           "--pip-threads", ",".join(map(str, threads))]
    if a.pass_buffers:  # a binary built before --pip-buffers only runs with its 3 buffers (checked in main())
        cmd += ["--pip-buffers", str(buffers)]
    cmd += ["--snr-min", f"{a.snr_min:g}", "--snr-max", f"{a.snr_max:g}", "--snr-step", f"{a.snr_step:g}",
            "-e", str(a.max_fe) if a.max_fe is not None else NO_FE_LIMIT]
    if max_fra is not None:
        cmd += ["-n", str(max_fra)]
    if not a.task_stats:
        cmd += ["--no-stats"]
    if not a.no_rt_stats:
        cmd += ["--rt-stats", "--rt-skip", str(a.rt_skip)]
    return cmd + a.extra


def shell_line(cmd, env_delta):
    return " ".join(f"{k}={shlex.quote(v)}" for k, v in env_delta.items()) + " " + shlex.join(cmd)


def run_id(repeat, variant, K, n_frames, replicas, buffers, combo):
    return (f"r{repeat}_{variant}_K{K}_nf{n_frames}_rep{replicas}_buf{buffers}_fusion-{combo['fusion']}"
            f"_dispatch-{combo['dispatch']}_async-{combo['async']}_wait-{combo['wait']}")


def fixed_settings(a, binary):
    """What stays the same over the sweep: a --resume must not mix runs made with other values."""
    return {"binary": str(binary), "api": a.api, "chn_api": a.chn_api, "rate": "1/2", "dec_ite": a.dec_ite,
            "pip_threads": a.pip_threads, "replicated_stages": a.replicated_stages,
            "snr": [a.snr_min, a.snr_max, a.snr_step], "max_fe": a.max_fe, "max_fra": a.max_fra,
            "max_time": a.max_time, "task_stats": a.task_stats, "rt_stats": not a.no_rt_stats,
            "rt_skip": a.rt_skip, "extra": a.extra}


# ------------------------------------------------------------------------------------------------ one run
def stop(proc, grace):
    """One SIGINT (StreamPU ends the run cleanly; a second one would kill it), then SIGKILL after 'grace'."""
    try:
        proc.send_signal(signal.SIGINT)
    except ProcessLookupError:
        return "sigint"
    try:
        proc.wait(timeout=grace)
        return "sigint"
    except subprocess.TimeoutExpired:
        proc.kill()
        proc.wait()
        return "killed"


def run_one(a, cmd, env_delta, base_env, log_path, cwd):
    """Runs 'cmd' for --max-time seconds at most. Returns its exit code, how it was stopped (None: it ended by
    itself; 'sigint'; 'killed'), its duration and its output."""
    env = dict(base_env)
    env.update(env_delta)
    inherited = {k: v for k, v in base_env.items() if k.startswith("SPU_") or k in ("AFF3CT_CLI_PATH",
                                                                                        "VK_DRIVER_FILES")}
    t0 = time.monotonic()
    with open(log_path, "w") as log:
        log.write(f"# command : {shell_line(cmd, env_delta)}\n")
        log.write(f"# inherited: {' '.join(f'{k}={v}' for k, v in sorted(inherited.items())) or '-'}\n")
        log.write(f"# cwd     : {cwd}\n")
        log.flush()
        # Own session: a Ctrl+C at the terminal reaches this script only, which then stops the run with a
        # single SIGINT (two make StreamPU kill the process before its final report).
        proc = subprocess.Popen(cmd, env=env, cwd=cwd, stdin=subprocess.DEVNULL, stdout=log,
                                stderr=subprocess.STDOUT, start_new_session=True)
        stopped = None
        try:
            proc.wait(timeout=a.max_time)
        except subprocess.TimeoutExpired:
            stopped = stop(proc, a.grace)
        except KeyboardInterrupt:
            stop(proc, a.grace)
            raise
    wall = time.monotonic() - t0
    return proc.returncode, stopped, wall, log_path.read_text(errors="replace")


def probe(a, binary, dec_api, chn_api, base_env, log_path, cwd):
    """A short run: does the binary run with these APIs, with no fusion and the poll wait? Returns its time."""
    cmd = build_command(a, binary, dec_api, chn_api, a.K_min, a.frames_min, stage_threads(a, a.min_replicas),
                        a.buffers[0], max_fra=PROBE_FRAMES)
    env_delta = feature_env({"fusion": "off", "dispatch": "n/a", "async": "off", "wait": "poll"})
    rc, stopped, wall, text = run_one(a, cmd, env_delta, base_env, log_path, cwd)
    m = RUNTIME_RE.search(text)
    if rc != 0 or stopped is not None or m is None:
        why = (f"exit code {rc}" if rc != 0 else f"not done after --max-time {a.max_time:g} s" if stopped
               else "no '# GPU runtime:' line")
        tail = "\n".join(text.splitlines()[-15:])
        sys.exit(f"(EE) the first short run failed ({why}), see {log_path}:\n{tail}")
    if m.group(1) != "off":
        sys.exit(f"(EE) the first short run had the fusion '{m.group(1)}', not 'off': the StreamPU of this binary "
                 f"does not read SPU_GPU_FUSION=0, see {log_path}")
    if m.group(3) != "poll":
        sys.exit(f"(EE) the first short run waited in '{m.group(3)}' mode, not 'poll': the StreamPU of this binary "
                 f"does not read SPU_GPU_WAIT=poll, see {log_path}")
    return wall


def to_float(raw):
    try:
        return float(raw)
    except (TypeError, ValueError):
        return None


def rt_numbers(line):
    # NAME | TASK | REP | ORDER || CALLS | TIME || AVG | STD | MIN | P50 | P90 | P99 | P99.9 | P99.99 | MAX || THR ...
    f = [x.strip() for x in re.split(r"\|+", line.lstrip("# "))]
    if len(f) < 16:
        return {}
    return {"avg": to_float(f[6]), "p50": to_float(f[9]), "p99": to_float(f[11]), "p999": to_float(f[12]),
            "max": to_float(f[14]), "thr": to_float(f[15])}


def parse_points(text):
    """Per Eb/N0 point, in order: its last BER/FER row (the final report), and the RT statistics printed after it
    (they come before the rows of the next point)."""
    points = {}
    current = None
    for line in re.split(r"[\r\n]+", text):
        m = ROW_RE.match(line)
        if m:
            current = m.group(2)
            points.setdefault(current, {})["final"] = {
                "fra": int(m.group(3)), "be": int(m.group(4)), "fe": int(m.group(5)), "ber": to_float(m.group(6)),
                "fer": to_float(m.group(7)), "sim_thr_mbps": to_float(m.group(8))}
        elif current is not None:
            if "PIPELINE E2E" in line:
                points[current]["e2e"] = rt_numbers(line)
            elif f"STAGE {CHN_STAGE} (" in line:
                points[current]["chn"] = rt_numbers(line)
            elif f"STAGE {DEC_STAGE} (" in line:
                points[current]["dec"] = rt_numbers(line)
    return points


def check_runtime(text, combo):
    m = RUNTIME_RE.search(text)
    if m is None:
        return False, ""
    fusion, async_, wait = m.groups()
    ok = (fusion, async_, wait) == (combo["fusion"], combo["async"], combo["wait"])
    if combo["dispatch"] != "n/a":
        d = DISPATCH_RE.search(text)
        ok = ok and d is not None and d.group(1).strip() == combo["dispatch"]
    return ok, m.group(0)[len("# GPU runtime: "):].strip()


def run_status(rc, stopped, runtime_ok):
    if stopped == "killed":
        return "hang"
    if rc is not None and rc < 0:
        try:
            return f"signal {signal.Signals(-rc).name}"
        except ValueError:
            return f"signal {-rc}"
    if rc != 0:
        return f"exit {rc}"
    if not runtime_ok:
        return "mismatch"
    return "ok"


def point_status(a, run_st, point):
    """Status of one SNR point of a run whose own status is 'run_st'."""
    if run_st != "ok":
        return run_st
    if point is None or "final" not in point:
        return "timeout"  # not reached before the SIGINT at --max-time (or no report at all)
    if a.max_fe is None and a.max_fra is None:
        return "ok"  # time-only runs: the SIGINT is the planned end of the single point
    final = point["final"]
    done = ((a.max_fe is not None and final["fe"] >= a.max_fe) or
            (a.max_fra is not None and final["fra"] >= a.max_fra))
    return "ok" if done else "timeout"


# ------------------------------------------------------------------------------------------------ summary
def combo_str(key):
    return "/".join(key)


def csv_columns(csv_path):
    with open(csv_path, newline="") as f:
        return next(csv.reader(f), [])


def read_rows(csv_path):
    with open(csv_path, newline="") as f:
        reader = csv.DictReader(f)
        if reader.fieldnames == LEGACY_FIELDS:
            return [dict(r, buffers=str(DEFAULT_BUFFERS)) for r in reader]
        if reader.fieldnames != FIELDS:
            sys.exit(f"(EE) {csv_path} was written by another version of this script (other columns)")
        return list(reader)


def summarize(csv_path):
    rows = read_rows(csv_path)
    ok = [r for r in rows if r["status"] == "ok" and to_float(r["sim_thr_mbps"]) is not None]
    out = []
    out.append(f"{len({r['run_id'] for r in rows})} run(s), {len(rows)} SNR point(s), {len(ok)} ok")
    failures = Counter(r["status"] for r in rows if r["status"] != "ok")
    if failures:
        out.append("not ok: " + ", ".join(f"{s} x{n}" for s, n in failures.most_common()))
        for r in rows:
            if r["status"] != "ok":
                out.append(f"  {r['status']:<14} Eb/N0 {r['ebn0']:>6}  {r['log']}")
    if not ok:
        return "\n".join(out)

    thr, p99 = defaultdict(list), defaultdict(list)
    for r in ok:
        key = ((int(r["K"]), int(r["n_frames"]), int(r["replicas"]), int(r["buffers"]), r["ebn0"])
               + tuple(r[s] for s in SETTINGS))
        thr[key].append(float(r["sim_thr_mbps"]))
        if to_float(r["e2e_p99_us"]) is not None:
            p99[key].append(float(r["e2e_p99_us"]))
    thr = {k: statistics.median(v) for k, v in thr.items()}
    p99 = {k: statistics.median(v) for k, v in p99.items()}
    npt = 5  # (K, frames, replicas, buffers, Eb/N0) come first in a key, then the SETTINGS
    defaults = dict(DEFAULTS)
    if all(k[npt + SETTINGS.index("dispatch")] == "n/a" for k in thr):
        defaults["dispatch"] = "n/a"
    for i, name in enumerate(SETTINGS):  # a reference value not swept (e.g. --async on): the first one swept
        present = {k[npt + i] for k in thr}
        if defaults[name] not in present:
            defaults[name] = min(present, key=lambda v: CHOICES[name].index(v) if v in CHOICES[name] else -1)
    default = tuple(defaults[name] for name in SETTINGS)
    w = 34  # width of a 'variant/fusion/dispatch/async/wait' column

    def point_order(pt):
        return pt[0], pt[1], pt[2], pt[3], float(pt[4])

    def point_str(pt):
        return f"{pt[0]:>5} {pt[1]:>6} {pt[2]:>4} {pt[3]:>3} {pt[4]:>6}"

    point_head = f"{'K':>5} {'frames':>6} {'repl':>4} {'buf':>3} {'Eb/N0':>6}"

    out.append("")
    out.append("Throughput (SIM_THR, Mb/s, median over the repeats) and end-to-end P99 latency per point.")
    out.append("Combinations read chain/fusion/dispatch/async/wait. 'default' is the reference: the "
               f"{defaults['variant']} chain, " + combo_str(default))
    out.append("")
    head = (f"{point_head} | {'best throughput':<{w}} {'Mb/s':>9} {'default':>9} "
            f"{'gain':>6} | {'lowest E2E P99':<{w}} {'P99 (us)':>10} {'default':>10}")
    out.append(head)
    out.append("-" * len(head))
    for point in sorted({k[:npt] for k in thr}, key=point_order):
        cands = {k: v for k, v in thr.items() if k[:npt] == point}
        best = max(cands, key=cands.get)
        ref = thr.get(point + default)
        gain = f"x{cands[best] / ref:.2f}" if ref else "-"
        lat = {k: v for k, v in p99.items() if k[:npt] == point}
        best_lat = min(lat, key=lat.get) if lat else None
        ref_lat = p99.get(point + default)
        out.append(f"{point_str(point)} | {combo_str(best[npt:]):<{w}} {cands[best]:>9.2f} "
                   f"{(f'{ref:.2f}' if ref else '-'):>9} {gain:>6} | "
                   f"{(combo_str(best_lat[npt:]) if best_lat else '-'):<{w}} "
                   f"{(f'{lat[best_lat]:.1f}' if best_lat else '-'):>10} "
                   f"{(f'{ref_lat:.1f}' if ref_lat else '-'):>10}")

    out.append("")
    out.append("Effect of the chain and of each switch: throughput ratio against the reference value, all else")
    out.append("equal (geometric mean, min and max over the matching pairs of points).")
    out.append("")
    head = f"{'setting':<9} {'value':<10} {'vs':<10} {'pairs':>5} {'geomean':>8} {'min':>7} {'max':>7}"
    out.append(head)
    out.append("-" * len(head))
    for i, name in enumerate(SETTINGS):
        idx = npt + i
        values = sorted({k[idx] for k in thr})
        ref_v = defaults[name] if defaults[name] in values else values[0]
        for v in values:
            if v == ref_v:
                continue
            ratios = [t / thr[k[:idx] + (ref_v,) + k[idx + 1:]] for k, t in thr.items()
                      if k[idx] == v and k[:idx] + (ref_v,) + k[idx + 1:] in thr]
            if ratios:
                out.append(f"{name:<9} {v:<10} {ref_v:<10} {len(ratios):>5} "
                           f"{statistics.geometric_mean(ratios):>8.3f} {min(ratios):>7.3f} {max(ratios):>7.3f}")

    out.append("")
    out.append("Top 10 throughputs")
    out.append("")
    head = f"{point_head} {'chain/fusion/dispatch/async/wait':<{w}} {'Mb/s':>9} {'P99 (us)':>10}"
    out.append(head)
    out.append("-" * len(head))
    for k in sorted(thr, key=thr.get, reverse=True)[:10]:
        out.append(f"{point_str(k[:npt])} {combo_str(k[npt:]):<{w}} {thr[k]:>9.2f} "
                   f"{(f'{p99[k]:.1f}' if k in p99 else '-'):>10}")
    return "\n".join(out)


# ------------------------------------------------------------------------------------------------ main
def main():
    a = parse_args(sys.argv[1:])

    if a.summary_only:
        csv_path = a.out / "results.csv"
        if not csv_path.is_file():
            sys.exit(f"(EE) no {csv_path}")
        print(summarize(csv_path))
        return 0

    available = CHAINS[a.api]
    variants = a.variants or DEFAULT_VARIANTS
    absent = [v for v in variants if v not in available]
    if absent and a.variants:
        sys.exit(f"(EE) --api {a.api} has no {', '.join(absent)} chain (it has: {', '.join(available)})")
    variants = [v for v in variants if v in available]
    chains = {v: (available[v][0], a.chn_api or available[v][1]) for v in variants}  # variant -> (dec, chn)
    binary = find_binary(a.bin)
    if not os.access(binary, os.X_OK):
        sys.exit(f"(EE) {binary} is not an executable")

    base_env = {k: v for k, v in os.environ.items() if k not in CLEARED_ENV}
    dropped = sorted(k for k in os.environ if k in CLEARED_ENV)
    cli_path = a.cli_path or (Path(os.environ["AFF3CT_CLI_PATH"]) if "AFF3CT_CLI_PATH" in os.environ
                              else REPO_ROOT / "lib" / "aff3ct")
    if not (cli_path / "conf").is_dir():
        print(f"(WW) AFF3CT_CLI_PATH={cli_path} has no 'conf' folder: the LDPC matrices may not be found",
              file=sys.stderr)
    base_env["AFF3CT_CLI_PATH"] = str(cli_path.resolve())

    Ks = sweep_values(a.K_min, a.K_max, a.K_step if a.K_step is not None else 1)
    g_dir = cli_path.resolve() / "conf" / "enc" / "LDPC" / "5G"
    missing = [(K, g_matrix(K)) for K in Ks if not (g_dir / g_matrix(K)).is_file()]
    if missing:
        sys.exit(f"(EE) {g_dir} lacks the encoder matrix of some K (the binary would crash on them):\n"
                 + "\n".join(f"       K = {K:<5} needs {name}" for K, name in missing)
                 + "\n     Use --cli-path with an AFF3CT folder whose conf/ has them, or leave these K out.")

    help_text = binary_help(binary, base_env)
    compiled = compiled_dec_apis(help_text)
    not_built = [dec for dec, _ in chains.values() if compiled is not None and dec not in compiled]
    if not_built:
        sys.exit(f"(EE) {binary} was not built with --dec-api {', '.join(not_built)} "
                 f"(compiled: {', '.join(compiled)})")
    # A binary built before --pip-buffers rejects the option and runs with 3 buffers: it is only passed when the help
    # lists it.
    a.pass_buffers = help_text is not None and "--pip-buffers" in help_text
    if not a.pass_buffers and a.buffers != [DEFAULT_BUFFERS]:
        why = "its help (-h) cannot be read" if help_text is None else "it predates --pip-buffers: rebuild it"
        sys.exit(f"(EE) --buffers {','.join(map(str, a.buffers))}: {binary} cannot take them ({why}); "
                 f"without --buffers, every run has {DEFAULT_BUFFERS} buffers")

    dispatch_applies = any({backend(dec), backend(chn)} & DISPATCH_BACKENDS for dec, chn in chains.values())
    requested = {name: getattr(a, f"feat_{name}", None) for name in FEATURES}  # wait has no option
    values = {name: list(requested.get(name) or CHOICES[name]) for name in FEATURES}
    if not dispatch_applies:
        values["dispatch"] = ["n/a"]

    out_dir = (a.out or Path.cwd() / "tidepu_explore" /
               f"{a.api}_{datetime.datetime.now():%Y%m%d-%H%M%S}").resolve()
    csv_path = out_dir / "results.csv"
    logs_dir = out_dir / "logs"
    config_path = out_dir / "config.json"
    fixed = fixed_settings(a, binary)
    done = set()
    if csv_path.is_file() and not a.dry_run:
        if not a.resume:
            sys.exit(f"(EE) {csv_path} exists: add --resume to complete it, or choose another --out")
        if csv_columns(csv_path) == LEGACY_FIELDS:
            sys.exit(f"(EE) --resume: {csv_path} was written before --buffers (its run ids have no buffer count): "
                     f"choose another --out (--summary-only still reads it)")
        if config_path.is_file():
            old = json.loads(config_path.read_text()).get("fixed", {})
            changed = sorted(k for k in fixed if old.get(k) != fixed[k])
            if changed:
                sys.exit(f"(EE) --resume: {out_dir} was made with other values of: {', '.join(changed)} "
                         f"(see {config_path})")
        not_ok = set()
        for row in read_rows(csv_path):
            (done if row["status"] == "ok" else not_ok).add(row["run_id"])
        done -= not_ok  # a run is done when all its SNR points are ok

    probe_note = "skipped (--dry-run)"
    if not a.dry_run:
        logs_dir.mkdir(parents=True, exist_ok=True)
        print(f"# first short run per chain ({PROBE_FRAMES} frames per SNR point)...", flush=True)
        walls = [f"{v} {probe(a, binary, dec, chn, base_env, logs_dir / f'probe_{v}.log', out_dir):.1f} s"
                 for v, (dec, chn) in chains.items()]
        probe_note = f"ok ({', '.join(walls)})"

    frames = sweep_values(a.frames_min, a.frames_max, a.frames_step)
    replicas = sweep_values(a.min_replicas, a.max_replicas, a.replicas_step)
    combos = [dict(zip(FEATURES, c)) for c in itertools.product(*(values[n] for n in FEATURES))]
    # Repeats outermost, so that the runs of one combination are spread over the whole sweep.
    plan = []
    shuffler = random.Random(a.seed)
    for r in range(1, a.repeat + 1):
        runs = [(r, v, K, nf, rep, buf, c) for v in variants for K in Ks for nf in frames for rep in replicas
                for buf in a.buffers for c in combos]
        if a.shuffle:
            shuffler.shuffle(runs)
        plan += runs
    todo = [run for run in plan if run_id(*run) not in done]

    criteria = " or ".join(s for s in (f"{a.max_fe} frame errors" if a.max_fe else "",
                                       f"{a.max_fra} frames" if a.max_fra else "") if s)
    print(f"# binary      : {binary}")
    print(f"# chains      : " + ", ".join(f"{v} (decoder {dec}, channel {chn})" for v, (dec, chn) in chains.items())
          + (f"  [{a.api} has no {', '.join(absent)}]" if absent else ""))
    print(f"# code        : 5G LDPC, rate 1/2 (N = 2K), BP flooding OMS, {a.dec_ite} iterations")
    print(f"# K           : {', '.join(map(str, Ks))}")
    print(f"# Eb/N0 (dB)  : {', '.join(a.snr_points)}")
    print(f"# frames      : {', '.join(map(str, frames))}")
    print(f"# replicas R  : {', '.join(map(str, replicas))}  (stage(s) "
          f"{', '.join(f'{s} {STAGE_NAMES[s]}' for s in a.replicated_stages)})")
    print(f"# threads     : {threads_label(a)}")
    print(f"# buffers     : {', '.join(map(str, a.buffers))}  (slots per inter-stage synchronization"
          + ("" if a.pass_buffers else f"; --pip-buffers not passed: this binary predates it") + ")")
    for name in FEATURES:
        print(f"# {name:<11} : {', '.join(values[name])}"
              + ("  (no CUDA, HIP or Vulkan task)" if name == "dispatch" and not dispatch_applies else ""))
    print("# end         : " + (f"an SNR point after {criteria}; a run after {a.max_time:g} s at most" if criteria
                               else f"a run after {a.max_time:g} s"))
    print("# statistics  : " + ("per-task ON (async has no effect)" if a.task_stats else "per-task off")
          + (", RT off" if a.no_rt_stats else f", RT on (skip {a.rt_skip})"))
    print(f"# first run   : {probe_note}")
    if dropped:
        print(f"# cleared env : {', '.join(dropped)}")
    if a.extra:
        print(f"# extra args  : {shlex.join(a.extra)}")
    print(f"# runs        : {len(plan)} ({len(chains)} chain(s) x {len(combos)} combinations x {len(Ks)} K x "
          f"{len(frames)} frame counts x {len(replicas)} replica counts x {len(a.buffers)} buffer counts x "
          f"{a.repeat} repeat(s))" +
          (f", shuffled (seed {a.seed})" if a.shuffle else "") +
          (f", {len(plan) - len(todo)} already done" if done else ""))
    if not a.dry_run:
        eta = datetime.timedelta(seconds=round(len(todo) * (a.max_time + 2. + a.pause)))
        print(f"# time        : {'at most ' if criteria else ''}{eta}")
        print(f"# output      : {out_dir}")
    print("#", flush=True)

    if a.dry_run:
        for repeat, variant, K, nf, rep, buf, combo in todo:
            dec, chn = chains[variant]
            cmd = build_command(a, binary, dec, chn, K, nf, stage_threads(a, rep), buf)
            print(shell_line(cmd, feature_env(combo)))
        return 0

    if not (a.resume and config_path.is_file()):
        config_path.write_text(json.dumps(
            {"argv": sys.argv, "fixed": fixed, "chains": chains, "K": Ks, "frames": frames, "replicas": replicas,
             "buffers": a.buffers, "values": values,
             "snr_points": a.snr_points, "started": datetime.datetime.now().isoformat(timespec="seconds")},
            indent=2) + "\n")

    new_file = not csv_path.is_file()
    interrupted = False
    t_start = time.monotonic()
    with open(csv_path, "a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS)
        if new_file:
            writer.writeheader()
        for i, (repeat, variant, K, nf, rep, buf, combo) in enumerate(todo, 1):
            dec_api, chn_api = chains[variant]
            threads = stage_threads(a, rep)
            rid = run_id(repeat, variant, K, nf, rep, buf, combo)
            log_path = logs_dir / f"{rid}.log"
            cmd = build_command(a, binary, dec_api, chn_api, K, nf, threads, buf)
            env_delta = feature_env(combo)

            label = (f"[{i}/{len(todo)}] {dec_api:<14} K={K:<4} nf={nf:<4} rep={rep:<2} buf={buf:<2} "
                     f"fusion={combo['fusion']:<3} dispatch={combo['dispatch']:<8} async={combo['async']:<3} "
                     f"wait={combo['wait']:<5}")
            print(label, end=" ", flush=True)
            try:
                rc, stopped, wall, text = run_one(a, cmd, env_delta, base_env, log_path, out_dir)
            except KeyboardInterrupt:
                print("-> interrupted")
                interrupted = True
                break

            runtime_ok, runtime = check_runtime(text, combo)
            run_st = run_status(rc, stopped, runtime_ok)
            points = parse_points(text)
            labels = a.snr_points + [p for p in points if p not in a.snr_points]
            statuses = []
            for ebn0 in labels:
                pt = points.get(ebn0, {})
                status = point_status(a, run_st, pt)
                statuses.append(status)
                final, e2e, chn, dec = pt.get("final", {}), pt.get("e2e", {}), pt.get("chn", {}), pt.get("dec", {})
                writer.writerow({
                    "run_id": rid, "repeat": repeat, "api": a.api, "variant": variant, "dec_api": dec_api,
                    "chn_api": chn_api,
                    "K": K, "N": 2 * K, "n_frames": nf, "replicas": rep, "buffers": buf,
                    "pip_threads": ",".join(map(str, threads)), **combo,
                    "ebn0": ebn0, "status": status, "exit_code": rc, "wall_s": f"{wall:.1f}", **final,
                    "e2e_avg_us": e2e.get("avg"), "e2e_p50_us": e2e.get("p50"), "e2e_p99_us": e2e.get("p99"),
                    "e2e_p999_us": e2e.get("p999"), "e2e_max_us": e2e.get("max"), "e2e_thr_fps": e2e.get("thr"),
                    "chn_stage_avg_us": chn.get("avg"), "chn_stage_p99_us": chn.get("p99"),
                    "dec_stage_avg_us": dec.get("avg"), "dec_stage_p99_us": dec.get("p99"),
                    "runtime": runtime, "log": str(log_path.relative_to(out_dir))})
            f.flush()

            elapsed = time.monotonic() - t_start
            eta = datetime.timedelta(seconds=round(elapsed / i * (len(todo) - i)))
            thrs = [points[p]["final"]["sim_thr_mbps"] for p in labels if "final" in points.get(p, {})]
            thr = " ".join(f"{t:.2f}" for t in thrs) + " Mb/s" if thrs else "no result"
            p99 = ""
            if len(labels) == 1 and points.get(labels[0], {}).get("e2e", {}).get("p99") is not None:
                p99 = f"  P99 {points[labels[0]]['e2e']['p99']:.1f} us"
            counts = Counter(statuses)
            st = ", ".join(s if n == 1 and len(statuses) == 1 else f"{s} x{n}" for s, n in counts.items())
            print(f"-> {thr}{p99}  [{st}]  {wall:.1f} s  eta {eta}", flush=True)

            if i < len(todo):
                try:
                    time.sleep(a.pause)
                except KeyboardInterrupt:
                    interrupted = True
                    break

    summary = summarize(csv_path)
    (out_dir / "summary.txt").write_text(summary + "\n")
    print("#")
    print(summary)
    print(f"\n# results: {csv_path}\n# summary: {out_dir / 'summary.txt'}")
    if interrupted:
        print(f"# interrupted: complete it with the same arguments plus --resume --out {shlex.quote(str(out_dir))}")
        return 130
    return 0


if __name__ == "__main__":
    try:
        sys.exit(main())
    except KeyboardInterrupt:
        sys.exit(130)
    except BrokenPipeError:  # e.g. '--dry-run | head': no second error when Python flushes stdout at exit
        os.dup2(os.open(os.devnull, os.O_WRONLY), sys.stdout.fileno())
        sys.exit(0)
