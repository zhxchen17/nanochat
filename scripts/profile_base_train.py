"""
Profile scripts/base_train.py WITHOUT modifying it.

Launch EXACTLY like base_train, just swap the module name (base_train -> profile_base_train):

  OMP_NUM_THREADS=1 torchrun --standalone --nproc_per_node=8 -m scripts.profile_base_train -- \
      --depth=24 --target-param-data-ratio=8 --device-batch-size=16 --fp8 \
      --num-iterations=30 --eval-every=-1 --core-metric-every=-1 --sample-every=-1 --run=dummy

How it works:
  - We start a torch.profiler with a schedule (wait -> warmup -> active) so the
    torch.compile / fp8-calibration / autotune warmup steps are skipped.
  - We advance that schedule once per optimization step by monkeypatching the
    optimizer's `.step()` -- so we never touch base_train.py.
  - We then run base_train by importing it (base_train.py executes everything,
    including the training loop, at module top level). The CLI args after `--`
    are forwarded untouched to base_train's own argparse.
  - Only rank 0 records, so you get a single clean trace (no 8x overhead).
  - As soon as the profiling window closes, ALL ranks exit (no need to wait out
    --num-iterations). Disable with NANOCHAT_PROFILE_EXIT=0 to run to completion.

Output (rank 0): a Top-25 CUDA-op table to stdout, a chrome trace file, and an
auto-generated Meta-internal Perfetto UI link (trace uploaded to Manifold via KernelHub).
The local trace also opens at chrome://tracing or https://ui.perfetto.dev .

Tunables (env vars):
  NANOCHAT_PROFILE_WAIT   (default 15)  steps to skip before profiling
  NANOCHAT_PROFILE_WARMUP (default 5)   profiler warmup steps
  NANOCHAT_PROFILE_ACTIVE (default 8)   steps actually recorded
  NANOCHAT_PROFILE_EXIT   (default 1)   exit all ranks after the window (1) or run full (0)
  NANOCHAT_PROFILE_STACK  (default 0)   capture Python/C++ stacks per op (1) -- adds overhead
  NANOCHAT_PROFILE_TRACE  (default pretrain_trace.json)  output trace path
  NANOCHAT_PROFILE_BUCKET (default gpu_traces)  manifold bucket for the uploaded trace
Make sure --num-iterations is comfortably > WAIT+WARMUP+ACTIVE (default 28), e.g.
--num-iterations=30. The run exits ~1 step after the window closes, so the trace is
always saved + uploaded before any rank exits.
"""
import os
import sys
import getpass
import subprocess

import torch

WAIT = int(os.environ.get("NANOCHAT_PROFILE_WAIT", 15))
WARMUP = int(os.environ.get("NANOCHAT_PROFILE_WARMUP", 5))
ACTIVE = int(os.environ.get("NANOCHAT_PROFILE_ACTIVE", 8))
EXIT_AFTER_PROFILE = os.environ.get("NANOCHAT_PROFILE_EXIT", "1") == "1"
WITH_STACK = os.environ.get("NANOCHAT_PROFILE_STACK", "0") == "1"  # Python/C++ stacks per op (adds overhead)
TRACE_PATH = os.environ.get("NANOCHAT_PROFILE_TRACE", "pretrain_trace.json")

# Meta-internal: upload the trace to Manifold and build a (VPN-less) KernelHub Perfetto link.
# Convention from a known-working team script: bucket `gpu_traces`, path `tree/<user>/<file>`.
PERFETTO_BUCKET = os.environ.get("NANOCHAT_PROFILE_BUCKET", "gpu_traces")


def _upload_to_perfetto(local_path):
    """Upload `local_path` to Manifold; return a Perfetto UI URL, or None on failure."""
    try:
        user = getpass.getuser()
    except Exception:
        user = "unknown"
    remote_path = f"tree/{user}/{os.path.basename(local_path)}"
    # --overwrite: re-runs upload to the same path (default predicate refuses, -> 409/rc=49)
    cmd = ["manifold", "put", local_path, f"{PERFETTO_BUCKET}/{remote_path}", "--threads", "20", "--overwrite"]
    try:
        ret = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, text=True, timeout=180)
    except FileNotFoundError:
        print("[profile] `manifold` CLI not found (try: feature install manifold); "
              "skipping upload — open the local trace file instead.", flush=True)
        return None
    except subprocess.TimeoutExpired:
        print("[profile] manifold put timed out (180s); skipping upload.", flush=True)
        return None
    if ret.returncode != 0:
        # manifold logs INFO banners first; the real error is at the tail of stdout/stderr
        err = ((ret.stderr or "") + (ret.stdout or "")).strip()
        print(f"[profile] manifold put failed (rc={ret.returncode}): ...{err[-500:]}", flush=True)
        return None
    return (f"https://www.internalfb.com/intern/kernelhub/perfetto/"
            f"?bucket={PERFETTO_BUCKET}&trace_path={remote_path}")


is_master = int(os.environ.get("RANK", 0)) == 0
# Exit one step AFTER the window's last active step, so on_trace_ready (trace dump + upload)
# is guaranteed to have fired first. All ranks use this same count => they exit in lockstep
# (right after a step's collectives complete), so no rank hangs on the next NCCL collective.
_exit_at_step = WAIT + WARMUP + ACTIVE + 1

# Profiler lives on rank 0 only (single clean trace, no 8x overhead).
_prof = None
_state = {"done": False}
if is_master:
    def _on_trace_ready(p):
        print(p.key_averages().table(sort_by="self_cuda_time_total", row_limit=25), flush=True)
        p.export_chrome_trace(TRACE_PATH)
        print(f"[profile] wrote chrome trace -> {os.path.abspath(TRACE_PATH)}", flush=True)
        url = _upload_to_perfetto(TRACE_PATH)
        if url:
            print(f"[profile] Perfetto UI: {url}", flush=True)
        if WITH_STACK:
            stacks_path = os.path.splitext(TRACE_PATH)[0] + "_stacks.txt"
            p.export_stacks(stacks_path, "self_cuda_time_total")  # FlameGraph-format stacks
            print(f"[profile] wrote flamegraph stacks -> {os.path.abspath(stacks_path)}", flush=True)
        _state["done"] = True

    _prof = torch.profiler.profile(
        activities=[torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA],
        schedule=torch.profiler.schedule(wait=WAIT, warmup=WARMUP, active=ACTIVE, repeat=1),
        on_trace_ready=_on_trace_ready,
        with_stack=WITH_STACK,    # Python/C++ source stacks per op (off by default: overhead + distorts timing)
        with_modules=WITH_STACK,  # also record the nn.Module hierarchy in those stacks
    )

# Hook every optimizer step on ALL ranks WITHOUT editing base_train: rank 0 advances the
# profiler schedule; once the window closes, every rank exits so we stop training immediately.
# Patch the classes BEFORE base_train builds the optimizer instance.
import nanochat.optim as _optim  # noqa: E402

_step_count = {"n": 0}


def _wrap_step(cls):
    real_step = cls.step

    def step(self, *args, **kwargs):
        out = real_step(self, *args, **kwargs)   # this step's collectives are complete here
        if _prof is not None:
            _prof.step()                         # may fire on_trace_ready (dump + upload) synchronously
        _step_count["n"] += 1
        if EXIT_AFTER_PROFILE and _step_count["n"] >= _exit_at_step:
            # Safe to bail: all ranks hit this at the same step, right after the step's
            # reduce_scatter/all_gather finished, so nobody is left waiting on a collective.
            # (rank 0 has already finished its dump+upload above.)
            sys.stdout.flush()
            sys.stderr.flush()
            os._exit(0)
        return out

    cls.step = step


for _cls in (_optim.MuonAdamW, _optim.DistMuonAdamW):
    _wrap_step(_cls)

if is_master:
    print(f"[profile] rank0 recording steps {WAIT + WARMUP}..{WAIT + WARMUP + ACTIVE - 1} "
          f"(wait={WAIT}, warmup={WARMUP}, active={ACTIVE}); "
          f"{'all ranks exit once the trace is saved' if EXIT_AFTER_PROFILE else 'training continues to the end'}",
          flush=True)
    _prof.start()

try:
    import scripts.base_train  # noqa: F401  -- runs the full training at import time
finally:
    # Reached only if we did NOT early-exit (EXIT disabled, or too few iterations to fill the window).
    if _prof is not None:
        try:
            _prof.stop()
        except Exception:
            pass
        if not _state["done"]:
            print(f"[profile] WARNING: profiling window never completed — "
                  f"run with --num-iterations > {_exit_at_step}.", flush=True)
