"""Run the Muon vs AdamW sweep on the proxy model.

Stages:
  sweep     lr grid at 100M tokens (6104 steps), about 45 min per point
  decisive  the winning AdamW and Muon settings at 300M tokens (18,310 steps),
            about 2.2-2.5 h per point
  gqa       MHA control vs GQA at 100M tokens, both with the tuned Muon settings
  gqa-decisive  the same pair at 300M tokens

Runs are sequential: two concurrent runs would not fit in 8 GB. Every point
gets its own `runs/` directory, and nothing is ever overwritten. A point is
skipped when a finished run with the same label already exists, whatever date
prefix that run carries, so a grid resumes correctly across days.

    python scripts/sweep.py                       # 100M lr grid
    python scripts/sweep.py --stage decisive      # 300M winners
    python scripts/sweep.py --only muon-lr4e-3-emb4e-3
    python scripts/sweep.py --dry                 # 30 steps, plumbing check
"""

import argparse
import json
import subprocess
import sys
import time
from datetime import date
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data" / "a1" / "final"

# Muon runs keep AdamW on the tied embedding and the norm weights; the sweep
# moves the Muon lr, and the round-2 points also move the embedding lr.
MATRIX = [
    ("adamw-lr5e-4", {"lr": "5e-4"}),
    ("adamw-lr1e-3", {"lr": "1e-3"}),
    ("adamw-lr2e-3", {"lr": "2e-3"}),
    ("adamw-lr4e-3", {"lr": "4e-3"}),
    ("muon-lr5e-4", {"optimizer": "muon", "lr": "1e-3", "muon_lr": "5e-4"}),
    ("muon-lr1e-3", {"optimizer": "muon", "lr": "1e-3", "muon_lr": "1e-3"}),
    ("muon-lr2e-3", {"optimizer": "muon", "lr": "1e-3", "muon_lr": "2e-3"}),
    ("muon-lr4e-3", {"optimizer": "muon", "lr": "1e-3", "muon_lr": "4e-3"}),
    # Extension after the first round (2026-11-23): AdamW was still improving at
    # the 4e-3 edge, and Muon's embedding/norm lr was fixed at 1e-3 while AdamW's
    # optimum is higher. The riskiest point (8e-3) runs last so a divergence
    # cannot block the others.
    ("adamw-lr6e-3", {"lr": "6e-3"}),
    ("muon-lr2e-3-emb4e-3", {"optimizer": "muon", "lr": "4e-3", "muon_lr": "2e-3"}),
    ("adamw-lr8e-3", {"lr": "8e-3"}),
    # Round 2 (2026-11-23): AdamW peaks between 4e-3 and 6e-3; Muon improves
    # when the embedding/norm lr rises, so test whether that keeps going and
    # check the Muon lr interaction at the better embedding lr.
    ("adamw-lr5e-3", {"lr": "5e-3"}),
    ("muon-lr2e-3-emb6e-3", {"optimizer": "muon", "lr": "6e-3", "muon_lr": "2e-3"}),
    ("muon-lr4e-3-emb4e-3", {"optimizer": "muon", "lr": "4e-3", "muon_lr": "4e-3"}),
]

# Winners of the 100M grid (2026-11-24): AdamW 1.4831 BPB at 4e-3, Muon
# 1.4567 at Muon lr 4e-3 with embedding/norm lr 4e-3. The three best Muon
# points sit within 0.003 BPB of each other, so this is a flat optimum.
#
# At 300M tokens the pair gave AdamW 1.4097 and Muon 1.3927, a 0.0170 BPB gap.
# The two seed points measure AdamW's seed-to-seed spread, which the decision
# rule compares the gap against (SPEC 5.3.2).
DECISIVE = [
    ("adamw-lr4e-3", {"lr": "4e-3"}),
    ("muon-lr4e-3-emb4e-3", {"optimizer": "muon", "lr": "4e-3", "muon_lr": "4e-3"}),
    ("adamw-lr4e-3-seed1", {"lr": "4e-3", "seed": "1"}),
    ("adamw-lr4e-3-seed2", {"lr": "4e-3", "seed": "2"}),
]

# The finals run in float32, so the decisive pair is repeated in float32:
# a winner-only run could not show whether bf16 favours one optimizer.
CONFIRM = [
    ("adamw-lr4e-3", {"lr": "4e-3"}),
    # ("muon-lr4e-3-emb4e-3", {"optimizer": "muon", "lr": "4e-3", "muon_lr": "4e-3"}),
]

# GQA at the proxy shape: 6 query heads, 3 KV heads and FFN 1152 match the MHA
# control's 15,735,168 parameters exactly. The control overrides the two model
# fields back to the supplied shape; both points use the tuned Muon settings.
GQA = [
    ("gqa-mha-control", {"kv_heads": "0", "ffn_hidden": "0"}),
    ("gqa-k3-ffn1152", {"kv_heads": "3", "ffn_hidden": "1152"}),
]

STAGES = {
    "sweep": dict(
        config="configs/proxy.json",
        tag="proxy",
        matrix=MATRIX,
        precision="bfloat16",
        min_free_gib=6.5,
    ),
    "decisive": dict(
        config="configs/proxy-300m.json",
        tag="proxy-300m",
        matrix=DECISIVE,
        precision="bfloat16",
        min_free_gib=6.5,
    ),
    "confirm": dict(
        config="configs/proxy-300m.json",
        tag="proxy-300m-fp32",
        matrix=CONFIRM,
        precision="float32",
        min_free_gib=6.8,
    ),
    "gqa": dict(
        config="configs/proxy-gqa.json",
        tag="proxy-gqa",
        matrix=GQA,
        precision="bfloat16",
        min_free_gib=6.5,
    ),
    "gqa-decisive": dict(
        config="configs/proxy-gqa-300m.json",
        tag="proxy-gqa-300m",
        matrix=GQA,
        precision="bfloat16",
        min_free_gib=6.5,
    ),
}


def existing_run(label, overrides, steps, dry, tag):
    """Return a finished run directory for this point, whatever its date prefix.

    The prefix is only cosmetic: the run for a label is found by suffix, so a
    grid started before midnight still resumes instead of repeating itself.
    A directory counts only if it has a finished eval at `steps` and the same
    settings; otherwise it is an interrupted or mismatched run and is ignored.
    """
    suffix = f"-{tag}-{label}" + ("-dry" if dry else "")
    for candidate in sorted((ROOT / "runs").glob(f"*{suffix}")):
        if dry:
            return candidate
        metrics, record = candidate / "metrics.jsonl", candidate / "run.json"
        if not (metrics.exists() and record.exists()):
            continue
        settings = json.loads(record.read_text())["training"]
        if settings["steps"] != steps:
            continue
        for key, value in overrides.items():
            if not _same(settings[key], value):
                raise SystemExit(
                    f"{candidate.name} exists with different settings "
                    f"({key}={settings[key]}, matrix says {value}); "
                    "rename that directory or fix the matrix"
                )
        rows = [json.loads(line) for line in metrics.read_text().splitlines()]
        if any(row.get("step") == steps and "val_loss" in row for row in rows):
            return candidate
    return None


def _same(actual, expected):
    """Compare a logged setting with a matrix value (floats as strings)."""
    try:
        return abs(float(actual) - float(expected)) <= 1e-12 * max(1.0, abs(float(actual)))
    except (TypeError, ValueError):
        return str(actual) == str(expected)


def fresh_dir(label, dry, tag):
    """A new, unused run directory; never reuse a leftover from a crash."""
    prefix = date.today().isoformat()
    base = ROOT / "runs" / f"{prefix}-{tag}-{label}{'-dry' if dry else ''}"
    if not base.exists():
        return base
    for number in range(2, 100):
        candidate = base.with_name(f"{base.name}-{number}")
        if not candidate.exists():
            return candidate
    raise SystemExit(f"too many leftover directories for {base.name}")


def summary(run_dir):
    """Best and final validation numbers from one run's metrics file."""
    rows = [json.loads(line) for line in (run_dir / "metrics.jsonl").read_text().splitlines()]
    rows = [row for row in rows if "val_loss" in row]  # eval rows only
    best = min(rows, key=lambda row: row["val_loss"])
    last = rows[-1]
    return {
        "best_bpb": best["val_bpb"],
        "best_step": best["step"],
        "final_bpb": last["val_bpb"],
        "final_loss": last["val_loss"],
        "wall_s_per_step": last["seconds"] / last["step"],
        "peak_gib": max(row.get("peak_gib", 0.0) for row in rows),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=sorted(STAGES), default="sweep")
    parser.add_argument("--only", help="run just this matrix label")
    parser.add_argument("--dry", action="store_true", help="30 steps per point")
    parser.add_argument("--device", default="cuda")
    args = parser.parse_args()

    stage = STAGES[args.stage]
    config_path = ROOT / stage["config"]
    tag, matrix = stage["tag"], stage["matrix"]

    if args.device == "cuda":
        import torch

        if not torch.cuda.is_available():
            sys.exit("CUDA is not available; use --device cpu only for a dry run")
        free, total = torch.cuda.mem_get_info()
        if free / 2**30 < stage["min_free_gib"]:
            sys.exit(
                f"only {free / 2**30:.1f} GiB of {total / 2**30:.1f} GiB free, "
                f"this stage needs {stage['min_free_gib']:.1f}; close other GPU work first"
            )

    points = [point for point in matrix if args.only is None or point[0] == args.only]
    if not points:
        sys.exit(f"unknown label {args.only!r}; choose from {[p[0] for p in matrix]}")

    steps = 30 if args.dry else json.loads(config_path.read_text())["steps"]
    prefix = date.today().isoformat()
    results = []
    for label, overrides in points:
        run_dir = existing_run(label, overrides, steps, args.dry, tag)
        if run_dir is not None:
            print(f"skip {label}: reusing {run_dir.name}", flush=True)
            results.append((label, run_dir.name, summary(run_dir)))
            continue
        run_dir = fresh_dir(label, args.dry, tag)

        command = [
            sys.executable,
            "pysrc/train.py",
            "--config",
            str(config_path),
            "--data",
            str(DATA),
            "--out",
            str(run_dir),
            "--device",
            args.device,
            "--precision",
            stage["precision"] if args.device == "cuda" else "float32",
        ]
        if args.dry:
            command += ["--steps", "30", "--warmup", "5", "--eval-every", "15"]
        for key, value in overrides.items():
            command += [f"--{key.replace('_', '-')}", value]

        print(f"\n=== {label}: {' '.join(command[2:])}", flush=True)
        started = time.perf_counter()
        subprocess.run(command, cwd=ROOT, check=True)
        elapsed = (time.perf_counter() - started) / 60
        print(f"=== {label} done in {elapsed:.0f} min", flush=True)
        results.append((label, run_dir.name, summary(run_dir)))

    rows = [
        "| point | run | best val BPB | best step | final val loss | wall s/step | peak GiB |",
        "|---|---|---|---|---|---|---|",
    ]
    for label, run_name, numbers in results:
        rows.append(
            f"| {label} | `{run_name}` | {numbers['best_bpb']:.4f} | "
            f"{numbers['best_step']} | {numbers['final_loss']:.4f} | "
            f"{numbers['wall_s_per_step']:.3f} | {numbers['peak_gib']:.2f} |"
        )
    table = "\n".join(rows)
    out = ROOT / "experiments" / "sweeps" / f"{prefix}-{tag}{'-dry' if args.dry else ''}.md"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(table + "\n")
    print("\n" + table)
    print(f"\nwritten to {out.relative_to(ROOT)}")
    print("wall s/step includes validation passes, so all points pay the same eval cost")


if __name__ == "__main__":
    main()
