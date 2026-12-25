#!/usr/bin/env python3
"""Fully automatic round-1 pipeline (rules: round1_training_rules.md).

  stage 0  pin      : fix the 72 synthetic tokens + 72 normal tokens (random.Random(0).sample over
                      sorted(632 whitelist - 72 synthetic bases)); refuse to run if a pinned list differs
  stage 1  logreplay: 16-frame zero-drift log-replay for every normal scene not yet cached (per token, retried)
  stage 2  build    : dry-run gate, then materialize dataset_round1_72syn_72norm
  stage 3  train    : outputs/experiments/run_round1_train.py (train + 288 eval)

Idempotent: finished work is skipped, so the same command resumes after any interruption.
Run from the repo root (daemonized):
    python3 scripts/run_round1_pipeline.py [--imitation] [--no-lwf] [--stages pin,logreplay,build,train]
"""
from __future__ import annotations

import argparse
import json
import random
import subprocess
import sys
import time
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
EXP = REPO / "outputs/experiments"
CFG = REPO / "configs/round1"
SYN_FILE, NORM_FILE = CFG / "syn72_tokens.txt", CFG / "normal72_seed0.txt"
WHITELIST = REPO / "configs/train_base_tokens_632.txt"
CACHE = EXP / "restore632_20261212/original_train_h4_f12_logreplay"
DATASET = EXP / "dataset_round1_72syn_72norm"
WORK = EXP / "round1_pipeline"
SIM_PY = REPO / "environments/simengine/bin/python"
ALG_PY = REPO / "environments/algengine/bin/python"
EDIT_PY = REPO / "environments/scene_editing/bin/python"
N_SYN = N_NORM = 72


def log(msg: str) -> None:
    line = f"[{time.strftime('%Y-%m-%d %H:%M:%S')}] {msg}"
    print(line, flush=True)
    WORK.mkdir(parents=True, exist_ok=True)
    with (WORK / "pipeline.log").open("a") as f:
        f.write(line + "\n")


def read_list(p: Path) -> list[str]:
    return [x.strip() for x in p.read_text().split() if x.strip()]


def run(cmd: list[str], logfile: Path | None = None) -> None:
    log("$ " + " ".join(cmd))
    if logfile is None:
        subprocess.run(cmd, cwd=str(REPO), check=True)
    else:
        with logfile.open("a") as f:
            subprocess.run(cmd, cwd=str(REPO), check=True, stdout=f, stderr=subprocess.STDOUT)


def stage_pin() -> list[str]:
    wl = read_list(WHITELIST)
    assert len(wl) == 632 and len(set(wl)) == 632, "whitelist must be 632 unique tokens"
    syn = read_list(SYN_FILE)
    assert len(syn) == N_SYN and len(set(syn)) == N_SYN, "syn72 list broken"
    assert all(t in set(wl) for t in syn), "synthetic base outside whitelist"
    pool = sorted(set(wl) - set(syn))
    assert len(pool) == 632 - N_SYN
    pick = random.Random(0).sample(pool, N_NORM)
    if NORM_FILE.is_file():
        assert read_list(NORM_FILE) == pick, f"{NORM_FILE} differs from the seed-0 rule; refusing to continue"
    else:
        NORM_FILE.write_text("".join(t + "\n" for t in pick))
    assert not (set(pick) & set(syn))
    log(f"pin OK: {N_SYN} syn + {len(pick)} normal (pool={len(pool)}, seed 0) -> {NORM_FILE}")
    return pick


def cached(tok: str) -> bool:
    d = CACHE / tok
    return (d / "source.json").is_file() and (d / "WE_output/openscene_format/meta_datas").is_dir()


def stage_logreplay(norm: list[str], retries: int = 2) -> None:
    todo = [t for t in norm if not cached(t)]
    log(f"logreplay: {len(norm) - len(todo)}/{len(norm)} already cached, {len(todo)} to generate")
    failed = []
    for i, t in enumerate(todo, 1):
        tf = WORK / f"tok_{t}.txt"
        tf.write_text(t + "\n")
        ok = False
        for attempt in range(1, retries + 2):
            t0 = time.time()
            try:
                log(f"[{i}/{len(todo)}] log-replay {t} (attempt {attempt})")
                run([str(SIM_PY), "scripts/prepare_original_train16.py", "--tokens-file", str(tf), "--generate"],
                    WORK / "logreplay.log")
                ok = cached(t)
            except subprocess.CalledProcessError as e:
                log(f"  failed rc={e.returncode}")
            if ok:
                log(f"  done in {(time.time() - t0) / 60:.1f} min")
                break
        tf.unlink(missing_ok=True)
        if not ok:
            failed.append(t)
    if failed:
        raise SystemExit(f"logreplay failed for {len(failed)} scenes (rule is pinned, not substituting): {failed}")
    assert all(cached(t) for t in norm)
    log("logreplay OK: all 72 normal scenes cached")


def stage_build() -> None:
    script = "outputs/experiments/build_round1_dataset.py"
    run([str(EDIT_PY), script], WORK / "build.log")  # dry-run gate (hard asserts)
    if (DATASET / "manifest.json").is_file():
        m = json.loads((DATASET / "manifest.json").read_text())
        if m.get("synthetic_scenes") == N_SYN and m.get("normal_scenes") == N_NORM:
            log("build: dataset already materialized, skipping")
            return
    run([str(EDIT_PY), script, "--generate"], WORK / "build.log")
    m = json.loads((DATASET / "manifest.json").read_text())
    assert m["training_samples"] == (N_SYN + N_NORM) * 13, m["training_samples"]
    log(f"build OK: {m['total_scenes']} scenes, {m['training_samples']} samples")


def stage_train(extra: list[str]) -> None:
    run([str(EDIT_PY), "outputs/experiments/run_round1_train.py", *extra], WORK / "train.log")
    log("train + eval finished")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--stages", default="pin,logreplay,build,train")
    ap.add_argument("--imitation", action="store_true")
    ap.add_argument("--no-lwf", action="store_true")
    ap.add_argument("--skip-eval", action="store_true")
    a = ap.parse_args()
    stages = a.stages.split(",")
    extra = (["--imitation"] if a.imitation else []) + (["--no-lwf"] if a.no_lwf else []) \
        + (["--skip-eval"] if a.skip_eval else [])
    log(f"pipeline START stages={stages} train_opts={extra}")
    norm = stage_pin()
    if "logreplay" in stages:
        stage_logreplay(norm)
    if "build" in stages:
        stage_build()
    if "train" in stages:
        stage_train(extra)
    log("pipeline COMPLETE")


if __name__ == "__main__":
    try:
        main()
    except SystemExit:
        raise
    except Exception as e:  # noqa: BLE001
        log(f"PIPELINE FAILED: {type(e).__name__}: {e}")
        raise
