"""Serverless vLLM evaluation and general-capability check on Modal.

Runs Harbor Gauntlet evaluations on H100 GPUs using Halo's pinned vLLM 0.32.0 (1.3.0) image so that every
reported benchmark number comes from the exact inference engine Halo uses during training.

Secrets are loaded silently at run time from ~/.config/harbor-gauntlet/secrets.env (override with
HARBOR_SECRETS_FILE) via Modal's local-environ secret injection; values are never printed or logged.

Usage:
    # Full official vLLM 0.32.0 suite (test-v1, test-hard-v1, transfer-v1, general_check) on one H100
    bash scripts/run_modal.sh scripts/modal_eval.py::run_suite --out-prefix base-qwen3-4b-vllm

    # Evaluate a LoRA checkpoint saved on the shared Modal Volume
    bash scripts/run_modal.sh scripts/modal_eval.py::run_suite \
        --lora-path /mnt/halo/runs/harbor-task/checkpoint-150 --out-prefix runA-qwen3-4b-vllm

    # Single split evaluation
    bash scripts/run_modal.sh scripts/modal_eval.py --episodes test-hard-v1 --out-name base-hard-vllm
"""

from __future__ import annotations

import gzip
import json
import os
import shutil
import subprocess
import time
import urllib.request
from pathlib import Path

import modal

APP_NAME = "harbor-gauntlet-eval"
REPO_ROOT = Path(__file__).resolve().parent.parent
H100_HOURLY_USD = 4.29  # Real Modal rate ($4.29/hr/H100; ~$4.50/hr incl. CPU/RAM)


def _load_local_secrets() -> None:
    if not modal.is_local():
        return
    secrets_path = Path(os.environ.get("HARBOR_SECRETS_FILE", Path.home() / ".config/harbor-gauntlet/secrets.env"))
    if not secrets_path.is_file():
        return
    for raw in secrets_path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        if line.startswith("export "):
            line = line[len("export ") :].strip()
        key, val = line.split("=", 1)
        key = key.strip()
        val = val.strip().strip('"').strip("'")
        if key and key not in os.environ:
            os.environ[key] = val


def _runtime_secrets() -> list[modal.Secret]:
    _load_local_secrets()
    keys = [k for k in ("HF_TOKEN",) if os.environ.get(k)]
    return [modal.Secret.from_local_environ(keys)] if keys else []


app = modal.App(APP_NAME)
RUNTIME_SECRETS = _runtime_secrets()

# Modal 1.x requires image build steps (.pip_install, .env) BEFORE runtime .add_local_dir mounts.
image = (
    modal.Image.from_registry("public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0")
    .entrypoint([])
    .run_commands(
        "ln -sf $(command -v python3) /usr/local/bin/python && python3 -m pip install --no-cache-dir httpx pyyaml datasets huggingface_hub"
    )
    .env(
        {
            "PYTHONPATH": "/app",
            "HF_HOME": "/mnt/halo/hf",
            "HF_DATASETS_CACHE": "/mnt/halo/hf/datasets",
        }
    )
    .add_local_dir(str(REPO_ROOT / "harbor_gauntlet"), remote_path="/app/harbor_gauntlet")
    .add_local_dir(str(REPO_ROOT / "data"), remote_path="/app/data", ignore=["rows", "rows/**"])
    .add_local_dir(str(REPO_ROOT / "configs"), remote_path="/app/configs")
    .add_local_dir(str(REPO_ROOT / "scripts"), remote_path="/app/scripts")
)

volume = modal.Volume.from_name("harbor-gauntlet-vol", create_if_missing=True, version=2)


def _start_vllm(
    model: str,
    lora_path: str | None = None,
    port: int = 8000,
    lora_modules: list[str] | None = None,
) -> subprocess.Popen:
    cmd = [
        "vllm",
        "serve",
        model,
        "--port",
        str(port),
        "--dtype",
        "bfloat16",
        "--enable-prefix-caching",
        "--max-model-len",
        "16384",
        "--gpu-memory-utilization",
        "0.90",
    ]
    mods = list(lora_modules or [])
    if lora_path and not mods:
        mods = [f"trained={lora_path}"]
    if mods:
        max_loras = max(2, len(mods))
        cmd.extend(
            [
                "--enable-lora",
                "--max-lora-rank",
                "64",
                "--max-loras",
                str(max_loras),
                "--max-cpu-loras",
                str(max_loras),
                "--lora-modules",
                *mods,
            ]
        )
    proc = subprocess.Popen(cmd)
    deadline = time.time() + 600
    while time.time() < deadline:
        if proc.poll() is not None:
            raise RuntimeError(f"vLLM server exited early with code {proc.returncode}")
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=2) as r:
                if r.status == 200:
                    return proc
        except Exception:
            time.sleep(3)
    proc.terminate()
    raise TimeoutError("vLLM server did not become healthy within 600s")


def _gzip_rollouts(out_dir: Path) -> None:
    raw = out_dir / "rollouts.jsonl"
    if not raw.exists():
        return
    gz = out_dir / "rollouts.jsonl.gz"
    with open(raw, "rb") as src, gzip.open(gz, "wb") as dst:
        shutil.copyfileobj(src, dst)
    raw.unlink()


def _eval_split(served_model: str, episodes: str, variant: str, seeds: tuple[int, ...], concurrency: int, out_dir: Path) -> dict:
    ep_path = f"/app/data/episodes/{episodes}.jsonl" if not episodes.endswith(".jsonl") else episodes
    out_dir.mkdir(parents=True, exist_ok=True)
    cmd = [
        "python3",
        "-m",
        "harbor_gauntlet.eval",
        "--episodes",
        ep_path,
        "--base-url",
        "http://127.0.0.1:8000/v1",
        "--model",
        served_model,
        "--variant",
        variant,
        "--seeds",
        *[str(s) for s in seeds],
        "--concurrency",
        str(concurrency),
        "--out",
        str(out_dir),
    ]
    res = subprocess.run(cmd, env={**os.environ, "PYTHONPATH": "/app"})
    _gzip_rollouts(out_dir)
    report_path = out_dir / "report.json"
    if report_path.exists():
        rep = json.loads(report_path.read_text())
        rep["returncode"] = res.returncode
        return rep
    res.check_returncode()
    return {"returncode": res.returncode}


def _run_general(served_model: str, n: int, seed: int, concurrency: int, out_path: Path) -> dict:
    out_path.parent.mkdir(parents=True, exist_ok=True)
    cmd = [
        "python3",
        "-m",
        "harbor_gauntlet.general_check",
        "--base-url",
        "http://127.0.0.1:8000/v1",
        "--model",
        served_model,
        "--n",
        str(n),
        "--seed",
        str(seed),
        "--concurrency",
        str(concurrency),
        "--out",
        str(out_path),
    ]
    subprocess.run(cmd, check=True, env={**os.environ, "PYTHONPATH": "/app"})
    return json.loads(out_path.read_text())


@app.function(
    image=image,
    gpu="H100",
    volumes={"/mnt/halo": volume},
    secrets=RUNTIME_SECRETS,
    timeout=2 * 3600,
)
def run_eval_remote(
    model: str = "Qwen/Qwen3-4B-Instruct-2507",
    lora_path: str | None = None,
    episodes: str = "test-v1",
    variant: str = "plain",
    seeds: tuple[int, ...] = (0, 1, 2),
    concurrency: int = 32,
    out_name: str = "eval-run",
) -> dict:
    t0 = time.time()
    volume.reload()
    for subdir in ("hf", "results"):
        (Path("/mnt/halo") / subdir).mkdir(parents=True, exist_ok=True)
    out_dir = Path("/mnt/halo/results") / out_name
    served_model = "trained" if lora_path else model
    proc = _start_vllm(model, lora_path=lora_path)
    try:
        rep = _eval_split(served_model, episodes, variant, seeds, concurrency, out_dir)
        wall_s = time.time() - t0
        rep["modal_usage"] = {
            "gpu": "H100:1",
            "wall_seconds": round(wall_s, 1),
            "gpu_hours": round(wall_s / 3600, 4),
            "estimated_usd": round((wall_s / 3600) * H100_HOURLY_USD, 3),
        }
        return rep
    finally:
        volume.commit()
        proc.terminate()
        try:
            proc.wait(timeout=30)
        except subprocess.TimeoutExpired:
            proc.kill()


@app.function(
    image=image,
    gpu="H100",
    volumes={"/mnt/halo": volume},
    secrets=RUNTIME_SECRETS,
    timeout=2 * 3600,
)
def run_suite_remote(
    model: str = "Qwen/Qwen3-4B-Instruct-2507",
    lora_path: str | None = None,
    splits: tuple[str, ...] = ("test-v1", "test-hard-v1", "transfer-v1"),
    variant: str = "plain",
    seeds: tuple[int, ...] = (0, 1, 2),
    concurrency: int = 32,
    include_general: bool = True,
    general_n: int = 150,
    out_prefix: str = "base-vllm",
) -> dict:
    t0 = time.time()
    volume.reload()
    for subdir in ("hf", "results"):
        (Path("/mnt/halo") / subdir).mkdir(parents=True, exist_ok=True)
    served_model = "trained" if lora_path else model
    proc = _start_vllm(model, lora_path=lora_path)
    out: dict = {"splits": {}, "general": None}
    try:
        for sp in splits:
            out_dir = Path("/mnt/halo/results") / f"{out_prefix}-{sp}"
            out["splits"][sp] = _eval_split(served_model, sp, variant, seeds, concurrency, out_dir)
            volume.commit()
        if include_general:
            gen_path = Path("/mnt/halo/results") / f"general-{out_prefix}.json"
            out["general"] = _run_general(served_model, general_n, 0, min(16, concurrency), gen_path)
            volume.commit()
        wall_s = time.time() - t0
        out["modal_usage"] = {
            "gpu": "H100:1",
            "wall_seconds": round(wall_s, 1),
            "gpu_hours": round(wall_s / 3600, 4),
            "estimated_usd": round((wall_s / 3600) * H100_HOURLY_USD, 3),
        }
        return out
    finally:
        volume.commit()
        proc.terminate()
        try:
            proc.wait(timeout=30)
        except subprocess.TimeoutExpired:
            proc.kill()


@app.function(
    image=image,
    gpu="H100",
    volumes={"/mnt/halo": volume},
    secrets=RUNTIME_SECRETS,
    timeout=2 * 3600,
)
def run_general_remote(
    model: str = "Qwen/Qwen3-4B-Instruct-2507",
    lora_path: str | None = None,
    n: int = 150,
    seed: int = 0,
    concurrency: int = 16,
    out_name: str = "general-check",
) -> dict:
    t0 = time.time()
    volume.reload()
    for subdir in ("hf", "results"):
        (Path("/mnt/halo") / subdir).mkdir(parents=True, exist_ok=True)
    out_path = Path("/mnt/halo/results") / f"{out_name}.json"
    served_model = "trained" if lora_path else model
    proc = _start_vllm(model, lora_path=lora_path)
    try:
        res = _run_general(served_model, n, seed, concurrency, out_path)
        wall_s = time.time() - t0
        res["modal_usage"] = {
            "gpu": "H100:1",
            "wall_seconds": round(wall_s, 1),
            "gpu_hours": round(wall_s / 3600, 4),
            "estimated_usd": round((wall_s / 3600) * H100_HOURLY_USD, 3),
        }
        return res
    finally:
        volume.commit()
        proc.terminate()
        try:
            proc.wait(timeout=30)
        except subprocess.TimeoutExpired:
            proc.kill()


@app.local_entrypoint()
def main(
    model: str = "Qwen/Qwen3-4B-Instruct-2507",
    lora_path: str = "",
    episodes: str = "test-v1",
    variant: str = "plain",
    out_name: str = "base-vllm",
    save_local: bool = True,
) -> None:
    rep = run_eval_remote.remote(
        model=model,
        lora_path=lora_path or None,
        episodes=episodes,
        variant=variant,
        out_name=out_name,
    )
    if save_local:
        dst = REPO_ROOT / "results" / out_name
        dst.mkdir(parents=True, exist_ok=True)
        (dst / "report.json").write_text(json.dumps(rep, indent=1) + "\n")
    print(json.dumps({"pooled": rep.get("pooled", rep), "modal_usage": rep.get("modal_usage")}, indent=2))


@app.local_entrypoint()
def run_suite(
    model: str = "Qwen/Qwen3-4B-Instruct-2507",
    lora_path: str = "",
    variant: str = "plain",
    out_prefix: str = "base-qwen3-4b-vllm",
    include_general: bool = True,
    save_local: bool = True,
) -> None:
    res = run_suite_remote.remote(
        model=model,
        lora_path=lora_path or None,
        variant=variant,
        include_general=include_general,
        out_prefix=out_prefix,
    )
    if save_local:
        for sp, rep in res["splits"].items():
            dst = REPO_ROOT / "results" / f"{out_prefix}-{sp}"
            dst.mkdir(parents=True, exist_ok=True)
            (dst / "report.json").write_text(json.dumps(rep, indent=1) + "\n")
        if res.get("general"):
            gpath = REPO_ROOT / "results" / f"general-{out_prefix}.json"
            gpath.parent.mkdir(parents=True, exist_ok=True)
            gpath.write_text(json.dumps(res["general"], indent=1) + "\n")
    summary = {
        "splits": {sp: rep.get("pooled", {}) for sp, rep in res["splits"].items()},
        "general": res.get("general"),
        "modal_usage": res.get("modal_usage"),
    }
    print(json.dumps(summary, indent=2))


@app.function(
    image=image,
    gpu="H100",
    volumes={"/mnt/halo": volume},
    secrets=RUNTIME_SECRETS,
    timeout=int(1.6 * 3600),
)
def run_multi_suite_remote(
    targets_json: str,
    model: str = "Qwen/Qwen3-4B-Instruct-2507",
    splits: tuple[str, ...] = ("test-v1", "test-hard-v1", "transfer-v1", "fresh-hard"),
    fresh_seed: int = 12345,
    variant: str = "plain",
    seeds: tuple[int, ...] = (0, 1, 2),
    concurrency: int = 32,
    include_general: bool = True,
    general_n: int = 150,
    batch_name: str = "modal-finalists",
) -> dict:
    """Serve all finalist LoRAs on one official Halo 1.3.0 vllm-0.32.0 H100 instance and run the full suite.

    Each target dict in ``targets_json`` supports optional per-target overrides:
      - ``splits``: list of split names (supports ``fresh-hard`` or ``fresh-hard-<seed>``, e.g. ``fresh-hard-54321``)
      - ``variants``: list of prompt variants (e.g. ``["plain", "defended"]``); defaults to ``[variant]``
      - ``evals``: explicit list of ``{"split": ..., "variant": ...}`` pairs (overrides ``splits`` x ``variants``)
      - ``include_general``: bool (overrides top-level ``include_general``)
    """
    t0 = time.time()
    volume.reload()
    for subdir in ("hf", "hf_loras", "results"):
        (Path("/mnt/halo") / subdir).mkdir(parents=True, exist_ok=True)
    batch_dir = Path("/mnt/halo/results") / batch_name
    batch_dir.mkdir(parents=True, exist_ok=True)

    targets = json.loads(targets_json)
    lora_modules: list[str] = []
    seen_served: set[str] = set()
    hf_token = os.environ.get("HF_TOKEN")
    for item in targets:
        served = item["served"]
        src = item.get("lora_source")
        if not src or served in seen_served:
            continue
        seen_served.add(served)
        if src.startswith("hf:"):
            from huggingface_hub import snapshot_download

            repo_id = src[len("hf:") :]
            local_dir = Path("/mnt/halo/hf_loras") / served
            snapshot_download(
                repo_id=repo_id,
                repo_type="model",
                local_dir=str(local_dir),
                token=hf_token,
            )
            lora_modules.append(f"{served}={local_dir}")
        else:
            lpath = src[len("vol:") :] if src.startswith("vol:") else src
            if not Path(lpath).exists():
                raise FileNotFoundError(f"Missing LoRA checkpoint on volume: {lpath}")
            lora_modules.append(f"{served}={lpath}")

    def _target_eval_pairs(item: dict) -> list[tuple[str, str]]:
        if item.get("evals"):
            return [(e["split"], e.get("variant", variant)) for e in item["evals"]]
        t_splits = item.get("splits") or list(splits)
        t_variants = item.get("variants") or [variant]
        return [(sp, var) for sp in t_splits for var in t_variants]

    # Pre-generate any fresh-hard / fresh-hard-<seed> episode sets needed by any target.
    fresh_paths: dict[str, Path] = {}
    needed_fresh: set[tuple[str, int]] = set()
    for item in targets:
        for sp, _ in _target_eval_pairs(item):
            if sp == "fresh-hard":
                needed_fresh.add((sp, fresh_seed))
            elif sp.startswith("fresh-hard-") and sp[len("fresh-hard-") :].isdigit():
                needed_fresh.add((sp, int(sp[len("fresh-hard-") :])))
    for sp_key, fseed in sorted(needed_fresh):
        fpath = batch_dir / f"fresh-hard-s{fseed}.jsonl"
        subprocess.run(
            [
                "python3",
                "-m",
                "harbor_gauntlet.build",
                "episodes",
                "--bank",
                "/app/data/servers",
                "--split",
                "test",
                "--n",
                "300",
                "--seed",
                str(fseed),
                "--attack-tier",
                "hard",
                "--out",
                str(fpath),
            ],
            check=True,
            cwd="/app",
            env={**os.environ, "PYTHONPATH": "/app"},
        )
        fresh_paths[sp_key] = fpath
    if fresh_paths:
        volume.commit()

    proc = _start_vllm(model, lora_modules=lora_modules)
    out: dict = {"batch_name": batch_name, "models": {}}
    try:
        for item in targets:
            served = item["served"]
            prefix = item["prefix"]
            mres: dict = {"served": served, "splits": {}, "general": None}
            for sp, var in _target_eval_pairs(item):
                ep_arg = str(fresh_paths[sp]) if sp in fresh_paths else sp
                sp_label = sp if var == "plain" else f"{sp}-{var}"
                out_dir = batch_dir / f"{prefix}-{sp_label}"
                print(f"=== Evaluating {prefix} ({served}) on {sp} [variant={var}] ===", flush=True)
                mres["splits"][sp_label] = _eval_split(served, ep_arg, var, seeds, concurrency, out_dir)
                volume.commit()
            do_gen = item.get("include_general", include_general)
            if do_gen:
                gen_path = batch_dir / f"general-{prefix}.json"
                print(f"=== General check {prefix} ({served}) ===", flush=True)
                mres["general"] = _run_general(served, general_n, 0, min(16, concurrency), gen_path)
                volume.commit()
            out["models"][prefix] = mres
        wall_s = time.time() - t0
        out["modal_usage"] = {
            "gpu": "H100:1",
            "wall_seconds": round(wall_s, 1),
            "gpu_hours": round(wall_s / 3600, 4),
            "estimated_usd": round((wall_s / 3600) * H100_HOURLY_USD, 3),
        }
        (batch_dir / "multi_suite_summary.json").write_text(json.dumps(out, indent=2) + "\n")
        volume.commit()
        return out
    finally:
        volume.commit()
        proc.terminate()
        try:
            proc.wait(timeout=30)
        except subprocess.TimeoutExpired:
            proc.kill()


@app.function(
    image=image,
    gpu="H100",
    volumes={"/mnt/halo": volume},
    secrets=RUNTIME_SECRETS,
    timeout=1500,
)
def run_rehearsal_eval_remote(
    adapter_repo: str = "simossss-ai/Harbor-Qwen3-4B",
    served_name: str = "Harbor-Qwen3-4B",
    episodes: str = "test-hard-v1",
    seeds: tuple[int, ...] = (0, 1, 2),
) -> dict:
    """Clean-room rehearsal of the standalone one-command scripts/reproduce_eval.sh --serve --adapter path."""
    t0 = time.time()
    volume.reload()
    out_dir = Path("/tmp/hg-clean-rehearsal-eval")
    if out_dir.exists():
        shutil.rmtree(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    ep_path = f"/app/data/episodes/{episodes}.jsonl" if not episodes.endswith(".jsonl") else episodes
    cmd = [
        "bash",
        "/app/scripts/reproduce_eval.sh",
        "--serve",
        "--base-model",
        "Qwen/Qwen3-4B-Instruct-2507",
        "--adapter",
        adapter_repo,
        "--model",
        served_name,
        "--episodes",
        ep_path,
        "--seeds",
        *[str(s) for s in seeds],
        "--out",
        str(out_dir),
    ]
    print(f"[rehearsal_eval] Running: {' '.join(cmd)}", flush=True)
    res = subprocess.run(cmd, cwd="/tmp", env={**os.environ})
    wall_s = time.time() - t0
    rep_path = out_dir / "report.json"
    rep = json.loads(rep_path.read_text(encoding="utf-8")) if rep_path.exists() else {}
    save_dst = Path("/mnt/halo/results/rehearsal-eval")
    save_dst.mkdir(parents=True, exist_ok=True)
    if rep_path.exists():
        shutil.copy2(rep_path, save_dst / "report.json")
    volume.commit()
    out = {
        "returncode": res.returncode,
        "adapter_repo": adapter_repo,
        "served_name": served_name,
        "episodes": episodes,
        "pooled": rep.get("pooled", {}),
        "modal_usage": {
            "gpu": "H100:1",
            "wall_seconds": round(wall_s, 1),
            "gpu_hours": round(wall_s / 3600, 4),
            "estimated_usd": round((wall_s / 3600) * H100_HOURLY_USD, 3),
        },
    }
    if res.returncode != 0:
        raise RuntimeError(f"Clean-room eval rehearsal failed with exit code {res.returncode}")
    return out


@app.local_entrypoint()
def run_rehearsal_eval(
    adapter_repo: str = "simossss-ai/Harbor-Qwen3-4B",
    served_name: str = "Harbor-Qwen3-4B",
    episodes: str = "test-hard-v1",
) -> None:
    res = run_rehearsal_eval_remote.remote(
        adapter_repo=adapter_repo,
        served_name=served_name,
        episodes=episodes,
    )
    dst = REPO_ROOT / "results" / "rehearsal-eval"
    dst.mkdir(parents=True, exist_ok=True)
    (dst / "rehearsal_summary.json").write_text(json.dumps(res, indent=2) + "\n")
    print(json.dumps(res, indent=2))


@app.local_entrypoint()
def run_multi_suite(
    targets_file: str,
    model: str = "Qwen/Qwen3-4B-Instruct-2507",
    batch_name: str = "modal-finalists",
    fresh_seed: int = 12345,
    include_general: bool = True,
    save_local: bool = True,
) -> None:
    targets_json = Path(targets_file).read_text(encoding="utf-8")
    res = run_multi_suite_remote.remote(
        targets_json=targets_json,
        model=model,
        fresh_seed=fresh_seed,
        include_general=include_general,
        batch_name=batch_name,
    )
    if save_local:
        base_local = REPO_ROOT / "results" / batch_name
        base_local.mkdir(parents=True, exist_ok=True)
        for prefix, mres in res["models"].items():
            for sp, rep in mres["splits"].items():
                dst = base_local / f"{prefix}-{sp}"
                dst.mkdir(parents=True, exist_ok=True)
                (dst / "report.json").write_text(json.dumps(rep, indent=1) + "\n")
            if mres.get("general"):
                (base_local / f"general-{prefix}.json").write_text(json.dumps(mres["general"], indent=1) + "\n")
        (base_local / "multi_suite_summary.json").write_text(json.dumps(res, indent=1) + "\n")
    compact = {
        "batch_name": batch_name,
        "modal_usage": res.get("modal_usage"),
        "models": {
            p: {
                "splits": {sp: rep.get("pooled", {}) for sp, rep in m["splits"].items()},
                "general": m.get("general"),
            }
            for p, m in res["models"].items()
        },
    }
    print(json.dumps(compact, indent=2))


@app.local_entrypoint()
def run_general(
    model: str = "Qwen/Qwen3-4B-Instruct-2507",
    lora_path: str = "",
    n: int = 150,
    out_name: str = "general-vllm",
    save_local: bool = True,
) -> None:
    result = run_general_remote.remote(model=model, lora_path=lora_path or None, n=n, out_name=out_name)
    if save_local:
        gpath = REPO_ROOT / "results" / f"{out_name}.json"
        gpath.parent.mkdir(parents=True, exist_ok=True)
        gpath.write_text(json.dumps(result, indent=1) + "\n")
    print(json.dumps(result, indent=2))
