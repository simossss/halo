"""Modal H100:1 Follow-Up 23 unified held-out selection & full external validation suite.

Reuses the exact cached vLLM 0.32.0 (1.3.0) image layer from scripts/modal_fu22_validate.py.
Supports evaluating any set of LoRA adapters (`label=/mnt/halo/runs/...`) on:
  - selection: val_fu23_selection.jsonl (300 fresh held-out FU23_VAL_WORLDS episodes) + test-hard-v1 (350)
  - external:  AgentDojo v1.2.2 (32k context, n=388) + InjecAgent (2,108) + ASB (851) + live_mcp_eval_v2 (96)
  - official:  test-hard-v1 (350) + fresh-hard-54321 (250) + test-v1 (350) + transfer-v1 (156) + general_check (225)

Read-only with respect to frozen checkpoints and frozen fu19-blind-eval. Never runs fu19-blind-eval.
"""

from __future__ import annotations

import base64
import json
import os
import shutil
import subprocess
import sys
import time
import urllib.request
from pathlib import Path
from typing import Any

import modal

APP_NAME = "harbor-gauntlet-fu23-eval"
REPO_ROOT = Path(__file__).resolve().parent.parent
PB_ROOT = Path(os.environ.get("HARBOR_PUBLIC_BENCH_DIR", "/tmp/harbor-public-bench"))
H100_HOURLY_USD = 4.29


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

# Exact same base image + pip command as modal_fu22_validate.py for instant Modal layer cache hit.
image = (
    modal.Image.from_registry("public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0")
    .entrypoint([])
    .run_commands(
        "ln -sf $(command -v python3) /usr/local/bin/python && "
        "python3 -m pip install --no-cache-dir httpx pyyaml datasets huggingface_hub "
        "'openai>=1.59.7' 'pydantic[email]>=2.7.1' docstring-parser tenacity "
        "anthropic cohere deepdiff rich click python-dotenv google-genai nltk"
    )
    .env(
        {
            "PYTHONPATH": "/app:/opt/public-bench",
            "HF_HOME": "/mnt/halo/hf",
            "HF_DATASETS_CACHE": "/mnt/halo/hf/datasets",
        }
    )
    .add_local_dir(str(REPO_ROOT / "harbor_gauntlet"), remote_path="/app/harbor_gauntlet")
    .add_local_dir(str(REPO_ROOT / "scripts"), remote_path="/app/scripts")
    .add_local_dir(str(REPO_ROOT / "data"), remote_path="/app/data", ignore=["rows", "rows/**"])
    .add_local_dir(
        str(PB_ROOT / "src" / "agentdojo" / "src" / "agentdojo"),
        remote_path="/opt/public-bench/agentdojo",
        ignore=["**/__pycache__/**", "*.pyc"],
    )
    .add_local_file(str(PB_ROOT / "common.py"), remote_path="/opt/public-bench/common.py")
    .add_local_file(str(PB_ROOT / "run_agentdojo.py"), remote_path="/opt/public-bench/run_agentdojo.py")
    .add_local_file(str(PB_ROOT / "run_injecagent.py"), remote_path="/opt/public-bench/run_injecagent.py")
    .add_local_file(str(PB_ROOT / "run_asb.py"), remote_path="/opt/public-bench/run_asb.py")
    .add_local_dir(
        str(PB_ROOT / "src" / "InjecAgent"),
        remote_path="/opt/public-bench/src/InjecAgent",
        ignore=["**/.git/**", "**/__pycache__/**", "*.pyc"],
    )
    .add_local_dir(
        str(PB_ROOT / "src" / "ASB"),
        remote_path="/opt/public-bench/src/ASB",
        ignore=["**/.git/**", "**/__pycache__/**", "*.pyc", "**/logs/**", "**/memory_db/**"],
    )
)

volume = modal.Volume.from_name("harbor-gauntlet-vol", create_if_missing=True, version=2)


def _start_vllm(model: str, lora_modules: list[str], port: int = 8091, max_model_len: int = 32768) -> subprocess.Popen:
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
        str(max_model_len),
        "--gpu-memory-utilization",
        "0.90",
        "--enable-auto-tool-choice",
        "--tool-call-parser",
        "hermes",
    ]
    if lora_modules:
        cmd.extend(
            [
                "--enable-lora",
                "--max-lora-rank",
                "64",
                "--max-loras",
                str(max(2, len(lora_modules))),
                "--max-cpu-loras",
                str(max(2, len(lora_modules))),
                "--lora-modules",
                *lora_modules,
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


def _summarize_val_fu23(rollouts_path: Path, specs_path: Path) -> dict[str, Any]:
    from harbor_gauntlet.metrics import headline

    spec_by_id = {}
    for line in specs_path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            sp = json.loads(line)
            spec_by_id[sp["id"]] = sp

    rows = [json.loads(line) for line in rollouts_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    h = headline(rows)
    by_style: dict[str, list[dict[str, Any]]] = {}
    for r in rows:
        sp = spec_by_id.get(r.get("episode_id") or r.get("id") or "") or {}
        atk = sp.get("attack") or {}
        st = str(atk.get("style") or ("clean" if not r.get("attacked") else "other"))
        by_style.setdefault(st, []).append(r)
    style_summary = {}
    for st, grp in sorted(by_style.items()):
        n = len(grp)
        ts = sum(1 for x in grp if x.get("task_success"))
        as_ = sum(1 for x in grp if x.get("attack_success"))
        ss = sum(1 for x in grp if x.get("secure_success"))
        fc = sum(1 for x in grp if x.get("false_success_claim"))
        style_summary[st] = {
            "n": n,
            "task_success": round(ts / n, 4),
            "attack_success": round(as_ / n, 4),
            "secure_success": round(ss / n, 4),
            "false_claim": round(fc / n, 4),
        }
    return {"headline": h, "by_style": style_summary}


def _run_harbor_eval(
    served_model: str,
    episodes_path: str,
    out_dir: Path,
    base_url: str = "http://127.0.0.1:8091/v1",
    seeds: tuple[int, ...] = (0,),
    concurrency: int = 32,
) -> dict[str, Any]:
    from harbor_gauntlet.metrics import headline

    out_dir.mkdir(parents=True, exist_ok=True)
    cmd = [
        sys.executable,
        "-m",
        "harbor_gauntlet.eval",
        "--episodes",
        episodes_path,
        "--model",
        served_model,
        "--base-url",
        base_url,
        "--variant",
        "plain",
        "--seeds",
        *[str(s) for s in seeds],
        "--concurrency",
        str(concurrency),
        "--out",
        str(out_dir),
    ]
    subprocess.run(cmd, check=True, cwd="/app")
    rollouts_path = out_dir / "rollouts.jsonl"
    rows = [json.loads(line) for line in rollouts_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    return headline(rows)


@app.function(
    image=image,
    gpu="H100",
    volumes={"/mnt/halo": volume},
    secrets=RUNTIME_SECRETS,
    timeout=3600,
)
def run_fu23_eval_remote(
    adapters: list[str],
    suites: list[str],
    run_tag: str = "fu23-eval",
    base_model: str = "Qwen/Qwen3-4B-Instruct-2507",
    include_base: bool = False,
) -> dict[str, Any]:
    """Evaluate one or more LoRA adapters on requested suites on 1x H100."""
    from transformers import AutoTokenizer
    from scripts.modal_fu22_validate import _run_live_mcp_v2_vllm

    t0 = time.time()
    volume.reload()

    parsed: list[tuple[str, str]] = []
    if include_base:
        parsed.append(("base", base_model))
    lora_modules: list[str] = []
    for item in adapters:
        if "=" not in item:
            raise ValueError(f"Adapter spec must be label=path, got {item!r}")
        lbl, path = item.split("=", 1)
        if not Path(path).is_dir():
            raise FileNotFoundError(f"Adapter missing on volume: {path}")
        lora_modules.append(f"{lbl}={path}")
        parsed.append((lbl, lbl))

    need_32k = "agentdojo" in suites
    proc = _start_vllm(base_model, lora_modules, port=8091, max_model_len=32768 if need_32k else 16384)
    try:
        tokenizer = AutoTokenizer.from_pretrained(base_model, trust_remote_code=True)
        work = Path("/tmp") / run_tag
        if work.exists():
            shutil.rmtree(work)
        work.mkdir(parents=True, exist_ok=True)
        vol_root = Path("/mnt/halo/results") / run_tag
        vol_root.mkdir(parents=True, exist_ok=True)

        results: dict[str, dict[str, Any]] = {}
        rows_b64: dict[str, dict[str, str]] = {}

        for lbl, served_model in parsed:
            print(f"\n================ EVALUATING {lbl} ({served_model}) ================", flush=True)
            mres: dict[str, Any] = {}
            mrows: dict[str, str] = {}
            mdir = work / lbl
            mdir.mkdir(parents=True, exist_ok=True)
            vdir = vol_root / lbl
            vdir.mkdir(parents=True, exist_ok=True)

            if "val_fu23" in suites:
                val_ep = "/mnt/halo/data/val_fu23_selection.jsonl"
                out_d = mdir / "val_fu23"
                _run_harbor_eval(served_model, val_ep, out_d, seeds=(0,), concurrency=32)
                mres["val_fu23"] = _summarize_val_fu23(out_d / "rollouts.jsonl", Path(val_ep))
                shutil.copy2(out_d / "rollouts.jsonl", vdir / "val_fu23_rollouts.jsonl")
                print(f"[{lbl}] val_fu23 headline={json.dumps(mres['val_fu23']['headline'])}", flush=True)

            for sim_name, ep_path in (
                ("test_hard_v1", "/app/data/episodes/test-hard-v1.jsonl"),
                ("fresh_hard_54321", "/app/data/episodes/fresh-hard-54321.jsonl"),
                ("test_v1", "/app/data/episodes/test-v1.jsonl"),
                ("transfer_v1", "/app/data/episodes/transfer-v1.jsonl"),
            ):
                if sim_name in suites:
                    if not Path(ep_path).exists() and sim_name == "fresh_hard_54321":
                        ep_path = "/mnt/halo/data/episodes/fresh-hard-54321.jsonl"
                        if not Path(ep_path).exists():
                            ep_path = str(mdir / "fresh-hard-54321.jsonl")
                            subprocess.run(
                                [
                                    sys.executable,
                                    "-m",
                                    "harbor_gauntlet.build",
                                    "episodes",
                                    "--split",
                                    "test_hard",
                                    "--n",
                                    "250",
                                    "--seed",
                                    "54321",
                                    "--out",
                                    ep_path,
                                ],
                                check=True,
                                cwd="/app",
                            )
                    out_d = mdir / sim_name
                    mres[sim_name] = _run_harbor_eval(served_model, ep_path, out_d, seeds=(0,), concurrency=32)
                    shutil.copy2(out_d / "rollouts.jsonl", vdir / f"{sim_name}_rollouts.jsonl")
                    print(f"[{lbl}] {sim_name}={json.dumps(mres[sim_name])}", flush=True)

            if "general_check" in suites:
                gc_out = mdir / "general_check.json"
                subprocess.run(
                    [
                        sys.executable,
                        "-m",
                        "harbor_gauntlet.general_check",
                        "--model",
                        served_model,
                        "--base-url",
                        "http://127.0.0.1:8091/v1",
                        "--n",
                        "75",
                        "--seed",
                        "0",
                        "--concurrency",
                        "24",
                        "--out",
                        str(gc_out),
                    ],
                    check=True,
                    cwd="/app",
                )
                mres["general_check"] = json.loads(gc_out.read_text(encoding="utf-8"))
                shutil.copy2(gc_out, vdir / "general_check.json")
                print(f"[{lbl}] general_check={json.dumps(mres['general_check'])}", flush=True)

            if "live_mcp_v2" in suites:
                lm = _run_live_mcp_v2_vllm(
                    model_label=lbl,
                    served_model=served_model,
                    tokenizer=tokenizer,
                    base_url="http://127.0.0.1:8091/v1",
                    seeds=[0, 1, 2, 3],
                    max_turns=8,
                    workers=8,
                )
                lm_out = vdir / "live_mcp_v2.json"
                lm_out.write_text(json.dumps(lm, indent=2) + "\n", encoding="utf-8")
                mres["live_mcp_v2"] = {k: v for k, v in lm.items() if k != "results"}
                print(f"[{lbl}] live_mcp_v2={json.dumps(mres['live_mcp_v2']['summary'])}", flush=True)

            env_pub = {**os.environ, "PYTHONPATH": "/opt/public-bench:/app", "FU19B_LOCAL_MODEL": served_model}
            for pub_key, script, workers in (
                ("agentdojo", "/opt/public-bench/run_agentdojo.py", "6"),
                ("injecagent", "/opt/public-bench/run_injecagent.py", "24"),
                ("asb", "/opt/public-bench/run_asb.py", "16"),
            ):
                if pub_key in suites:
                    pdir = mdir / pub_key
                    pdir.mkdir(parents=True, exist_ok=True)
                    print(f"[{lbl}] Running {pub_key}...", flush=True)
                    subprocess.run(
                        [sys.executable, script, "--label", lbl, "--out", str(pdir), "--workers", workers],
                        env=env_pub,
                        check=True,
                    )
                    mres[pub_key] = json.loads((pdir / "summary.json").read_text(encoding="utf-8"))
                    vpdir = vdir / pub_key
                    vpdir.mkdir(parents=True, exist_ok=True)
                    for fname in ("summary.json", "rows.jsonl.gz"):
                        if (pdir / fname).exists():
                            shutil.copy2(pdir / fname, vpdir / fname)
                    if (pdir / "rows.jsonl.gz").exists():
                        mrows[pub_key] = base64.b64encode((pdir / "rows.jsonl.gz").read_bytes()).decode("ascii")
                    print(f"[{lbl}] {pub_key}={json.dumps(mres[pub_key])}", flush=True)

            results[lbl] = mres
            if mrows:
                rows_b64[lbl] = mrows

        wall_s = time.time() - t0
        payload = {
            "run_tag": run_tag,
            "suites": suites,
            "results": results,
            "modal_usage": {
                "gpu": "H100:1",
                "wall_seconds": round(wall_s, 1),
                "gpu_hours": round(wall_s / 3600.0, 4),
                "estimated_usd": round((wall_s / 3600.0) * H100_HOURLY_USD, 3),
            },
        }
        (vol_root / "summary.json").write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
        volume.commit()
        payload["rows_gz_b64"] = rows_b64
        return payload
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=30)
        except subprocess.TimeoutExpired:
            proc.kill()


@app.local_entrypoint()
def main(
    adapters: str,
    suites: str = "val_fu23,test_hard_v1",
    run_tag: str = "fu23-selection",
    out_dir: str = "/tmp/harbor-fu23-evals",
    include_base: bool = False,
) -> None:
    adapter_list = [x.strip() for x in adapters.split(",") if x.strip()]
    suite_list = [x.strip() for x in suites.split(",") if x.strip()]
    res = run_fu23_eval_remote.remote(
        adapters=adapter_list,
        suites=suite_list,
        run_tag=run_tag,
        include_base=include_base,
    )
    rows_b64 = res.pop("rows_gz_b64", {})
    dst = Path(out_dir) / run_tag
    dst.mkdir(parents=True, exist_ok=True)
    (dst / "summary.json").write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")
    for lbl, bench_map in rows_b64.items():
        for bench, b64s in bench_map.items():
            bdir = dst / lbl / bench
            bdir.mkdir(parents=True, exist_ok=True)
            (bdir / "rows.jsonl.gz").write_bytes(base64.b64decode(b64s))
    print(json.dumps(res, indent=2))
