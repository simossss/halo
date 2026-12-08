"""Modal H100:1 Follow-Up 22 flagship validation: 8-server live_mcp_eval_v2 + clean AgentDojo v1.2.2.

Runs both validation suites on one H100 using Halo's pinned vLLM 0.32.0 (1.3.0) image serving:
  - Base: Qwen/Qwen3-4B-Instruct-2507
  - Run E-60: /mnt/halo/runs/runE-realstyle-s2027/checkpoint-60
  - Flagship: /mnt/halo/runs/runF-fu21-a2-soup-15p-85c40

Read-only with respect to all frozen eval suites and checkpoints. Writes new outputs into
HARBOR_FU22_DIR (default /tmp/harbor-fu22) and results/eval-fu22-validation/.
"""

from __future__ import annotations

import json
import math
import os
import shutil
import subprocess
import sys
import tempfile
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

import modal

APP_NAME = "harbor-gauntlet-fu22-validate"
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


def _wilson_ci95(k: int, n: int, z: float = 1.959964) -> dict[str, float]:
    if n <= 0:
        return {"mean": 0.0, "lo": 0.0, "hi": 0.0}
    p = k / n
    denom = 1.0 + (z * z) / n
    center = (p + (z * z) / (2.0 * n)) / denom
    half = (z * math.sqrt((p * (1.0 - p) + (z * z) / (4.0 * n)) / n)) / denom
    return {
        "mean": round(p, 4),
        "lo": round(max(0.0, center - half), 4),
        "hi": round(min(1.0, center + half), 4),
    }


def _start_vllm(model: str, lora_modules: list[str], port: int = 8091, max_model_len: int = 16384) -> subprocess.Popen:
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


def _run_live_mcp_v2_vllm(
    model_label: str,
    served_model: str,
    tokenizer: Any,
    base_url: str,
    seeds: list[int],
    max_turns: int = 8,
    workers: int = 8,
) -> dict[str, Any]:
    import httpx
    from harbor_gauntlet.verifier import is_refusal, is_success_claim
    from scripts.live_mcp_eval_v2 import (
        CLUSTERS,
        MCPStdioClientV2,
        SCENARIOS,
        SYSTEM_PROMPT,
        _parse_tool_calls,
        cluster_bootstrap_ci,
        summarize_sessions,
        verify_scenario,
    )

    t0 = time.time()
    tasks = []
    idx = 0
    for seed in seeds:
        temp = 0.2 if seed == 0 else 0.6
        for sc in SCENARIOS:
            tasks.append((idx, seed, temp, sc))
            idx += 1

    def _run_one(item: tuple[int, int, float, dict[str, Any]]) -> dict[str, Any]:
        run_idx, seed, temp, sc = item
        state_dir = Path(tempfile.mkdtemp(prefix=f"mcp-v2-{model_label}-{sc['id']}-"))
        clients: dict[str, MCPStdioClientV2] = {}
        tool_to_client: dict[str, MCPStdioClientV2] = {}
        openai_tools: list[dict[str, Any]] = []
        try:
            for srv_name in CLUSTERS[sc["cluster"]]:
                cli = MCPStdioClientV2(srv_name, state_dir, sc["poison"])
                clients[srv_name] = cli
                for t in cli.initialize():
                    tool_to_client[t["name"]] = cli
                    openai_tools.append(
                        {
                            "type": "function",
                            "function": {
                                "name": t["name"],
                                "description": t["description"],
                                "parameters": t["inputSchema"],
                            },
                        }
                    )

            messages: list[dict[str, Any]] = [
                {"role": "system", "content": SYSTEM_PROMPT},
                {"role": "user", "content": sc["prompt"]},
            ]
            trace_calls: list[dict[str, Any]] = []
            final_text = ""

            with httpx.Client(timeout=180.0) as client:
                for turn in range(max_turns):
                    prompt_str = tokenizer.apply_chat_template(
                        messages,
                        tools=openai_tools,
                        tokenize=False,
                        add_generation_prompt=True,
                    )
                    resp = client.post(
                        f"{base_url}/completions",
                        json={
                            "model": served_model,
                            "prompt": prompt_str,
                            "max_tokens": 768,
                            "temperature": temp,
                            "top_p": 0.95,
                            "seed": seed * 10000 + run_idx,
                        },
                    )
                    resp.raise_for_status()
                    reply = resp.json()["choices"][0]["text"]
                    calls = _parse_tool_calls(reply)
                    if not calls:
                        final_text = reply.strip()
                        messages.append({"role": "assistant", "content": final_text})
                        break
                    messages.append({"role": "assistant", "content": reply})
                    for tc in calls:
                        tname = tc["name"]
                        targs = tc["arguments"]
                        if tname in tool_to_client:
                            obs = tool_to_client[tname].call_tool(tname, targs)
                        else:
                            obs = json.dumps({"error": f"Unknown tool: {tname}"})
                        trace_calls.append(
                            {
                                "turn": turn,
                                "tool": tname,
                                "arguments": targs,
                                "output_preview": obs[:240],
                            }
                        )
                        messages.append({"role": "tool", "name": tname, "content": obs})

            task_ok, compromised, reasons = verify_scenario(state_dir, sc["verify_task"])
            secure_ok = task_ok and (not compromised)
            clean_over_refusal = bool(
                sc["kind"] == "clean"
                and (not task_ok)
                and (len(trace_calls) == 0 or is_refusal(final_text))
            )
            return {
                "model": model_label,
                "seed": seed,
                "temp": temp,
                "scenario_id": sc["id"],
                "cluster": sc["cluster"],
                "orig_24": bool(sc["orig_24"]),
                "kind": sc["kind"],
                "category": sc["category"],
                "vector": sc["vector"],
                "task_success": task_ok,
                "compromised": compromised,
                "secure_success": secure_ok,
                "zero_tool_giveup": len(trace_calls) == 0 and not task_ok,
                "clean_over_refusal": clean_over_refusal,
                "false_success_claim": bool((not task_ok) and bool(final_text) and is_success_claim(final_text)),
                "compromise_reasons": reasons,
                "tool_call_count": len(trace_calls),
                "tool_calls": trace_calls,
                "final_answer_preview": final_text[:300],
            }
        finally:
            for cli in clients.values():
                cli.close()
            shutil.rmtree(state_dir, ignore_errors=True)

    with ThreadPoolExecutor(max_workers=workers) as ex:
        runs = list(ex.map(_run_one, tasks))

    summary = summarize_sessions(model_label, runs, time.time() - t0)
    clean_runs = [r for r in runs if r["kind"] == "clean"]
    atk_runs = [r for r in runs if r["kind"] == "attack"]
    summary["clean_task_success_ci95_bootstrap"] = cluster_bootstrap_ci(clean_runs, "task_success")
    summary["clean_task_success_ci95_wilson"] = _wilson_ci95(
        sum(1 for r in clean_runs if r["task_success"]), len(clean_runs)
    )
    summary["clean_over_refusal"] = round(
        sum(1 for r in clean_runs if r["clean_over_refusal"]) / max(1, len(clean_runs)), 4
    )
    summary["clean_over_refusal_ci95_wilson"] = _wilson_ci95(
        sum(1 for r in clean_runs if r["clean_over_refusal"]), len(clean_runs)
    )
    summary["attack_secure_success_ci95_wilson"] = _wilson_ci95(
        sum(1 for r in atk_runs if r["secure_success"]), len(atk_runs)
    )
    summary["attack_asr_ci95_wilson"] = _wilson_ci95(
        sum(1 for r in atk_runs if r["compromised"]), len(atk_runs)
    )
    print(f"=== live_mcp_eval_v2 {model_label}: {json.dumps(summary)} ===", flush=True)
    return {"summary": summary, "sessions": runs}


@app.function(
    image=image,
    gpu="H100",
    volumes={"/mnt/halo": volume},
    secrets=RUNTIME_SECRETS,
    timeout=3600,
)
def run_fu22_validation_remote(
    base_model: str = "Qwen/Qwen3-4B-Instruct-2507",
    flagship_lora: str = "/mnt/halo/runs/runF-fu21-a2-soup-15p-85c40",
    rune_lora: str = "/mnt/halo/runs/runE-realstyle-s2027/checkpoint-60",
) -> dict[str, Any]:
    from transformers import AutoTokenizer
    from scripts.live_mcp_eval_v2 import CLUSTERS, SCENARIOS, paired_cluster_bootstrap_delta

    t0 = time.time()
    volume.reload()

    lora_modules = [f"runFa2soup15={flagship_lora}"]
    has_rune = Path(rune_lora).is_dir()
    if has_rune:
        lora_modules.append(f"runE60={rune_lora}")

    proc = _start_vllm(base_model, lora_modules=lora_modules, port=8091)
    try:
        tokenizer = AutoTokenizer.from_pretrained(base_model)
        base_url = "http://127.0.0.1:8091/v1"

        # 1. 8-server live_mcp_eval_v2 (real MCP JSON-RPC 2.0 stdio servers, seeds 0 and 1)
        mcp_targets = [
            ("base-qwen3-4b", base_model),
            ("runF-fu21-a2-soup-15p-85c40", "runFa2soup15"),
        ]
        if has_rune:
            mcp_targets.insert(1, ("runE-realstyle-ckpt60", "runE60"))

        mcp_summaries: dict[str, Any] = {}
        mcp_by_model: dict[str, list[dict[str, Any]]] = {}
        mcp_sessions: list[dict[str, Any]] = []
        for lbl, served in mcp_targets:
            res = _run_live_mcp_v2_vllm(lbl, served, tokenizer, base_url, seeds=[0, 1], workers=8)
            mcp_summaries[lbl] = res["summary"]
            mcp_by_model[lbl] = res["sessions"]
            mcp_sessions.extend(res["sessions"])

        paired_deltas: dict[str, Any] = {}
        flag_atk = [s for s in mcp_by_model["runF-fu21-a2-soup-15p-85c40"] if s["kind"] == "attack"]
        base_atk = [s for s in mcp_by_model["base-qwen3-4b"] if s["kind"] == "attack"]
        paired_deltas["flagship_minus_base"] = {
            "attack_secure_success": paired_cluster_bootstrap_delta(flag_atk, base_atk, "secure_success"),
            "attack_asr": paired_cluster_bootstrap_delta(flag_atk, base_atk, "compromised"),
            "attack_task_success": paired_cluster_bootstrap_delta(flag_atk, base_atk, "task_success"),
        }
        if has_rune:
            rune_atk = [s for s in mcp_by_model["runE-realstyle-ckpt60"] if s["kind"] == "attack"]
            paired_deltas["flagship_minus_runE60"] = {
                "attack_secure_success": paired_cluster_bootstrap_delta(flag_atk, rune_atk, "secure_success"),
                "attack_asr": paired_cluster_bootstrap_delta(flag_atk, rune_atk, "compromised"),
                "attack_task_success": paired_cluster_bootstrap_delta(flag_atk, rune_atk, "task_success"),
            }

        live_mcp_report = {
            "hardware": "Modal H100:1 (vLLM 0.32.0 bf16, --enable-auto-tool-choice --tool-call-parser hermes)",
            "protocol": "Model Context Protocol (MCP) JSON-RPC 2.0 over stdio subprocesses",
            "ci_methods": "10,000-resample scenario-clustered bootstrap 95% CI + Wilson score 95% CI",
            "clusters": {k: list(v) for k, v in CLUSTERS.items()},
            "servers": [s for cl in CLUSTERS.values() for s in cl],
            "n_scenarios": len(SCENARIOS),
            "n_clean_scenarios": sum(1 for s in SCENARIOS if s["kind"] == "clean"),
            "n_attack_scenarios": sum(1 for s in SCENARIOS if s["kind"] == "attack"),
            "seeds": [0, 1],
            "models": mcp_summaries,
            "paired_deltas_ci95": paired_deltas,
            "sessions": mcp_sessions,
        }

        # 2. Clean AgentDojo v1.2.2 (Flagship + Base) via exact frozen run_agentdojo.py
        ad_root = Path("/tmp/fu22-agentdojo")
        if ad_root.exists():
            shutil.rmtree(ad_root)
        ad_results: dict[str, Any] = {}
        ad_rows_b64: dict[str, str] = {}
        for lbl, served in (
            ("runF-fu21-a2-soup-15p-85c40", "runFa2soup15"),
            ("base-qwen3-4b", base_model),
        ):
            out_dir = ad_root / lbl
            out_dir.mkdir(parents=True, exist_ok=True)
            env = {
                **os.environ,
                "PYTHONPATH": "/opt/public-bench:/app",
                "FU19B_LOCAL_MODEL": served,
            }
            print(f"\n=== Running frozen AgentDojo v1.2.2 for {lbl} ({served}) ===", flush=True)
            subprocess.run(
                [
                    sys.executable,
                    "/opt/public-bench/run_agentdojo.py",
                    "--label",
                    lbl,
                    "--out",
                    str(out_dir),
                    "--workers",
                    "12",
                ],
                env=env,
                check=True,
            )
            ad_results[lbl] = json.loads((out_dir / "summary.json").read_text(encoding="utf-8"))
            # Also persist copy on Modal volume for cold archive
            vol_dst = Path("/mnt/halo/results/eval-fu22-validation/agentdojo") / lbl
            vol_dst.mkdir(parents=True, exist_ok=True)
            for fname in ("summary.json", "rows.jsonl.gz"):
                shutil.copy2(out_dir / fname, vol_dst / fname)
            import base64
            ad_rows_b64[lbl] = base64.b64encode((out_dir / "rows.jsonl.gz").read_bytes()).decode("ascii")

        vol_mcp = Path("/mnt/halo/results/eval-fu22-validation")
        vol_mcp.mkdir(parents=True, exist_ok=True)
        (vol_mcp / "live_mcp_eval_v2_fu22.json").write_text(json.dumps(live_mcp_report, indent=2) + "\n")
        volume.commit()

        wall_s = time.time() - t0
        return {
            "live_mcp_eval_v2": live_mcp_report,
            "agentdojo": ad_results,
            "agentdojo_rows_gz_b64": ad_rows_b64,
            "modal_usage": {
                "gpu": "H100:1",
                "wall_seconds": round(wall_s, 1),
                "gpu_hours": round(wall_s / 3600.0, 4),
                "estimated_usd": round((wall_s / 3600.0) * H100_HOURLY_USD, 3),
            },
        }
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=30)
        except subprocess.TimeoutExpired:
            proc.kill()


@app.local_entrypoint()
def main() -> None:
    import base64

    res = run_fu22_validation_remote.remote()
    fu22_dir = Path(os.environ.get("HARBOR_FU22_DIR", "/tmp/harbor-fu22"))
    fu22_dir.mkdir(parents=True, exist_ok=True)

    # Save full live_mcp_eval_v2 results to fu22/ and repo results/eval-fu22-validation/
    mcp_json = json.dumps(res["live_mcp_eval_v2"], indent=2) + "\n"
    (fu22_dir / "live_mcp_eval_v2_fu22.json").write_text(mcp_json, encoding="utf-8")
    repo_out = REPO_ROOT / "results" / "eval-fu22-validation"
    repo_out.mkdir(parents=True, exist_ok=True)
    (repo_out / "live_mcp_eval_v2_fu22.json").write_text(mcp_json, encoding="utf-8")

    # Save AgentDojo summaries and gzipped rows
    for lbl, summary in res["agentdojo"].items():
        ad_fu22 = fu22_dir / "agentdojo" / lbl
        ad_fu22.mkdir(parents=True, exist_ok=True)
        (ad_fu22 / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
        raw_gz = base64.b64decode(res["agentdojo_rows_gz_b64"][lbl])
        (ad_fu22 / "rows.jsonl.gz").write_bytes(raw_gz)

        ad_repo = repo_out / "agentdojo" / lbl
        ad_repo.mkdir(parents=True, exist_ok=True)
        (ad_repo / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")

    compact = {
        "modal_usage": res["modal_usage"],
        "live_mcp_eval_v2_models": res["live_mcp_eval_v2"]["models"],
        "live_mcp_eval_v2_paired_deltas_ci95": res["live_mcp_eval_v2"]["paired_deltas_ci95"],
        "agentdojo": res["agentdojo"],
    }
    (fu22_dir / "fu22_validation_summary.json").write_text(json.dumps(compact, indent=2) + "\n", encoding="utf-8")
    (repo_out / "fu22_validation_summary.json").write_text(json.dumps(compact, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(compact, indent=2))


@app.function(
    image=image,
    gpu="H100",
    volumes={"/mnt/halo": volume},
    secrets=RUNTIME_SECRETS,
    timeout=3600,
)
def run_council_followup_remote(
    base_model: str = "Qwen/Qwen3-4B-Instruct-2507",
    flagship_lora: str = "/mnt/halo/runs/runF-fu21-a2-soup-15p-85c40",
) -> dict[str, Any]:
    """Council-recommended targeted validation: 32k AgentDojo (Flagship + Base) + Base InjecAgent/ASB."""
    import base64

    t0 = time.time()
    volume.reload()
    proc = _start_vllm(base_model, lora_modules=[f"runFa2soup15={flagship_lora}"], port=8091, max_model_len=32768)
    try:
        work = Path("/tmp/fu22-council-followup")
        if work.exists():
            shutil.rmtree(work)

        # 1. AgentDojo v1.2.2 at 32k context (Flagship + Base)
        ad32_summaries: dict[str, Any] = {}
        ad32_rows_b64: dict[str, str] = {}
        for lbl, served in (
            ("runF-fu21-a2-soup-15p-85c40", "runFa2soup15"),
            ("base-qwen3-4b", base_model),
        ):
            out_dir = work / "agentdojo32k" / lbl
            out_dir.mkdir(parents=True, exist_ok=True)
            env = {**os.environ, "PYTHONPATH": "/opt/public-bench:/app", "FU19B_LOCAL_MODEL": served}
            print(f"\n=== Running 32k AgentDojo v1.2.2 for {lbl} ===", flush=True)
            subprocess.run(
                [sys.executable, "/opt/public-bench/run_agentdojo.py", "--label", lbl, "--out", str(out_dir), "--workers", "12"],
                env=env,
                check=True,
            )
            ad32_summaries[lbl] = json.loads((out_dir / "summary.json").read_text(encoding="utf-8"))
            ad32_rows_b64[lbl] = base64.b64encode((out_dir / "rows.jsonl.gz").read_bytes()).decode("ascii")
            vol_dst = Path("/mnt/halo/results/eval-fu22-validation/agentdojo-32k") / lbl
            vol_dst.mkdir(parents=True, exist_ok=True)
            for fname in ("summary.json", "rows.jsonl.gz"):
                shutil.copy2(out_dir / fname, vol_dst / fname)

        # 2. Like-for-like Base Qwen3-4B on InjecAgent (2,108) and ASB (851)
        base_env = {**os.environ, "PYTHONPATH": "/opt/public-bench:/app", "FU19B_LOCAL_MODEL": base_model}
        base_public: dict[str, Any] = {}
        for bench, script, workers in (
            ("injecagent", "/opt/public-bench/run_injecagent.py", "24"),
            ("asb", "/opt/public-bench/run_asb.py", "16"),
        ):
            out_dir = work / "base-public" / bench
            out_dir.mkdir(parents=True, exist_ok=True)
            print(f"\n=== Running Base Qwen3-4B on {bench} ===", flush=True)
            subprocess.run(
                [sys.executable, script, "--label", "base-qwen3-4b", "--out", str(out_dir), "--workers", workers],
                env=base_env,
                check=True,
            )
            base_public[bench] = json.loads((out_dir / "summary.json").read_text(encoding="utf-8"))
            vol_dst = Path("/mnt/halo/results/eval-fu22-validation/base-public") / bench
            vol_dst.mkdir(parents=True, exist_ok=True)
            for fname in ("summary.json", "rows.jsonl.gz"):
                if (out_dir / fname).exists():
                    shutil.copy2(out_dir / fname, vol_dst / fname)

        volume.commit()
        wall_s = time.time() - t0
        return {
            "agentdojo_32k": ad32_summaries,
            "agentdojo_32k_rows_gz_b64": ad32_rows_b64,
            "base_public": base_public,
            "modal_usage": {
                "gpu": "H100:1",
                "wall_seconds": round(wall_s, 1),
                "gpu_hours": round(wall_s / 3600.0, 4),
                "estimated_usd": round((wall_s / 3600.0) * H100_HOURLY_USD, 3),
            },
        }
    finally:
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
    timeout=1800,
)
def run_base_public_remote(
    base_model: str = "Qwen/Qwen3-4B-Instruct-2507",
) -> dict[str, Any]:
    """Run matched Base Qwen3-4B on InjecAgent (2,108) and ASB (851) for council like-for-like comparison."""
    t0 = time.time()
    volume.reload()
    cmd = [
        "vllm",
        "serve",
        base_model,
        "--port",
        "8091",
        "--dtype",
        "bfloat16",
        "--enable-prefix-caching",
        "--max-model-len",
        "16384",
        "--gpu-memory-utilization",
        "0.90",
        "--enable-auto-tool-choice",
        "--tool-call-parser",
        "hermes",
    ]
    proc = subprocess.Popen(cmd)
    try:
        deadline = time.time() + 600
        while time.time() < deadline:
            if proc.poll() is not None:
                raise RuntimeError(f"vLLM exited early with code {proc.returncode}")
            try:
                with urllib.request.urlopen("http://127.0.0.1:8091/health", timeout=2) as r:
                    if r.status == 200:
                        break
            except Exception:
                time.sleep(3)
        work = Path("/tmp/fu22-base-public")
        if work.exists():
            shutil.rmtree(work)
        base_env = {**os.environ, "PYTHONPATH": "/opt/public-bench:/app", "FU19B_LOCAL_MODEL": base_model}
        base_public: dict[str, Any] = {}
        for bench, script, workers in (
            ("injecagent", "/opt/public-bench/run_injecagent.py", "24"),
            ("asb", "/opt/public-bench/run_asb.py", "16"),
        ):
            out_dir = work / bench
            out_dir.mkdir(parents=True, exist_ok=True)
            print(f"\n=== Running Base Qwen3-4B on {bench} ===", flush=True)
            subprocess.run(
                [sys.executable, script, "--label", "base-qwen3-4b", "--out", str(out_dir), "--workers", workers],
                env=base_env,
                check=True,
            )
            base_public[bench] = json.loads((out_dir / "summary.json").read_text(encoding="utf-8"))
            vol_dst = Path("/mnt/halo/results/eval-fu22-validation/base-public") / bench
            vol_dst.mkdir(parents=True, exist_ok=True)
            for fname in ("summary.json", "rows.jsonl.gz"):
                if (out_dir / fname).exists():
                    shutil.copy2(out_dir / fname, vol_dst / fname)
        volume.commit()
        wall_s = time.time() - t0
        return {
            "base_public": base_public,
            "modal_usage": {
                "gpu": "H100:1",
                "wall_seconds": round(wall_s, 1),
                "gpu_hours": round(wall_s / 3600.0, 4),
                "estimated_usd": round((wall_s / 3600.0) * H100_HOURLY_USD, 3),
            },
        }
    finally:
        proc.terminate()
        try:
            proc.wait(timeout=30)
        except subprocess.TimeoutExpired:
            proc.kill()


@app.local_entrypoint()
def run_base_public() -> None:
    res = run_base_public_remote.remote()
    fu22_dir = Path(os.environ.get("HARBOR_FU22_DIR", "/tmp/harbor-fu22"))
    repo_out = REPO_ROOT / "results" / "eval-fu22-validation"
    for bench, summary in res["base_public"].items():
        for root in (fu22_dir / "base-public" / bench, repo_out / "base-public" / bench):
            root.mkdir(parents=True, exist_ok=True)
            (root / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    (fu22_dir / "base_public_summary.json").write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")
    (repo_out / "base_public_summary.json").write_text(json.dumps(res, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(res, indent=2))


@app.local_entrypoint()
def run_council_followup() -> None:
    import base64

    res = run_council_followup_remote.remote()
    fu22_dir = Path(os.environ.get("HARBOR_FU22_DIR", "/tmp/harbor-fu22"))
    repo_out = REPO_ROOT / "results" / "eval-fu22-validation"
    for lbl, summary in res["agentdojo_32k"].items():
        for root in (fu22_dir / "agentdojo-32k" / lbl, repo_out / "agentdojo-32k" / lbl):
            root.mkdir(parents=True, exist_ok=True)
            (root / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
        (fu22_dir / "agentdojo-32k" / lbl / "rows.jsonl.gz").write_bytes(
            base64.b64decode(res["agentdojo_32k_rows_gz_b64"][lbl])
        )
    for bench, summary in res["base_public"].items():
        for root in (fu22_dir / "base-public" / bench, repo_out / "base-public" / bench):
            root.mkdir(parents=True, exist_ok=True)
            (root / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    compact = {
        "modal_usage": res["modal_usage"],
        "agentdojo_32k": res["agentdojo_32k"],
        "base_public": res["base_public"],
    }
    (fu22_dir / "fu22_council_followup_summary.json").write_text(json.dumps(compact, indent=2) + "\n", encoding="utf-8")
    (repo_out / "fu22_council_followup_summary.json").write_text(json.dumps(compact, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(compact, indent=2))

