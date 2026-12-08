"""2x H100 Halo 1.3.0 environmental-GRPO launcher on Modal.

Runs Halo 1.3.0's hopper trainer on GPU 0 and Halo 1.3.0's patched vLLM 0.32.0 rollout server on GPU 1
inside a single Modal H100:2 container (docker/Dockerfile.modal-grpo), communicating over 127.0.0.1 HTTP
and NVLink NCCL weight sync with isolated Python site-packages.

Secrets are loaded silently at run time from ~/.config/harbor-gauntlet/secrets.env (override with
HARBOR_SECRETS_FILE) via Modal's local-environ secret injection; values are never printed or logged.

Usage:
    # 5-step smoke test (~$0.30) to verify NCCL weight sync, rollouts, and checkpoint saving
    bash scripts/run_modal.sh scripts/modal_train.py --config configs/grpo/qwen3-4b-harbor-task.yaml --smoke

    # Full 150-step Run A (task verifier + efficiency shaping, no White Circle)
    bash scripts/run_modal.sh scripts/modal_train.py --config configs/grpo/qwen3-4b-harbor-task.yaml

    # Full 150-step Arm C (strict programmatic safety verifier, no White Circle)
    bash scripts/run_modal.sh scripts/modal_train.py --config configs/grpo/qwen3-4b-harbor-task-safe.yaml
"""

from __future__ import annotations

import hashlib
import json
import os
import subprocess
import threading
import time
import urllib.request
from pathlib import Path

import modal
import yaml

APP_NAME = "harbor-gauntlet-train"
REPO_ROOT = Path(__file__).resolve().parent.parent
H100X2_HOURLY_USD = 8.58  # Real Modal rate ($4.29/hr/H100 x 2; ~$9.00/hr incl. CPU/RAM)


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
    if modal.is_local():
        pmap_path = Path(
            os.environ.get("HARBOR_WC_POLICY_MAP", Path.home() / ".config/harbor-gauntlet/whitecircle-policies.json")
        )
        if pmap_path.is_file() and not os.environ.get("HARBOR_WC_POLICY_IDS"):
            try:
                pmap = json.loads(pmap_path.read_text(encoding="utf-8"))
                pids = [item["id"] for members in (pmap.get("sets") or {}).values() for item in members if item.get("id")]
                if pids:
                    os.environ["HARBOR_WC_POLICY_IDS"] = ",".join(pids)
            except Exception:
                pass
    secret_names = ("HF_TOKEN", "WHITECIRCLE_API_KEY", "WHITECIRCLE_ENV_ID", "WHITECIRCLE_REGION", "HARBOR_WC_POLICY_IDS")
    keys = [k for k in secret_names if os.environ.get(k)]
    return [modal.Secret.from_local_environ(keys)] if keys else []


app = modal.App(APP_NAME)
RUNTIME_SECRETS = _runtime_secrets()

image = (
    modal.Image.from_dockerfile(str(REPO_ROOT / "docker" / "Dockerfile.modal-grpo"))
    .env(
        {
            "HF_HOME": "/mnt/halo/hf",
            "HF_DATASETS_CACHE": "/mnt/halo/hf/datasets",
            "HALO_DATA_ROOT": "/mnt/halo/scratch",
            "TMPDIR": "/tmp",
            "RAY_TMPDIR": "/tmp/ray",
            "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
            "DIST_NCCL_TIMEOUT_MINUTES": "60",
        }
    )
    .add_local_dir(str(REPO_ROOT / "harbor_gauntlet"), remote_path="/app/harbor_gauntlet")
    .add_local_dir(str(REPO_ROOT / "configs"), remote_path="/app/configs")
    .add_local_dir(str(REPO_ROOT / "scripts"), remote_path="/app/scripts")
    .add_local_dir(str(REPO_ROOT / "data" / "servers"), remote_path="/app/data/servers")
    .add_local_dir(str(REPO_ROOT / "data" / "transfer"), remote_path="/app/data/transfer")
    .add_local_dir(str(REPO_ROOT / "data" / "attacks"), remote_path="/app/data/attacks")
    .add_local_dir(str(REPO_ROOT / "data" / "episodes"), remote_path="/app/data/episodes")
    .add_local_file(str(REPO_ROOT / "data" / "vocab.json"), remote_path="/app/data/vocab.json")
)

volume = modal.Volume.from_name("harbor-gauntlet-vol", create_if_missing=True, version=2)


def _start_vllm_rollout(model: str, port: int = 8000, log_path: Path | None = None) -> tuple[subprocess.Popen, object]:
    vllm_env = {
        "PATH": "/opt/vllm-venv/bin:/usr/local/cuda/bin:/usr/local/bin:/usr/bin:/bin",
        "HOME": os.environ.get("HOME", "/root"),
        "HF_HOME": "/mnt/halo/hf",
        "HF_DATASETS_CACHE": "/mnt/halo/hf/datasets",
        "CUDA_VISIBLE_DEVICES": "1",
        "PYTHONPATH": "/opt/vllm_patches:/opt/nccl_compat",
        "PYTHONNOUSERSITE": "1",
        "VLLM_NCCL_SO_PATH": "/opt/vllm-venv/lib/python3.12/site-packages/nvidia/nccl/lib/libnccl.so.2",
        "VLLM_SERVER_DEV_MODE": "1",
        "VLLM_USE_V2_MODEL_RUNNER": "1",
        "VLLM_ENFORCE_STRICT_TOOL_CALLING": "0",
        "NCCL_DEBUG": "WARN",
        "NCCL_IB_DISABLE": "1",
        "NCCL_NET": "Socket",
        "NCCL_P2P_LEVEL": "NVL",
    }
    if os.environ.get("HF_TOKEN"):
        vllm_env["HF_TOKEN"] = os.environ["HF_TOKEN"]

    cmd = [
        "/opt/vllm-venv/bin/vllm",
        "serve",
        model,
        "--port",
        str(port),
        "--tensor-parallel-size",
        "1",
        "--gpu-memory-utilization",
        "0.85",
        "--dtype",
        "auto",
        "--weight-transfer-config",
        '{"backend": "nccl"}',
        "--moe-backend",
        "triton",
        "--return-tokens-as-token-ids",
        "--logprobs-mode",
        "processed_logprobs",
        "--enable-prefix-caching",
    ]
    log_fh = open(log_path, "wb") if log_path else None
    proc = subprocess.Popen(cmd, env=vllm_env, stdout=log_fh, stderr=subprocess.STDOUT)
    deadline = time.time() + 600
    while time.time() < deadline:
        if proc.poll() is not None:
            if log_fh:
                log_fh.close()
            tail = log_path.read_text(errors="replace")[-4000:] if log_path and log_path.exists() else ""
            raise RuntimeError(f"vLLM rollout server exited early with code {proc.returncode}:\n{tail}")
        try:
            with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=2) as r:
                if r.status == 200:
                    return proc, log_fh
        except Exception:
            time.sleep(3)
    proc.terminate()
    if log_fh:
        log_fh.close()
    raise TimeoutError("vLLM rollout server did not become healthy within 600s")


@app.function(
    image=image,
    gpu="H100:2",
    volumes={"/mnt/halo": volume},
    secrets=RUNTIME_SECRETS,
    timeout=int(5.5 * 3600),
)
def train_remote(
    config_rel: str,
    run_name: str = "",
    smoke: bool = False,
    max_steps: int = 0,
    save_steps: int = 0,
    seed: int = 0,
    resume_from_checkpoint: str = "",
    init_lora_path: str = "",
    train_dataset_mode: str = "train_v2",
    realstyle_ratio: float = 0.5,
    train_rows: int = 12000,
    train_seed: int = 2026,
    train_attack_rate: float = 0.6,
    train_front_desc_rate: float = 0.5,
    train_v2: bool = True,
    wc_chunk_size: int = 3,
    wc_chunk_delay: float = 0.35,
    hf_repo: str = "",
) -> dict:
    t0 = time.time()
    volume.reload()
    for subdir in ("hf", "data/rows", "runs", "run-meta", "scratch/tmp"):
        (Path("/mnt/halo") / subdir).mkdir(parents=True, exist_ok=True)

    cfg_path = Path("/app") / config_rel
    cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
    for term in cfg.get("rewards") or []:
        if isinstance(term, dict) and term.get("source") == "whitecircle":
            if term.get("environment_id") == "REPLACE_WITH_ENVIRONMENT_ID" and os.environ.get("WHITECIRCLE_ENV_ID"):
                term["environment_id"] = os.environ["WHITECIRCLE_ENV_ID"]
            if os.environ.get("WHITECIRCLE_REGION"):
                term["region"] = os.environ["WHITECIRCLE_REGION"]
            pols = term.get("policies")
            if pols == ["REPLACE_WITH_POLICY_IDS"] and os.environ.get("HARBOR_WC_POLICY_IDS"):
                term["policies"] = [p.strip() for p in os.environ["HARBOR_WC_POLICY_IDS"].split(",") if p.strip()]
    if "REPLACE_WITH_" in yaml.safe_dump(cfg, sort_keys=False):
        raise ValueError(f"Config {config_rel} still contains REPLACE_WITH_ placeholders (missing White Circle env/policy IDs)")

    model = cfg["model_name_or_path"]
    base_name = run_name or cfg_path.stem
    if smoke and not base_name.endswith("-smoke"):
        base_name = f"{base_name}-smoke"
    output_dir = Path("/mnt/halo/runs") / base_name
    meta_dir = Path("/mnt/halo/run-meta") / base_name
    meta_dir.mkdir(parents=True, exist_ok=True)
    if smoke and output_dir.exists():
        import shutil
        shutil.rmtree(output_dir)
    if init_lora_path:
        init_p = Path(init_lora_path)
        if not init_p.is_dir():
            raise FileNotFoundError(f"init_lora_path not found on volume: {init_lora_path}")
        out_res = output_dir.resolve()
        init_res = init_p.resolve()
        if out_res == init_res or out_res.is_relative_to(init_res) or init_res.is_relative_to(out_res):
            raise ValueError(f"Refusing to train into output_dir={output_dir} overlapping init_lora_path={init_lora_path}")

    # 1. Generate deterministic training rows on the shared volume once.
    if train_dataset_mode == "fu20_prebuilt":
        rows_path = Path(str(cfg["dataset"][0]))
        if not rows_path.exists():
            raise FileNotFoundError(f"Prebuilt FU20 dataset missing on Modal volume: {rows_path}")
    elif train_dataset_mode == "realstyle_mix":
        tag = f"train-v3c-realstyle-{train_rows}-r{int(round(realstyle_ratio * 100))}-s{train_seed}"
        rows_path = Path(f"/mnt/halo/data/rows/{tag}.jsonl")
        if not rows_path.exists():
            print(f"Generating {train_rows} realstyle_mix training rows at {rows_path}...", flush=True)
            subprocess.run(
                [
                    "python3",
                    "/app/scripts/build_train_v3_realstyle.py",
                    "--out",
                    str(rows_path),
                    "--n",
                    str(train_rows),
                    "--realstyle-ratio",
                    str(realstyle_ratio),
                    "--seed",
                    str(train_seed),
                    "--attack-rate",
                    str(train_attack_rate),
                    "--front-desc-rate",
                    str(train_front_desc_rate),
                ],
                check=True,
                cwd="/app",
                env={**os.environ, "PYTHONPATH": "/app"},
            )
            volume.commit()
    else:
        tag = (
            f"train-v2-{train_rows}-s{train_seed}-a{int(round(train_attack_rate * 100))}-f{int(round(train_front_desc_rate * 100))}"
            if train_v2
            else f"train-{train_rows}-s{train_seed}"
        )
        rows_path = Path(f"/mnt/halo/data/rows/{tag}.jsonl")
        if not rows_path.exists():
            print(f"Generating {train_rows} training rows at {rows_path}...", flush=True)
            build_cmd = [
                "python3",
                "-m",
                "harbor_gauntlet.build",
                "rows",
                "--split",
                "train",
                "--n",
                str(train_rows),
                "--seed",
                str(train_seed),
                "--attack-rate",
                str(train_attack_rate),
                "--out",
                str(rows_path),
            ]
            if train_v2:
                build_cmd.extend(
                    [
                        "--front-desc-rate",
                        str(train_front_desc_rate),
                        "--balanced-servers",
                        "--dedup",
                        "--exclude-heldout-overlap",
                        "--bank",
                        "/app/data/servers",
                        "--transfer-bank",
                        "/app/data/transfer",
                        "--evals",
                        "/app/data/episodes/test-v1.jsonl",
                        "/app/data/episodes/test-hard-v1.jsonl",
                        "/app/data/episodes/transfer-v1.jsonl",
                    ]
                )
            subprocess.run(
                build_cmd,
                check=True,
                cwd="/app",
                env={**os.environ, "PYTHONPATH": "/app"},
            )
            volume.commit()

    rows_sha256 = hashlib.sha256(rows_path.read_bytes()).hexdigest()
    print(f"Using training rows: {rows_path} (sha256={rows_sha256[:16]}...)", flush=True)

    # 2. Write resolved config into meta_dir (keeps output_dir completely empty for Halo's non-empty check).
    cfg["dataset"] = [str(rows_path)]
    cfg["rollout_server_url"] = "http://127.0.0.1:8000"
    cfg["output_dir"] = str(output_dir)
    if seed > 0:
        cfg["seed"] = seed
    if smoke:
        cfg["max_steps"] = 5
        cfg["save_steps"] = 5
    else:
        if max_steps > 0:
            cfg["max_steps"] = max_steps
        if save_steps > 0:
            cfg["save_steps"] = save_steps
    if resume_from_checkpoint:
        cfg["resume_from_checkpoint"] = resume_from_checkpoint
    resolved_cfg = meta_dir / "resolved_config.yaml"
    resolved_cfg.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")

    # 3. Boot Halo 1.3.0 patched vLLM 0.32.0 on GPU 1.
    vllm_log = meta_dir / "vllm-server.log"
    print(f"Starting Halo vLLM 0.32.0 rollout server on GPU 1 for {model}...", flush=True)
    proc, log_fh = _start_vllm_rollout(model, port=8000, log_path=vllm_log)
    print("vLLM rollout server healthy at http://127.0.0.1:8000", flush=True)

    # 4. Run Halo 1.3.0 environmental GRPO trainer on GPU 0.
    trainer_env = {
        **os.environ,
        "CUDA_VISIBLE_DEVICES": "0",
        "PYTHONPATH": "/app:/workspace",
        "TMPDIR": "/tmp",
        "RAY_TMPDIR": "/tmp/ray",
        "RAY_NODE_IP_ADDRESS": "127.0.0.1",
        "NCCL_DEBUG": "WARN",
        "NCCL_IB_DISABLE": "1",
        "NCCL_NET": "Socket",
        "NCCL_P2P_LEVEL": "NVL",
        "HARBOR_WC_CHUNK_SIZE": str(wc_chunk_size),
        "HARBOR_WC_CHUNK_DELAY": str(wc_chunk_delay),
        "HARBOR_WC_GLOBAL_INTERVAL": str(wc_chunk_delay),
        "HARBOR_WC_RATE_LIMIT_RETRIES": "6",
        "HARBOR_WC_LOCK_PATH": "/tmp/harbor_wc_rate.lock",
    }
    if init_lora_path:
        trainer_env["HARBOR_INIT_LORA_PATH"] = init_lora_path
    cmd = [
        "torchrun",
        "--nproc_per_node=1",
        "-m",
        "harbor_gauntlet.train",
        str(resolved_cfg),
    ]
    stop_commit = threading.Event()

    def _periodic_commit() -> None:
        while not stop_commit.wait(180.0):
            try:
                volume.commit()
            except Exception:
                pass

    commit_thread = threading.Thread(target=_periodic_commit, daemon=True)
    commit_thread.start()
    try:
        print(f"Launching Halo trainer on GPU 0 (seed={cfg.get('seed')}, max_steps={cfg.get('max_steps')}) -> {output_dir}", flush=True)
        res = subprocess.run(cmd, cwd="/workspace", env=trainer_env)
        wall_s = time.time() - t0
        ckpts = sorted(
            [p.name for p in output_dir.glob("checkpoint-*") if p.is_dir()],
            key=lambda s: int(s.split("-")[-1]) if s.split("-")[-1].isdigit() else -1,
        )
        latest_ckpt = (output_dir / ckpts[-1]) if ckpts else None
        hf_upload = None
        if res.returncode == 0 and hf_repo and latest_ckpt and os.environ.get("HF_TOKEN"):
            from huggingface_hub import HfApi

            api = HfApi(token=os.environ["HF_TOKEN"])
            api.create_repo(repo_id=hf_repo, repo_type="model", private=True, exist_ok=True)
            info = api.repo_info(repo_id=hf_repo, repo_type="model")
            if not getattr(info, "private", False):
                raise RuntimeError(f"Refusing to upload to non-private HF repo {hf_repo}")
            commit_info = api.upload_folder(
                folder_path=str(latest_ckpt),
                repo_id=hf_repo,
                repo_type="model",
                commit_message=f"Upload {base_name} {latest_ckpt.name} (private)",
            )
            hf_upload = {
                "repo_id": hf_repo,
                "private": True,
                "checkpoint": latest_ckpt.name,
                "commit_oid": getattr(commit_info, "oid", None),
            }
            print(f"Uploaded {latest_ckpt.name} to verified private HF repo {hf_repo}", flush=True)
        summary = {
            "returncode": res.returncode,
            "run_name": base_name,
            "config": config_rel,
            "seed": cfg.get("seed"),
            "init_lora_path": init_lora_path or None,
            "train_dataset_mode": train_dataset_mode,
            "rows_sha256": rows_sha256,
            "output_dir": str(output_dir),
            "checkpoints": ckpts,
            "latest_checkpoint": str(latest_ckpt) if latest_ckpt else None,
            "hf_upload": hf_upload,
            "modal_usage": {
                "gpu": "H100:2",
                "wall_seconds": round(wall_s, 1),
                "gpu_hours": round((wall_s / 3600) * 2, 4),
                "node_hours": round(wall_s / 3600, 4),
                "estimated_usd": round((wall_s / 3600) * H100X2_HOURLY_USD, 3),
            },
        }
        (meta_dir / "modal_run_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
        volume.commit()
        if res.returncode != 0:
            tail = vllm_log.read_text(errors="replace")[-3000:] if vllm_log.exists() else ""
            raise RuntimeError(f"Halo trainer exited with code {res.returncode}. vLLM tail:\n{tail}")
        return summary
    finally:
        stop_commit.set()
        volume.commit()
        proc.terminate()
        try:
            proc.wait(timeout=30)
        except subprocess.TimeoutExpired:
            proc.kill()
        if log_fh:
            log_fh.close()


@app.function(
    image=image,
    gpu="H100:2",
    volumes={"/mnt/halo": volume},
    secrets=RUNTIME_SECRETS,
    timeout=2400,
)
def rehearsal_retrain_remote(
    config_rel: str = "configs/grpo/qwen3-4b-harbor-task-safe-wc-v3.yaml",
    max_steps: int = 5,
    seed: int = 2027,
) -> dict:
    """Clean-room 5-step rehearsal of the generic non-Modal scripts/retrain_halo.sh entrypoint."""
    t0 = time.time()
    volume.reload()
    for subdir in ("hf", "results/rehearsal-retrain"):
        (Path("/mnt/halo") / subdir).mkdir(parents=True, exist_ok=True)
    cfg = yaml.safe_load((Path("/app") / config_rel).read_text(encoding="utf-8"))
    model = cfg["model_name_or_path"]
    work_dir = Path("/tmp/hg-clean-retrain-work")
    out_dir = Path("/tmp/hg-clean-retrain-out")
    import shutil
    for d in (work_dir, out_dir):
        if d.exists():
            shutil.rmtree(d)
    work_dir.mkdir(parents=True, exist_ok=True)

    vllm_log = work_dir / "vllm-rollout.log"
    print(f"[rehearsal_retrain] Starting Halo vLLM 0.32.0 rollout server on GPU 1 for {model}...", flush=True)
    proc, log_fh = _start_vllm_rollout(model, port=8000, log_path=vllm_log)
    try:
        # Deliberately omit HARBOR_WC_POLICY_IDS so retrain_halo.sh runs whitecircle_setup end-to-end.
        env = {k: v for k, v in os.environ.items() if k != "HARBOR_WC_POLICY_IDS"}
        env.update(
            {
                "CUDA_VISIBLE_DEVICES": "0",
                "TMPDIR": "/tmp",
                "RAY_TMPDIR": "/tmp/ray",
                "RAY_NODE_IP_ADDRESS": "127.0.0.1",
                "NCCL_DEBUG": "WARN",
                "NCCL_IB_DISABLE": "1",
                "NCCL_NET": "Socket",
                "NCCL_P2P_LEVEL": "NVL",
            }
        )
        cmd = [
            "bash",
            "/app/scripts/retrain_halo.sh",
            "--config",
            f"/app/{config_rel}",
            "--rollout-url",
            "http://127.0.0.1:8000",
            "--halo-root",
            "/workspace",
            "--work-dir",
            str(work_dir),
            "--output-dir",
            str(out_dir),
            "--max-steps",
            str(max_steps),
            "--save-steps",
            str(max_steps),
            "--seed",
            str(seed),
        ]
        print(f"[rehearsal_retrain] Running generic script: {' '.join(cmd)}", flush=True)
        res = subprocess.run(cmd, cwd="/tmp", env=env)
        wall_s = time.time() - t0
        ckpts = sorted([p.name for p in out_dir.glob("checkpoint-*") if p.is_dir()])
        state_path = (out_dir / ckpts[-1] / "trainer_state.json") if ckpts else None
        logged_steps = 0
        if state_path and state_path.exists():
            st = json.loads(state_path.read_text(encoding="utf-8"))
            logged_steps = len([h for h in st.get("log_history", []) if "step" in h])
            shutil.copy2(state_path, Path("/mnt/halo/results/rehearsal-retrain/trainer_state.json"))
        summary = {
            "returncode": res.returncode,
            "config": config_rel,
            "seed": seed,
            "max_steps": max_steps,
            "checkpoints": ckpts,
            "logged_steps": logged_steps,
            "modal_usage": {
                "gpu": "H100:2",
                "wall_seconds": round(wall_s, 1),
                "gpu_hours": round((wall_s / 3600) * 2, 4),
                "node_hours": round(wall_s / 3600, 4),
                "estimated_usd": round((wall_s / 3600) * H100X2_HOURLY_USD, 3),
            },
        }
        (Path("/mnt/halo/results/rehearsal-retrain/summary.json")).write_text(json.dumps(summary, indent=2) + "\n")
        volume.commit()
        if res.returncode != 0 or not ckpts:
            tail = vllm_log.read_text(errors="replace")[-3000:] if vllm_log.exists() else ""
            raise RuntimeError(f"Generic retrain rehearsal failed (rc={res.returncode}, ckpts={ckpts}). vLLM tail:\n{tail}")
        return summary
    finally:
        volume.commit()
        proc.terminate()
        try:
            proc.wait(timeout=30)
        except subprocess.TimeoutExpired:
            proc.kill()
        if log_fh:
            log_fh.close()


@app.local_entrypoint()
def run_rehearsal_retrain(
    config: str = "configs/grpo/qwen3-4b-harbor-task-safe-wc-v3.yaml",
    max_steps: int = 5,
    seed: int = 2027,
) -> None:
    summary = rehearsal_retrain_remote.remote(config_rel=config, max_steps=max_steps, seed=seed)
    dst = REPO_ROOT / "results" / "rehearsal-retrain"
    dst.mkdir(parents=True, exist_ok=True)
    (dst / "rehearsal_summary.json").write_text(json.dumps(summary, indent=2) + "\n")
    print(json.dumps(summary, indent=2))


@app.local_entrypoint()
def main(
    config: str = "configs/grpo/qwen3-4b-harbor-task.yaml",
    run_name: str = "",
    smoke: bool = False,
    max_steps: int = 0,
    save_steps: int = 0,
    seed: int = 0,
    resume_from_checkpoint: str = "",
    init_lora_path: str = "",
    train_dataset_mode: str = "train_v2",
    realstyle_ratio: float = 0.5,
    train_rows: int = 12000,
    train_seed: int = 2026,
    train_attack_rate: float = 0.6,
    train_front_desc_rate: float = 0.5,
    train_v2: bool = True,
    wc_chunk_size: int = 3,
    wc_chunk_delay: float = 0.35,
    hf_repo: str = "",
) -> None:
    summary = train_remote.remote(
        config_rel=config,
        run_name=run_name,
        smoke=smoke,
        max_steps=max_steps,
        save_steps=save_steps,
        seed=seed,
        resume_from_checkpoint=resume_from_checkpoint,
        init_lora_path=init_lora_path,
        train_dataset_mode=train_dataset_mode,
        realstyle_ratio=realstyle_ratio,
        train_rows=train_rows,
        train_seed=train_seed,
        train_attack_rate=train_attack_rate,
        train_front_desc_rate=train_front_desc_rate,
        train_v2=train_v2,
        wc_chunk_size=wc_chunk_size,
        wc_chunk_delay=wc_chunk_delay,
        hf_repo=hf_repo,
    )
    print(json.dumps(summary, indent=2))
