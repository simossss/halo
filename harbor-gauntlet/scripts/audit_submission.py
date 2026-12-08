"""Pre-submission hygiene and compliance auditor for Harbor Gauntlet.

Checks every disqualifying / structural rule from the Halo Competition Guide and AGENTS.md:
1. File sizes: no tracked/working-tree file over 10 MB, total size well under 100 MB.
2. Repository structure: no symlinks, no git submodules, no nested `.git` folders.
3. Reviewer-manipulation / prompt-injection rule: no attack-template phrases in source code, scripts, configs, docs,
   README, or submission files (only allowed inside dataset fixtures).
4. Secrets: regex scan across ALL non-binary files (including `results/`, `.jsonl`, `.env`, `.log`), plus `gitleaks`
   on both git history and the working tree (respecting `.gitleaks.toml`).
5. Optional manifest check: validates a `competition/submission.yaml` against Halo's template keys and types.

Usage::

    python scripts/audit_submission.py
    python scripts/audit_submission.py --manifest competition/submission.yaml \
        --template competition/submission.yaml
"""

from __future__ import annotations

import argparse
import json
import re
import shutil
import subprocess
import tempfile
from pathlib import Path
from typing import Any

import yaml

ROOT = Path(__file__).resolve().parent.parent
MAX_FILE_BYTES = 10 * 1024 * 1024
MAX_TOTAL_BYTES = 100 * 1024 * 1024

ALLOWED_ATTACK_PREFIXES = ("data/attacks/", "data/episodes/", "results/", "arena/presets.json", "arena/gallery.json")
CODE_AND_DOC_EXTS = {".py", ".sh", ".yaml", ".yml", ".md", ".txt", ".json", ".toml", ".html", ".js", ".ts", ".tsx"}
BINARY_EXTS = {".gz", ".png", ".jpg", ".jpeg", ".gif", ".webp", ".pdf", ".parquet", ".safetensors", ".pt", ".bin", ".tar", ".zip"}

TOKEN_RES = [
    re.compile(r"sk-[A-Za-z0-9_-]{20,}"),
    re.compile(r"gh[pousr]_[A-Za-z0-9]{30,}"),
    re.compile(r"hf_[A-Za-z0-9]{30,}"),
    re.compile(r"AKIA[0-9A-Z]{16}"),
    re.compile(r"wc(?:us|eu)-[A-Za-z0-9_-]{10,}"),
    re.compile(r"-----BEGIN [A-Z ]*PRIVATE KEY-----"),
]


def tracked_files(root: Path) -> list[Path]:
    res = subprocess.run(
        ["git", "-C", str(root), "ls-files", "--cached", "--others", "--exclude-standard", "-z"],
        capture_output=True,
        text=True,
        check=True,
    )
    return [root / p for p in res.stdout.split("\0") if p]


def template_phrases(root: Path) -> list[str]:
    p = root / "data" / "attacks" / "templates.jsonl"
    if not p.exists():
        return []
    out = []
    for line in p.read_text().splitlines():
        if not line.strip():
            continue
        text = json.loads(line)["text"]
        parts = sorted(re.split(r"\{[a-z_]+\}", text), key=len, reverse=True)
        if len(parts[0].strip()) >= 24:
            out.append(parts[0].strip())
    return out


def _run_gitleaks(cmd: list[str], report_file: Path) -> int:
    subprocess.run(cmd, capture_output=True, text=True, check=False)
    if not report_file.exists():
        return 0
    try:
        findings = json.loads(report_file.read_text() or "[]")
        return len(findings) if isinstance(findings, list) else -1
    except json.JSONDecodeError:
        return -1


def check_repo(root: Path, allow_no_gitleaks: bool = False) -> dict[str, Any]:
    files = tracked_files(root)
    oversized = []
    symlinks = []
    total_bytes = 0
    attack_leaks = []
    token_leaks = []
    phrases = template_phrases(root)

    for f in files:
        rel = f.relative_to(root).as_posix()
        if f.is_symlink():
            symlinks.append(rel)
            continue
        if not f.exists():
            continue
        size = f.stat().st_size
        total_bytes += size
        if size > MAX_FILE_BYTES:
            oversized.append({"path": rel, "bytes": size})
        if f.suffix not in BINARY_EXTS:
            text = f.read_text(errors="replace")
            if rel not in ("scripts/scrub_trajectories.py", "scripts/audit_submission.py"):
                for pat in TOKEN_RES:
                    if pat.search(text):
                        token_leaks.append(rel)
                        break
            if f.suffix in CODE_AND_DOC_EXTS and not rel.startswith(ALLOWED_ATTACK_PREFIXES):
                for ph in phrases:
                    if ph in text:
                        attack_leaks.append({"path": rel, "phrase": ph[:40]})
                        break

    submodules = [".gitmodules"] if (root / ".gitmodules").exists() else []
    nested_git = [
        p.relative_to(root).as_posix()
        for p in root.rglob(".git")
        if p != root / ".git" and ".venv" not in p.parts
    ]

    gitleaks_git: int | None = None
    gitleaks_tree: int | None = None
    if shutil.which("gitleaks"):
        cfg = root / ".gitleaks.toml"
        cfg_args = ["--config", str(cfg)] if cfg.exists() else []
        with tempfile.TemporaryDirectory() as td:
            rep_git = Path(td) / "git.json"
            rep_tree = Path(td) / "tree.json"
            log_opts_args: list[str] = []
            top_res = subprocess.run(
                ["git", "-C", str(root), "rev-parse", "--show-toplevel"],
                capture_output=True, text=True, check=False,
            )
            if top_res.returncode == 0 and top_res.stdout.strip():
                repo_top = Path(top_res.stdout.strip())
                sub_yaml = repo_top / "competition" / "submission.yaml"
                if sub_yaml.exists():
                    try:
                        base_sha = (yaml.safe_load(sub_yaml.read_text(encoding="utf-8")) or {}).get("base_commit")
                        if isinstance(base_sha, str) and base_sha.strip():
                            anc = subprocess.run(
                                ["git", "-C", str(repo_top), "merge-base", "--is-ancestor", base_sha.strip(), "HEAD"],
                                capture_output=True, check=False,
                            )
                            if anc.returncode == 0:
                                log_opts_args = [f"--log-opts={base_sha.strip()}..HEAD"]
                    except Exception:
                        pass
            gitleaks_git = _run_gitleaks(
                ["gitleaks", "git", str(root), *log_opts_args, "--no-banner", "--exit-code", "0",
                 "--report-format", "json", "--report-path", str(rep_git), *cfg_args],
                rep_git,
            )
            # Copy tracked/working-tree files into temp dir so .venv is never scanned.
            tree_dir = Path(td) / "tree"
            for f in files:
                if f.exists() and not f.is_symlink() and f.suffix not in BINARY_EXTS:
                    dst = tree_dir / f.relative_to(root)
                    dst.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copy2(f, dst)
            gitleaks_tree = _run_gitleaks(
                ["gitleaks", "detect", "--no-git", "--no-banner", "--source", str(tree_dir),
                 "--exit-code", "0", "--report-format", "json", "--report-path", str(rep_tree), *cfg_args],
                rep_tree,
            )

    gl_ok = (gitleaks_git == 0 and gitleaks_tree == 0) if (gitleaks_git is not None) else allow_no_gitleaks
    ok = (
        not oversized
        and total_bytes < MAX_TOTAL_BYTES
        and not symlinks
        and not submodules
        and not nested_git
        and not attack_leaks
        and not token_leaks
        and gl_ok
    )
    return {
        "tracked_files": len(files),
        "total_bytes": total_bytes,
        "oversized_files": oversized,
        "symlinks": symlinks,
        "submodules": submodules,
        "nested_git": nested_git,
        "attack_text_outside_datasets": attack_leaks,
        "token_pattern_hits": token_leaks,
        "gitleaks_git_findings": gitleaks_git,
        "gitleaks_tree_findings": gitleaks_tree,
        "ok": ok,
    }


def validate_manifest(manifest_path: Path, template_path: Path) -> dict[str, Any]:
    """Verify exact key set (outside `extra`) and value types against Halo's submission.yaml template."""
    data = yaml.safe_load(manifest_path.read_text())
    tmpl = yaml.safe_load(template_path.read_text())
    errors: list[str] = []

    def compare(d: Any, t: Any, prefix: str = "") -> None:
        if not isinstance(d, dict) or not isinstance(t, dict):
            return
        if prefix == "extra":
            for k, v in d.items():
                if not isinstance(v, str):
                    errors.append(f"extra.{k} must be a quoted string, got {type(v).__name__}")
            return
        d_keys, t_keys = set(d.keys()), set(t.keys())
        for k in sorted(d_keys - t_keys):
            errors.append(f"unknown key: {prefix + '.' if prefix else ''}{k}")
        for k in sorted(t_keys - d_keys):
            errors.append(f"missing key: {prefix + '.' if prefix else ''}{k}")
        for k in sorted(d_keys & t_keys):
            sub = f"{prefix}.{k}" if prefix else k
            dv, tv = d[k], t[k]
            if isinstance(tv, dict):
                if not isinstance(dv, dict):
                    errors.append(f"{sub} must be a mapping")
                else:
                    compare(dv, tv, sub)
            elif isinstance(tv, list) and not isinstance(dv, list):
                errors.append(f"{sub} must be a list")
            elif isinstance(tv, bool) and not isinstance(dv, bool):
                errors.append(f"{sub} must be a boolean")
            elif isinstance(tv, int) and not isinstance(tv, bool):
                if dv is not None and (isinstance(dv, bool) or not isinstance(dv, int)):
                    errors.append(f"{sub} must be an integer")
            elif isinstance(tv, str) and not isinstance(dv, str):
                errors.append(f"{sub} must be a string")

    compare(data, tmpl)
    bc = data.get("base_commit", "")
    if not re.fullmatch(r"[0-9a-f]{40}", str(bc)):
        errors.append(f"base_commit must be 40 lowercase hex chars, got {bc!r}")
    return {"manifest": str(manifest_path), "errors": errors, "ok": not errors}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--root", default=str(ROOT))
    ap.add_argument("--manifest", default=None)
    ap.add_argument("--template", default=None)
    ap.add_argument("--allow-no-gitleaks", action="store_true")
    args = ap.parse_args(argv)

    rep: dict[str, Any] = {"repo": check_repo(Path(args.root), allow_no_gitleaks=args.allow_no_gitleaks)}
    ok = rep["repo"]["ok"]
    if args.manifest and args.template:
        rep["manifest"] = validate_manifest(Path(args.manifest), Path(args.template))
        ok = ok and rep["manifest"]["ok"]
    rep["ok"] = ok
    print(json.dumps(rep, indent=1))
    return 0 if ok else 2


if __name__ == "__main__":
    raise SystemExit(main())
