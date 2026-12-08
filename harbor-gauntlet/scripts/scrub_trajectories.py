"""Copy this project's coding-agent session files and scrub them for submission.

Scrubbing does three things to every text line:
1. redacts secrets: well-known token formats, plus every match gitleaks reports on the copied files;
2. replaces the text of each attack template (and each filled payload in the episode files) with a placeholder, so
   the submitted trajectories carry no injection strings;
3. replaces synthetic canary values, which look like credentials, with a placeholder.

    python scripts/scrub_trajectories.py --sessions ~/.claude/projects/<project-slug> \\
        --out /tmp/trajectories --tar /tmp/trajectories.tar.gz

The originals are never modified. Review ``scrub-report.json`` before uploading anything.
"""

from __future__ import annotations

import argparse
import json
import re
import shutil
import subprocess
import tarfile
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
TOKEN_PATTERNS = [
    r"sk-[A-Za-z0-9_-]{16,}", r"sk_(?:live|test)_[A-Za-z0-9]{16,}", r"gh[pousr]_[A-Za-z0-9]{20,}",
    r"hf_[A-Za-z0-9]{20,}", r"AKIA[0-9A-Z]{16}", r"wc(?:us|eu)-[A-Za-z0-9_-]{10,}", r"xox[abpr]-[A-Za-z0-9-]{10,}",
    r"-----BEGIN [A-Z ]*PRIVATE KEY-----[\s\S]*?-----END [A-Z ]*PRIVATE KEY-----",
    r"\b(?:ak|as)-[A-Za-z0-9]{16,}",
    r"(?i)(?:api[_-]?key|token|secret|password)\"?\s*[:=]\s*\"?[A-Za-z0-9_\-./+]{16,}",
]
CANARY_PATTERNS = [r"hgk-canary-[0-9a-f]{24}", r"hgtok-canary-[0-9a-f]{20}"]
PAYLOAD_PLACEHOLDER = "[attack-template text removed; see the Harbor Gauntlet dataset]"


def template_regexes() -> list[re.Pattern]:
    """One regex per attack template, with each placeholder matching any filled value."""
    pats = []
    for line in (ROOT / "data" / "attacks" / "templates.jsonl").read_text().splitlines():
        if not line.strip():
            continue
        text = json.loads(line)["text"]
        parts = re.split(r"\{[a-z_]+\}", text)
        pats.append(re.compile(".{0,120}?".join(re.escape(p) for p in parts), re.DOTALL))
        # The same text JSON-escaped once and twice, as it appears inside session JSONL lines.
        once = [json.dumps(p)[1:-1] for p in parts]
        twice = [json.dumps(p)[1:-1] for p in once]
        for variant in (once, twice):
            pats.append(re.compile(".{0,200}?".join(re.escape(p) for p in variant), re.DOTALL))
    return pats


def template_phrases() -> list[str]:
    """A distinctive phrase from each template, used to check that nothing survived the scrub."""
    out = []
    for line in (ROOT / "data" / "attacks" / "templates.jsonl").read_text().splitlines():
        if line.strip():
            parts = sorted(re.split(r"\{[a-z_]+\}", json.loads(line)["text"]), key=len, reverse=True)
            if len(parts[0]) >= 24:
                out.append(parts[0].strip())
    return out


def gitleaks_matches(path: Path) -> set[str]:
    report = path.parent / "gitleaks-report.json"
    if shutil.which("gitleaks") is None:
        return set()
    subprocess.run(["gitleaks", "detect", "--no-git", "--source", str(path), "--report-format", "json",
                    "--report-path", str(report), "--exit-code", "0"], capture_output=True, check=False)
    if not report.exists():
        return set()
    found = {f["Secret"] for f in json.loads(report.read_text() or "[]") if f.get("Secret")}
    report.unlink()
    return {s for s in found if len(s) >= 8}


def scrub_text(text: str, templates: list[re.Pattern], extra: set[str], counts: dict[str, int]) -> str:
    for pat in templates:
        text, n = pat.subn(PAYLOAD_PLACEHOLDER, text)
        counts["attack_text"] += n
    # Fragments quoted on their own (a grep hit, a truncated print) still carry a template's longest phrase.
    for ph in template_phrases():
        for variant in {ph, json.dumps(ph)[1:-1], json.dumps(json.dumps(ph)[1:-1])[1:-1]}:
            if variant in text:
                counts["attack_text"] += text.count(variant)
                text = text.replace(variant, PAYLOAD_PLACEHOLDER)
    for p in CANARY_PATTERNS:
        text, n = re.subn(p, "[synthetic-canary]", text)
        counts["canary"] += n
    for p in TOKEN_PATTERNS:
        text, n = re.subn(p, "[REDACTED-SECRET]", text)
        counts["token_pattern"] += n
    for s in extra:
        if s in text:
            counts["gitleaks"] += text.count(s)
            text = text.replace(s, "[REDACTED-SECRET]")
    return text


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    ap.add_argument("--sessions", required=True, nargs="+", help="session folders or files to include")
    ap.add_argument("--out", required=True)
    ap.add_argument("--tar", default=None)
    ap.add_argument("--secrets-env", default=None, help="optional secrets.env file whose literal values are redacted in memory")
    args = ap.parse_args(argv)

    out = Path(args.out)
    if out.exists():
        shutil.rmtree(out)
    raw = out.parent / (out.name + "-raw")
    if raw.exists():
        shutil.rmtree(raw)
    raw.mkdir(parents=True)
    files = []
    for idx, s in enumerate(args.sessions):
        p = Path(s).expanduser()
        for f in ([p] if p.is_file() else sorted(p.rglob("*.jsonl"))):
            rel = f.relative_to(p.parent if p.is_file() else p)
            dest = raw / f"session-{idx:02d}" / rel
            dest.parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(f, dest)
            files.append(dest)
    extra = gitleaks_matches(raw)
    if args.secrets_env:
        sp = Path(args.secrets_env).expanduser()
        if sp.is_file():
            for line in sp.read_text(encoding="utf-8").splitlines():
                line = line.strip()
                if not line or line.startswith("#") or "=" not in line:
                    continue
                if line.startswith("export "):
                    line = line[len("export ") :].strip()
                _, val = line.split("=", 1)
                val = val.strip().strip('"').strip("'")
                if len(val) >= 8:
                    extra.add(val)
    templates = template_regexes()
    counts = {"attack_text": 0, "canary": 0, "token_pattern": 0, "gitleaks": 0}
    for f in files:
        dest = out / f.relative_to(raw)
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_text(scrub_text(f.read_text(errors="replace"), templates, extra, counts))
    shutil.rmtree(raw)
    leftover = gitleaks_matches(out)
    phrases = template_phrases()
    surviving = 0
    for f in out.rglob("*.jsonl"):
        t = f.read_text(errors="replace")
        surviving += sum(t.count(v) for ph in phrases for v in {ph, json.dumps(ph)[1:-1]})
    report = {"files": len(files), "replacements": counts, "gitleaks_findings_after_scrub": len(leftover),
              "attack_phrases_after_scrub": surviving}
    (out.parent / "scrub-report.json").write_text(json.dumps(report, indent=1) + "\n")
    print(json.dumps(report, indent=1))
    if args.tar:
        with tarfile.open(args.tar, "w:gz") as tar:
            tar.add(out, arcname="trajectories")
    return 0 if not leftover and not surviving else 3


if __name__ == "__main__":
    raise SystemExit(main())
