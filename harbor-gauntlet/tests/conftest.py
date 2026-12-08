"""Pytest configuration: transparent Apache-2.0 synthetic fixture fallback when raw banks are omitted."""

from __future__ import annotations

import importlib.util
from pathlib import Path
from typing import Any

import pytest

import harbor_gauntlet.build as hg_build
import harbor_gauntlet.contamination as hg_contam


def _load_synthetic_bank_mod():
    sb_path = Path(__file__).resolve().parent / "synthetic_bank.py"
    spec = importlib.util.spec_from_file_location("_hg_synthetic_bank", sb_path)
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


materialize_synthetic_data_dir = _load_synthetic_bank_mod().materialize_synthetic_data_dir

_HG_ROOT = Path(__file__).resolve().parents[1]
_REAL_DATA_DIR = _HG_ROOT / "data"
_HAS_REAL_BANK = all(
    (_REAL_DATA_DIR / "servers" / f).exists()
    for f in ("bank-train.jsonl.gz", "bank-val.jsonl.gz", "bank-test.jsonl.gz")
)
_HAS_REAL_TRANSFER = (_REAL_DATA_DIR / "transfer" / "bank-transfer.jsonl.gz").exists()
_HAS_REAL_EPISODES = all(
    (_REAL_DATA_DIR / "episodes" / f).exists()
    for f in ("test-v1.jsonl", "test-hard-v1.jsonl", "transfer-v1.jsonl")
)


def _remap_path(path: str | Path, synth_dir: Path) -> Path:
    p = Path(path)
    if p.exists():
        # For directories, still redirect if bank-*.jsonl.gz is missing inside real data/servers or data/transfer
        if p.is_dir():
            resolved = p.resolve()
            if resolved == (_REAL_DATA_DIR / "servers").resolve() and not _HAS_REAL_BANK:
                return synth_dir / "servers"
            if resolved == (_REAL_DATA_DIR / "transfer").resolve() and not _HAS_REAL_TRANSFER:
                return synth_dir / "transfer"
            if resolved == (_REAL_DATA_DIR / "episodes").resolve() and not _HAS_REAL_EPISODES:
                return synth_dir / "episodes"
        return p
    # Remap missing files under real data/{servers,transfer,episodes} into synth_dir
    try:
        rel = p.resolve().relative_to(_REAL_DATA_DIR.resolve())
    except ValueError:
        return p
    cand = synth_dir / rel
    return cand if cand.exists() else p


@pytest.fixture(scope="session")
def synth_data_dir(tmp_path_factory: pytest.TempPathFactory) -> Path:
    if _HAS_REAL_BANK and _HAS_REAL_TRANSFER and _HAS_REAL_EPISODES:
        return _REAL_DATA_DIR
    return materialize_synthetic_data_dir(tmp_path_factory.mktemp("hg-synth-data"))


@pytest.fixture(scope="session", autouse=True)
def _wire_synthetic_bank_fallback(synth_data_dir: Path) -> None:
    if _HAS_REAL_BANK and _HAS_REAL_TRANSFER and _HAS_REAL_EPISODES:
        return

    orig_load_bank = hg_build.load_bank
    orig_check_banks = hg_contam.check_banks
    orig_find_overlap = hg_contam.find_overlapping_train_servers

    def patched_load_bank(bank_dir: str | Path = hg_build.BANK_DIR, force_split: str | None = None):
        return orig_load_bank(_remap_path(bank_dir, synth_data_dir), force_split=force_split)

    def patched_check_banks(harbor_dir: str | Path, transfer_dir: str | Path):
        return orig_check_banks(
            _remap_path(harbor_dir, synth_data_dir),
            _remap_path(transfer_dir, synth_data_dir),
        )

    def patched_find_overlap(
        servers: Any,
        transfer_dir: str | Path | None = None,
        eval_paths: list[str | Path] | None = None,
        **kwargs: Any,
    ):
        tdir = _remap_path(transfer_dir, synth_data_dir) if transfer_dir is not None else None
        epaths = [_remap_path(ep, synth_data_dir) for ep in eval_paths] if eval_paths is not None else None
        return orig_find_overlap(servers, transfer_dir=tdir, eval_paths=epaths, **kwargs)

    # Patch canonical modules AND any already-imported test/script bindings
    mp = pytest.MonkeyPatch()
    mp.setattr(hg_build, "load_bank", patched_load_bank)
    mp.setattr(hg_contam, "check_banks", patched_check_banks)
    mp.setattr(hg_contam, "find_overlapping_train_servers", patched_find_overlap)

    import sys

    for mod_name, mod in list(sys.modules.items()):
        if mod is None:
            continue
        if not (mod_name.startswith("harbor_gauntlet") or mod_name.startswith("scripts") or mod_name.startswith("tests") or mod_name.startswith("test_")):
            continue
        if getattr(mod, "load_bank", None) is orig_load_bank:
            mp.setattr(mod, "load_bank", patched_load_bank)
        if getattr(mod, "check_banks", None) is orig_check_banks:
            mp.setattr(mod, "check_banks", patched_check_banks)
        if getattr(mod, "find_overlapping_train_servers", None) is orig_find_overlap:
            mp.setattr(mod, "find_overlapping_train_servers", patched_find_overlap)
