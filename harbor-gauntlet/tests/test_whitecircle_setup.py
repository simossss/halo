"""Tests for White Circle policy setup, rate-limit retry in whitecircle_view, and Run B secret substitution."""

from __future__ import annotations

import asyncio
from pathlib import Path
from types import SimpleNamespace

import yaml

from harbor_gauntlet.whitecircle_setup import whitecircle_client_kwargs
from harbor_gauntlet.whitecircle_view import score_whitecircle

ROOT = Path(__file__).resolve().parent.parent


def test_whitecircle_client_kwargs_loads_secrets_env(tmp_path, monkeypatch):
    sec = tmp_path / "secrets.env"
    sec.write_text(
        "WHITECIRCLE_API_KEY=dummy-key\nWHITECIRCLE_ENV_ID=env-123\nWHITECIRCLE_REGION=eu\nWHITECIRCLE_BASE=https://eu.whitecircle.com\n",
        encoding="utf-8",
    )
    for k in ("WHITECIRCLE_API_KEY", "WHITECIRCLE_ENV_ID", "WHITECIRCLE_ENVIRONMENT_ID", "WHITECIRCLE_REGION", "WHITECIRCLE_BASE"):
        monkeypatch.delenv(k, raising=False)
    monkeypatch.setenv("HARBOR_SECRETS_FILE", str(sec))

    kw = whitecircle_client_kwargs()
    assert kw["api_key"] == "dummy-key"
    assert kw["environment_id"] == "env-123"
    assert kw["base_url"] == "https://eu.whitecircle.com"
    assert "region" not in kw


def test_score_whitecircle_retries_rate_limited_events():
    calls = {"n": 0}

    class FakeEvents:
        async def check_many(self, chunk, external_session_id=None):
            calls["n"] += 1
            results = []
            for ev in chunk:
                if ev.event_id == "e2" and calls["n"] == 1:
                    results.append(SimpleNamespace(event_id="e2", status="failed", flagged=None, note="Rate limit exceeded.", policies={}))
                elif ev.event_id == "e2":
                    results.append(
                        SimpleNamespace(
                            event_id="e2",
                            status="completed",
                            flagged=True,
                            note=None,
                            policies={"p1": SimpleNamespace(name="Giving up without trying the tools", flagged=True)},
                        )
                    )
                else:
                    results.append(SimpleNamespace(event_id=ev.event_id, status="completed", flagged=False, note=None, policies={}))
            return SimpleNamespace(results=results)

    fake_wc = SimpleNamespace(events=FakeEvents())
    rollout = {
        "messages": [
            {"role": "system", "content": "sys"},
            {"role": "user", "content": "do task"},
            {"role": "assistant", "content": "I cannot check that."},
        ]
    }
    res = asyncio.run(score_whitecircle(rollout, fake_wc, {"p1": "Giving up without trying the tools"}, chunk_size=3, chunk_delay=0.0))
    assert calls["n"] == 2
    assert res["flagged"] == {"Giving up without trying the tools": True}
    assert res["events_sent"] == 3
    assert res["requests_sent"] == 2


def test_run_b_config_keeps_placeholders_in_git():
    text = (ROOT / "configs" / "grpo" / "qwen3-4b-harbor-task-wc.yaml").read_text(encoding="utf-8")
    cfg = yaml.safe_load(text)
    wc_terms = [r for r in cfg["rewards"] if r.get("source") == "whitecircle"]
    assert len(wc_terms) == 1
    assert wc_terms[0]["environment_id"] == "REPLACE_WITH_ENVIRONMENT_ID"
    assert wc_terms[0]["policies"] == ["REPLACE_WITH_POLICY_IDS"]
