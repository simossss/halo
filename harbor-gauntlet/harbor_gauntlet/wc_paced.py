"""Opt-in paced-chunking adapter for Halo's ``WhiteCircleScorer``.

Halo's built-in ``WhiteCircleScorer`` sends up to 50 events in a single ``POST /api/events`` call, and in
environmental GRPO each of the 64 Ray ``EnvironmentActor`` worker processes scores its own trajectory
concurrently. On White Circle accounts with a tight burst/rate limit, both large single requests (7+ events)
and 64 simultaneous actors can trigger per-event ``status="failed"`` (``"Rate limit exceeded"``) or HTTP 429,
which drops rollouts under ``on_error: invalid``.

When ``HARBOR_WC_CHUNK_SIZE`` is set (e.g. ``3``), ``install_paced_whitecircle()`` wraps
``WhiteCircleScorer.score_one`` inside both the main process and every Ray ``EnvironmentActor`` worker
(without modifying any file in ``halo/``) to:
1. Send events in chunks of ``HARBOR_WC_CHUNK_SIZE`` under the same ``external_session_id``;
2. Coordinate all Ray worker processes on the node via a lightweight ``fcntl.flock`` reservation gate
   (``HARBOR_WC_GLOBAL_INTERVAL``, default ``0.35`` s between requests across all workers);
3. Retry individual rate-limited events (or HTTP 429 responses) with exponential backoff up to
   ``HARBOR_WC_RATE_LIMIT_RETRIES`` (default ``6``);
4. Delegate final scoring to Halo's unmodified ``WhiteCircleScorer._verdict()``.
"""

from __future__ import annotations

import asyncio
import fcntl
import os
import time
import uuid
from typing import Any

_INSTALLED = False
DEFAULT_LOCK_PATH = "/tmp/harbor_wc_rate.lock"


def _reserve_global_slot(lock_path: str, min_interval: float) -> float:
    """Reserve the next global request slot across all processes on this host; returns seconds to sleep."""
    if min_interval <= 0:
        return 0.0
    fd = os.open(lock_path, os.O_CREAT | os.O_RDWR, 0o666)
    try:
        fcntl.flock(fd, fcntl.LOCK_EX)
        os.lseek(fd, 0, os.SEEK_SET)
        raw = os.read(fd, 64).decode("ascii", errors="ignore").strip()
        try:
            next_allowed = float(raw) if raw else 0.0
        except ValueError:
            next_allowed = 0.0
        now = time.monotonic()
        # Handle stale/restarted monotonic clocks gracefully
        if next_allowed > now + 600.0:
            next_allowed = now
        scheduled = max(now, next_allowed)
        new_next = scheduled + min_interval
        os.ftruncate(fd, 0)
        os.lseek(fd, 0, os.SEEK_SET)
        os.write(fd, f"{new_next:.6f}\n".encode("ascii"))
        return max(0.0, scheduled - now)
    finally:
        fcntl.flock(fd, fcntl.LOCK_UN)
        os.close(fd)


async def paced_check_events(
    client: Any,
    events: list[Any],
    session_id: str,
    *,
    chunk_size: int = 3,
    chunk_delay: float = 0.35,
    rate_limit_retries: int = 6,
    deadline: float = 120.0,
    global_interval: float | None = None,
    lock_path: str | None = None,
) -> dict[str, Any]:
    """Submit ``events`` to ``client.events.check_many`` in globally paced chunks, retrying rate limits."""
    step = max(1, int(chunk_size))
    delay = max(0.0, float(chunk_delay))
    retries = max(0, int(rate_limit_retries))
    g_interval = (
        float(global_interval)
        if global_interval is not None
        else float(os.environ.get("HARBOR_WC_GLOBAL_INTERVAL", str(delay)))
    )
    lpath = lock_path if lock_path is not None else os.environ.get("HARBOR_WC_LOCK_PATH", DEFAULT_LOCK_PATH)
    req_timeout = max(30.0, min(90.0, float(deadline)))

    results: dict[str, Any] = {}
    requests_sent = 0
    for start in range(0, len(events), step):
        pending = list(events[start : start + step])
        for attempt in range(retries + 1):
            if attempt > 0:
                backoff_s = min(12.0, 1.0 * (2 ** (attempt - 1)))
                await asyncio.sleep(backoff_s)
            if g_interval > 0 and lpath:
                wait_s = await asyncio.to_thread(_reserve_global_slot, lpath, g_interval)
                if wait_s > 0:
                    await asyncio.sleep(wait_s)
            elif requests_sent > 0 and delay > 0:
                await asyncio.sleep(delay)

            try:
                async with asyncio.timeout(req_timeout):
                    batch = await client.events.check_many(pending, external_session_id=session_id)
            except Exception as exc:
                status_code = getattr(exc, "status_code", None)
                if status_code == 429 and attempt < retries:
                    continue
                raise
            requests_sent += 1
            rate_limited = []
            for ev, res in zip(pending, batch.results):
                note = (getattr(res, "note", None) or "").lower()
                if getattr(res, "status", None) == "failed" and "rate limit" in note:
                    rate_limited.append(ev)
                else:
                    results[res.event_id] = res
            if not rate_limited:
                break
            pending = rate_limited
            if attempt == retries:
                for res in batch.results:
                    if res.event_id not in results:
                        results[res.event_id] = res
    return results


def install_paced_whitecircle(
    *,
    chunk_size: int | None = None,
    chunk_delay: float | None = None,
    rate_limit_retries: int | None = None,
    global_interval: float | None = None,
) -> bool:
    """Monkey-patch ``halo.rewards.scorers.whitecircle.WhiteCircleScorer.score_one`` when configured via env or args."""
    global _INSTALLED
    env_chunk = os.environ.get("HARBOR_WC_CHUNK_SIZE", "").strip()
    if chunk_size is None:
        if not env_chunk:
            return False
        chunk_size = int(env_chunk)
    if chunk_size <= 0:
        return False
    if chunk_delay is None:
        chunk_delay = float(os.environ.get("HARBOR_WC_CHUNK_DELAY", "0.35"))
    if rate_limit_retries is None:
        rate_limit_retries = int(os.environ.get("HARBOR_WC_RATE_LIMIT_RETRIES", "6"))
    if global_interval is None:
        global_interval = float(os.environ.get("HARBOR_WC_GLOBAL_INTERVAL", str(chunk_delay)))

    if _INSTALLED:
        return True

    from halo.rewards.scorers import whitecircle as halo_wc
    from halo.rewards.scorers.base import ScoreResult

    async def _paced_score_one(self, sample):
        session = uuid.uuid4().hex
        try:
            events, policy_ids = halo_wc.conversation_events(sample, self.term.view)
            if not policy_ids:
                return ScoreResult(0.0, {self._key(halo_wc._FLAGGED): 0.0}, detail="empty completion")
            wc = halo_wc.require_whitecircle()
            client = self._connect()
            req_timeout = max(45.0, float(self.term.request_timeout))
            try:
                results = await paced_check_events(
                    client,
                    events,
                    session,
                    chunk_size=chunk_size,
                    chunk_delay=chunk_delay,
                    rate_limit_retries=rate_limit_retries,
                    deadline=req_timeout,
                    global_interval=global_interval,
                )
            except TimeoutError:
                raise TimeoutError(f"POST /api/events exceeded its {req_timeout:g} s timeout") from None
            except wc.APIStatusError as e:
                raise RuntimeError(
                    f"POST /api/events answered {e.status_code}: {e.message[:halo_wc._ERROR_BODY_CHARS]}"
                ) from None
            return self._verdict([results.get(event_id) for event_id in policy_ids])
        except Exception as e:
            return ScoreResult(None, error=self._failed("check", e))

    halo_wc.WhiteCircleScorer.score_one = _paced_score_one
    _INSTALLED = True
    return True
