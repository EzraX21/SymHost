"""DeepSeek Harness (dsh) collector (zstd-compressed session JSONL).

Scans ``$DSH_HOME/sessions/**/session.v*.jsonl.zstd`` (default ``~/.dsh``).
Each ``assistant/message`` event carries exact per-call usage:
``usage = {inputTokens, outputTokens, cacheReadTokens, cacheWriteTokens, totalTokens}``
where ``totalTokens == inputTokens + outputTokens + cacheReadTokens + cacheWriteTokens``
(``inputTokens`` is already uncached input, so the four buckets map 1:1 with no splitting).

Key invariants:
1. Deduplicates replayed ``assistant/message`` records by ``message.id`` (resume/replay
   emits the same id twice with identical usage).
2. Falls back gracefully (``available=False`` / zero files) when dsh is not installed,
   or when no zstd decoder is available on the host.
3. Session files may be plain ``.jsonl`` (used by tests) or ``.jsonl.zstd``.
"""
from __future__ import annotations

import datetime as dt
import json
import os
import shutil
import socket
import subprocess
from pathlib import Path
from typing import Any, Iterator

from collectors import (
    CollectorResult,
    DEFAULT_TZ,
    UsageEvent,
    as_dict,
    safe_nonneg_int,
    safe_parse_timestamp,
    safe_str,
)

CLOUD_MODEL_PREFIXES = ("claude", "gpt", "o1", "o3", "o4", "gemini", "codex", "chatgpt", "gemma")


def classify_dsh_model(model: Any, provider: Any = None) -> tuple[str, str]:
    """Return (normalized_model, deployment) where deployment is 'cloud' or 'local_oss'."""
    m = safe_str(model)
    low = m.lower()
    if low.startswith(CLOUD_MODEL_PREFIXES):
        return m, "cloud"
    if not m:
        return "deepseek-flash", "local_oss"
    return m, "local_oss"


def _iter_session_lines(fp: Path) -> Iterator[str]:
    """Yield text lines from a dsh session file (plain .jsonl or .jsonl.zstd)."""
    if not fp.name.lower().endswith(".zstd"):
        with fp.open("r", encoding="utf-8", errors="ignore") as fh:
            for line in fh:
                yield line
        return

    try:
        from compression import zstd as _std_zstd  # type: ignore  # Python 3.14+

        with fp.open("rb") as raw:
            with _std_zstd.ZstdFile(raw, "rb") as reader:
                import io

                text_stream = io.TextIOWrapper(reader, encoding="utf-8", errors="ignore")
                for line in text_stream:
                    yield line
        return
    except ImportError:
        pass

    try:
        import io

        import zstandard  # type: ignore

        with fp.open("rb") as raw:
            dctx = zstandard.ZstdDecompressor()
            with dctx.stream_reader(raw) as reader:
                text_stream = io.TextIOWrapper(reader, encoding="utf-8", errors="ignore")
                for line in text_stream:
                    yield line
        return
    except ImportError:
        pass

    zstd_bin = shutil.which("zstd")
    if not zstd_bin:
        raise OSError("zstd decoder unavailable")
    proc = subprocess.Popen(
        [zstd_bin, "-dc", str(fp)],
        stdout=subprocess.PIPE,
        stderr=subprocess.DEVNULL,
        text=True,
        encoding="utf-8",
        errors="ignore",
    )
    try:
        assert proc.stdout is not None
        for line in proc.stdout:
            yield line
    finally:
        try:
            if proc.stdout is not None:
                proc.stdout.close()
        except Exception:
            pass
        try:
            proc.wait(timeout=2)
        except Exception:
            try:
                proc.kill()
            except Exception:
                pass


def _dsh_sessions_dir(root: Path) -> Path:
    sessions = root / "sessions"
    try:
        if sessions.is_dir():
            return sessions
    except OSError:
        pass
    return root


def collect_dsh(
    dsh_dir: Path | str | None = None,
    *,
    start_dt: dt.datetime | None = None,
    end_dt: dt.datetime | None = None,
    skip_sessions: set[str] | None = None,
    tz: dt.timezone = DEFAULT_TZ,
    host_label: str | None = None,
) -> CollectorResult:
    """Scan DeepSeek Harness (dsh) zstd-compressed session logs for token usage."""
    env_home = safe_str(os.environ.get("DSH_HOME"))
    root = Path(dsh_dir or env_home or (Path.home() / ".dsh")).expanduser()
    host = host_label or socket.gethostname() or "local"

    try:
        if not root.exists():
            return CollectorResult(
                source="dsh",
                available=False,
                diagnostics={"dsh_dir": str(root), "reason": "directory_not_found"},
            )
    except OSError as exc:
        return CollectorResult(
            source="dsh",
            available=False,
            diagnostics={"dsh_dir": str(root), "error": str(exc)},
        )

    sessions_dir = _dsh_sessions_dir(root)
    skip = set(skip_sessions or ())
    events: list[UsageEvent] = []
    counted_sessions: set[str] = set()
    skipped_gateway: set[str] = set()
    seen_message_ids: set[str] = set()
    deduplicated = 0
    files_scanned = 0
    unreadable_files = 0

    def _on_walk_err(_err: OSError) -> None:
        nonlocal unreadable_files
        unreadable_files += 1

    for dirpath, _, filenames in os.walk(str(sessions_dir), onerror=_on_walk_err):
        for fn in sorted(filenames):
            low = fn.lower()
            if not (low.endswith(".jsonl.zstd") or low.endswith(".jsonl")):
                continue
            fp = Path(dirpath) / fn
            try:
                st = fp.stat()
            except OSError:
                unreadable_files += 1
                continue
            # Append-only logs: an untouched file cannot contain events inside [start_dt, ...).
            if start_dt is not None and st.st_mtime < start_dt.timestamp() - 3600:
                continue

            files_scanned += 1
            sid = fp.parent.name
            if sid in skip:
                skipped_gateway.add(sid)
                continue
            cwd = ""
            model = ""
            provider = ""
            file_events: list[UsageEvent] = []
            session_skipped = False

            try:
                for line in _iter_session_lines(fp):
                    if not line or line[0] != "{":
                        continue
                    try:
                        rec = json.loads(line)
                    except (ValueError, TypeError, RecursionError):
                        continue
                    if not isinstance(rec, dict):
                        continue

                    rec_type = safe_str(rec.get("type"))
                    data = as_dict(rec.get("data"))

                    if rec_type == "session":
                        meta_id = safe_str(rec.get("id")) or safe_str(data.get("id"))
                        if meta_id:
                            sid = meta_id
                        meta_cwd = safe_str(rec.get("cwd")) or safe_str(data.get("cwd"))
                        if meta_cwd:
                            cwd = meta_cwd
                        if sid in skip:
                            skipped_gateway.add(sid)
                            session_skipped = True
                            break
                        continue

                    if rec_type != "assistant/message":
                        continue

                    usage = as_dict(data.get("usage"))
                    if not usage:
                        continue
                    msg = as_dict(data.get("message"))
                    msg_id = safe_str(msg.get("id"))
                    if msg_id:
                        if msg_id in seen_message_ids:
                            deduplicated += 1
                            continue
                        seen_message_ids.add(msg_id)

                    src = as_dict(msg.get("source"))
                    mdl = safe_str(src.get("model"))
                    if mdl and not model:
                        model = mdl
                    prov = safe_str(src.get("provider"))
                    if prov and not provider:
                        provider = prov
                    if not mdl:
                        replay = as_dict(as_dict(src.get("replayState")).get("response"))
                        mdl = safe_str(replay.get("responseModel")) or model

                    stamp = safe_parse_timestamp(rec.get("time"), st.st_mtime, tz)
                    if stamp is None:
                        continue
                    if start_dt is not None and stamp < start_dt:
                        continue
                    if end_dt is not None and stamp >= end_dt:
                        continue

                    inp = safe_nonneg_int(usage.get("inputTokens"))
                    out_tok = safe_nonneg_int(usage.get("outputTokens"))
                    cache_read = safe_nonneg_int(usage.get("cacheReadTokens"))
                    cache_write = safe_nonneg_int(usage.get("cacheWriteTokens"))
                    if inp + out_tok + cache_read + cache_write <= 0:
                        continue

                    norm_model, deployment = classify_dsh_model(
                        mdl or model or "deepseek-flash", prov or provider
                    )
                    file_events.append(
                        UsageEvent(
                            source="dsh",
                            host=host,
                            day=stamp.date().isoformat(),
                            timestamp_iso=stamp.isoformat(),
                            model=norm_model,
                            session_id=sid,
                            project=cwd,
                            deployment=deployment,
                            input_tokens=inp,
                            output_tokens=out_tok,
                            cache_write_5m_tokens=cache_write,
                            cache_write_1h_tokens=0,
                            cache_read_tokens=cache_read,
                            requests=1,
                        )
                    )
            except OSError:
                unreadable_files += 1
                continue

            if session_skipped:
                continue
            if file_events:
                counted_sessions.add(sid)
                for ev in file_events:
                    ev.session_id = sid
                events.extend(file_events)

    return CollectorResult(
        source="dsh",
        available=True,
        events=events,
        counted_sessions=counted_sessions,
        gateway_sessions=skipped_gateway,
        skipped_gateway_sessions=len(skipped_gateway),
        deduplicated_records=deduplicated,
        files_scanned=files_scanned,
        diagnostics={
            "dsh_dir": str(root),
            "unreadable_files": unreadable_files,
        },
    )
