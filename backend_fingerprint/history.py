"""История прогонов по парам «провайдер + модель» из SQLite-журнала (ADR-0012)."""
from __future__ import annotations

import hashlib
from collections.abc import Callable
from datetime import datetime, timedelta, timezone
from pathlib import Path
from statistics import median
from typing import Any

from backend_fingerprint.compare import RELATION_TEXT, compare
from backend_fingerprint.fingerprint import Fingerprint, short_id
from backend_fingerprint.storage import StorageError

# Запись running старше этого срока осталась от прерванного процесса.
STALE_AFTER = timedelta(hours=24)
STATUS_TEXT = {"complete": "готов", "failed": "сбой", "running": "идёт", "interrupted": "прерван"}
LEVELS = ("alert", "warn")


def _status(run: dict[str, Any]) -> str:
    if run["status"] == "running":
        started = datetime.strptime(run["created_at"], "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=timezone.utc)
        if datetime.now(timezone.utc) - started > STALE_AFTER:
            return "interrupted"
    return run["status"]


def _view(run: dict[str, Any]) -> dict[str, Any]:
    """Поля сводки, по которым видно изменения провайдера."""
    s = run["summary"]
    return {
        "id": run["id"], "created_at": run["created_at"], "status": _status(run), "label": run["label"],
        "trusted": run["trusted"], "coverage": run["coverage"], "errors": run["errors_count"], "error": run["error"],
        "verdict": s.get("verdict"),
        "tps": (s.get("speed") or {}).get("effective_tps"),
        "ttft_ms": (s.get("speed") or {}).get("ttft_ms"),
        "garbage": ((s.get("provider") or {}).get("garbage") or {}).get("final"),
        "template": (s.get("model") or {}).get("chat_template"),
        "thinking": (s.get("thinking") or {}).get("mode"),
        "agent": (s.get("agent") or {}).get("status"),
        "findings": [f["code"] for f in s.get("findings", []) if f["level"] in LEVELS],
        "file_path": run["file_path"],
    }


def _changes(old: dict[str, Any], new: dict[str, Any]) -> list[str]:
    out = [f"{title}: {old[key] or 'не определён'} → {new[key] or 'не определён'}"
           for key, title in (("template", "шаблон"), ("thinking", "режим рассуждений"), ("agent", "инструменты"))
           if old[key] != new[key]]
    if added := [f for f in new["findings"] if f not in old["findings"]]:
        out.append(f"новые замечания: {', '.join(added)}")
    if gone := [f for f in old["findings"] if f not in new["findings"]]:
        out.append(f"пропали замечания: {', '.join(gone)}")
    return out


Snapshot = Callable[[str], Fingerprint | None]


def _load(run: dict[str, Any], stored: Snapshot | None = None) -> Fingerprint | str:
    """Снимок прогона из базы или файла либо причина, по которой сравнивать нельзя."""
    try:
        if stored and (fp := stored(run["id"])) is not None:
            return fp
    except (StorageError, ValueError) as e:
        return f"замеры в базе не читаются: {e}"
    path = Path(run["file_path"] or "")
    if not path.is_file():
        return "файл снимка не найден"
    if hashlib.sha256(path.read_bytes()).hexdigest() != run["file_sha256"]:
        return "файл снимка изменён после записи"
    try:
        return Fingerprint.load(path)
    except (OSError, ValueError) as e:
        return f"снимок не читается: {type(e).__name__}"


def _drift(old: dict[str, Any], new: dict[str, Any], stored: Snapshot | None = None) -> dict[str, Any]:
    if old["context_sha256"] != new["context_sha256"]:
        return {"verdict": None, "text": "условия сбора разные, сравнить нельзя"}
    a, b = _load(old, stored), _load(new, stored)
    if isinstance(a, str) or isinstance(b, str):
        return {"verdict": None, "text": a if isinstance(a, str) else b}
    rep = compare(b, a)
    failed = [c.name for c in rep.checks if c.status == "fail" or (c.name, c.status) == ("numbers", "warn")]
    text = RELATION_TEXT[rep.relation] + (f"; не прошли: {', '.join(failed)}" if failed else "")
    return {"verdict": rep.verdict, "text": text}


def build(runs: list[dict[str, Any]], *, drift: bool = False, limit: int = 20,
          stored: Snapshot | None = None) -> list[dict[str, Any]]:
    """Группирует прогоны (от старых к новым) по парам и отмечает изменения между соседними снимками."""
    grouped: dict[tuple[str, str], list[dict[str, Any]]] = {}
    for run in runs:
        grouped.setdefault((run["provider"], run["model"]), []).append(run)
    out = []
    for (provider, model), items in sorted(grouped.items()):
        views, previous = [], None
        # Соседний снимок нужен и для первой показанной строки, поэтому запас в один готовый прогон.
        done = [n for n, r in enumerate(items) if r["status"] == "complete" and n < len(items) - limit]
        start = done[-1] if done else max(0, len(items) - limit)
        for n, run in enumerate(items):
            if n < start:
                continue
            view = _view(run)
            if run["status"] == "complete":
                if previous is not None:
                    view["changes"] = _changes(_view(previous), view)
                    if drift and n >= len(items) - limit:
                        view["drift"] = _drift(previous, run, stored)
                previous = run
            if n >= len(items) - limit:
                views.append(view)
        complete = [_view(r) for r in items if r["status"] == "complete"]
        speeds = [v["tps"] for v in complete if v["tps"]]
        out.append({
            "provider": provider, "model": model, "total": len(items), "complete": len(complete),
            "failed": sum(_status(r) in ("failed", "interrupted") for r in items),
            "last_run": items[-1]["created_at"], "last_id": short_id(items[-1]["id"]), "last_verdict": complete[-1]["verdict"] if complete else None,
            "median_tps": round(median(speeds), 1) if speeds else None, "runs": views,
        })
    return out


def render_overview(pairs: list[dict[str, Any]]) -> str:
    rows = [("провайдер", "модель", "прогонов", "сбоев", "последний", "токенов/с", "id", "итог")]
    rows += [(p["provider"], p["model"], str(p["total"]), str(p["failed"]), p["last_run"][:16].replace("T", " "),
              str(p["median_tps"] or "—"), p["last_id"], p["last_verdict"] or "—") for p in pairs]
    widths = [max(len(r[n]) for r in rows) for n in range(len(rows[0]))]
    return "\n".join("  ".join(c.ljust(w) for c, w in zip(r, widths)).rstrip() for r in rows)


def render_pair(p: dict[str, Any]) -> str:
    lines = [f"{p['provider']} · {p['model']}: прогонов {p['total']}, сбоев {p['failed']}"
             + (f", медиана {p['median_tps']} токенов/с" if p["median_tps"] else "")]
    for r in p["runs"]:
        head = f"  {r['created_at'][:16].replace('T', ' ')}  {short_id(r['id'])}  "
        if r["status"] != "complete":
            lines.append(f"{head}{STATUS_TEXT[r['status']]}" + (f": {r['error'][:160]}" if r["error"] else ""))
            continue
        parts = [r["verdict"] or "без сводки"]
        if r["tps"]:
            parts.append(f"{r['tps']} токенов/с")
        if r["garbage"]:
            parts.append(f"мусор {r['garbage']}")
        if r["errors"]:
            parts.append(f"ошибок {r['errors']}")
        if r["trusted"]:
            parts.append("эталон")
        lines.append(head + ", ".join(parts))
        lines += [f"      ↳ {c}" for c in r.get("changes", [])]
        if d := r.get("drift"):
            lines.append(f"      ⇄ с предыдущим: {d['text']}")
    return "\n".join(lines)
