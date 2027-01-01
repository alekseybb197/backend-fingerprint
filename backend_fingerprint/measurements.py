"""Замеры прогона для базы: только то, что нужно для сравнения моделей (ADR-0018).

Полный снимок хранится в файле JSON. В базу не попадают сценарии с инструментами, тексты ошибок и заметок, отброшенные
ответы числовой пробы и подробности сбора. То, что уже есть в столбцах runs, здесь не повторяется.
"""
from __future__ import annotations

import json
from typing import Any, Mapping

from backend_fingerprint.fingerprint import EndpointInfo, Fingerprint

FORMAT = 1
# Раздел снимка → вид пробы в probe_hashes: без хеша пробы замеры не сопоставить.
PROBES = {"tokenizer_deltas": "tok", "template": "tpl", "logprobs": "lp", "samples": "smp", "behavior": "beh",
          "numbers": "num", "diagnostics": "diag"}
OTHER = ("created_at", "suite_name", "tokenizer_baseline", "planned_probes", "capabilities", "observed_models",
         "observed_system_fingerprints", "latency")
# Из сведений о сборе сравнение читает только правило пустых ответов, долю рассуждений и порчу под нагрузкой.
COLLECTION = ("blank_policy", "reasoning_share")


def encode(fp: Fingerprint) -> bytes:
    full = fp.model_dump(mode="json")
    out: dict[str, Any] = {"id": fp.id}  # для проверки, что запись лежит под своим прогоном
    out |= {k: full[k] for k in (*PROBES, *OTHER) if full[k] not in (None, {}, [])}
    collection = {k: fp.collection[k] for k in COLLECTION if k in fp.collection}
    if parallel := (fp.collection.get("integrity") or {}).get("parallel"):
        collection["integrity"] = {"parallel": {k: v for k, v in parallel.items() if k != "examples"}}
    out["collection"] = collection
    kinds = {kind for section, kind in PROBES.items() if section in out} | {"base"}
    out["probe_hashes"] = {k: v for k, v in full["probe_hashes"].items()
                           if k.split(":", 1)[0] in kinds or k.split(":", 1)[0] not in PROBES.values()}
    return json.dumps(out, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()


def decode(data: bytes, run: Mapping[str, Any]) -> Fingerprint:
    """Отпечаток для сравнения из замеров и строки runs."""
    body = json.loads(data)
    if body.pop("id", None) != run["id"]:
        raise ValueError("под прогоном лежат чужие замеры")
    name, variant = run["canonical"], run["variant"]
    body["collection"]["reduced"] = True
    return Fingerprint(
        id=run["id"], label=run["label"], canonical_model=f"{name}-{variant}" if variant else name,
        trusted=bool(run["trusted"]), endpoint=EndpointInfo(base_url=run["endpoint"], model=run["alias"]),
        suite_sha256=run["suite_sha256"], context_sha256=run["context_sha256"],
        summary=json.loads(run["summary_json"] or "{}"),
        errors=["подробности в файле снимка"] * (run["errors_count"] or 0), **body)
