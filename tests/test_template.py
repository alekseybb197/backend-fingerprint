"""Шаблон чата по числу токенов."""
from __future__ import annotations

import asyncio
import json
import random

import httpx
import pytest

from backend_fingerprint import cli, summary, template
from backend_fingerprint.client import ChatClient
from backend_fingerprint.collector import bind_request_context, collect
from backend_fingerprint.compare import check_template, compare
from backend_fingerprint.fingerprint import EndpointInfo, Fingerprint
from backend_fingerprint.probes import load_suite
from conftest import FAKE_BASE

SUITE = load_suite("default")


def snapshot(name="Qwen4", mode="off", *, model="m", only=None, extra=0, **changes) -> Fingerprint:
    row = {k: v for k, v in zip(template.PROBES, template.TABLE[(name, mode)]) if v is not None}
    row.update(changes)
    if only:
        row = {k: v for k, v in row.items() if k in only}
    raw = {k: v for k, v in SUITE.probe_hashes().items() if k.split(":")[0] in ("base", "tok", "tpl")}
    hashes, context = bind_request_context(raw, {}, mode="off")
    return Fingerprint(id="x", label="x", trusted=True, created_at="2026-12-29T00:00:00Z", suite_name="default",
                       suite_sha256="0" * 64, endpoint=EndpointInfo(base_url="http://x/v1", model=model),
                       probe_hashes=hashes, context_sha256=context, tokenizer_baseline=row.pop("base") + extra,
                       tokenizer_deltas={"whitespace": row.pop("whitespace")}, template=row)


def test_table_matches_suite():
    assert set(template.PROBES) == {"base", "whitespace"} | {p.id for p in SUITE.template.probes}
    assert all(len(row) == len(template.PROBES) for row in template.TABLE.values())


@pytest.mark.parametrize("key", template.TABLE, ids=str)
def test_each_template_is_recognised_uniquely(key):
    fp = snapshot(*key)
    assert template.template_names(fp) == [key[0]]
    best = template.rank_templates(fp)[0]
    assert best["mode"] == key[1] and best["mismatches"] == [] and best["accuracy"] == 1.0


def test_two_features_of_old_snapshot_are_enough_for_qwen():
    fp = snapshot(only=("base", "whitespace"), model="qwen3.6-35b")
    assert template.template_names(fp) == ["Qwen4"]
    assert "qwen3.6-35b" in template.name_mismatch(fp)
    # Девять токенов и необрезанные пробелы дают несколько шаблонов: имя не выдумывается.
    assert len(template.template_names(snapshot("Qwen3", "on", only=("base", "whitespace")))) == 2


def test_tool_format_depends_on_engine_and_refusal_is_not_evidence():
    assert template.template_names(snapshot(tool=130)) == ["Qwen4"]
    assert template.template_names(snapshot(tool="error", late_sys="error")) == ["Qwen4"]


def test_approximate_template_has_weighted_accuracy():
    # Наблюдение airu: база и пробелы подходят Qwen3.5–3.8, а роли принимает сервер.
    fp = snapshot("Qwen3.5–3.8", late_sys=12, developer=6, tool=237, model="qwen3.6-35b")
    best = template.rank_templates(fp)[0]
    # Точным совпадением это не считается, но ближайший шаблон называется.
    assert template.template_names(fp) == [] and template.describe(fp).startswith("Qwen3.5–3.8,")
    assert best["status"] == "different" and best["matched"] == 7 and best["total"] == 10
    assert best["accuracy"] == pytest.approx(18 / 21)
    assert "точность 86%" in template.describe(fp)
    assert "приблизительное совпадение" in template.describe(fp)
    assert template.name_mismatch(fp) is None


def test_one_role_difference_still_returns_approximate_template():
    # Наблюдение kl: late_sys отклонён, как ожидается, отличаются developer и tool.
    fp = snapshot("Qwen3.5–3.8", developer=6, tool=238, model="qwen3.6-35b")
    best = template.rank_templates(fp)[0]
    # Точным совпадением это не считается, но ближайший шаблон называется.
    assert template.template_names(fp) == [] and template.describe(fp).startswith("Qwen3.5–3.8,")
    assert best["status"] == "different" and best["matched"] == 8 and best["total"] == 10
    assert best["accuracy"] == pytest.approx(19 / 21)
    assert "точность 90%" in template.describe(fp)
    assert template.name_mismatch(fp) is None


def test_approximate_template_keeps_exact_status_above_it():
    # Наблюдение pvapi: кроме серверно-зависимого tool всё совпадает с Qwen4.
    fp = snapshot(tool=123, model="qwen3.6-35b")
    best = template.rank_templates(fp)[0]
    assert best["template"] == "Qwen4" and best["status"] == "same"
    assert best["accuracy"] == pytest.approx(18 / 19)
    assert "точность 95%" in template.describe(fp)
    assert "точность 95%" in template.name_mismatch(fp)


def test_hidden_system_prompt_is_separated_from_template():
    text = template.describe(snapshot("Llama 3.1–3.3", "", extra=81))
    assert "Llama 3.1–3.3" in text and "лишних токенов 81" in text


@pytest.mark.parametrize("model, claimed", [
    ("qwen3.6-35b", "Qwen3.5–3.8"), ("Qwen/Qwen4-35B-A3B", "Qwen4"), ("qwen3-coder-30b", "Qwen3 Coder"),
    ("qwen3-235b", "Qwen3"), ("deepseek/deepseek-v4-pro-0813", "DeepSeek V4"), ("deepseek-v4.1-flash", "DeepSeek V4"),
    ("DeepSeek-R1-Distill-Qwen-32B", None), ("qwythos", None), ("gpt-oss-120b", "gpt-oss"), ("qwen3.51", None),
])
def test_claims(model, claimed):
    assert template.claimed_template(model) == claimed


def test_name_mismatch_needs_known_name_and_two_differences():
    assert template.name_mismatch(snapshot(model="qwen4-35b-a3b")) is None
    assert template.name_mismatch(snapshot(model="my-model")) is None
    assert template.name_mismatch(snapshot(model="gpt-oss-120b")) is not None


def test_foreign_suite_is_not_matched(suite):
    fp = snapshot()
    fp.probe_hashes = {k: "0" * 16 for k in fp.probe_hashes}
    assert template.features(fp) == {} and template.describe(fp) is None


def test_compare_reports_template():
    a, b = snapshot(model="qwen3.6-35b"), snapshot("Qwen3.5–3.8", model="qwen3.6-35b")
    check = check_template(a, b)
    assert check.status == "warn" and "называ" not in check.detail and "qwen3.6-35b" in check.detail
    assert {m["probe"] for m in check.metrics["mismatches"]} >= {"dialog", "late_sys", "developer"}
    assert check_template(b, b).status == "pass"
    assert compare(b, b).check("template").status == "pass"


def server(zero=(), base_zero=False):
    def handler(req: httpx.Request) -> httpx.Response:
        b = json.loads(req.content)
        roles = [m["role"] for m in b["messages"]]
        if "system" in roles[1:]:
            return httpx.Response(400, text="System message must be at the beginning.")
        n = 10 + sum(5 + len(m["content"].split()) for m in b["messages"]) + 100 * bool(b.get("tools"))
        text = b["messages"][-1]["content"]
        if any(z in text for z in zero) or base_zero and len(b["messages"]) == 1:
            n = 0
        return httpx.Response(200, json={"model": "t", "choices": [
            {"index": 0, "message": {"content": "x"}, "finish_reason": "stop"}], "usage": {"prompt_tokens": n}})
    return handler


def run(handler):
    suite = SUITE.model_copy(deep=True)
    suite.logprobs = suite.sampling = suite.behavior = suite.latency = None

    async def go():
        http = httpx.AsyncClient(transport=httpx.MockTransport(handler))
        async with ChatClient(FAKE_BASE, "t", http=http, own_http=True, max_retries=0) as c:
            return await collect(c, suite, label="t", rng=random.Random(0))
    return asyncio.run(go())


def test_collection_keeps_refusal_as_feature():
    fp = run(server())
    assert fp.template["late_sys"] == "error" and fp.template["dialog"] == 12 and fp.template["tool"] == 100
    assert fp.errors == [] and fp.planned_probes["tpl"] == len(SUITE.template.probes)
    assert {f"tpl:{p.id}" for p in SUITE.template.probes} <= fp.probe_hashes.keys()


def test_zero_prompt_tokens_is_not_a_measurement():
    fp = run(server(zero=("👨",)))
    assert "emoji_zwj" not in fp.tokenizer_deltas and "tok:emoji_zwj" not in fp.probe_hashes
    assert fp.collection["usage_zero"] == ["emoji_zwj"] and fp.errors == []


def test_zero_is_dropped_from_old_snapshots(tmp_path):
    fp = snapshot()
    fp.tokenizer_deltas["emoji_zwj"] = -fp.tokenizer_baseline
    loaded = Fingerprint.load(fp.save(tmp_path / "x.json"))
    assert loaded.tokenizer_deltas.keys() == {"whitespace"} and any("prompt_tokens=0" in n for n in loaded.notices)


def test_cli(tmp_path, capsys):
    path = snapshot(model="qwen3.6-35b").save(tmp_path / "x.json")
    assert cli.main(["template", str(path)]) == 0
    out = capsys.readouterr().out
    assert "Qwen4" in out and "⚠️" in out


def test_weak_similarity_is_not_named():
    # Наблюдения GigaChat 4 и Alice: из двух признаков совпал один, и подходило до девяти шаблонов.
    fp = snapshot(only=("base", "whitespace"), base=39)
    assert template.rank_templates(fp)[0]["accuracy"] == 0.5
    assert template.template_names(fp) == [] and template.describe(fp) is None


def test_approximate_template_says_nothing_about_thinking():
    fp = snapshot("Qwen3.5–3.8", developer=6, tool=238)
    fp.collection.update(thinking="off", thinking_via="не требуется")
    assert "Qwen3.5–3.8" in template.describe(fp)
    assert summary.build(fp)["thinking"]["text"] == "рассуждений нет и без специального параметра"
