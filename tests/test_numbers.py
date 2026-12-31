"""Числовая проба и согласие снимков без эталона (ADR-0013)."""
from __future__ import annotations

import json

import numpy as np
import pytest
from pydantic import ValidationError

from backend_fingerprint import cli, consensus, numbers
from backend_fingerprint.client import ChatClient
from backend_fingerprint.collector import NUMBERS_TIMEOUT_S
from backend_fingerprint.compare import compare
from backend_fingerprint.probes import NumberProbe, Suite, load_suite
from conftest import SMALL_SUITE, collect_sync

SUITE = Suite.model_validate({**SMALL_SUITE, "latency": None, "numbers": {"probes": [
    {"id": f"n{i}", "count": 300, "prompt": f"{i}: 300 numbers from 1 to 355"} for i in range(12)]}})
MODELS = {"a": ("alpha", 1), "b": ("alpha", 2), "c": ("alpha", 3), "d": ("alpha", 4), "q": ("alpha-q", 5),
          "x": ("beta", 6)}


@pytest.fixture(scope="module")
def snapshots():
    out = {}
    for name, (model, seed) in MODELS.items():
        fp = collect_sync(model, SUITE, label=name, seed=seed)
        fp.id, fp.endpoint.base_url = name, f"http://{name}.test/v1"
        out[name] = fp
    return out


def pick(snapshots, names):
    return [snapshots[n].model_copy(deep=True) for n in names]


def check(rep, name):
    return next(c for c in rep.checks if c.name == name)


# --- разбор и статистика ------------------------------------------------

@pytest.mark.parametrize("text", [
    ", ".join(["17"] * 120),
    "Вот 120 чисел от 1 до 355:\n" + " ".join(["17"] * 120) + "\nГотово, всего 120.",
    "\n".join(f"{i}. 17" for i in range(1, 121)),
    ", ".join(["17"] * 60 + ["999", "0", "9" * 5000] + ["17"] * 100),
])
def test_parse_takes_the_list_and_nothing_else(text):
    assert numbers.parse(text, 120) == [17] * 120


@pytest.mark.parametrize("text", ["", "Не могу выбрать.", ", ".join(["17"] * 100), "import random\nprint(1, 355)"])
def test_parse_rejects_short_answers(text):
    assert numbers.parse(text, 300) is None


def draw(rng, weights, prompts=12):
    return {f"p{i}": list(rng.choice(355, 300, p=weights) + 1) for i in range(prompts)}


def test_false_alarms_match_alpha_and_other_model_is_found():
    rng = np.random.default_rng(0)
    w, other = (x / x.sum() for x in rng.gamma(0.6, size=(2, 355)))
    p = [numbers.compare(draw(rng, w), draw(rng, w))["p_value"] for _ in range(300)]
    assert np.mean(np.array(p) < 0.05) < 0.09
    res = numbers.compare(draw(rng, w), draw(rng, other))
    assert res["p_value"] < 0.001 and res["separation"] > 0.2


def test_compare_is_symmetric_and_handles_edge_cases():
    rng = np.random.default_rng(1)
    w = np.full(355, 1 / 355)
    a, b = draw(rng, w), draw(rng, w)
    assert numbers.compare(a, b) == pytest.approx(numbers.compare(b, a))
    assert numbers.compare(a, a) == {"prompts": 12, "separation": 0.0, "p_value": 1.0}
    assert numbers.compare(a, {}) is None
    assert numbers.compare(draw(rng, w, 20), draw(rng, w, 20))["prompts"] == 20  # случайные перестановки


# --- набор, сбор, сравнение ---------------------------------------------

def test_default_suite_probes_state_their_count():
    probes = load_suite("default").numbers.probes
    assert len(probes) == 12 and all("355" in p.prompt for p in probes)
    with pytest.raises(ValidationError):
        NumberProbe(id="x", count=300, prompt="Назови 200 чисел")


def test_collected_numbers_separate_models(snapshots):
    a = snapshots["a"]
    assert len(a.numbers) == 12 and a.planned_probes["num"] == 12
    same = compare(a, snapshots["b"])
    assert check(same, "numbers").status == "pass" and same.relation == "same_model"
    assert check(compare(a, snapshots["x"]), "numbers").status == "warn"
    assert check(compare(a, snapshots["q"]), "numbers").status == "warn"


def test_numbers_and_texts_together_replace_logprobs(snapshots):
    a, b = pick(snapshots, "ab")
    a.logprobs = {}
    assert compare(a, b).relation == "same_model"
    a.numbers = {}
    assert compare(a, b).relation == "unknown"


def test_numbers_skipped_for_damaged_or_old_snapshots(snapshots):
    a, b = pick(snapshots, "ab")
    for texts in a.samples.values():
        texts[:4] = ["The lastымеховым мехом"] * 4
    assert check(compare(a, b), "numbers").status == "skip"
    old = pick(snapshots, "b")[0]
    old.numbers = {}
    old.probe_hashes = {k: v for k, v in old.probe_hashes.items() if not k.startswith("num:")}
    assert check(compare(snapshots["a"], old), "numbers").status == "skip"


def test_long_answers_get_a_longer_timeout(monkeypatch):
    seen = {}
    real = ChatClient._chat_once

    async def spy(self, body, timeout):
        seen.setdefault("355" in body["messages"][-1]["content"], set()).add(timeout)
        return await real(self, body, timeout)

    monkeypatch.setattr(ChatClient, "_chat_once", spy)
    collect_sync("alpha", SUITE, label="t", seed=7)
    assert seen == {True: {NUMBERS_TIMEOUT_S}, False: {120.0}}


# --- согласие без эталона -----------------------------------------------

def test_majority_found_and_outsiders_named(snapshots):
    r = consensus.analyze(pick(snapshots, "abcdqx"))
    assert r["status"] == "found" and r["group"] == ["a", "b", "c", "d"]
    rows = {s["id"]: s for s in r["snapshots"]}
    assert rows["a"]["deviates"] == [] and {"tokenizer", "logprobs", "mmd"} <= set(rows["x"]["deviates"])
    assert "logprobs" in rows["q"]["deviates"]
    base = r["baseline"]["distance"]
    assert base["numbers"]["n"] == 4 and rows["x"]["distance"]["numbers"] > base["numbers"]["max"]
    assert rows["q"]["distance"]["logprobs"] > base["logprobs"]["max"]
    assert r["baseline"]["tokenizer"] == snapshots["a"].tokenizer_deltas
    text = consensus.render(r)
    assert "большинство согласно (4 из 6)" in text and "❌ x" in text


def test_no_majority_no_baseline(snapshots):
    assert consensus.analyze(pick(snapshots, "abqx"))["status"] == "split"
    few = consensus.analyze(pick(snapshots, "ab"))
    assert few["status"] == "too_few" and "baseline" not in few and few["pairs"]


def test_one_provider_cannot_confirm_itself(snapshots):
    fps = pick(snapshots, "abc")
    for fp in fps:
        fp.endpoint.base_url = "http://same.test/v1"
    assert consensus.analyze(fps)["status"] == "single_host"


def test_trusted_snapshot_outweighs_majority(snapshots):
    fps = pick(snapshots, "abcx")
    fps[-1].trusted = True
    r = consensus.analyze(fps)
    assert r["group"] == ["a", "b", "c"] and r["trusted_outside"] == ["x"]
    assert "верьте ему, а не большинству" in consensus.render(r)


def test_one_random_mismatch_does_not_break_the_group(snapshots, monkeypatch):
    fps = pick(snapshots, "abcd") + pick(snapshots, "a")
    fps[-1].id = "e"
    real = numbers.compare

    def flaky(x, y):
        res = real(x, y)
        return {**res, "p_value": 0.0} if x == fps[1].numbers and y == fps[2].numbers else res

    monkeypatch.setattr(numbers, "compare", flaky)
    r = consensus.analyze(fps)
    assert r["group"] == ["a", "d", "e"]
    assert [s["id"] for s in r["snapshots"] if s["disputed"]] == ["b", "c"]


def test_other_conditions_and_missing_numbers_excluded(snapshots):
    fps = pick(snapshots, "abcdx")
    fps[3].probe_hashes = {k: "другой режим" for k in fps[3].probe_hashes}
    fps[4].numbers = {}
    r = consensus.analyze(fps)
    rows = {s["id"]: s for s in r["snapshots"]}
    assert r["group"] == ["a", "b", "c"]
    assert "другие условия" in rows["d"]["excluded"] and rows["x"]["excluded"] == "нет числовой пробы"


def test_cli_consensus(snapshots, tmp_path, capsys):
    for fp in pick(snapshots, "abcx"):
        fp.save(tmp_path / f"{fp.id}.json")
    newer = pick(snapshots, "a")[0]  # повторный снимок того же провайдера не даёт второго голоса
    newer.id, newer.created_at = "a2", "2999-01-01T00:00:00Z"
    newer.save(tmp_path / "a2.json")
    lib = ["--library", str(tmp_path)]
    assert cli.main(["consensus", "--model", "alpha", "--model", "beta", "--json", *lib]) == 0
    r = json.loads(capsys.readouterr().out)
    assert sorted(r["group"]) == ["a2", "b", "c"] and r["voters"] == 4
    assert cli.main(["consensus", "b", "c", *lib]) == cli.EXIT["inconclusive"]
    assert cli.main(["consensus", *lib]) == 1
    assert cli.main(["consensus", "--model", "нет такой", *lib]) == 1
