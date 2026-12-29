"""Динамика сопоставимых снимков и офлайн-оценка межснимочного шума."""
from itertools import combinations
from statistics import mean

import numpy as np

from backend_fingerprint.compare import Thresholds, fingerprint_distance
from backend_fingerprint.fingerprint import Fingerprint


def _signature(fp: Fingerprint) -> dict[str, str]:
    data = {"tok": fp.tokenizer_deltas, "lp": fp.logprobs, "smp": fp.samples, "beh": fp.behavior}
    return {f"{kind}:{probe}": fp.probe_hashes[f"{kind}:{probe}"]
            for kind, probes in data.items() for probe, values in probes.items()
            if (kind == "tok" or values) and f"{kind}:{probe}" in fp.probe_hashes}


def _complete(fp: Fingerprint, signature: dict[str, str]) -> bool:
    # Состав проб у пары обязан совпасть (см. summarize), поэтому здесь достаточно покрытия.
    share = Thresholds().min_probe_coverage
    return all(sum(key.startswith(f"{kind}:") for key in signature) >= count * share
               for kind, count in fp.planned_probes.items() if kind in {"tok", "lp", "smp", "beh"})


def summarize(fps: list[Fingerprint], threshold: float, *, margin: float = 0.0) -> dict:
    pairs = []
    usable = []
    for fp in fps:
        signature = _signature(fp)
        if not fp.errors and signature and _complete(fp, signature):
            usable.append((fp, signature))
    for (a, signature), (b, other) in combinations(usable, 2):
        if a.id == b.id or signature != other:
            continue
        res = fingerprint_distance(a, b)
        if res and {"tokenizer", "logprobs", "samples"}.intersection(res[1]):
            pairs.append({"left": a.id, "right": b.id, "distance": res[0]})
    expected = len(fps) * (len(fps) - 1) // 2
    distances = [p["distance"] for p in pairs]
    peak = max(distances, default=None)
    q90 = float(np.quantile(distances, 0.9)) if distances else None
    complete = len(fps) >= 2 and len(pairs) == expected
    return {"runs": len(fps), "expected_pairs": expected, "pairwise_count": len(pairs),
            "pairs": pairs, "max_distance": peak, "mean_distance": mean(distances) if distances else None,
            "distance_q90": q90, "suggested_threshold": min(1.0, q90 + margin) if complete else None,
            "threshold": threshold,
            "verdict": ("unstable" if peak > threshold else "stable") if complete else "inconclusive"}
