"""Статистика: JS-дивергенция top-k logprobs, текстовые признаки, MMD-тест."""
from __future__ import annotations

import math
import zlib
from collections import Counter

import numpy as np

FEATURE_DIM = 8192  # hashing trick: размер не зависит от словаря


def top1(d: dict[str, float]) -> str:
    return max(d, key=d.__getitem__)


def majority_top1(reps: list[dict[str, float]]) -> str:
    counts = Counter(top1(r) for r in reps)
    return min(counts, key=lambda token: (-counts[token], token))


def _topk_probabilities(d: dict[str, float]) -> tuple[dict[str, float], float]:
    """Преобразует top-k logprobs в вероятности и возвращает массу хвоста.

    Отсутствующий в top-k токен не равен нулевой вероятности: известна лишь его
    принадлежность к хвосту. Поэтому вся ненаблюдаемая масса представлена одной
    категорией OTHER, а Jaccard по видимым токенам сохраняется отдельным сигналом.
    """
    probs = {k: math.exp(v) for k, v in d.items() if math.isfinite(v)}
    total = sum(probs.values())
    if total > 1.0:
        # Допускаем ошибки округления и нестрогие реализации API.
        probs = {k: v / total for k, v in probs.items()}
        return probs, 0.0
    return probs, max(0.0, 1.0 - total)


def topk_js(p: dict[str, float], q: dict[str, float]) -> tuple[float, float]:
    """Jensen–Shannon divergence на объединении top-k и Jaccard видимых токенов.

    В отличие от KL на пересечении, токены, присутствующие только в одном top-k,
    не выбрасываются. JS симметрична и ограничена ln(2), поэтому неполные top-k
    не приводят к бесконечным значениям. Это приближение полного распределения,
    а не восстановление неизвестных вероятностей хвоста.
    """
    pp, p_other = _topk_probabilities(p)
    qp, q_other = _topk_probabilities(q)
    union = set(pp) | set(qp)
    jacc = len(set(pp) & set(qp)) / len(union) if union else 1.0
    keys = sorted(union)
    P = np.array([pp.get(k, 0.0) for k in keys] + [p_other], dtype=np.float64)
    Q = np.array([qp.get(k, 0.0) for k in keys] + [q_other], dtype=np.float64)
    M = (P + Q) / 2.0

    def kl_part(a: np.ndarray) -> float:
        mask = a > 0
        return float(np.sum(a[mask] * (np.log(a[mask]) - np.log(M[mask]))))

    return max(0.0, 0.5 * kl_part(P) + 0.5 * kl_part(Q)), jacc


def char_ngrams(text: str, n: int = 3) -> Counter[str]:
    # Пробелы по краям — след сервера: после рассуждения ответ часто начинается с пустой строки.
    t = f" {text.strip().lower()} "
    if len(t) < n:  # пустой текст: без своего признака он не был бы похож даже на себя
        return Counter([t])
    return Counter(t[i : i + n] for i in range(max(len(t) - n + 1, 0)))


def featurize(texts: list[str], n: int = 3, dim: int = FEATURE_DIM) -> np.ndarray:
    """L2-нормированные hashed char n-gram векторы. Линейное ядро на них положительно
    полуопределено, поэтому годится для MMD."""
    F = np.zeros((len(texts), dim), dtype=np.float32)
    for i, t in enumerate(texts):
        for g, c in char_ngrams(t, n).items():
            F[i, zlib.crc32(g.encode()) % dim] += c
    norms = np.linalg.norm(F, axis=1, keepdims=True)
    norms[norms == 0] = 1.0
    return F / norms


def cosine_texts(a: str, b: str) -> float:
    F = featurize([a, b])
    return float(F[0] @ F[1])


def _build(x: dict[str, list[str]], y: dict[str, list[str]]):
    groups = sorted(g for g in set(x) & set(y) if x[g] and y[g])
    texts: list[str] = []
    lab: list[int] = []
    grp: list[int] = []
    for gi, g in enumerate(groups):
        for t in x[g]:
            texts.append(t); lab.append(1); grp.append(gi)
        for t in y[g]:
            texts.append(t); lab.append(0); grp.append(gi)
    if not texts:
        return None
    F = featurize(texts)
    garr = np.array(grp)
    # Ядро k((p,a),(q,b)) = 1[p==q] * cos(a,b) — произведение PSD-ядер, тоже PSD.
    K = (F @ F.T).astype(np.float64) * (garr[:, None] == garr[None, :])
    return K, np.array(lab, dtype=np.float64), garr, len(groups)


def mmd_test(
    x: dict[str, list[str]],
    y: dict[str, list[str]],
    n_perm: int = 1000,
    rng: np.random.Generator | None = None,
) -> dict[str, float] | None:
    """Двухвыборочный MMD-тест с перестановками внутри каждой пробы (стратифицированно).

    H0: обе выборки продолжений из одного распределения. Малое p-value — модели различаются.
    """
    built = _build(x, y)
    if built is None:
        return None
    K, lab, grp, n_groups = built
    rng = rng or np.random.default_rng()
    m, n = lab.sum(), len(lab) - lab.sum()
    if m < 2 or n < 2:
        return None

    def stats(L: np.ndarray) -> np.ndarray:
        A = L / m - (1.0 - L) / n
        return np.einsum("ib,ib->b", K @ A, A)

    obs = float(stats(lab[:, None])[0])
    L = np.empty((len(lab), n_perm))
    for g in range(n_groups):
        idx = np.flatnonzero(grp == g)
        L[idx] = rng.permuted(np.repeat(lab[idx][:, None], n_perm, axis=1), axis=0)
    perm = stats(L)
    p = float((1 + np.sum(perm >= obs - 1e-12)) / (n_perm + 1))
    return {"mmd2": obs, "p_value": p, "groups": float(n_groups), "n_x": float(m), "n_y": float(n),
            "similarity": distribution_similarity_from(K, lab, grp, n_groups)}


def distribution_similarity_from(K: np.ndarray, lab: np.ndarray, grp: np.ndarray, n_groups: int) -> float:
    """Нормированное сходство распределений: mean K_xy / sqrt(mean K_xx * mean K_yy), по пробам."""
    vals = []
    for g in range(n_groups):
        idx = grp == g
        xi = np.flatnonzero(idx & (lab == 1))
        yi = np.flatnonzero(idx & (lab == 0))
        kxy = K[np.ix_(xi, yi)].mean()

        def offdiag(ii: np.ndarray) -> float:
            if len(ii) < 2:
                return 1.0
            sub = K[np.ix_(ii, ii)]
            return float((sub.sum() - np.trace(sub)) / (len(ii) * (len(ii) - 1)))

        denom = math.sqrt(max(offdiag(xi), 1e-9) * max(offdiag(yi), 1e-9))
        vals.append(min(kxy / denom, 1.0))
    return float(np.mean(vals)) if vals else 0.0


def distribution_similarity(x: dict[str, list[str]], y: dict[str, list[str]]) -> float | None:
    built = _build(x, y)
    if built is None:
        return None
    K, lab, grp, n_groups = built
    return distribution_similarity_from(K, lab, grp, n_groups)


def logit_step(reps: list[dict[str, float]]) -> float | None:
    """Шаг сетки logits по разностям logprobs внутри top-k; None — сетки нет или мало данных.

    vLLM считает logits в точности модели: у BF16 соседние значения отстоят на 1/8–1/16, у FP16 —
    на 1/64–1/128 (для величин 8–32). llama.cpp считает в FP32, и сетка не видна.
    """
    # Неполные символы UTF-8 приходят с одинаковым текстом и сложены в одну вероятность: сетки у суммы нет.
    diffs = [max(d.values()) - v for d in reps if d and not any(t == "" or "\ufffd" in t for t in d) for v in d.values()]
    diffs = [x for x in diffs if 0 < x < 100]
    if len(diffs) < 100:
        return None
    for power in range(2, 9):
        step = 2.0 ** -power
        if sum(abs(x / step - round(x / step)) * step < 1e-4 for x in diffs) >= 0.98 * len(diffs):
            return step
    return None


def precision_hint(step: float | None) -> str | None:
    if step is None:
        return None
    return "BF16" if step >= 1 / 32 else "FP16"
