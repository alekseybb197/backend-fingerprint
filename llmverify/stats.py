"""Статистика: KL по top-k logprobs, текстовые признаки, MMD-тест."""
from __future__ import annotations

import math
import zlib
from collections import Counter

import numpy as np

FEATURE_DIM = 8192  # hashing trick: размер не зависит от словаря


def top1(d: dict[str, float]) -> str:
    return max(d, key=d.__getitem__)


def majority_top1(reps: list[dict[str, float]]) -> str:
    return Counter(top1(r) for r in reps).most_common(1)[0][0]


def kl_overlap(p: dict[str, float], q: dict[str, float], eps: float = 1e-12) -> tuple[float, float]:
    """KL(P||Q) на пересечении top-k (оба распределения перенормированы) и Jaccard множеств токенов.

    Только пересечение: остальная масса вероятности провайдером не отдаётся.
    Поэтому KL всегда смотрим вместе с Jaccard: малое пересечение само по себе сигнал.
    """
    keys = sorted(set(p) & set(q))
    union = set(p) | set(q)
    jacc = len(keys) / len(union) if union else 1.0
    if not keys:
        return math.inf, jacc
    lp = np.array([p[k] for k in keys], dtype=np.float64)
    lq = np.array([q[k] for k in keys], dtype=np.float64)
    P = np.exp(lp - lp.max())
    P /= P.sum()
    Q = np.exp(lq - lq.max())
    Q /= Q.sum()
    kl = float(np.sum(P * (np.log(P + eps) - np.log(Q + eps))))
    return max(kl, 0.0), jacc


def char_ngrams(text: str, n: int = 3) -> Counter[str]:
    t = f" {text.lower()} "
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
