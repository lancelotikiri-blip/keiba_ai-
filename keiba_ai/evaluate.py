"""評価指標（設計ガイド「評価指標」の表をそのまま実装）。"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

EPS = 1e-6


def per_race_winner_logp(df: pd.DataFrame, pcol: str) -> pd.Series:
    w = df[df["win"] == 1]
    return np.log(np.clip(w[pcol], EPS, 1)).groupby(w["race_id"]).first()


def ece(p: np.ndarray, y: np.ndarray, bins: int = 10) -> float:
    q = np.quantile(p, np.linspace(0, 1, bins + 1))
    idx = np.clip(np.searchsorted(q, p, side="right") - 1, 0, bins - 1)
    e = 0.0
    for b in range(bins):
        m = idx == b
        if m.any():
            e += m.mean() * abs(p[m].mean() - y[m].mean())
    return float(e)


def calib_slope(p: np.ndarray, y: np.ndarray) -> tuple[float, float]:
    x = np.log(np.clip(p, EPS, 1 - EPS) / (1 - np.clip(p, EPS, 1 - EPS))).reshape(-1, 1)
    lr = LogisticRegression(C=1e6, max_iter=1000).fit(x, y)
    return float(lr.coef_[0, 0]), float(lr.intercept_[0])


def bootstrap_mean_ci(values: np.ndarray, n: int, seed: int = 0) -> tuple[float, float]:
    rng = np.random.default_rng(seed)
    v = np.asarray(values)
    means = [v[rng.integers(0, len(v), len(v))].mean() for _ in range(n)]
    return float(np.quantile(means, 0.025)), float(np.quantile(means, 0.975))


def bootstrap_ratio_ci(num: np.ndarray, den: np.ndarray, n: int, seed: int = 0) -> tuple[float, float]:
    """回収率（払戻合計/購入合計）のレース単位ブートストラップ区間。"""
    rng = np.random.default_rng(seed)
    num, den = np.asarray(num), np.asarray(den)
    k = len(num)
    r = []
    for _ in range(n):
        i = rng.integers(0, k, k)
        d = den[i].sum()
        r.append(num[i].sum() / d if d > 0 else np.nan)
    return float(np.nanquantile(r, 0.025)), float(np.nanquantile(r, 0.975))


def prob_metrics(df: pd.DataFrame, pcols: dict[str, str], n_boot: int = 1000, seed: int = 0) -> pd.DataFrame:
    """各確率列について log loss・log gain・Brier・ECE・較正の傾き・AUC・Top1/Top3 を出す。"""
    out = []
    uni = -np.log(df.groupby("race_id")["field_size"].first())
    for name, c in pcols.items():
        lp = per_race_winner_logp(df, c)
        gain = lp - uni.reindex(lp.index)
        lo, hi = bootstrap_mean_ci(gain.values, n_boot, seed)
        p, y = df[c].values, df["win"].values
        slope, icpt = calib_slope(p, y)
        rank = df.groupby("race_id")[c].rank(ascending=False, method="first")
        win_rank = rank[df["win"] == 1]
        out.append({
            "モデル": name,
            "log loss(レース単位)": -lp.mean(),
            "log gain(nats, 一様比)": gain.mean(),
            "log gain 95%CI": f"[{lo:.3f}, {hi:.3f}]",
            "Brier": float(np.mean((p - y) ** 2)),
            "ECE": ece(p, y),
            "較正の傾き": slope,
            "較正の切片": icpt,
            "AUC(単勝)": roc_auc_score(y, p),
            "Top1的中率": float((win_rank == 1).mean()),
            "Top3内に勝ち馬": float((win_rank <= 3).mean()),
        })
    return pd.DataFrame(out)


def gain_vs_market_ci(df: pd.DataFrame, pcol: str, n_boot: int, seed: int = 0) -> tuple[float, float, float]:
    """モデルと市場のlog lossの差（正ならモデルが市場より良い）と95%区間。"""
    d = (per_race_winner_logp(df, pcol) - per_race_winner_logp(df, "market_p")).values
    lo, hi = bootstrap_mean_ci(d, n_boot, seed)
    return float(d.mean()), lo, hi


def reliability_table(p: np.ndarray, y: np.ndarray, edges=(0, .05, .1, .15, .2, .25, .3, .4, .5, 1.0)) -> pd.DataFrame:
    b = pd.cut(p, edges, include_lowest=True)
    t = pd.DataFrame({"p": p, "y": y, "bin": b}).groupby("bin", observed=True).agg(
        件数=("y", "size"), 予測勝率=("p", "mean"), 実際の勝率=("y", "mean"))
    return t.reset_index()


def plot_reliability(df: pd.DataFrame, pcols: dict[str, str], path: str):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(figsize=(5, 5))
    ax.plot([0, .6], [0, .6], color="#999", lw=1, ls="--")
    for name, c in pcols.items():
        t = reliability_table(df[c].values, df["win"].values)
        ax.plot(t["予測勝率"], t["実際の勝率"], marker="o", ms=4, label=name)
    ax.set_xlabel("predicted win prob")
    ax.set_ylabel("observed win rate")
    ax.set_xlim(0, .6)
    ax.set_ylim(0, .6)
    ax.axvspan(0.2, 0.4, color="#f0efec", zorder=0)
    ax.legend(frameon=False, fontsize=8)
    ax.set_title("Reliability (test)  shaded = Strategy A band")
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)
