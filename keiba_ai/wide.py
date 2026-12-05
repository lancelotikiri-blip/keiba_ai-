"""複勝オッズ・ワイドオッズの推定と、ワイドの買い目（戦略B）。

発走前の複勝・ワイドオッズが手元に無いため、学習期間の払戻データから
「単勝オッズ → 複勝・ワイドの払戻」の関係を学習し、推定値を買い目判定に使う。
推定に使うのは単勝オッズと頭数だけなので、発走前に計算できる。
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingRegressor

EPS = 1e-9


# ---------------------------------------------------------------------------
# オッズ推定
# ---------------------------------------------------------------------------
def _place_X(df: pd.DataFrame) -> np.ndarray:
    return np.column_stack([np.log(df["odds_win_pre"]), np.log(df["field_size"]),
                            df["popularity"] / df["field_size"], df["market_p"]])


class PlaceOddsModel:
    def fit(self, tr: pd.DataFrame):
        d = tr[(tr["place"] == 1) & (tr["place_payout"] > 0)]
        self.m = HistGradientBoostingRegressor(max_iter=200, random_state=0)
        self.m.fit(_place_X(d), np.log(d["place_payout"] / 100))
        return self

    def predict(self, df: pd.DataFrame) -> np.ndarray:
        return np.maximum(1.0, np.exp(self.m.predict(_place_X(df))))


def bad_wide_races(payouts: pd.DataFrame) -> set:
    """組み合わせが読み取れていない、または3組そろっていないレース（評価から外す）。"""
    w = payouts[payouts["bet_type"] == "wide"]
    ok = w["combo"].astype(str).str.fullmatch(r"\d+-\d+")
    bad = set(w.loc[~ok, "race_id"]) | set(w.loc[w["payout"] > 1_000_000, "race_id"])  # 1万倍超は読み取りミス
    n = w[ok].groupby("race_id").size()
    return bad | set(n[n < 3].index)


def wide_rows(payouts: pd.DataFrame) -> pd.DataFrame:
    w = payouts[payouts["bet_type"] == "wide"].copy()
    w = w[~w["race_id"].isin(bad_wide_races(payouts))]
    ab = w["combo"].astype(str).str.split("-", expand=True).astype(int)
    w["h1"], w["h2"] = ab.min(axis=1), ab.max(axis=1)
    return w[["race_id", "h1", "h2", "payout"]]


def _wide_X(o1, o2, fs):
    lo, hi = np.minimum(o1, o2), np.maximum(o1, o2)
    return np.column_stack([np.log(lo), np.log(hi), np.log(fs)])


class WideOddsModel:
    def fit(self, tr: pd.DataFrame, payouts: pd.DataFrame):
        w = wide_rows(payouts)
        w = w[w["race_id"].isin(set(tr["race_id"]))]
        o = tr.set_index(["race_id", "horse_number"])["odds_win_pre"]
        fs = tr.groupby("race_id")["field_size"].first()
        o1 = o.reindex(list(zip(w["race_id"], w["h1"]))).values
        o2 = o.reindex(list(zip(w["race_id"], w["h2"]))).values
        ok = ~np.isnan(o1) & ~np.isnan(o2)
        X = _wide_X(o1[ok], o2[ok], fs.reindex(w["race_id"]).values[ok])
        self.m = HistGradientBoostingRegressor(max_iter=200, random_state=0)
        self.m.fit(X, np.log(w["payout"].values[ok] / 100))
        return self

    def predict(self, o1, o2, fs) -> np.ndarray:
        return np.maximum(1.0, np.exp(self.m.predict(_wide_X(o1, o2, fs))))


# ---------------------------------------------------------------------------
# 2頭がともに3着以内に入る確率（Harville）
# ---------------------------------------------------------------------------
def harville_pair_top3(p: np.ndarray) -> np.ndarray:
    p = np.clip(np.asarray(p, float), EPS, 1)
    p = p / p.sum()
    n = len(p)
    a = p[:, None, None]
    b = p[None, :, None]
    c = p[None, None, :]
    with np.errstate(divide="ignore", invalid="ignore"):
        T = a * (b / (1 - a)) * (c / np.clip(1 - a - b, EPS, None))
    idx = np.arange(n)
    T[idx, idx, :] = 0
    T[idx, :, idx] = 0
    T[:, idx, idx] = 0
    A, B, C = T.sum(2), T.sum(1), T.sum(0)
    M = A + A.T + B + B.T + C + C.T
    np.fill_diagonal(M, 0)
    return M


def select_wide(pred: pd.DataFrame, payouts: pd.DataFrame, model: WideOddsModel, cfg,
                pcol: str = "p_blend", routes=("B",)) -> pd.DataFrame:
    """穴（hole_min_pop番人気以下）× 中穴（mid_pop の範囲）のワイドを、期待値で選ぶ。"""
    s = cfg.strat_b
    paid = wide_rows(payouts).set_index(["race_id", "h1", "h2"])["payout"]
    rows = []
    sub = pred[pred["route"].isin(routes)] if routes else pred
    sub = sub[~sub["race_id"].isin(bad_wide_races(payouts))]
    for rid, g in sub.groupby("race_id", sort=False):
        if len(g) < 5:
            continue
        M = harville_pair_top3(g[pcol].values)
        pop = g["popularity"].values
        hn = g["horse_number"].values.astype(int)
        od = g["odds_win_pre"].values
        hole = np.where(pop >= s.wide_hole_min_pop)[0]
        mid = np.where((pop >= s.wide_mid_pop[0]) & (pop <= s.wide_mid_pop[1]))[0]
        if not len(hole) or not len(mid):
            continue
        I, J = np.meshgrid(hole, mid, indexing="ij")
        I, J = I.ravel(), J.ravel()
        prob = M[I, J]
        est = model.predict(od[I], od[J], np.full(len(I), len(g)))
        ev = prob * est
        keep = np.argsort(-ev)[: s.max_bets_per_race]
        keep = keep[ev[keep] >= s.ev_threshold]
        for k in keep:
            h1, h2 = sorted((hn[I[k]], hn[J[k]]))
            pay = paid.get((rid, h1, h2), 0.0)
            rows.append({"race_id": rid, "date": g["date"].iloc[0], "route": g["route"].iloc[0],
                         "combo": f"{h1}-{h2}", "p_bet": prob[k], "odds_bet_pre": est[k], "ev": ev[k],
                         "hit": int(pay > 0), "payout_mult": pay / 100.0,
                         "strategy": "B", "bet_type": "ワイド"})
    return pd.DataFrame(rows)
