"""戦略A（上位人気・単勝）と戦略B（荒れるレース・複勝）のバックテスト。

買い目は「買う時点のオッズ（odds_*_pre）」で判定し、払戻は確定オッズ・確定払戻で計算する。
パリミュチュエル方式では払戻は確定オッズで決まるため、これが実際の運用に一番近い。
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .config import Config
from .evaluate import bootstrap_ratio_ci


def select_strategy_a(df: pd.DataFrame, cfg: Config, pcol: str = "p_blend") -> pd.DataFrame:
    s = cfg.strat_a
    c = df[(df["odds_win_pre"].between(s.odds_min, s.odds_max)) & (df[pcol] >= s.min_prob)].copy()
    c["ev"] = c[pcol] * c["odds_win_pre"]
    c = c[c["ev"] >= s.ev_threshold]
    c = c.sort_values(["race_id", "ev"], ascending=[True, False]).groupby("race_id").head(s.max_bets_per_race)
    c["strategy"] = "A"
    c["bet_type"] = "単勝"
    c["p_bet"] = c[pcol]
    c["odds_bet_pre"] = c["odds_win_pre"]
    c["hit"] = c["win"]
    c["payout_mult"] = np.where(c["win"] == 1, c["odds_win_final"], 0.0)
    return c


def select_strategy_b(df: pd.DataFrame, cfg: Config, pcol: str = "p_place") -> pd.DataFrame:
    s = cfg.strat_b
    # 3着内なのに複勝払戻が欠けているレース（データ不備）は評価から外す
    bad = set(df.loc[(df["place"] == 1) & (df["place_payout"] <= 0), "race_id"])
    c = df[(df["popularity"] >= s.min_popularity) & df["odds_place_pre"].notna()
           & ~df["race_id"].isin(bad)].copy()
    c["ev"] = c[pcol] * c["odds_place_pre"]
    c = c[c["ev"] >= s.ev_threshold]
    c = c.sort_values(["race_id", "ev"], ascending=[True, False]).groupby("race_id").head(s.max_bets_per_race)
    c["strategy"] = "B"
    c["bet_type"] = "複勝"
    c["p_bet"] = c[pcol]
    c["odds_bet_pre"] = c["odds_place_pre"]
    c["hit"] = c["place"]
    c["payout_mult"] = c["place_payout"] / 100.0
    return c


def apply_staking(bets: pd.DataFrame, cfg: Config) -> pd.DataFrame:
    """定額と、フラクショナルKelly（開催日の開始時資金×上限1%）を両方計算する。"""
    st = cfg.staking
    b = bets.sort_values(["date", "race_id"]).copy()
    b["stake_flat"] = st.flat_stake
    b["return_flat"] = b["stake_flat"] * b["payout_mult"]
    o = b["odds_bet_pre"]
    f = ((b["p_bet"] * o - 1) / (o - 1).clip(lower=1e-6)).clip(lower=0)
    b["kelly_f"] = np.minimum(f * st.kelly_fraction, st.max_stake_ratio)
    bank = st.bankroll
    stakes, rets, banks = [], [], []
    for _, day in b.groupby("date", sort=True):
        start = bank
        tot = day["kelly_f"].sum()
        scale = min(1.0, st.max_daily_ratio / tot) if tot > 0 else 1.0   # 1日の合計上限
        for i, r in day.iterrows():
            stake = np.floor(start * r["kelly_f"] * scale / 100) * 100
            ret = stake * r["payout_mult"]
            bank += ret - stake
            stakes.append((i, stake))
            rets.append((i, ret))
        banks.append((day.index[-1], bank))
    b["stake_kelly"] = pd.Series(dict(stakes))
    b["return_kelly"] = pd.Series(dict(rets))
    b["bankroll_after"] = pd.Series(dict(banks))
    b["bankroll_after"] = b["bankroll_after"].ffill()
    return b


def _streak(hits: np.ndarray) -> int:
    best = cur = 0
    for h in hits:
        cur = 0 if h else cur + 1
        best = max(best, cur)
    return best


def summarize(b: pd.DataFrame, cfg: Config, label: str) -> dict:
    if b.empty:
        return {"区分": label, "購入点数": 0}
    per_race = b.groupby("race_id").agg(stake=("stake_flat", "sum"), ret=("return_flat", "sum"))
    lo, hi = bootstrap_ratio_ci(per_race["ret"].values, per_race["stake"].values, cfg.bootstrap_n, cfg.seed)
    roi = b["return_flat"].sum() / b["stake_flat"].sum()
    top = b["return_flat"].idxmax()
    roi_ex = (b["return_flat"].sum() - b.loc[top, "return_flat"]) / (b["stake_flat"].sum() - b.loc[top, "stake_flat"])
    bank = b["bankroll_after"].dropna()
    peak = bank.cummax()
    return {
        "区分": label,
        "購入点数": int(len(b)),
        "的中数": int(b["hit"].sum()),
        "的中率": float(b["hit"].mean()),
        "平均オッズ(購入時)": float(b["odds_bet_pre"].mean()),
        "回収率(定額)": float(roi),
        "回収率95%CI": f"[{lo:.1%}, {hi:.1%}]",
        "最高配当除く回収率": float(roi_ex),
        "最長連敗": _streak(b["hit"].values),
        "Kelly最終資金": float(bank.iloc[-1]) if len(bank) else np.nan,
        "Kelly最大DD": float(((bank - peak) / peak).min()) if len(bank) else np.nan,
    }


def breakdown(b: pd.DataFrame, by: str) -> pd.DataFrame:
    if b.empty:
        return pd.DataFrame()
    g = b.groupby(by, observed=True)
    return pd.DataFrame({"購入点数": g.size(), "的中率": g["hit"].mean(),
                         "回収率": g["return_flat"].sum() / g["stake_flat"].sum()}).reset_index()
