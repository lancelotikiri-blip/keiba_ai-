"""データの読み込み・検証と、動作確認用の合成データ生成。"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .config import COLUMN_MAP

REQUIRED = ["race_id", "date", "course", "surface", "distance", "horse_id",
            "jockey_id", "trainer_id", "horse_number", "weight_carried",
            "odds_win_pre", "finish_pos", "odds_win_final"]


def load_runs(path: str, column_map: dict | None = None) -> pd.DataFrame:
    """1行=1頭×1レースのCSVを読み込み、内部の列名にそろえる。"""
    cmap = column_map or COLUMN_MAP
    raw = pd.read_csv(path)
    inv = {v: k for k, v in cmap.items() if v in raw.columns}
    df = raw.rename(columns=inv)
    missing = [c for c in REQUIRED if c not in df.columns]
    if missing:
        raise ValueError(f"必須列がありません: {missing}（config.COLUMN_MAP を確認）")
    return prepare(df)


def prepare(df: pd.DataFrame) -> pd.DataFrame:
    """型変換・ラベル作成・取消馬の除外。"""
    df = df.copy()
    df["date"] = pd.to_datetime(df["date"])
    for c in ["distance", "horse_number", "weight_carried", "body_weight", "age",
              "odds_win_pre", "odds_place_pre", "finish_pos", "time_sec", "last3f",
              "corner4_pos", "odds_win_final", "place_payout", "race_number", "handicap"]:
        if c in df.columns:
            df[c] = pd.to_numeric(df[c], errors="coerce")
    # 出走取消（オッズが無い）は学習・評価から外す
    df = df[df["odds_win_pre"].notna() & (df["odds_win_pre"] > 0)].copy()
    df["field_size"] = df.groupby("race_id")["horse_id"].transform("size")
    # 競走中止・失格は着外扱い（finish_posが空欄 → 着外）
    df["win"] = (df["finish_pos"] == 1).astype(int)
    place_n = np.where(df["field_size"] <= 7, 2, 3)
    df["place"] = (df["finish_pos"] <= place_n).astype(int)
    if "place_payout" not in df.columns:
        df["place_payout"] = np.nan
    df["place_payout"] = df["place_payout"].where(df["place"] == 1, 0).fillna(0)
    # 勝ち馬とのタイム差（過去走の集計にだけ使う）
    if "time_sec" in df.columns:
        win_time = df.groupby("race_id")["time_sec"].transform("min")
        df["margin"] = (df["time_sec"] - win_time).clip(upper=5.0)
    df = df.sort_values(["date", "race_id", "horse_number"]).reset_index(drop=True)
    return df


# ---------------------------------------------------------------------------
# 合成データ（パイプラインの動作確認専用。結果に意味はない）
# ---------------------------------------------------------------------------
def make_synthetic(n_days: int = 900, races_per_day: int = 24, seed: int = 0,
                   start: str = "2015-01-04") -> pd.DataFrame:
    """能力が時間とともに変わる馬・騎手を作り、Plackett-Luce型でレースを走らせる。
    市場オッズは真の確率にノイズと人気薄過大評価バイアスを加え、控除率20%で作る。"""
    rng = np.random.default_rng(seed)
    n_horses, n_jockeys, n_trainers, n_sires = 6000, 150, 200, 80
    horse_ability = rng.normal(0, 1, n_horses)
    horse_pref_dirt = rng.normal(0, 0.5, n_horses)
    horse_pref_dist = rng.normal(1800, 400, n_horses)
    horse_style = rng.uniform(0, 1, n_horses)       # 0=逃げ 1=追込
    horse_birth = rng.integers(0, n_days, n_horses)
    horse_sire = rng.integers(0, n_sires, n_horses)
    horse_trainer = rng.integers(0, n_trainers, n_horses)
    sire_effect = rng.normal(0, 0.3, n_sires)
    jockey_skill = rng.normal(0, 0.35, n_jockeys)
    trainer_skill = rng.normal(0, 0.25, n_trainers)
    last_run = np.full(n_horses, -999)
    courses = ["東京", "中山", "京都", "阪神", "中京", "新潟", "福島", "小倉", "札幌", "函館"]
    classes = ["未勝利", "1勝", "2勝", "3勝", "OP"]
    rows = []
    dates = pd.date_range(start, periods=n_days * 7 // 2, freq="D")
    race_days = [d for d in dates if d.weekday() in (5, 6)][:n_days]
    for di, day in enumerate(race_days):
        horse_ability += rng.normal(0, 0.02, n_horses)           # 能力のドリフト
        active = np.where((horse_birth <= di) & (di - last_run >= 14))[0]
        rng.shuffle(active)
        ptr = 0
        for r in range(races_per_day):
            fs = int(rng.integers(8, 19))
            if ptr + fs > len(active):
                break
            idx = active[ptr:ptr + fs]
            ptr += fs
            course = courses[r % len(courses)]
            surface = "ダ" if rng.random() < 0.45 else "芝"
            distance = int(rng.choice([1200, 1400, 1600, 1800, 2000, 2400]))
            going = rng.choice(["良", "稍", "重", "不"], p=[0.65, 0.2, 0.1, 0.05])
            rclass = rng.choice(classes, p=[0.35, 0.3, 0.17, 0.1, 0.08])
            handicap = int(rng.random() < 0.12)
            jockeys = rng.choice(n_jockeys, fs, replace=False)
            front = (horse_style[idx] < 0.3).sum()
            pace = (front - 3) * 0.15                               # 先行馬多い→ハイペース
            rest = np.clip(di - last_run[idx], 0, 200)
            fresh = np.where(rest > 120, -0.25, np.where((rest > 30) & (rest < 70), 0.05, 0))
            score = (horse_ability[idx]
                     + (horse_pref_dirt[idx] if surface == "ダ" else -horse_pref_dirt[idx]) * 0.5
                     - np.abs(distance - horse_pref_dist[idx]) / 800
                     + jockey_skill[jockeys] + trainer_skill[horse_trainer[idx]]
                     + sire_effect[horse_sire[idx]] * (surface == "ダ")
                     + pace * (horse_style[idx] - 0.5) + fresh)
            true_p = np.exp(score * 1.4)
            true_p /= true_p.sum()
            # 市場：真の確率 + ノイズ、人気薄を過大評価
            noisy = np.log(true_p) + rng.normal(0, 0.35, fs)
            mkt = np.exp(noisy * 0.88)
            mkt /= mkt.sum()
            odds_final = np.round(np.maximum(1.0, 0.8 / mkt), 1)
            odds_pre = np.round(np.maximum(1.0, odds_final * np.exp(rng.normal(0, 0.08, fs))), 1)
            # 着順：Gumbel で Plackett-Luce をサンプリング
            g = np.log(true_p) + rng.gumbel(size=fs)
            order = np.argsort(-g)
            finish = np.empty(fs, int)
            finish[order] = np.arange(1, fs + 1)
            base_time = distance / 16.5 + (0.6 if surface == "ダ" else 0) * distance / 1000 \
                + {"良": 0, "稍": 0.4, "重": 0.9, "不": 1.4}[going]
            times =np.round(base_time + np.sort(rng.exponential(0.25, fs)).cumsum()[finish - 1], 1)
            l3 = np.round(35.5 - score * 0.4 + rng.normal(0, 0.5, fs), 1)
            c4 = np.clip(np.round(horse_style[idx] * fs + rng.normal(0, 1.5, fs)), 1, fs).astype(int)
            pn = 2 if fs <= 7 else 3
            place_mkt = np.clip(1 - (1 - mkt) ** (pn * 1.3), 0.06, 0.95)
            place_pay = np.round(np.maximum(100, 80 / place_mkt), -1)
            place_pre = np.round(np.maximum(1.0, place_pay / 100 * 0.85), 1)
            weight = 57 - (rng.random(fs) < 0.3) * 2 + handicap * rng.integers(-3, 3, fs)
            for k, h in enumerate(idx):
                rows.append({
                    "race_id": f"{day:%Y%m%d}{r + 1:02d}", "date": day.date().isoformat(),
                    "course": course, "surface": surface, "distance": distance, "going": going,
                    "race_class": rclass, "handicap": handicap, "race_number": r % 12 + 1,
                    "horse_id": f"H{h:05d}", "jockey_id": f"J{jockeys[k]:03d}",
                    "trainer_id": f"T{horse_trainer[h]:03d}", "sire_id": f"S{horse_sire[h]:02d}",
                    "horse_number": k + 1, "age": 2 + (di - horse_birth[h]) // 104,
                    "sex": "牡" if h % 3 else "牝", "weight_carried": float(weight[k]),
                    "body_weight": 470 + (h % 60) + int(rng.normal(0, 4)),
                    "odds_win_pre": float(odds_pre[k]), "odds_place_pre": float(place_pre[k]),
                    "finish_pos": int(finish[k]), "time_sec": float(times[k]),
                    "last3f": float(l3[k]), "corner4_pos": int(c4[k]),
                    "odds_win_final": float(odds_final[k]),
                    "place_payout": float(place_pay[k]) if finish[k] <= pn else 0.0,
                })
            last_run[idx] = di
    return pd.DataFrame(rows)
