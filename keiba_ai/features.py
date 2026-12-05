"""特徴量の作成。すべて「そのレースの前日まで」の情報だけで作る（as-of）。

設計ガイドの原則:
  1. 時点管理      … 過去走は shift(1)、関係者成績は closed='left' の時間窓
  2. リーク防止    … 確定結果は過去走の値としてのみ使う（FORBIDDEN_FEATURES で監査）
  3. レース内相対化 … 主要特徴量の z値・順位を追加
  4. 条件をそろえる … スピード指数は 競馬場×芝ダ×距離×馬場 の過去基準で補正
  5. ブロック単位   … FEATURE_BLOCKS でアブレーションできるようにする
"""
from __future__ import annotations

import numpy as np
import pandas as pd

from .config import CLASS_RANK, FORBIDDEN_FEATURES, GOING_RANK


# ---------------------------------------------------------------------------
# 補助関数
# ---------------------------------------------------------------------------
def _prior_daily_cumsum(df: pd.DataFrame, keys: list[str], cols: dict[str, str]) -> pd.DataFrame:
    """keys×日付ごとに集計し、「その日より前」の累積値を返す（当日は含めない）。"""
    agg = df.groupby(keys + ["date"]).agg(**{k: (v, "sum") for k, v in cols.items()}).reset_index()
    agg = agg.sort_values(keys + ["date"])
    for k in cols:
        agg[k] = agg.groupby(keys)[k].cumsum() - agg[k]
    return agg


def _rolling_window_rates(df: pd.DataFrame, key: str, days: int, m: float,
                          base_win: float, base_place: float, prefix: str) -> pd.DataFrame:
    """騎手・調教師などの直近N日の勝率・複勝率（当日を含まない、ベイズ平滑化つき）。"""
    d = df.groupby([key, "date"]).agg(starts=("win", "size"), wins=("win", "sum"),
                                      places=("place", "sum")).reset_index()
    d = d.sort_values([key, "date"])
    roll = (d.set_index("date").groupby(key)[["starts", "wins", "places"]]
            .rolling(f"{days}D", closed="left").sum().reset_index())
    roll = roll.fillna(0)
    out = pd.DataFrame({key: roll[key], "date": roll["date"]})
    out[f"{prefix}_starts"] = roll["starts"]
    out[f"{prefix}_win_rate"] = (roll["wins"] + m * base_win) / (roll["starts"] + m)
    out[f"{prefix}_place_rate"] = (roll["places"] + m * base_place) / (roll["starts"] + m)
    return out


def _hist(df: pd.DataFrame, col: str, n: int, how: str = "mean") -> pd.Series:
    """馬ごとに1走前までのローリング集計（df は horse_id, date で並んでいること）。"""
    sh = df.groupby("horse_id", sort=False)[col].shift(1)
    if how == "last":
        return sh
    r = sh.groupby(df["horse_id"], sort=False).rolling(n, min_periods=1)
    r = r.mean() if how == "mean" else r.max()
    return r.reset_index(level=0, drop=True).reindex(df.index)


# ---------------------------------------------------------------------------
# メイン
# ---------------------------------------------------------------------------
FEATURE_BLOCKS: dict[str, list[str]] = {}


def build_features(runs: pd.DataFrame, smoothing_m: float = 30.0) -> tuple[pd.DataFrame, list[str]]:
    df = runs.copy().sort_values(["date", "race_id", "horse_number"]).reset_index(drop=True)
    df["class_rank"] = df["race_class"].map(CLASS_RANK).fillna(2) if "race_class" in df else 2
    df["going_rank"] = df["going"].map(GOING_RANK).fillna(0) if "going" in df else 0
    df["is_dirt"] = (df["surface"].astype(str).str.startswith("ダ")).astype(int)
    df["heavy"] = (df["going_rank"] >= 2).astype(int)

    # ---- 過去走の値として使う「結果」系の列（このレース自体の値は特徴量にしない） ----
    fin = df["finish_pos"].fillna(df["field_size"])           # 中止は最下位扱い
    df["r_fin_ratio"] = fin / df["field_size"]
    df["r_margin"] = df["margin"] if "margin" in df else np.nan
    if "last3f" in df:
        df["r_l3f_rank"] = df.groupby("race_id")["last3f"].rank(method="min") / df["field_size"]
    else:
        df["r_l3f_rank"] = np.nan
    df["r_c4_ratio"] = df["corner4_pos"] / df["field_size"] if "corner4_pos" in df else np.nan
    df["r_good"] = (df["r_fin_ratio"] <= 0.34).astype(float)
    # 備考の出遅れ・不利（過去走の値としてのみ使う）
    if "remark" in df:
        df["r_trouble"] = df["remark"].astype(str).str.contains("出遅|不利|躓|挟|落鉄|斜行").astype(float)
        df.loc[df["remark"].isna(), "r_trouble"] = 0.0
    else:
        df["r_trouble"] = np.nan
    # コーナー4番手→着順の押し上げ、レースのペース×位置取り（列があるときだけ）
    df["r_gain"] = (df["corner4_pos"] - fin) / df["field_size"] if "corner4_pos" in df else np.nan
    if "race_pace_diff" in df:
        df["r_pace"] = df["race_pace_diff"].clip(-6, 6)
        df["r_front_fast"] = (1 - df["r_c4_ratio"]) * (-df["r_pace"])
    else:
        df["r_pace"] = np.nan
        df["r_front_fast"] = np.nan

    # スピード指数：同条件（競馬場×芝ダ×距離×重馬場）の「過去」平均・標準偏差で標準化
    if "time_sec" in df:
        tmp = df[["course", "is_dirt", "distance", "heavy", "date", "time_sec"]].copy()
        tmp["t2"] = tmp["time_sec"] ** 2
        tmp["n"] = tmp["time_sec"].notna().astype(int)
        tmp["time_sec"] = tmp["time_sec"].fillna(0)
        tmp["t2"] = tmp["t2"].fillna(0)
        keys = ["course", "is_dirt", "distance", "heavy"]
        base = _prior_daily_cumsum(tmp, keys, {"s": "time_sec", "s2": "t2", "n": "n"})
        df = df.merge(base, on=keys + ["date"], how="left")
        mu = df["s"] / df["n"]
        sd = np.sqrt(np.maximum(df["s2"] / df["n"] - mu ** 2, 1e-6))
        df["r_speed"] = np.where(df["n"] >= 30, (mu - df["time_sec"]) / sd, np.nan)
        df["r_speed"] = df["r_speed"] + (df["weight_carried"] - 55) * 0.05   # 斤量補正
        df = df.drop(columns=["s", "s2", "n"])
    else:
        df["r_speed"] = np.nan

    df = df.sort_values(["horse_id", "date"]).reset_index(drop=True)
    gh = df.groupby("horse_id")

    # ---- 能力ブロック ----
    df["speed_last"] = _hist(df, "r_speed", 1, "last")
    df["speed_max5"] = _hist(df, "r_speed", 5, "max")
    df["speed_avg3"] = _hist(df, "r_speed", 3)
    df["fin_ratio_avg3"] = _hist(df, "r_fin_ratio", 3)
    df["fin_ratio_last"] = _hist(df, "r_fin_ratio", 1, "last")
    df["margin_avg3"] = _hist(df, "r_margin", 3)
    df["margin_last"] = _hist(df, "r_margin", 1, "last")
    df["l3f_rank_avg3"] = _hist(df, "r_l3f_rank", 3)
    df["prev_class_rank"] = gh["class_rank"].shift(1)
    df["class_change"] = df["class_rank"] - df["prev_class_rank"]
    df["n_starts"] = gh.cumcount()
    df["career_place_rate"] = (gh["r_good"].cumsum() - df["r_good"] + 0.2 * 3) / (df["n_starts"] + 3)

    # ---- 状態ブロック ----
    df["days_since"] = (df["date"] - gh["date"].shift(1)).dt.days
    df["second_up"] = ((gh["date"].shift(1) - gh["date"].shift(2)).dt.days > 90).astype(int)
    df["layoff"] = (df["days_since"] > 90).astype(int)
    df["weight_carried_diff"] = df["weight_carried"] - gh["weight_carried"].shift(1)
    if "body_weight" in df:
        df["body_weight_diff"] = df["body_weight"] - gh["body_weight"].shift(1)
    else:
        df["body_weight"] = np.nan
        df["body_weight_diff"] = np.nan
    df["age_num"] = pd.to_numeric(df.get("age"), errors="coerce")
    df["is_female"] = (df.get("sex", "").astype(str) == "牝").astype(int)

    # ---- 適性ブロック ----
    df["dist_diff_prev"] = df["distance"] - gh["distance"].shift(1)
    df["surface_change"] = (df["is_dirt"] != gh["is_dirt"].shift(1)).astype(int) * (df["n_starts"] > 0)
    good_d = df["r_good"] * df["distance"]
    cum_gd = df.assign(gd=good_d).groupby("horse_id")["gd"].cumsum() - good_d
    cum_g = gh["r_good"].cumsum() - df["r_good"]
    df["dist_diff_best"] = df["distance"] - cum_gd / cum_g.replace(0, np.nan)
    sg = df.groupby(["horse_id", "is_dirt"])
    s_good = sg["r_good"].cumsum() - df["r_good"]
    s_n = sg.cumcount()
    df["surface_place_rate"] = (s_good + 0.2 * 3) / (s_n + 3)
    df["surface_starts"] = s_n
    hg = df.groupby(["horse_id", "heavy"])
    df["going_place_rate"] = (hg["r_good"].cumsum() - df["r_good"] + 0.2 * 3) / (hg.cumcount() + 3)

    # ---- 展開ブロック ----
    df["front_score"] = _hist(df, "r_c4_ratio", 5)
    df["prev_jockey"] = gh["jockey_id"].shift(1)

    # ---- 追加ブロック（馬ごと） ----
    df["gain_avg5"] = _hist(df, "r_gain", 5)
    df["trouble_last"] = _hist(df, "r_trouble", 1, "last")
    df["trouble_avg5"] = _hist(df, "r_trouble", 5)
    df["past_pace_avg5"] = _hist(df, "r_pace", 5)
    df["front_fast_avg5"] = _hist(df, "r_front_fast", 5)
    if "blinker" in df:
        prev_b = gh["blinker"].shift(1)
        df["blinker_first"] = ((df["blinker"] == 1) & (prev_b == 0)).astype(int)
        df["blinker_off"] = ((df["blinker"] == 0) & (prev_b == 1)).astype(int)

    df = df.sort_values(["date", "race_id", "horse_number"]).reset_index(drop=True)
    gr = df.groupby("race_id")
    df["n_front"] = (df["front_score"] < 0.3).astype(int).groupby(df["race_id"]).transform("sum")
    df["pace_index"] = df["n_front"] / df["field_size"]
    df["style_x_pace"] = (df["front_score"] - 0.5) * (df["pace_index"] - 0.2)
    df["post_ratio"] = df["horse_number"] / df["field_size"]
    df["weight_vs_race"] = df["weight_carried"] - gr["weight_carried"].transform("mean")

    # ---- 関係者ブロック（直近365日、当日を含まない） ----
    base_win = float((1 / df["field_size"]).mean())
    base_place = float((np.where(df["field_size"] <= 7, 2, 3) / df["field_size"]).mean())
    for key, prefix in [("jockey_id", "jockey"), ("trainer_id", "trainer")]:
        rates = _rolling_window_rates(df, key, 365, smoothing_m, base_win, base_place, prefix)
        df = df.merge(rates, on=[key, "date"], how="left")
    for key, prefix in [("owner_id", "owner"), ("breeder_id", "breeder")]:
        if key in df:
            rates = _rolling_window_rates(df, key, 730, smoothing_m, base_win, base_place, prefix)
            df = df.merge(rates, on=[key, "date"], how="left")
    df["jockey_change"] = ((df["prev_jockey"].notna()) & (df["prev_jockey"] != df["jockey_id"])).astype(int)
    prev_j = df[["prev_jockey", "date"]].rename(columns={"prev_jockey": "jockey_id"})
    jr = _rolling_window_rates(df, "jockey_id", 365, smoothing_m, base_win, base_place, "pj")
    prev_j = prev_j.merge(jr, on=["jockey_id", "date"], how="left")
    df["jockey_upgrade"] = df["jockey_win_rate"] - prev_j["pj_win_rate"].values

    # ---- 血統ブロック（種牡馬×芝ダの過去成績） ----
    if "sire_id" in df:
        df["_one"] = 1
        sire = _prior_daily_cumsum(df, ["sire_id", "is_dirt"], {"sw": "win", "sp": "place", "sn": "_one"})
        df = df.drop(columns="_one")
        df = df.merge(sire, on=["sire_id", "is_dirt", "date"], how="left")
        df["sire_surface_win"] = (df["sw"] + smoothing_m * base_win) / (df["sn"] + smoothing_m)
        df["sire_surface_place"] = (df["sp"] + smoothing_m * base_place) / (df["sn"] + smoothing_m)
        df = df.drop(columns=["sw", "sp", "sn"])
    else:
        df["sire_surface_win"] = np.nan
        df["sire_surface_place"] = np.nan
    if "damsire_id" in df and df["damsire_id"].notna().any():
        df["_one"] = 1
        ds = _prior_daily_cumsum(df, ["damsire_id", "is_dirt"], {"dw": "win", "dp": "place", "dn": "_one"})
        df = df.drop(columns="_one").merge(ds, on=["damsire_id", "is_dirt", "date"], how="left")
        df["damsire_surface_win"] = (df["dw"] + smoothing_m * base_win) / (df["dn"] + smoothing_m)
        df["damsire_surface_place"] = (df["dp"] + smoothing_m * base_place) / (df["dn"] + smoothing_m)
        df = df.drop(columns=["dw", "dp", "dn"])
    # セリ価格・日齢（出走前に分かる静的情報）
    if "sale_price" in df:
        df["sale_price_log"] = np.log1p(pd.to_numeric(df["sale_price"], errors="coerce"))
    if "birth_date" in df:
        df["age_days"] = (df["date"] - pd.to_datetime(df["birth_date"], errors="coerce")).dt.days

    # ---- レース内相対化 ----
    rel_cols = ["speed_max5", "speed_avg3", "fin_ratio_avg3", "margin_avg3", "l3f_rank_avg3",
                "jockey_win_rate", "trainer_win_rate", "career_place_rate", "sire_surface_win"]
    gr = df.groupby("race_id")
    for c in rel_cols:
        mu = gr[c].transform("mean")
        sd = gr[c].transform("std").replace(0, np.nan)
        df[f"{c}_z"] = (df[c] - mu) / sd
        df[f"{c}_rank"] = gr[c].rank(pct=True, ascending=c.startswith(("fin_", "margin", "l3f")))
    df["speed_gap_top"] = gr["speed_max5"].transform("max") - df["speed_max5"]

    # ---- 欠損フラグ ----
    df["no_history"] = (df["n_starts"] == 0).astype(int)
    df["no_speed"] = df["speed_max5"].isna().astype(int)

    # ---- 市場（特徴量には入れない。合成・比較・買い目判定用） ----
    inv = 1 / df["odds_win_pre"]
    df["market_p"] = inv / inv.groupby(df["race_id"]).transform("sum")
    df["popularity"] = df.groupby("race_id")["odds_win_pre"].rank(method="first")
    df["course_code"] = df["course"].astype("category").cat.codes

    FEATURE_BLOCKS.clear()
    FEATURE_BLOCKS.update({
        "base": ["distance", "is_dirt", "going_rank", "class_rank", "handicap", "field_size",
                 "horse_number", "post_ratio", "course_code", "weight_carried", "weight_vs_race",
                 "no_history", "no_speed"],
        "ability": ["speed_last", "speed_max5", "speed_avg3", "fin_ratio_avg3", "fin_ratio_last",
                    "margin_avg3", "margin_last", "l3f_rank_avg3", "prev_class_rank", "class_change",
                    "n_starts", "career_place_rate", "speed_gap_top"]
                   + [f"{c}_{s}" for c in rel_cols[:5] + ["career_place_rate"] for s in ("z", "rank")],
        "state": ["days_since", "second_up", "layoff", "weight_carried_diff", "body_weight",
                  "body_weight_diff", "age_num", "is_female"],
        "aptitude": ["dist_diff_prev", "surface_change", "dist_diff_best", "surface_place_rate",
                     "surface_starts", "going_place_rate"],
        "pace": ["front_score", "n_front", "pace_index", "style_x_pace"],
        "connections": ["jockey_starts", "jockey_win_rate", "jockey_place_rate", "trainer_starts",
                        "trainer_win_rate", "trainer_place_rate", "jockey_change", "jockey_upgrade"]
                       + [f"{c}_{s}" for c in ("jockey_win_rate", "trainer_win_rate") for s in ("z", "rank")],
        "pedigree": ["sire_surface_win", "sire_surface_place", "sire_surface_win_z", "sire_surface_win_rank"],
    })
    if "train_time" in df and df["train_time"].notna().any():
        g2 = df.groupby("race_id")["train_time"]
        df["train_time_z"] = (df["train_time"] - g2.transform("mean")) / g2.transform("std")
    if "wt_reduction" in df:
        df["is_apprentice"] = (df["wt_reduction"] > 0).astype(int)
    cand = ["trouble_last", "trouble_avg5", "sale_price_log", "age_days",
            "damsire_surface_win", "damsire_surface_place", "frame", "wt_reduction", "is_apprentice", "blinker", "blinker_first", "blinker_off",
            "kaisai_day", "weather_rank", "course_dir", "fillies_only", "age_restrict",
            "gain_avg5", "past_pace_avg5", "front_fast_avg5",
            "owner_starts", "owner_win_rate", "owner_place_rate",
            "breeder_starts", "breeder_win_rate", "breeder_place_rate", "train_time", "train_time_z"]
    FEATURE_BLOCKS["extra"] = [c for c in cand if c in df and df[c].notna().any()]
    if "handicap" not in df:
        df["handicap"] = 0
    feats = [c for b in FEATURE_BLOCKS.values() for c in b]
    leak = set(feats) & FORBIDDEN_FEATURES
    assert not leak, f"リークの恐れがある列が特徴量に入っています: {leak}"
    return df, feats
