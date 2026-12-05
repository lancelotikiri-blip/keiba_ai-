"""手元データ（JRA成績PDFから作った ml_dataset）をパイプラインの形式に変換する。

ml_dataset にある列のうち、出走前に分かるもの・過去走の集計に使うものだけを移す。
このデータに無い情報（発走前オッズ・各馬の上がり3F・各馬の血統・調教）は空欄の列として用意し、
あとから別のデータを結合すれば、そのまま特徴量に使われるようにしてある。
"""
from __future__ import annotations

import numpy as np
import pandas as pd

CLASS_FROM_LABEL = {"新馬": "新馬", "未勝利": "未勝利", "1勝クラス": "1勝", "500万円以下": "1勝",
                    "2勝クラス": "2勝", "1000万円以下": "2勝", "3勝クラス": "3勝", "1600万円以下": "3勝",
                    "オープン": "OP"}
GRADE_MAP = {"GI": "G1", "GII": "G2", "GIII": "G3", "L": "L"}
GOING_MAP = {"良": "良", "稍重": "稍", "重": "重", "不良": "不"}
WEATHER_RANK = {"晴": 0, "曇": 1, "小雨": 2, "雨": 3, "小雪": 4, "雪": 5}

# 外部データで埋める予定の列（いまは空欄）
EXTERNAL_COLUMNS = {
    "odds_win_pre": "発走前（購入時点）の単勝オッズ。JRA-VANの時系列オッズ等",
    "odds_place_pre": "発走前の複勝オッズ。無い間は単勝オッズからの推定値で代用",
    "last3f": "各馬の上がり3F",
    "sire_id": "各馬の父",
    "damsire_id": "各馬の母父",
    "train_time": "最終追い切りのタイム（坂路・ウッド）",
    # tools/netkeiba_fetch.py で取得できるもの
    "remark": "備考（出遅れ・不利など。過去走の値としてのみ使う）",
    "sale_price": "セリ取引価格（万円）",
    "birth_date": "生年月日",
    "nk_horse_id": "netkeibaの馬ID",
}


def convert_ml_dataset(path: str, include_jump: bool = False) -> pd.DataFrame:
    ml = pd.read_csv(path, low_memory=False, encoding="utf-8-sig")
    if not include_jump:
        ml = ml[ml["is_jump"] != 1]
    surface = np.where(ml["surface"].astype(str).str.contains("ダ"), "ダ", "芝")
    rclass = ml["grade"].map(GRADE_MAP).fillna(ml["class_label"].map(CLASS_FROM_LABEL)).fillna("OP")
    going = ml["going"].map(GOING_MAP).fillna("良")
    out = pd.DataFrame({
        # レース
        "race_id": ml["race_id"].astype(str),
        "date": ml["date"],
        "course": ml["venue"],
        "surface": surface,
        "distance": ml["distance"],
        "going": going,
        "race_class": rclass,
        "handicap": ml["wt_type_handicap"].fillna(0).astype(int),
        "race_number": ml["race_no"],
        "kaisai_day": ml["kaisai_day"],
        "weather_rank": ml["weather"].map(WEATHER_RANK),
        "course_dir": ml["course_dir"].map({"右": 0, "左": 1, "直線": 2}),
        "fillies_only": ml["fillies_only"],
        "age_restrict": ml["age_up"],
        # 出走馬（出走前に分かる）
        "horse_id": ml["horse_key"],
        "jockey_id": ml["jockey"].fillna("不明"),
        "trainer_id": ml["trainer"].fillna("不明"),
        "owner_id": ml["owner_raw"].fillna("不明"),
        "breeder_id": ml["breeder_raw"].fillna("不明"),
        "birth_region": ml["birth_region"],
        "horse_number": ml["um"],
        "frame": ml["wk"],
        "age": ml["age"],
        "sex": ml["sex"],
        "weight_carried": ml["wt_carried"],
        "wt_reduction": ml["wt_reduction"],
        "body_weight": ml["body_weight"],
        "blinker": ml["blinker"],
        # 市場（このデータは確定オッズのみ）
        "odds_win_pre": ml["odds"],
        "odds_win_final": ml["odds"],
        "popularity_final": ml["popularity"],
        # 結果（過去走の集計・ラベル・払戻にだけ使う）
        "finish_pos": ml["finish_pos"].where(ml["status"].isna() | (ml["status"] == "降着")),
        "time_sec": ml["time_sec"],
        "corner4_pos": ml["pos_c4"],
        "corner3_pos": ml["pos_c3"],
        "first_corner_pos": ml["pos_first_corner"],
        "race_pace_diff": ml["pace_diff"],      # 前半3F − 後半3F（レース全体）
        "race_first3f": ml["first_3f"],
        "place_payout": ml["place_payout"].fillna(0),
    })
    for c in ["last3f", "sire_id", "damsire_id", "train_time", "remark", "sale_price", "birth_date"]:
        out[c] = np.nan
    out["odds_place_pre"] = np.nan
    return out


def load_payouts(path: str) -> pd.DataFrame:
    p = pd.read_csv(path, encoding="utf-8-sig")
    p["race_id"] = p["race_id"].astype(str)
    return p


def attach_external(runs: pd.DataFrame, ext: pd.DataFrame, on=("race_id", "horse_number")) -> pd.DataFrame:
    """外部データ（発走前オッズ・上がり3F・血統・調教など）を結合する。
    ext には on の列と、EXTERNAL_COLUMNS のうち持っている列を入れる。"""
    ext = ext.copy()
    ext["race_id"] = ext["race_id"].astype(str)
    cols = [c for c in ext.columns if c in EXTERNAL_COLUMNS]
    base = runs.drop(columns=[c for c in cols if c in runs.columns])
    return base.merge(ext[list(on) + cols], on=list(on), how="left")
