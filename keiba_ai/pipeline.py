"""学習 → 較正 → 合成 → 評価 → バックテスト → レポート を一括で行う。"""
from __future__ import annotations

import os
import pickle

import numpy as np
import pandas as pd

from . import backtest as bt
from .config import Config
from .evaluate import gain_vs_market_ci, plot_reliability, prob_metrics, reliability_table
from .features import FEATURE_BLOCKS, build_features
from .wide import PlaceOddsModel, WideOddsModel, select_wide
from .model import (GBDT, HAS_LGB, BenterBlend, RaceCalibrator, UpsetModel, place_slots,
                    race_normalize, race_table)


def split(df: pd.DataFrame, cfg: Config):
    p = cfg.periods
    tr = df[(df["date"] >= p.train_start) & (df["date"] <= p.train_end)]
    va = df[(df["date"] >= p.valid_start) & (df["date"] <= p.valid_end)]
    te = df[(df["date"] >= p.test_start) & (df["date"] <= p.test_end)]
    return tr, va, te


def fit_models(tr, va, feats, cfg: Config, payouts: pd.DataFrame | None = None) -> dict:
    """学習期間でGBDT、検証期間で較正・合成・荒れ判定のしきい値を決める。"""
    art = {"features": feats}
    # 発走前の複勝オッズが無いときは、学習期間の払戻から推定するモデルを作る
    if tr["odds_place_pre"].isna().all():
        art["place_odds"] = PlaceOddsModel().fit(tr)
    if payouts is not None:
        art["wide_odds"] = WideOddsModel().fit(tr, payouts)
    # 勝率モデル
    win = GBDT(cfg.seed).fit(tr[feats], tr["win"].values, va[feats], va["win"].values)
    q_va = race_normalize(win.predict(va[feats]), va["race_id"])
    cal = RaceCalibrator().fit(q_va, va["win"].values)
    q_va_cal = cal.transform(q_va, va["race_id"])
    blend = BenterBlend().fit(q_va_cal, va["market_p"].values, va["race_id"], va["win"].values)
    # 複勝率モデル
    plc = GBDT(cfg.seed).fit(tr[feats], tr["place"].values, va[feats], va["place"].values)
    slots_va = place_slots(va["field_size"])
    qp_va = race_normalize(plc.predict(va[feats]), va["race_id"], slots_va)
    pcal = RaceCalibrator().fit(qp_va, va["place"].values)
    # 荒れ判定
    rt_tr, rt_va = race_table(tr), race_table(va)
    up = UpsetModel().fit(rt_tr)
    s_va = up.predict(rt_va)
    art.update(win=win, cal=cal, blend=blend, place=plc, pcal=pcal, upset=up,
               upset_hi=float(np.quantile(s_va, cfg.routing.upset_high_q)),
               upset_lo=float(np.quantile(s_va, cfg.routing.upset_low_q)))
    return art


def predict(df: pd.DataFrame, art: dict) -> pd.DataFrame:
    feats = art["features"]
    out = df.copy()
    if "place_odds" in art:
        miss = out["odds_place_pre"].isna()
        if miss.any():
            out.loc[miss, "odds_place_pre"] = art["place_odds"].predict(out[miss])
    out["p_model_raw"] = race_normalize(art["win"].predict(out[feats]), out["race_id"])
    out["p_model"] = art["cal"].transform(out["p_model_raw"].values, out["race_id"])
    out["p_blend"] = art["blend"].transform(out["p_model"].values, out["market_p"].values, out["race_id"])
    slots = place_slots(out["field_size"])
    qp = race_normalize(art["place"].predict(out[feats]), out["race_id"], slots)
    out["p_place"] = art["pcal"].transform(qp, out["race_id"], slots)
    out["p_uniform"] = 1 / out["field_size"]
    rt = race_table(out)
    rt["upset_score"] = art["upset"].predict(rt)
    out = out.merge(rt[["upset_score"]], left_on="race_id", right_index=True, how="left")
    out["route"] = np.where(out["upset_score"] >= art["upset_hi"], "B",
                            np.where(out["upset_score"] <= art["upset_lo"], "A", "見送り"))
    return out


def make_bets(pred: pd.DataFrame, cfg: Config, art: dict | None = None,
              payouts: pd.DataFrame | None = None) -> dict[str, pd.DataFrame]:
    a_all = bt.select_strategy_a(pred, cfg)
    b_all = bt.select_strategy_b(pred, cfg)
    a_rt = a_all[a_all["route"] == "A"]
    b_rt = b_all[b_all["route"] == "B"]
    out = {
        "戦略A 単勝（全レース）": a_all,
        "戦略A 単勝（荒れ判定 下位のみ）": a_rt,
        "戦略B 複勝（全レース）": b_all,
        "戦略B 複勝（荒れ判定 上位のみ）": b_rt,
        "使い分け（A単勝+B複勝）": pd.concat([a_rt, b_rt]),
    }
    if payouts is not None and art is not None and "wide_odds" in art:
        w_rt = select_wide(pred, payouts, art["wide_odds"], cfg, routes=("B",))
        w_all = select_wide(pred, payouts, art["wide_odds"], cfg, routes=None)
        out["戦略B ワイド（全レース）"] = w_all
        out["戦略B ワイド（荒れ判定 上位のみ）"] = w_rt
        out["使い分け（A単勝+Bワイド）"] = pd.concat([a_rt, w_rt])
    return {k: bt.apply_staking(v, cfg) if len(v) else v for k, v in out.items()}


def ablation(tr, va, feats, cfg: Config) -> pd.DataFrame:
    """特徴量ブロックを1つずつ外して、検証期間の log gain がどう変わるか。"""
    rows = []
    for blk in ["(全部)"] + [b for b in FEATURE_BLOCKS if b != "base"]:
        fs = feats if blk == "(全部)" else [f for f in feats if f not in FEATURE_BLOCKS[blk]]
        m = GBDT(cfg.seed).fit(tr[fs], tr["win"].values, va[fs], va["win"].values)
        q = race_normalize(m.predict(va[fs]), va["race_id"])
        w = va["win"].values == 1
        gain = (np.log(q[w]) + np.log(va["field_size"].values[w])).mean()
        rows.append({"外したブロック": blk, "特徴量数": len(fs), "検証 log gain": gain})
    t = pd.DataFrame(rows)
    t["全部との差"] = t["検証 log gain"] - t.loc[0, "検証 log gain"]
    return t


def _fmt(df: pd.DataFrame) -> str:
    d = df.copy()
    for c in d.columns:
        if d[c].dtype.kind == "f":
            if any(k in c for k in ("率", "回収", "DD")):
                d[c] = d[c].map(lambda v: f"{v:.1%}" if pd.notna(v) else "")
            elif "資金" in c:
                d[c] = d[c].map(lambda v: f"{v:,.0f}" if pd.notna(v) else "")
            else:
                d[c] = d[c].map(lambda v: f"{v:.4f}" if pd.notna(v) else "")
    return d.to_markdown(index=False) if _has_tabulate() else d.to_string(index=False)


def _has_tabulate() -> bool:
    try:
        import tabulate  # noqa: F401
        return True
    except ImportError:
        return False


def run(runs: pd.DataFrame, cfg: Config, outdir: str, do_ablation: bool = True,
        synthetic: bool = False, payouts: pd.DataFrame | None = None,
        notes: list[str] | None = None) -> dict:
    os.makedirs(outdir, exist_ok=True)
    df, feats = build_features(runs, cfg.smoothing_m)
    tr, va, te = split(df, cfg)
    if min(len(tr), len(va), len(te)) == 0:
        raise ValueError(f"期間に該当するデータがありません: 学習{len(tr)} 検証{len(va)} テスト{len(te)}")
    dropped = [f for f in feats if tr[f].nunique(dropna=True) <= 1]   # 学習期間で空欄・一定の列は除く
    feats = [f for f in feats if f not in dropped]
    art = fit_models(tr, va, feats, cfg, payouts)
    art["dropped_features"] = dropped
    pred = predict(te, art)
    pcols = {"一様分布": "p_uniform", "市場(発走前オッズ)": "market_p", "モデル(較正前)": "p_model_raw",
             "モデル(較正後)": "p_model", "合成(Benter)": "p_blend"}
    pm = prob_metrics(pred, pcols, cfg.bootstrap_n, cfg.seed)
    d_m, lo_m, hi_m = gain_vs_market_ci(pred, "p_model", cfg.bootstrap_n, cfg.seed)
    d_b, lo_b, hi_b = gain_vs_market_ci(pred, "p_blend", cfg.bootstrap_n, cfg.seed)
    rel = reliability_table(pred["p_blend"].values, pred["win"].values)
    plot_reliability(pred, {"market": "market_p", "model(cal)": "p_model", "blend": "p_blend"},
                     os.path.join(outdir, "reliability.png"))
    bets = make_bets(pred, cfg, art, payouts)
    summ = pd.DataFrame([bt.summarize(b, cfg, k) for k, b in bets.items()])
    key = "使い分け（A単勝+Bワイド）" if "使い分け（A単勝+Bワイド）" in bets else "使い分け（A単勝+B複勝）"
    combo = bets[key].copy()
    if combo.empty:
        combo = pd.concat([b for b in bets.values() if len(b)]) if any(len(b) for b in bets.values()) else combo
    if len(combo):
        combo["年"] = pd.to_datetime(combo["date"]).dt.year
        combo["オッズ帯"] = pd.cut(combo["odds_bet_pre"], [1, 2.5, 4, 6, 10, 20, 1000])
    by_year = bt.breakdown(combo, ["bet_type", "年"]) if len(combo) else pd.DataFrame()
    by_odds = bt.breakdown(combo, ["bet_type", "オッズ帯"]) if len(combo) else pd.DataFrame()
    abl = ablation(tr, va, feats, cfg) if do_ablation else pd.DataFrame()
    imp = art["win"].importance(feats).head(20)

    # 保存
    with open(os.path.join(outdir, "model.pkl"), "wb") as f:
        pickle.dump({"art": art, "cfg": cfg}, f)
    combo.drop(columns=[c for c in combo.columns if c.startswith("r_")]).to_csv(
        os.path.join(outdir, "bets_test.csv"), index=False, encoding="utf-8-sig")
    pred[["race_id", "date", "horse_id", "horse_number", "odds_win_pre", "market_p", "p_model",
          "p_blend", "p_place", "upset_score", "route", "finish_pos"]].to_csv(
        os.path.join(outdir, "predictions_test.csv"), index=False, encoding="utf-8-sig")

    lines = ["# 競馬予測モデル 評価レポート", ""]
    if synthetic:
        lines += ["> **注意：合成データでの動作確認です。数値に実際の意味はありません。**", ""]
    for n_ in (notes or []):
        lines += [f"> **注意：** {n_}", ""]
    if "place_odds" in art:
        lines += ["> 複勝オッズは発走前の値が無いため、学習期間の払戻から単勝オッズで推定した値で判定しています。", ""]
    lines += [
        f"- 学習: {tr['date'].min():%Y-%m-%d}〜{tr['date'].max():%Y-%m-%d}（{tr['race_id'].nunique():,}レース）",
        f"- 検証: {va['date'].min():%Y-%m-%d}〜{va['date'].max():%Y-%m-%d}（{va['race_id'].nunique():,}レース）",
        f"- テスト: {te['date'].min():%Y-%m-%d}〜{te['date'].max():%Y-%m-%d}（{te['race_id'].nunique():,}レース）",
        f"- GBDT: {'LightGBM' if HAS_LGB else 'scikit-learn HistGradientBoosting（LightGBM未導入）'} / 特徴量 {len(feats)}個",
        f"- データが無く使えなかった特徴量: {', '.join(dropped) if dropped else 'なし'}",
        f"- 合成の重み: α(モデル)={art['blend'].alpha:.3f}, β(市場)={art['blend'].beta:.3f}",
        "", "## 1. 確率の精度（テスト期間）", "", _fmt(pm), "",
        f"- モデル(較正後) − 市場 の log gain 差: {d_m:+.4f}（95%CI [{lo_m:+.4f}, {hi_m:+.4f}]）",
        f"- 合成 − 市場 の log gain 差: {d_b:+.4f}（95%CI [{lo_b:+.4f}, {hi_b:+.4f}]）",
        "- 区間が0より上なら「市場より正確」と言える。0をまたぐうちは優位性は未確認。",
        "", "## 2. 較正（合成確率、テスト期間）", "", "![reliability](reliability.png)", "", _fmt(rel), "",
        "## 3. バックテスト（テスト期間、払戻は確定オッズ）", "", _fmt(summ), "",
        f"### 年別（{key}）", "", _fmt(by_year), "",
        f"### オッズ帯別（{key}）", "", _fmt(by_odds), "",
    ]
    if not abl.empty:
        lines += ["## 4. 特徴量ブロックのアブレーション（検証期間）", "",
                  "差がマイナス＝そのブロックを外すと悪化（＝役に立っている）。", "", _fmt(abl), ""]
    if len(imp):
        lines += ["## 5. 重要度上位20（gain）", "", _fmt(imp.rename("gain").reset_index().rename(columns={"index": "特徴量"})), ""]
    lines += ["## チェックリストとの対応", "",
              "- リーク監査: 確定結果・オッズ列は特徴量から除外（assertで検査済み）",
              "- 時系列・レース単位の分割、テスト期間は最後に1回だけ評価",
              "- 確率はレース内で正規化し、検証期間でIsotonic較正",
              "- 市場・一様分布と比較、回収率はレース単位ブートストラップで区間推定",
              "- 最高配当を除いた回収率・年別・オッズ帯別を確認"]
    with open(os.path.join(outdir, "report.md"), "w", encoding="utf-8") as f:
        f.write("\n".join(lines))
    return {"metrics": pm, "summary": summ, "ablation": abl, "pred": pred, "bets": bets, "art": art}


def predict_card(history: pd.DataFrame, card: pd.DataFrame, model_path: str) -> pd.DataFrame:
    """当日の出馬表（結果列は空欄、オッズは購入時点の値）に確率と推奨買い目をつける。"""
    from .data import prepare
    with open(model_path, "rb") as f:
        obj = pickle.load(f)
    art, cfg = obj["art"], obj["cfg"]
    card = card.copy()
    card["_card"] = 1
    allr = prepare(pd.concat([history, card], ignore_index=True))
    df, _ = build_features(allr, cfg.smoothing_m)
    today = df[df["_card"] == 1]
    pred = predict(today, art)
    a = bt.select_strategy_a(pred, cfg)
    b = bt.select_strategy_b(pred, cfg)
    a = a[a["route"] == "A"]
    b = b[b["route"] == "B"]
    pred["推奨"] = ""
    pred.loc[pred.index.isin(a.index), "推奨"] = "A:単勝"
    pred.loc[pred.index.isin(b.index), "推奨"] = "B:複勝"
    cols = ["race_id", "horse_number", "horse_id", "odds_win_pre", "odds_place_pre", "market_p",
            "p_blend", "p_place", "upset_score", "route", "推奨"]
    return pred[cols].sort_values(["race_id", "horse_number"])
