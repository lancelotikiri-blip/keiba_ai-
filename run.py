"""コマンドライン入口。

  # 動作確認（合成データ）
  python run.py demo

  # 自分のデータで学習・評価
  python run.py train --data runs.csv --out output

  # JRA成績PDF由来の ml_dataset と払戻データで学習・評価
  python run.py train --ml data/ml_dataset.csv.gz --payouts data/payouts.csv.gz --out output

  # 当日の出馬表に確率と推奨買い目をつける
  python run.py predict --history runs.csv --card card.csv --model output/model.pkl
"""
import argparse

import pandas as pd

from keiba_ai.config import Config
from keiba_ai.adapters import attach_external, convert_ml_dataset, load_payouts
from keiba_ai.data import load_runs, make_synthetic, prepare
from keiba_ai.pipeline import predict_card, run


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    d = sub.add_parser("demo")
    d.add_argument("--out", default="output_demo")
    d.add_argument("--days", type=int, default=1000)
    t = sub.add_parser("train")
    t.add_argument("--data", help="パイプライン形式のCSV")
    t.add_argument("--ml", help="ml_dataset（JRA成績PDF由来）のCSV")
    t.add_argument("--payouts", help="払戻データ（ワイドに使う）")
    t.add_argument("--external", help="発走前オッズ・上がり3F・血統・調教などの追加データ（race_id, horse_number で結合）")
    t.add_argument("--out", default="output")
    t.add_argument("--no-ablation", action="store_true")
    p = sub.add_parser("predict")
    p.add_argument("--history", required=True)
    p.add_argument("--card", required=True)
    p.add_argument("--model", required=True)
    p.add_argument("--out", default="card_predictions.csv")
    a = ap.parse_args()

    cfg = Config()
    if a.cmd == "demo":
        raw = make_synthetic(n_days=a.days, seed=1)
        runs = prepare(raw)
        # 合成データは2015年から約10年分。期間をデータに合わせる
        days = sorted(runs["date"].unique())
        n = len(days)
        cfg.periods.train_start = str(days[0])[:10]
        cfg.periods.train_end = str(days[int(n * 0.6)])[:10]
        cfg.periods.valid_start = str(days[int(n * 0.6) + 1])[:10]
        cfg.periods.valid_end = str(days[int(n * 0.8)])[:10]
        cfg.periods.test_start = str(days[int(n * 0.8) + 1])[:10]
        res = run(runs, cfg, a.out, synthetic=True)
    elif a.cmd == "train":
        notes = []
        if a.ml:
            raw = convert_ml_dataset(a.ml)
            if a.external:
                raw = attach_external(raw, pd.read_csv(a.external))
            if raw["odds_win_pre"].equals(raw["odds_win_final"]):
                notes.append("発走前オッズが無いため、確定オッズで買い目を判定しています。"
                             "実際より回収率が高めに出る可能性があります。")
            runs = prepare(raw)
        elif a.data:
            runs = load_runs(a.data)
        else:
            ap.error("--data か --ml のどちらかを指定してください")
        pay = load_payouts(a.payouts) if a.payouts else None
        res = run(runs, cfg, a.out, do_ablation=not a.no_ablation, payouts=pay, notes=notes)
    else:
        hist = pd.read_csv(a.history)
        card = pd.read_csv(a.card)
        out = predict_card(hist, card, a.model)
        out.to_csv(a.out, index=False, encoding="utf-8-sig")
        print(out[out["推奨"] != ""].to_string(index=False))
        return
    print(res["metrics"].to_string(index=False))
    print(res["summary"].to_string(index=False))
    print(f"\nレポート: {a.out}/report.md")


if __name__ == "__main__":
    main()
