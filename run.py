"""コマンドライン入口。

  # 動作確認（合成データ）
  python run.py demo

  # 自分のデータで学習・評価
  python run.py train --data runs.csv --out output

  # 当日の出馬表に確率と推奨買い目をつける
  python run.py predict --history runs.csv --card card.csv --model output/model.pkl
"""
import argparse

import pandas as pd

from keiba_ai.config import Config
from keiba_ai.data import load_runs, make_synthetic, prepare
from keiba_ai.pipeline import predict_card, run


def main():
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    d = sub.add_parser("demo")
    d.add_argument("--out", default="output_demo")
    d.add_argument("--days", type=int, default=1000)
    t = sub.add_parser("train")
    t.add_argument("--data", required=True)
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
        res = run(load_runs(a.data), cfg, a.out, do_ablation=not a.no_ablation)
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
