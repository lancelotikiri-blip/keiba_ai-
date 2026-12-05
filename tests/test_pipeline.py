"""自動テスト: リークが無いこと・パイプラインが最後まで動くこと。"""
import numpy as np

from keiba_ai.config import FORBIDDEN_FEATURES, Config
from keiba_ai.data import make_synthetic, prepare
from keiba_ai.features import build_features
from keiba_ai.pipeline import run

RESULT_COLS = ["finish_pos", "time_sec", "last3f", "corner4_pos", "odds_win_final", "place_payout"]


def test_no_same_day_leak():
    """最終日の結果を入れ替えても、その日の特徴量は変わらない。"""
    runs = prepare(make_synthetic(n_days=80, seed=3))
    f1, feats = build_features(runs)
    last = runs["date"].max()
    r2 = runs.copy()
    m = r2["date"] == last
    rng = np.random.default_rng(0)
    for c in RESULT_COLS:
        r2.loc[m, c] = rng.permutation(r2.loc[m, c].values)
    r2 = prepare(r2.drop(columns=["win", "place", "margin", "field_size"]))
    f2, _ = build_features(r2)
    k = ["race_id", "horse_id"]
    a = f1[f1.date == last].set_index(k)[feats].sort_index()
    b = f2[f2.date == last].set_index(k)[feats].sort_index()
    changed = ((a - b).abs() > 1e-9) & ~(a.isna() & b.isna())
    assert not changed.any().any(), list(changed.columns[changed.any()])


def test_no_forbidden_features():
    runs = prepare(make_synthetic(n_days=40, seed=4))
    _, feats = build_features(runs)
    assert not set(feats) & FORBIDDEN_FEATURES


def test_end_to_end(tmp_path):
    runs = prepare(make_synthetic(n_days=240, seed=5))
    days = sorted(runs["date"].unique())
    n = len(days)
    cfg = Config(bootstrap_n=50)
    cfg.periods.train_start, cfg.periods.train_end = str(days[0])[:10], str(days[int(n * .6)])[:10]
    cfg.periods.valid_start, cfg.periods.valid_end = str(days[int(n * .6) + 1])[:10], str(days[int(n * .8)])[:10]
    cfg.periods.test_start = str(days[int(n * .8) + 1])[:10]
    res = run(runs, cfg, str(tmp_path), do_ablation=False, synthetic=True)
    assert (tmp_path / "report.md").exists()
    p = res["pred"]
    sums = p.groupby("race_id")["p_blend"].sum()
    assert np.allclose(sums, 1.0, atol=1e-6)
