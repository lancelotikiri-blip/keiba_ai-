"""モデル: GBDT → レース内正規化 → Isotonic較正 → 市場確率との合成（Benter方式）。
あわせて、レース単位の「荒れ判定」モデルもここに置く。"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from sklearn.isotonic import IsotonicRegression
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler

try:
    import lightgbm as lgb
    HAS_LGB = True
except ImportError:          # LightGBMが無い環境では scikit-learn で代用
    from sklearn.ensemble import HistGradientBoostingClassifier
    HAS_LGB = False

EPS = 1e-6


# ---------------------------------------------------------------------------
# GBDT
# ---------------------------------------------------------------------------
class GBDT:
    def __init__(self, seed: int = 42):
        self.seed = seed
        self.model = None

    def fit(self, X: pd.DataFrame, y: np.ndarray, X_val=None, y_val=None):
        if HAS_LGB:
            self.model = lgb.LGBMClassifier(
                n_estimators=3000, learning_rate=0.03, num_leaves=31, min_child_samples=100,
                subsample=0.8, subsample_freq=1, colsample_bytree=0.7, reg_lambda=1.0,
                random_state=self.seed, verbose=-1)
            kw = {}
            if X_val is not None:
                kw = dict(eval_set=[(X_val, y_val)],
                          callbacks=[lgb.early_stopping(100, verbose=False)])
            self.model.fit(X, y, **kw)
        else:
            self.model = HistGradientBoostingClassifier(
                max_iter=400, learning_rate=0.05, max_leaf_nodes=31, min_samples_leaf=100,
                l2_regularization=1.0, early_stopping=True, validation_fraction=0.1,
                random_state=self.seed)
            self.model.fit(X, y)
        return self

    def predict(self, X: pd.DataFrame) -> np.ndarray:
        return self.model.predict_proba(X)[:, 1]

    def importance(self, cols: list[str]) -> pd.Series:
        if HAS_LGB:
            return pd.Series(self.model.booster_.feature_importance("gain"), index=cols).sort_values(ascending=False)
        return pd.Series(dtype=float)


# ---------------------------------------------------------------------------
# レース内正規化・較正・合成
# ---------------------------------------------------------------------------
def place_slots(field_size: pd.Series) -> np.ndarray:
    return np.where(field_size <= 7, 2, 3)


def race_normalize(p: np.ndarray, race_id: pd.Series, total: np.ndarray | float = 1.0) -> np.ndarray:
    s = pd.Series(p, index=race_id.index).groupby(race_id).transform("sum").values
    out = p / np.maximum(s, EPS) * total
    return np.clip(out, EPS, 0.99)


class RaceCalibrator:
    """Isotonic回帰で較正し、再びレース内で合計をそろえる。"""
    def __init__(self):
        self.iso = IsotonicRegression(out_of_bounds="clip", y_min=EPS, y_max=0.99)

    def fit(self, p, y):
        self.iso.fit(p, y)
        return self

    def transform(self, p, race_id, total=1.0):
        return race_normalize(np.maximum(self.iso.predict(p), EPS), race_id, total)


def _race_softmax(score: np.ndarray, codes: np.ndarray, n_races: int) -> np.ndarray:
    mx = np.full(n_races, -np.inf)
    np.maximum.at(mx, codes, score)
    e = np.exp(score - mx[codes])
    s = np.zeros(n_races)
    np.add.at(s, codes, e)
    return e / s[codes]


class BenterBlend:
    """p_i ∝ exp(α log q_model + β log q_market) を条件付きロジットで推定する。"""
    def __init__(self):
        self.alpha, self.beta = 1.0, 0.0

    def fit(self, q_model, q_market, race_id, win):
        codes, uniq = pd.factorize(race_id)
        n = len(uniq)
        lm, lk = np.log(np.clip(q_model, EPS, 1)), np.log(np.clip(q_market, EPS, 1))
        w = np.asarray(win) == 1

        def nll(theta):
            p = _race_softmax(theta[0] * lm + theta[1] * lk, codes, n)
            return -np.log(np.clip(p[w], EPS, 1)).sum()

        res = minimize(nll, x0=[0.5, 0.5], method="Nelder-Mead")
        self.alpha, self.beta = res.x
        return self

    def transform(self, q_model, q_market, race_id):
        codes, uniq = pd.factorize(race_id)
        score = self.alpha * np.log(np.clip(q_model, EPS, 1)) + self.beta * np.log(np.clip(q_market, EPS, 1))
        return _race_softmax(score, codes, len(uniq))


# ---------------------------------------------------------------------------
# 荒れ判定（レース単位）
# ---------------------------------------------------------------------------
UPSET_FEATURES = ["field_size", "handicap", "class_rank", "is_dirt", "distance", "going_rank",
                  "race_number", "fav_odds", "second_odds", "market_entropy", "pace_index",
                  "n_front", "share_no_history"]


def race_table(df: pd.DataFrame) -> pd.DataFrame:
    """馬単位の表からレース単位の表を作る（すべて発走前に分かる値）。"""
    g = df.groupby("race_id")
    rt = g.agg(date=("date", "first"), field_size=("field_size", "first"),
               handicap=("handicap", "first"), class_rank=("class_rank", "first"),
               is_dirt=("is_dirt", "first"), distance=("distance", "first"),
               going_rank=("going_rank", "first"),
               race_number=("race_number", "first") if "race_number" in df else ("field_size", "first"),
               pace_index=("pace_index", "first"), n_front=("n_front", "first"),
               share_no_history=("no_history", "mean"))
    rt["fav_odds"] = g["odds_win_pre"].min()
    rt["second_odds"] = g["odds_win_pre"].apply(lambda s: np.sort(s.values)[1] if len(s) > 1 else np.nan)
    rt["market_entropy"] = g["market_p"].apply(lambda p: -(p * np.log(p + EPS)).sum())
    # 荒れラベル：勝ち馬が4番人気以下（発走前オッズの順位）
    winner_pop = df[df["win"] == 1].groupby("race_id")["popularity"].min()
    rt["upset"] = (winner_pop.reindex(rt.index) >= 4).astype(int)
    return rt


class UpsetModel:
    def __init__(self):
        self.model = make_pipeline(StandardScaler(), LogisticRegression(max_iter=1000))

    def fit(self, rt: pd.DataFrame):
        X = rt[UPSET_FEATURES].fillna(rt[UPSET_FEATURES].median())
        self.med = rt[UPSET_FEATURES].median()
        self.model.fit(X, rt["upset"])
        return self

    def predict(self, rt: pd.DataFrame) -> np.ndarray:
        return self.model.predict_proba(rt[UPSET_FEATURES].fillna(self.med))[:, 1]
