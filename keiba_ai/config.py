"""設定値。設計ガイドの数値をここに集約する。"""
from dataclasses import dataclass, field


# ---------------------------------------------------------------------------
# 入力CSVの列名マッピング
#   左: このパイプライン内部の列名 / 右: あなたのCSVの列名
#   TARGET frontier JV や JRDB から書き出したCSVの見出しに合わせて右側を書き換える。
# ---------------------------------------------------------------------------
COLUMN_MAP = {
    # レース情報
    "race_id": "race_id",            # レースを一意に識別するID（例: 年+場+回+日+R）
    "date": "date",                  # 開催日 YYYY-MM-DD
    "course": "course",              # 競馬場（東京, 中山 ...）
    "surface": "surface",            # 芝 / ダ
    "distance": "distance",          # 距離(m)
    "going": "going",                # 馬場状態（良/稍/重/不）
    "race_class": "race_class",      # クラス（新馬, 未勝利, 1勝, 2勝, 3勝, OP, G3, G2, G1）
    "handicap": "handicap",          # ハンデ戦なら1
    "race_number": "race_number",    # 何R
    # 出走馬情報（出走前に分かる）
    "horse_id": "horse_id",
    "jockey_id": "jockey_id",
    "trainer_id": "trainer_id",
    "sire_id": "sire_id",
    "horse_number": "horse_number",  # 馬番
    "age": "age",
    "sex": "sex",                    # 牡/牝/セ
    "weight_carried": "weight_carried",  # 斤量
    "body_weight": "body_weight",        # 馬体重（当日発表）
    "odds_win_pre": "odds_win_pre",      # 買う時点の単勝オッズ（例: 発走10分前）
    "odds_place_pre": "odds_place_pre",  # 買う時点の複勝オッズ（下限値）
    # 結果（特徴量には直接使わない。過去走の集計と目的変数・払戻だけに使う）
    "finish_pos": "finish_pos",      # 確定着順（中止・失格は空欄）
    "time_sec": "time_sec",          # 走破タイム(秒)
    "last3f": "last3f",              # 上がり3F(秒)
    "corner4_pos": "corner4_pos",    # 4角通過順位
    "odds_win_final": "odds_win_final",  # 確定単勝オッズ（=単勝払戻/100）
    "place_payout": "place_payout",      # 複勝払戻（100円あたり、3着内のみ）
}

# 特徴量に入れてはいけない列（リーク監査で使う）
FORBIDDEN_FEATURES = {
    "finish_pos", "time_sec", "last3f", "corner4_pos", "odds_win_final",
    "place_payout", "win", "place", "margin", "odds_win_pre", "odds_place_pre",
    "market_p", "popularity", "remark", "passing", "popularity_final",
}

CLASS_RANK = {"新馬": 0, "未勝利": 0, "1勝": 1, "2勝": 2, "3勝": 3,
              "OP": 4, "L": 4, "G3": 5, "G2": 6, "G1": 7}
GOING_RANK = {"良": 0, "稍": 1, "重": 2, "不": 3}


@dataclass
class Periods:
    train_start: str = "2015-01-01"
    train_end: str = "2022-12-31"
    valid_start: str = "2023-01-01"
    valid_end: str = "2024-12-31"
    test_start: str = "2025-01-01"
    test_end: str = "2099-12-31"


@dataclass
class StrategyA:
    """上位人気狙い（単勝）"""
    odds_min: float = 2.5
    odds_max: float = 6.0
    min_prob: float = 0.25
    ev_threshold: float = 1.15
    max_bets_per_race: int = 1


@dataclass
class StrategyB:
    """荒れるレースの穴狙い（複勝）"""
    min_popularity: int = 4          # 4番人気以下
    ev_threshold: float = 1.30
    max_bets_per_race: int = 3
    wide_hole_min_pop: int = 6       # ワイドの「穴」= 6番人気以下
    wide_mid_pop: tuple = (2, 5)     # ワイドの「中穴」= 2〜5番人気


@dataclass
class Staking:
    bankroll: float = 1_000_000
    kelly_fraction: float = 0.25
    max_stake_ratio: float = 0.01    # 1点の上限 = 資金の1%
    max_daily_ratio: float = 0.10    # 1開催日の合計上限 = 資金の10%
    flat_stake: float = 100


@dataclass
class Routing:
    """荒れ判定スコアの分位で戦略を振り分ける"""
    upset_high_q: float = 0.70       # 上位30% → 戦略B
    upset_low_q: float = 0.50        # 下位50% → 戦略A、中間は見送り


@dataclass
class Config:
    periods: Periods = field(default_factory=Periods)
    strat_a: StrategyA = field(default_factory=StrategyA)
    strat_b: StrategyB = field(default_factory=StrategyB)
    staking: Staking = field(default_factory=Staking)
    routing: Routing = field(default_factory=Routing)
    takeout_win: float = 0.20
    smoothing_m: float = 30.0        # ベイズ平均の事前重み
    bootstrap_n: int = 2000          # 本番では10000推奨
    seed: int = 42
