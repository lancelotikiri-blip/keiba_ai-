# 中央競馬予想AI（設計ガイド準拠の実装）

「中央競馬予想AI：特徴量と評価方法の設計ガイド」をそのままコードにしたものです。
データを入れると、特徴量の作成から評価レポートまで一括で実行します。

```
特徴量(as-of) → GBDT(勝率・複勝率) → レース内正規化 → Isotonic較正 → 市場確率と合成(Benter)
        → 荒れ判定 → 戦略A(単勝)/戦略B(複勝)の振り分け → バックテスト → report.md
```

## 1. 準備

```bash
pip install -r requirements.txt     # LightGBM を入れること（無いと scikit-learn で代用）
python run.py demo                  # 合成データで動作確認（約1分）。output_demo/report.md を開く
```

合成データの数値には意味がありません。動作確認専用です。

## 2. データを用意する

1行 = 1頭 × 1レース のCSVを用意します。列名が違うときは `keiba_ai/config.py` の `COLUMN_MAP` の右側を自分のCSVの見出しに書き換えます。

| 列 | 内容 | 必須 |
| --- | --- | --- |
| race_id | レースID | ○ |
| date | 開催日（YYYY-MM-DD） | ○ |
| course / surface / distance | 競馬場 / 芝・ダ / 距離(m) | ○ |
| going / race_class / handicap / race_number | 馬場状態 / クラス / ハンデ戦=1 / R番号 | 推奨 |
| horse_id / jockey_id / trainer_id / sire_id | 馬・騎手・調教師・父のID | ○（sireは推奨） |
| horse_number / age / sex / weight_carried / body_weight | 馬番 / 年齢 / 性別 / 斤量 / 馬体重 | ○（年齢以降は推奨） |
| odds_win_pre / odds_place_pre | **買う時点**の単勝オッズ / 複勝オッズ下限 | ○（複勝は戦略Bに必要） |
| finish_pos / time_sec / last3f / corner4_pos | 確定着順 / タイム(秒) / 上がり3F / 4角順位 | ○ |
| odds_win_final / place_payout | 確定単勝オッズ / 複勝払戻(100円あたり) | ○ |

- データ源は JRA-VAN Data Lab（TARGET frontier JV で CSV 出力）や JRDB が使えます。
- `odds_win_pre` は「発走10分前」など、実際に買える時点のオッズを入れてください。確定オッズを入れると回収率が高めに出ます。手元に無い場合は前日オッズで代用し、その旨をメモしておきます。
- 期間は `config.py` の `Periods`（学習2015〜2022、検証2023〜2024、テスト2025〜）で変えられます。

### 2-1. JRA成績PDF由来のデータ（ml_dataset）を使う場合

`ml_dataset.csv.gz`（1行=1頭×1レース、217列）と `payouts.csv.gz`（全券種の払戻）をそのまま使えます。変換は `keiba_ai/adapters.py` が自動で行います（障害レースは除外）。

```bash
python run.py train --ml data/ml_dataset.csv.gz --payouts data/payouts.csv.gz --out output
```

このデータから追加で使っている情報：枠、減量騎手、ブリンカー（初着用・外し）、馬主・生産者の成績、開催何日目、天候、回り、コーナー4番手→着順の押し上げ、過去レースのペースと位置取り。払戻データでワイド（戦略B）も評価します。

### 2-2. このデータに無い情報を追加する

実際には存在するが、このデータに入っていない情報です。手に入ったら `race_id, horse_number` と下の列名を持つCSVを作り、`--external` で渡すと自動で結合され、特徴量に使われます。

| 列名 | 内容 | 入手先の例 | 効果 |
| --- | --- | --- | --- |
| odds_win_pre | 発走前（購入時点）の単勝オッズ | JRA-VAN の時系列オッズ | **最重要**。無いと確定オッズで判定するため回収率が高めに出る |
| odds_place_pre | 発走前の複勝オッズ | 同上 | 無い間は単勝オッズからの推定値で代用 |
| last3f | 各馬の上がり3F | JRA-VAN、TARGET の成績 | 能力の重要指標（上がり順位） |
| sire_id / damsire_id | 各馬の父・母父 | JRA-VAN の血統データ | 新馬・初ダート・距離替わりで効く |
| train_time | 最終追い切りタイム | JRA-VAN の坂路・ウッド調教 | 状態の変化をつかむ |

```bash
python run.py train --ml data/ml_dataset.csv.gz --payouts data/payouts.csv.gz \
    --external data/external.csv --out output
```

### 2-3. netkeibaから足りない情報を取る

`tools/netkeiba_fetch.py` で、上がり3F・父・母父・生年月日・セリ取引価格を取得できます。自分のPCで実行し、途中で止めても再実行すれば続きから再開します。

```bash
python tools/netkeiba_fetch.py races  --ml data/ml_dataset.csv.gz   # レースページ 約3.6万件
python tools/netkeiba_fetch.py horses                              # 馬ページ 約5.5万頭
python tools/netkeiba_fetch.py build  --out data/external.csv
python run.py train --ml data/ml_dataset.csv.gz --payouts data/payouts.csv.gz --external data/external.csv
```

- 1件ごとに2〜3秒あけるため、全件で40時間前後かかります。まず `--limit 50` で試してください。
- netkeibaの利用規約上、取得したデータは私的利用に限られます。リポジトリにコミットしない（`cache/` と `data/` は `.gitignore` 済み）、公開しない、`--delay` を短くしない。
- 獲得賞金・通算成績は「現在」の値で未来の情報を含むため、取得しません。
- 発走前オッズと調教タイムは、netkeibaの無料ページでは過去分が取れません（JRA-VAN等が必要）。

## 3. 学習・評価

```bash
python run.py train --data runs.csv --out output
```

`output/` に次のファイルができます。

| ファイル | 内容 |
| --- | --- |
| report.md | 確率の精度（市場比のlog gainと信頼区間）、較正、戦略別の回収率、年別・オッズ帯別、アブレーション |
| reliability.png | 信頼性曲線（灰色の帯が戦略Aの勝率0.2〜0.4） |
| bets_test.csv | テスト期間の全購入記録 |
| predictions_test.csv | テスト期間の全馬の確率 |
| model.pkl | 学習済みモデル一式 |

**見る順番：** ①「合成 − 市場 の log gain 差」の区間が0より上か → ② 0.2〜0.4帯の較正 → ③ 回収率の区間と「最高配当除く回収率」 → ④ 年別に崩れていないか。①が0をまたぐうちは、回収率がプラスでも運の可能性が高いです。

## 4. 当日の予測

```bash
python run.py predict --history runs.csv --card card.csv --model output/model.pkl
```

`card.csv` は当日の出馬表（結果列は空欄、`odds_win_pre` は購入時点の値）。全馬の確率と `推奨`（A:単勝 / B:複勝）を出力します。

## 5. 設定（config.py）

| 項目 | 既定値 | 意味 |
| --- | --- | --- |
| StrategyA | オッズ2.5〜6倍、確率25%以上、期待値1.15以上、1レース1頭 | 上位人気狙い |
| StrategyB | 4番人気以下、期待値1.30以上、1レース3頭まで | 荒れるレースの穴狙い（複勝） |
| Routing | 荒れ判定 上位30%→B、下位50%→A、中間は見送り | 使い分け |
| Staking | Kelly 1/4、1点上限1%、1日上限10% | 賭け金 |

しきい値は**検証期間の結果を見て**調整し、テスト期間は最後に1回だけ見ます。テストを見てから設定を変えたら、そのテスト期間はもう検証データです。

## 6. 構成

```
run.py                 入口（demo / train / predict）
keiba_ai/config.py     列名マッピング・期間・戦略の設定
keiba_ai/data.py       読み込み・検証・合成データ
keiba_ai/features.py   特徴量（能力・状態・適性・展開・関係者・血統、レース内相対化）
keiba_ai/model.py      GBDT・較正・Benter合成・荒れ判定
keiba_ai/evaluate.py   log loss / log gain / Brier / ECE / 較正の傾き / AUC / ブートストラップ
keiba_ai/backtest.py   戦略A・B、定額とKelly、集計
keiba_ai/pipeline.py   一括実行・レポート・当日予測
```

## 7. 未実装・次の拡張

- ワイド（戦略Bの「穴×中穴」）：組み合わせオッズのデータが必要なため未実装。現在は複勝のみ。
- 調教・馬具・JRDB独自指標：列を追加し、`features.py` の `FEATURE_BLOCKS` に新しいブロックとして足してアブレーションで確認する。
- ウォークフォワード検証：`Periods` をずらしながら `run()` を繰り返す。
- ランク学習（LambdaRank）：LightGBM の `LGBMRanker` に差し替え可能。
