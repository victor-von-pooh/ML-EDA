# ML-EDA

「機械学習を全て GUI 上で行う」構想のうち, 「データの分析」の段階を担うライブラリ. 機械学習に使うデータを読み込み, 分析し, 前処理して学習用に書き出す. 画面のアプリは [ML-Fathom](https://github.com/victor-von-pooh/ML-Fathom).

## できること

表, 時系列, 画像, 文, 点群, 音声のように形式の違うデータを読み込み, 探索的に分析する (EDA). 分析したデータは, 前処理のレシピに従って学習用のデータセットに書き出す. 書き出したデータセットは, [ML-Found](https://github.com/victor-von-pooh/ML-Found) の学習スクリプトがそのまま読み込める.

- **読み込み**: 拡張子と中身からデータの形式を判定する (csv, tsv, json, jsonl, parquet, xlsx, npy など. 文字コードと区切り文字も推定)
- **分析**: 列の型を推定し, 統計量, ヒストグラム, 相関, 目的変数との関連の強さ, 時系列の間隔と周期を求める. 気付き (欠損の多い列, ID らしい列, リークの疑い, クラスの偏りなど) も挙げる
- **前処理**: 前処理の手順を並べたもの (レシピ) を YAML で書く. 標準化や欠損の補完のようにデータから値を求める手順は, 分割した後の学習用データだけで当てはめ, 検証用とテスト用のデータには同じ値を使う
- **書き出し**: 次の 3 つを 1 つのディレクトリに書き出す. 分割ごとのデータ, 当てはめた値を含むレシピ, データセットの説明 (`dataset.yaml`)
- **ファイルの組**: 画像と領域, 多視点の撮影と点群のように, 正解がファイルになっているデータを, データセットのバージョン 2 の形式で書き出して読む. 1 件ごとの前処理 (大きさをそろえるなど) をかけた場合はバージョン 3 になる
- **モデルに必要な情報**: 書き出したデータセットから, モデルの入力の形状と出力の数を返す. 分割したデータそのものは読まない (`model_inputs`)
- **推論時の前処理**: 新しいデータに, 学習時と同じレシピと 1 件ごとの前処理をかける
- **記録した軌跡**: 強化学習の軌跡を, 1 ステップを 1 行とする表として読む (ML-Found が評価時に書き出すものと, 手元の CSV や Parquet). 次の項目を要約する: エピソードの長さ, 報酬の和, 観測と行動の値, 安全上の制約の結果, 行動を選んだ確率の列の有無と値の範囲
- **ランキングの反応の表**: 推薦の学習に使う, 1 行が 1 つの反応である表を, ML-Quest のランキングの雛形と同じ決まりで読む. ユーザーの数, アイテムの数, 反応の数, ユーザーごとの反応の数の分布, アイテムの人気の偏り, 時刻の範囲, 除いた行の数を要約する. 表示したが選ばれなかったアイテムを示すフラグの列があれば, その行を表示だけの記録として分ける. この記録は負例と評価に使える
- **クラスタリングの表**: 1 行が 1 つの対象であるクラスタリング用の表を, 分析結果の保存のためにバージョン 2 のデータセットとして書き出して読む (学習には元の表のファイルを渡す). 学習の前に, 列の特徴量をそのまま k-means で分けたグループ (または指定したグループ) を要約する. 要約にはグループごとの行の数, 割合, 安定性, 列の平均または最頻値が入り, ML-Quest のクラスタリングの雛形が返すグループの要約と同じ形になる
- **異常検知の表**: 正常な行が大半で, 異常の正解ラベルが無いか少ししかない表を分析する (異常な行の数と割合, 正解ラベルの列のエラーなど). 書き出すときは, 学習用データには正常な行だけを入れ, 異常な行は検証用とテスト用に振り分ける (`task: anomaly`)
- **介入の記録の表**: クーポンを無作為に配った記録のように, 処置の列と結果の列がある表を分析する (処置群と対照群の行の数, 結果の差, 特徴量のバランス, 処置の後に決まる列など). 書き出すときは, 全ての分割に処置群と対照群の両方を入れる (`task: uplift`)
- **値段を変えた記録の表**: 試しに値段を変えたときの売れ行きの記録 (商品の特徴, 値段, 販売数, 原価) を分析する (値段の幅と種類の数, 値段と販売数の関係, 商品ごとに試した値段, 値段と他の列の関係など). 値段を入力に含めて販売数を予測する学習のために, 値段が分割ごとに偏らないように書き出す (`task: price`)
- **需要の記録の表**: 商品ごと, 日ごとの販売数の記録 (商品の ID, 日付, 販売数, 商品の特徴, 在庫数) を分析する (日付の範囲, 曜日ごとの販売数, 商品ごとの記録日数と欠損日, 在庫が 0 の日など). 予測期間の需要を分位点で予測する学習のために, 1 行を (商品, 発注を決める日) の組として書き出す. このとき, 予測期間が分割の境目をまたがないようにする (`task: demand`)

## どのアプリから使われるか

| アプリ | 使う機能 |
| --- | --- |
| ML-Fathom (データの分析) | 読み込み, 分析, 前処理のレシピ, 書き出し, 表の 1 ページ分の表示 (`frame_view`), 書き出したデータセットの一覧, `model_inputs`, グループの要約 (`describe_groups`), 介入の記録の要約 (`describe_uplift`), 値段を変えた記録の要約 (`describe_price`), 需要の記録の要約 (`describe_demand`), 2 つの列の散布図と 2 次元の図の点 (`describe_scatter`, `describe_projection`, `suggest_pair`) |
| ML-Quest (問題の設定) | データの読み込み設定 (`Data.source`), レシピの雛形と反映, ファイルの組を書き出すときの設定, 手元のデータから作る回答の候補 |
| ML-CreateArchitecture (モデルの作成) | `model_inputs` を使い, モデル定義の入力と出力をデータセットに合わせる |
| ML-Found | `task_from_dataset` が `dataset.yaml` を読む (`ml_eda` は使わない). 逆に, ML-Found が評価時に書く軌跡 (`trajectories/`) を ML-EDA が読む |
| ML-Inference, ML-Provide | 書き出したデータセットの読み込み (`load_dataset`, `load_items`), 推論時の前処理, 書き出し (`export_dataset` など). ML-Inference はグループの要約の形式 (`describe_groups`) も使う |

## 導入

```bash
git clone https://github.com/victor-von-pooh/ML-EDA.git
cd ML-EDA
python -m venv .venv
source .venv/bin/activate
pip install -e ".[all]"     # parquet, Excel, 画像, 文のサブワード分割, WAVE 以外の音声も使う場合 (基本の機能だけなら pip install -e . でもよい)
pip install -e ".[dev,all]" # テストも動かす場合
```

PyPI には公開していない. 別の環境 (学習用のプロジェクトなど) に入れるときは `pip install "ml-eda[all] @ git+https://github.com/victor-von-pooh/ML-EDA.git"` を使う. Python 3.10 以上が必要.

## 使い方

### 読み込みと分析

```python
from ml_eda import detect, load_data, profile

detect("titanic.csv")                 # 使える読み込み方の候補 (可能性の高い順)
data = load_data("titanic.csv")       # 形式を判定して読み込む (Data)
data.kind                             # table, timeseries など
data.frame                            # pandas の DataFrame
result = profile(data, target="Survived")   # JSON にできる辞書

for item in result["findings"]:       # 気付き
    print(item["severity"], item["code"], item["message"])
```

`profile` の結果には次のキーがある.

- `overview`: 行数, 重複など
- `columns`: 列ごとの型と統計量
- `correlations`: 数値の列どうしの相関
- `associations`: カテゴリの列どうしの関連
- `target`: 目的変数の分布と, 各列との関連の強さの順位
- `timeseries`: 時系列の間隔, 欠損, 周期の候補
- `anomaly`: `task="anomaly"` の場合に, 正解ラベルの付いた行の数と, 異常な行の数と割合
- `findings`: 気付き

日時の列がある表は時系列として読み, 時刻の順に並べる. 列は `time_column` で指定でき, `kind="table"` を渡すと時系列として扱わない. 読み込みの設定は `load_data(path, sep=";", encoding="cp932")` のように渡す.

先頭に説明の行がある CSV (気象庁の CSV など) は, `suggest_shape(path)` で列の名前の行, データの始まる行, 使う列の案を出し, その `options` を `load_data` に渡して読む. `derive` で, 条件から作る列 (降水量が 1 以上なら 1 など) も読み込みの段で足せる.

```python
from ml_eda import load_data, suggest_shape

shape = suggest_shape("weather.csv")
data = load_data("weather.csv", **shape["options"], derive=[
    {"name": "umbrella", "column": "降水量の合計(mm)", "compare": ">=",
     "value": 1},
])
```

期間を分けて落とした同じ列の表は, `load_tables` で縦につないで 1 つのデータとして読む. 全てのファイルを同じ読み込みと設定で読み, 列の名前か型が先頭のファイルと違えばエラーで止まる. 前のファイルと全ての列が同じ行 (期間の端の重なり) は外す.

```python
from ml_eda import load_tables

data = load_tables(["weather_2023.csv", "weather_2024.csv"])
data.source["parts"]   # つないだファイルごとの行の数と, 外した行の数
```

画像, 文, 点群, 撮影, 音声のディレクトリの中にある, 読み込んだディレクトリの外を指すシンボリックリンクは, 既定では読まない. 読まなかった理由は表の `error` に残す. 共有の保存先へのリンクを読むには `load_data(path, follow_links=True)` とする. バージョン 2 の書き出しと `normalize_capture` も, 既定ではディレクトリの外のファイルをコピーせず, 引数 `follow_links=True` を渡すとリンクをたどる.

### 前処理と書き出し

```yaml
# recipe.yaml
format_version: 1
target: Survived
task: classification          # classification, regression, forecasting, none
steps:
  - {op: drop_columns, columns: [PassengerId, Name, Ticket, Cabin]}
  - {op: impute, columns: [Age], strategy: median, indicator: true}
  - {op: impute, columns: [Embarked], strategy: most_frequent}
  - {op: one_hot, columns: auto}
  - {op: standardize, columns: [Age, Fare]}
split: {method: stratified, valid: 0.2, test: 0.1, seed: 0}
```

```python
from ml_eda import export_dataset, preview

preview(data, "recipe.yaml", 4)      # 4 つ目の手順をかける前と後
export_dataset(data, "recipe.yaml", "datasets/titanic")
```

使える手順は `describe_steps()` で一覧にできる (行の集計 `aggregate_rows`, 記録の無い日の 0 埋め `fill_dates`, 列の削除, 行の絞り込み, 型の変換, 欠損の補完と欠損行の削除, 重複の削除, 外れ値の切り詰め, 対数変換, 標準化, 最小最大正規化, ワンホットエンコード, ラベルエンコード, 日時の分解, 時系列のラグと移動平均, 正解を先へずらす `lead`, 条件から列を作る `condition`). `columns: auto` は, 目的変数などを除いた列のうち, 手順に合う型 (数値かカテゴリ) の列を指す. 行の集計と記録の無い日の 0 埋めは, 読み込んだ表の行の形を整える手順で, 手順の先頭に置く (同じ商品の同じ日の行を足し合わせる, 売れなかった日を販売数 0 の行で埋めるなど. 0 埋めは選んだときだけかける).

時系列で何期先の値を当てる表は, `lead` で目的変数を先の値に置き換えて作る. 例えば「その日までの記録から, 3 日後に傘が要るか」は次のように書く. `lead` より前の `lag` は今の値から過去の値の列を作り, `lead` の後の `condition` は 3 日後の降水量から正解を作る. 推論のときは `lead` をかけない. 回帰と時系列の予測では, レシピの `targets` (列の名前の並び) か `lead` の `mode: range` で, 正解の列を複数にできる (`dataset.yaml` の `targets`, `arrays` の目的の値は (件数, 正解の列の数)). 決まりは [docs/DESIGN.md](docs/DESIGN.md) の 7 の節.

```yaml
target: 降水量
task: classification
steps:
  - {op: lag, columns: [降水量], lags: [1, 2], windows: [7]}
  - {op: lead, horizon: 3, time: 日付}
  - {op: condition, column: 降水量, compare: ">=", value: 1, positive: 要る, negative: 要らない}
  - {op: drop_missing}
split: {method: time, valid: 0.2}
```

分割の方法は次の通り.

- `random`: 無作為に分ける
- `stratified`: 目的変数の割合を保って分ける
- `time`: 時刻の順に分け, 最後の部分を検証用とテスト用にする
- `group`: `column` の値が同じ行を同じ分割に入れる
- `group_time`: `column` の値が同じ行を同じ分割に入れ, 後から現れた値を検証用とテスト用にする
- `stratified_group`: `column` の値が同じ行を同じ分割に入れ, 目的変数の割合もなるべくそろえる
- `none`: 分けない

目的変数が欠損している行は, 既定 (`unlabeled: drop`) では除く. 分割の設定に `unlabeled: keep` を書くと, 除かずに `unlabeled` の分割 (`unlabeled.parquet`) に残す (半教師あり学習や異常検知のため). 前処理の値は学習用データだけで当てはめ, 正解の無い行には推論時と同じようにかける. `tensors("unlabeled")` は特徴量だけを返す.

異常検知 (正常な行が大半で, 異常の正解ラベルが無いか少ししかない表) は `task: anomaly` で書く. 正解ラベルの列 (`target`) は, 異常を 1 か真, 正常を 0 か偽にする. 正解ラベルの無い表では `target` を書かず, 全ての行を正常と見なす. 分割の方法は `random` だけで, 学習用データには正常な行だけを入れ, 異常な行は検証用とテスト用に振り分ける. `unlabeled: normal` を書くと, 正解ラベルが欠損している行を正常と見なす. レシピの `id` に行の ID の列を書くと, その列は全ての分割に元の値のまま残る (書かなければ行の位置を表す `row_id` が入る). `dataset.yaml` の `anomaly` には, 分割ごとに正常な行, 正常と見なした行, 異常な行の数が入る.

```yaml
task: anomaly
target: is_anomaly
id: reading_id
steps:
  - {op: standardize, columns: auto}
split: {method: random, valid: 0.2, test: 0.2, seed: 0, unlabeled: normal}
```

介入の効果の推定 (クーポンを配ったときに, 顧客ごとに購入の確率や金額がどれだけ上がるか) は `task: uplift` で書く. 処置は無作為に割り当てた記録であることを前提にする. 結果の列 (`target`) と処置の列 (`treatment`. 配った場合は 1 か真, 配らなかった場合は 0 か偽) は必ず書く. 結果の種類 (`outcome`) は `binary` (購入したかを表す 0 と 1) か `amount` (購入額) で, 書かなければ値から決める. 分割の方法は `stratified` だけで, 処置 (`binary` では処置と結果の組) で層を作り, 全ての分割に処置群と対照群を入れる. 処置の列は学習に使う列から除き, 全ての分割に元の 0 と 1 の値で残す (`dataset.treatment(split)`). 行の ID の扱いは異常検知と同じ. `dataset.yaml` の `uplift` には, 分割ごとの各群の行の数, 結果の平均と差が入る.

```yaml
task: uplift
target: bought
treatment: coupon
outcome: binary
id: customer_id
steps:
  - {op: standardize, columns: auto}
split: {method: stratified, valid: 0.2, test: 0.2, seed: 0}
```

```python
from ml_eda import describe_uplift

summary = describe_uplift("coupons.csv", "coupon", "bought", id="customer_id")
summary["groups"]      # treated と control それぞれの rows と mean (結果の平均)
summary["effect"]      # 結果の平均の差 (処置群 - 対照群)
summary["balance"]     # 列ごとの標準化平均差 (smd). 大きい順
summary["findings"]    # small_group, treatment_imbalance, post_treatment など
```

価格の最適化 (値段を変えたときの販売数を予測し, 候補の中から利益の大きい値段を選ぶ) は `task: price` で書く. 値段は試しに変えた記録 (無作為に近い) であることを前提にする. 販売数の列 (`target`) と値段の列 (`price`) は必ず書き, 原価の列 (`cost`) と商品の ID の列 (`product`) は任意. 値段の列は学習に使う列の最後に入る. 値段の列にかけられる手順は `clip`, `log`, `standardize`, `minmax` だけ. 全ての分割に, 前処理をかける前の値段 (`price_raw`. `dataset.price(split)`), 原価 (`dataset.cost(split)`), 商品の ID が元の値のまま残る. 分割の方法は `stratified` だけで, 値段の順位で 5 つに分けた区分で層を作る. 候補の値段での入力は `dataset.price_inputs(split, prices)` で得る (値段の列だけを候補の値段に置き換え, 学習用データで当てはめた手順をかける). 行の ID の扱いは異常検知と同じ. `dataset.yaml` の `price` には, 分割ごとの値段の範囲, 販売数の平均, 原価の平均が入る.

```yaml
task: price
target: units
price: price
cost: unit_cost
product: product_id
steps:
  - {op: log, columns: [price]}
  - {op: standardize, columns: auto}
split: {method: stratified, valid: 0.2, test: 0.2, seed: 0}
```

```python
from ml_eda import describe_price, load_dataset

summary = describe_price("sales.csv", "price", "units", cost="unit_cost",
                         product="product_id")
summary["price_stats"]  # 値段の範囲, 種類の数, 幅
summary["relation"]     # 順位相関, 弾力性の目安, 値段の区分ごとの販売数
summary["products"]     # 商品ごとに試した値段の数と範囲
summary["findings"]     # single_price_products, narrow_price_range など

dataset = load_dataset("datasets/sales")
x = dataset.price_inputs("test", dataset.price("test") * 1.1)  # 1 割上げた値段
```

需要予測 (予測期間の需要を分位点で予測し, 損の比から決まる分位点で発注数を決める) は `task: demand` で書く. 日ごとの販売数の列 (`target`), 商品の ID の列 (`product`), 日付の列 (`date`) は必ず書き, 在庫数の列 (`stock`) は任意. 書き出す 1 行は (商品, 発注を決める日) の組で, 発注を決める日は最も早い日から `interval` 日ごとに置く (既定は `horizon` と同じ). 目的変数は, 発注を決める日から `horizon` 日 (既定は 7) の販売数の合計 `demand`. 比較の基準は, その前の `horizon` 日の合計 `demand_previous` (`dataset.previous(split)`). 欠損日を含む期間では合計を作らない. 在庫数は発注を決める日の値を残す (`dataset.stock(split)`). 過去の販売数は, 値を学習する手順より前に置いた `lag` で, 日ごとの行から作る. 分割の方法は `time` だけで, 予測期間が分割の境目をまたぐ行は除く. `dataset.yaml` の `demand` には, 分割ごとの日付の範囲, 合計の平均, 予測期間に在庫 0 の日を含む行の数が入る.

```yaml
task: demand
target: units
product: product_id
date: date
stock: stock
horizon: 7
steps:
  - {op: lag, columns: [units], lags: [1, 7], windows: [7, 28],
     by: [product_id], time: date, freq: 1D}
  - {op: datetime_parts, columns: [date], parts: [weekday, month]}
  - {op: standardize, columns: auto}
split: {method: time, valid: 0.2, test: 0.2}
```

```python
from ml_eda import describe_demand, load_dataset

summary = describe_demand("daily_sales.csv", "product_id", "date", "units",
                          stock="stock", horizon=7)
summary["weekdays"]  # 曜日ごとの販売数の平均
summary["products"]  # 商品ごとの記録日数, 欠損日, 在庫が 0 の日
summary["findings"]  # date_gaps, short_history, stockout_days など

dataset = load_dataset("datasets/daily_sales")
x, y = dataset.arrays("test")         # y は予測期間の販売数の合計
baseline = dataset.previous("test")   # 前の期間と同じ数を発注する場合の基準
stock = dataset.stock("test")         # 発注を決める日の在庫数
```

### 画像, 文, 点群, 音声

次のデータも `load_data` で読める: 画像のディレクトリ (`<クラス>/<画像>` の構成か, ファイルの列とラベルの列を持つ CSV を直下に置いた構成ならラベル付き. 6 段下のフォルダまで読む. 直下に列 `file_name` を持ちラベルの列を持たない `metadata.csv` を置くと, 説明文などの列も画像ごとの行に入る. Hugging Face の imagefolder と同じ置き方), 1 行 1 文の `.txt` か, 1 ファイル 1 文の `.txt` のディレクトリ (`<クラス>/<文>.txt` ならラベル付き. 文の末尾の改行は除く), 点群 (`.ply`, `.pcd`, `.xyz`, `.npy`. 1 ファイルか `<クラス>/<点群>`). このとき表 (`data.frame`) は 1 行が 1 件の概要 (画像なら幅, 高さ, ラベル) で, 中身は `data.load_item(i)` で読む. 分析の気付きには, 大きさのばらつきなどが加わる.

音声 (`.wav` の PCM と 32 bit 浮動小数点. 1 ファイルか `<クラス>/<音声>`) も `load_data` で読める (種類は `audio`). FLAC, MP3, Ogg (Vorbis, Opus), AIFF を読むには soundfile が必要 (`[all]` か `[audio]` で入る). 表にはサンプリング周波数, チャンネル数, 長さなどが入る. `data.load_item(i)` か `read_audio(ファイル)` は, `samples` ((サンプル数, チャンネル数) の float32) と `sample_rate` を返す. 先頭の数秒だけを読むには `data.load_item(i, seconds)` とする. 分析の気付きには, サンプリング周波数のばらつき, 長さ, 無音, 音割れが加わる. ディレクトリの直下に `metadata.csv` (列 `file_name` に音声の場所, ほかの列に `text` などの正解. Hugging Face の audiofolder と同じ置き方) を置くと, その列も音声ごとの行に入る. 1 ファイル 1 文の文のディレクトリも同じく `metadata.csv` の列を文ごとの行に読む (翻訳の正解の文など. 列 `file_name` に文のファイルの場所を書く). 表の列の名前が読み込みの列 (`text` など) と重なるときは, 表の列の名前を変えるよう案内して止まる.

学習用にするには, レシピに 1 件ごとの前処理 (`item_steps`) を書く.

```yaml
target: label
task: classification
item_steps:
  - {op: resize, width: 64, height: 64}   # 画像. 文は {op: vocabulary, length: 128}
  - {op: normalize}                       # 点群は sample_points と normalize_cloud
split: {method: stratified, valid: 0.2}
```

音声では, サンプリング周波数, チャンネル数, 長さをそろえる.

```yaml
target: label
task: classification
item_steps:
  - {op: resample, rate: 16000}           # method: sinc (既定) か linear
  - {op: mix_channels, channels: 1}
  - {op: fix_length, seconds: 1.0}        # align: start (既定) か center
steps:
  - {op: filter_rows, column: error, compare: isna}   # 読めなかったファイルを除く
split: {method: stratified, valid: 0.2}
```

文の分割方法 (文字単位 `char`, 単語単位 `word`, サブワード単位 `subword`) は, 分析結果の `result["items"]["tokenizers"]` が勧める. 勧めるときは, 一部の文で語彙の大きさ, 1 文あたりのトークン数, 語彙に無いトークンの割合を比べる. `recommended` はそのまま `item_steps` に入れられる. サブワード単位には `tokenizers` が必要 (`[all]` か `[text]` で入る).

既製のモデル (BERT など) の重みで学習する場合は, 自前の語彙の代わりに既製のモデルの tokenizer で番号にする (`{op: pretrained_tokenizer, model: bert-base-uncased, length: 128}`). 1 件は `input_ids` と `attention_mask` の 2 行の配列になり, 当てはめたレシピにモデルの名前とリビジョンが残る. `transformers` が必要 (`[huggingface]` で入る. `[all]` には入らない). 初めて使うモデルは tokenizer を Hugging Face から取りに行く.

既製の音声のモデル (wav2vec2 や Whisper など) の重みで学習する場合は, 1 件ごとの前処理の最後に, そのモデルが学習したときと同じ特徴の抽出をかける (`{op: pretrained_feature_extractor, model: facebook/wav2vec2-base, seconds: 1.0}`). 前に `resample` でモデルの標本化の周波数にそろえ, `mix_channels` で 1 チャンネルにする. 長さはこの手順の `seconds` でそろえ, `fix_length` は前に置かない. 周波数がモデルと違えば止まる. 1 件は feature extractor が返す入力の配列になり (wav2vec2 系は波形を `seconds` の長さにパディングするか切ったもの, Whisper は 30 秒分の対数メル), 当てはめたレシピにモデルの名前, リビジョン, transformers のバージョンが残る. 依存は文と同じ `[huggingface]`.

既製の画像のモデル (ViT や画像の説明文のモデルなど) の重みで学習する場合は, 1 件ごとの前処理の最後に, そのモデルが学習したときと同じ大きさと正規化をかける (`{op: pretrained_image_processor, model: google/vit-base-patch16-224}`). `normalize` は学習用のデータから平均と標準偏差を求めるので, 既製のモデルには使わない (一緒に置くと止まる). 1 件は画像の前処理器が返す `pixel_values` になり (ViT は (3, 224, 224)), 当てはめたレシピにモデルの名前, リビジョン, transformers のバージョンが残る. 依存は文と同じ `[huggingface]`.

文字起こしや翻訳のように文を出すモデルを学習する場合は, 正解の文の列を `target` にし, タスクは書かずに, 正解の文の手順で既製のモデルの tokenizer にかける (`target_steps: [{op: pretrained_tokenizer, model: openai/whisper-tiny, length: 128, language: japanese, task: transcribe}]`). `language` と `task` は Whisper のように先頭に言語と課題の番号を付ける tokenizer で使い, 付けられない tokenizer では止まる. 長さの上限は, モデルの設定に `max_target_positions` があればその値 (Whisper は 448). 正解は分割ごとに番号の並びと注意のマスクの 2 行の配列 (`train_target_items.npy`) になり, `arrays` と `tensors` の目的の値として返る. 番号は tokenizer が付ける特別な番号を含めたままで, 長さを超える文と, 特別な番号の文字 (`<|endoftext|>` など) を含む文は止まる. 正解の文は tokenizer に正解の側として渡す (`text_target`. Marian のように元と先で語彙が違うモデルのため). T5 や Marian のように tokenizer が始まりの番号を付けないモデルでは, モデルの設定の `decoder_start_token_id` を並びの頭に足し, `state` の `start` に残す. 終わりの番号 (`state` の `eos`) は tokenizer の `eos_token_id`, `sep_token_id`, モデルの設定の `eos_token_id` の順に決め, GPT-2 のように tokenizer が付けないときは並びの後ろに足して `state` の `end` に残す. 全ての件の先頭の番号は `state` の `prefix` に残る. wav2vec2 のように設定の `architectures` が `ForCTC` で終わるモデルでは, `state` の `decoding` を `ctc` にし (それ以外は `autoregressive`), 始まりの番号も終わりの番号も足さず (`eos` も `null`), 詰め物の番号を CTC の空白として `state` の `blank` にも書く. 学習と推論はこの `decoding` で文の戻し方を決める. 音声は `pretrained_feature_extractor` の `seconds` で決まった長さにそろえる. 学習用の正解の文の番号のうち 1 割を超えて語彙に無い文字 (知らない語の番号) になると止まる (英語の wav2vec2 のように語彙が大文字だけのモデルでは, 正解の文を大文字にそろえる). Marian の tokenizer を読むには sentencepiece が要る (`[huggingface]` で入る). 推論の `transform_item` にはこの手順をかけない. 長さは `suggest_target_length(texts, params)` で, 全ての正解の文が収まる長さを先に求められる (モデルの上限を超える文があれば, その数も返す. 手順の一覧は `describe_target_steps()`). 画像の説明文も同じく, 画像のフォルダの `metadata.csv` の説明文の列を `target` にし, 画像を `pretrained_image_processor` にかける.

話している区間や鳥の声の区間のように, 1 つの音声の中の時間の区間を正解にする場合は, 音声のディレクトリの直下に `segments.csv` を置く. 列は `file_name` (音声の場所. `metadata.csv` と同じ書き方), `start` と `end` (区間の始まりと終わりの秒), `label` (区間の種類) で, 1 行が 1 つの区間になる. 1 つの音声に何行あってもよく, 区間どうしが重なってもよい. 読み込むと, 音声ごとの区間の並びが列 `segments` に入る (JSON の文字. 区間の無い音声は `[]`). 終わりが音声の長さを超える区間は音声の終わりで切り, 表にあって音声の無い行とともに分析の気付きに出す. 読めない行 (秒が数でない, 始まりが終わり以上, 始まりが音声の長さ以上など) は, 何が悪いかを書いて止まる. この列を `target` にし, 正解の手順の `segment_frames` で刻みごとのクラスにする.

```yaml
target: segments
item_steps:
  - {op: resample, rate: 16000}
  - {op: mix_channels, channels: 1}
  - {op: fix_length, seconds: 10.0}       # 刻みの数はこの秒数から決まる
target_steps:
  - {op: segment_frames, step: 0.02}      # 刻みの秒 (0.005 以上. 既定 0.02)
split: {method: random, valid: 0.2}
```

正解は分割ごとに (件数, 刻みの数, クラスの数) の `uint8` の配列 (`train_target_items.npy`) になり, 刻みの時間の半分以上がそのクラスの区間に入っていれば 1 が立つ. 刻みの数は, 長さをそろえる秒数 (`fix_length` か `pretrained_feature_extractor` の `seconds`) を刻みの秒で割った数で, 割り切れなければ切り上げる. 長さをそろえる手順が無いレシピと, `fix_length` の `align: center` は止まる. 刻みの秒が 0.005 より細かいレシピも止まる (モデルが出す刻みは多くが 0.02 秒で, それより細かい正解はモデルが出せないため). クラスは学習用の分割に出た種類を名前の順に並べたもので, 当てはめたレシピの `state` に `classes`, `step`, `seconds` が残る. 検証用かテスト用に学習用に無い種類があると止まる. 区間そのもの (秒) は分割の表の列 `segments` に残るので, 推論の結果と秒で比べられる. この手順に transformers は要らない.

雑音の除去のように, 入力も正解も音声の課題では, 雑音の入った入力の音声と雑音の無い正解の音声を 1 つのフォルダに置き, 直下の `metadata.csv` の `file_name` で入力を, 別の列 (名前は自由. 例 `clean`) で正解の音声を指す. 空でない値が全て音声の場所 (音声の拡張子で終わる文字) の列を正解の音声の列として読み, 指された音声は入力の件にしない (`noisy/` と `clean/` に分けて置いても, `clean` はクラスにならない). 列の値は音声の場所にそろい, 見つからない音声を指す値は欠損 (正解の無い件) になって分析の気付きに出る.

```text
noisy_speech/
├── metadata.csv   # file_name,clean の 2 列 (例: noisy/00.wav,clean/00.wav)
├── noisy/00.wav
└── clean/00.wav
```

```yaml
target: clean
item_steps:
  - {op: resample, rate: 16000}
  - {op: mix_channels, channels: 1}
  - {op: fix_length, seconds: 4.0}
target_steps:
  - {op: align_audio}                     # 値は上の 3 つの手順から読む
split: {method: random, valid: 0.2}
```

正解の手順の `align_audio` は, 正解の音声を 1 件ごとの前処理の `resample`, `mix_channels`, `fix_length` と同じ値で処理し, 入力と同じ形の (チャンネル数, サンプル数) にする. 正解は分割ごとに (件数, チャンネル数, サンプル数) の `float32` の配列 (`train_target_items.npy`) になる. 手順の値は 1 件ごとの前処理だけに書く (入力と正解の前処理がずれないように). 3 つの手順のどれかが無いレシピと, 既製のモデルの特徴の抽出があるレシピは止まる. 1 つの正解の音声を指す件 (同じ音声に違う雑音を足した件など) が学習用と検証用にまたがると気付きが出るので, そのときは分割を `{method: group, column: clean}` にする. 推論で新しい正解の音声を同じ形にするには, 読み込んだ `data` の `data.file_loader(列の値)` で読んだ音声を `align_target_audio(音声, recipe["item_steps"])` に渡す (列の値はフォルダからの場所).

`load_dataset(...).tensors("train")` は配列とラベルを返す. 配列の形状は, 画像なら (件数, チャンネル数, 高さ, 幅), 音声なら (件数, チャンネル数, サンプル数). ただし既製の音声のモデルの特徴を取り出した場合は feature extractor が返す形, 既製の画像のモデルの前処理をかけた場合は画像の前処理器が返す形になる (上を参照).

### 学習で使う

```python
from ml_eda import load_dataset

dataset = load_dataset("datasets/titanic")
x_train, y_train = dataset.tensors("train")     # PyTorch のテンソル (arrays で numpy)
x_valid, y_valid = dataset.tensors("valid")
dataset.info["classes"]                         # 分類のクラス (番号の順)
dataset.transform(new_frame)                    # 新しいデータに同じ前処理をかける (推論時)
dataset.shape(new_frame)                        # 先頭の行の集計と 0 埋めだけをかけた表 (transform の行と合う)
```

ML-Found の学習スクリプトでは, `TensorDataset(*dataset.tensors("train"))` を `DataLoader` に渡す. 入力の次元数は `len(dataset.features)`, 分類のクラスの数は `len(dataset.info["classes"])`.

モデルに必要な情報 (入力の形状と型, 出力の数. 文なら語彙の大きさ `vocabulary` も) は, `model_inputs` で分かる. 分割したデータそのものは読まない.

```python
from ml_eda import model_inputs

model_inputs("datasets/titanic")
# {"inputs": [{"name": "x", "shape": [None, 10], "dtype": "float32"}],
#  "task": "classification", "target": "Survived",
#  "classes": ["0", "1"], "target_kind": None, "outputs": 2}
```

`outputs` は, 分類ならクラスの数, 回帰と時系列予測なら 1. 区間の正解の手順で書き出したものは区間のクラスの数で, `classes` は区間のクラス, `target_kind` は `segments` になり, `target_segments` に刻みの秒 `step`, そろえた秒数 `seconds`, 1 件の刻みの数 `frames` が入る (それ以外は `None`). 区間の列の名前は `from ml_eda import SEGMENTS_COLUMN` で読める. 正解の音声を入力にそろえる手順で書き出したものはチャンネル数で, `target_kind` は `audio` になる. ファイルの組 (バージョン 2 と 3) の場合は次の通り (docs/DESIGN.md の「モデルの入力」).

- 画像と領域: 入力は `[None, チャンネル数, 高さ, 幅]`, 出力は背景を含む領域のクラスの数
- 撮影と点群: 入力は `[None, 入力の点の数, 3]`, 出力は出力する点の数

### 入力と正解がファイルの組 (バージョン 2 と 3)

画像と領域, 多視点の撮影と点群のように, 正解が列ではなくファイルになっているデータは, `dataset.yaml` のバージョン 2 の形式で書き出し, `load_items` で読む (正解が列のデータはバージョン 1). 詳しくは [docs/DESIGN.md](docs/DESIGN.md) の「書き出しのバージョン 2」.

```python
from ml_eda import export_capture_clouds, export_image_masks, load_items

export_image_masks("raw/images", "raw/masks", "datasets/shapes",
                   classes={0: "background", 1: "object"},
                   origin={"type": "annotation", "name": "塗り分け"})
dataset = load_items("datasets/shapes")
item = dataset.split("train")[0]     # {"id", "image", "mask", ...} の配列
paths = dataset.split("train", read=False)[0]   # 配列の代わりにファイルのパス
```

正解のファイルが無い入力 (領域の無い画像など) は, 既定では除く. `split={"unlabeled": "keep"}` を渡すと `unlabeled` の分割に書き出し, `load_items` はその件の正解を None で返す.

撮影と点群の対 (`export_capture_clouds`) では, 姿勢と点群に同じ平行移動をかけ, 姿勢から求めた物体の中心を原点にする. 縮尺は変えず, 実寸 (メートル) のまま残す. 深度の測り方 (`depth: z`) と画素の中心の位置 (`pixel_center: 0.5`) は, 説明の `entries.capture.convention` に書く. 推論時は, 新しい撮影に `normalize_capture` で同じ正規化をかけ, `read_capture` で `load_items` と同じ形に読む (点群は `read_cloud` で読む). 動作確認用のサンプルデータは `ml_eda.synthetic` の `write_image_masks` と `write_shape_captures` で作れる (`count` と `seed` で物体の数をばらつかせる).

```python
from ml_eda import normalize_capture, read_capture

summary = normalize_capture("new/capture_001", "work/capture_001")
capture = read_capture("work/capture_001")   # intrinsics, poses, depth など
# 予測した点群から summary["shift"] を引くと元の座標に戻る
```

書き出しの `item_steps` に 1 件ごとの前処理を渡すと, 大きさをそろえるなどの処理をかけたファイルを書き出し, かけた手順を `dataset.yaml` の `entries.<名前>.steps` に残す (バージョン 3). 画像に `resize` をかけると, 書き出しは領域にも同じ大きさの `resize_mask` をかける (最近傍の画素を使い, 値を混ぜない). 撮影に `resize` をかけると, 深度と内部パラメータも合わせて直す. 推論時は, 新しい 1 件に `transform_entry` で同じ手順をかける (撮影には `normalize_capture` の `steps` を使う).

```python
from ml_eda import transform_entry

export_image_masks("raw/images", "raw/masks", "datasets/sized",
                   item_steps={"image": [
                       {"op": "resize", "width": 128, "height": 128}]})
dataset = load_items("datasets/sized")
image = transform_entry(dataset, "image", "new/photo.png")   # (128, 128, 3)

export_capture_clouds("raw/captures", "raw/clouds", "datasets/scenes",
                      item_steps={
                          "capture": [{"op": "resize", "width": 256,
                                       "height": 192}],
                          "cloud": [{"op": "sample_points", "points": 4096}]})
steps = load_items("datasets/scenes").entries["capture"]["steps"]
normalize_capture("new/capture_001", "work/capture_001", steps=steps)
```

### 記録した軌跡

```python
from ml_eda import describe_trajectory, load_trajectory

# run_dir は ML-Found の実験のディレクトリ
trajectory = load_trajectory(run_dir / "trajectories" / "valid_best.csv")
trajectory.frame                      # 1 ステップが 1 行の表 (pandas の DataFrame)
trajectory.observation_columns        # ["obs_0", "obs_1", ...] (要素の順)
summary = describe_trajectory(trajectory)   # JSON にできる辞書
summary["return"]                     # エピソードごとの報酬の和の min, max, mean など
summary["per_episode"]                # エピソードごとの長さ, 報酬の和, 終了の仕方
summary["guard"]                      # 安全上の制約の結果と理由ごとの数 (guard の列がある表だけ)
summary["action_prob"]                # 行動を選んだ確率の欠損数と範囲外の数, 範囲内の値の min, max, mean など (確率の列がある表だけ)
```

同じディレクトリに説明 (`valid_best.json`) があれば, そこから型や環境の名前などを読む. 無ければ, 列の名前 (`obs`, `obs_<番号>`, `action`, `action_<番号>`) と値から判断する. 手元の Parquet (`trajectory.parquet`) も同じ関数で読める (pyarrow が必要). 列の決まりは [docs/DESIGN.md](docs/DESIGN.md) の「記録した軌跡」.

### ランキングの反応の表

```python
from ml_eda import describe_reactions, load_reactions

# 列の名前は問題の設定で回答したもの (反応の強さの列は任意)
reactions = load_reactions("interactions.csv", user="member",
                           item="item_id", time="ts", reaction="qty")
reactions.frame                       # user, item, time, reaction の列 (時刻の順)
summary = describe_reactions(reactions)     # JSON にできる辞書
summary["users"], summary["items"], summary["reactions"]
summary["dropped"]                    # 欠損のある行の数と, 強さが 0 以下か数値でない行の数
summary["per_user"]                   # ユーザーごとの反応数の min, max, 区間ごとの人数など
summary["popularity"]                 # 上位 10% のアイテムが占める反応の割合, ジニ係数, 人気のアイテム
summary["time"]                       # 時刻の型と範囲

# 表示だけを示すフラグの列 (任意). 真は表示したが選ばれなかったアイテムの行, 偽と空は選ばれた行
# 提示の列 (任意) を渡すと, ユーザーと提示の組で 1 回の提示を決める
reactions = load_reactions("impressions.csv", user="member",
                           item="item_id", time="ts", shown="skipped",
                           presentation="impression_id")
reactions.shown                       # 表示だけの記録. user, item, time, presentation の列 (負例)
describe_reactions(reactions)["shown"]      # 表示だけの行の数, 提示の回数など
```

ファイルは `load_data` と同じ方法で読む (`loader` と読み込みの設定も渡せる. `load_data` で読んだ `Data` も渡せる). 時刻は数値か日時. ユーザー, アイテム, 時刻のどれかが欠損している行と, 反応の強さが 0 以下か数値でない行は除く (ML-Quest のランキングの雛形と同じ決まり).

表示だけを示すフラグの列を渡す場合, 表は 1 行が表示したアイテム 1 件になる. 提示の列があれば同じユーザーと提示の行を, 無ければ同じユーザーと時刻の行を, 1 回の提示とみなす. フラグの列を渡さなければ, 全ての行を選ばれた反応として読む.

ML-Quest の問題の設定で, 質問 `rank.shown` と `rank.presentation` にフラグの列と提示の列を選ぶと, ランキングの雛形は表を `load_reactions` で読む. 表示だけのアイテムは, 学習の負例と, 1 回の提示の中での順位の評価に使う (フラグの列を選ばなければ, 全ての行を反応として学習する). 反応の表は 1 つのファイルのまま雛形に渡し, 分割は雛形が時刻で行う. 決まりは [docs/DESIGN.md](docs/DESIGN.md) の「ランキングの反応の表」と「表示だけの記録」.

### クラスタリングの表

```python
from ml_eda import describe_groups, export_group_rows, load_items

# グループ分けに使う列は問題の設定で回答したもの (行を識別する列は任意)
columns = ["spend", "visits", "region"]
summary = describe_groups("customers.csv", columns, k=3)  # JSON にできる辞書
summary["groups"]                     # グループごとの rows, share, stability と, 列の平均か最頻値. 最後の行は「全体」
summary["stability"]                  # 算出方法 (method) に従って作り直したグループとの一致度 (ari, ari_min)
summary["silhouette"]                 # グループのまとまりの良さ
describe_groups("customers.csv", columns, k=3, stability="sample")  # 既定の seed は乱数のシードを変えて作り直す. sample は行の 8 割を抽出し直して作り直す

# 分析結果の保存のため, バージョン 2 のデータセットとして書き出して読む (役割 (`role`) は group で, 正解は無い. 学習には使わない)
export_group_rows("customers.csv", "datasets/customers", columns, id="cid")
dataset = load_items("datasets/customers")
dataset.split("train")[0]             # {"id", "split", "group", "spend", "visits", "region"}
describe_groups(dataset, k=3)         # 書き出したデータセットからも同じ要約を作れる
```

グループは, 列の特徴量に ML-Quest のクラスタリングの雛形と同じエンコード (数値の列は標準化, 他の列はワンホット) をかけ, そのまま k-means で分けたもの. 雛形がベースラインとして使うものと同じ作り方になる. 安定性の算出方法 `stability` は, ML-Quest の問題の設定の回答 `group.stability` と同じく `seed` (乱数のシードを変える. 既定) か `sample` (行を抽出し直す. 抽出する割合は `fraction`) で, 雛形が学習の後に使う方法と同じ. `labels` に行ごとのグループか, グループの列の名前を渡すと, そのグループを要約する. 要約の各行は, 雛形の `evaluations/group_summary.json` の行と同じ形. バージョン 2 の書き出しは分析結果の保存のためで, クラスタリングの学習 (ML-Quest のクラスタリングの雛形) には元の表のファイルを渡す. 決まりは [docs/DESIGN.md](docs/DESIGN.md) の「グループの要約」と「クラスタリングの表」.

## 文書

- [docs/DESIGN.md](docs/DESIGN.md): 今の設計と決まり. 他のリポジトリとの取り決め (レシピとデータセットの形式とバージョン, 読み込む軌跡と反応の表の形式, グループの要約の形式) も含む
- [CODING_STYLE.md](CODING_STYLE.md): コードの書き方
- [CLAUDE.md](CLAUDE.md): このリポジトリで作業するときの方針

## ライセンス

MIT
