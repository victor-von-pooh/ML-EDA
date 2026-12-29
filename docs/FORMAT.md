# データセットのディレクトリの形

ML-EDA が書き出すデータセット (学習用のディレクトリ) の形を定める.
書き出したデータセットは, ML-Quest が書き出す学習のスクリプト, 推論の段階 (ML-Inference, ML-Provide), 画面 (ML-Fathom, ML-Dashboard, ML-CreateArchitecture) が読む. ML-Found は説明のファイル `dataset.yaml` だけを読む.
この形は ML-EDA が守る約束で, ML-EDA のコードを使わずに読む側は, この文書に従う.

## 5 つの形

データセットには 5 つの形があり, `dataset.yaml` の `format_version` で見分ける.

| バージョン | 形 | 書き出す関数 | ML-EDA で読む関数 |
| --- | --- | --- | --- |
| 1 | 1 件が表の 1 行で, 正解は列. 画像, 文, 点群, 音声, 数値の配列では, 1 件ごとの前処理をかけた中身の配列も書く | `export_dataset` | `load_dataset` |
| 2 | 入力と正解がファイルの組 (画像と領域, 多視点の撮影と点群). 正解の無いクラスタリングの表もこの形で書く | `export_image_masks`, `export_capture_clouds`, `export_group_rows` | `load_items` |
| 3 | バージョン 2 に, 書き出しでかけた 1 件ごとの前処理の手順 (`entries.<名前>.steps`) を足した形 | `export_image_masks` と `export_capture_clouds` に, `item_steps` で手順を 1 つ以上渡した場合 | `load_items` |
| 4 | バージョン 1 に, 1 件に足した材料 (`materials`) を足した形. 画像と表の列, 画像と文, 画像と数値の配列, ぼけた画像ときれいな画像の組など | `export_dataset` に, `materials` を持つレシピを渡した場合 | `load_dataset` |
| 5 | 頂点と辺でできたグラフ. 1 枚のグラフを分けずに毎回全て使う形と, 大きさの違うグラフの 1 枚を 1 件とする形がある | `export_dataset` に, 種類が `graph` のデータを渡した場合 | `load_dataset` (`GraphDataset` を返す) |

モデルの入力の形と出力の数を返す `model_inputs` は, バージョン 1 と 4 を読む. バージョン 2 と 3 で読めるのは, 画像と領域の組と, 撮影か点群と点群の組だけで, クラスタリングの表 (`role: group`) では止まる.

## バージョンの決まり

- **番号の意味**: 番号は形の種類を表す. バージョン 1 とバージョン 2・3 は別の形で, ML-EDA で読む関数も違う. 読む側は `format_version` を見てから読み方を選ぶ
- **バージョン 3**: バージョン 2 に `entries.<名前>.steps` (1 件ごとにかけた前処理の手順) を足した形
- **バージョン 4**: バージョン 1 に `materials` と `splits.<分割>.materials` を足した形. 先頭の材料と表の列の場所はバージョン 1 と同じ. 知らない読む側が, 足した材料を見落としたまま学習しないように番号を上げる. 材料を足さないデータセットはバージョン 1 のまま
- **バージョン 5**: 1 件を表の 1 行にできないので, 分割ごとの表 (`splits.<分割>.file`) を持たない別の形. グラフの書き出しだけが書き, 他のデータセットのバージョンと中身は変えない
- **有無が変わるキー**: 課題ごとのキー (`anomaly` など) のように, 課題やデータの種類によって有無が変わるキーがある. 読む側は, キーが無くても止まらずに読む
- **新しいバージョン**: ML-EDA の読む関数は, 知っているバージョンより新しいデータセットを読まずに止まる (`ValueError`). 読める項目だけを使うことはしない
- **知らないキー**: ML-EDA の読む関数は確認せずに無視する
- **他のファイルのバージョン**: `recipe.yaml` と `learned.npz` は, それぞれ自分の `format_version` を持つ (下の各節)

ML-EDA の読む関数が受け付けるバージョンは次のとおり.

| 関数 | 読むバージョン | 他のバージョン |
| --- | --- | --- |
| `load_dataset` | 1, 4, 5 | 2 と 3 は `load_items` で読むよう案内して止まる. `format_version` が無い, 整数でない, 他の値の場合も止まる |
| `load_items` | 2, 3 | 1 は `load_dataset` で読むよう案内して止まる. 他の値も止まる |
| `model_inputs` | 1, 2, 3, 4 (2 と 3 は画像と領域, 撮影か点群と点群の組だけ) | 止まる. クラスタリングの表 (`role: group`) と 5 も止まる |
| `transform_entry` | 2, 3 | 止まる |
| `check_place` | 2, 3 | `format_version` が 2 か 3 の整数 (真偽値を除く) の場合だけ, ファイルの組のデータセットとみなす |

知らない値の扱いは次のとおり.

- `load_dataset` は, バージョン 5 の `unit` が知らない値だと止まる
- `load_items` は, `placement` が `file`, `directory`, `column` のどれでもない項目があると止まる (場所を読み違えないため)
- 1 件を読むとき (`ItemDataset.split` が返す並び), 知らない `kind` のファイルとディレクトリの項目は, 中身を読まずに場所 (文字) を返す
- `transform_entry` は, `steps` に知らない手順か引数があると止まる
- `model_inputs` は, ファイルの組で入力と正解の `kind` の組み合わせを知らないと止まる. 知っている組み合わせは, 画像と領域 (`image` と `mask`), 撮影か点群と点群 (`capture` か `point_cloud` と `point_cloud`)

## 書き出し方

- 書き出す関数は, 一時ディレクトリに全てのファイルを書き, 最後に `dataset.yaml` を書いてから, 書き出す場所と入れ替える. 入れ替える直前には, 一時ディレクトリにも `dataset.yaml` がある
- 一時ディレクトリは, 書き出す場所と同じ親の中の `.<名前>.writing` (`<名前>` は書き出す場所の名前). 入れ替えるときは前のディレクトリを消してから名前を変えるので, その間は書き出す場所にデータセットが無い
- 書き出す関数に `parent` (書き出す場所の親ディレクトリを開いた記述子) を渡した場合は, OS の一時ディレクトリに書いてから親の中の `.<名前>.writing` に移す. 前のデータセットを `.<名前>.old` に移し, `.<名前>.writing` を書き出す場所の名前に変えてから, `.<名前>.old` を消す. 前のデータセットを移してから名前を変えるまでの間は, 書き出す場所にデータセットが無い
- 前と同じ中身を書き出し直したときは, `created_at` と `source.modified` を前の値に戻し, `dataset.yaml` を前と同じ中身にする. 学習の実験は `dataset.yaml` の SHA-256 をデータセットの目印に残す (ML-Found の docs/FORMAT.md にある `source.yaml` の `dataset`). 中身が同じなのに目印が変わると, 学習し直す必要があるように見えるため
- 同じ中身とみなすのは, `dataset.yaml` 以外のファイルがバイトまで同じで, `dataset.yaml` も 2 つの時刻を前の値にすれば同じ文字になる場合だけ
- `dataset.yaml` は UTF-8 の YAML

## バージョン 1 のディレクトリ

```
<データセット>/
├── dataset.yaml             # 説明 (下の「dataset.yaml (バージョン 1)」)
├── recipe.yaml              # 当てはめた値を含むレシピ
├── train.parquet            # 分割ごとの前処理した表 (pyarrow が無ければ train.csv)
├── valid.parquet
├── test.parquet
├── unlabeled.parquet        # 正解が欠損した行 (レシピの split.unlabeled が keep の場合)
├── train_items.npy          # 画像, 文, 点群, 音声, 数値の配列の中身の配列 (分割ごと)
├── train_target_items.npy   # 正解の手順で作った正解の配列 (分割ごと)
└── learned.npz              # 学習用と検証用に入った元の行の指紋 (表と時系列)
```

### ファイル

| ファイル | いつあるか | 中身 |
| --- | --- | --- |
| `dataset.yaml` | 常に | 説明 (下の「dataset.yaml (バージョン 1)」) |
| `recipe.yaml` | 常に. 名前は `dataset.yaml` の `recipe` | 書き出しに使ったレシピに, 学習用のデータで当てはめた値 (各手順の `state`) を書き込んだもの. 推論のときに同じ前処理をかけるために読む. 書き方は `load_recipe` の docstring にある |
| `<分割>.parquet` か `<分割>.csv` | 行のある分割ごと | 前処理の後の表. pyarrow があれば parquet, 無ければ csv. 分割の名前は `train`, `valid`, `test`, `unlabeled` |
| `<分割>_items.npy` | 種類 (`kind`) が `image`, `text`, `pointcloud`, `audio`, `array` の場合. 行のある分割ごと | 1 件ごとの前処理 (`item_steps`) をかけた中身を, 件の軸を先頭にして積んだ配列 |
| `<分割>_target_items.npy` | 正解の手順 (`target_steps`) を使った場合. `train`, `valid`, `test` のうち行のある分割ごと (`unlabeled` には無い) | 正解の手順で作った正解の配列 |
| `learned.npz` | 種類が `table` か `timeseries` の場合 (書かない場合は下の「learned.npz」) | 学習用と検証用に入った元の行の指紋 |

- **分割の表**: 学習に使う列 (`features`), 目的の列, 課題ごとの役割の列 (行の id, 処置の列, 元の値段など) を含む. 学習に使わない他の列も残ることがあるので, 学習に使う列は `features` の名前で選ぶ. 分類の目的の列はクラスの番号 (`classes` の位置) で, 異常の検知では異常が 1, 正常が 0 の整数. `unlabeled` の分割では, 目的の列は欠損
- **配列のファイル**: NumPy の .npy で, pickle は使わない. 形は `splits.<分割>.shape` と `splits.<分割>.target_shape` に書く. 種類ごとの軸の並びと型は `Dataset.arrays` の docstring にある
- **recipe.yaml のバージョン**: レシピの `format_version` (1). `load_recipe` はこのバージョンを確認する. `load_dataset` は `recipe.yaml` のバージョンを見ず, 知らない手順か引数があれば止まる

### dataset.yaml (バージョン 1)

| キー | 型 | いつあるか | 中身 |
| --- | --- | --- | --- |
| `format_version` | 整数 | 常に | 形のバージョン (1) |
| `name` | 文字 | 常に | データセットの名前. 渡さなければ書き出したディレクトリの名前 |
| `created_at` | 文字 | 常に | 書き出した時刻 (タイムゾーン付きの ISO 8601). 前と同じ中身を書き出し直したときは前の値のまま (上の「書き出し方」) |
| `kind` | 文字 | 常に | データの種類. `table`, `timeseries`, `image`, `text`, `pointcloud`, `audio`, `array` のどれか. 多視点の撮影 (`capture`) はこの形で書き出せない |
| `task` | 文字 | 常に | レシピのタスク. `classification`, `regression`, `forecasting`, `anomaly`, `uplift`, `price`, `demand`, `none` のどれか |
| `target` | 文字か null | 常に | 目的の列. 無ければ null. 正解を先へずらす手順 (`lead`) の `mode: range` では 1 期先の値の列 (`<目的の列>_lead1`), 需要の予測では `demand`. 正解が数値の配列なら, 正解の配列の件の名前を持つ列 (`target`) |
| `targets` | 文字のリスト | レシピの `targets` に 2 列以上を並べた場合と, `lead` の `mode: range` の場合 | 正解の列の並び. 最初の列が `target`. レシピの `targets` が 1 列だけなら, その列を `target` に書いたときと同じ形で書き出すので, このキーは無い |
| `features` | 辞書のリスト | 常に | 学習に使う列. 要素は `name` (列の名前) と `dtype` (学習用の表での型. pandas の型の名前). 画像, 文, 点群, 音声, 数値の配列では中身の配列を使うので空のリスト. 表の列を足した場合 (バージョン 4) は, 足した列. 価格の最適化では値段の列が最後 |
| `classes` | 文字のリスト | 常に | 分類のクラスを番号の順に並べたもの. 値は文字にし, 小数で書いた整数 (`1.0`) は整数の文字 (`1`) にする. 数として並べられれば数の順, そうでなければ文字の順. 分類でなければ空のリスト |
| `text_column` | 文字か null | 常に | 種類が `text` のときの文の列. 他の種類は null |
| `splits` | 辞書 | 常に | 分割の名前から分割の説明 (下の「splits」). 行のある分割だけ |
| `source` | 辞書 | 常に | 元のデータを読み込んだときの記録 (下の「source」) |
| `recipe` | 文字 | 常に | レシピのファイル名 (`recipe.yaml`) |
| `notes` | 文字のリスト | 常に | 前処理の後の注意 (数値でない列が残っているなど). 画面に出す文 |
| `anomaly` | 辞書 | `task` が `anomaly` の場合 | 異常の検知の説明 (下の「anomaly」) |
| `uplift` | 辞書 | `task` が `uplift` の場合 | 効果の見積もりの説明 (下の「uplift」) |
| `price` | 辞書 | `task` が `price` の場合 | 価格の最適化の説明 (下の「price」) |
| `demand` | 辞書 | `task` が `demand` の場合 | 需要の予測の説明 (下の「demand」) |
| `arrays` | 辞書 | 種類が `array` の場合 | 入力と正解の配列の説明 (下の「arrays」) |
| `written` | 辞書 | `task` が `classification` の場合, 種類が `table` か `timeseries` の場合と, 画像や文などに表の列を足した場合 (バージョン 4) | 学習したときの値の記録 (下の「written」) |

#### splits

分割ごとの辞書の中身.

| キー | 型 | いつあるか | 中身 |
| --- | --- | --- | --- |
| `file` | 文字 | 常に | 表のファイル名 (`train.parquet` など) |
| `rows` | 整数 | 常に | 行数 |
| `items` | 文字 | 種類が `image`, `text`, `pointcloud`, `audio`, `array` の場合 | 中身の配列のファイル名 (`train_items.npy` など) |
| `shape` | 整数のリスト | `items` がある場合 | 中身の配列の形 (先頭は件数) |
| `target_items` | 文字 | 正解の手順を使った場合 (`unlabeled` を除く) | 正解の配列のファイル名 (`train_target_items.npy` など) |
| `target_shape` | 整数のリスト | `target_items` がある場合 | 正解の配列の形 (先頭は件数) |

#### source

元のデータを読み込んだときの記録. データセットは人に渡すことがあるので, 手元の場所 (読み込んだ場所 `path` と, 画像などのファイルを探す起点のディレクトリ `root`) は書かず, 場所の名前 (パスの最後の部分) だけを残す. 次の表は `load_data` か `load_tables` で読んだデータを書き出した場合の形.

| キー | 型 | 中身 |
| --- | --- | --- |
| `name` | 文字 | 元の場所 (ファイルかディレクトリ) の名前. パスの最後の部分だけ. 複数の表をつないで読んだ場合は先頭のファイル名 |
| `loader` | 文字 | 読み込みの名前 (`csv`, `image_folder` など) |
| `options` | 辞書 | 読み込みに渡した設定. 数値の配列では, 推定で決まった配列の名前も `input` と `target` に書く (ディレクトリでは `target` だけ). 正解が 1 件に 1 つの値なら, `target` は目的の列の名前にする. 推論で新しいファイルを読むときに, 中の配列の並びが違っても同じ配列を入力にし, 残りの配列を正解と取り違えないため. チャンネルの軸は, 設定で選んだ場合だけ書く |
| `size` | 整数 | 元の場所の大きさ (バイト. ディレクトリでは中のファイルの合計ではなく, ディレクトリ自体の大きさ). 複数の表をつないで読んだ場合は先頭のファイルの大きさ |
| `modified` | 数 | 元の場所の更新時刻 (Unix 時刻の秒). ディレクトリの直下の `metadata.csv` (画像, 文, 音声, 数値の配列) か `segments.csv` (音声) も読んだ場合は, ディレクトリとそれらの表のうち最も新しい時刻. ロボットの実演 (`lerobot`) では, 中のファイルのうち最も新しい時刻. 複数の表をつないで読んだ場合は先頭のファイルの時刻. 前と同じ中身を書き出し直したときは前の値のまま (上の「書き出し方」) |
| `paths` | 文字 | `name_only` (場所を名前だけにしたことを表す) |
| `note` | 文字 | 場所を名前だけにした理由の文 |
| `columns` | 文字のリスト | 種類が `table` か `timeseries` の場合だけ. 元の表にあった列の名前を, 元の並びのまま書く (値は残さない). 読み込みの設定 `derive` で作った列も, 元の列の後ろに入る |
| `parts` | 辞書のリスト | 複数の表をつないで読んだ場合だけ. ファイルごとに `size`, `modified`, `rows` (行数), `dropped` (重なりで除いた行数), `name` (ファイル名) |
| `demonstrations` | 辞書 | ロボットの実演 (`loader` が `lerobot`) の場合だけ. 下の「demonstrations」 |
| 他のキー | - | 読み込みごとの記録 (`encoding`, `sep`, `sheet`, `metadata` など). 形は読み込みによる |

表の読み込み (`csv`, `json`, `parquet`, `excel`) の設定 `as_written` は, 文字のまま読む列の名前のリスト. 続きを書く言語モデルの答えのように, 書いてある文字がそのまま正解になる列に使う. 渡した列は, 数, 日時, 真偽値にせず, `None` や `NA` と書いた値も文字として残し, 空のセルだけを欠損にする. 渡さない列の読み方は変わらない. 値は形式ごとに次のようになる.

| 形式 | 文字で保存された値 | 数や真偽値で保存された値 |
| --- | --- | --- |
| CSV | ファイルの文字のまま (`001`, `5.0`, `1,200`) | (全て文字) |
| JSON | そのまま | ファイルに書いてある文字 (`5`, `5.0`, `1e3`, `true`) |
| parquet | そのまま | 値を書いた文字. 整数の値には小数点を付けない (`5`, `0.5`, `True`) |
| Excel | そのまま | 値を書いた文字. 整数の値には小数点を付けない (`5`, `0.5`, `TRUE`). 書式は使わないので, 値が 1 なら `001` と見えるセルも `1`, `12%` と見えるセルは `0.12` になる |

`load_dataset` は, 分割の表を csv で書き出したデータセットでも, `as_written` の列を文字のまま読む.

1 つのセルに会話 (`[{"role": "user", "content": "…"}, …]` のような発言の並び. `from` と `value` の書き方も含む) が入った列は, `as_written` に渡すと, その並びを書いた JSON の文字になる. 発言のキーと役割の名前はファイルのまま残すので, 読む側は `ml_eda.read_conversation` で, 役割の名前をそろえた発言と, 学習に使えない理由を受け取る. 会話の形でない行 (発言の無い `[]` など) が混ざっていても読み, その行には `read_conversation` が理由 `form` を返す. 並びが入っていて, 会話が 1 行も無い列 (`[1, 2]` など) は渡せない.

会話の列でグループごとに分けると (`split.column`), 初めの `user` の発言までが同じ会話を 1 つのグループにする. 途中から違う会話は同じ分割に入り, `system` の発言だけが同じ会話は別のグループになる.

#### demonstrations

ロボットの実演の記録 (LeRobot の形のフォルダ) を, 1 行 1 時刻で読んだときの記録. 正解の列 (`targets`) は, 今の時刻からの何歩かの行動を 1 列ずつに分けたものなので, 読む側はこの記録で (歩数, 行動の数) の形に戻す. 行動が 1 個で歩数も 1 なら, 正解の列は `target` の 1 つだけになる.

| キー | 型 | 中身 |
| --- | --- | --- |
| `version` | 文字 | 元のフォルダの LeRobot の形のバージョン (`v2.1`, `v3.0` など) |
| `fps` | 数 | 1 秒の行の数. まとめる行動の間隔は, `every` によらず `1 / fps` 秒 |
| `episodes` | 整数 | 使った実演の数 |
| `length` | 辞書 | 実演の長さ (行の数) の `min`, `median`, `max` |
| `cameras` | 文字のリスト | 使ったカメラの列の名前. 1 つ目が先頭の材料. カメラを使わなければ空 (`kind` は `table`) |
| `state` | 文字のリスト | 状態の列の名前 |
| `action` | 辞書 | `names` (1 歩の行動の 1 つずつの名前) と `steps` (まとめた歩数). 列の並びは, 歩, 行動の順. 列の名前は, 歩数が 1 なら `action_<名前>`, 2 以上なら `action_<歩>_<名前>` (今の時刻の歩が 0) |
| `outcomes` | 文字のリスト | 行動の後の結果の列の名前. 記録に `next.reward` があれば `reward`, `next.success` があれば `success`. 報酬や成功から動き方を学ぶ課題で使うもので, 実演をまねるレシピの下書きでは入力にも正解にもしない. `every` が 2 以上でも, 間の行の報酬は足さない |
| `episode_end` | 文字 | 実演の終わりで行動が足りない行の扱い. `repeat` は最後の行動を繰り返し, `drop` はその行を除く |
| `every` | 整数 | 何行おきに使ったか |
| `unused` | 文字のリスト | 使わなかった記録の名前 |
| `missing` | 辞書 | カメラの画像が無いので除いた行の数 (`rows`) と, その行のあった実演の数 (`episodes`) |
| `videos` | 辞書 | 時刻が記録と合わなかった動画. 全て合えば空. キーは合わせ方で, `aligned` (コマの数が行の数と同じなので, 先頭から 1 コマずつ順に合わせた), `different` (数が違うので, 時刻が同じコマだけを使った), `unmatched` (どのコマがどの行か決められず, 使わなかった), `unreadable` (読めなかった). 値は, 動画の数 (`files`), 画像の無い行の数 (`lost`), 画像の無い行が最も多い動画の例 (`example`: `file`, `rows`, `frames`, `start`, `fps`) |

カメラの列の値は, 元のフォルダから画像を探す場所で, 動画なら `<動画>#t=<秒>` (秒は, 動画に書いてある, そのコマの時刻. 記録の時刻とは違うことがある), parquet の中の画像なら `<parquet>#column=<列>&row=<行>`. 同じ実演の行は互いによく似ているので, 分割は列 `episode` で実演ごとにする.

#### arrays

1 件が決まった形の数値の配列のデータ (`kind` が `array`) の, 入力 (`input`) と正解 (`target`) の説明. どちらも次のキーを持つ辞書 (`dtype` は複素数の配列だけ). 正解が 1 件に 1 つの値 (クラスか数) の課題では, 正解は表のファイルの目的の列に書くので, `target` は null にする. 正解を使わない課題 (圧縮, 生成, 式から学ぶ課題など. `task` が `none`) では, 入力の配列だけを書き, `target` は null にする.

```yaml
arrays:
  input:
    name: x
    shape: [2, 64, 64]
    channel_axis: -1
    channels: [x0, x1]
  target:
    name: y
    shape: [1, 64, 64]
    channel_axis: null
    channels: [y]
```

| キー | 型 | 中身 |
| --- | --- | --- |
| `name` | 文字 | 元の配列の名前. .npz の中の配列の名前か, 1 件 1 ファイルのフォルダではフォルダの名前か正解の場所の列の名前 |
| `shape` | 整数のリスト | 1 件の形. 元のファイルの軸の並びによらず `[チャンネル, 空間...]` で, 空間の軸は 1 つから 3 つ. 入力が 1 件に 1 つの値 (条件の数など) なら `[1, 1]`. 中身の配列と正解の配列の, 件の軸を除いた形と同じ |
| `channel_axis` | 整数か null | 元のファイルの 1 件の配列で, チャンネルがあった軸. 0 は先頭, -1 は最後, null はチャンネルの軸が無い. 正解の形と比べて決めることがあり, 入力だけのファイルからは同じ軸を推定できないことがあるので, 新しい 1 件はこの値でそろえる |
| `channels` | 文字のリスト | チャンネルの名前 (`shape` の先頭の数だけ) |
| `dtype` | 文字 | 複素数の配列の場合だけあり, `complex64`. 無ければ実数 (`float32`). 入力と正解の片方だけが複素数のこともある |

値の単位は次のとおり.

- **入力** (`<分割>_items.npy`): `recipe.yaml` の `item_steps` に `standardize_array` があれば, 標準化した値. 無ければ元の単位の値. 標準化は `(値 - center) / scale` で, `center` と `scale` はチャンネルごとの値として手順の `state` に書く. 実数の配列では `center` が平均, `scale` が標準偏差. 複素数の配列では, 位相を変えずに大きさだけをそろえるため, `center` を 0, `scale` を大きさの二乗平均平方根にする. `center` と `scale` は学習用の全ての件から求め, 学習用が 500 件を超える場合は, 無作為に選んだ 500 件から求める
- **正解の配列** (`<分割>_target_items.npy`): 元の単位の値
- **1 件に 1 つの値の正解** (`<分割>_target_items.npy` は無い): 表のファイルの目的の列に, 回帰は値 (レシピの `steps` で変えなければ元の単位), 分類はクラスの番号

入力と正解の配列は float32 で書く. 複素数の配列は, 実部と虚部に分けずに complex64 で書く. 標準化の引き算は, 元のファイルの桁のまま計算してから float32 にする. 正解の配列は引き算をせずに書くので, 101325 Pa の周りの 0.01 Pa の揺れのように, 大きな値の周りの小さな変化は float32 の刻みに丸まる.

#### anomaly

異常の検知 (`task: anomaly`) の説明. 表の目的の列は, 異常が 1, 正常が 0 の整数.

| キー | 型 | 中身 |
| --- | --- | --- |
| `id` | 文字 | 行の id の列. レシピの `id`. 書かなければ `row_id` (元の表での行の位置を入れた列) |
| `labeled` | 真偽値 | 正解の列があるか. 無い場合は全ての行を正常と見なす |
| `unlabeled` | 文字 | 正解が欠損した行の扱い (レシピの `split.unlabeled`). `drop` (除いた), `keep` (`unlabeled` の分割に残した), `normal` (正常と見なした) |
| `rows` | 辞書 | 分割の名前から, 次の行数を並べた辞書. `normal` (正解が正常の行), `presumed` (正解が欠損していて正常と見なした行. 正解の列が無い場合は全ての行), `anomaly` (異常の行), `unlabeled` (`unlabeled` の分割の行) |

#### uplift

効果の見積もり (`task: uplift`) の説明.

| キー | 型 | 中身 |
| --- | --- | --- |
| `id` | 文字 | 行の id の列 (`anomaly` の `id` と同じ決まり) |
| `treatment` | 文字 | 処置の列. 表では 0 (処置なし) と 1 (処置あり) の整数 |
| `outcome` | 文字 | 結果の種類. `binary` (表では 0 と 1 の整数) か `amount` (数) |
| `unlabeled` | 文字 | 結果が欠損した行の扱い. `drop` か `keep` |
| `splits` | 辞書 | 分割の名前から, `treated` (処置ありの行数), `control` (処置なしの行数), `treated_mean` と `control_mean` (群ごとの結果の平均), `effect` (`treated_mean - control_mean`). 平均と差は, 群に行が無い場合と `unlabeled` の分割では null |

#### price

価格の最適化 (`task: price`) の説明.

| キー | 型 | 中身 |
| --- | --- | --- |
| `id` | 文字 | 行の id の列 (`anomaly` の `id` と同じ決まり) |
| `price` | 文字 | 値段の列. 学習に使う列 (`features`) の最後にあり, 値段の手順をかけた後の値 |
| `raw` | 文字 | 元の値段 (手順をかける前. float64) の列. `price_raw` で, 元の表に同じ名前の列があると書き出せない |
| `cost` | 文字か null | 原価の列 (元の値. float64). 無ければ null |
| `product` | 文字か null | 商品の id の列 (元の値). 無ければ null |
| `unlabeled` | 文字 | 売れた数が欠損した行の扱い. `drop` か `keep` |
| `steps` | 文字のリスト | 値段の列にかけた手順の名前 (かけた順. `clip`, `log`, `standardize`, `minmax` のどれか) |
| `splits` | 辞書 | 分割の名前から, `rows` (行数), `products` (商品数. 商品の列が無ければ null), `price_min` と `price_max` (元の値段の範囲), `prices` (元の値段の種類数), `units_mean` (売れた数の平均. `unlabeled` の分割では null), `cost_mean` (原価の平均. 原価の列が無ければ null) |

#### demand

需要の予測 (`task: demand`) の説明. 書き出した表の 1 行は, 商品と発注を決める日の組.

| キー | 型 | 中身 |
| --- | --- | --- |
| `id` | 文字 | 行の id の列 (`anomaly` の `id` と同じ決まり) |
| `product` | 文字 | 商品の id の列 (元の値) |
| `date` | 文字 | 日付の列. 表ではその行の日 (発注を決める日) |
| `units` | 文字 | 日ごとの売れた数の列. 元の表の列で, 書き出した表には無い |
| `stock` | 文字か null | 在庫の数の列 (float64). 無ければ null |
| `target` | 文字 | 先の期間 (発注を決める日から `horizon` 日) に売れた数を合計した列. `demand` |
| `previous` | 文字 | 前の期間 (発注を決める日より前の `horizon` 日) に売れた数を合計した列. `demand_previous`. 予測と比べる相手 |
| `horizon` | 整数 | 先の期間の日数 |
| `interval` | 整数 | 発注を決める日の間隔の日数 |
| `unlabeled` | 文字 | 先の期間の合計が分からない行の扱い. `drop` か `keep` |
| `skipped` | 辞書 | 落とした行数. `previous` (前の期間が揃わない発注を決める日の行), `boundary` (先の期間が分割の境目をまたぐ行) |
| `splits` | 辞書 | 分割の名前から, `rows` (行数), `products` (商品数), `date_min` と `date_max` (発注を決める日の範囲. `YYYY-MM-DD`), `demand_mean` (`demand` の列の平均. `unlabeled` の分割では null), `previous_mean` (`demand_previous` の列の平均), `stockout` (先の期間に在庫が 0 の日がある行数. 在庫の列が無ければ null) |

#### written

前処理をかける前の表に, どんな値が書いてあったかの記録. 前処理が目的の列を番号や 0 と 1 に変えても, 後の段階が学習と同じ読み方で答えと正解の列を読めるように残す. ML-EDA では `read_written` で読む. 次の例は, 1 と 2 の目的の列を「2 以上なら 1, ほかは 0」と分けたもの.

```yaml
classes: ['0', '1']
written:
  version: 1
  target:
    type: integer
    kinds: 2
    classes:
    - values: [1]
      unmatched: [0]
    - values: [2]
      matched: [1]
  columns:
    age: {type: integer, kinds: 63, min: 18, max: 80}
    plan: {type: text, missing: true, kinds: 3, values: [A, B, C]}
    member: {type: text, kinds: 1200}
```

| キー | 型 | いつあるか | 中身 |
| --- | --- | --- | --- |
| `version` | 整数 | 常に | この項目の形のバージョン (1). `read_written` は, 知らないバージョンなら記録が無いものとして扱う |
| `target.type` | 文字 | `task` が `classification` の場合 | 目的の列の, 元の値の型 (下の「型」) |
| `target.kinds` | 整数 | 同上 | 元の値の種類の数. 目的の列の値を変えていないか, 初めに番号に変えた場合は, クラスか番号になった値と, 下の「学習用の分割に無い値」だけを数える |
| `target.gathered_kinds` | 整数 | 行の集計 (`aggregate_rows`) で目的の列を合計, 平均, 行の数にした場合だけ | 集計した後の値の種類の数 |
| `target.classes` | 辞書のリスト | `task` が `classification` の場合 | 説明の `classes` と同じ順の, クラスごとの元の値 (次の表) |
| `columns` | 辞書 | 種類が `table` か `timeseries` の場合と, 画像や文などに表の列を足した場合 (バージョン 4) | モデルが使う元の列の名前から, 列の型と値 (下の「入力の列」) |

クラスごとの辞書の中身.

| キー | いつあるか | 中身 |
| --- | --- | --- |
| `values` | 50 種類まで. 超えたら, 答えの読み方に要る値だけ (下の「並べきれない値」) | このクラスになった元の値の並び |
| `kinds` | 50 種類を超えた場合だけ | 値の種類の数. これがあれば `values` は全てではない |
| `min`, `max` | `kinds` があり, 数か日時の場合だけ | 値の範囲 |
| `spelled` | 書き方をそろえる手順 (`normalize_text`, `cast`) で, 元の値と違う値になった場合だけ | そろえた後の値. 中身は `values`, `kinds`, `min`, `max` で, このクラスの辞書と同じ形 |
| `matched`, `unmatched` | 目的の列を条件 (`condition`) で分け, 付けた値がこのクラスになった場合だけ | 条件に合う行 (`matched`) と合わない行 (`unmatched`) に付けた値の並び. 条件の手順がいくつかあれば手順の順 |
| `common` | `gathered_kinds` があり, 0 でない値が 10 種類を超える場合だけ | このクラスのまとまりの全てに, その値の行がある値 |
| `missing` | `gathered_kinds` があり, 元の値に 0 が無い場合だけ | true. 値が全て欠損のまとまりも, このクラスになった |

- **型**: `integer`, `float`, `boolean`, `text`, `datetime`, `mixed` (型の混ざった列), `other` のどれか. 全て空の文字の列は `other` になる. 整数の列に欠損があると, 読み込んだときに小数になるので `float`
- **値の書き方**: 読み込んだ後の値を型を残して書く (数の 1 と文字の `'1'` は別). 日時は `2024-01-31 00:00:00` の形の文字. 小さい順に並べる. 欠損は並びに入れない
- **目的の列**: 元の表の全ての行の値を書く. 記録の無い日を 0 で埋める手順 (`fill_dates`) を目的の列にかけた場合は, 0 も元の値に数える
- **学習用の分割に無い値**: 目的の列を番号に変えると, 検証用とテスト用にしか無い値は `-1` になる. 分割に残った行にあるものを, `classes` の `-1` のクラスの `values` に書く. 除いた行にしか無い値は書かない. ただし, 条件で分けてから番号に変えた場合と, 正解を先へずらす手順 (`lead`) がある場合は, 除いた行の値も入ることがある
- **行の集計をした目的の列**: 同じ値の行のあるまとまりが, いくつかのクラスに分かれることがあり, その値はどのクラスにも書く. 0 は, 0 だけのまとまりがあるクラスにだけ書く
- **並べきれない値**: `kinds` のあるクラスの `values` には, 条件で付けた値と同じ数の値 (1 に対する 1, 01, 1.0), 0 で始まる番号の 1 つ, どれかのクラスの `common` にある値だけを書く. この 3 つが分かれば, 当たりのクラスの答えをどのクラスと読むかは, 全ての値を並べたときと同じに決まる
- **入力の列**: `columns` に値を書くのは, 値がモデルの入力 (`features`) まで届く列だけ. ワンホットや過去の値など, 前処理で作った列だけが入力に残った場合も, 元の列の値を書く. 条件 (`condition`) の印だけが残った場合は, 数と真偽の列だけ書く. 値は, 前処理を全て終えて学習用の分割に残った行から取る. 正解が空の行や, 行を選ぶ手順で除いた行にしか無い値は, 学習していないので書かない. 書くのは `type`, `missing` (欠損があるときだけ true), `kinds` (種類の数), `values` (50 種類まで) か `min` と `max`. 100 文字を超える値のある列は `values` を書かない
- **値を書かない列**: 次の列は `type` と `kinds` だけ. `missing` が無ければ欠損も無いと読めるのは, 値 (`values` か `min` と `max`) を書いた列だけ
  - 行を選ぶ, 並べる, まとめるためだけに読む列と, 欠損かどうかだけがモデルの入力に届く列
  - 条件の印か, 日時から取り出した年や月など (`datetime_parts`) だけがモデルの入力に届く, 文字, 日時, 型の混ざった列. 外した列の氏名や生年月日が, 人に渡すデータセットに残らないようにするため
- **学習用の元の行が決まらない場合**: 表を整える手順 (`aggregate_rows`, `fill_dates`) がある場合と需要の予測では, 入力の列は `type` だけ. 上の「値を書かない列」の `kinds` は, 元の表の全ての行で数える
- **入れない列**: 使わない列 (前処理で外す列, 分割だけに使う列, 行の id など) は `columns` に入れない. データセットは人に渡すことがあるので, 使わない列の値が残らないようにするため. `register_step` で足した手順が作った列も, 元の列が分からないので書かない

`read_written` が返す `Written` は, 当たりのクラスの答えからクラスを決める `find`, クラスの順の画面に出す名前 `names`, 正解の列が元の値か分けた後の値かを見分ける `side`, 入力の列の `columns` を持つ. `names` は, `find` に渡すと別のクラスになる名前を避けて選ぶ (選べなければ `classes` のまま). 並べきれない値のある列では, `find` の理由も `side` も, 並べていない値か無い値かまでしか分からないときに `unlisted` を返す. 決め方は docstring にある. 記録の無いデータセットでは, 元の表があれば `describe_written` で同じ記録を作れる.

### learned.npz

学習用と検証用に入った元の行の指紋. 推論の段階は, 新しいデータの行が学習に使った行かどうかを見分けるために読む. NumPy の .npz で, pickle は使わない.

| 配列 | 型 | 中身 |
| --- | --- | --- |
| `format_version` | 整数 (0 次元) | 指紋の作り方のバージョン (1. ML-EDA の `LEARNED_FORMAT_VERSION`) |
| `columns` | 文字の配列 | 比べる列 |
| `train`, `valid` | 16 バイトの bytes の配列 (`S16`) | その分割に入った元の行の指紋. 重なりを除いて小さい順に並べたもの |
| `rows` | 整数 (0 次元) | 学習用と検証用の行数 |
| `unique` | 整数 (0 次元) | 学習用と検証用を合わせて, 重なりを除いた指紋の数 |

- **書かない場合**: 需要の予測, 表を整える手順 (`aggregate_rows`, `fill_dates`) で始まるレシピ, 比べる列が無い表. どれも元の行と書き出した行が 1 対 1 でないか, 比べられない場合
- **比べる列**: 元の表の列から, 目的の列 (書き出しの目的の列と正解の列, レシピと読み込みの目的の列), 読み込みの設定 `derive` で作る列, 名前が文字でない列を除いたもの
- **指紋**: 行ごとに, `columns` の順に値を文字にして `\x1f` でつなぎ, UTF-8 にしたバイト列の SHA-256 を求め, 先頭の 16 バイトを使う. 値を文字にする決まり (欠損は `\x00`, 小数で書いた整数 (`1.0`) は整数の文字など) は ML-EDA の `row_digests` にある. 読む側は `row_digests` で新しい行の指紋を作って比べる
- **テスト用の行**: 指紋に入れない
- **見分けられる表**: 指紋の重なる行の割合 (`(rows - unique) / rows`) が 1% 以下なら, 指紋で行を見分けられる (ML-EDA の `distinguishable`). それを超える表 (ID の列が無く, 値の種類が少ない表など) では, 新しい行の多くが学習に使った行と同じ指紋になるので, 指紋で行を見分けない

## バージョン 4 のディレクトリ

バージョン 1 のディレクトリに, 足した材料の配列 `<分割>_<材料の名前>_items.npy` が加わる (表の列の材料はファイルを持たない). `dataset.yaml` に加わる項目は次のとおり. 他の項目はバージョン 1 と同じ.

| 項目 | 型 | 意味 |
| --- | --- | --- |
| `materials` | 辞書のリスト | 1 件が持つ材料. 学習のスクリプトとモデルはこの順で受け取る. 要素は 2 つ以上 |
| `materials[].name` | 文字列 | 材料の名前. 先頭は `x`. 大文字と小文字だけが違う名前は並ばない. 正解の配列のファイルと重なる `target` は使わない. 既製の tokenizer などで入力が分かれる材料を除いて, モデルの入力の名前と同じ |
| `materials[].kind` | 文字列 | 先頭はデータセットの `kind`. 足した材料は `table` (表の列), `text`, `image`, `audio`, `array` (数値の配列) |
| `materials[].columns` | 文字列のリスト | `table` だけ. 選んだ元の列の名前. ワンホットなどで名前と数が変わるので, モデルに渡す列と並びは `features` を見る |
| `materials[].column` | 文字列 | `text`, `image`, `audio`, `array` だけ. 文か, 画像, 音声, 数値の配列のファイルの場所を持つ元の列. 推論でも同じ名前の列から読む |
| `splits.<分割>.materials.<名前>` | 辞書 | `text`, `image`, `audio`, `array` だけ. 手順をかけた配列のファイル (`items`) と形 (`shape`). 行の順は `file` の表と同じ |
| `source.paired_arrays` | 辞書のリスト | 画像か音声の 1 件ごとに組にした数値の配列があるときだけ (書き出していない配列も並ぶ). 要素は `name` (材料の名前), `column` (元の列), `shape` (1 件の形), `dtype` (書き出す型), `layout` (置き方. 下の「数値の配列の材料」を参照), 組にした件の数, 例 |
| `source.paired_files` | 辞書のリスト | 画像どうし, 音声どうしを組にして読んだときだけ (書き出していない相手も並ぶ). 要素は `source.paired_arrays` の項目と, `kind` (`image` か `audio`), `main` (件にした側のフォルダかファイルの名前. 正解の表で組にしたときは空), 音声なら `rate` (サンプリング周波数) |

- **前処理**: 足した材料の手順は `recipe.yaml` の `materials[].item_steps`, 表の列の手順は今までと同じ `steps` に残る. どちらも, 学習用の分割だけで決めた値を `state` に持つ
- **読む関数**: `Dataset.arrays` と `Dataset.tensors` は, 特徴量を材料の順の組 (tuple) で返す. 名前で引くときは `Dataset.materials(分割)`. 新しい 1 件の足した材料には `Dataset.transform_material` を使う
- **数値の配列の材料**: 1 件の形と軸の並びは, 元のファイルのまま (3 x 4 の行列なら `(件数, 3, 4)`. チャンネルの軸を足したり動かしたりしない). 型は `float32`, 複素数は `complex64`. 列の値は, 読んだフォルダからの `.npy` の場所 (`layout` が `beside`, `folder`, `numbered`, `table`) か, 全ての件をまとめた `.npy` の中の位置 `poses.npy[3]` (`stacked`) か, 数の並びそのものを JSON で書いた文字 `[[1, 0], [0, 1]]` (`camera`). 推論の新しい 1 件では, どの書き方でもよい. 学習の式では, 入力としても正解としても使える
- **画像どうし, 音声どうしの組**: ぼけた画像ときれいな画像, 混ざった音と元の音, 続きの 2 枚の画像などを, 片方を先頭の材料 `x`, もう片方を種類 `image` か `audio` の材料として書き出す. 学習の式では, 入力としても正解としても使える. 組にする読み方は次の 2 つ
  - 読み込みの設定 `folders` を `pair` にする. 名前の 1 か所だけが違うファイルを組にする (`layout` は, フォルダが違えば `folder`, ファイルの名前の一部が違えば `name`, 1 件ごとのフォルダの中で名前が違えば `inside`). 書かなければ `class` で, フォルダの名前をクラスとして読む. 組にも見えるときは, 分析の気付き `pairable_files` で伝える
  - 正解の表 `metadata.csv` の列に, 相手の場所を書く (`layout` は `table`). 相手のファイルは件に数えない. 画像では, 表に自分の行もあるファイルは件にも残す
- **組の大きさをそろえる**: レシピの `materials[].align` を `true` にすると, 種類が先頭の材料と同じ材料に, 先頭の材料の `item_steps` のうち大きさをそろえる手順 (画像は `resize`, 音声は `resample`, `mix_channels`, `fix_length`) を同じ値でかける. 書き出した `recipe.yaml` では, その手順が `materials[].item_steps` の先頭に入る. 相手だけ大きさを変えない課題 (小さな画像から大きな画像を作る課題など) では `false` にする. 書かなければ `false`
- **カメラの位置**: 写真ごとのカメラの位置を読んだデータでは, 次の名前の材料になる. 読んだ形 (`transforms.json`, COLMAP, LLFF) が違っても, 値の決まりは同じ. 記録は `source.cameras` に残る

  | 名前 | 1 件の形 | 値 |
  | --- | --- | --- |
  | `camera_pose` | (3, 4) | カメラ座標系から世界座標系への変換行列 (camera-to-world). カメラの右が +X, 上が +Y, 見ている向きが -Z. 世界座標と長さの単位は元のファイルのまま |
  | `camera_intrinsics` | (4,) | 内部パラメータ: 焦点距離と主点. `fx / 幅`, `fy / 高さ`, `cx / 幅`, `cy / 高さ` の順. 主点は写真の左上の角から測る. 比なので, 写真の大きさを変えても同じ値を使える. レンズのゆがみは入れない |
  | `camera_time` | (1,) | 撮った時刻. `transforms.json` に `time` があるときだけ |
  | `camera_bounds` | (2,) | 写っている物の深度の範囲. near, far の順. LLFF だけ |

  写真の横の位置 `u` と縦の位置 `v` (左上が 0, 右下が 1) を通る光線は, カメラの位置 `camera_pose[:, 3]` から, `camera_pose[:, :3] @ ((u - cx) / fx, -(v - cy) / fy, -1)` の向きに進む (`fx` などは `camera_intrinsics` の値)

  場面のフォルダが 2 つ以上並んでいれば, 場面ごとに読む. 場面のフォルダは, カメラの位置を書いたファイルから上にたどって, 初めに写真のあるフォルダ. 写真ごとの場面の名前は, 表の列 `scene` に入る. この列でグループごとに分割すると, 同じ場面の写真が違う分割に入らない. 世界座標の原点, 向き, 長さの単位は場面ごとに違うことがあるので, 場面をまたいで位置や距離を比べない. 場面のフォルダの名前は, クラスにも, 組にする名前にも使わない. 直下にカメラの位置を書いたファイルがあれば, フォルダ全体を 1 つの場面として読む. `source.cameras.scenes` に, 列の名前 `column`, カメラの付いた場面の数 `count`, 使えなかった場面の数 `unread` などが残る
- **足した画像の色の形式**: 先頭の材料の画像と同じ決まり. 書き出しでは, 白黒, カラー, 透明度付きの画像が混ざっていれば, 手順 `rgb` か `grayscale` でそろえる (無ければ注意を出し, 書き出しは止まる). 新しい 1 件は, 書き出した配列のチャンネル数が 3 ならカラー, 1 なら灰色にそろえてから手順をかける. 透明度は背景に合成せずに落とす

## バージョン 5 のディレクトリ

頂点と辺でできたグラフを, つながりを保ったまま持つ. 1 件が何か (`unit`) で, 置き方が 2 つに分かれる.

- **`whole` (分けない)**: 1 枚のグラフを毎回全て使う. 頂点の組分けや, 初めに伝える人の選び方のように, そのグラフ自身の答えを求める課題に使う. 学習用, 検証用, テスト用の区別は無い
- **`graph` (グラフ)**: 大きさの違うグラフの 1 枚を 1 件とする. 小さな網で道の手順を学び, 大きな網で確かめる課題などに使う

```
<データセット>/                  # unit が graph の場合
├── dataset.yaml
├── recipe.yaml
├── train_src.npy            # 辺の始まりの頂点の番号 (分割ごとに, 全てのグラフをつなげた並び)
├── train_dst.npy            # 辺の終わりの頂点の番号
├── train_<値の名前>.npy      # 頂点ごと, 辺ごと, グラフごとの値
├── train_node_starts.npy    # グラフごとの, 頂点の始まりの位置 (長さはグラフの数 + 1)
├── train_edge_starts.npy    # グラフごとの, 辺の始まりの位置
├── train_nodes.parquet      # 頂点の元の名前 (pyarrow が無ければ csv)
├── train_graphs.parquet     # グラフの元の名前, 頂点と辺の数, 元の網の番号, グラフごとの値
└── …                        # valid と test も同じ
```

`whole` では, 分割の名前と `_starts` のファイルが無く, `src.npy`, `dst.npy`, `<値の名前>.npy`, `nodes.parquet`, `graphs.parquet` を置く. ファイルの名前は `dataset.yaml` に書いたものを使う (英数字でない名前の値と, 大文字と小文字だけが違う名前の値は `value_<番号>.npy` に置く).

### dataset.yaml (バージョン 5)

| 項目 | 型 | 意味 |
| --- | --- | --- |
| `format_version` | 整数 | 5 |
| `name`, `created_at`, `source`, `recipe`, `notes` | | バージョン 1 と同じ. `source.name_columns` は, 元の表で辺の両端, 頂点の名前, グラフの番号に使った列 |
| `kind` | 文字列 | `graph` |
| `task` | 文字列 | `none`. 何を小さくするかは, 学習の式で決める |
| `unit` | 文字列 | 1 件が何か. `whole` か `graph` |
| `divided` | 真偽値 | 学習用, 検証用, テスト用の区別があるか. `whole` では必ず false で, `splits` も無い |
| `arrays` | 辞書のリスト | 書いた配列 (下の「arrays (バージョン 5)」) |
| `spans` | 辞書 | `node` と `edge` ごとの, グラフの区切り. `starts` (分割の名前から, 始まりの位置のファイル) か, 1 枚の数 `count` (`whole` と, 全てのグラフが同じ頂点か辺の表を使う場合) |
| `names` | 辞書 | `nodes` (頂点の元の名前の表) と `graphs` (グラフごとの表) のファイル. 分割で違うものは, 分割の名前からファイルの名前 |
| `links` | 辞書 | 直さずに残した辺と頂点の数. `repeated_edges` (重複した辺の余分な行), `self_loops` (自分に戻る辺), `isolated_nodes` (つながっていない頂点). 全てのグラフの合計で, 全てのグラフが同じ辺を使う場合は 1 枚の数 |
| `splits` | 辞書 | `graph` だけ. 分割の名前から, `graphs` (グラフの数), `networks` (元の網の数), `nodes` と `edges` (1 枚の数の最小と最大) |

#### arrays (バージョン 5)

| 項目 | 型 | 意味 |
| --- | --- | --- |
| `name` | 文字列 | 配列の名前. 学習の式でもこの名前を使う. 文字, 数字, `_` だけで, 数字では始まらない (日本語も使う) |
| `per` | 文字列 | 何ごとの値か. `node` (頂点), `edge` (辺), `graph` (グラフ). 配列の 1 軸目は, この行 |
| `points_to` | 文字列か null | 番号が指す先. 辺の両端 `src` と `dst` は `node`. 番号は**グラフの中**で 0 から数える. `src` と `dst` は表の向きのままなので, 向きの無いグラフは, 学習の式で逆向きを足す |
| `column` | 文字列 | 元の列の名前 (`src`, `dst` と `<名前>_known` には無い) |
| `dtype` | 文字列 | 数は `float32`, 番号に直した文字と辺の両端は `int64` |
| `kinds` | 文字列のリスト | 番号に直した文字の列だけ. 番号の順の, 元の文字. `graph` では学習用のグラフにある文字だけ, `whole` と, `shared` が true の配列では全ての文字. 値の無い行と, この一覧に無い文字の行の番号は, 一覧の数 (文字が 3 種類なら 3). 番号ごとに重みを持つ学習の式では, 一覧の数 + 1 個を用意する |
| `known_of`, `missing` | 文字列, 整数 | 値の無い行があった列に足した `<名前>_known` だけ. 値のある行が 1, 無い行が 0 (元の列の値は, 数なら 0, 文字なら上の `kinds` の番号). `missing` は無い行の数 |
| `shared` | 真偽値 | 全てのグラフで同じ値か. true なら 1 枚分だけを `file` に置く |
| `file`, `files` | 文字列, 辞書 | ファイルの名前. 分割で違うものは `files` (分割の名前からファイルの名前) |

### 読み方 (バージョン 5)

- **区切り**: グラフ `i` の値は, つなげた配列の `starts[i]` から `starts[i + 1]` の手前まで. 詰め物は無い. `points_to` のある配列 (`src` と `dst`) は, 選んだグラフをつなげるときに, その前に並べたグラフの, 指す先の数 (頂点の数) だけずらす
- **増える種類への備え**: `per` は `spans` の鍵か `graph`, `points_to` は null か `spans` の鍵. 読む側は `spans` の鍵から区切りを引き, 引けないものがあれば読まずに止まる. 読む側が理解しないと読み違える追加 (1 軸目が `per` の行でない配列など) をするときは, バージョンを上げる
- **読む関数**: `load_dataset` は `GraphDataset` を返す. `whole` では `whole()` が名前から値の辞書を, `graph` では `joined("train")` などが名前から入れ物の辞書を返す. 入れ物は `len()` で件数を返し, `入れ物[番号の並び]` で, 選んだグラフの値を 1 つにつなげて返す
- **足される名前**: どちらも, グラフの中の頂点の番号 `node` と, グラフごとの頂点と辺の数 `nodes` と `edges` を足す. `joined` は, 頂点ごとに何番目に選んだグラフかを表す `graph` も足す (PyTorch Geometric の `batch` と同じ. `edge_index` は `src` と `dst` を重ねたもの)
- **使えない関数**: 表のデータセットの `tensors("train")` などを呼ぶと, 理由と代わりの関数を伝えて止まる. 「分けない」に, 空の分割や, 全てを学習用とする分割は作らない
- **元の名前**: `table("nodes")` か `table("nodes", 分割)` が, 値と同じ順の頂点の名前の表を返す

### グラフのレシピ

| キー | 意味 |
| --- | --- |
| `unit` | `whole` か `graph`. 省略できない |
| `nodes`, `edges`, `graphs` | 書く列の並び. 要素は列の名前か, 名前を付け替える `{column, name}`. 省略すると, 数の列と, 種類が 50 以下の文字の列を書く (種類の数は, 分ける前の全てのグラフで数える. `given` の `column` は除く) |
| `split.method` | `graph` だけ. `random` (無作為), `group` (`column` の値ごと), `time` (`column` の時刻の順), `size` (頂点の多いグラフをテスト用), `given` (`column` に書いた `train`, `valid`, `test` のとおり), `none` (全て学習用) |
| `split.valid`, `split.test`, `split.seed` | 検証用とテスト用の割合 (省略すると 0.15 ずつ) と, 乱数のシード. `given` では使わず, 書き出したレシピにも残さない |
| `split.same_network` | `separate` (省略したとき. 頂点の名前とつながりが同じグラフを, 同じ分割にまとめる. 辺の向きは見ない) か `shared` (別の分割に入ってもよい). `given` では使わず, 同じ網が 2 つ以上の分割に入っていれば `notes` で伝える |

前処理の手順 (`steps`, `item_steps`) と目的変数 (`target`) は, グラフではまだ使えず, 書いてあれば止まる.

## バージョン 2 と 3 のディレクトリ

```
<データセット>/
├── dataset.yaml        # 説明 (下の「dataset.yaml (バージョン 2 と 3)」)
├── items.parquet       # 1 行 1 件の表 (pyarrow が無ければ items.csv)
└── items/              # 1 件のファイル (ファイルとディレクトリの項目がある場合)
    ├── 000000/         # 表の行の位置 (6 桁の 0 埋め)
    │   ├── image.png
    │   └── mask.png
    └── 000001/
        ├── image.png
        └── mask.png
```

### ファイル

| ファイル | いつあるか | 中身 |
| --- | --- | --- |
| `dataset.yaml` | 常に | 説明 (下の「dataset.yaml (バージョン 2 と 3)」) |
| `items.parquet` か `items.csv` | 常に. 名前は `dataset.yaml` の `items` | 1 行 1 件の表 (下の「items の表」) |
| `items/<番号>/` | ファイルかディレクトリの項目がある場合 (画像と領域, 撮影と点群) | 1 件のファイル. `<番号>` は表の行の位置を 6 桁で 0 埋めしたもの. 元のファイル名は表の `id` に残す |
| `items/<番号>/image.<拡張子>`, `items/<番号>/mask.<拡張子>` | 画像と領域 | 元の画像と領域のコピー (拡張子は小文字). バージョン 3 では手順をかけた PNG. 正解の無い件 (`unlabeled`) には `mask` が無い |
| `items/<番号>/capture/` | 撮影と点群 | 撮影のコピー. `transforms.json` と, それが指す画像, 深度, 信頼度のファイル. 撮影が点群を持っていれば `point_cloud.ply`. 姿勢と点群には正規化の平行移動 (下の「normalization」) をかけてある |
| `items/<番号>/cloud.ply` | 撮影と点群 (正解の無い件を除く) | 正解の点群. 座標をメートルにそろえ, 正規化の平行移動をかけたバイナリの PLY (リトルエンディアン) |

### dataset.yaml (バージョン 2 と 3)

| キー | 型 | いつあるか | 中身 |
| --- | --- | --- | --- |
| `format_version` | 整数 | 常に | 形のバージョン (2 か 3) |
| `name` | 文字 | 常に | データセットの名前. 渡さなければ書き出したディレクトリの名前 |
| `created_at` | 文字 | 常に | 書き出した時刻 (タイムゾーン付きの ISO 8601). 前と同じ中身を書き出し直したときは前の値のまま (上の「書き出し方」) |
| `role` | 文字 | 常に | 役割. `predict` (画像と領域, 撮影と点群) か `group` (クラスタリングの表) |
| `target` | 辞書 | 常に | 正解. `kind` (正解の種類. `mask`, `point_cloud`, `none`), `entries` (正解の項目名のリスト. `none` では空), `origin` (正解の出どころ. 下の「target.origin」. クラスタリングの表には無い) |
| `entries` | 辞書 | 常に | 項目の名前から項目の説明 (下の「entries」). 項目の名前に `id`, `split`, `group` は使えない |
| `items` | 文字 | 常に | 1 行 1 件の表のファイル名 (`items.parquet` か `items.csv`) |
| `split` | 辞書 | 常に | 分割のしかた. `method` (`random`, `group`, `none`), `valid` と `test` (割合), `seed`. 書き出しに渡した他のキー (`unlabeled` など) もそのまま入る (クラスタリングの表では `unlabeled` を除く). `method` が `group` なら `column: group` も入る. `none` では `valid` と `test` は 0 |
| `splits` | 辞書 | 常に | 件のある分割の名前から `{items: 件数}`. 分割の名前は `train`, `valid`, `test`, `unlabeled` |
| `normalization` | 辞書 | 撮影と点群の場合だけ | 正規化の説明 (下の「normalization」) |
| `source` | 辞書 | 常に | 元の場所の記録 (下の「source」) |
| `notes` | 文字のリスト | 常に | 書き出しの注意 (除いたファイル, 分割をまたぐグループなど). 画面に出す文 |

#### target.origin

正解の出どころ. 書き出しの `origin` で渡す. 学習の段階 (ML-Found の `task_from_dataset`) は, この 3 つのキーを `task.yaml` の `target.origin` にコピーする.

| キー | 型 | 中身 |
| --- | --- | --- |
| `type` | 文字 | `process` (今ある処理の出力), `annotation` (人が付けた), `measurement` (測った), `synthetic` (作った正確な正解), `unknown` (分からない. 渡さなかった場合) |
| `name` | 文字か null | 正解を作った処理の名前 |
| `settings` | 辞書 | その処理の設定. 渡さなければ空の辞書 |

#### entries

項目の説明. 書き出す関数ごとに, 次の項目を書く.

| 書き出す関数 | 項目の名前 | `kind` | `role` | `placement` |
| --- | --- | --- | --- | --- |
| `export_image_masks` | `image` | `image` | `input` | `file` |
| `export_image_masks` | `mask` | `mask` | `target` | `file` |
| `export_capture_clouds` | `capture` | `capture` | `input` | `directory` |
| `export_capture_clouds` | `cloud` | `point_cloud` | `target` | `file` |
| `export_group_rows` | クラスタリングに使う列の名前 | `value` (数の列) か `class` (他の列) | `input` | `column` |

項目の説明のキー.

| キー | 型 | いつあるか | 中身 |
| --- | --- | --- | --- |
| `kind` | 文字 | 常に | 項目の種類 (上の表) |
| `role` | 文字 | 常に | `input` (入力) か `target` (正解) |
| `placement` | 文字 | 常に | 置き方. `file` (表の値が 1 件のファイルの場所), `directory` (表の値が 1 件のディレクトリの場所), `column` (表の値が中身そのもの) |
| `pattern` | 文字 | ファイルとディレクトリの項目 | パスの書式. `items/{index:06d}/image{suffix}` のように書き, `index` は表の行の位置, `suffix` は拡張子 |
| `formats` | 文字のリスト | ファイルとディレクトリの項目 | ファイルの形式 (`png`, `ply`, `transforms.json` など) |
| `shape` | 整数か null のリスト | ファイルとディレクトリの項目 | 1 件の形. 件ごとにそろわない次元は null. 画像は (高さ, 幅, チャンネル), 領域は (高さ, 幅), 撮影は (枚数, 高さ, 幅), 点群は (点の数, 3) |
| `dtype` | 文字か null | 常に | 値の型 (numpy の型の名前). 画像は `uint8`, 領域は領域の値の型, 点群は `float32`, 撮影は null. クラスタリングの表は, 数の列が numpy の型の名前 (`float64` など), 他の列が `str` |
| `units` | 文字 | ファイルとディレクトリの項目 | 座標の単位. 画像と領域は `pixel`, 撮影と点群は `meter` |
| `convention` | 辞書 | ファイルとディレクトリの項目 | 座標の決まり (下) |
| `values` | 整数のリストか null | 領域 | 領域に現れた値 (小さい順). 256 種類を超えると null |
| `classes` | 辞書のリストか null | 領域 | 値の名前. 要素は `value` (値) と `name` (名前) で, 値の順. 渡さなければ null |
| `steps` | 辞書のリスト | バージョン 3 で, 手順をかけた項目 | 書き出しでかけた 1 件ごとの前処理. 要素は `op` (手順の名前) と引数 |

`convention` の中身.

- 画像と領域: `origin: top_left`, `axes: [row, column]`
- 撮影: `pose` (`camera_to_world`. `transforms.json` の姿勢はカメラから世界への変換), `camera_axes` (カメラの軸の向き. 撮影の `coordinate_convention` に無ければ `OpenGL (+X right, +Y up, -Z forward)`), `world_up` (世界の上の向き. 撮影に無ければ null), `origin` (`normalization`. 原点は正規化で決めた点), `depth` (深度の測り方. `z` はカメラの前の軸に沿った距離, `ray` は光線に沿った距離. 撮影に無ければ `z`), `pixel_center` (画素の中心. 撮影に無ければ 0.5 で, 行 r, 列 c の画素の中心は (c + 0.5, r + 0.5)). 撮影ごとに決まりが違えば先頭の撮影のものを書き, `notes` に注意を書く
- 点群: `frame: capture` (撮影と同じ座標), `origin: normalization`

`steps` に書く手順と引数.

| 項目の種類 | 手順 |
| --- | --- |
| `image`, `capture` | `resize` (`width`, `height`), `grayscale`, `rgb`. 撮影では各枚の画像にかけ, `resize` では深度, 信頼度, 内部パラメータも同じ倍率に直す |
| `mask` | `resize_mask` (`width`, `height`). 書き出しが画像の `resize` から決める |
| `point_cloud` | `sample_points` (`points`, `seed`) |

`items/` のファイルは手順をかけた後のもの. 推論のときは, 新しい 1 件に同じ手順をかける (画像, 領域, 点群は `transform_entry`, 撮影は `normalize_capture` に `steps` を渡す).

#### normalization

撮影と点群の正規化の説明.

| キー | 型 | 中身 |
| --- | --- | --- |
| `method` | 文字 | `view_center` (1 件ごとに, 撮影の姿勢だけから求めた物の中心を原点にする) |
| `translation_only` | 真偽値 | true (平行移動だけで, 回転と拡大縮小はかけない) |
| `scale` | 数 | 1.0 |
| `units` | 文字 | `meter` |
| `entries` | 文字のリスト | 正規化をかけた項目 (`capture`, `cloud`) |
| `columns` | 文字のリスト | 件ごとの平行移動の量を入れた表の列 (`shift_x`, `shift_y`, `shift_z`) |
| `formula` | 文字 | `normalized = original + shift` (正規化した座標 = 元の座標 + shift) |

#### source

元の場所の記録. 手元の場所は書かず, 最後の部分の名前だけを残す.

- `export_image_masks`: `images` と `masks` (画像と領域のディレクトリの名前), `mask_suffix` (領域のファイル名から除いて組にした文字), `paths: name_only`, `note`
- `export_capture_clouds`: `captures` と `clouds` (撮影と点群の場所の名前), `cloud_units` (元の点群の単位. `meter`, `centimeter`, `millimeter`), `paths: name_only`, `note`
- `export_group_rows`: バージョン 1 の `source` と同じ形に, `id` (行を見分ける列. 渡さなければ null) を足したもの

### items の表

1 行が 1 件. 正解の付いた件を先に, 正解の無い件 (`unlabeled`) を後ろに並べる.

| 列 | 中身 |
| --- | --- |
| `id` | 件の id (文字). 画像と領域は元のファイル名から拡張子を除いたもの, 撮影は撮影のディレクトリの名前, クラスタリングの表は行を見分ける列の値 (渡さなければ 0 からの行の位置) |
| `split` | 分割の名前 (`train`, `valid`, `test`, `unlabeled`) |
| `group` | 件のグループ. 書き出しに `groups` を渡した場合だけある. 正解の無い件で `groups` に無いものは空 |
| `<項目の名前>` | ファイルとディレクトリの項目は, データセットからの相対パス (区切りは `/`). 列の項目は値. `unlabeled` の件では, 正解の項目は空 |
| `shift_x`, `shift_y`, `shift_z` | 撮影と点群だけ. 正規化で件ごとにかけた平行移動の量 |

- 空の値は, parquet では null, csv では空の文字
- `load_items` は csv を読むとき, `id`, `split`, `group` と, 数でない列の項目を文字として読む. 空の文字を欠損にするのは列の項目 (`placement: column`) だけ. `id`, `split`, `group` と, ファイルとディレクトリの項目では, 空の文字は空の文字のまま残る. 数の列の項目は数値に直し, 数値にならない値も欠損にする

## 他の段階が読むもの

各段階が実際に読んでいるキーとファイル. `dataset.yaml` を読んだ辞書か, ML-EDA の関数で読んだ説明 `info` から, 直接キーを取り出す所を含める. ML-EDA の `Dataset` の属性 (`features`, `target`, `targets`) を通して読む所と, ML-EDA の関数が返す加工した値 (`model_inputs` の結果など) は含めない.

### dataset.yaml (バージョン 1)

| キー | 読む段階と使い方 |
| --- | --- |
| `format_version` | ML-Inference (推論パッケージにコピーした説明の読み分け), ML-Fathom (一覧), ML-Provide (テスト用の分割を選べるか), ML-Quest の学習のスクリプト (ML-Found の `write_task` に渡す) |
| `created_at` | ML-Fathom (一覧) |
| `kind` | ML-Inference (データの種類), ML-Provide (推論パッケージの種類), ML-Fathom (一覧), ML-Quest の学習のスクリプト (表か画像か), ML-Quest の `table_encoding` (表の生成のとき, 表のデータセットかを見る. ML-CreateArchitecture が呼ぶ) |
| `task` | ML-Inference (出力の決め方), ML-Fathom (一覧), ML-Quest の学習のスクリプト (生成の条件, 課題ごとの雛形) |
| `name` | ML-Quest の学習のスクリプト (ML-Found の `write_task` に渡す) |
| `target`, `targets` | ML-Inference (値を戻す, 結論と説明の列), ML-Provide (正解の列), ML-Fathom (一覧) |
| `features` | ML-Inference と ML-Provide (`name`. 使わない列の判定, 知っている列), ML-Dashboard (`name`. 推論パッケージにコピーした説明から, 実験が使った列), ML-Fathom (数) |
| `classes` | ML-Inference (クラスの名前), ML-Quest の学習のスクリプト |
| `text_column` | ML-Inference, ML-Provide (文の列) |
| `splits` | ML-Fathom (`rows`), ML-Inference (分割の名前, `rows`, `items`, `shape`), ML-Provide (`test` の `file` と `rows`, 全ての分割の `rows`) |
| `source.loader`, `source.options` | ML-Inference (推論するデータを学習と同じ読み方で読む), ML-Dashboard (推論パッケージにコピーした説明から, 元のデータの読み方), ML-Provide (元のデータを学習と同じ読み方で読み直して ID の列を戻す. 学習したときの読み方を画面で説明する. `options.derive` の `name` と `column` で, 答え合わせに残す列を決める. 作った列の画面での説明には, `derive` の全てのキーを使う) |
| `source.columns` | ML-Inference (学習に使ったデータの元の列), ML-Provide (知っている列, ID の列を戻すときの確認) |
| `source.size`, `source.modified` | ML-Provide (ID の列を戻す前に, 問題の設定にある元のファイルの大きさと更新時刻がこの値と同じかを見る. 違えば戻さない) |
| `source.name` | ML-Provide (学習したときのデータの名前) |
| `recipe` | ML-Inference (レシピのコピー), ML-Provide (レシピを読む) |
| `anomaly` | ML-Quest の学習のスクリプト (`id`, `rows.<分割>.anomaly`), ML-Fathom (中身を全て画面に出す) |
| `uplift` | ML-Quest の学習のスクリプト (`id`, `treatment`, `outcome`), ML-CreateArchitecture (`id`, `treatment`. モデルの入力に数えない列), ML-Fathom (中身を全て) |
| `price` | ML-Quest の学習のスクリプト (`id`, `price`, `cost`, `product`), ML-CreateArchitecture (同じ 4 つ), ML-Fathom (中身を全て) |
| `demand` | ML-Quest の学習のスクリプト (`id`, `product`, `date`, `units`, `stock`, `target`, `horizon`, `interval`, `splits.train` の `rows`, `products`, `demand_mean`), ML-CreateArchitecture (`id`, `product`, `date`, `units`, `stock`), ML-Fathom (中身を全て) |
| `written` | 読む段階はまだ無い. 読むときは, キーを直接取り出さずに ML-EDA の `read_written` を使う (答えの読み方を, どの段階でも同じにするため) |

ML-CreateArchitecture は, 課題ごとのキーの値が null なら「その列は無い」とし, キーが無ければ問題の設定の答えを使う.

### dataset.yaml (バージョン 2 と 3)

| キー | 読む段階と使い方 |
| --- | --- |
| `format_version` | ML-Found, ML-Quest, ML-Fathom, ML-Provide (下の「バージョンの扱い」), ML-Inference (推論パッケージにコピーした説明の読み分け, 推論パッケージの形と合うかの確認, `describe_items` の結果), ML-Quest の学習のスクリプト (ログ) |
| `created_at` | ML-Fathom (一覧) |
| `name` | ML-Found (`task.yaml` の `dataset.name`), ML-Inference (データセットの説明), ML-Quest (データを入れたときの通知), ML-Quest の学習のスクリプト (ログ) |
| `role` | ML-Found (`task.yaml` の `role`), ML-Inference (`predict` でなければ止まる), ML-Quest (問題の役割と比べる), ML-Fathom (一覧) |
| `target.kind` | ML-Found (`task.yaml` の `target.kind`), ML-Inference (`mask` か `point_cloud` でなければ止まる), ML-Quest (問題の正解の種類と比べる), ML-Quest の学習のスクリプト (雛形の正解の種類と違えば止まる), ML-Fathom |
| `target.entries` | ML-Inference (正解の項目の既定), ML-Quest の学習のスクリプト (正解の項目の名前), ML-Fathom |
| `target.origin` | ML-Found (`type`, `name`, `settings` だけを `task.yaml` にコピー. 無ければ `type: unknown`), ML-Inference, ML-Quest (`type`, `name`. 学習のスクリプトに付ける README に書く), ML-Fathom (無ければ `unknown`) |
| `entries.<名前>.kind` | ML-Inference (読み込みの種類), ML-Quest の学習のスクリプト (撮影かどうか), ML-Fathom |
| `entries.<名前>.role` | ML-Inference (入力の項目の既定), ML-Quest の学習のスクリプト (入力の項目の名前), ML-Fathom |
| `entries.<名前>.placement` | ML-Inference (推論パッケージにコピーした説明の確認. 元のファイルで比べられるか) |
| `entries.<名前>.shape` | ML-Inference (画像のチャンネル数), ML-Quest の学習のスクリプト (仮のモデルのチャンネル数), ML-Fathom |
| `entries.<名前>.steps` | ML-Inference (推論パッケージと同じ手順か, 元のファイルに同じ手順をかける), ML-Quest (手順を文にする), ML-Fathom |
| `entries.<名前>.values`, `entries.<名前>.classes` | ML-Inference と ML-Quest の学習のスクリプト (領域のクラスの番号と名前) |
| `entries.<名前>.units` | ML-Quest の学習のスクリプト (点群の単位), ML-Fathom |
| `entries.<名前>.convention`, `entries.<名前>.formats` | ML-Fathom (一覧) |
| `splits` | ML-Inference (`items`), ML-Quest (`items`, `valid` があるか), ML-Quest の学習のスクリプト (分割の名前, `valid` があるか), ML-Fathom (`items`) |
| `normalization` | ML-Inference (正規化したか, `columns`), ML-Quest の学習のスクリプト (`units`, `columns`), ML-Fathom (`method`) |
| `notes` | ML-Fathom (一覧) |

### 他のファイル

- `dataset.yaml` の SHA-256: ML-Found が学習のときに, データセットの目印として `source.yaml` に残す. ML-Dashboard と ML-Provide は同じ決まりで今の目印を求め, 実験の目印と比べる (書き出し直したデータセットより実験が古いか). ML-CreateArchitecture はモデルの定義の隣に目印を残し, 定義が古いかを比べる
- `dataset.yaml` の更新時刻: ML-Quest (データを入れたときの記録), ML-Provide (ID の列をキャッシュするときの鍵), ML-Dashboard (モデルの形をキャッシュするときの鍵と, 止まったジョブの後にデータを直したかの判定)
- `recipe.yaml`: ML-Inference (バージョン 1 だけ. 推論パッケージにコピーし, コピーしたものの `steps` と `item_steps` を読む), ML-Provide (`load_recipe` で読み, 元のデータから ID の列を戻す. 推論パッケージにコピーしたものの `steps` と `split.column` から, 学習に使ったデータの列を集める), ML-Quest の学習のスクリプト (実験のディレクトリにコピーする. 名前は `recipe.yaml` で読む), ML-Dashboard (推論パッケージにコピーしたものから `steps` の `op` と `columns`)
- `learned.npz`: ML-Inference だけが読む. 推論パッケージにコピーし, `format_version`, `train`, `valid`, `columns`, `rows`, `unique` を読む. `distinguishable` が偽の表では, 学習に使った行を示さない
- バージョン 2 と 3 で入力に使った元のファイル: 入力の項目が全て, 手順の無いファイルかディレクトリの項目 (撮影を除く) の場合だけ, ML-Inference が中身の SHA-256 を指紋にする
- 分割の表, `*_items.npy`, `*_target_items.npy`, items の表と `items/` のファイル: どの段階も ML-EDA の関数を通して読む (ML-Provide は `splits.test.file` が普通のファイルかだけを見る)

### バージョンの扱い

バージョン 5 を読む段階はまだ無い. 下のどの段階も, 知らないバージョンとして止まるか, 読めないデータセットとして並べる.

- **ML-Found** (`task_from_dataset`): ML-EDA を使わずに読む. バージョン 2 と 3 の整数 (真偽値を除く) だけを読む. 1 は「`task` に役割と正解を直接書く」よう案内して止まり, 他の値と無い場合も止まる. 知らないキーは無視する
- **ML-Inference**: 推論パッケージを作るときは, ML-EDA の `load_dataset` と `load_items` で読む. 推論パッケージにコピーした説明を読むときは, 2 と 3 では `entries` と `placement` を確認し, 知らない置き方があれば止まる. 他は整数でないか 1 より大きければ止まる. `learned.npz` は, `format_version` が ML-EDA の `LEARNED_FORMAT_VERSION` と違えば, 知らせずに使わない
- **ML-Quest**: ファイルの組の役割で入れたデータセットは, 2 と 3 の整数 (真偽値を除く) なら読む. 3 より新しければ「この ML-Quest では読めない」, 他の値 (1 や無い場合など) は「2 か 3 を入れる」と知らせる. どちらも止めずに, 見つけたこととして返す. 学習のスクリプトは ML-EDA の関数と ML-Found の `task_from_dataset` に任せ, 読めなければ止まる
- **ML-Fathom**: 1, 2, 3 の整数 (真偽値と小数を除く) を読む. 他の値と無い場合は, 一覧を止めずに読めないデータセット (未対応のバージョン) として並べる
- **ML-Provide**: `format_version` を 1 と比べ, 1 以外は ML-Inference の `describe_items` (ML-EDA の `load_items`) に任せる
- **ML-Dashboard**: 推論パッケージにコピーした `dataset.yaml` を YAML のまま読み (`features` の `name`, `source.loader`, `source.options`), バージョンは見ない. モデルの形は ML-EDA の `model_inputs` に任せる
- **ML-CreateArchitecture**: バージョンを自分では見ず, ML-EDA の関数に任せる. 読めなければ, その値が無いものとして扱う

## 他の文書

- `recipe.yaml` の書き方: `load_recipe` の docstring にある
- ML-Found が評価のときに書く強化学習の軌跡 (`trajectories/`): ML-Found の docs/FORMAT.md にある
