# ML-EDA

「機械学習を全て GUI 上で行う」構想のうち, 「データの分析」の段階を担うライブラリ. 機械学習に使うデータを読み込み, 分析し, 前処理して学習用に書き出す. 画面のアプリは [ML-Fathom](https://github.com/victor-von-pooh/ML-Fathom).

## できること

- 表, 時系列, 画像, 文, 点群, 音声, 数値の配列 (計算の結果, 温度や流れの場の観測, 複素数の電波や光の波など) のデータを, 形式を判定して読み込む
- ぼけた画像ときれいな画像, 混ざった音と元の音, 続きの 2 枚の画像のような, 画像どうし, 音声どうしの組と, 写真とその場の音, 写真とその 3D の形 (点群) のような, 種類の違うファイルの組を, フォルダに分けて置いたまま読み込む
- 点群の 1 点ずつに値のあるデータ (形の面の圧力や温度など) を, 点と値の対応を保ったまま読み込む. 値は, 点群と別の `.npy` でも, `.ply` などの点群のファイルの中の列でもよい
- 画像や音声の 1 件ごとに組にした数値の配列 (深度, 動きの値など) と, 写真ごとのカメラの位置 (transforms.json, COLMAP, LLFF. 場面のフォルダが並んでいてもよい) を, 組のまま読み込む
- 1 件に 2 種類以上の数値の配列を使うフォルダ (部品にかかる力, 形, 温度の分布から, 部品が動いた量を求める計算など) を, 種類ごとのフォルダでも, 計算ごとのフォルダでも, 計算ごとに 1 つの .npz にまとめたものでも, 1 件ごとの組として読み込む
- 数値の配列を入れた HDF5 (`.h5`, `.hdf5` など) を, 同じ中身の `.npz` と同じように読み込む. ロボットの動きの記録のように何回分もの記録を 1 つのファイルに入れたものは, グループ 1 つを 1 件とする
- 深度の画像のような, 数を書いた 16 ビットや浮動小数の画像を, 0 から 1 に縮めずに元の数で書き出す
- ロボットの実演の記録 (LeRobot の形のフォルダ) を, カメラの画像と状態からこれからの行動を出す課題のデータとして読み込む
- 道のつながり, 電力の網, 人のつながりなどのグラフを, 頂点の表と辺の表から読み込む
- 読み込んだデータを探索的に分析し (EDA), 統計量, 列どうしの関係, 気付き (欠損の多い列やリークの疑いなど) を返す
- 前処理の手順を並べたもの (レシピ) に従ってデータを分割して前処理し, 学習用のデータセットとして書き出す. 標準化のようにデータから値を求める前処理は, 学習用のデータだけで当てはめる. 画像と領域, 撮影と点群のように入力と正解がファイルの組になるデータも書き出せる. グラフは, 1 枚を分けずに使う形か, 大きさの違うグラフの 1 枚を 1 件とする形で, つながりを保ったまま書き出す
- 書き出したデータセットを学習のスクリプトから読む. 推論のときは, 新しいデータに学習のときと同じ前処理をかける. 新しいグラフの表は, 学習のときと同じ名前と番号で読み, 計算した値を渡した表の行に戻せる
- 課題に合わせたデータ (強化学習の軌跡, 推薦の反応の表, クラスタリングの表など) を要約する

## どのアプリから使われるか

| アプリ | 何に使うか |
| --- | --- |
| ML-Fathom (データの分析) | 画面で行う読み込み, 分析, 前処理, 書き出しの全て |
| ML-Quest (問題の設定) | 手元のデータを読んで, 問いへの回答の候補とレシピのテンプレートを作る. 書き出す学習のスクリプトは, ML-EDA でデータセットを読む |
| ML-CreateArchitecture (モデルの作成) | モデルの入力と出力を, 書き出したデータセットに合わせる |
| ML-Dashboard (学習・評価) | 学習の前に, モデルの入力と出力がデータセットと合うかを確認する |
| ML-Found (学習・評価) | ML-EDA は呼ばず, 書き出したデータセットの説明 (`dataset.yaml`) を読む. ML-Found が評価のときに書く強化学習の軌跡は, ML-EDA が読む |
| ML-Inference, ML-Provide (推論) | 書き出したデータセットを読み, 新しいデータに学習のときと同じ前処理をかける |
| ML-Studio | データの種類などの名前を, 各段階と同じ言い方で画面に出す |

## 導入

```bash
git clone https://github.com/victor-von-pooh/ML-EDA.git
cd ML-EDA
python -m venv .venv
source .venv/bin/activate
pip install -e ".[all]"     # parquet, Excel, 画像, 動画, 文のサブワード分割, WAVE 以外の音声, HDF5 も使う場合 (基本の機能だけなら pip install -e . でもよい)
pip install -e ".[dev,all]" # テストも動かす場合
```

PyPI には公開していない. 別の環境 (学習用のプロジェクトなど) に入れるときは `pip install "ml-eda[all] @ git+https://github.com/victor-von-pooh/ML-EDA.git"` を使う. Python 3.10 以上が必要.

## 使い方

学習のスクリプトでは, 書き出したデータセットを `load_dataset` で読む. ML-Quest が書き出すテンプレートも同じように読む.

```python
from torch.utils.data import DataLoader, TensorDataset

from ml_eda import load_dataset, model_inputs

path = "datasets/titanic"                   # ML-Fathom で書き出したデータセット
dataset = load_dataset(path)
model_inputs(path)                          # モデルの入力の形と出力の数

# 学習用と検証用は PyTorch のテンソルで受け取る (numpy の配列なら arrays)
train = TensorDataset(*dataset.tensors("train"))
valid = TensorDataset(*dataset.tensors("valid"))
train_loader = DataLoader(train, batch_size=32, shuffle=True)
valid_loader = DataLoader(valid, batch_size=32)
dataset.info["classes"]                     # 分類のクラス (番号の順)

# 推論のときは, 新しいデータに学習のときと同じ前処理をかける
features = dataset.transform(new_frame)     # 学習に使う列だけの表
```

画像と領域のように, 入力と正解がファイルの組になっているデータセットは `load_items` で読む. 関数ごとの引数と戻り値は, 各関数の docstring にある.

## 文書

- [docs/FORMAT.md](docs/FORMAT.md): 書き出すデータセットのディレクトリの構成と, 説明のファイル `dataset.yaml` の形
- [CODING_STYLE.md](CODING_STYLE.md): コードの書き方
- [CLAUDE.md](CLAUDE.md): このリポジトリで作業するときの方針

## ライセンス

MIT
