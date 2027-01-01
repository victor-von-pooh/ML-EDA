# 画面に出す日本語の名前の表. 名前はこの 1 か所にだけ置き, このライブラリの文と
# ML-Fathom などの画面はここから読む. キーは保存するレシピ, 分析の結果, データ
# セットの説明に書く名前で, 変えない.

# 前処理の手順の名前 (キーは STEPS, ITEM_STEPS, TARGET_STEPS の op. 2 つの種類
# に入る手順もある)
STEP_NAMES = {
    # 表の手順
    "aggregate_rows": "行の集計",
    "fill_dates": "記録の無い日の 0 埋め",
    "drop_columns": "列の削除",
    "drop_missing": "欠損のある行の削除",
    "drop_duplicates": "重複した行の削除",
    "normalize_text": "表記ゆれの統一",
    "filter_rows": "行の絞り込み",
    "cast": "型の変換",
    "impute": "欠損の補完",
    "clip": "外れ値の切り詰め",
    "log": "対数変換",
    "standardize": "標準化",
    "minmax": "最小最大正規化",
    "one_hot": "ワンホットエンコード",
    "label_encode": "ラベルエンコード",
    "datetime_parts": "日時の分解",
    "lag": "ラグと移動平均",
    "lead": "目的変数を先へずらす",
    "neighbor_rows": "前後の行の値を並べる",
    "condition": "条件で列を作る",
    # 1 件ごとの前処理
    "resize": "画像のリサイズ",
    "grayscale": "グレースケール化",
    "rgb": "RGB への変換",
    "raw_values": "元の数のまま使う",
    "normalize": "画素の正規化",
    "vocabulary": "語彙の作成とトークン化",
    "pretrained_tokenizer": "学習済みのモデルの tokenizer でトークン化",
    "resize_mask": "マスクのリサイズ",
    "sample_points": "点の数の統一",
    "normalize_cloud": "点群の正規化",
    "resample": "リサンプリング",
    "mix_channels": "チャンネル数の統一",
    "fix_length": "長さの統一",
    "pretrained_feature_extractor": "学習済みのモデルの特徴の抽出",
    "pretrained_image_processor": "学習済みのモデルの画像の前処理",
    "standardize_array": "配列の標準化",
    "coarsen_array": "格子を粗くする",
    # 正解の手順
    "segment_frames": "区間を刻みごとのクラスに変換",
    "align_audio": "正解の音声を入力にそろえる",
    "align_array": "正解の配列をそろえる",
}

# 列の型の名前 (キーは分析の結果の列ごとの type)
TYPE_NAMES = {
    "numeric": "数値",
    "categorical": "カテゴリ",
    "boolean": "2 値",
    "datetime": "日時",
    "text": "文",
    "id": "ID",
    "constant": "定数",
    "empty": "空",
    "other": "その他",
}

# データの種類の名前 (キーは KINDS と, 記録した軌跡と反応の表の種類)
KIND_NAMES = {
    "table": "表",
    "timeseries": "時系列",
    "image": "画像",
    "text": "文",
    "pointcloud": "点群",
    "capture": "多視点の撮影",
    "audio": "音声",
    "array": "数値の配列",
    "graph": "グラフ",
    "trajectory": "記録した軌跡",
    "reactions": "反応の表",
}

# 項目の種類の名前 (キーはデータセットの説明の entries.<名前>.kind.
# model_inputs の target_kind もここから引くので, 正解の種類も載せる)
ENTRY_KIND_NAMES = {
    "image": "画像",
    "mask": "領域",
    "point_cloud": "点群",
    "capture": "多視点の撮影",
    "boxes": "バウンディングボックス",
    "vector": "ベクトル",
    "row": "表の 1 行",
    "text": "文",
    "value": "数の値",
    "class": "種類の値",
    "id": "ID",
    "segments": "時間の区間",
    "audio": "音声",
    "array": "数値の配列",
}


# データセットの形の名前 (キーは書き出したデータセットの形)
DATASET_FORM_NAMES = {
    "table": "表",
    "items": "ファイルの組",
    "group": "クラスタリングの表",
}

# 読み込みの名前 (キーは register_loader で登録した読み込みの name)
LOADER_NAMES = {
    "csv": "CSV",
    "json": "JSON",
    "parquet": "Parquet",
    "excel": "Excel",
    "npy": "NumPy の配列",
    "image_folder": "画像のフォルダ",
    "text_lines": "文のファイル",
    "pointcloud": "点群のファイル",
    "capture": "多視点の撮影のフォルダ",
    "audio_folder": "音声のフォルダ",
    "array_file": "数値の配列のファイル",
    "array_folder": "数値の配列のフォルダ",
    "lerobot": "ロボットの実演のフォルダ (LeRobot)",
    "graph": "頂点と辺の表 (グラフ)",
}

# 正解の出どころの名前 (キーはデータセットの説明の target.origin.type と,
# task.yaml と推論パッケージの正解の出どころ). environment, self, none は
# task.yaml だけが使う. torch を
# 入れない画面からも読めるよう, ここに置く
ORIGIN_NAMES = {
    "process": "今ある処理の出力",
    "annotation": "人が付けた",
    "measurement": "測定",
    "synthetic": "作った正確な正解",
    "environment": "環境の報酬",
    "self": "データ自身から作った正解",
    "none": "正解なし",
    "unknown": "分からない",
}

# エピソードの終わり方の名前 (キーは記録した軌跡の要約の ends と, ML-Found の
# 評価の end)
END_NAMES = {
    "terminated": "終了 (terminated)",
    "truncated": "打ち切り (truncated)",
    "max_steps": "ステップ数の上限",
    "stop": "安全上の制約で停止",
    "handover": "安全上の制約で元の制御に戻した",
    "open": "終わりの記録なし",
}

# 安全上の制約の結果の名前 (キーは記録した軌跡の guard の列の値と, 推論の
# 1 回ごとの結果)
GUARD_NAMES = {
    "ok": "通過",
    "clipped": "範囲内に補正",
    "fallback": "決めた行動に切り替え",
    "stop": "停止",
    "handover": "元の制御に戻す",
    "missing": "記録なし",
}


# 前処理の手順の引数の名前 (手順ごとに意味の違う引数は STEP_PARAM_NAMES を
# 先に引く)
PARAM_NAMES = {
    # 表の手順
    "columns": "列",
    "column": "列",
    "by": "系列を分ける列",
    "compare": "比べ方",
    "value": "比べる値",
    "drop": "元の列を削除する",
    "factor": "四分位範囲の倍率",
    "format": "日時の書き方",
    "freq": "ずらす間隔",
    "gap": "移動平均の始まり",
    "horizon": "何期先",
    "how": "集計の仕方",
    "indicator": "欠損を示す列を加える",
    "lags": "ラグ幅",
    "windows": "移動平均の幅",
    "lowercase": "小文字にする",
    "match": "時刻の合わせ方",
    "categories": "カテゴリの順",
    "max_categories": "カテゴリの上限",
    "mode": "正解の作り方",
    "name": "作る列の名前",
    "positive": "合う行の値",
    "run": "回の番号を入れる列",
    "negative": "合わない行の値",
    "offsets": "行のずれ",
    "edge": "足りない行の扱い",
    "parts": "取り出す部分",
    "strategy": "埋め方",
    "time": "時刻の列",
    "to": "変換後の型",
    "until": "埋める範囲の終わり",
    # 1 件ごとの前処理
    "width": "幅",
    "height": "高さ",
    "scale": "掛ける数",
    "missing": "測れなかった所の印",
    "fill": "測れなかった所の扱い",
    "points": "点の数",
    "seed": "乱数のシード",
    "rate": "標本化の周波数",
    "method": "補間の方法",
    "channels": "チャンネルの数",
    "seconds": "長さの秒数",
    "cells": "1 つにまとめる点の数",
    "target_cells": "正解で 1 つにまとめる点の数",
    "align": "残す位置",
    "max_tokens": "語彙の上限",
    "min_count": "最小の出現数",
    "length": "並びの長さ",
    "prefix": "文の前に付ける言葉",
    "unit": "区切りの単位",
    "model": "学習済みのモデルの名前",
    "revision": "モデルのリビジョン",
    "language": "言語",
    "task": "課題",
    # 正解の手順
    "step": "刻みの秒",
}

# 手順ごとに意味の違う引数の名前 (キーは手順の op)
STEP_PARAM_NAMES = {
    "impute": {"value": "定数の値"},
    "aggregate_rows": {
        "by": "まとめる列", "columns": "集計する列", "time": "日にそろえる列"
    },
    "fill_dates": {"columns": "0 で埋める列", "time": "日付の列"},
    "neighbor_rows": {"by": "回を分ける列"},
    "coarsen_array": {"method": "まとめ方"},
    "resize": {"method": "元の数の縮め方"},
}

# 読み込みの設定の名前 (キーは読み込みに渡す options の名前)
OPTION_NAMES = {
    "sep": "区切り文字",
    "encoding": "文字コード",
    "header": "列の名前の行",
    "header_row": "表に整えるときの列の名前の行",
    "data_start": "データの始まる行",
    "names": "使う列に付ける名前",
    "headers": "列の名前の行に書かれていた文字列",
    "derive": "条件から作る列",
    "time_column": "日時の列",
    "text_column": "文の列",
    "as_written": "文字のまま読む列",
    "kind": "データの種類",
    "sheet": "シート",
    "records": "レコードの鍵",
    "key": "配列の名前",
    "columns": "列の名前",
    "digest": "中身のハッシュを求める",
    "follow_links": "外を指すリンクの先も読む",
    "folders": "フォルダの分け方",
    "split_seconds": "録音を分ける長さ (秒)",
    "split_overlap": "録音の区間を重ねる長さ (秒)",
    "min_confidence": "深度の信頼度の下限",
    "extra_arrays": "残りの配列も読む",
    "input": "入力の配列",
    "target": "正解の配列",
    "input_axis": "入力のチャンネルの軸",
    "target_axis": "正解のチャンネルの軸",
    "split_frames": "先頭の軸を時刻として分ける",
    "item_length": "そろえる長さ",
    "length_fill": "足りない所の埋め方",
    "length_cut": "長い件の残す所",
    "chunk": "まとめて出す行動の歩数",
    "episode_end": "実演の終わりで足りない行動",
    "every": "何行おきに使うか",
    "cameras": "使うカメラ",
    "goal": "目標の写真にするカメラ",
    "from_column": "辺の始まりの列",
    "to_column": "辺の終わりの列",
    "node_column": "頂点の名前の列",
    "graph_column": "グラフの番号の列",
}

# 分割のしかたの名前 (キーはレシピの split.method)
SPLIT_METHOD_NAMES = {
    "random": "無作為",
    "stratified": "層化",
    "time": "時刻の順",
    "group": "グループごと",
    "group_time": "グループと時刻の組",
    "stratified_group": "グループの層化",
    "given": "列に書いた分け方",
    "none": "分けない",
}

# グラフの 1 件が何かの名前 (キーはレシピとデータセットの説明の unit)
UNIT_NAMES = {
    "whole": "分けない",
    "graph": "グラフ",
}

# グラフの分け方の名前 (キーはグラフのレシピの split.method)
GRAPH_SPLIT_NAMES = {
    "random": "無作為",
    "group": "グループごと",
    "time": "時刻の順",
    "size": "大きいグラフをテスト用",
    "given": "列に書いた分け方",
    "none": "全て学習用",
}

# 同じ網を何度も記録したグラフの扱いの名前 (キーは split.same_network)
SAME_NETWORK_NAMES = {
    "separate": "同じ分割にまとめる",
    "shared": "別の分割に入ってもよい",
}

# 正解の欠けた行の扱いの名前 (キーはレシピの split.unlabeled. normal は
# 異常の検知だけ)
UNLABELED_NAMES = {
    "drop": "削除する",
    "keep": "unlabeled の分割に残す",
    "normal": "正常と見なす",
}

# 異常の検知の行の分け方の名前 (キーは anomaly.rows の分割ごとの鍵)
ANOMALY_ROW_NAMES = {
    "normal": "正常",
    "presumed": "正常 (見なし)",
    "anomaly": "異常",
    "unlabeled": "正解なし",
}


def param_name(name: str, op: str = "") -> str:
    """
    前処理の手順の引数の名前を返す関数

    Parameters
    ----------
    name: str
        引数の名前
    op: str = ""
        手順の名前 (渡せば手順ごとの名前を先に引く)

    Returns
    ----------
    label: str
        日本語の名前 (表に無い引数は名前のまま)
    """
    # 手順ごとの名前を先に
    label = STEP_PARAM_NAMES.get(op, {}).get(name) or PARAM_NAMES.get(
        name, name
    )

    return label


def quoted_step(op: str) -> str:
    """
    前処理の手順の名前をかぎ括弧で囲む関数

    Parameters
    ----------
    op: str
        手順の名前 (STEP_NAMES のキー)

    Returns
    ----------
    quoted: str
        「」で囲んだ手順の日本語の名前
    """
    quoted = f"「{STEP_NAMES[op]}」"

    return quoted


def unset_params(op: str, names: list[str]) -> str:
    """
    決めていない引数を, 画面の欄の名前で伝える文を返す関数

    Parameters
    ----------
    op: str
        手順の名前 (STEP_NAMES のキー)
    names: list[str]
        決めていない引数の名前

    Returns
    ----------
    text: str
        「…」の「…」を決めてください, の形の文
    """
    fields = "と".join(f"「{param_name(name, op)}」" for name in names)
    text = f"{quoted_step(op)}の{fields}を決めてください。"

    return text
