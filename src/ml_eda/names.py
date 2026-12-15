# 画面に出す日本語の名前の表. 前処理の手順, 列の型, データの種類, 項目の
# 種類, 読み込み, 正解の出どころ, エピソードの終わり方, 安全上の制約の結果
# の名前はこの 1 か所にだけ置き, このライブラリの文と ML-Fathom などの
# 画面はここから読む. キーは保存するレシピ, 分析の結果, データセットの説明に
# 書く名前で, 変えない.

# 前処理の手順の名前 (キーは表の手順 STEPS と 1 件ごとの前処理 ITEM_STEPS の
# op. normalize_text は両方にある)
STEP_NAMES = {
    # 表の手順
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
    "condition": "条件で列を作る",
    # 1 件ごとの前処理
    "resize": "画像のリサイズ",
    "grayscale": "グレースケール化",
    "rgb": "RGB への変換",
    "normalize": "画素の正規化",
    "vocabulary": "語彙の作成とトークン化",
    "resize_mask": "マスクのリサイズ",
    "sample_points": "点の数の統一",
    "normalize_cloud": "点群の正規化",
    "resample": "リサンプリング",
    "mix_channels": "チャンネル数の統一",
    "fix_length": "長さの統一",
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
    "trajectory": "記録した軌跡",
    "reactions": "反応の表",
}

# 項目の種類の名前 (キーはバージョン 2 と 3 のデータセットの説明の
# entries.<名前>.kind. 書き出しが書く種類と, 形を決めてある種類の全て)
ENTRY_KIND_NAMES = {
    "image": "画像",
    "mask": "領域",
    "point_cloud": "点群",
    "capture": "多視点の撮影",
    "boxes": "物の箱",
    "vector": "ベクトル",
    "row": "表の 1 行",
    "text": "文",
    "value": "数の値",
    "class": "種類の値",
    "id": "ID",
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
}

# 正解の出どころの名前 (キーはデータセットの説明の target.origin.type と,
# 学習のプロジェクトの task.yaml と推論パッケージの正解の出どころ).
# environment, self, none は task.yaml だけが使う値で, データセットには
# 書けない. torch を入れない画面からも読めるよう, ここにまとめて置く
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

# エピソードの終わり方の名前 (キーは記録した軌跡の要約の ends と, ML-Found
# の安全上の制約付きの評価の end. max_steps はその評価だけが返す値)
END_NAMES = {
    "terminated": "終了 (terminated)",
    "truncated": "打ち切り (truncated)",
    "max_steps": "ステップ数の上限",
    "stop": "安全上の制約で停止",
    "handover": "安全上の制約で元の制御に戻した",
    "open": "終わりの記録なし",
}

# 安全上の制約の結果の名前 (キーは記録した軌跡の guard の列の値と, 推論の
# 1 回ごとの結果. missing は guard の列が空の行)
GUARD_NAMES = {
    "ok": "通過",
    "clipped": "範囲内に補正",
    "fallback": "決めた行動に切り替え",
    "stop": "停止",
    "handover": "元の制御に戻す",
    "missing": "記録なし",
}


def quoted_step(op: str) -> str:
    """
    前処理の手順の名前をかぎ括弧で囲む関数 (このライブラリの文に手順を書くため)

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
