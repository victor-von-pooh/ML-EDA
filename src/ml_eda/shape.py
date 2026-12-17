import re
from collections import Counter
from pathlib import Path
from typing import Any, Optional, Union

from ml_eda.loaders import (
    SNIFF_BYTES, guess_delimiter, guess_encoding, place_name, read_head,
    split_rows, unique_names
)

# 推定に使う先頭の行の数
SHAPE_LINES = 60

# 気象庁の CSV で, 値ではなく値の補足を表す列の印 (補足の行に書かれる)
NOTE_WORDS = ("品質情報", "均質番号", "現象なし情報")

# 日付らしいセル (2016/1/1, 2016-01-01, 2016年1月1日 など)
DATE_PATTERN = re.compile(r"^\d{1,4}[-/年.]\d{1,2}([-/月.]\d{1,2})?")


def cell_class(cell: str) -> str:
    """
    セルの文字列の種類を返す関数

    Parameters
    ----------
    cell: str
        セルの文字列

    Returns
    ----------
    kind: str
        empty (空), number (数), date (日付), text (その他の文字列)
    """
    # 桁区切りのカンマは除いて数かを見る
    text = cell.strip()
    if not text:
        return "empty"
    try:
        float(text.replace(",", ""))
        return "number"
    except ValueError:
        pass
    kind = "date" if DATE_PATTERN.match(text) else "text"

    return kind


def usual_classes(rows: list[list[str]], width: int) -> list[str]:
    """
    データらしい行で, 列ごとに多いセルの種類を返す関数

    Parameters
    ----------
    rows: list[list[str]]
        先頭の行のセルのリスト (空行は空のリスト)
    width: int
        データの行に多い列の数

    Returns
    ----------
    usual: list[str]
        列ごとの多い種類 (空でないセルが無い列は empty)
    """
    # 列の数が多い数と同じ行の後ろ半分 (先頭の説明の行を含めないため)
    wide = [
        index for index, row in enumerate(rows)
        if len(row) == width and any(cell.strip() for cell in row)
    ]
    tail = wide[len(wide) // 2:]
    usual = []
    for position in range(width):
        found = Counter(
            kind for index in tail
            if (kind := cell_class(rows[index][position])) != "empty"
        ).most_common(1)
        usual.append(found[0][0] if found else "empty")

    return usual


def match_ratio(row: list[str], usual: list[str]) -> Optional[float]:
    """
    行の空でないセルのうち, 列ごとに多い種類と合うものの割合を返す関数

    Parameters
    ----------
    row: list[str]
        行のセル (列の数は usual と同じ)
    usual: list[str]
        列ごとの多い種類

    Returns
    ----------
    ratio: Optional[float]
        合う割合 (空でないセルが無ければ None)
    """
    # 空のセルは数えない
    kinds = [cell_class(cell) for cell in row]
    filled = [index for index, kind in enumerate(kinds) if kind != "empty"]
    if not filled:
        return None
    ratio = sum(kinds[index] == usual[index] for index in filled) / len(
        filled
    )

    return ratio


def is_data_row(row: list[str], usual: list[str]) -> bool:
    """
    列の名前の行とデータの間にある行が, データの行かを返す関数

    Parameters
    ----------
    row: list[str]
        行のセル
    usual: list[str]
        列ごとの多い種類

    Returns
    ----------
    data: bool
        列の数が多くなく, 補足の印が無く, 多い種類と合うセルが十分にある
        行なら True. 列の数が同じ行は空でないセルの半分以上, 末尾の欄が
        欠けた行は全ての列の半分より多く合えばよい (先頭の行の欠損を,
        データでないと取り違えないため)
    """
    # 空行, 空のセルだけの行, 補足の行, 単位の行はデータでない
    if len(row) > len(usual) or any(
        word in cell for cell in row for word in NOTE_WORDS
    ):
        return False
    ratio = match_ratio(row, usual[:len(row)])
    if ratio is None:
        return False
    if len(row) == len(usual):
        return ratio >= 0.5
    # 末尾の欠けた欄と空のセルは合わないセルとして数える (1 欄だけの注の
    # 行を, データと取り違えないため)
    matched = sum(
        cell_class(cell) == usual[index] for index, cell in enumerate(row)
    )
    data = matched / len(usual) > 0.5

    return data


def find_anchor(rows: list[list[str]], usual: list[str]) -> Optional[int]:
    """
    確かにデータと言える最初の行を探す関数

    Parameters
    ----------
    rows: list[list[str]]
        先頭の行のセルのリスト
    usual: list[str]
        列ごとの多い種類

    Returns
    ----------
    anchor: Optional[int]
        列の数が同じで, 空でないセルの 8 割以上が多い種類と合う最初の行
        (見つからなければ None)
    """
    # 列の名前の行は種類が合わないので選ばない
    for index, row in enumerate(rows):
        if len(row) != len(usual):
            continue
        ratio = match_ratio(row, usual)
        if ratio is not None and ratio >= 0.8:
            return index

    return None


def find_header_row(rows: list[list[str]], anchor: int) -> Optional[int]:
    """
    列の名前の行を探す関数

    Parameters
    ----------
    rows: list[list[str]]
        先頭の行のセルのリスト
    anchor: int
        確かにデータと言える最初の行

    Returns
    ----------
    header_row: Optional[int]
        anchor より前で, 数でないセルが最も多い行 (同じ数なら後ろの行.
        無ければ None)
    """
    # 地点の行のように 1 つ欠けた行より, 全てが埋まった列の名前の行を選ぶ
    best, best_count = None, 0
    for index in range(anchor):
        count = sum(
            cell_class(cell) in ("text", "date") for cell in rows[index]
        )
        if count >= best_count and count > 0:
            best, best_count = index, count

    return best


def find_data_start(
    rows: list[list[str]], usual: list[str], header_row: Optional[int],
    anchor: int
) -> int:
    """
    データの始まる行を決める関数

    Parameters
    ----------
    rows: list[list[str]]
        先頭の行のセルのリスト
    usual: list[str]
        列ごとの多い種類
    header_row: Optional[int]
        列の名前の行
    anchor: int
        確かにデータと言える最初の行

    Returns
    ----------
    start: int
        列の名前の行と anchor の間で, データでない最後の行の次の行
        (データでない行が無ければ列の名前の行の次)
    """
    # 間の行のうち, 空行や補足の行だけを飛ばす
    first = 0 if header_row is None else header_row + 1
    start = first
    for index in range(first, anchor):
        if not is_data_row(rows[index], usual):
            start = index + 1

    return start


def column_notes(
    rows: list[list[str]], first: int, start: int, width: int
) -> list[str]:
    """
    列の名前の行とデータの始まる行の間に書かれた, 列ごとの文字列を返す
    関数

    Parameters
    ----------
    rows: list[list[str]]
        先頭の行のセルのリスト
    first: int
        間の最初の行
    start: int
        データの始まる行
    width: int
        列の数

    Returns
    ----------
    notes: list[str]
        列ごとに, 間の行の空でないセルを空白でつないだ文字列
    """
    # 気象庁の補足の行 (品質情報など) を列ごとに集める
    notes = [
        " ".join(
            rows[index][position].strip() for index in range(first, start)
            if position < len(rows[index]) and rows[index][position].strip()
        )
        for position in range(width)
    ]

    return notes


def suggest_shape(
    path: Union[str, Path], lines: int = 15, samples: int = 5,
    sep: Optional[str] = None, encoding: Optional[str] = None
) -> dict[str, Any]:
    """
    生の CSV を表に整える読み込みの設定の案を返す関数

    先頭に説明の行, 空行, 補足の行がある CSV (気象庁の CSV など) で, 列の
    名前の行, データの始まる行, 使う列, 列の名前を推定する. 返す設定は
    そのまま load_data の csv の読み込みの設定に渡せる

    Parameters
    ----------
    path: Union[str, Path]
        CSV のファイル
    lines: int = 15
        返す先頭の行の数
    samples: int = 5
        列ごとに返すサンプルの値の数
    sep: Optional[str] = None
        区切り文字 (None なら推定する. 読み込みの設定で選んだ値を渡す)
    encoding: Optional[str] = None
        文字コード (None なら推定する. 読み込みの設定で選んだ値を渡す)

    Returns
    ----------
    shape: dict[str, Any]
        次のキーを持つ辞書
        - encoding: 使った文字コード (渡した値か, 推定した値)
        - sep: 使った区切り文字 (渡した値か, 推定した値)
        - rows: 先頭の lines 行を, セルに分けたリスト (空行は空の
          リスト. 行の位置は設定の header_row と data_start の数え方と
          同じ)
        - options: おすすめの設定 (header_row, data_start, columns,
          names, headers)
        - needed: 設定なしでは表として読めないか, 読み違えるか (説明の
          行や外す列がある場合に True)
        - columns: 列ごとの辞書のリスト (position: 位置, header: 列の
          名前の行の文字列, note: 補足の行の文字列, values: サンプルの
          値, used: おすすめの設定で使うか)

    Raises
    ----------
    FileNotFoundError
        ファイルが無い場合
    ValueError
        空の場合, 表の形の行が見つからない場合, 使えない文字コードか
        2 文字以上の区切り文字を渡した場合
    """
    # 先頭を文字コードを推定して読み, 行ごとにセルに分ける (途中で切れた
    # 最後の行は除く. 行の数え方は pandas の skiprows と同じで, 引用符の
    # 中の改行は行の区切りとしない)
    target = Path(path).expanduser()
    if not target.is_file():
        raise FileNotFoundError(f"{place_name(target)} がありません。")
    head = read_head(target)
    encoding = encoding or guess_encoding(head)
    try:
        text = head.decode(encoding, errors="replace")
    except LookupError as error:
        raise ValueError(
            f"文字コード「{encoding}」は使えません。"
            "読み込みの設定で文字コードを選び直してください。"
        ) from error
    # BOM は pandas と同じく除く (utf-8 を選んだ BOM 付きのファイルでも,
    # 列の名前を load_data と同じにするため)
    text = text.removeprefix("\ufeff")
    sep = sep or guess_delimiter(text)
    if len(sep) != 1:
        raise ValueError(
            f"区切り文字「{sep}」は使えません。"
            "区切り文字は 1 文字で選んでください。"
        )
    rows = split_rows(text, sep)
    if len(head) >= SNIFF_BYTES:
        rows = rows[:-1]
    rows = rows[:SHAPE_LINES]
    if not any(rows):
        raise ValueError(f"{target.name} は空です。")

    # データの行に多い列の数, 列の名前の行, データの始まる行
    width = Counter(len(row) for row in rows if row).most_common(1)[0][0]
    usual = usual_classes(rows, width)
    anchor = find_anchor(rows, usual)
    if anchor is None:
        raise ValueError(
            f"{target.name} に表の形の行が見つかりません。"
            "区切り文字を選び直してください。"
        )
    header_row = find_header_row(rows, anchor)
    start = find_data_start(rows, usual, header_row, anchor)

    # 全ての列が文字列の表は, 先頭の行を列の名前の行とする (pandas と同じ)
    if header_row is None and start + 1 < len(rows) and all(
        cell.strip() for cell in rows[start]
    ):
        header_row, start = start, start + 1
    header = rows[header_row] if header_row is not None else []

    # 補足の行の印 (品質情報など) がある列だけを外す. 空の列は外さない
    # (先頭だけ空の列や, まばらな列を黙って消さないため)
    first = 0 if header_row is None else header_row + 1
    notes = column_notes(rows, first, start, width)
    used = [
        not any(word in notes[position] for word in NOTE_WORDS)
        for position in range(width)
    ]
    positions = [position for position in range(width) if used[position]]
    texts = [
        header[position].strip() if position < len(header) else ""
        for position in range(width)
    ]
    names = unique_names([texts[position] or str(position)
                          for position in positions])
    options: dict[str, Any] = {
        "header_row": header_row, "data_start": start,
        "columns": positions, "names": names,
    }
    if header_row is not None:
        options["headers"] = [texts[position] for position in positions]

    # 設定なしで読めるのは, 先頭の行が列の名前の行で, その後に空行を
    # 挟んでデータが始まり, 全ての列を使い, 列の名前の行と列の数が同じ
    # 場合 (pandas は空行を飛ばして読む)
    nonblank = next(index for index, row in enumerate(rows) if row)
    needed = not (
        header_row == nonblank
        and not any(rows[index] for index in range(first, start))
        and len(positions) == width and len(header) == width
    )
    data_rows = [row for row in rows[start:] if row]
    shape: dict[str, Any] = {
        "encoding": encoding,
        "sep": sep,
        "rows": rows[:lines],
        "options": options,
        "needed": needed,
        "columns": [
            {
                "position": position,
                "header": texts[position],
                "note": notes[position],
                "values": [
                    row[position] for row in data_rows
                    if position < len(row) and row[position].strip()
                ][:samples],
                "used": used[position],
            }
            for position in range(width)
        ],
    }

    return shape
