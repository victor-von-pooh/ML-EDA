import re
from collections import Counter
from pathlib import Path
from typing import Any, Optional, Union

from ml_eda.loaders import (
    SNIFF_BYTES, guess_delimiter, guess_encoding, read_head, split_line,
    unique_names
)

# 推定に使う先頭の行の数
SHAPE_LINES = 60

# 気象庁の CSV で, 値ではなく値の補足を表す列の印 (補足の行に書かれる)
NOTE_WORDS = ("品質情報", "均質番号", "現象なし情報")

# 日付らしいセル (2016/1/1, 2016-01-01, 2016年1月1日 など)
DATE_PATTERN = re.compile(r"^\d{1,4}[-/年.]\d{1,2}([-/月.]\d{1,2})?")


def cell_class(cell: str) -> str:
    """
    セルの文字の種類を返す関数

    Parameters
    ----------
    cell: str
        セルの文字

    Returns
    ----------
    kind: str
        empty (空), number (数), date (日付), text (その他の文字)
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


def find_data_start(rows: list[list[str]], width: int) -> Optional[int]:
    """
    データの始まる行を探す関数

    Parameters
    ----------
    rows: list[list[str]]
        先頭の行のセルの並び (空行は空の並び)
    width: int
        データの行に多い列の数

    Returns
    ----------
    start: Optional[int]
        データの始まる行の位置 (見つからなければ None)
    """
    # 後ろ半分のデータらしい行から, 列ごとに多いセルの種類を求める
    wide = [
        index for index, row in enumerate(rows)
        if len(row) == width and any(cell.strip() for cell in row)
    ]
    if not wide:
        return None
    tail = wide[len(wide) // 2:]
    common = [
        Counter(
            cell_class(rows[index][position]) for index in tail
            if cell_class(rows[index][position]) != "empty"
        ).most_common(1)
        for position in range(width)
    ]
    usual = [found[0][0] if found else "empty" for found in common]

    # 列の数が同じで, 空でないセルの 8 割以上が種類の合う最初の行
    for index in wide:
        kinds = [cell_class(cell) for cell in rows[index]]
        filled = [
            position for position in range(width) if kinds[position] != "empty"
        ]
        matched = sum(
            kinds[position] == usual[position] for position in filled
        )
        if filled and matched >= 0.8 * len(filled):
            return index

    return None


def find_header_row(rows: list[list[str]], start: int) -> Optional[int]:
    """
    列の名前の行を探す関数

    Parameters
    ----------
    rows: list[list[str]]
        先頭の行のセルの並び
    start: int
        データの始まる行の位置

    Returns
    ----------
    header_row: Optional[int]
        データより前で, 数でない文字のセルが最も多い行 (同じ数なら後ろの
        行. 無ければ None)
    """
    # 地点の行のように 1 つ欠けた行より, 全てが埋まった項目の行を選ぶ
    best, best_count = None, 0
    for index in range(start):
        count = sum(
            cell_class(cell) in ("text", "date") for cell in rows[index]
        )
        if count >= best_count and count > 0:
            best, best_count = index, count

    return best


def suggest_shape(
    path: Union[str, Path], lines: int = 15, samples: int = 5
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
        列ごとに返す見本の値の数

    Returns
    ----------
    shape: dict
        次の鍵を持つ辞書
        - encoding: 推定した文字コード
        - sep: 推定した区切り文字
        - rows: 先頭の lines 行を, セルに分けた並び (空行は空の並び.
          行の位置は設定の header_row と data_start の数え方と同じ)
        - options: 推す設定 (header_row, data_start, columns, names)
        - needed: 設定なしでは表として読めないか, 読み違えるか (説明の
          行や外す列がある場合に True)
        - columns: 列ごとの辞書の並び (position: 位置, header: 列の名前
          の行の文字, note: 補足の行の文字, values: 見本の値, used: 推す
          設定で使うか)

    Raises
    ----------
    FileNotFoundError
        ファイルが無い場合
    ValueError
        空の場合と, 表の形の行が見つからない場合
    """
    # 先頭を文字コードを推定して読み, 行ごとにセルに分ける (途中で切れた
    # 最後の行は除く)
    target = Path(path).expanduser()
    if not target.is_file():
        raise FileNotFoundError(f"{target} がありません。")
    head = read_head(target)
    encoding = guess_encoding(head)
    text = head.decode(encoding, errors="replace")
    sep = guess_delimiter(text)
    raw = text.splitlines()
    if len(head) >= SNIFF_BYTES:
        raw = raw[:-1]
    rows = [split_line(line, sep) for line in raw[:SHAPE_LINES]]
    if not any(rows):
        raise ValueError(f"{target.name} は空です。")

    # データの行に多い列の数と, データの始まる行
    counts = Counter(len(row) for row in rows if row)
    width = counts.most_common(1)[0][0]
    start = find_data_start(rows, width)
    if start is None:
        raise ValueError(
            f"{target.name} に表の形の行が見つかりません。"
            "区切り文字を選び直してください。"
        )
    header_row = find_header_row(rows, start)

    # 全ての行が文字の表は, 先頭の行を列の名前の行とする (pandas と同じ)
    if header_row is None and start + 1 < len(rows) and all(
        cell.strip() for cell in rows[start]
    ):
        header_row, start = start, start + 1
    header = rows[header_row] if header_row is not None else []

    # 補足の行 (列の名前の行とデータの間) の印から, 値の補足の列を外す.
    # 見本が全て空の列も外す
    notes = [
        " ".join(
            rows[index][position].strip()
            for index in range(
                (header_row if header_row is not None else -1) + 1, start
            )
            if position < len(rows[index]) and rows[index][position].strip()
        )
        for position in range(width)
    ]
    data_rows = [row for row in rows[start:] if row]
    values = [
        [row[position] for row in data_rows if position < len(row)]
        for position in range(width)
    ]
    used = [
        not any(word in notes[position] for word in NOTE_WORDS)
        and any(value.strip() for value in values[position])
        for position in range(width)
    ]
    positions = [position for position in range(width) if used[position]]
    names = unique_names([
        header[position].strip()
        if position < len(header) and header[position].strip()
        else str(position)
        for position in positions
    ])

    # 設定なしで読めるのは, 先頭の行が列の名前で, 次からデータが始まり,
    # 全ての列を使い, 名前の行と列の数が同じ場合
    first = next(index for index, row in enumerate(rows) if row)
    needed = not (
        header_row == first and start == first + 1
        and len(positions) == width and len(header) == width
    )
    shape: dict[str, Any] = {
        "encoding": encoding,
        "sep": sep,
        "rows": rows[:lines],
        "options": {
            "header_row": header_row, "data_start": start,
            "columns": positions, "names": names,
        },
        "needed": needed,
        "columns": [
            {
                "position": position,
                "header": (
                    header[position].strip() if position < len(header)
                    else ""
                ),
                "note": notes[position],
                "values": values[position][:samples],
                "used": used[position],
            }
            for position in range(width)
        ],
    }

    return shape
