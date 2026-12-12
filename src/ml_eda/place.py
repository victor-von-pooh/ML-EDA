"""
データの場所を, 読む前に確認する関数

読み込みは表の全ての行や全ての画像を読むので, 大きなデータでは何分も
かかる. 読む前に, 読めるか, 読めないなら何が悪くてどうすればよいか,
読めても黙って使わないファイルが無いか, どれだけの大きさかを, 拡張子と
ファイルの数と先頭の数行だけから決める
"""
import csv
import io
import os
from pathlib import Path

import yaml
from typing import NamedTuple, Optional, Union

from ml_eda.loaders import detect, place_name
from ml_eda.pipeline import ITEMS_FORMAT_VERSIONS
from ml_eda.media import (
    IMAGE_EXTENSIONS, MAX_FILES, entry_is_dir, entry_is_file, scan_dir
)

# 圧縮ファイルの拡張子 (中は読まない)
ARCHIVE_EXTENSIONS = (".zip", ".tar", ".gz", ".tgz", ".bz2", ".xz", ".7z",
                      ".rar")

# 読めない文書の拡張子
DOCUMENT_EXTENSIONS = (".pdf", ".doc", ".docx", ".ppt", ".pptx", ".rtf",
                       ".odt", ".pages", ".key", ".html", ".htm", ".md")

# 論文の一覧の書き出しの拡張子 (文献管理のアプリが書くもの)
REFERENCE_EXTENSIONS = (".bib", ".ris", ".enw", ".nbib")

# 読めない画像の拡張子 (iPhone の写真と, カメラの RAW)
OTHER_IMAGE_EXTENSIONS = (".heic", ".heif", ".avif", ".dng", ".cr2",
                          ".cr3", ".nef", ".arw", ".raf", ".orf", ".rw2")

# 表のファイルの拡張子 (画像のフォルダに置いても使わない)
TABLE_EXTENSIONS = (".csv", ".tsv", ".xlsx", ".xlsm", ".xls", ".json",
                    ".jsonl", ".parquet")

# 行を数える区切りの表の拡張子
LINE_TABLE_EXTENSIONS = (".csv", ".tsv")

# 中を調べるファイルの数の上限 (読み込みが読む画像の上限を超えるかが分かる数.
# それより多くは数えずにすぐ返す)
SCAN_FILES = MAX_FILES + 1

# 中に入らないディレクトリ (隠しの名前は別に除く. 道具が作る大きな
# ディレクトリで, データではないもの)
SKIP_DIRS = ("node_modules", "__pycache__")

# OS が置く隠しのファイル (これだけのフォルダは空のフォルダとして扱う)
SYSTEM_FILES = (".DS_Store", ".localized")

# 先頭の行を読む大きさ (行の数え方と, ラベルの表の見出しを見るため)
HEAD_BYTES = 1 << 16

# ラベルの表に見える列の名前 (小文字にして比べる. ファイルの列とラベルの列)
FILE_COLUMNS = ("file", "filename", "file_name", "path", "image", "img",
                "name", "id")
LABEL_COLUMNS = ("label", "labels", "class", "category", "target", "tag")

# 読める形の案内 (読めない理由が分からないときに出す)
READABLE_FORMS = (
    "表 (csv、tsv、xlsx、json、parquet)、画像のフォルダ (png、jpg など)、"
    "1 行に 1 つずつ文を書いた txt、音声 (wav など)、点群 (ply など) の"
    "どれかの形にして、選び直してください。"
)


class Found(NamedTuple):
    """
    場所の中の 1 つのファイル

    Attributes
    ----------
    path: Path
        場所
    size: int
        大きさ (バイト. 調べられなければ 0)
    depth: int
        選んだ場所からの深さ (直下が 1. ファイルを選んだ場合は 0)
    readable: bool
        調べられたか (権限が無いなどで調べられなければ False)
    """
    path: Path
    size: int
    depth: int
    readable: bool = True


def check_place(path: Union[str, Path]) -> dict:
    """
    データの場所を読む前に確認する関数

    Parameters
    ----------
    path: Union[str, Path]
        ファイルかディレクトリ

    Returns
    ----------
    result: dict
        readable (読めそうか), reason (読めない理由と直し方の 2 文.
        読めるなら None), notes (読めても黙って使わないものなどの
        通知の文の並び), bytes (大きさの合計. ディレクトリは調べた
        ファイルまで), files (ファイルの数. ディレクトリは調べた数まで),
        truncated (ファイルが多く, 数え切らずに止めたか), loader (最も
        確からしい読み込みの名前. ファイルの組のデータセットは items.
        読めなければ None)

    Raises
    ----------
    FileNotFoundError
        場所が無い場合
    """
    # 大きさ, 読み込みの候補, 読めない理由, 使わないものの順
    target = Path(path).expanduser()
    if not target.exists():
        raise FileNotFoundError(f"{place_name(target)} がありません。")
    files = list_place(target)
    truncated = len(files) > SCAN_FILES
    files = files[:SCAN_FILES]
    size = sum(file.size for file in files)
    # ファイルの組のデータセットは load_items で読む (load_data の候補には
    # 出ない)
    if is_items(target):
        candidates = [{"loader": "items"}]
    else:
        candidates = detect(target)
    loader = candidates[0]["loader"] if candidates else None
    # 権限の無いファイルがあると, 読み込みは途中で止まるので先に断る
    reason = None
    if loader is None or locked_files(files):
        reason = unreadable_reason(target, files)
    elif target.is_file() and target.suffix.lower() in LINE_TABLE_EXTENSIONS:
        reason = empty_table_reason(target)
    notes = [] if reason else unused_notes(target, files, loader)
    result = {
        "readable": reason is None, "reason": reason, "notes": notes,
        "bytes": size, "files": len(files), "truncated": truncated,
        "loader": loader if reason is None else None,
    }

    return result


def list_place(target: Path) -> list[Found]:
    """
    場所の中のファイルを, 調べる上限より 1 つ多いところまで並べる関数

    数十万のファイルでもすぐ返すように, os.scandir の項目の種類と大きさ
    を使い, 上限を超えたら止める. 隠しのディレクトリと道具のディレクトリ
    (node_modules など) には入らず, 隠しのファイルは数えない. 調べられない
    項目 (権限の無いディレクトリなど) は飛ばす

    Parameters
    ----------
    target: Path
        ファイルかディレクトリ

    Returns
    ----------
    files: list[Found]
        ファイル (上限より 1 つ多いところまで)
    """
    # ファイル 1 つはそのもの. ディレクトリは浅い順にたどる
    if target.is_file():
        size = file_size(target)
        readable = size is not None and os.access(target, os.R_OK)
        files = [Found(target, size or 0, 0, readable)]
        return files
    files = []
    pending = [(str(target), 1)]
    while pending and len(files) <= SCAN_FILES:
        folder, depth = pending.pop(0)
        for entry in scan_dir(folder):
            if entry_is_dir(entry):
                if entry.name not in SKIP_DIRS:
                    pending.append((entry.path, depth + 1))
            elif entry_is_file(entry):
                size = entry_size(entry)
                files.append(Found(Path(entry.path), size or 0, depth,
                                   size is not None))
                if len(files) > SCAN_FILES:
                    break

    return files


def entry_size(entry: os.DirEntry) -> Optional[int]:
    """
    項目の大きさを返す関数 (調べられなければ None)

    Parameters
    ----------
    entry: os.DirEntry
        ファイルの項目

    Returns
    ----------
    size: Optional[int]
        バイトの数 (調べられなければ None)
    """
    # 消えたファイルや, 権限の無いフォルダの中のファイル
    try:
        size = entry.stat().st_size
    except OSError:
        size = None

    return size


def file_size(file: Path) -> Optional[int]:
    """
    ファイルの大きさを返す関数 (調べられなければ None)

    Parameters
    ----------
    file: Path
        ファイル

    Returns
    ----------
    size: Optional[int]
        バイトの数 (調べられなければ None)
    """
    # 消えたファイルや, 権限の無いフォルダの中のファイル
    try:
        size = file.stat().st_size
    except OSError:
        size = None

    return size


def unreadable_reason(
    target: Path, files: Optional[list[Found]] = None
) -> str:
    """
    読める読み込みが無い場所について, 何が起きたかとどうすればよいかの
    2 文を返す関数

    Parameters
    ----------
    target: Path
        ファイルかディレクトリ
    files: Optional[list[Found]] = None
        中のファイル (list_place の結果. None なら並べる)

    Returns
    ----------
    reason: str
        読めない理由と直し方
    """
    # 権限, ファイルは拡張子から, ディレクトリは中のファイルの拡張子から
    name = target.name
    found = (list_place(target) if files is None else files)[:SCAN_FILES]
    locked = locked_files(found)
    if locked:
        reason = locked_reason(target, locked)
        return reason
    if target.is_file():
        reason = file_reason(name, target.suffix.lower())
        return reason
    if not found and not os.access(target, os.R_OK | os.X_OK):
        reason = (f"{name} は、読み出しの権限が無くて中を読めません。権限を"
                  "付けてから、選び直してください。")
        return reason
    if not found and hidden_only(target):
        reason = (f"{name} の中のファイルとフォルダは、名前が「.」で始まるので"
                  "読みません。「.」で始まらない名前に変えてください。")
        return reason
    if not found:
        reason = (f"{name} は空のフォルダです。データのファイルを入れてから"
                  "選んでください。")
        return reason
    suffixes = [file.path.suffix.lower() for file in found]
    images = [file for file in found
              if file.path.suffix.lower() in IMAGE_EXTENSIONS]
    if images and all(file.depth > 2 for file in images):
        reason = (f"{name} の画像は、選んだフォルダから 2 つ以上下のフォルダに"
                  "あるので読めません。読めるのは選んだフォルダの直下か 1 つ下"
                  "までなので、画像を直下か、クラスごとのフォルダ (cat、dog "
                  "など) の中に置いてください。")
        return reason
    tables = [suffix for suffix in suffixes if suffix in TABLE_EXTENSIONS]
    if len(tables) >= 2:
        reason = (f"{name} には表のファイルが {len(tables)} 個あり、まとめては"
                  "読めません。フォルダを開いて、読みたいファイルを 1 つだけ"
                  "選んで、入れ直してください。")
        return reason
    # 最も多い拡張子が, 理由の分かる読めない形なら, その理由を使う
    common = max(set(suffixes), key=suffixes.count)
    known = file_reason("", common)
    if not known.startswith("の形式"):
        reason = f"{name} の中のファイルは、{known.lstrip('は')}"
        return reason
    reason = f"{name} は読める形のデータではありません。{READABLE_FORMS}"

    return reason


def is_items(target: Path) -> bool:
    """
    場所がファイルの組のデータセット (dataset.yaml のバージョンが 2 か 3
    のディレクトリ) かを返す関数

    Parameters
    ----------
    target: Path
        ファイルかディレクトリ

    Returns
    ----------
    items: bool
        ファイルの組のデータセットか (dataset.yaml が読めなければ False)
    """
    # format_version だけを見る. 調べられない場所 (権限の無いフォルダ
    # など) は, 読めない理由の側で扱う
    path = target / "dataset.yaml"
    try:
        if not path.is_file():
            return False
        info = yaml.safe_load(path.read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, yaml.YAMLError):
        return False
    # True == 1 などの取り違えを除く (ML-Quest の is_items と同じ)
    version = info.get("format_version") if isinstance(info, dict) else None
    items = (isinstance(version, int) and not isinstance(version, bool)
             and version in ITEMS_FORMAT_VERSIONS)

    return items


def hidden_only(target: Path) -> bool:
    """
    フォルダに, 名前が . で始まるもの (OS が置くファイルを除く) がある
    かを返す関数

    Parameters
    ----------
    target: Path
        ディレクトリ

    Returns
    ----------
    hidden: bool
        名前が . で始まるファイルかフォルダがあるか
    """
    # .DS_Store などだけなら空のフォルダ
    try:
        with os.scandir(target) as found:
            hidden = any(entry.name.startswith(".")
                         and entry.name not in SYSTEM_FILES
                         for entry in found)
    except OSError:
        hidden = False

    return hidden


def locked_files(files: list[Found]) -> list[Found]:
    """
    読み込みが読む深さ (直下と 1 つ下) の, 調べられなかったファイルを
    返す関数

    Parameters
    ----------
    files: list[Found]
        中のファイル (list_place の結果)

    Returns
    ----------
    locked: list[Found]
        調べられなかったファイル
    """
    # 深いファイルは読み込みが読まないので除く
    locked = [file for file in files if not file.readable and file.depth <= 2]

    return locked


def locked_reason(target: Path, locked: list[Found]) -> str:
    """
    権限が無くて読めないファイルについて, 何が起きたかとどうすればよいか
    の 2 文を返す関数

    Parameters
    ----------
    target: Path
        ファイルかディレクトリ
    locked: list[Found]
        読めないファイル (1 つ以上)

    Returns
    ----------
    reason: str
        読めない理由と直し方
    """
    # フォルダなら数と, 選んだ場所からのパスを名前の順に 3 つまで
    fix = "権限を付けてから、選び直してください。"
    if target.is_file():
        reason = f"{target.name} は、読み出しの権限が無くて読めません。{fix}"
        return reason
    paths = sorted(file.path.relative_to(target).as_posix()
                   for file in locked)
    names = "、".join(paths[:3])
    more = " など" if len(paths) > 3 else ""
    reason = (f"{target.name} には、読み出しの権限が無くて読めないファイルが "
              f"{len(paths)} 個あります ({names}{more})。{fix}")

    return reason


def file_reason(name: str, suffix: str) -> str:
    """
    読めないファイルについて, 拡張子から理由と直し方の 2 文を返す関数

    Parameters
    ----------
    name: str
        ファイルの名前 (空なら名前を付けずに「は」から始める)
    suffix: str
        拡張子 (小文字, 点付き)

    Returns
    ----------
    reason: str
        読めない理由と直し方 (拡張子から分からなければ「の形式」で始まる
        読める形の案内)
    """
    # 圧縮, 古い Excel, 論文の一覧, 文書, 読めない画像, その他
    head = f"{name} " if name else ""
    if suffix in ARCHIVE_EXTENSIONS:
        reason = (f"{head}は圧縮ファイルなので読めません。展開して、できた"
                  "フォルダを選んでください。")
    elif suffix == ".xls":
        reason = (f"{head}は古い Excel の形式 (.xls) なので読めません。Excel で、"
                  ".xlsx か CSV の形式で保存し直してください。")
    elif suffix in REFERENCE_EXTENSIONS:
        reason = (f"{head}は論文の一覧の形式 ({suffix}) なので読めません。"
                  "文献管理のアプリから、題や要旨を列にした CSV で書き出して"
                  "ください。")
    elif suffix in DOCUMENT_EXTENSIONS:
        reason = (f"{head}は文書の形式 ({suffix}) なので読めません。文章なら"
                  " 1 行に 1 つずつ文を書いた txt に、表なら CSV に書き出して"
                  "ください。")
    elif suffix in OTHER_IMAGE_EXTENSIONS:
        reason = (f"{head}は読めない画像の形式 ({suffix}) です。jpg か png に"
                  "変換してください。")
    else:
        label = f" ({suffix}) " if suffix else ""
        reason = f"{head}の形式{label}は読めません。{READABLE_FORMS}"

    return reason


def head_lines(target: Path) -> Optional[list[str]]:
    """
    ファイルの先頭の, 空でない行を返す関数

    改行は LF, CRLF, CR のどれでも行を分ける (古い Mac の Excel が書く
    CR だけの CSV も読み込みは読めるため)

    Parameters
    ----------
    target: Path
        ファイル

    Returns
    ----------
    lines: Optional[list[str]]
        先頭 (HEAD_BYTES まで) の空でない行 (読めなければ None. 文字
        コードが分からない文字は置き換える)
    """
    # 行の区切りは splitlines (CR だけも区切る)
    try:
        with target.open("rb") as handle:
            head = handle.read(HEAD_BYTES)
    except OSError:
        return None
    text = head.decode("utf-8", errors="replace")
    lines = [line for line in text.splitlines() if line.strip()]

    return lines


def empty_table_reason(target: Path) -> Optional[str]:
    """
    区切りの表に, 見出しの後のデータの行が無いときの理由を返す関数

    読み込みは見出しだけの表も 0 行の表として読めるが, 後の段階で使えない
    ので, 確認では読めないとする

    Parameters
    ----------
    target: Path
        csv か tsv のファイル

    Returns
    ----------
    reason: Optional[str]
        データが 0 行なら理由と直し方. 1 行以上ある, 読めない, または
        ファイルが HEAD_BYTES より大きいときは None
    """
    # 空でない行が 1 行以下なら, 見出しだけかまったく空. ただし, ファイル
    # が HEAD_BYTES より大きいときは決めない (列の多い表は見出しの行だけで
    # HEAD_BYTES を超え, データの行が先頭に入らないため)
    lines = head_lines(target)
    if lines is None or len(lines) >= 2:
        return None
    try:
        if target.stat().st_size > HEAD_BYTES:
            return None
    except OSError:
        return None
    if not lines:
        reason = (f"{target.name} は空のファイルです。データを書いてから"
                  "選んでください。")
        return reason
    reason = (f"{target.name} のデータは 0 行です (見出しの行しかありません)。"
              "データの行を足してから選んでください。")

    return reason


def unused_notes(
    target: Path, files: list[Found], loader: str
) -> list[str]:
    """
    読めても黙って使わないものについての通知の文を返す関数

    Parameters
    ----------
    target: Path
        ファイルかディレクトリ
    files: list[Found]
        中のファイル (調べた分)
    loader: str
        読み込みの名前

    Returns
    ----------
    notes: list[str]
        通知の文の並び (無ければ空)
    """
    # 画像のフォルダに置いた表と, 読む数の上限. データセット (dataset.yaml
    # がある) は表を説明として持つので除く
    notes: list[str] = []
    if loader != "image_folder" or not target.is_dir():
        return notes
    if not (target / "dataset.yaml").is_file():
        tables = [file.path for file in files
                  if file.path.suffix.lower() in TABLE_EXTENSIONS]
        if tables:
            notes.append(table_note(tables))
    images = sum(1 for file in files if file.depth <= 2
                 and file.path.suffix.lower() in IMAGE_EXTENSIONS)
    if images > MAX_FILES:
        limit = count_text(MAX_FILES)
        notes.append(
            f"画像が {limit}枚を超えるので、名前の順で先頭の {limit}枚だけを"
            "読みます。残りも使うなら、使わない画像を消すか別のフォルダに"
            f"移して、{limit}枚以下にしてから選び直してください。"
        )

    return notes


def table_note(tables: list[Path]) -> str:
    """
    画像のフォルダに置いた表を使わないことの通知の文を返す関数

    ラベルの案内は, ラベルの表に見えるとき (名前に label を含むか, 見出し
    にファイルの列とラベルの列がある) だけ足す (関係の無い表に出すと,
    読む人が迷うため)

    Parameters
    ----------
    tables: list[Path]
        表のファイル

    Returns
    ----------
    note: str
        通知の文
    """
    # 名前は 3 つまで並べる
    names = "、".join(table.name for table in tables[:3])
    more = " など" if len(tables) > 3 else ""
    note = f"表のファイル {len(tables)} 個 ({names}{more}) は使っていません。"
    if any(looks_like_labels(table) for table in tables[:20]):
        note += ("画像のラベルは、表のファイルではなく、クラスごとのフォルダ "
                 "(cat、dog など) に分けて付けてください。")

    return note


def looks_like_labels(table: Path) -> bool:
    """
    表がラベルの表に見えるかを返す関数

    Parameters
    ----------
    table: Path
        表のファイル

    Returns
    ----------
    labels: bool
        名前に label を含むか, csv か tsv の見出しにファイルの列とラベルの
        列があるか
    """
    # 名前, 次に見出しの列の名前
    if "label" in table.name.lower():
        return True
    if table.suffix.lower() not in LINE_TABLE_EXTENSIONS:
        return False
    lines = head_lines(table)
    if not lines:
        return False
    delimiter = "\t" if table.suffix.lower() == ".tsv" else ","
    header = next(csv.reader(io.StringIO(lines[0]), delimiter=delimiter), [])
    columns = {column.strip().lower() for column in header}
    labels = bool(columns & set(FILE_COLUMNS)) and bool(
        columns & set(LABEL_COLUMNS)
    )

    return labels


def count_text(count: int) -> str:
    """
    数を画面の言い方 (1 万で割り切れれば「10 万 」, それ以外は桁区切り)
    にする関数

    Parameters
    ----------
    count: int
        数

    Returns
    ----------
    text: str
        後ろに単位を続ける形 (末尾に空白を付ける)
    """
    # 万の単位
    if count % 10_000 == 0:
        text = f"{count // 10_000} 万"
    else:
        text = f"{count:,} "

    return text
