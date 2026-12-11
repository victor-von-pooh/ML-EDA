"""
データの場所を, 読む前に確認する関数

読み込みは表の全ての行や全ての画像を読むので, 大きなデータでは何分も
かかる. 読む前に, 読めるか, 読めないなら何が悪くてどうすればよいか,
読めても黙って使わないファイルが無いか, どれだけの大きさかを, 拡張子と
ファイルの数と先頭の数行だけから決める
"""
import itertools
from pathlib import Path
from typing import Optional, Union

from ml_eda.loaders import detect
from ml_eda.media import IMAGE_EXTENSIONS, MAX_FILES

# 圧縮ファイルの拡張子 (中は読まない)
ARCHIVE_EXTENSIONS = (".zip", ".tar", ".gz", ".tgz", ".bz2", ".xz", ".7z",
                      ".rar")

# 読めない文書の拡張子
DOCUMENT_EXTENSIONS = (".pdf", ".doc", ".docx", ".ppt", ".pptx", ".rtf",
                       ".odt", ".pages", ".key", ".html", ".htm", ".md")

# 論文の一覧の書き出しの拡張子 (文献の管理のアプリが書くもの)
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

# 読める形の案内 (読めない理由が分からないときに出す)
READABLE_FORMS = (
    "表 (csv、tsv、xlsx、json、parquet)、画像のフォルダ (png、jpg など)、"
    "1 行に 1 つずつ文を書いた txt、音声 (wav など)、点群 (ply など) の"
    "どれかの形にして、選び直してください。"
)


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
        確からしい読み込みの名前. 読めなければ None)

    Raises
    ----------
    FileNotFoundError
        場所が無い場合
    """
    # 大きさ, 読み込みの候補, 読めない理由, 使わないものの順
    target = Path(path).expanduser()
    if not target.exists():
        raise FileNotFoundError(f"{target} がありません。")
    files = list_place(target)
    truncated = len(files) > SCAN_FILES
    files = files[:SCAN_FILES]
    size = sum(file_size(file) for file in files)
    candidates = detect(target)
    loader = candidates[0]["loader"] if candidates else None
    reason = None
    if loader is None:
        reason = unreadable_reason(target)
    elif target.is_file() and target.suffix.lower() in LINE_TABLE_EXTENSIONS:
        reason = empty_table_reason(target)
    notes = [] if reason else unused_notes(target, files, loader, truncated)
    result = {
        "readable": reason is None, "reason": reason, "notes": notes,
        "bytes": size, "files": len(files), "truncated": truncated,
        "loader": loader if reason is None else None,
    }

    return result


def list_place(target: Path) -> list[Path]:
    """
    場所の中のファイルを, 調べる上限より 1 つ多いところまで並べる関数

    Parameters
    ----------
    target: Path
        ファイルかディレクトリ

    Returns
    ----------
    files: list[Path]
        ファイル (隠しファイルを除く)
    """
    # ファイル 1 つはそのもの. ディレクトリは下の全て (上限まで)
    if target.is_file():
        files = [target]
        return files
    found = (
        item for item in target.rglob("*")
        if not any(part.startswith(".")
                   for part in item.relative_to(target).parts)
        and item.is_file()
    )
    files = list(itertools.islice(found, SCAN_FILES + 1))

    return files


def file_size(file: Path) -> int:
    """
    ファイルの大きさを返す関数 (調べられなければ 0)

    Parameters
    ----------
    file: Path
        ファイル

    Returns
    ----------
    size: int
        バイトの数
    """
    # 消えたファイルや権限の無いファイルは数えない
    try:
        size = file.stat().st_size
    except OSError:
        size = 0

    return size


def unreadable_reason(target: Path) -> str:
    """
    読める読み込みが無い場所について, 何が起きたかとどうすればよいかの
    2 文を返す関数

    Parameters
    ----------
    target: Path
        ファイルかディレクトリ

    Returns
    ----------
    reason: str
        読めない理由と直し方
    """
    # ファイルは拡張子から, ディレクトリは中のファイルの拡張子から
    name = target.name
    if target.is_file():
        reason = file_reason(name, target.suffix.lower())
        return reason
    files = list_place(target)[:SCAN_FILES]
    if not files:
        reason = (f"{name} は空のフォルダです。データのファイルを入れてから"
                  "選んでください。")
        return reason
    suffixes = [file.suffix.lower() for file in files]
    images = [file for file in files
              if file.suffix.lower() in IMAGE_EXTENSIONS]
    if images and all(len(file.relative_to(target).parts) > 2
                      for file in images):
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


def empty_table_reason(target: Path) -> Optional[str]:
    """
    区切りの表に, 見出しの後のデータの行が無いときの理由を返す関数

    Parameters
    ----------
    target: Path
        csv か tsv のファイル

    Returns
    ----------
    reason: Optional[str]
        データが 0 行なら理由と直し方, 1 行以上あるか読めなければ None
    """
    # 空でない行が 1 行以下なら, 見出しだけかまったく空
    try:
        with target.open("rb") as handle:
            lines = [line for line in itertools.islice(handle, 3)
                     if line.strip()]
    except OSError:
        return None
    if len(lines) >= 2:
        return None
    if not lines:
        reason = (f"{target.name} は空のファイルです。データを書いてから"
                  "選んでください。")
        return reason
    reason = (f"{target.name} のデータは 0 行です (見出しの行しかありません)。"
              "データの行を足してから選んでください。")

    return reason


def unused_notes(
    target: Path, files: list[Path], loader: str, truncated: bool
) -> list[str]:
    """
    読めても黙って使わないものについての通知の文を返す関数

    Parameters
    ----------
    target: Path
        ファイルかディレクトリ
    files: list[Path]
        中のファイル (調べた分)
    loader: str
        読み込みの名前
    truncated: bool
        ファイルが多く, 数え切らずに止めたか

    Returns
    ----------
    notes: list[str]
        通知の文の並び (無ければ空)
    """
    # 画像のフォルダに置いた表 (ラベルのつもりのファイル) と, 読む数の上限
    notes: list[str] = []
    if loader != "image_folder" or not target.is_dir():
        return notes
    tables = [file for file in files
              if file.suffix.lower() in TABLE_EXTENSIONS]
    if tables:
        names = "、".join(file.name for file in tables[:3])
        more = " など" if len(tables) > 3 else ""
        notes.append(
            f"表のファイル {len(tables)} 個 ({names}{more}) は使っていません。"
            "画像のラベルは、表のファイルではなく、クラスごとのフォルダ (cat、"
            "dog など) に分けて付けてください。"
        )
    images = sum(1 for file in files
                 if file.suffix.lower() in IMAGE_EXTENSIONS)
    if images > MAX_FILES:
        notes.append(
            "画像が 10 万枚を超えるので、名前の順で先頭の 10 万枚だけを読み"
            "ます。残りも使うなら、使わない画像を消すか別のフォルダに移して、"
            "10 万枚以下にしてから選び直してください。"
        )

    return notes
