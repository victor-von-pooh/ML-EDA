import errno
import os
import shutil
import stat
import tempfile
from pathlib import Path
from typing import Any, BinaryIO, Optional

# リンクをたどらない目印
NOFOLLOW = getattr(os, "O_NOFOLLOW", 0)

# 開いた親の下のディレクトリを開くときの目印 (リンクはたどらない)
DIRECTORY_FLAGS = os.O_RDONLY | getattr(os, "O_DIRECTORY", 0) | NOFOLLOW

# 開いた親の下のファイルを読むときの目印 (リンクはたどらず, 待たない)
FILE_READ_FLAGS = os.O_RDONLY | NOFOLLOW | getattr(os, "O_NONBLOCK", 0)

# 開いた親の下に写すファイルの目印 (リンクはたどらず, 既にあればエラー)
FILE_FLAGS = os.O_WRONLY | os.O_CREAT | os.O_EXCL | NOFOLLOW

# 開いた親に書くときの, 中身を書く手元の一時の場所の名前の頭
HOLDER_PREFIX = "ml_eda-writing-"


def entry_name(final: Path) -> str:
    """
    開いた親の中に書く名前を返す関数

    Parameters
    ----------
    final: Path
        書き出す場所 (最後だけを使う)

    Returns
    ----------
    name: str
        親の中の名前

    Raises
    ----------
    ValueError
        名前が空か, . か .. の場合
    """
    # 親の中の 1 つの名前
    name = final.name
    if name in ("", ".", ".."):
        raise ValueError(
            f"{final} の最後の部分は開いた親の中の名前にできません。"
        )

    return name


def entry_state(parent: int, name: str) -> Optional[str]:
    """
    開いた親の中の名前の様子を, リンクをたどらずに返す関数

    Parameters
    ----------
    parent: int
        親のディレクトリの記述子
    name: str
        親の中の名前

    Returns
    ----------
    state: Optional[str]
        無ければ None, dataset.yaml を持つディレクトリなら dataset,
        ほかは other
    """
    # リンクは中を見ずに other
    try:
        mode = os.stat(name, dir_fd=parent, follow_symlinks=False).st_mode
    except FileNotFoundError:
        state = None
        return state
    if not stat.S_ISDIR(mode):
        state = "other"
        return state

    # リンクをたどらない, 中の説明の確認
    fd = os.open(name, DIRECTORY_FLAGS, dir_fd=parent)
    try:
        mode = os.stat(
            "dataset.yaml", dir_fd=fd, follow_symlinks=False
        ).st_mode
        state = "dataset" if stat.S_ISREG(mode) else "other"
    except FileNotFoundError:
        state = "other"
    finally:
        os.close(fd)

    return state


def remove_entry(parent: int, name: str) -> None:
    """
    開いた親の中の名前を, リンクをたどらずに消す関数

    ディレクトリは中から消し, リンクはそれ自体だけを消す

    Parameters
    ----------
    parent: int
        親のディレクトリの記述子
    name: str
        親の中の名前 (無ければ何もしない)

    Returns
    ----------
    None
    """
    # ディレクトリでないものは, それ自体の消去
    try:
        mode = os.stat(name, dir_fd=parent, follow_symlinks=False).st_mode
    except FileNotFoundError:
        return
    if not stat.S_ISDIR(mode):
        os.unlink(name, dir_fd=parent)
        return

    # 中を 1 つずつ消した後の, ディレクトリの消去
    fd = os.open(name, DIRECTORY_FLAGS, dir_fd=parent)
    try:
        for child in os.listdir(fd):
            remove_entry(fd, child)
    finally:
        os.close(fd)
    os.rmdir(name, dir_fd=parent)


def copy_entry(source: Path, parent: int, name: str) -> None:
    """
    手元のディレクトリを, 開いた親の中に新しく写す関数

    写す先はリンクをたどらずに作る (既にあればエラー)

    Parameters
    ----------
    source: Path
        写すディレクトリ
    parent: int
        写す先の親の記述子
    name: str
        写す先の親の中の名前

    Returns
    ----------
    None

    Raises
    ----------
    OSError
        写す先が既にあるか, 普通のファイルでもディレクトリでもないものが
        ある場合
    """
    # 写す先の作成と記述子
    os.mkdir(name, dir_fd=parent)
    fd = os.open(name, DIRECTORY_FLAGS, dir_fd=parent)

    # ディレクトリは奥へ, ファイルは開いた先へ新しく書く
    try:
        with os.scandir(source) as entries:
            for entry in entries:
                if entry.is_dir(follow_symlinks=False):
                    copy_entry(Path(entry.path), fd, entry.name)
                elif entry.is_file(follow_symlinks=False):
                    with open(entry.path, "rb") as reader:
                        out = os.open(
                            entry.name, FILE_FLAGS, 0o666, dir_fd=fd
                        )
                        with os.fdopen(out, "wb") as writer:
                            shutil.copyfileobj(reader, writer)
                else:
                    raise OSError(
                        f"{entry.path} は普通のファイルでもディレクトリでも"
                        "ないのでコピーしません。"
                    )
    finally:
        os.close(fd)


def make_holder(name: str) -> Path:
    """
    開いた親に書く中身を置く, 手元の一時の場所を作る関数

    自分だけが読み書きできる一時のディレクトリの下に作る (中のディレクトリは
    普通の権限)

    Parameters
    ----------
    name: str
        書き出す場所の名前

    Returns
    ----------
    target: Path
        中身を書くディレクトリ
    """
    # tempfile の一時のディレクトリ
    holder = Path(tempfile.mkdtemp(prefix=HOLDER_PREFIX))
    target = holder / name
    try:
        target.mkdir()
    except BaseException:
        shutil.rmtree(holder, ignore_errors=True)
        raise

    return target


def drop_holder(target: Path) -> None:
    """
    手元の一時の場所を, 中身ごと消す関数

    Parameters
    ----------
    target: Path
        make_holder のディレクトリ

    Returns
    ----------
    None
    """
    # 一時のディレクトリごとの消去
    shutil.rmtree(target.parent, ignore_errors=True)


def clear_leftover(parent: int, leftover: str, final: Path) -> None:
    """
    前の失敗で残った一時の名前を, 目印があるときだけ消す関数

    目印は dataset.yaml (説明を書いてから親の中に移すので, 残ったものは
    説明を持つ). 目印の無いものは使う側のものかもしれないので,
    消さずに断る

    Parameters
    ----------
    parent: int
        親のディレクトリの記述子
    leftover: str
        親の中の一時の名前
    final: Path
        書き出す場所 (文に使う)

    Returns
    ----------
    None

    Raises
    ----------
    FileExistsError
        一時の名前に目印の無いものがある場合
    """
    # 目印のあるディレクトリだけの消去
    state = entry_state(parent, leftover)
    if state == "other":
        raise FileExistsError(
            f"{final} の隣の {leftover} はこの書き出しの残りではないので"
            "消しません。確認してからもう一度書き出してください。"
        )
    if state == "dataset":
        remove_entry(parent, leftover)


def replace_entry(
    parent: int, writing: str, name: str, final: Path
) -> None:
    """
    親の中の一時ディレクトリを, 前のデータセットと入れ替える関数

    前のものは退避の名前に移し, 確かめてから消す (替えられても, データ
    セットでないものを消さないため)

    Parameters
    ----------
    parent: int
        親のディレクトリの記述子
    writing: str
        親の中の一時ディレクトリの名前
    name: str
        親の中の名前
    final: Path
        書き出す場所 (文に使う)

    Returns
    ----------
    None

    Raises
    ----------
    FileExistsError
        前のものがデータセットでない場合
    """
    # 前のものの退避
    aside = f".{name}.old"
    clear_leftover(parent, aside, final)
    try:
        os.rename(name, aside, src_dir_fd=parent, dst_dir_fd=parent)
        moved = True
    except FileNotFoundError:
        moved = False

    # 退避したものの確認 (データセットでなければ戻して断る)
    if moved and entry_state(parent, aside) != "dataset":
        if entry_state(parent, name) is None:
            os.rename(aside, name, src_dir_fd=parent, dst_dir_fd=parent)
        raise FileExistsError(
            f"{final} はデータセットではないので置き換えません。"
        )

    # 新しいものを置いてから, 退避した前のものの消去
    os.rename(writing, name, src_dir_fd=parent, dst_dir_fd=parent)
    if moved:
        remove_entry(parent, aside)


def move_into(target: Path, parent: int, name: str, final: Path) -> None:
    """
    手元に書いた中身を, 開いた親の中の名前に入れ替える関数

    一時ディレクトリに移してから入れ替える. どれも親に対する相対の操作で,
    リンクをたどらない

    Parameters
    ----------
    target: Path
        中身を書き終えたディレクトリ (make_holder)
    parent: int
        書き出す場所の親の記述子
    name: str
        親の中の名前
    final: Path
        書き出す場所 (文に使う)

    Returns
    ----------
    None

    Raises
    ----------
    FileExistsError
        書き出す場所がデータセットでないか, 一時の名前に目印の無いもの
        がある場合
    """
    # 前の失敗の残り (目印のあるものだけ) を消してから移す
    writing = f".{name}.writing"
    placed = False
    try:
        clear_leftover(parent, writing, final)
        placed = True
        try:
            os.rename(target, writing, dst_dir_fd=parent)
        except OSError as error:
            if error.errno != errno.EXDEV:
                raise
            copy_entry(target, parent, writing)

        # 前のデータセットとの入れ替え
        replace_entry(parent, writing, name, final)
    except BaseException:
        # 自分で置いた一時ディレクトリだけの片付け
        if placed:
            try:
                remove_entry(parent, writing)
            except OSError:
                pass
        raise
    finally:
        drop_holder(target)


def open_under(parent: int, name: str, place: Any) -> BinaryIO:
    """
    データセットの中のファイルを, リンクをたどらずに開く関数

    一段ずつ O_NOFOLLOW で開き, 最後も普通のファイルかを確かめる

    Parameters
    ----------
    parent: int
        データセットの親の記述子
    name: str
        親の中のデータセットの名前
    place: Any
        説明に書かれた場所 (データセットから)

    Returns
    ----------
    file: BinaryIO
        開いたファイル (閉じるのは呼ぶ側)

    Raises
    ----------
    ValueError
        場所が文字でないか外を指すか, 途中か場所がリンクか普通のファイル
        でない場合
    FileNotFoundError
        ファイルが無い場合
    """
    # 書かれた場所の文字の上での確認 (外と空はエラー)
    text = place if isinstance(place, str) else ""
    normal = os.path.normpath(text) if text else ""
    parts = [part for part in normal.split(os.sep) if part not in ("", ".")]
    if not parts or os.path.isabs(text) or ".." in parts:
        raise ValueError(f"データセットの外か空の場所です: {place}")

    # 一段ずつの, リンクをたどらない開き
    fds: list[int] = []
    try:
        names = [name, *parts]
        for index, part in enumerate(names):
            last = index == len(parts)
            flags = FILE_READ_FLAGS if last else DIRECTORY_FLAGS
            where = fds[-1] if fds else parent
            try:
                fds.append(os.open(part, flags, dir_fd=where))
            except FileNotFoundError as error:
                raise FileNotFoundError(
                    f"データセットに {text} がありません。"
                ) from error
            except OSError as error:
                raise ValueError(
                    refused_reason(where, part, names[:index], last)
                ) from error
        if not stat.S_ISREG(os.fstat(fds[-1]).st_mode):
            raise ValueError(
                f"データセットの {text} は普通のファイルではありません。"
            )
        file = os.fdopen(fds[-1], "rb")
        fds.pop()
    finally:
        for fd in fds:
            os.close(fd)

    return file


def refused_reason(
    where: int, part: str, before: list[str], last: bool
) -> str:
    """
    開いた親の中で開けなかった場所の理由の文を返す関数

    Parameters
    ----------
    where: int
        開けなかった場所の親の記述子
    part: str
        開けなかった場所の名前
    before: list[str]
        その場所より前の名前 (データセット自体なら空)
    last: bool
        読むファイルそのものか

    Returns
    ----------
    reason: str
        何がリンクか, ディレクトリでないかの文
    """
    # 場所の呼び方
    if not before and not last:
        what = f"データセットのディレクトリ {part}"
    elif last:
        what = f"データセットのファイル {'/'.join([*before[1:], part])}"
    else:
        what = (
            f"データセットの途中のディレクトリ "
            f"{'/'.join([*before[1:], part])}"
        )

    # リンクか, それ以外かの見分け
    try:
        mode = os.stat(part, dir_fd=where, follow_symlinks=False).st_mode
        linked = stat.S_ISLNK(mode)
    except OSError:
        linked = False
    reason = (
        f"{what} がシンボリックリンクなので読みません。" if linked
        else f"{what} を開けないので読みません (ディレクトリでないもの"
        "などです)。"
    )

    return reason


def open_previous(final: Path, parent: Optional[int] = None) -> int:
    """
    前のデータセットのディレクトリを, リンクをたどらずに開く関数

    Parameters
    ----------
    final: Path
        書き出す場所
    parent: Optional[int] = None
        開いた親の記述子 (渡すと final の最後を親の中の名前とする)

    Returns
    ----------
    fd: int
        ディレクトリの記述子 (閉じるのは呼ぶ側)

    Raises
    ----------
    OSError
        無い場合と, リンクかディレクトリでない場合
    """
    # 親の中の名前か, 書き出す場所そのもの
    if parent is not None:
        fd = os.open(entry_name(final), DIRECTORY_FLAGS, dir_fd=parent)
    else:
        fd = os.open(final, DIRECTORY_FLAGS)

    return fd


def same_tree(
    source: Path, fd: int, skip: frozenset[str] = frozenset()
) -> bool:
    """
    手元と開いたディレクトリの中身が, バイトまで同じかを返す関数

    開いた側はリンクをたどらずに読み, リンクや, 普通のファイルでもディレク
    トリでもないものがあれば違うとする

    Parameters
    ----------
    source: Path
        手元のディレクトリ
    fd: int
        比べるディレクトリの記述子
    skip: frozenset[str] = frozenset()
        この階層で比べない名前

    Returns
    ----------
    same: bool
        名前の組, 形, 中身が全て同じか
    """
    # 名前の組の比べ
    with os.scandir(source) as entries:
        mine = {entry.name: entry for entry in entries
                if entry.name not in skip}
    theirs = {name for name in os.listdir(fd) if name not in skip}
    if set(mine) != theirs:
        return False

    # ディレクトリは奥へ, ファイルは大きさと中身を比べる
    for name, entry in mine.items():
        if entry.is_dir(follow_symlinks=False):
            try:
                child = os.open(name, DIRECTORY_FLAGS, dir_fd=fd)
            except OSError:
                return False
            try:
                if not same_tree(Path(entry.path), child):
                    return False
            finally:
                os.close(child)
        elif entry.is_file(follow_symlinks=False):
            if not same_file(Path(entry.path), fd, name):
                return False
        else:
            return False

    return True


def same_file(source: Path, fd: int, name: str) -> bool:
    """
    手元と開いたディレクトリの中のファイルの中身が同じかを返す関数

    Parameters
    ----------
    source: Path
        手元のファイル
    fd: int
        比べるファイルのあるディレクトリの記述子
    name: str
        比べるファイルの名前

    Returns
    ----------
    same: bool
        相手が普通のファイルで, 中身まで同じか
    """
    # リンクをたどらない開きと, 普通のファイルかの確認
    try:
        other = os.open(name, FILE_READ_FLAGS, dir_fd=fd)
    except OSError:
        return False
    with os.fdopen(other, "rb") as theirs:
        state = os.fstat(theirs.fileno())
        if (not stat.S_ISREG(state.st_mode)
                or state.st_size != source.stat().st_size):
            return False
        with open(source, "rb") as mine:
            while True:
                block = mine.read(1 << 20)
                if block != theirs.read(len(block) or 1):
                    return False
                if not block:
                    return True


def read_file(fd: int, name: str, limit: Optional[int] = None) -> bytes:
    """
    開いたディレクトリの中の普通のファイルを, リンクをたどらずに読む関数

    Parameters
    ----------
    fd: int
        ファイルのあるディレクトリの記述子
    name: str
        ファイルの名前
    limit: Optional[int] = None
        読む大きさの上限 (バイト. None なら無し)

    Returns
    ----------
    data: bytes
        ファイルの中身

    Raises
    ----------
    OSError
        無いか開けないか, 普通のファイルでないか, 上限より大きい場合
    """
    # リンクをたどらない開きと, 普通のファイルかの確認
    with os.fdopen(os.open(name, FILE_READ_FLAGS, dir_fd=fd), "rb") as file:
        state = os.fstat(file.fileno())
        if not stat.S_ISREG(state.st_mode):
            raise OSError(f"{name} は普通のファイルではありません。")
        if limit is not None and state.st_size > limit:
            raise OSError(f"{name} は大きすぎるので読みません。")
        data = file.read() if limit is None else file.read(limit + 1)
        if limit is not None and len(data) > limit:
            raise OSError(f"{name} は大きすぎるので読みません。")

    return data
