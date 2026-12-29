"""
後ろの方に初めて日本語が出るファイルの文字コードを, 正しく決めることのテスト
"""
from pathlib import Path

import pytest

from ml_eda import load_data
from ml_eda.loaders import SNIFF_BYTES, encoding_of

# UTF-8 で 3 バイト, cp932 で 2 バイトの字だけの文. 「表」と「ソ」は, cp932 の 2 バ
# イト目が \ と同じ
LATE = "表面①ソケット傷"
CODES = ("utf-8", "utf-8-sig", "cp932")

# 日本語が初めて出る位置. 64 KB より後ろと, 1 文字が 64 KB の境目にかかる所
LEADS = (SNIFF_BYTES + 5000, SNIFF_BYTES - 1)


def late_table(
    root: Path, name: str, column: str, code: str, lead: int
) -> None:
    """
    画像 2 枚と, 2 枚目の行の終わりの列にだけ日本語がある表を, フォルダに書く関数

    Parameters
    ----------
    root: Path
        書くフォルダ
    name: str
        表の名前
    column: str
        終わりの列の名前
    code: str
        表の文字コード
    lead: int
        日本語が初めて出る位置 (先頭の印を除くバイト数)

    Returns
    ----------
    None
    """
    image = pytest.importorskip("PIL.Image")
    root.mkdir()
    for index in range(2):
        image.new("L", (4, 4), index * 90).save(root / f"{index}.png")

    # 1 枚目の値を, 英数字だけで長くする
    head, tail = f"file_name,{column}\r\n0.png,", "\r\n1.png,"
    fill = "x" * (lead - len(head) - len(tail))
    (root / name).write_bytes(f"{head}{fill}{tail}{LATE}\r\n".encode(code))


@pytest.mark.parametrize("lead", LEADS)
@pytest.mark.parametrize("code", CODES)
def test_late_letters_in_lines(tmp_path: Path, code: str, lead: int) -> None:
    """
    1 行に 1 つの文を書いたファイルの, 後ろの日本語が化けない
    """
    path = tmp_path / "lines.txt"
    plain = "\n".join(["an old note"] * (lead // 12)) + "\n"
    path.write_bytes(
        f"{'x' * (lead - len(plain))}{plain}{LATE}\n{LATE}\n".encode(code)
    )
    assert load_data(path).frame["text"].tolist()[-2:] == [LATE, LATE]


@pytest.mark.parametrize("lead", LEADS)
@pytest.mark.parametrize("code", CODES)
def test_late_letters_in_tables(tmp_path: Path, code: str, lead: int) -> None:
    """
    画像のフォルダに置いた正解の表とラベルの表の, 後ろの日本語を読める
    """
    for name, column in (("metadata.csv", "note"), ("labels.csv", "label")):
        root = tmp_path / column
        late_table(root, name, column, code, lead)
        assert load_data(root).frame[column].tolist()[1] == LATE


@pytest.mark.parametrize("code", CODES)
def test_letter_cut_at_the_end(tmp_path: Path, code: str) -> None:
    """
    文字コードを決めるために読む 64 KB の終わりで, 1 文字が途中で切れても, 正し
    く決まる
    """
    # 字の幅が 2 バイトでも 3 バイトでも, どれかの長さで切れる
    cut = 0
    for space in range(3):
        lines = [LATE + "x" * space, *[LATE] * 5000]
        raw = "\n".join(lines).encode(code)
        try:
            raw[:SNIFF_BYTES].decode(code)
        except UnicodeDecodeError:
            cut += 1
        path = tmp_path / f"{space}.txt"
        path.write_bytes(raw)
        assert load_data(path).frame["text"].tolist() == lines
    assert cut > 0


@pytest.mark.parametrize("lead", (0, SNIFF_BYTES - 5000, SNIFF_BYTES + 5000))
@pytest.mark.parametrize("after", (1, 1000, 4000))
def test_broken_letter_does_not_change_the_rest(
    tmp_path: Path, lead: int, after: int
) -> None:
    """
    壊れた字が 1 つある UTF-8 のファイルでは, その字がどこにあっても残りの文がそ
    のまま読め, 表は化けた値を入れずに理由を伝える
    """
    plain = f"{'x' * 99}\n" * (lead // 100)
    lines = f"{LATE}\n" * after
    broken = lines.encode("utf-8") + b"\xff ok\n" + lines.encode("utf-8")
    path = tmp_path / "lines.txt"
    path.write_bytes(plain.encode("utf-8") + broken)
    texts = load_data(path).frame["text"].tolist()
    assert texts.count(LATE) == after * 2

    late_table(tmp_path / "told", "metadata.csv", "note", "utf-8", lead + 50)
    table = tmp_path / "told" / "metadata.csv"
    table.write_bytes(table.read_bytes() + broken)
    with pytest.raises(ValueError, match="を読めません"):
        load_data(tmp_path / "told")


@pytest.mark.parametrize("text", ("ｿｹｯﾄ ﾃﾞｰﾀ ﾐｶﾝ", "傷", "傷\n", "滲み・翳り・龜裂"))
def test_windows_letters_are_not_taken_as_utf8(text: str) -> None:
    """
    半角カナ, 短い文, 難しい漢字の cp932 を, 壊れた UTF-8 と取り違えない
    """
    for plain in ("", "x" * SNIFF_BYTES):
        assert encoding_of(f"{plain}{text}".encode("cp932")) == "cp932"
        assert encoding_of(f"{plain}{text}".encode("utf-8")) == "utf-8-sig"


def test_plain_letters_are_utf8() -> None:
    """
    英数字だけのファイルと空のファイルは, UTF-8 として読む
    """
    for raw in (b"", b"x" * (SNIFF_BYTES + 1)):
        assert encoding_of(raw) == "utf-8-sig"
