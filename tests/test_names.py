import ast
import inspect
import re
from pathlib import Path

from ml_eda import (
    ENTRY_KIND_NAMES, ITEM_STEPS, KIND_NAMES, KINDS, STEP_NAMES, STEPS,
    TYPE_NAMES
)
from ml_eda.groups import CATEGORY_KIND, NUMBER_KIND
from ml_eda.names import quoted_step
from ml_eda.profile import infer_type

# このライブラリのコードの場所
SOURCE = Path(__file__).parents[1] / "src" / "ml_eda"
# 設計の文書の場所
DESIGN = Path(__file__).parents[1] / "docs" / "DESIGN.md"


def test_every_step_has_a_name() -> None:
    """
    表の手順と 1 件ごとの前処理の全てのキーに名前があるかを確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    keys = set(STEPS) | set(ITEM_STEPS)

    assert keys - set(STEP_NAMES) == set()
    assert set(STEP_NAMES) - keys == set()
    assert all(STEP_NAMES.values())


def test_every_kind_has_a_name() -> None:
    """
    データの種類の全てに名前があるかを確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    assert set(KINDS) <= set(KIND_NAMES)
    assert all(KIND_NAMES.values())


def test_every_entry_kind_has_a_name() -> None:
    """
    書き出しが書く項目の種類と, 設計に挙げた項目の種類の全てに名前があるかを
    確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    text = (SOURCE / "items.py").read_text(encoding="utf-8")
    written = set(re.findall(r'"kind": "(\w+)", "role"', text))
    written |= {NUMBER_KIND, CATEGORY_KIND}
    row = next(
        line for line in DESIGN.read_text(encoding="utf-8").splitlines()
        if line.startswith("| `kind` | 項目の種類.")
    )
    designed = set(re.findall(r"`(\w+)`", row)) - {"kind"}

    assert {"image", "mask", "point_cloud", "capture"} <= written
    assert written <= designed
    assert designed == set(ENTRY_KIND_NAMES)
    assert ENTRY_KIND_NAMES["capture"] == KIND_NAMES["capture"]
    assert all(ENTRY_KIND_NAMES.values())


def test_every_type_has_a_name() -> None:
    """
    列の型の判定が返す全ての型に名前があるかを確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    tree = ast.parse(inspect.getsource(infer_type))
    types = {
        node.value.value for node in ast.walk(tree)
        if isinstance(node, (ast.Return, ast.Assign))
        and isinstance(node.value, ast.Constant)
        and isinstance(node.value.value, str)
    }

    assert "numeric" in types
    assert types == set(TYPE_NAMES)
    assert all(TYPE_NAMES.values())


def test_quoted_step() -> None:
    """
    手順の名前をかぎ括弧で囲むかを確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    assert quoted_step("one_hot") == "「ワンホットエンコード」"


def test_no_step_name_copied_into_messages() -> None:
    """
    このライブラリの文に手順の名前を「」で書き写していないかを確かめる関数

    名前は names.py の表から読む (quoted_step). 書き写すと, 表を直したときに
    文だけが古い名前のまま残るため

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    copied = []
    for path in sorted(SOURCE.glob("*.py")):
        if path.name == "names.py":
            continue
        text = path.read_text(encoding="utf-8")
        for name in STEP_NAMES.values():
            if re.search(f"「{re.escape(name)}」", text):
                copied.append(f"{path.name}: {name}")

    assert copied == []
