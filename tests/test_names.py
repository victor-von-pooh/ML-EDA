import ast
import inspect
import re
from pathlib import Path

from ml_eda import (
    DATASET_FORM_NAMES, END_NAMES, ENTRY_KIND_NAMES, GUARD_NAMES, ITEM_STEPS,
    KIND_NAMES, KINDS, LOADER_NAMES, LOADERS, ORIGIN_NAMES, STEP_NAMES, STEPS,
    TYPE_NAMES
)
from ml_eda.groups import CATEGORY_KIND, NUMBER_KIND
from ml_eda.items import ORIGIN_TYPES
from ml_eda.itemprep import describe_item_steps
from ml_eda.loaders import describe_loaders
from ml_eda.names import (
    ANOMALY_ROW_NAMES, OPTION_NAMES, PARAM_NAMES, SPLIT_METHOD_NAMES,
    STEP_PARAM_NAMES, UNLABELED_NAMES, param_name, quoted_step
)
from ml_eda.recipe import SPLIT_METHODS, UNLABELED_MODES, describe_steps
from ml_eda.profile import infer_type
from ml_eda.targetprep import TARGET_STEPS

# このライブラリのコードの場所
SOURCE = Path(__file__).parents[1] / "src" / "ml_eda"
# 設計の文書の場所
DESIGN = Path(__file__).parents[1] / "docs" / "DESIGN.md"


def test_every_step_has_a_name() -> None:
    """
    表の手順, 1 件ごとの前処理, 正解の手順の全てのキーに名前があるかを
    確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    keys = set(STEPS) | set(ITEM_STEPS) | set(TARGET_STEPS)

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
    # ML-Inference の出力の形の名前と同じにする. 文献で普通に使う言い方
    assert ENTRY_KIND_NAMES["boxes"] == "バウンディングボックス"
    # ML-Inference の出力の形 segments と同じ呼び方にする
    assert ENTRY_KIND_NAMES["segments"] == "時間の区間"
    # ML-Inference の出力の形 audio と同じ呼び方にする
    assert ENTRY_KIND_NAMES["audio"] == "音声"
    assert all(ENTRY_KIND_NAMES.values())


def test_every_loader_has_a_name() -> None:
    """
    登録した読み込みの全てに名前があるかを確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    assert set(LOADER_NAMES) == set(LOADERS)
    assert all(LOADER_NAMES.values())


def test_every_origin_has_a_name() -> None:
    """
    データセットに書ける正解の出どころの全てと, 学習のプロジェクトだけが
    使う出どころに名前があるかを確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    extra = {"environment", "self", "none"}

    assert set(ORIGIN_NAMES) == set(ORIGIN_TYPES) | extra
    assert all(ORIGIN_NAMES.values())


def test_every_end_and_guard_has_a_name() -> None:
    """
    記録した軌跡の終わり方と安全上の制約の結果 (設計に挙げた値) の全てに
    名前があるかを確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    lines = DESIGN.read_text(encoding="utf-8").splitlines()
    ends = next(line for line in lines if line.startswith("| `ends` |"))
    guard = next(
        line for line in lines if line.startswith("| `guard`, `guard_reasons`")
    )
    designed_ends = set(re.findall(r"`(\w+)`", ends)) - {"ends"}
    designed_guard = set(re.findall(r"`(\w+)`", guard.split("|")[4]))

    assert designed_ends | {"max_steps"} == set(END_NAMES)
    assert designed_guard | {"missing"} == set(GUARD_NAMES)
    assert all(END_NAMES.values())
    assert all(GUARD_NAMES.values())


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


def test_every_param_has_a_name() -> None:
    """
    表の手順, 1 件ごとの前処理, 正解の手順の全ての引数に名前があるかを
    確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    params = {
        name for step in describe_steps() + describe_item_steps()
        for name in step["params"]
    } | {name for step in TARGET_STEPS.values() for name in step.params}

    assert params - set(PARAM_NAMES) == set()
    assert set(PARAM_NAMES) - params == set()
    assert set(STEP_PARAM_NAMES) <= set(STEPS)
    assert param_name("value", "impute") == "定数の値"
    assert param_name("value", "filter_rows") == "比べる値"
    assert param_name("other") == "other"


def test_every_option_has_a_name() -> None:
    """
    全ての読み込みの設定に名前があるかを確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    options = {
        name for loader in describe_loaders()
        for name in loader.get("options", {})
    }

    assert options - set(OPTION_NAMES) == set()
    assert set(OPTION_NAMES) - options == set()


def test_split_names() -> None:
    """
    分割のしかた, 正解の欠けた行の扱い, 異常の検知の行の分け方の全てに
    名前があるかを確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    assert list(SPLIT_METHOD_NAMES) == list(SPLIT_METHODS)
    assert list(UNLABELED_NAMES) == list(UNLABELED_MODES)
    assert list(ANOMALY_ROW_NAMES) == [
        "normal", "presumed", "anomaly", "unlabeled"
    ]


def test_dataset_form_names() -> None:
    """
    データセットの形 (表, ファイルの組, クラスタリングの表) の全てに名前が
    あるかを確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    assert list(DATASET_FORM_NAMES) == ["table", "items", "group"]
    assert all(DATASET_FORM_NAMES.values())


def test_revision_is_named_in_japanese() -> None:
    """
    既製のモデルを使う手順で, revision の名前と説明が他の段階の画面と
    同じ「リビジョン」になっているかを確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    steps = {step["op"]: step for step in describe_item_steps()}

    assert param_name("revision") == "モデルのリビジョン"
    for op in ("pretrained_tokenizer", "pretrained_feature_extractor"):
        explain = steps[op]["params"]["revision"]
        assert explain.startswith("リビジョン (")
        assert "revision" not in explain
