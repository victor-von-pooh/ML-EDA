import os
from pathlib import Path
from typing import Any

import pandas as pd
import pytest
import yaml

from ml_eda import export_dataset, export_group_rows, load_data

# 表のレシピ
RECIPE = {
    "target": "y", "task": "classification",
    "split": {"method": "random", "valid": 0.2, "seed": 0},
}


def small_table(tmp_path: Path, shift: int = 0) -> Any:
    """
    小さな表を読み込む関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    shift: int = 0
        x の値に足す数 (行の数と型は変えずに中身だけを変える)

    Returns
    ----------
    data: Any
        読み込んだデータ
    """
    # 20 行の 2 値の分類
    frame = pd.DataFrame({"x": range(shift, shift + 20), "y": [0, 1] * 10})
    frame.to_csv(tmp_path / "table.csv", index=False)
    data = load_data(tmp_path / "table.csv")

    return data


def test_same_rewrite_keeps_dataset_yaml(tmp_path: Path) -> None:
    # 中身が同じ書き出し直しでは, 作った時刻と dataset.yaml が前のまま
    data = small_table(tmp_path)
    first = export_dataset(data, RECIPE, tmp_path / "ds")
    before = (tmp_path / "ds" / "dataset.yaml").read_bytes()
    second = export_dataset(data, RECIPE, tmp_path / "ds", overwrite=True)

    assert second["created_at"] == first["created_at"]
    assert (tmp_path / "ds" / "dataset.yaml").read_bytes() == before


def test_changed_values_get_new_time(tmp_path: Path) -> None:
    # 行の数と型が同じでも, 値が違えば新しい時刻
    first = export_dataset(small_table(tmp_path), RECIPE, tmp_path / "ds")
    second = export_dataset(
        small_table(tmp_path, shift=100), RECIPE, tmp_path / "ds",
        overwrite=True
    )

    assert second["created_at"] != first["created_at"]
    written = yaml.safe_load(
        (tmp_path / "ds" / "dataset.yaml").read_text(encoding="utf-8")
    )
    assert written["created_at"] == second["created_at"]


def test_changed_recipe_gets_new_time(tmp_path: Path) -> None:
    # 分け方が違えば新しい時刻
    data = small_table(tmp_path)
    first = export_dataset(data, RECIPE, tmp_path / "ds")
    recipe = {**RECIPE, "split": {**RECIPE["split"], "seed": 1}}
    second = export_dataset(data, recipe, tmp_path / "ds", overwrite=True)

    assert second["created_at"] != first["created_at"]


def test_changed_name_gets_new_time(tmp_path: Path) -> None:
    # 説明の項目が違えば新しい時刻
    data = small_table(tmp_path)
    first = export_dataset(data, RECIPE, tmp_path / "ds")
    second = export_dataset(
        data, RECIPE, tmp_path / "ds", name="other", overwrite=True
    )

    assert second["created_at"] != first["created_at"]


def test_extra_file_gets_new_time(tmp_path: Path) -> None:
    # 前のデータセットに後から足したファイルがあれば同じとしない
    data = small_table(tmp_path)
    first = export_dataset(data, RECIPE, tmp_path / "ds")
    (tmp_path / "ds" / "memo.txt").write_text("x", encoding="utf-8")
    second = export_dataset(data, RECIPE, tmp_path / "ds", overwrite=True)

    assert second["created_at"] != first["created_at"]
    assert not (tmp_path / "ds" / "memo.txt").exists()


def test_same_rewrite_into_parent(tmp_path: Path) -> None:
    # 開いた親に対する書き出しでも前の時刻のまま
    data = small_table(tmp_path)
    place = tmp_path / "project"
    place.mkdir()
    fd = os.open(place, os.O_RDONLY | os.O_DIRECTORY)
    try:
        first = export_dataset(data, RECIPE, place / "ds", parent=fd)
        before = (place / "ds" / "dataset.yaml").read_bytes()
        second = export_dataset(
            data, RECIPE, place / "ds", overwrite=True, parent=fd
        )
    finally:
        os.close(fd)

    assert second["created_at"] == first["created_at"]
    assert (place / "ds" / "dataset.yaml").read_bytes() == before


def test_same_group_rows_keep_time(tmp_path: Path) -> None:
    # バージョン 2 の書き出しでも同じ
    data = small_table(tmp_path)
    first = export_group_rows(data, tmp_path / "ds", ["x"])
    before = (tmp_path / "ds" / "dataset.yaml").read_bytes()
    second = export_group_rows(data, tmp_path / "ds", ["x"], overwrite=True)

    assert second["created_at"] == first["created_at"]
    assert (tmp_path / "ds" / "dataset.yaml").read_bytes() == before


def test_resaved_source_keeps_time(tmp_path: Path) -> None:
    # 元のファイルを同じ中身で保存し直しても前の時刻のまま
    data = small_table(tmp_path)
    first = export_dataset(data, RECIPE, tmp_path / "ds")
    before = (tmp_path / "ds" / "dataset.yaml").read_bytes()
    os.utime(tmp_path / "table.csv", (1, 1))
    again = load_data(tmp_path / "table.csv")
    assert again.source["modified"] != data.source["modified"]
    second = export_dataset(again, RECIPE, tmp_path / "ds", overwrite=True)

    assert second["created_at"] == first["created_at"]
    assert second["source"]["modified"] == first["source"]["modified"]
    assert (tmp_path / "ds" / "dataset.yaml").read_bytes() == before


@pytest.mark.parametrize("broken", [
    b"memo: 2026-13-45\n", b"\xff\xfe", b"- a\n- b\n", b"name: ds\n",
    b"[" * 2000 + b"]" * 2000,
])
def test_broken_previous_info_still_writes(
    tmp_path: Path, broken: bytes
) -> None:
    # 前の dataset.yaml が壊れていても書き出しは止めず, 新しい時刻
    data = small_table(tmp_path)
    export_dataset(data, RECIPE, tmp_path / "ds")
    place = tmp_path / "ds" / "dataset.yaml"
    place.write_bytes(
        place.read_bytes() + broken if broken.startswith(b"memo")
        else broken
    )
    info = export_dataset(data, RECIPE, tmp_path / "ds", overwrite=True)

    assert yaml.safe_load(place.read_text(encoding="utf-8")) == info


def test_extra_directory_gets_new_time(tmp_path: Path) -> None:
    # 前のデータセットに余分なディレクトリがあれば同じとしない
    data = small_table(tmp_path)
    first = export_dataset(data, RECIPE, tmp_path / "ds")
    (tmp_path / "ds" / "more").mkdir()
    second = export_dataset(data, RECIPE, tmp_path / "ds", overwrite=True)

    assert second["created_at"] != first["created_at"]


def test_linked_file_gets_new_time(tmp_path: Path) -> None:
    # 前の側のファイルがリンクに替わっていれば, 中身が同じでも同じとしない
    data = small_table(tmp_path)
    first = export_dataset(data, RECIPE, tmp_path / "ds")
    recipe = tmp_path / "ds" / "recipe.yaml"
    (tmp_path / "copy.yaml").write_bytes(recipe.read_bytes())
    recipe.unlink()
    recipe.symlink_to(tmp_path / "copy.yaml")
    second = export_dataset(data, RECIPE, tmp_path / "ds", overwrite=True)

    assert second["created_at"] != first["created_at"]


def test_changed_into_parent_gets_new_time(tmp_path: Path) -> None:
    # 開いた親に対する書き出しでも, 値が違えば新しい時刻
    place = tmp_path / "project"
    place.mkdir()
    fd = os.open(place, os.O_RDONLY | os.O_DIRECTORY)
    try:
        first = export_dataset(
            small_table(tmp_path), RECIPE, place / "ds", parent=fd
        )
        second = export_dataset(
            small_table(tmp_path, shift=100), RECIPE, place / "ds",
            overwrite=True, parent=fd
        )
    finally:
        os.close(fd)

    assert second["created_at"] != first["created_at"]


def test_changed_group_rows_get_new_time(tmp_path: Path) -> None:
    # バージョン 2 の書き出しでも, 値が違えば新しい時刻
    first = export_group_rows(small_table(tmp_path), tmp_path / "ds", ["x"])
    second = export_group_rows(
        small_table(tmp_path, shift=100), tmp_path / "ds", ["x"],
        overwrite=True
    )

    assert second["created_at"] != first["created_at"]
