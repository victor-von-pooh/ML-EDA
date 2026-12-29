"""
点群と一緒に置いた表 (metadata.csv) の列を, 点群ごとに読むことのテスト
"""
import os
from pathlib import Path

import numpy as np
import pytest

from ml_eda import (
    check_place, export_dataset, load_data, load_dataset, profile
)


def write_boxes(root: Path, places: list[str]) -> list[float]:
    """
    高さの違う箱の中の点群を保存する関数

    Parameters
    ----------
    root: Path
        保存先のディレクトリ
    places: list[str]
        点群の場所 (root から)

    Returns
    ----------
    heights: list[float]
        箱の高さ
    """
    rng = np.random.default_rng(0)
    heights = []
    for index, place in enumerate(places):
        height = 1.0 + index / 4
        points = rng.uniform(-0.5, 0.5, (40 + index, 3))
        points[:, 2] *= height
        (root / place).parent.mkdir(parents=True, exist_ok=True)
        np.savetxt(root / place, points, fmt="%.5f")
        heights.append(height)

    return heights


def found_codes(data: object) -> dict[str, str]:
    """
    気付きのコードから, 文を引く辞書を返す関数

    Parameters
    ----------
    data: object
        読み込んだデータ

    Returns
    ----------
    messages: dict[str, str]
        コードから文
    """
    messages = {item["code"]: item["message"]
                for item in profile(data)["findings"]}

    return messages


def test_columns_are_read_and_exported(tmp_path: Path) -> None:
    """
    表の数と文字の列が点群の行に付き, 点群と一緒に書き出せる. 読み込みが作る列と
    同じ名前は, 後ろに _ を付ける
    """
    root = tmp_path / "boxes"
    heights = write_boxes(root, [f"{index:02}.xyz" for index in range(8)])
    lines = [f"{index:02}.xyz,{height},wood,{index}"
             for index, height in enumerate(heights)]
    (root / "metadata.csv").write_text("\n".join(
        ["file_name,height,label,points", *lines[:7], "99.xyz,1,wood,0"]
    ) + "\n", encoding="utf-8")

    [note] = check_place(root)["notes"]
    assert "列 (height、label、points) を、点群ごとの行に足して" in note
    assert "(points は points_)" in note
    data = load_data(root)
    frame = data.frame
    assert frame["height"].tolist()[:7] == [str(item) for item in heights[:7]]
    assert frame["height"].isna().tolist() == [False] * 7 + [True]
    assert frame["points"].tolist() == list(range(40, 48))
    assert frame["points_"].tolist()[:2] == ["0", "1"]
    assert frame["label"].tolist()[0] == "wood" and "label" not in data.roles
    messages = found_codes(data)
    assert "行が無い点群が 1 件あります" in messages["unlisted_clouds"]
    assert "点群の見つからない行が 1 行あります (例: 99.xyz)" in (
        messages["missing_clouds"]
    )
    assert "renamed_columns" in messages

    recipe = {
        "steps": [{"op": "drop_missing", "columns": ["height"]}],
        "item_steps": [{"op": "sample_points", "points": 16}],
        "materials": [
            {"name": "columns", "kind": "table", "columns": ["height"]}
        ],
        "split": {"method": "random", "valid": 0.25}
    }
    export_dataset(data, recipe, tmp_path / "set")
    (points, column), _ = load_dataset(tmp_path / "set").arrays("train")
    assert points.shape[1:] == (16, 3) and column.shape == (len(points), 1)
    # 高さは, 同じ件の点の z の幅の上限になる
    assert (np.ptp(points[..., 2], axis=1) <= column[:, 0] + 1e-4).all()


def test_class_folders_keep_their_label(tmp_path: Path) -> None:
    """
    クラスのフォルダがあれば列 label はフォルダの名前で, 表の label は label_ に
    なる. 読む前の通知も同じ名前になる
    """
    root = tmp_path / "shapes"
    places = ["low/a.xyz", "low/b.xyz", "high/c.xyz", "high/d.xyz"]
    write_boxes(root, places)
    (root / "metadata.csv").write_text("file_name,label\n" + "".join(
        f"{Path(place).stem},{index}\n" for index, place in enumerate(places)
    ), encoding="utf-8")
    assert "(label は label_)" in check_place(root)["notes"][0]
    frame = load_data(root).frame.set_index("path")
    assert frame.loc["low/b.xyz", ["label", "label_"]].tolist() == ["low", "1"]


def test_edited_table_is_noticed(tmp_path: Path) -> None:
    """
    表だけを書き直しても, 読み込みの記録の時刻が新しくなる
    """
    root = tmp_path / "boxes"
    write_boxes(root, ["00.xyz", "01.xyz"])
    table = root / "metadata.csv"
    table.write_text("file_name,height\n00.xyz,1\n01.xyz,2\n", "utf-8")
    later = root.stat().st_mtime + 60
    os.utime(table, (later, later))
    assert load_data(root).source["modified"] == pytest.approx(later)


@pytest.mark.parametrize(("table", "reason"), [
    ("file_name,height\n00.xyz,1\n./00.xyz,2\n", "同じ点群の行が 2 つ以上"),
    ("file_name,height\n00.xyz,1\n01.xyz,1,2,3\n", "正解の表 metadata.csv"),
    ("name,height\n00.xyz,1\n", None), ("file_name\n00.xyz\n", None)
])
def test_unreadable_table_never_stops(
    tmp_path: Path, table: str, reason: str
) -> None:
    """
    表を読めなくても, 今までどおり点群だけを読み, 理由か置き方を伝える
    """
    root = tmp_path / "boxes"
    write_boxes(root, ["00.xyz", "01.xyz"])
    (root / "metadata.csv").write_text(table, encoding="utf-8")
    data = load_data(root)
    assert len(data.frame) == 2 and "height" not in data.frame
    if reason is None:
        [note] = check_place(root)["notes"]
        assert "metadata.csv) は使っていません。点群ごとの数や文字の列" in note
        assert "metadata" not in data.source
        assert not {"unread_metadata", "unlisted_clouds"} & set(
            found_codes(data)
        )
    else:
        message = found_codes(data)["unread_metadata"]
        assert "点群と一緒に置いた表の列は、点群ごとの行に足していません。" in (
            message
        )
        assert reason in message
