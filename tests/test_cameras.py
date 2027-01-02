"""
写真とカメラの位置を組にして読むテスト

同じ場面を 4 つの形で書き, どの形でも同じカメラの位置になるかを確かめる
"""
import json
import math
import struct
from pathlib import Path
from typing import Any, Optional, Union

import numpy as np
import pytest

from ml_eda import (
    Data, detect, export_dataset, guess_pairs, load_data, load_dataset,
    prepare, profile
)

Image = pytest.importorskip("PIL.Image")

# 写真の枚数, 幅, 高さ, 焦点距離 (画素)
COUNT, WIDTH, HEIGHT, FOCAL = 12, 12, 8, 15.0

# 予測するものを決めない書き出し
SPLIT = {"task": "none", "split": {
    "method": "random", "valid": 0.2, "test": 0.2, "seed": 0
}}


def look_from(position: np.ndarray) -> np.ndarray:
    """
    原点を見るカメラの, camera-to-world の行列を作る関数

    Parameters
    ----------
    position: np.ndarray
        カメラの位置

    Returns
    ----------
    pose: np.ndarray
        4 x 4 (カメラの右が +X, 上が +Y, 見ている向きが -Z)
    """
    back = position / np.linalg.norm(position)
    right = np.cross([0.0, 0.0, 1.0], back)
    right /= np.linalg.norm(right)
    pose = np.eye(4)
    pose[:3] = np.column_stack([right, np.cross(back, right), back, position])

    return pose


# 高さを変えながら, 物の周りを 1 周する 12 台
POSES = np.stack([look_from(np.array([
    4 * math.cos(index / 2), 4 * math.sin(index / 2), 0.5 + index / 5
])) for index in range(COUNT)])
RATIOS = [FOCAL / WIDTH, FOCAL / HEIGHT, 0.5, 0.5]


def write_photos(folder: Path, names: list[str], scale: int = 1) -> None:
    """
    1 枚ごとに明るさの違う写真を書く関数

    Parameters
    ----------
    folder: Path
        書くフォルダ
    names: list[str]
        ファイルの名前
    scale: int = 1
        大きさの倍率

    Returns
    ----------
    None
    """
    for index, name in enumerate(names):
        place = folder / name
        place.parent.mkdir(parents=True, exist_ok=True)
        pixels = np.full(
            (HEIGHT * scale, WIDTH * scale, 3), index * 20, dtype=np.uint8
        )
        Image.fromarray(pixels).save(place)


def quaternion_of(rotation: np.ndarray) -> np.ndarray:
    """
    回転行列を四元数にする関数

    Parameters
    ----------
    rotation: np.ndarray
        3 x 3

    Returns
    ----------
    quaternion: np.ndarray
        w, x, y, z (対称な行列の最大の固有ベクトルとして求める)
    """
    xx, xy, xz, yx, yy, yz, zx, zy, zz = rotation.ravel()
    system = np.array([
        [xx + yy + zz, zy - yz, xz - zx, yx - xy],
        [zy - yz, xx - yy - zz, xy + yx, xz + zx],
        [xz - zx, xy + yx, yy - xx - zz, yz + zy],
        [yx - xy, xz + zx, yz + zy, zz - xx - yy],
    ])
    quaternion = np.linalg.eigh(system)[1][:, -1]

    return quaternion


def write_colmap(
    folder: Path, names: list[str], text: bool,
    model: tuple = (1, "PINHOLE", [FOCAL, FOCAL, WIDTH / 2, HEIGHT / 2])
) -> None:
    """
    COLMAP の結果の形で, カメラを書く関数

    Parameters
    ----------
    folder: Path
        書くフォルダ
    names: list[str]
        写真の場所
    text: bool
        .txt で書くか (書かなければ .bin)
    model: tuple
        カメラモデルの番号と名前と値

    Returns
    ----------
    None
    """
    folder.mkdir(parents=True, exist_ok=True)
    kind, title, values = model
    rows = []
    for index, name in enumerate(names):
        # world-to-camera の行列 (カメラの下が +Y, 前が +Z)
        inverse = np.linalg.inv(POSES[index] @ np.diag([1, -1, -1, 1]))
        rows.append((index + 1, *quaternion_of(inverse[:3, :3]).tolist(),
                     *inverse[:3, 3].tolist(), 7, name))
    if text:
        (folder / "cameras.txt").write_text(
            "# Camera list\n"
            f"7 {title} {WIDTH} {HEIGHT} {' '.join(map(str, values))}\n",
            encoding="utf-8"
        )

        # 2 行目の点の並びは, 無い写真もある
        lines = [f"{' '.join(map(str, row))}\n"
                 + ("\n" if row[0] % 2 else "1.0 2.0 -1 3.0 4.0 5\n")
                 for row in rows]
        (folder / "images.txt").write_text(
            "# Image list\n" + "".join(lines), encoding="utf-8"
        )
        return
    (folder / "cameras.bin").write_bytes(
        struct.pack("<QiiQQ", 1, 7, kind, WIDTH, HEIGHT)
        + struct.pack(f"<{len(values)}d", *values)
    )
    body = struct.pack("<Q", len(rows))
    for *numbers, name in rows:
        body += struct.pack("<i7di", *numbers) + name.encode() + b"\0"
        points = numbers[0] % 3
        body += struct.pack("<Q", points) + bytes(24 * points)
    (folder / "images.bin").write_bytes(body)


def write_transforms(
    file: Path, names: list[str], spots: Any = range(COUNT), **shared: Any
) -> None:
    """
    transforms.json の形で, カメラを書く関数

    Parameters
    ----------
    file: Path
        書くファイル
    names: list[str]
        写真の場所
    spots: Any = range(COUNT)
        書くカメラの番号
    **shared: Any
        全ての写真に共通の値

    Returns
    ----------
    None
    """
    file.write_text(json.dumps({**shared, "frames": [
        {"file_path": names[index], "transform_matrix": POSES[index].tolist()}
        for index in spots
    ]}), encoding="utf-8")


def write_scene(root: Path, form: str) -> list[str]:
    """
    同じ場面を, 決まった形で書く関数

    Parameters
    ----------
    root: Path
        書くフォルダ
    form: str
        形の名前

    Returns
    ----------
    names: list[str]
        カメラの順の, 写真の場所
    """
    plain = [f"{index:03}.png" for index in range(COUNT)]
    names = [f"images/{name}" for name in plain]
    if form == "blender":
        # 学習用などに分けて, 拡張子を付けずに書く形
        splits = {"train": range(8), "val": range(8, 10),
                  "test": range(10, 12)}
        names = [f"{split}/r_{index}.png"
                 for split, spots in splits.items() for index in spots]
        write_photos(root, names)
        for split, spots in splits.items():
            write_transforms(
                root / f"transforms_{split}.json",
                [f"./{name[:-4]}" for name in names], spots,
                camera_angle_x=2 * math.atan(WIDTH / 2 / FOCAL)
            )
        return names
    write_photos(root, names)
    if form == "nerfstudio":
        write_transforms(
            root / "transforms.json", names, fl_x=FOCAL, fl_y=FOCAL,
            cx=WIDTH / 2, cy=HEIGHT / 2, w=WIDTH, h=HEIGHT
        )
    elif form == "llff":
        # 下, 右, 後ろの順の軸と, 高さ, 幅, 焦点距離, near と far
        rows = [np.concatenate([np.column_stack([
            -pose[:3, 1], pose[:3, 0], pose[:3, 2], pose[:3, 3],
            [HEIGHT, WIDTH, FOCAL]
        ]).ravel(), [2.0, 6.0]]) for pose in POSES]
        np.save(root / "poses_bounds.npy", np.stack(rows))
    else:
        write_colmap(root / "sparse" / "0", plain, form == "colmap_text")

    return names


def as_images(root: Path) -> Data:
    """
    フォルダを, 写真 1 枚を 1 件として読む関数

    Parameters
    ----------
    root: Path
        読むフォルダ

    Returns
    ----------
    data: Data
        画像のデータ
    """
    data = load_data(root, loader="image_folder")

    return data


def messages(data: Data) -> dict[str, str]:
    """
    分析の気付きを, コードで引ける形で返す関数

    Parameters
    ----------
    data: Data
        読んだデータ

    Returns
    ----------
    found: dict[str, str]
        コードから文
    """
    found = {item["code"]: item["message"]
             for item in profile(data)["findings"]}

    return found


def exported(data: Data, out: Path) -> dict[str, dict]:
    """
    下書きのとおりに書き出し, 読み直した値を写真の場所で引ける形で返す関数

    Parameters
    ----------
    data: Data
        読んだデータ
    out: Path
        書き出す場所

    Returns
    ----------
    held: dict[str, dict]
        写真の場所から, 名前ごとの配列
    """
    drafted = profile(data)["items"]["recommended"]
    info = export_dataset(data, {**SPLIT, **drafted}, out)
    dataset = load_dataset(out)
    held = {}
    for split in info["splits"]:
        arrays = dataset.materials(split)
        for row, place in enumerate(dataset.frames[split]["path"]):
            held[place] = {name: value[row] for name, value in arrays.items()}

    return held


@pytest.mark.parametrize("form", [
    "nerfstudio", "blender", "colmap", "colmap_text", "llff"
])
def test_same_scene(tmp_path: Path, form: str) -> None:
    """
    どの形で書いた場面でも, 同じカメラの位置と焦点距離が元の写真と組になる
    ことを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    form: str
        形の名前

    Returns
    ----------
    None
    """
    root = tmp_path / "scene"
    names = write_scene(root, form)
    data = as_images(root)
    held = exported(data, tmp_path / "out")
    assert sorted(held) == sorted(names)
    for index, name in enumerate(names):
        got = held[name]
        assert np.allclose(got["x"], index * 20 / 255)
        assert np.allclose(got["camera_pose"], POSES[index, :3], atol=1e-6)
        assert np.allclose(got["camera_intrinsics"], RATIOS)
        assert set(got) == {"x", "camera_pose", "camera_intrinsics"} | (
            {"camera_bounds"} if form == "llff" else set()
        )
    if form == "llff":
        assert got["camera_bounds"].tolist() == [2.0, 6.0]

    # 組にしたことだけを伝え, 直す所は無い
    found = messages(data)
    assert {code for code in found if "camera" in code} == {"cameras"}
    assert "見ている向きが -Z" in found["cameras"]
    assert ("名前の順" in found["cameras"]) == (form == "llff")
    assert not any("paired" in code for code in found)


def test_given_splits(tmp_path: Path) -> None:
    """
    元のファイルで分けてある場面は, 下書きのままで同じ分け方になり, 分け方が
    分からない写真があれば列を作らないことを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    # 分け方ごとのファイル. 深度の画像には位置も分け方も無い
    root = tmp_path / "blender"
    names = write_scene(root, "blender")
    write_photos(root, ["test/r_10_depth.png"])
    data = as_images(root)
    assert "学習用 8 件、検証用 2 件、テスト用 2 件" in messages(data)["cameras"]
    # (フォルダの名前からは, 分け方の列をもう 1 つ作らない)
    assert "folder_split" not in data.frame
    assert "folder_split" not in data.source
    exported(data, tmp_path / "out")
    dataset = load_dataset(tmp_path / "out")
    wanted = {"train": names[:8], "valid": names[8:10], "test": names[10:]}
    assert {name: sorted(table["path"]) for name, table in (
        dataset.frames.items()
    )} == {name: sorted(places) for name, places in wanted.items()}

    # 日本語の名前のファイル
    titles = {"val": "検証", "test": "テスト"}
    for name, title in titles.items():
        (root / f"transforms_{name}.json").rename(
            root / f"transforms_{title}.json"
        )
    assert as_images(root).frame["camera_split"].value_counts().to_dict() == {
        "train": 8, "valid": 2, "test": 2
    }
    for name, title in titles.items():
        (root / f"transforms_{title}.json").rename(
            root / f"transforms_{name}.json"
        )

    # 同じ写真が学習用とテスト用の両方にあれば, テスト用だけに使う
    write_transforms(root / "transforms_train.json", names, range(11))
    given = as_images(root).frame.set_index("path")["camera_split"]
    assert given[names[10]] == "test" and given[names[8]] == "valid"

    # transforms.json の中の並び
    root = tmp_path / "nerfstudio"
    names = write_scene(root, "nerfstudio")
    content = json.loads((root / "transforms.json").read_text())
    content.update({"train_filenames": [f"./{name}" for name in names[2:]],
                    "val_filenames": [names[0]],
                    "test_filenames": [names[1]]})
    (root / "transforms.json").write_text(json.dumps(content))
    given = as_images(root).frame["camera_split"].tolist()
    assert given == ["valid", "test"] + ["train"] * (COUNT - 2)
    content["train_filenames"] = names[3:]
    (root / "transforms.json").write_text(json.dumps(content))
    data = as_images(root)
    assert "camera_split" not in data.frame
    assert "split" not in profile(data)["items"]["recommended"]


def test_capture_stays(tmp_path: Path) -> None:
    """
    transforms.json のあるフォルダは今までどおり 1 回の撮影として読み, 写真
    1 枚ずつの読み方を伝えることを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    write_scene(tmp_path, "nerfstudio")
    assert detect(tmp_path)[0]["loader"] == "capture"
    data = load_data(tmp_path)
    assert data.kind == "capture" and len(data.frame) == 1
    assert "「画像のフォルダ」" in messages(data)["photo_items"]


def test_written_values(tmp_path: Path) -> None:
    """
    写真ごとの値, 向きと画素の数え方の決まり, 時刻, ゆがみ, 使わない項目を
    読み分けることを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    write_photos(tmp_path, [f"images/{index}.png" for index in range(COUNT)])
    frames = [{
        "file_path": f"/home/data/scene/images/{index}.png",
        "transform_matrix": (POSES[index] @ np.diag([1, -1, -1, 1])).tolist(),
        "fl_x": FOCAL + index, "time": index / 10, "k1": 0.1,
        "depth_file_path": "depth/0.png",
    } for index in range(COUNT)]
    frames[3]["transform_matrix"] = "無し"
    frames[4]["transform_matrix"][0][0] += 3
    frames[6]["tracking_state"] = "LIMITED"
    del frames[5]["fl_x"]
    (tmp_path / "transforms.json").write_text(json.dumps({
        "camera_model": "OPENCV", "cx": 3.5, "cy": 3.5, "k2": 0.0,
        "coordinate_convention": {
            "camera_axes": "OpenCV", "pixel_center": 0.0
        }, "frames": frames,
    }), encoding="utf-8")
    data = as_images(tmp_path)
    row = data.frame.set_index("path").loc["images/2.png"]
    assert np.allclose(json.loads(row["camera_pose"]), POSES[2, :3])
    assert np.allclose(json.loads(row["camera_intrinsics"]), [
        (FOCAL + 2) / WIDTH, (FOCAL + 2) / HEIGHT, 4 / WIDTH, 4 / HEIGHT
    ])
    assert json.loads(row["camera_time"]) == [0.2]
    found = messages(data)
    assert "images/3.png" in found["camera_missing"]
    assert "/home/data/scene/images/3.png" in found["camera_extra"]
    assert "images/4.png" in found["camera_rotation"]
    assert "images/5.png" in found["camera_no_lens"]
    assert "(k1)" in found["camera_distortion"]
    assert "項目 depth_file_path" in found["camera_rest"]

    assert "images/6.png" in found["camera_extra"]

    # 下書きは, 位置か焦点距離の無い 3 枚を除く
    held = exported(data, tmp_path / "out")
    assert len(held) == COUNT - 3
    with pytest.raises(ValueError, match="入力データに camera_pose を足して"):
        prepare(data, {
            **SPLIT, "task": "regression", "target": "camera_pose"
        })


def test_other_sizes(tmp_path: Path) -> None:
    """
    大きさの違う同じ写真が並ぶ場面では 1 つのフォルダだけを使い, 縦横の比の
    違う写真とゆがみの大きいカメラを伝えることを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    names = write_scene(tmp_path, "colmap")
    write_photos(tmp_path / "images_2", [name[7:] for name in names], 2)
    write_colmap(tmp_path / "sparse" / "1", ["000.png"], True)
    np.save(tmp_path / "poses_bounds.npy", np.zeros((COUNT, 17)))
    Image.new("RGB", (HEIGHT, WIDTH)).save(tmp_path / names[1])
    data = as_images(tmp_path)
    given = data.frame["camera_pose"].notna()
    assert data.frame["path"][given].tolist() == names
    found = messages(data)
    assert "12 件には" in found["camera_missing"]
    assert names[1] in found["camera_reshaped"]
    assert "sparse/1/images.txt、poses_bounds.npy" in found["camera_rest"]
    assert not any("paired" in code for code in found)

    # 同じ写真に違う位置を書いた場面では, その写真を組にしない
    root = tmp_path / "twice"
    names = write_scene(root, "blender")
    write_transforms(root / "transforms_z.json", [names[1]] * COUNT)
    data = as_images(root)
    assert data.frame["camera_pose"].notna().sum() == COUNT - 1
    assert names[1] in messages(data)["camera_clash"]
    assert "camera_missing" not in messages(data)
    write_transforms(root / "transforms_z.json", names[::-1])
    data = as_images(root)
    assert "写真 1 枚に位置を 1 つだけ" in messages(data)["camera_unused"]

    # 位置の分かる写真を, ラベルの表が除いている場面
    (root / "transforms_z.json").unlink()
    for name in ("train", "val", "test"):
        write_transforms(root / f"transforms_{name}.json", names, [0])
    (root / "labels.csv").write_text(f"image,label\n{names[3]},a\n")
    data = as_images(root)
    assert f"({names[0]} など) が、ラベルの表に" in (
        messages(data)["camera_unused"]
    )

    # 魚眼のカメラ
    root = tmp_path / "fisheye"
    plain = [f"{index:03}.png" for index in range(COUNT)]
    write_photos(root / "images", plain)
    write_colmap(root, plain, False, (
        5, "OPENCV_FISHEYE", [FOCAL, FOCAL, 6.0, 4.0, 0.1, 0.0, 0.0, 0.0]
    ))
    assert "OPENCV_FISHEYE" in messages(as_images(root))["camera_distortion"]


@pytest.mark.parametrize("name, content, message", [
    ("transforms_train.json", b"{", "transforms_train.json を読めません"),
    ("transforms_train.json", b'{"frames": 3}', "写真の並び frames"),
    ("transforms.json", b'{"frames": [{"file_path": "other/9.png", '
     b'"transform_matrix": [[1,0,0,0],[0,1,0,0],[0,0,1,0]]}]}',
     "(other/9.png など 1 枚) が、選んだフォルダの写真 (0.png など) と"),
    ("images.bin", struct.pack("<Q", 5), "ファイルが途中で終わっています"),
    ("poses_bounds.npy", (3, 4), "1 行が 17 個の数"),
    ("poses_bounds.npy", (5, 17), "写真が 5 枚あるフォルダがありません"),
    ("transforms_train.json", b'{"frames": []}', "frames に、写真ごとの"),
    ("transforms_train.json", b'{"frames": [{"file_path": "0.png", '
     b'"transform_matrix": [1, 2]}]}', "4 x 4 か 3 x 4 の数の行列に"),
    ("transforms_train.json", b'{"frames": [{"transform_matrix": '
     b'[[1,0,0,0],[0,1,0,0],[0,0,1,0]]}]}', "file_path に写真の場所を"),
    ("transforms_train.json", b'{"frames": [{"file_path": "0.png", '
     b'"tracking_state": "LIMITED", "transform_matrix": '
     b'[[1,0,0,0],[0,1,0,0],[0,0,1,0]]}]}', "TRACKING でない写真"),
    ("cameras.bin", struct.pack("<QiiQQ", 1, 1, 99, 4, 4), "番号 99"),
    ("cameras.txt", b"7 PINHOLE w h\n", "壊れているか、読めない形式"),
    ("cameras.txt", b"hello\n", "cameras.txt の行の並びが違います"),
    ("cameras.txt", b"7 PINHOLE 12 8 1 2\n", "PINHOLE (値は 2 個)"),
    ("cameras.txt", b"8 PINHOLE 12 8 9 9 6 4\n", "写真 0.png が指すカメラ番号 7"),
    ("cameras.txt", b"7 PINHOLE 12 8 nan 9 6 4\n", "数でないもの"),
    ("images.txt", b"1 2 3\n", "行の並びが違います"),
])
def test_unreadable_files(
    tmp_path: Path, name: str, content: Union[bytes, tuple], message: str
) -> None:
    """
    カメラの位置を読めなくても, 写真は今までどおり読み, 理由を伝えることを
    確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    name: str
        壊れたファイル
    content: Union[bytes, tuple]
        中身 (配列なら形)
    message: str
        気付きに入る言葉

    Returns
    ----------
    None
    """
    plain = [f"{index}.png" for index in range(COUNT)]
    write_photos(tmp_path, plain)
    if name.startswith(("images", "cameras")):
        write_colmap(tmp_path, plain, name.endswith(".txt"))
    if isinstance(content, tuple):
        np.save(tmp_path / name, np.zeros(content))
    else:
        (tmp_path / name).write_bytes(content)
    data = as_images(tmp_path)
    assert len(data.frame) == COUNT and "camera_pose" not in data.frame
    found = messages(data)
    assert message in found["camera_unused"]
    assert not any("paired" in code for code in found)


@pytest.mark.parametrize("suffix", [".bin", ".txt"])
def test_half_colmap(tmp_path: Path, suffix: str) -> None:
    """
    COLMAP の images と cameras の片方だけがある場面で, 足りないファイルを
    伝え, 名前だけが同じファイルでは何も伝えないことを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    suffix: str
        COLMAP のファイルの拡張子

    Returns
    ----------
    None
    """
    write_scene(tmp_path, "colmap" if suffix == ".bin" else "colmap_text")
    folder = tmp_path / "sparse" / "0"
    for kept, lost in (("images", "cameras"), ("cameras", "images")):
        (folder / f"{lost}{suffix}").rename(tmp_path / "away")
        found = messages(as_images(tmp_path))["camera_unused"]
        assert f"{kept} (sparse/0/{kept}{suffix}) はありますが" in found
        assert f"{lost}.bin か {lost}.txt を置いて" in found
        (tmp_path / "away").rename(folder / f"{lost}{suffix}")

    # 2 つの形が混ざった組も読む
    write_colmap(folder, [f"{index:03}.png" for index in range(COUNT)],
                 suffix == ".bin")
    (folder / f"images{suffix}").unlink()
    (folder / ("cameras.txt" if suffix == ".bin" else "cameras.bin")).unlink()
    data = as_images(tmp_path)
    assert data.frame["camera_pose"].notna().all()

    # 中身を読めなくても, 点群が隣にあれば COLMAP の結果とみなす
    (folder / f"cameras{suffix}").unlink()
    for file in folder.iterdir():
        file.write_bytes(b"1 first.png\n2 second.png\n")
    assert not any("camera" in code for code in messages(as_images(tmp_path)))
    (folder / "points3D.bin").write_bytes(b"")
    assert "cameras が無い" in messages(as_images(tmp_path))["camera_unused"]


def test_scene_below(tmp_path: Path) -> None:
    """
    カメラの位置を書いたファイルが下のフォルダにだけあっても読めることを確かめる
    関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    for form in ("blender", "llff", "colmap"):
        write_scene(tmp_path / form / "scene", form)
        data = as_images(tmp_path / form)
        assert data.frame["camera_pose"].notna().all()

        # 場面が 1 つなら, 場面の列は要らない
        assert "scene" not in data.frame
        assert "距離は" in messages(data)["cameras"]

    # 写真の無いフォルダに置いたファイル
    root = tmp_path / "apart"
    names = write_scene(root, "nerfstudio")
    (root / "camera").mkdir()
    (root / "transforms.json").unlink()
    write_transforms(
        root / "camera" / "transforms.json", [f"../{name}" for name in names]
    )
    assert as_images(root).frame["camera_pose"].notna().all()


@pytest.mark.parametrize("forms", [
    ["colmap"] * 3, ["nerfstudio"] * 3, ["llff"] * 3,
    ["colmap_text", "nerfstudio", "llff"]
])
def test_scenes_side_by_side(tmp_path: Path, forms: list[str]) -> None:
    """
    場面のフォルダを並べると, どの場面の写真にも, 元の形によらず同じ決まりのカメ
    ラの位置が付くことを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    forms: list[str]
        場面ごとの形の名前

    Returns
    ----------
    None
    """
    root = tmp_path / "scenes"
    places = {}
    for name, form in zip("abc", forms):
        for index, place in enumerate(write_scene(root / name, form)):
            places[f"{name}/{place}"] = index
    data = as_images(root)
    assert data.frame["scene"].tolist() == [
        path[0] for path in data.frame["path"]
    ]
    held = exported(data, tmp_path / "out")
    assert sorted(held) == sorted(places)
    for place, index in places.items():
        assert np.allclose(
            held[place]["camera_pose"], POSES[index, :3], atol=1e-6
        )
        assert np.allclose(held[place]["camera_intrinsics"], RATIOS)

    # 場面のフォルダはクラスでも組でもない. 直す所も無い
    assert "label" not in data.frame and "label" not in data.roles
    assert guess_pairs(root, "image") is None
    found = messages(data)
    assert not {"pairable_files", "camera_missing", "camera_rest",
                "camera_scenes"} & {*found}
    assert "3 個の場面のフォルダ (a、b、c) に" in found["cameras"]
    assert "場面をまたいで" in found["cameras"]

    # 列を選べば, 場面ごとに分割できる
    export_dataset(data, {"task": "none", "split": {
        "method": "group", "column": "scene", "valid": 0.34, "test": 0.0,
        "seed": 0
    }}, tmp_path / "grouped")
    frames = load_dataset(tmp_path / "grouped").frames
    assert not {*frames["train"]["scene"]} & {*frames["valid"]["scene"]}


def test_scene_folders(tmp_path: Path) -> None:
    """
    場面のフォルダの名前だけをクラスから外すことと, 使えない場面を伝えることを確
    かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    # 物の種類ごとに場面をまとめたフォルダでは, 種類をクラスとして残す
    for place in ("car/s0/dense", "car/s1/dense", "chair/s0/dense"):
        write_scene(tmp_path / "kinds" / place, "colmap")
    data = as_images(tmp_path / "kinds")
    assert {*zip(data.frame["label"], data.frame["scene"])} == {
        ("car", "car/s0"), ("car", "car/s1"), ("chair", "chair/s0")
    }

    # 設定でクラスを選んでいれば, 場面の名前もクラスにする
    for name in "ab":
        write_scene(tmp_path / "chosen" / name, "nerfstudio")
    data = load_data(
        tmp_path / "chosen", loader="image_folder", folders="class"
    )
    assert data.frame["label"].tolist() == data.frame["scene"].tolist()

    # 壊れた場面と, カメラの位置の無いフォルダがあっても, 残りの場面は使える
    root = tmp_path / "broken"
    for name in "abc":
        write_scene(root / name, "nerfstudio")
    (root / "b" / "transforms.json").write_text("{")
    write_photos(root / "d", ["0.png"])
    data = as_images(root)
    given = data.frame["camera_pose"].notna()
    assert {*data.frame["scene"][given]} == {"a", "c"}
    assert data.frame["scene"].tolist()[-1] is None
    found = messages(data)
    assert "2 個の場面のフォルダ (a、c)" in found["cameras"]
    assert "場面のフォルダ 1 個 (b) には" in found["camera_scenes"]
    assert "b/transforms.json" not in found["camera_scenes"]
    assert "transforms.json を読めません" in found["camera_scenes"]
    assert "13 件には" in found["camera_missing"]

    # 直下にカメラの位置のファイルがあれば, 今までどおり 1 つの場面
    root = tmp_path / "whole"
    names = write_scene(root, "nerfstudio")
    write_scene(root / "parts" / "a", "nerfstudio")
    data = as_images(root)
    assert "scene" not in data.frame
    given = data.frame["camera_pose"].notna()
    assert data.frame["path"][given].tolist() == names


def test_pairs_in_scenes(tmp_path: Path) -> None:
    """
    場面ごとの写真と深度は組にし, 違う場面の写真や, 同じ場面を違う向きから撮った
    写真は組にしないことを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    names = [f"{index}.png" for index in range(4)]
    for scene in "abc":
        folder = tmp_path / scene
        write_photos(folder / "images", names)
        write_transforms(
            folder / "transforms.json", [f"images/{name}" for name in names],
            range(4)
        )
    assert guess_pairs(tmp_path, "image") is None
    with pytest.raises(ValueError, match="組にできる画像が見つかりません"):
        load_data(tmp_path, loader="image_folder", folders="pair")
    for scene in "abc":
        write_photos(tmp_path / scene / "depth", names)
    guess = guess_pairs(tmp_path, "image")
    assert guess is not None
    assert (guess["main"], guess["others"], guess["count"]) == (
        "images", ["depth"], 12
    )
    data = load_data(tmp_path, loader="image_folder", folders="pair")
    assert data.frame["camera_pose"].notna().all()
    assert data.frame["scene"].tolist() == [*"aaaabbbbcccc"]
    for path, depth in zip(data.frame["path"], data.frame["depth"]):
        assert depth == path.replace("images", "depth")
    assert "label" not in data.frame


@pytest.mark.parametrize("form", ["nerfstudio", "colmap", "llff"])
@pytest.mark.parametrize("scale, size", [(1, None), (2, (40, 90))])
def test_points_stay_on_photos(
    tmp_path: Path, form: str, scale: int, size: Optional[tuple[int, int]]
) -> None:
    """
    写真の大きさを変えても, 3D の点を写す位置が写真の上の点とずれないことを確か
    める関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    form: str
        形の名前
    scale: int
        カメラの記録に対する写真の大きさ
    size: Optional[tuple[int, int]]
        書き出しでそろえる幅と高さ (縦横の比も変える. None なら変えない)

    Returns
    ----------
    None
    """
    # 写真の右上の寄りに写る 3D の点と, そこを白く塗った写真
    root = tmp_path / "scene"
    names = write_scene(root, form)
    column, row = 8.5, 1.5
    rays = np.array([(column - WIDTH / 2) / FOCAL,
                     -(row - HEIGHT / 2) / FOCAL, -1.0])
    points = np.stack([pose[:3, :3] @ (3 * rays) + pose[:3, 3]
                       for pose in POSES])
    for name in names:
        pixels = np.zeros((HEIGHT, WIDTH, 3), dtype=np.uint8)
        pixels[int(row), int(column)] = 255
        Image.fromarray(pixels.repeat(scale, 0).repeat(scale, 1)).save(
            root / name
        )
    data = as_images(root)
    drafted = profile(data)["items"]["recommended"]
    steps = [] if size is None else [
        {"op": "resize", "width": size[0], "height": size[1]}
    ]
    export_dataset(
        data, {**SPLIT, **drafted, "item_steps": steps}, tmp_path / "out"
    )
    dataset = load_dataset(tmp_path / "out")
    held = dataset.materials("train")
    for index, place in enumerate(dataset.frames["train"]["path"]):
        pose = held["camera_pose"][index]
        fx, fy, cx, cy = held["camera_intrinsics"][index]
        seen = pose[:, :3].T @ (points[names.index(place)] - pose[:, 3])
        spot = np.array([fx * seen[0] / -seen[2] + cx,
                         cy - fy * seen[1] / -seen[2]])

        # 白い所の中心 (左上が 0, 右下が 1)
        photo = held["x"][index].mean(axis=0)
        height, width = photo.shape
        rows, columns = np.mgrid[:height, :width] + 0.5
        middle = np.array([
            (photo * columns).sum() / photo.sum() / width,
            (photo * rows).sum() / photo.sum() / height
        ])
        assert np.allclose(spot, middle, atol=0.01)


def test_new_camera(tmp_path: Path) -> None:
    """
    撮っていない向きを数の並びで書くと, 学習のときと同じ形で読めることと,
    数の並びでない値を断ることを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    write_scene(tmp_path / "scene", "llff")
    exported(as_images(tmp_path / "scene"), tmp_path / "out")
    dataset = load_dataset(tmp_path / "out")
    text = json.dumps(POSES[0, :3].tolist())
    array = dataset.transform_material("camera_pose", text, {})
    assert array.dtype == np.float32
    assert np.allclose(array, POSES[0, :3], atol=1e-6)
    for wrong in ("[[1, 2], [3]]", "[1, x]", "[NaN]"):
        with pytest.raises(ValueError):
            dataset.transform_material("camera_pose", wrong, {})


def test_cropped_photos_do_not_fit_the_lens(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """
    学習済みのモデルの前処理が写真の端を切り抜くときは, 焦点距離と主点が合わなくな
    ることと直し方を伝えて止め, 写真の全体が残るときは書き出せることを確かめる
    関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    monkeypatch: pytest.MonkeyPatch
        取りに行かない設定に替えるもの

    Returns
    ----------
    None
    """
    transformers = pytest.importorskip("transformers")
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    write_scene(tmp_path / "scene", "nerfstudio")
    data = as_images(tmp_path / "scene")
    drafted = profile(data)["items"]["recommended"]
    square = {"height": 8, "width": 8}
    even = {"op": "resize", **square}
    for name, size, words in (
        # 縦と横を同じ数に縮める, 短い辺を合わせて真ん中を切り抜く, 大きめに縮
        # めて真ん中を切り抜く
        ("whole", square, ""), ("middle", {"shortest_edge": 8}, "その前に"),
        ("inner", {"shortest_edge": 10}, "この手順を外し")
    ):
        place = str(tmp_path / name)
        kind = transformers.ViTImageProcessor if name == "whole" else (
            transformers.CLIPImageProcessor
        )
        options = {} if name == "whole" else {"crop_size": square}
        kind(size=size, image_mean=[0.5] * 3, image_std=[0.25] * 3,
             **options).save_pretrained(place)
        step = {"op": "pretrained_image_processor", "model": place}
        recipe = {**SPLIT, **drafted, "item_steps": [step]}
        if words:
            with pytest.raises(ValueError, match=f"12 x 8 の写真.*{words}"):
                export_dataset(data, recipe, tmp_path / f"{name}-out")
        if name == "middle":
            recipe["item_steps"] = [even, step]
        elif words:
            # 焦点距離と主点を使わなければ, 切り抜いてよい
            recipe["materials"] = [
                item for item in recipe["materials"]
                if item["column"] != "camera_intrinsics"
            ]
        export_dataset(data, recipe, tmp_path / f"{name}-out")
        held = load_dataset(tmp_path / f"{name}-out").materials("train")
        assert held["x"].shape[1:] == (3, 8, 8)
