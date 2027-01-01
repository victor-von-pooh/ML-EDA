import io
import json
import shutil
import struct
import sys
import zlib
from pathlib import Path
from typing import Any, Optional

import numpy as np
import pandas as pd
import pytest

from ml_eda import (
    demonstration_recipe, detect, export_dataset, load_data, load_dataset,
    model_inputs, prepare, profile, read_image
)
from ml_eda.demonstrations import draft_ratios, draft_size, last_places
from ml_eda.frames import (
    DEPTH_LAST, DepthRange, cell_frame, frame_of, video_frame
)

pytest.importorskip("pyarrow")
Image = pytest.importorskip("PIL.Image")

# 実演の数, 1 本の行の数, 1 秒の行の数, 画像の高さと幅
EPISODES, STEPS, FPS, SIZE = 6, 10, 10, (32, 48)

# 指示の文 (実演ごとに交互)
TASKS = ("move the box right", "move the box left")

# カメラの名前
CAMERAS = ("top", "wrist")

# 深度の動画の番号を距離に戻すための値 (LeRobot の既定の対数と, 等しい間隔)
RANGES = {
    "log": DepthRange(0.01, 10.0, 3.5, True),
    "linear": DepthRange(0.0, 4.0, 0.0, False),
}


def scene(episode: int, step: int, camera: str) -> np.ndarray:
    """
    どの実演の何番目かを明るさで表した画像を作る関数

    Parameters
    ----------
    episode: int
        実演の番号
    step: int
        実演の中の番号
    camera: str
        カメラの名前

    Returns
    ----------
    image: np.ndarray
        左半分が実演, 右半分が時刻で明るくなる灰色の画像. 2 台目は明暗が逆
    """
    # 動画の圧縮で変わる明るさ (2 ほど) より, 隣との差を大きくする
    image = np.full((*SIZE, 3), 5 + 40 * episode, dtype=np.uint8)
    image[:, SIZE[1] // 2:] = 5 + 24 * step
    image = image if camera == CAMERAS[0] else 255 - image

    return image


def write_video(
    path: Path, images: list, start: int = 0, rate: int = FPS,
    skip: tuple = ()
) -> None:
    """
    画像の並びを動画に書く関数

    Parameters
    ----------
    path: Path
        書く場所
    images: list
        画像の並び
    start: int = 0
        初めのコマの時刻 (コマの数で数える)
    rate: int = FPS
        1 秒のコマの数
    skip: tuple = ()
        時刻だけを空けて, 書かないコマの番号

    Returns
    ----------
    None
    """
    av = pytest.importorskip("av")
    path.parent.mkdir(parents=True, exist_ok=True)
    with av.open(str(path), "w") as container:
        stream = container.add_stream("mpeg4", rate=rate)
        codec = stream.codec_context
        codec.height, codec.width = SIZE
        codec.pix_fmt, codec.bit_rate = "yuv420p", 4_000_000
        for number, image in enumerate(images):
            if number in skip:
                continue
            frame = av.VideoFrame.from_ndarray(image, format="rgb24")
            frame.pts = start + number
            for packet in stream.encode(frame):
                container.mux(packet)
        for packet in stream.encode():
            container.mux(packet)


def write_records(
    root: Path, version: str = "v3.0", store: str = "image",
    cameras: tuple = CAMERAS
) -> Path:
    """
    小さな LeRobot の形のフォルダを作る関数

    Parameters
    ----------
    root: Path
        作る場所
    version: str = "v3.0"
        形のバージョン. v3 は 4 本ずつ, v2 は 1 本ずつのファイルにする
    store: str = "image"
        画像の持ち方 (image は parquet の中, video は動画)
    cameras: tuple = CAMERAS
        カメラの名前

    Returns
    ----------
    root: Path
        作った場所
    """
    keys = {name: f"observation.images.{name}" for name in cameras}
    rows = []
    for episode in range(EPISODES):
        for step in range(STEPS):
            row = {
                "observation.state": [float(episode), float(step)],
                "action": [episode + step / 100, float(-step)],
                "timestamp": step / FPS, "frame_index": step,
                "episode_index": episode, "task_index": episode % 2,
                "next.done": step == STEPS - 1,
            }
            for name, key in keys.items():
                if store == "image":
                    stream = io.BytesIO()
                    Image.fromarray(scene(episode, step, name)).save(
                        stream, "PNG"
                    )
                    row[key] = {"bytes": stream.getvalue(), "path": None}
            rows.append(row)
    table = pd.DataFrame(rows)

    # 実演をファイルに分ける. 行の並びと, 塊 (row group) の境目もばらばら
    latest = version.startswith("v3")
    groups = [range(0, 4), range(4, 6)] if latest else [
        [episode] for episode in range(EPISODES)
    ]
    layout = "chunk-000/{key}file-{number:03d}" if latest else (
        "chunk-000/{key}episode_{number:06d}"
    )
    entries = []
    for number, group in enumerate(groups):
        place = layout.format(key="", number=number)
        file = root / "data" / f"{place}.parquet"
        file.parent.mkdir(parents=True, exist_ok=True)
        part = table[table["episode_index"].isin(group)]
        part[::-1].to_parquet(file, row_group_size=7, index=False)
        for name, key in keys.items():
            if store == "video":
                place = (f"{key}/chunk-000/file-{number:03d}" if latest else
                         layout.format(key=f"{key}/", number=number))
                write_video(root / "videos" / f"{place}.mp4", [
                    scene(episode, step, name) for episode in group
                    for step in range(STEPS)
                ])
        for order, episode in enumerate(group):
            entries.append({"episode_index": episode, **{
                f"videos/{key}/{field}": value for key in keys.values()
                for field, value in (
                    ("chunk_index", 0), ("file_index", number),
                    ("from_timestamp", order * STEPS / FPS)
                )
            }})

    # 形の説明, 指示の文と, 実演の一覧
    meta = root / "meta"
    meta.mkdir()
    if latest:
        (meta / "episodes").mkdir()
        pd.DataFrame(entries).to_parquet(meta / "episodes/file-000.parquet")
        pd.DataFrame({"task_index": [0, 1]}, index=list(TASKS)).to_parquet(
            meta / "tasks.parquet"
        )
    else:
        (meta / "tasks.jsonl").write_text("\n".join(
            json.dumps({"task_index": number, "task": task})
            for number, task in enumerate(TASKS)
        ), encoding="utf-8")
    write_info(root, version, {
        "observation.state": {"dtype": "float32", "shape": [2],
                              "names": ["x.pos", "y.pos"]},
        "action": {"dtype": "float32", "shape": [2],
                   "names": {"motors": ["dx", "dy"]}},
        **{key: {"dtype": store, "shape": [*SIZE, 3],
                 "names": ["height", "width", "channel"]}
           for key in keys.values()},
        "next.done": {"dtype": "bool", "shape": [1], "names": None},
    })

    return root


def write_info(root: Path, version: str, features: dict) -> None:
    """
    形の説明 (meta/info.json) を書く関数

    Parameters
    ----------
    root: Path
        フォルダ
    version: str
        形のバージョン
    features: dict
        記録の一覧

    Returns
    ----------
    None
    """
    place = "{video_key}/chunk-{chunk_index:03d}/file-{file_index:03d}" if (
        version.startswith("v3")
    ) else "chunk-{episode_chunk:03d}/{video_key}/episode_{episode_index:06d}"
    (root / "meta/info.json").write_text(json.dumps({
        "codebase_version": version, "fps": FPS, "chunks_size": 1000,
        "video_path": f"videos/{place}.mp4", "features": features,
    }), encoding="utf-8")


def check_scenes(root: Path, frame: pd.DataFrame) -> None:
    """
    前後に飛んで読んでも, どの行にも行の時刻の画像が付くことを確かめる関数

    Parameters
    ----------
    root: Path
        フォルダ
    frame: pd.DataFrame
        読み込んだ表

    Returns
    ----------
    None
    """
    for index in np.random.default_rng(0).permutation(len(frame)):
        row = frame.iloc[index]
        for camera in CAMERAS:
            image = read_image(root / row[f"camera_{camera}"])
            wanted = scene(row["episode"], row["frame"], camera)
            # 動画は圧縮で少し変わる
            assert image.shape == wanted.shape
            assert abs(image.astype(int) - wanted).mean() < 5


@pytest.mark.parametrize("version", ["v3.0", "v2.1"])
@pytest.mark.parametrize("store", ["image", "video"])
def test_rows_are_time_steps(
    tmp_path: Path, version: str, store: str
) -> None:
    """
    1 行が 1 時刻になり, どのカメラも同じ時刻の画像を指すことを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    version: str
        形のバージョン
    store: str
        画像の持ち方

    Returns
    ----------
    None
    """
    root = write_records(tmp_path / "records", version, store)
    assert detect(root)[0]["loader"] == "lerobot"
    data = load_data(root)
    frame = data.frame
    assert data.kind == "image" and len(frame) == EPISODES * STEPS
    assert frame["episode"].tolist() == sorted(frame["episode"])
    assert frame["frame"].tolist() == list(range(STEPS)) * EPISODES
    assert frame["task"].tolist()[::STEPS] == list(TASKS) * 3
    assert (frame["state_x.pos"] == frame["episode"]).all()
    assert (frame["state_y.pos"] == frame["frame"]).all()
    assert (frame["action_dy"] == -frame["frame"]).all()
    assert set(frame["width"]) == {SIZE[1]}

    check_scenes(root, frame)
    assert (data.load_item(3) == read_image(
        root / frame["camera_top"].iloc[3]
    )).all()


def test_actions_stay_in_episode(tmp_path: Path) -> None:
    """
    まとめた行動に次の実演の行動が混ざらず, 終わりの扱いを選べることを
    確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    root = write_records(tmp_path / "records")
    frame = load_data(root, chunk="3").frame
    names = [f"action_{step}_dy" for step in range(3)]
    assert (frame.filter(like="dx").round().T == frame["episode"]).all(
        axis=None
    )
    assert frame.query("frame == 4")[names].to_numpy().tolist() == [
        [-4, -5, -6]
    ] * EPISODES
    assert frame.query("frame == 8")[names].to_numpy().tolist() == [
        [-8, -9, -9]
    ] * EPISODES

    # 足りない行を除く場合と, 行を間引く場合 (行動は元の間隔のまま)
    dropped = load_data(root, chunk=3, episode_end="drop").frame
    assert dropped["frame"].max() == STEPS - 3
    thinned = load_data(root, chunk=3, every="4").frame
    assert thinned["frame"].tolist() == [0, 4, 8] * EPISODES
    assert thinned[names].iloc[1].tolist() == [-4, -5, -6]


@pytest.mark.parametrize("store", ["image", "video"])
def test_last_picture_becomes_goal(tmp_path: Path, store: str) -> None:
    """
    選んだカメラの実演の最後の写真だけを, 同じ実演の全ての行に付け, 学習用の配列
    まで書き出せることを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    store: str
        画像の持ち方

    Returns
    ----------
    None
    """
    root = write_records(tmp_path / "records", store=store)
    plain = load_data(root)
    data = load_data(root, goal="wrist", every=2)
    frame, record = data.frame, data.source["demonstrations"]
    assert record["goals"] == {"camera_goal": "camera_wrist"}
    assert record["cameras"] == ["camera_top", "camera_wrist", "camera_goal"]

    # 選ばなければ何も変わらず, 選んでも, 足すのは 1 列だけ
    assert plain.source["demonstrations"]["goals"] == {}
    assert "camera_goal" not in plain.frame
    assert plain.frame.query("frame % 2 == 0").reset_index(drop=True).equals(
        frame.drop(columns="camera_goal")
    )

    # 写真を写さずに, 間引いた後の表に無い, 最後の行の写真を指す
    last = plain.frame.query(f"frame == {STEPS - 1}")["camera_wrist"]
    assert frame["camera_goal"].tolist() == np.repeat(
        last.to_numpy(), STEPS // 2
    ).tolist()

    recipe = demonstration_recipe(data)
    assert "camera_goal" in [item["name"] for item in recipe["materials"]]
    export_dataset(data, recipe, tmp_path / "out")
    materials = load_dataset(tmp_path / "out").materials("train")
    assert materials["camera_goal"].shape == materials["camera_wrist"].shape
    [told] = [item for item in profile(data)["findings"]
              if item["code"] == "goal_pictures"]
    assert "ロボットが目標の動作を終えた姿の写真を渡して" in told["message"]
    assert "camera_wrist の写真" in told["message"]


def test_goal_of_lost_picture(tmp_path: Path) -> None:
    """
    最後の行の写真が無い実演では, 写真のある一番後ろの行を目標にし, 別の実演の写真
    を使わないことを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    places = pd.Series(["a0", "a1", None, None, "b1", None, None])
    episode = pd.Series([0, 0, 0, 1, 1, 2, 2])
    lasts = last_places(places, episode)
    assert lasts[:5].tolist() == ["a1"] * 3 + ["b1"] * 2
    assert pd.isna(lasts[5:]).all()


def test_draft_is_exported(tmp_path: Path) -> None:
    """
    分析が返すレシピの下書きのまま, 実演ごとに分けて書き出せることを
    確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    data = load_data(write_records(tmp_path / "records"), chunk=2)
    result = profile(data)
    found = result["demonstrations"]
    assert found["episodes"] == EPISODES and found["length"]["max"] == STEPS
    assert {item["task"]: item["episodes"] for item in found["tasks"]} == (
        dict.fromkeys(TASKS, 3)
    )
    assert [item["code"] for item in result["findings"]] == ["unused_features"]
    assert demonstration_recipe(data) == found["recommended"]

    # 入力は 1 台目の画像, 状態, 2 台目の画像と指示の文, 正解は 2 歩の行動.
    # 状態が行動とほぼ同じ値でも, 正解の言い換えとは言わない
    info = export_dataset(data, found["recommended"], tmp_path / "set")
    assert info["notes"] == []
    assert info["targets"] == [
        "action_0_dx", "action_0_dy", "action_1_dx", "action_1_dy"
    ]
    assert info["source"]["demonstrations"]["action"] == {
        "names": ["dx", "dy"], "steps": 2
    }
    shapes = {item["name"]: item["shape"][1:]
              for item in model_inputs(tmp_path / "set")["inputs"]}
    length = shapes.pop("instruction")
    assert shapes == {"x": [3, *SIZE], "robot_state": [2],
                      "camera_wrist": [3, *SIZE]}
    assert len(length) == 1

    # 同じ実演は 1 つの分割だけに入る
    dataset = load_dataset(tmp_path / "set")
    kept = [set(dataset.frames[name]["action_0_dx"].round())
            for name in ("train", "valid", "test")]
    assert [len(episodes) for episodes in kept] == [4, 1, 1]
    assert len(set.union(*kept)) == EPISODES

    # 足した入力データの新しい 1 件も, 同じ場所の書き方で読める
    place = data.frame["camera_wrist"].iloc[0]
    assert dataset.transform_material(
        "camera_wrist", place, data.source
    ).shape == (3, *SIZE)


@pytest.mark.parametrize("cameras", ["", "none"])
@pytest.mark.parametrize("listed", [False, True])
def test_single_action(tmp_path: Path, listed: bool, cameras: str) -> None:
    """
    行動が 1 個だけの記録も, 初めの設定と下書きのまま書き出して読み直せる
    ことを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    listed: bool
        行動を長さ 1 の配列で持つか. LeRobot は, 形が (1,) の記録を値 1 つで
        保存する
    cameras: str
        使うカメラ (空なら全て)

    Returns
    ----------
    None
    """
    root = write_records(tmp_path / "records")
    for file in (root / "data").rglob("*.parquet"):
        table = pd.read_parquet(file)
        table["action"] = [value[:1] if listed else value[0]
                           for value in table["action"]]
        table.to_parquet(file, index=False)
    info = json.loads((root / "meta/info.json").read_text(encoding="utf-8"))
    write_info(root, "v3.0", {**info["features"], "action": {
        "dtype": "float32", "shape": [1], "names": ["angle"]
    }})
    data = load_data(root, cameras=cameras)
    assert data.kind == ("table" if cameras else "image")
    recipe = profile(data)["demonstrations"]["recommended"]
    assert recipe["targets"] == ["action_angle"]

    # 正解は列 1 つの回帰と同じ形で, 歩ごとの行動に戻す記録も残る
    info = export_dataset(data, recipe, tmp_path / "set")
    assert info["target"] == "action_angle" and "targets" not in info
    assert info["source"]["demonstrations"]["action"] == {
        "names": ["angle"], "steps": 1
    }
    dataset = load_dataset(tmp_path / "set")
    assert dataset.targets == ["action_angle"]
    assert model_inputs(tmp_path / "set")["outputs"] == 1
    truths = [dataset.arrays(name)[1] for name in ("train", "valid", "test")]
    assert [truth.shape for truth in truths] == [(40,), (10,), (10,)]
    assert np.allclose(
        np.sort(np.concatenate(truths)),
        np.sort(data.frame["action_angle"].to_numpy())
    )


def test_split_inside_episode_is_noted(tmp_path: Path) -> None:
    """
    実演ごとでない分割にすると, 注意が出ることを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    data = load_data(write_records(tmp_path / "records"))
    recipe = profile(data)["demonstrations"]["recommended"]
    recipe["split"] = {"method": "random", "valid": 0.3, "seed": 0}
    notes = prepare(data, recipe, read_items=False).notes
    assert len(notes) == 1 and "本の実演の行が" in notes[0]


def test_state_only(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """
    動画を読むライブラリが無ければ直し方を伝えて止まり, カメラを使わなければ
    状態だけの表として進めることを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    monkeypatch: pytest.MonkeyPatch
        ライブラリが無い状態を作る

    Returns
    ----------
    None
    """
    root = write_records(tmp_path / "records", store="video", cameras=())
    info = json.loads((root / "meta/info.json").read_text(encoding="utf-8"))
    write_info(root, "v3.0", {**info["features"], "observation.image": {
        "dtype": "video", "shape": [*SIZE, 3], "names": None
    }})
    monkeypatch.setitem(sys.modules, "av", None)
    with pytest.raises(ImportError, match=r"pip install av.*none"):
        load_data(root)
    data = load_data(root, cameras="none")
    assert data.kind == "table"

    # 実演の番号や時刻は, 学習に使う列に入れない
    recipe = profile(data)["demonstrations"]["recommended"]
    prepared = prepare(data, recipe)
    assert prepared.features == ["state_x.pos", "state_y.pos"]


def test_outcomes_are_kept(tmp_path: Path) -> None:
    """
    報酬と成功の記録は, 実演と時刻の順に表の列として残り, 実演をまねる下書きの
    入力にも正解にも入らないことを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    root = write_records(tmp_path / "records", cameras=())
    for file in (root / "data").rglob("*.parquet"):
        table = pd.read_parquet(file)
        table["next.reward"] = table["episode_index"] - table["frame_index"]
        table["next.success"] = table["frame_index"] > 2
        table.to_parquet(file, index=False)
    info = json.loads((root / "meta/info.json").read_text(encoding="utf-8"))
    one = {"shape": [1], "names": None}
    write_info(root, "v3.0", {
        **info["features"], "next.reward": {"dtype": "float32", **one},
        "next.success": {"dtype": "bool", **one}
    })
    data = load_data(root, chunk=2, every=2)
    frame = data.frame
    assert frame["reward"].tolist() == (
        frame["episode"] - frame["frame"]
    ).tolist()
    assert frame["success"].tolist() == (
        frame["frame"] > 2
    ).astype(float).tolist()
    found = data.source["demonstrations"]
    assert found["outcomes"] == ["reward", "success"]
    assert found["unused"] == ["next.done"]
    prepared = prepare(data, demonstration_recipe(data))
    assert prepared.features == ["state_x.pos", "state_y.pos"]

    # 報酬の無い記録と, 1 行にいくつもの報酬がある記録では, 列を足さない
    write_info(root, "v3.0", {**info["features"], "next.reward": {
        "dtype": "float32", "shape": [2], "names": None
    }})
    data = load_data(root)
    assert "reward" not in data.frame
    assert data.source["demonstrations"]["outcomes"] == []


@pytest.mark.parametrize("chunk", [1, 2])
def test_infinite_values_become_missing(tmp_path: Path, chunk: int) -> None:
    """
    測れなかった行の無限大は欠けた値になり, 行の数と列を気付きで伝え, 欠損の手
    順で除けることを確かめる関数. 整数の列は型も値も変えない

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    chunk: int
        まとめる行動の歩数

    Returns
    ----------
    None
    """
    root = write_records(tmp_path / "records", cameras=())
    measured = load_data(root, chunk=chunk)
    assert measured.source["demonstrations"]["infinite"] == {
        "rows": 0, "columns": []
    }
    for file in (root / "data").rglob("*.parquet"):
        table = pd.read_parquet(file)
        first = table["episode_index"] == 1
        table["observation.state"] = [
            [state[0], -np.inf if lost else state[1]] for state, lost in zip(
                table["observation.state"], first & (table["frame_index"] == 5)
            )
        ]
        table["action"] = [
            [np.inf if lost else action[0], action[1]] for action, lost in zip(
                table["action"], first & (table["frame_index"] == 3)
            )
        ]
        table["next.reward"] = table["frame_index"]
        table.to_parquet(file, index=False)
    info = json.loads((root / "meta/info.json").read_text(encoding="utf-8"))
    write_info(root, "v3.0", {**info["features"], "next.reward": {
        "dtype": "int64", "shape": [1], "names": None
    }})
    data = load_data(root, chunk=chunk)
    frame, targets = data.frame, demonstration_recipe(data)["targets"]
    lost = frame.isna()
    assert not np.isinf(frame.select_dtypes("number")).any(axis=None)
    place = frame["episode"] * 100 + frame["frame"]
    assert place[lost["state_y.pos"]].tolist() == [105]

    # まとめた行動では, 同じ行動が 1 つ前の行の 2 歩目にも入る
    names = [name for name in targets if name.endswith("dx")]
    assert [place[lost[name]].tolist() for name in names] == [
        [103], [102]
    ][:chunk]
    assert lost.to_numpy().sum() == 1 + chunk
    assert frame["reward"].dtype == np.int64
    assert frame["state_y.pos"].dtype == measured.frame["state_y.pos"].dtype

    # 気付きの行の数は, 記録の行で数える
    result = profile(data)
    found = [item for item in result["findings"]
             if item["code"] == "infinite_values"]
    assert result["demonstrations"]["infinite"] == {"rows": 2, "columns": [
        "state_y.pos", *names
    ]}
    assert found[0]["columns"] == ["state_y.pos", *names]
    assert "2 行" in found[0]["message"]
    assert "「欠損のある行の削除」の手順で" in found[0]["message"]

    # 勧めたとおり, 前後の行を並べた後に除くと, 離れた行はつながらない
    prepared = prepare(data, {
        "format_version": 1, "task": "none", "split": {"method": "none"},
        "steps": [
            {"op": "neighbor_rows", "columns": ["state_y.pos"],
             "offsets": [1], "by": ["episode"]},
            {"op": "drop_missing",
             "columns": ["state_y.pos", "state_y.pos_next1", *names]}
        ]
    })
    pairs = pd.concat(prepared.frames.values())
    steps = pairs["state_y.pos_next1"] - pairs["state_y.pos"]
    assert np.isfinite(steps).all() and (steps == 1).all()


def test_unreadable_videos(tmp_path: Path) -> None:
    """
    動画の無い実演を除いて知らせ, 全て無ければ止まることを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    root = write_records(tmp_path / "records", store="video")
    videos = root / "videos/observation.images.wrist/chunk-000"
    (videos / "file-001.mp4").write_text("version https://git-lfs", "utf-8")
    data = load_data(root)
    assert set(data.frame["episode"]) == {0, 1, 2, 3}
    codes = [item["code"] for item in profile(data)["findings"]]
    assert "missing_frames" in codes
    (videos / "file-000.mp4").unlink()
    with pytest.raises(ValueError, match="カメラの画像のある行がありません"):
        load_data(root)
    assert set(load_data(root, cameras="top").frame["episode"]) == set(
        range(EPISODES)
    )


@pytest.mark.parametrize("video, rows, codes", [
    # コマと行の数が同じなら, 初めの時刻や fps が違っても順に合わせる
    ({"start": 1}, 10, ["video_times"]),
    ({"rate": 9}, 10, ["video_times"]),
    # 数が違うなら, 時刻の同じコマだけを使い, 近くの違うコマは使わない
    ({"skip": (4,)}, 9, ["missing_frames", "video_counts"]),
    ({"skip": (7, 8, 9)}, 7, ["missing_frames", "video_counts"]),
    # 数も時刻も違えば, どのコマがどの行か決められない
    ({"start": 1, "skip": (9,)}, 0, ["missing_frames"]),
    ({"rate": 9, "skip": (9,)}, 0, ["missing_frames"]),
])
def test_wrong_time_is_never_used(
    tmp_path: Path, video: dict[str, Any], rows: int, codes: list[str]
) -> None:
    """
    記録と時刻の合わない動画でも, 違う時刻の画像が行に付かず, 気付きが出る
    ことを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    video: dict[str, Any]
        動画の書き方 (write_video の引数)
    rows: int
        残る行の数
    codes: list[str]
        出る気付き

    Returns
    ----------
    None
    """
    root = write_records(tmp_path / "records", "v2.1", "video")
    write_video(
        root / "videos/chunk-000/observation.images.top/episode_000001.mp4",
        [scene(1, step, "top") for step in range(STEPS)], **video
    )
    data = load_data(root, chunk=2)
    frame = data.frame
    assert (frame["episode"] == 1).sum() == rows
    assert len(frame) == (EPISODES - 1) * STEPS + rows
    check_scenes(root, frame)

    # 除いた行があっても, まとめる行動は元の記録の並び
    ahead = np.minimum(frame["frame"] + 1, STEPS - 1)
    assert (frame["action_1_dy"] == -ahead).all()
    found = [item["code"] for item in profile(data)["findings"]]
    assert found == [*codes, "unused_features"]


@pytest.mark.parametrize("change", ["no column", "empty", "same"])
def test_unknown_episode_start(tmp_path: Path, change: str) -> None:
    """
    動画の中で実演が始まる時刻が分からなければ, 理由を伝えて止まることを
    確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    change: str
        始まりの時刻の列の変え方 (無い, 空, 全て同じ)

    Returns
    ----------
    None
    """
    root = write_records(tmp_path / "records", store="video")
    file = root / "meta/episodes/file-000.parquet"
    entries = pd.read_parquet(file)
    column = "videos/observation.images.top/from_timestamp"
    entries[column] = 0.0 if change == "same" else np.nan
    if change == "no column":
        entries = entries.drop(columns=column)
    entries.to_parquet(file)
    with pytest.raises(ValueError, match="始まる時刻|決められません"):
        load_data(root)


def test_outside_file_is_refused(tmp_path: Path) -> None:
    """
    フォルダの外を指すファイルを読まないことを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    root = write_records(tmp_path / "records")
    file = root / "data/chunk-000/file-000.parquet"
    shutil.move(file, tmp_path / "outside.parquet")
    file.symlink_to(tmp_path / "outside.parquet")
    with pytest.raises(ValueError, match="フォルダの外"):
        load_data(root)


@pytest.mark.parametrize("options, message", [
    ({"chunk": "0"}, "まとめて出す行動の歩数"),
    ({"chunk": 1001}, "1000 以下"),
    ({"every": "x"}, "何行おきに使うか"),
    ({"episode_end": "zero"}, "repeat"),
    ({"cameras": "side"}, "top、wrist"),
    ({"goal": "side"}, "「目標の写真にするカメラ」は、top、wrist から"),
    ({"goal": "top", "cameras": "wrist"}, "top は、使うカメラの中にありません"),
    ({"goal": "top", "cameras": "none"}, "使うカメラが無い"),
    ({"chunk": 11, "episode_end": "drop"}, "11 歩の行動がそろう"),
])
def test_settings_are_checked(
    tmp_path: Path, options: dict[str, Any], message: str
) -> None:
    """
    合わない読み込みの設定で, 直し方を伝えて止まることを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    options: dict[str, Any]
        読み込みの設定
    message: str
        エラーの文に入る文字

    Returns
    ----------
    None
    """
    root = write_records(tmp_path / "records")
    with pytest.raises(ValueError, match=message):
        load_data(root, **options)


def test_unknown_forms(tmp_path: Path) -> None:
    """
    行動の無い記録と古い形を, 理由を伝えて断ることを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    (tmp_path / "meta").mkdir()
    write_info(tmp_path, "v3.0", {})
    with pytest.raises(ValueError, match="行動の記録"):
        load_data(tmp_path)
    write_info(tmp_path, "v1.6", {})
    with pytest.raises(ValueError, match="v1.6"):
        load_data(tmp_path)


def test_frame_places(tmp_path: Path) -> None:
    """
    コマを指す場所だけを分け, 名前に # のある画像はそのまま読むことを
    確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    video = frame_of(video_frame("a/b.mp4", 1.5))
    cell = frame_of(cell_frame("a/b.parquet", "観測.x&row=1", 12))
    assert (video.file, video.seconds) == (Path("a/b.mp4"), 1.5)
    assert (cell.column, cell.row) == ("観測.x&row=1", 12)
    image = tmp_path / "a#t=1.png"
    Image.fromarray(scene(0, 0, "top")).save(image)
    assert frame_of(image) is None
    assert read_image(image).shape == (*SIZE, 3)


def painted(kind: str, episode: int, step: int) -> bytes:
    """
    数を書いた画像か, 色の 16 ビットの画像のファイルの中身を作る関数

    Parameters
    ----------
    kind: str
        mm (ミリメートルの深度), full (0 から 65,535 の全体を使う白黒の写真),
        color (色ごとに 16 ビットの写真), meters (メートルの深度), whole (32 ビッ
        トの整数で書いたミリメートルの深度), steady (最も遠い所がほとんど同じメー
        トルの深度), unit (0 から 1 の白黒の写真)
    episode: int
        実演の番号
    step: int
        実演の中の番号

    Returns
    ----------
    content: bytes
        PNG (32 ビットの画像は TIFF)
    """
    height, width = SIZE
    slope = np.linspace(0, 1, height * width).reshape(SIZE)
    stream = io.BytesIO()
    if kind == "color":
        # Pillow は色の 16 ビットを書けないので, 1 行ごとに 0 (加工なし) を付けて
        # PNG の形に並べる
        pixels = np.repeat(slope[..., None] * 3000, 3, axis=2).astype(">u2")
        lines = b"".join(b"\0" + line.tobytes() for line in pixels)
        stream.write(b"\x89PNG\r\n\x1a\n")
        for name, body in (
            (b"IHDR", struct.pack(">IIBBBBB", width, height, 16, 2, 0, 0, 0)),
            (b"IDAT", zlib.compress(lines)), (b"IEND", b"")
        ):
            stream.write(struct.pack(">I", len(body)) + name + body)
            stream.write(struct.pack(">I", zlib.crc32(name + body)))
        content = stream.getvalue()
        return content
    if kind in ("mm", "full"):
        # 台は 1.5 m 先, 物は 0.7 m から 40 mm ずつ遠い
        depth = np.full(SIZE, 1500.0)
        depth[4:20, step:step + 16] = 700 + 40 * episode
        pixels = (depth if kind == "mm" else slope * 65535).astype(np.uint16)
        Image.fromarray(pixels).save(stream, "PNG")
    else:
        # 行の番号ごとの, 最も遠い所の値の増え方
        far, grow = {"meters": (1.5, 0.1), "whole": (1500, 100),
                     "steady": (1.5, 0.001), "unit": (1.0, 0.0)}[kind]
        Image.fromarray((slope * (far + grow * step)).astype(
            np.int32 if kind == "whole" else np.float32
        )).save(stream, "TIFF")
    content = stream.getvalue()

    return content


@pytest.mark.parametrize("kind, camera, told", [
    ("mm", "wrist", "0 でない値は 700 から 1,500 で、7 種類の値が 3 種類の"),
    ("mm", "top", "0 でない値は 700 から 1,500 で、7 種類の値が 3 種類の"),
    ("meters", "wrist", "最も大きい値が 1.5 から 2 まで違う"),
    ("whole", "wrist", "最も大きい値が 1,500 から 2,000 まで違う"),
    ("full", "wrist", None), ("unit", "wrist", None), ("color", "wrist", None),
    ("mark", "wrist", None), ("steady", "wrist", None),
])
def test_coarse_depth_is_told(
    tmp_path: Path, kind: str, camera: str, told: Optional[str]
) -> None:
    """
    深度の印の無い, 数を書いた画像のカメラが, 粗い値になることだけを, 1 度だけ伝
    えることを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    kind: str
        画像の種類 (mark は, 深度の印の付いた mm. 距離のまま使う)
    camera: str
        その画像にするカメラ
    told: Optional[str]
        伝える文の一部. 伝えないなら None

    Returns
    ----------
    None
    """
    root = write_records(tmp_path / "records")
    key = f"observation.images.{camera}"
    for file in sorted((root / "data").rglob("*.parquet")):
        table = pd.read_parquet(file)
        table[key] = [
            {"bytes": painted("mm" if kind == "mark" else kind, *place),
             "path": None}
            for place in zip(table["episode_index"], table["frame_index"])
        ]
        table.to_parquet(file, index=False)
    if kind == "mark":
        path = root / "meta/info.json"
        info = json.loads(path.read_text(encoding="utf-8"))
        info["features"][key]["info"] = {"is_depth_map": True}
        path.write_text(json.dumps(info), encoding="utf-8")
    findings = [
        item for item in profile(load_data(root))["findings"]
        if f"camera_{camera}" in item["columns"] or camera in item["message"]
    ]
    codes = [item["code"] for item in findings]
    if told is None:
        assert codes == (["depth_camera"] if kind == "mark" else [])
        return
    assert codes == ["camera_numbers"]
    assert findings[0]["severity"] == "warning"
    message = findings[0]["message"]
    assert message.startswith(f"camera_{camera} は、1 色の 16 ビットか 32 ビ")
    assert told in message and "「使うカメラ」から外して" in message
    assert '"is_depth_map": true を書き足すと' in message


def distances(episode: int, step: int) -> np.ndarray:
    """
    深度のカメラから見た, 台と物の距離を作る関数

    Parameters
    ----------
    episode: int
        実演の番号
    step: int
        実演の中の番号

    Returns
    ----------
    depth: np.ndarray
        ミリメートルの距離. 左上と, 物の右の端は, 測れなかった所の 0
    """
    depth = np.full(SIZE, 1500.0)
    depth[4:20, step:step + 16] = 700 + 40 * episode
    depth[4:20, step + 16] = 0
    depth[:3, :5] = 0

    return depth


def write_depth_camera(root: Path, store: str, key: str) -> None:
    """
    記録のカメラの 1 つを, 深度のカメラに書き直す関数

    Parameters
    ----------
    root: Path
        write_records で作ったフォルダ (v3)
    store: str
        深度の持ち方 (mm と meters は parquet の中の画像, gray は 8 ビットの写真.
        log と linear は 12 ビットの動画)
    key: str
        カメラの記録の名前

    Returns
    ----------
    None
    """
    info = json.loads((root / "meta/info.json").read_text(encoding="utf-8"))
    feature = {"dtype": "image", "shape": [*SIZE, 1], "names": None,
               "info": {"is_depth_map": True}}
    for number, file in enumerate(sorted((root / "data").rglob("*.parquet"))):
        table = pd.read_parquet(file).sort_values(
            ["episode_index", "frame_index"]
        )
        found = [distances(*place) for place in zip(
            table["episode_index"], table["frame_index"]
        )]
        if store in RANGES:
            low, high, shift, log = RANGES[store]
            write_codes(
                root / f"videos/{key}/chunk-000/file-{number:03d}.mp4",
                [depth_codes(depth, RANGES[store]) for depth in found]
            )
            feature.update({"dtype": "video", "info": {
                "is_depth_map": True, "video.pix_fmt": "gray12le",
                "video.depth_min": low, "video.depth_max": high,
                "video.shift": shift, "video.use_log": log,
            }})
            table = table.drop(columns=[key])
        else:
            cells = []
            for depth in found:
                stream = io.BytesIO()
                pixels = {"mm": depth.astype(np.uint16),
                          "meters": (depth / 1000).astype(np.float32),
                          "gray": (depth / 10).astype(np.uint8)}[store]
                Image.fromarray(pixels).save(
                    stream, "TIFF" if store == "meters" else "PNG"
                )
                cells.append({"bytes": stream.getvalue(), "path": None})
            table[key] = cells
        table.to_parquet(file, index=False)
    info["features"][key] = feature
    (root / "meta/info.json").write_text(json.dumps(info), encoding="utf-8")


def depth_codes(depth: np.ndarray, how: DepthRange) -> np.ndarray:
    """
    距離を, LeRobot の決まりで 12 ビットの番号にする関数

    Parameters
    ----------
    depth: np.ndarray
        ミリメートルの距離
    how: DepthRange
        番号の決め方

    Returns
    ----------
    codes: np.ndarray
        uint16 の番号 (範囲の外は, 端の番号)
    """
    ends = np.array([how.low, how.high])
    values = np.clip(depth / 1000, *ends)
    if how.log:
        ends, values = np.log(ends + how.shift), np.log(values + how.shift)
    codes = np.round((values - ends[0]) / (ends[1] - ends[0]) * DEPTH_LAST)
    codes = codes.astype(np.uint16)

    return codes


def write_codes(path: Path, codes: list) -> None:
    """
    番号を, 12 ビットの動画に, 値を変えずに書く関数

    Parameters
    ----------
    path: Path
        書く場所
    codes: list
        コマごとの (高さ, 幅) の番号

    Returns
    ----------
    None
    """
    av = pytest.importorskip("av")
    path.parent.mkdir(parents=True, exist_ok=True)
    with av.open(str(path), "w") as container:
        stream = container.add_stream("libx265", rate=FPS, options={
            "x265-params": "lossless=1:log-level=none"
        })
        codec = stream.codec_context
        codec.height, codec.width = SIZE
        codec.pix_fmt = "gray12le"
        for number, image in enumerate(codes):
            frame = av.VideoFrame(SIZE[1], SIZE[0], "gray12le")
            plane = frame.planes[0]
            lines = np.zeros((SIZE[0], plane.line_size // 2), dtype="<u2")
            lines[:, :SIZE[1]] = image
            plane.update(lines.tobytes())
            frame.pts = number
            for packet in stream.encode(frame):
                container.mux(packet)
        for packet in stream.encode():
            container.mux(packet)


@pytest.mark.parametrize("store", ["mm", "meters", "log", "linear"])
def test_depth_camera_is_used(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, store: str
) -> None:
    """
    深度の印のあるカメラが, どの持ち方でも, 測れなかった所を埋めたメートルの距離に
    なり, 新しい 16 ビットの写真からも同じ値になることを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    monkeypatch: pytest.MonkeyPatch
        下書きの大きさの差し替え
    store: str
        深度の持ち方

    Returns
    ----------
    None
    """
    monkeypatch.setattr("ml_eda.demonstrations.SHORT_SIDE", 16)
    root = write_records(tmp_path / "records")
    write_depth_camera(root, store, "observation.images.wrist")
    data = load_data(root)
    found = profile(data)
    recipe = demonstration_recipe(data)
    [steps] = [item["item_steps"] for item in recipe["materials"]
               if item["name"] == "camera_wrist"]
    assert steps[0]["fill"] == "near" and steps[1] == {
        "op": "resize", "width": 24, "height": 16, "method": "mean"
    }
    assert steps[0].get("scale") == (None if store == "meters" else 0.001)
    assert recipe["item_steps"][1:] == [{"op": "rgb"}, {"op": "normalize"}]

    # 単位の分からない画像だけは, 決めた単位を注意で伝える
    [told] = [item for item in found["findings"]
              if item["code"] == "depth_camera"]
    assert "0.70 から 1.50 m" in told["message"], told["message"]
    assert "測れていません" in told["message"]
    known = store in RANGES
    assert told["severity"] == ("info" if known else "warning")
    assert ("単位は記録に書いていない" in told["message"]) != known
    assert "camera_numbers" not in [item["code"]
                                    for item in found["findings"]]

    # 書き出した値. 動画の番号の間隔は, この距離では 1.5 mm より狭い
    export_dataset(data, recipe, tmp_path / "out")
    dataset = load_dataset(tmp_path / "out")
    values = dataset.materials("train")["camera_wrist"]
    assert values.shape[1:] == (1, 16, 24) and values.dtype == np.float32
    assert 0.699 <= values.min() and values.max() <= 1.501
    dx, dy = dataset.frames["train"][["action_dx", "action_dy"]].iloc[0]
    depth = distances(int(dx), int(-dy))
    fresh = tmp_path / f"new.{'tif' if store == 'meters' else 'png'}"
    Image.fromarray(
        (depth / 1000).astype(np.float32) if store == "meters" else
        depth.astype(np.uint16)
    ).save(fresh)
    made = dataset.transform_material(
        "camera_wrist", fresh.name, {"root": str(tmp_path)}
    )
    assert made.shape == (1, 16, 24)
    assert np.abs(values[0] - made).max() < 0.0015


def test_other_depth_cameras(tmp_path: Path) -> None:
    """
    8 ビットの写真にした深度は写真として使い, 距離に戻せない深度の動画は今までどお
    り使わず, 目標の写真にした深度は同じ手順になることを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    key = "observation.images.wrist"
    root = write_records(tmp_path / "gray")
    write_depth_camera(root, "gray", key)
    data = load_data(root)
    assert data.source["demonstrations"]["depths"] == {}
    recipe = demonstration_recipe(data)
    assert {"op": "rgb"} in recipe["materials"][1]["item_steps"]

    root = write_records(tmp_path / "goal")
    write_depth_camera(root, "mm", key)
    data = load_data(root, cameras="wrist", goal="wrist")
    recipe = demonstration_recipe(data)
    assert recipe["materials"][1]["name"] == "camera_goal"
    assert recipe["materials"][1]["item_steps"] == recipe["item_steps"]
    assert recipe["item_steps"][0]["op"] == "raw_values"
    codes = [item["code"] for item in profile(data)["findings"]]
    assert codes.count("depth_camera") == 1

    # 範囲を書いていない動画と, 範囲がおかしい動画
    path = root / "meta/info.json"
    for lost in ({}, {"video.pix_fmt": "gray12le"}, {
        "video.pix_fmt": "gray12le", "video.depth_min": 2.0,
        "video.depth_max": 1.0, "video.shift": 3.5
    }):
        info = json.loads(path.read_text(encoding="utf-8"))
        info["features"][key].update(
            dtype="video", info={"is_depth_map": True, **lost}
        )
        path.write_text(json.dumps(info), encoding="utf-8")
        record = load_data(root).source["demonstrations"]
        assert record["cameras"] == ["camera_top"]
        assert key in record["unused"]


def test_depth_frame_places(tmp_path: Path) -> None:
    """
    深度の動画のコマを指す文字が元の値に戻り, 8 ビットの動画を深度として読むと止ま
    ることを確かめる関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    for how in RANGES.values():
        frame = frame_of(video_frame("a/b.mp4", 1.25, how))
        assert frame is not None and frame.file == Path("a/b.mp4")
        assert (frame.seconds, frame.depth) == (1.25, how)
    with pytest.raises(ValueError, match="範囲を読めません"):
        frame_of("b.mp4#t=1.0&depth=0.01,10")

    place = tmp_path / "plain.mp4"
    write_video(place, [scene(0, step, "top") for step in range(3)])
    with pytest.raises(ValueError, match="12 ビットで記録されていない"):
        read_image(Path(video_frame(str(place), 0.0, RANGES["log"])))


def test_draft_values() -> None:
    """
    下書きの画像の大きさと, 実演が少ないときの割合を確かめる関数

    Parameters
    ----------
    None

    Returns
    ----------
    None
    """
    assert draft_size(640, 480) == (128, 96)
    assert draft_size(480, 640) == (96, 128)
    assert draft_size(64, 48) == (64, 48)
    many = pd.Series(np.repeat(np.arange(20), 5))
    assert draft_ratios(many) == {"valid": 0.15, "test": 0.15}
    three = pd.Series([0, 0, 1, 1, 2, 2])
    assert draft_ratios(three) == {"valid": 0.34, "test": 0.34}
    assert draft_ratios(three[:4]) == {"valid": 0.5, "test": 0.0}
