"""
後の時刻の側と名前で分かる配列を, 並びの順だけで入力に選ばないことのテスト

HDF5 と, 名前の順に書いた .npz では, next_obs が obs より, temperature_end が
temperature_start より前に並ぶ
"""
from pathlib import Path

import numpy as np
import pytest

from ml_eda import load_data
from ml_eda.filepairs import front_names, guess_pairs, is_behind

# 前の側と後の側の名前
TURNS = (
    ("obs", "next_obs"), ("state", "next_image"), ("obs", "nextObs"),
    ("状態", "次の状態"), ("temperature_start", "temperature_end"),
    ("begin_pos", "end_pos"), ("initial_state", "final_state"),
    ("image_before", "image_after"), ("input_field", "output_field"),
    ("始めの形", "終わりの形"), ("前の形", "後の形"),
)

# 名前だけでは前と後が分からない組 (並びの初めを入力にする). 書く順
PLAIN = (
    ("depth", "rgb"), ("clean", "noisy"), ("high", "low"),
    ("edited", "original"), ("gt", "wave"), ("faces", "vertices"),
    ("nextile", "obs"), ("end_time", "start_pos"),
    ("run1_end", "run2_start"), ("backend", "frontstart"),
    ("end", "start_pos"), ("二次の応力", "変位"), ("2次の応力", "変位"),
    ("年次の気温", "降水量"), ("2次状態", "変位"), ("n次の応力", "変位"),
    ("2 次の応力", "変位"),
)

# 件の数と, 1 件の形
COUNT, SHAPE = 12, (6, 5)


def write(root: Path, names: tuple, way: str) -> Path:
    """
    名前ごとに値の違う配列を, 名前を並べた順に書き出す関数

    Parameters
    ----------
    root: Path
        一時ディレクトリ
    names: tuple
        配列の名前
    way: str
        whole (全ての件を並べた 1 つの .npz), runs (1 件ずつの .npz),
        folders (配列ごとのフォルダ), stacked (全ての件をまとめた .npy を配列ごと
        に並べたフォルダ) のどれか

    Returns
    ----------
    path: Path
        読む場所
    """
    values = np.random.default_rng(0)
    arrays = {name: values.normal(size=(COUNT, *SHAPE)).astype("float32")
              for name in names}
    if way == "whole":
        path = root / "log.npz"
        np.savez(path, **arrays)
        return path
    path = root / "log"
    path.mkdir()
    if way == "stacked":
        for name, value in arrays.items():
            np.save(path / f"{name}.npy", value)
        return path
    for index in range(COUNT):
        items = {name: value[index] for name, value in arrays.items()}
        if way == "runs":
            np.savez(path / f"{index:03}.npz", **items)
            continue
        for name, value in items.items():
            (path / name).mkdir(exist_ok=True)
            np.save(path / name / f"{index:03}.npy", value)

    return path


def input_of(path: Path, **options: str) -> str:
    """
    読んだデータの, 入力にした配列の名前を返す関数

    Parameters
    ----------
    path: Path
        write の結果
    options: str
        読み込みの設定

    Returns
    ----------
    name: str
        入力にした配列の名前
    """
    if path.is_file():
        source = load_data(path, "array_file", **options).source
        return source["arrays"]["input"]["name"]
    way = "stacked" if any(path.glob("*.npy")) else "pair"
    source = load_data(path, "array_folder", folders=way, **options).source

    return source["array_kinds"]["main"]


@pytest.mark.parametrize("names", TURNS)
@pytest.mark.parametrize("way", ["whole", "runs", "folders", "stacked"])
def test_front_is_input(tmp_path: Path, names: tuple, way: str) -> None:
    """
    後の側を先に書いても, 前の側を入力にすることを確認する関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    names: tuple
        前の側と後の側の名前
    way: str
        置き方

    Returns
    ----------
    None
    """
    assert input_of(write(tmp_path, names[::-1], way)) == names[0]


@pytest.mark.parametrize("names", PLAIN)
def test_first_is_input(tmp_path: Path, names: tuple) -> None:
    """
    前と後が名前で分からない組は, 先に書いた方を入力にすることを確認する関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    names: tuple
        書く順に並べた 2 つの名前

    Returns
    ----------
    None
    """
    assert input_of(write(tmp_path, names, "whole")) == names[0]


@pytest.mark.parametrize("way", ["whole", "runs"])
def test_chosen_turn_is_kept(tmp_path: Path, way: str) -> None:
    """
    前の側を正解に選べば, 後の側から求める読み方のままにすることを確認する関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    way: str
        置き方

    Returns
    ----------
    None
    """
    path = write(
        tmp_path, ("temperature_end", "temperature_start", "valve"), way
    )
    assert input_of(path) == "temperature_start"
    assert input_of(path, target="temperature_start") == "temperature_end"
    assert input_of(path, input="temperature_end") == "temperature_end"


def test_only_later_names(tmp_path: Path) -> None:
    """
    後の側の名前しか無ければ, 先に書いた方を入力にすることを確認する関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    names = ("next_image", "next_state")
    assert input_of(write(tmp_path, names, "whole")) == "next_image"
    assert front_names([*names]) == [*names]


@pytest.mark.parametrize("names", [
    ("temperature_start", "temperature_end"), ("image_start", "image_end"),
    ("input_start", "input_end"), ("photo", "next_image"),
])
def test_few_front_files(tmp_path: Path, names: tuple) -> None:
    """
    前の側のファイルが半分も無ければ, 入力にして残りの件を捨てないことを確認する関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    names: tuple
        前の側と後の側の名前

    Returns
    ----------
    None
    """
    path = write(tmp_path, (*names, "valve"), "folders")
    for index in range(2, COUNT):
        (path / names[0] / f"{index:03}.npy").unlink()
    data = load_data(path, "array_folder", folders="pair")
    assert data.source["array_kinds"]["main"] != names[0]
    assert len(data.frame) == COUNT


@pytest.mark.parametrize("shapes, options", [
    ({"next_obs": (12, 6, 5), "obs": (12, 6, 5), "zmesh": (8, 9, 2)},
     {"target": "obs"}),
    ({"next_obs": (12, 6, 5), "target": (12, 6, 5), "zmesh": (8, 9, 2)}, {}),
    ({"next_obs": (12, 6, 5), "zparams": (7, 3)}, {}),
    ({"next_obs": (12, 6, 5), "start_obs": (1, 6, 5)}, {}),
    ({"next_obs": (12, 6, 5), "obs_val": (12, 6, 5)}, {}),
    ({"next_obs": (12, 6, 5), "obs": (12, 30)}, {}),
])
def test_other_counts(tmp_path: Path, shapes: dict, options: dict) -> None:
    """
    件数の違う配列, 検証用の配列, 1 件を 1 列に並べた配列は, 後の側の代わりに入力にし
    ないことを確認する関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    shapes: dict
        配列の名前から形への辞書
    options: dict
        読み込みの設定

    Returns
    ----------
    None
    """
    path = tmp_path / "log.npz"
    np.savez(path, **{
        name: np.random.default_rng(0).normal(size=shape)
        for name, shape in shapes.items()
    })
    assert input_of(path, **options) == "next_obs"
    assert len(load_data(path, **options).frame) == 12


def test_flat_first_stays_table(tmp_path: Path) -> None:
    """
    1 件を 1 列に並べた後の側が先にあれば, 表のまま読むことを確認する関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    path = tmp_path / "log.npz"
    np.savez(path, next_obs=np.ones((12, 30)), obs=np.ones((12, 6, 5)))
    assert load_data(path).kind == "table"


@pytest.mark.parametrize("front, back, shape", [
    (("state", (12, 3)), "next_obs", (12, 6, 5)),
    (("start", (12, 4)), "end", (12, 4)),
])
def test_other_axes(
    tmp_path: Path, front: tuple, back: str, shape: tuple
) -> None:
    """
    条件の表と, 2 次元どうしの組でも, 前の側を入力にすることを確認する関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ
    front: tuple
        前の側の名前と形
    back: str
        後の側の名前
    shape: tuple
        後の側の形

    Returns
    ----------
    None
    """
    path = tmp_path / "log.npz"
    np.savez(path, **{back: np.ones(shape), front[0]: np.ones(front[1])})
    assert input_of(path) == front[0]


def test_same_count_is_chosen(tmp_path: Path) -> None:
    """
    件数の違う配列が間にあっても, 件数の同じ前の側を入力にすることを確認する関数

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    path = tmp_path / "log.npz"
    np.savez(
        path, next_obs=np.ones((12, 6, 5)), node=np.ones((8, 9, 2)),
        obs=np.ones((12, 6, 5))
    )
    assert input_of(path) == "obs"


def test_pictures_are_unchanged(tmp_path: Path) -> None:
    """
    写真のフォルダの組は, 名前の順の初めを件にするままであることを確認する関数

    件にするフォルダを選ぶ設定が無く, 変えると, 前に作った式の列の名前が無くなるため

    Parameters
    ----------
    tmp_path: Path
        一時ディレクトリ

    Returns
    ----------
    None
    """
    images = pytest.importorskip("PIL.Image")
    for name in ("start", "end"):
        (tmp_path / name).mkdir()
        for index in range(4):
            images.new("RGB", (8, 8), (40 * index, 0, 0)).save(
                tmp_path / name / f"{index}.png"
            )
    assert guess_pairs(tmp_path, "image")["main"] == "end"


def test_rest_must_match() -> None:
    """
    番号や日本語の所も違う名前どうしは, 前と後の組とみなさないことを確認する関数

    Returns
    ----------
    None
    """
    names = ["pos1_end", "pos1_start", "pos2_end", "圧力_end", "温度_start"]
    assert [name for name in names if is_behind(name, names)] == ["pos1_end"]
