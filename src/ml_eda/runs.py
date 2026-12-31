"""
同じ計算や同じ回から取った件をまとめて分けるときに, まとめる列を選ぶ部品

ロボットや制御の記録では, 1 件が 1 つの時刻で, 報酬や終わりの印も件ごとの値として並ぶ.
同じ値の件があっても回を表さないので, 名前と値の種類の数で見分ける
"""
import re
from typing import Collection

import pandas as pd

# 何回目の計算か記録かを表す名前の先頭の語と, 後ろに続いてよい番号の語
RUN_WORDS = (
    "episode", "ep", "traj", "trajectory", "rollout", "run", "demo",
    "sequence", "seq", "trial", "simulation", "sim", "scene"
)
NUMBER_WORDS = ("index", "idx", "id", "number", "no")

# 動作をした後で分かる値の名前の語 (次の状態, 報酬, 終わりの印)
LATER_WORDS = (
    "next", "reward", "rewards", "done", "dones", "terminal", "terminals",
    "terminated", "termination", "terminations", "truncated", "truncation",
    "truncations", "timeout", "timeouts"
)

# 選んだ動作の名前の終わりの語と, 回の中で何番目か何秒かの名前の語. 同じ値の件が, どの
# 回にもある
ACTION_WORDS = ("action", "actions")
STEP_WORDS = (
    "step", "steps", "timestep", "timesteps", "frame", "frames", "time",
    "times", "timestamp", "timestamps", "t"
)

# 回や計算の番号と分からない列を勧めるときの, 値の種類の下限. 2 種類だけの値は, 印や条件
# の有無のことが多く, 学習用, 検証用, テスト用の 3 つにも分けられない
LEAST_GROUPS = 3


def words_of(name: str) -> list[str]:
    """
    列の名前を, 英字の語に分ける関数

    Parameters
    ----------
    name: str
        名前

    Returns
    ----------
    words: list[str]
        小文字にした語 (記号と数字と, 小文字に続く大文字の前で分ける)
    """
    words = [word.lower() for word in re.findall(
        r"[A-Z]?[a-z]+|[A-Z]+(?![a-z])", name
    )]

    return words


def is_run(name: str) -> bool:
    """
    何回目の計算か記録かを表す番号の名前かを返す関数

    Parameters
    ----------
    name: str
        列の名前

    Returns
    ----------
    run: bool
        run, episode, episode_index, traj_id などなら True. 長さや合計
        (episode_length など) は False
    """
    words = words_of(name)
    run = bool(words) and words[0] in RUN_WORDS and all(
        word in NUMBER_WORDS for word in words[1:]
    )

    return run


def is_moment(name: str) -> bool:
    """
    回や計算でなく, 1 つの時刻の動作か, その結果か, 時刻の番号の名前かを返す関数

    Parameters
    ----------
    name: str
        列の名前

    Returns
    ----------
    moment: bool
        reward, terminals, action, timestep などなら True. step_size のように, 時刻
        の語にほかの語が続く名前は False
    """
    words = words_of(name)
    counted = not {*STEP_WORDS}.isdisjoint(words) and {*words} <= {
        *STEP_WORDS, *NUMBER_WORDS
    }
    moment = not {*LATER_WORDS}.isdisjoint(words) or (
        words[-1:] != [] and words[-1] in ACTION_WORDS
    ) or counted

    return moment


def group_columns(
    frame: pd.DataFrame, names: list[str], runs: Collection[str] = ()
) -> list[str]:
    """
    グループの分割に使える列を, 勧める順に返す関数

    Parameters
    ----------
    frame: pd.DataFrame
        件ごとの行
    names: list[str]
        調べる列
    runs: Collection[str] = ()
        名前によらず, 計算や回を表すと分かっている列

    Returns
    ----------
    columns: list[str]
        同じ値を持つ件がある列. 計算や回の番号と分かる列 (値が 2 種類以上) が先で, 続
        くのは, is_moment でなく, 値が LEAST_GROUPS 種類以上の列
    """
    known = [name for name in names if name in runs or is_run(name)]
    others = [name for name in names if name not in known
              and not is_moment(name)]
    columns = [
        name for held, least in ((known, 2), (others, LEAST_GROUPS))
        for name in held
        if least <= frame[name].nunique() < frame[name].count()
    ]

    return columns
