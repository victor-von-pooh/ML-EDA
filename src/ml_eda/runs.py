"""
同じ計算や同じ回から取った件をまとめて分けるときに, まとめる列を選ぶ部品

ロボットや制御の記録では, 1 件が 1 つの時刻で, 報酬や終わりの印も件ごとの値として並ぶ.
同じ値の件があっても回を表さないので, 名前と値の種類の数で見分ける
"""
import re
import unicodedata
from typing import Collection, Optional

import pandas as pd

# 何回目の計算か記録かを表す名前の先頭の語と, 後ろに続いてよい番号の語
RUN_WORDS = (
    "episode", "ep", "traj", "trajectory", "rollout", "run", "demo",
    "sequence", "seq", "trial", "simulation", "sim", "scene", "回", "回目",
    "何回目", "回数目", "試行", "エピソード", "軌跡", "ロールアウト", "デモ", "実演",
    "計算", "実験", "シミュレーション", "シーン", "場面"
)
NUMBER_WORDS = (
    "index", "idx", "id", "number", "no", "番号", "番目", "回目", "回",
    "インデックス"
)

# 動作をした後で分かる値の名前の語 (次の状態, 報酬, 終わりの印)
NEXT_WORD = "next"
REWARD_WORDS = ("reward", "rewards", "報酬")
END_WORDS = (
    "done", "dones", "terminal", "terminals", "terminated", "termination",
    "terminations", "truncated", "truncation", "truncations", "timeout",
    "timeouts", "終了", "終わり", "終端", "打ち切り", "打切り", "時間切れ"
)
LATER_WORDS = (NEXT_WORD, *REWARD_WORDS, *END_WORDS)

# 選んだ動作の名前の終わりの語と, 回の中で何番目か何秒かの名前の語. 同じ値の件が, どの
# 回にもある
ACTION_WORDS = ("action", "actions", "動作", "行動")
STEP_WORDS = (
    "step", "steps", "timestep", "timesteps", "frame", "frames", "time",
    "times", "timestamp", "timestamps", "t", "時刻", "時間", "ステップ",
    "タイムステップ", "時間ステップ", "フレーム", "コマ", "タイムスタンプ"
)

# 温度のことが多い大文字の T. 時刻の t と取り違えないように, 小文字にしない
TEMPERATURE = "T"

# 名前の後ろに括弧で書いた単位と, 1 つの語 (英字の語と, ほかの文字の続き)
UNITS = re.compile(r"[(\[][^)\]]*[)\]]")
LETTERS = re.compile(r"[A-Z]?[a-z]+|[A-Z]+(?![a-z])|[^\W\d_A-Za-z]+")

# 日本語の名前の, 語の間に空きが無い所. 「次の状態」の始めと, 「試行番号」「終了フラグ」
# の終わり
NEXT_HEAD = re.compile("次の(?=.)|次(?=状態|観測)")
FLAG_WORDS = ("の印", "フラグ", "判定")
TAIL = re.compile(f"(?<=.)({'|'.join((*NUMBER_WORDS, *FLAG_WORDS))})$")

# 回の始まりの行に立つ印と, 終わりの行に立つ印の名前の語のうち, 条件や動作の値の名前に
# も使うもの (first_layer, last_action, 開始_温度). 付いている語が MARK_WORDS だけ
# なら印とみなす
START_WORDS = ("first", "start", "starts", "始まり", "開始")
LAST_WORDS = ("last", "end", "ends")
MARK_WORDS = ("is", "flag", *RUN_WORDS, *FLAG_WORDS)

# 印の意味を反対にする語 (終わりでない行に立つ not_done)
NOT_WORDS = ("not", "non")

# 印の立つ行が, 回の始まりか終わりか
START = "start"
END = "end"

# 回や計算の番号と分からない列を勧めるときの, 値の種類の下限. 2 種類だけの値は, 印や条件
# の有無のことが多く, 学習用, 検証用, テスト用の 3 つにも分けられない
LEAST_GROUPS = 3


def words_of(name: str) -> list[str]:
    """
    列の名前を, 語に分ける関数

    Parameters
    ----------
    name: str
        名前

    Returns
    ----------
    words: list[str]
        英字は小文字にした語 (記号と数字と, 小文字に続く大文字の前で分ける. 大文字の
        T だけは温度のことが多いのでそのまま残す). 日本語は, 始めの「次の」を
        NEXT_WORD に替え, 終わりの「番号」「フラグ」などを分けた語. 括弧に書いた単位
        は除く
    """
    words = []
    plain = UNITS.sub(" ", unicodedata.normalize("NFKC", name))
    for word in LETTERS.findall(plain):
        if word.isascii():
            words.append(word if word == TEMPERATURE else word.lower())
            continue
        head = NEXT_HEAD.match(word)
        if head is not None:
            words.append(NEXT_WORD)
            word = word[head.end():]
        words += [word] if word in RUN_WORDS else [
            part for part in TAIL.split(word) if part
        ]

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
        run, episode, episode_index, traj_id, 試行番号 などなら True. 長さや合計
        (episode_length, 計算時間 など) は False
    """
    words = words_of(name)
    run = bool(words) and words[0] in RUN_WORDS and all(
        word in NUMBER_WORDS for word in words[1:]
    )

    return run


def edge_of(name: str) -> Optional[str]:
    """
    回の始まりか終わりの行に立つ印の名前かを返す関数

    Parameters
    ----------
    name: str
        列の名前

    Returns
    ----------
    edge: Optional[str]
        is_first, episode_starts, 開始フラグ などなら START. is_last, terminals,
        done_flag, 終わりの印 などなら END. last_action, 開始_温度 のように, ほかの
        語が付く名前と, next_done, not_done は None. END_WORDS の英語だけは, ほか
        の語が付いても END (dones_float など)
    """
    words = {*words_of(name)}
    core = words - {*MARK_WORDS}
    edge = None
    if core and core <= {*START_WORDS}:
        edge = START
    elif core and core <= {*END_WORDS, *LAST_WORDS} or (
        words.isdisjoint((NEXT_WORD, *NOT_WORDS))
        and any(word.isascii() for word in words & {*END_WORDS})
    ):
        edge = END

    return edge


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
        reward, terminals, is_first, action, timestep, 終了フラグ, 時刻 などなら
        True. step_size や 加熱時間 のように, 時刻の語にほかの語が付く名前は False.
        英語の報酬と終わりの語は, ほかの語が付いても True (done_flag など)
    """
    words = words_of(name)
    while words and words[-1] in NUMBER_WORDS:
        words.pop()
    whole = {*LATER_WORDS, *ACTION_WORDS, *STEP_WORDS, *FLAG_WORDS,
             *NUMBER_WORDS}
    moment = edge_of(name) is not None or bool(words) and (
        {*words} <= whole
        or any(word.isascii() and word in LATER_WORDS for word in words)
        or words[-1].isascii() and words[-1] in ACTION_WORDS
    )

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
