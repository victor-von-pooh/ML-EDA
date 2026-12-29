# 1 つのセルに会話 (発言の並び) を持つ列の読み方. 配られているデータの書き方の
# 違いをそろえ, 言語モデルに学ばせられない会話の理由を返す
import ast
import json
from typing import Any, NamedTuple, Optional

import numpy as np
import pandas as pd

# 発言の辞書の, 役割と中身のキー. from と value は ShareGPT の書き方
ROLE_KEYS = ("role", "from")
TEXT_KEYS = ("content", "value", "text")

# 役割の名前 (小文字) から, そろえた名前
ROLES = {
    "system": "system", "developer": "system",
    "user": "user", "human": "user", "prompter": "user",
    "assistant": "assistant", "gpt": "assistant", "chatgpt": "assistant",
    "bot": "assistant", "model": "assistant",
    "tool": "tool", "function": "tool", "observation": "tool",
    "ipython": "tool", "tool_call": "tool", "function_call": "tool",
    "tool_response": "tool"
}

# 道具を呼ぶ発言に付くキー
CALL_KEYS = ("tool_calls", "function_call")

# 学習に使えない会話の理由と, 画面に出す言い方
CONVERSATION_FAULTS = {
    "form": "role と content (または from と value) の並びとして読めない",
    "tool": "道具 (tool) を使う発言が混ざっている",
    "role": "役割の名前が user、assistant、system のどれにも当たらない",
    "media": "画像や音声など、文でない中身がある",
    "answer": "assistant の発言が無い",
    "empty": "中身が空の発言がある",
    "order": "役割の順が違う (system は先頭だけに置き、その後は user から始め"
             "て、user と assistant を交互に並べる)"
}


class Conversation(NamedTuple):
    # messages は学習に使う発言 (role と content の辞書. role は system, user,
    # assistant), fault は使えない理由 (CONVERSATION_FAULTS のキー. 使えるなら
    # None), cut は最後に残っていた, 答えの無い発言を除いたか
    messages: list[dict[str, str]]
    fault: Optional[str]
    cut: bool


def is_conversation(value: Any) -> bool:
    """
    セルの値が, 発言の並びかを返す関数

    Parameters
    ----------
    value: Any
        セルの値 (並びか, それを JSON か Python の書き方で書いた文字)

    Returns
    ----------
    found: bool
        役割を持つ発言の並びなら True (学習に使えない会話も含む)
    """
    found = messages_of(value) is not None

    return found


def messages_of(value: Any) -> Optional[list[dict]]:
    """
    セルの値から, 書いてあるままの発言の並びを取り出す関数

    Parameters
    ----------
    value: Any
        セルの値

    Returns
    ----------
    messages: Optional[list[dict]]
        発言の辞書の並び (発言の並びでなければ None)
    """
    if isinstance(value, str):
        # 普通の文を 1 つずつ JSON として読むと遅いので, 始まりだけを先に見る
        if not value.lstrip().startswith(("[", "{")):
            return None
        value = read_text(value)

    # {"messages": [...]} のように, 辞書の中に 1 つだけある並び
    if isinstance(value, dict):
        inside = [item for item in value.values() if is_spoken(item)]
        value = inside[0] if len(inside) == 1 else None
    messages = list(value) if is_spoken(value) else None

    return messages


def read_text(text: str) -> Any:
    """
    文字で書いた並びを読む関数

    Parameters
    ----------
    text: str
        JSON か, Python の書き方 ('role' のような引用符) の文字

    Returns
    ----------
    value: Any
        読んだ値 (どちらでも読めなければ None)
    """
    try:
        value = json.loads(text)
    except (ValueError, RecursionError):
        # 表を CSV に書くと, 並びは Python の書き方の文字になる
        try:
            value = ast.literal_eval(text.strip())
        except (ValueError, SyntaxError, RecursionError, MemoryError):
            value = None

    return value


def is_spoken(value: Any) -> bool:
    """
    値が, 役割を持つ発言の辞書の並びかを返す関数

    Parameters
    ----------
    value: Any
        値

    Returns
    ----------
    spoken: bool
        1 つ以上の発言が並んでいれば True
    """
    spoken = isinstance(value, (list, tuple, np.ndarray)) and (
        len(value) > 0
    ) and all(
        isinstance(item, dict) and value_of(item, ROLE_KEYS) is not None
        for item in value
    )

    return spoken


def conversation_text(value: Any) -> str:
    """
    発言の並びを, JSON の文字にする関数

    Parameters
    ----------
    value: Any
        発言の並び (parquet から読んだ, 配列の入れ子でもよい)

    Returns
    ----------
    text: str
        JSON の文字 (日本語はそのまま)
    """
    def plain(item: Any) -> Any:
        listed = isinstance(item, (np.ndarray, np.generic))
        return item.tolist() if listed else str(item)

    text = json.dumps(
        list(value) if isinstance(value, np.ndarray) else value,
        ensure_ascii=False, default=plain
    )

    return text


def read_conversation(value: Any) -> Conversation:
    """
    セルの値を, 言語モデルに学ばせる会話として読む関数

    Parameters
    ----------
    value: Any
        セルの値 (発言の並びか, それを文字にしたもの)

    Returns
    ----------
    conversation: Conversation
        役割の名前をそろえ, 前後の空白を除いた発言と, 使えない理由. 最後に残っ
        た user の発言は, 学ぶ答えが無いので除く
    """
    found = parts_of(value)
    if found is None:
        return Conversation([], "form", False)
    roles, texts = [role for role, _ in found], [text for _, text in found]
    last = max((place for place, role in enumerate(roles)
                if role == "assistant"), default=-1)
    kept, cut = roles[:last + 1], False
    if "tool" in roles:
        fault = "tool"
    elif None in roles:
        fault = "role"
    elif None in texts:
        fault = "media"
    elif last < 0:
        fault = "answer"
    elif not all(text.strip() for text in texts[:last + 1]):
        fault = "empty"
    elif not in_turn(kept):
        fault = "order"
    else:
        fault, cut = None, last + 1 < len(roles)

    # 見えない空白まで学ぶと, 使うときに空白を付けずに書いた文への返事が変わる
    messages = [] if fault else [
        {"role": role, "content": text.strip()}
        for role, text in zip(kept, texts)
    ]
    conversation = Conversation(messages, fault, cut)

    return conversation


def conversation_start(value: Any) -> Optional[str]:
    """
    会話の, 初めの user の発言までを文字にする関数

    Parameters
    ----------
    value: Any
        セルの値

    Returns
    ----------
    start: Optional[str]
        同じ始まりの会話で同じになる文字. 発言のキーと役割の書き方, 前後の空白
        の違いは区別しない. system の発言が違えば, 違う始まりとする (会話でな
        ければ None)
    """
    found = parts_of(value)
    if found is None:
        return None
    last = next((place for place, (role, _) in enumerate(found)
                 if role == "user"), len(found))
    start = json.dumps([
        [role, (text or "").strip()] for role, text in found[:last + 1]
    ], ensure_ascii=False)

    return start


def parts_of(
    value: Any
) -> Optional[list[tuple[Optional[str], Optional[str]]]]:
    """
    セルの値から, 発言ごとの役割と文を取り出す関数

    Parameters
    ----------
    value: Any
        セルの値

    Returns
    ----------
    parts: Optional[list[tuple[Optional[str], Optional[str]]]]
        role_of と text_of の値の組 (発言の並びでなければ None). 中身が空の
        system の発言は, 全ての行に付いているデータが多く, 何も伝えないので,
        無いものとして除く
    """
    found = messages_of(value)
    if found is None:
        return None
    parts = [(role_of(message), text_of(message)) for message in found]
    parts = [
        (role, text) for role, text in parts
        if role != "system" or text is None or text.strip()
    ]

    return parts


def role_of(message: dict) -> Optional[str]:
    """
    発言の役割の, そろえた名前を返す関数

    Parameters
    ----------
    message: dict
        発言

    Returns
    ----------
    role: Optional[str]
        system, user, assistant, tool (知らない名前なら None). 道具を呼ぶ発言
        は tool
    """
    if any(is_filled(message.get(key)) for key in CALL_KEYS):
        return "tool"
    name = str(value_of(message, ROLE_KEYS)).strip().lower()
    role = ROLES.get(name)

    return role


def is_filled(value: Any) -> bool:
    """
    発言のキーに, 中身が書いてあるかを返す関数

    Parameters
    ----------
    value: Any
        キーの値 (parquet から読むと, 並びは配列になる)

    Returns
    ----------
    filled: bool
        欠損でも, 空の並びでもなければ True
    """
    filled = not is_empty(value) and bool(
        len(value) if hasattr(value, "__len__") else value
    )

    return filled


def value_of(message: dict, keys: tuple[str, ...]) -> Any:
    """
    発言の, 書き方で違うキーのどれかの値を返す関数

    Parameters
    ----------
    message: dict
        発言
    keys: tuple[str, ...]
        キーの候補

    Returns
    ----------
    value: Any
        空でない初めの値 (無ければ None). parquet では, 使わないキーも値が空
        のまま残る
    """
    value = next((message[key] for key in keys
                  if message.get(key) is not None), None)

    return value


def text_of(message: dict) -> Optional[str]:
    """
    発言の中身の文を返す関数

    Parameters
    ----------
    message: dict
        発言

    Returns
    ----------
    text: Optional[str]
        文 (中身が無ければ空. 画像などが混ざっていれば None)
    """
    content = value_of(message, TEXT_KEYS)
    if content is None or isinstance(content, str):
        return content or ""
    if isinstance(content, (int, float)):
        return json.dumps(content)

    # {"type": "text", "text": ...} を並べた書き方
    parts = [
        part.get("text") if isinstance(part, dict) and (
            part.get("type", "text") == "text"
        ) else part for part in content
    ] if isinstance(content, (list, tuple, np.ndarray)) else [None]
    text = "".join(parts) if all(
        isinstance(part, str) for part in parts
    ) else None

    return text


def in_turn(roles: list) -> bool:
    """
    user と assistant が, user から交互に並んでいるかを返す関数

    Parameters
    ----------
    roles: list
        役割の並び

    Returns
    ----------
    turned: bool
        先頭の system を除いて, 交互に並んでいれば True
    """
    spoken = roles[1:] if roles[:1] == ["system"] else roles
    turned = all(
        role == ("user", "assistant")[place % 2]
        for place, role in enumerate(spoken)
    )

    return turned


def describe_conversations(values: pd.Series) -> dict:
    """
    会話の列の, 使える件数と, 使えない理由ごとの件数を返す関数

    Parameters
    ----------
    values: pd.Series
        会話の列

    Returns
    ----------
    result: dict
        rows (欠損でない件数), usable (使える件数), cut (使える会話のうち, 最
        後の答えの無い発言を除いて使う件数), faults (使えない理由ごとの fault,
        label (画面の言い方), rows (件数), example (初めの 1 件が, 列の何番目
        か. 0 から数える). 件数の多い順)
    """
    cells = [(place, value) for place, value in enumerate(values)
             if not is_empty(value)]
    found: dict[str, list[int]] = {}
    cut = 0
    for place, value in cells:
        conversation = read_conversation(value)
        cut += conversation.cut
        if conversation.fault is not None:
            found.setdefault(conversation.fault, []).append(place)
    result = {
        "rows": len(cells),
        "usable": len(cells) - sum(map(len, found.values())), "cut": cut,
        "faults": [
            {"fault": fault, "label": CONVERSATION_FAULTS[fault],
             "rows": len(places), "example": places[0]}
            for fault, places in sorted(
                found.items(), key=lambda item: -len(item[1])
            )
        ]
    }

    return result


def is_empty(value: Any) -> bool:
    """
    セルが欠損かを返す関数

    Parameters
    ----------
    value: Any
        セルの値

    Returns
    ----------
    empty: bool
        欠損なら True (並びの入ったセルは False)
    """
    empty = value is None or isinstance(value, float) and np.isnan(value) or (
        value is pd.NA
    )

    return empty
