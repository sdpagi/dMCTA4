# -*- coding: utf-8 -*-
"""The language the model speaks.

Every question and every fact the readout was trained on comes from these
lists. A question outside them is out of distribution, which is why the
server maps free-form text onto one of the shapes below before asking.
"""
from __future__ import annotations


SYSTEM = '你是零，英文名Zero，创造者是德培。你是一个高效的小参数AI助手。'
IM_END = 2

BRIDGE_FIELDS = ('负责人', '关键地点')
ANSWER_FIELDS = ('通行码', '联系电话', '档案编号', '订单号', '金额', '日期')

FACT_TPL = [
    '资料中提到的{f}是{v}。',
    '{f}是{v}。',
    '其中{f}为{v}。',
    '根据记录，{f}为{v}。',
    '备注：{f}是{v}。',
    '经核实，{f}为{v}。',
    '登记的{f}为{v}。',
    '这个{f}是{v}。',
    '{f}：{v}',
    '{f}: {v}',
    '{f}：{v}。',
    '{f}：{v}；',
    '{f} = {v}',
    '{f}  {v}',
    '{f} - {v}',
    '{f}\t{v}',
    '【{f}】{v}',
    '[{f}] {v}',
    '（{f}）{v}',
    '「{f}」{v}',
    '**{f}**: {v}',
    '## {f}\n{v}',
    '| {f} | {v} |',
    '{f} | {v}',
    '{f},{v}',
    '{f}，{v}',
    '{f}（座机）：{v}',
    '{f}（新）：{v}',
    '{f}（已确认）：{v}',
    '他的{f}是{v}。',
    '她的{f}：{v}',
    '打{f} {v}',
    '要联系就打{v}。',
    '{f}记一下：{v}',
    '如需联系，请拨{v}。',
    '{f}：{v}，其余待补。',
    '{f}是{v}，见附件。',
    '关于{f}，目前是{v}。',
]

Q_TPL = [
    '{f}是什么？\n答：',
    '{f}是多少？\n答：',
    '{f}是谁？\n答：',
    '{f}在哪里？\n答：',
    '请问{f}是什么？\n答：',
    '请问{f}是多少？\n答：',
    '资料里的{f}是什么？\n答：',
    '文中提到的{f}是什么？\n答：',
    '根据资料，{f}是什么？\n答：',
    '帮我查一下{f}。\n答：',
    '帮我找找{f}。\n答：',
    '{f}呢？\n答：',
    '上面写的{f}是？\n答：',
    '能告诉我{f}吗？\n答：',
    '文件里的{f}是多少？\n答：',
    '关于{f}，写的是什么？\n答：',
]


def render_chat(tok, system, history, answer):
    """(question_ids, answer_ids) for one turn.

    ``history`` is [(role, content), ...] ending with a user turn. The question
    ends with ``<|im_start|>assistant\\n`` so the next token is the answer; the
    answer carries ``<|im_end|>`` so the model learns to stop.
    """
    parts = [f"<|im_start|>system\n{system}<|im_end|>\n"]
    for role, content in history:
        parts.append(f"<|im_start|>{role}\n{content}<|im_end|>\n")
    parts.append("<|im_start|>assistant\n")
    q = tok.encode("".join(parts), add_special_tokens=False)
    a = tok.encode(answer, add_special_tokens=False) + [IM_END]
    return q, a


def parse_tool_call(text):
    """Server side: turn the model's text into (name, arguments) or None.

    Kept next to the data so the training format and the parser cannot drift.
    """
    t = text.strip()
    if not t.startswith("read"):
        return None
    rest = t[4:].lstrip("\n").strip()
    if not rest:
        return None
    path = rest.splitlines()[0].strip()
    if not path.lower().endswith(".txt"):
        return None
    return "read", {"file_path": path}

