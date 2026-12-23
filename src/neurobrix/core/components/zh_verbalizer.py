# The rules below are taken from PaddleSpeech's text front end (num, chronology, phonecode, quantifier) and changed here:
# one table in place of one call per rule, the readers shortened.
#
# Copyright (c) 2021 PaddlePaddle Authors. All Rights Reserved.
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""A text's numbers, dates, hours, amounts and telephone numbers written as Chinese words: the engine's text brick named
`zh_verbalizer` (contract `flow.speech.text_rules`), for both branches.

A rule finds a form and its reader writes the words; the rules run in the order of `_RULES`, and the order decides (a date
is read before the hyphen between two numbers, a phone before a plain number). What is left to do on the words (the marks
a voice reads, the signs it does not) is the container's: `text_rules.postprocess`. Pure Python."""
from __future__ import annotations

import re
from typing import List

_DIGITS = "零一二三四五六七八九"
#: power of ten -> its word, the largest first
_UNITS = ((8, "亿"), (4, "万"), (3, "千"), (2, "百"), (1, "十"))
_CURRENCIES = {"¥": "人民币", "$": "美元"}

_MEASURES = (
    "(种|次|所|朵|匹|张|座|回|场|尾|条|个|首|阙|阵|网|炮|顶|丘|棵|只|支|袭|辆|挑|担|颗|壳|窠|曲|墙|群|腔|砣|座|客|贯|扎|捆|刀|令|打|手|罗|坡|山|岭|江|溪|钟|"
    "队|单|双|对|出|口|头|脚|板|跳|枝|件|贴|针|线|管|名|位|身|堂|课|本|页|家|户|层|丝|毫|厘|分|钱|两|斤|担|铢|石|钧|锱|忽|(千|毫|微)克|克|毫|厘|(公)分|分|"
    "寸|尺|丈|里|寻|常|铺|程|(千|分|厘|毫|微)米|米|撮|勺|合|升|斗|石|盘|碗|碟|叠|桶|笼|盆|盒|杯|钟|斛|锅|簋|篮|盘|桶|罐|瓶|壶|卮|盏|箩|箱|煲|啖|袋|钵|年|月|"
    "日|季|刻|时|周|天|秒|分|小时|点|旬|纪|岁|世|更|夜|春|夏|秋|冬|代|伏|辈|丸|泡|粒|颗|幢|堆|条|根|支|道|面|片|张|颗|块|元|(亿|千万|百万|万|千|百)|(亿|千万|"
    "百万|万|千|百|美|)元|(亿|千万|百万|万|千|百|)块|角|毛|分|公顷|平方|cm²|m²|cm|m|人)"
)
_CLOCK = r"([0-1]?[0-9]|2[0-3]):([0-5][0-9])(:([0-5][0-9]))?"
_NUMBER = r"(-?)((\d+)(\.\d+)?)|(\.(\d+))"


def _digit_words(digits: str, phone: bool = False) -> str:
    """Digit by digit; `phone` says one as a telephone number does."""
    words = "".join(_DIGITS[int(d)] for d in digits)
    return words.replace("一", "幺") if phone else words


def _value_words(digits: str) -> str:
    bare = digits.lstrip("0")
    if len(bare) < 2:
        return ("零" if bare and len(bare) < len(digits) else "") + _digit_words(bare)
    power, unit = next((p, u) for p, u in _UNITS if p < len(bare))
    return _value_words(digits[:-power]) + unit + _value_words(digits[-power:])


def _cardinal(digits: str) -> str:
    """A whole number; a leading ten is said without its one, nothing is said for no digit."""
    if not digits:
        return ""
    words = _value_words(digits.lstrip("0")) or "零"
    return words[1:] if words.startswith("一十") else words


def _number(value: str) -> str:
    """A number with or without its decimals (their trailing zeros are not said)."""
    whole, _, decimals = value.partition(".")
    words = re.sub("^二([亿万千百])", r"两\1", _cardinal(whole))
    decimals = decimals.rstrip("0")
    return f"{words or '零'}点{_digit_words(decimals)}" if decimals else words


def _clock_number(digits: str) -> str:
    return ("零" if digits.startswith("0") else "") + _number(digits.lstrip("0"))


def _fraction(m) -> str:
    sign, over, under, unit = "负" if m[1] else "", _number(m[2]), _number(m[3]), m[4]
    return f"{sign}{over}每{under}{unit}" if unit else f"{sign}{under}分之{over}"


def _signed(m) -> str:
    return _number(m[5]) if m[5] else ("负" if m[1] else "") + _number(m[2])


def _counted(m) -> str:
    more = "多" if m[2] == "+" else m[2] or ""
    return ("两" if m[1] == "2" and not more else _number(m[1])) + more + m[3]


def _span(m) -> str:
    return "到".join(re.sub(_NUMBER, _signed, side) for side in (m[1], m[8]))


def _seconds(digits) -> str:
    return f"{_clock_number(digits)}秒" if digits and digits.lstrip("0") else ""


def _time(m) -> str:
    """An hour, or the two of a range. The second one's half is said when the FIRST one's minutes are thirty, and its
    hour is never said the way one counts two: the original's reading, kept as it is."""
    hour, minute, second = m[1], m[2], m[4]
    words = "两点" if hour == "2" else f"{_number(hour)}点"
    if minute.lstrip("0"):
        words += "半" if minute == "30" and not second else f"{_clock_number(minute)}分"
    words += _seconds(second)
    if len(m.groups()) > 5:
        words += f"至{_number(m[6])}点"
        if m[7].lstrip("0"):
            words += "半" if minute == "30" else f"{_clock_number(m[7])}分"
        words += _seconds(m[9])
    return words


def _date(m) -> str:
    return (f"{_digit_words(m[1])}年" + (f"{_cardinal(m[3])}月" if m[3] else "")
            + (f"{_cardinal(m[5])}{m[9]}" if m[5] else ""))


def _mobile(m) -> str:
    return "，".join(_digit_words(part, phone=True) for part in m[0].strip("+").split())


def _telephone(m) -> str:
    return "，".join(_digit_words(part, phone=True) for part in m[0].split("-"))


def _temperature(m) -> str:
    return ("零下" if m[1] else "") + _number(m[2]) + ("摄氏度" if m[4] == "摄氏度" else "度")


#: (the form, its words), in the order they are applied; a plain string is a replacement of `re.sub`
_RULES = tuple((re.compile(form, re.ASCII), words) for form, words in (
    (r"(\d{4})年((0?[1-9]|1[0-2])月)?(((0?[1-9])|((1|2)[0-9])|30|31)([日号]))?", _date),
    (r"(\d{4})([-_ /.])(0?[1-9]|1[012])\2([12][0-9]|3[01]|0?[1-9])",
     lambda m: f"{_digit_words(m[1])}年{_cardinal(m[3])}月{_cardinal(m[4])}日"),
    (r"(?<=[\d%])[-~](?=\d)", "至"),
    (_CLOCK + "(~|-)" + _CLOCK, _time),
    (_CLOCK, _time),
    (r"([¥$])((\d+)(\.\d+)?)", lambda m: _number(m[2]) + _CURRENCIES[m[1]]),
    (r"((\d+)(\.\d+)?)(RMB|rmb)", lambda m: _number(m[1]) + _CURRENCIES["¥"]),
    (r"(-?)(\d+(\.\d+)?)(°C|℃|度|摄氏度)", _temperature),
    (r"[京津沪渝冀豫云辽黑湘皖鲁新苏浙赣鄂桂甘晋蒙陕吉闽贵粤青藏川宁琼使领][0-9a-zA-Z]+",
     lambda m: re.sub("[0-9]", lambda d: _digit_words(d[0], phone=True), m[0])),
    (r"(-?)(\d+)/(\d+)(mmHg|毫米汞柱)?", _fraction),
    (r"(-?)(\d+(\.\d+)?)%", lambda m: ("负" if m[1] else "") + "百分之" + _number(m[2])),
    (r"(?<!\d)((\+?86 ?)?1([38]\d|5[0-35-9]|7[678]|9[89])\d{8})(?!\d)", _mobile),
    (r"(?<!\d)((0(10|2[1-3]|[3-9]\d{2})-?)?[1-9]\d{7,8})(?!\d)", _telephone),
    (r"(400)(-)?\d{3}(-)?\d{4}", _telephone),
    (r"((-?)((\d+)(\.\d+)?)|(\.(\d+)))[-~]((-?)((\d+)(\.\d+)?)|(\.(\d+)))", _span),
    (r"(-)(\d+)", lambda m: "负" + _number(m[2])),
    (r"(-?)((\d+)(\.\d+))|(\.(\d+))", _signed),
    (r"(\d+)([至\-~])(\d+[多余几来\+]?)" + _MEASURES, lambda m: f"{_number(m[1])}至{m[3]}{m[4]}"),
    (r"(\d+)([多余几来\+])?" + _MEASURES, _counted),
    (r"\d{3}\d*", lambda m: _digit_words(m[0], phone=True)),
    (_NUMBER, _signed),
))

#: what is rewritten before any rule reads the text, in this order
_BEFORE = tuple((re.compile(form, re.ASCII), words) for form, words in (
    (r"(?<=\d),(?=\d{3})", ""), ("[\t\n\r\f]", "，"), ("㎡", "m²"), ("cm²", "平方厘米"), ("m²", "平方米"),
    (r">(\d)", r"大于\1"), (r"<(\d)", r"小于\1"), ("=", "等于"), (r"(?<=\d)ml(?![a-zA-Z])", "毫升"),
    (r"(?<=\d)mmHg(?![a-zA-Z])", "毫米汞柱"), (r"([0-9.]+元)(-)([0-9.]+元)", r"\1至\3"),
))


def _half_width(char: str) -> str:
    """The ASCII form of a full-width sign, the wide space included."""
    code = 0x20 if char == "\u3000" else ord(char) - 0xFEE0
    return chr(code) if 0x20 <= code <= 0x7E else char


def _rewritten(form, words, text: str) -> str:
    """Each form found in the text as it was handed is replaced EVERYWHERE it stands in the text so far: a short form
    that is also a part of a longer one is written there too, as the original does."""
    if isinstance(words, str):
        return form.sub(words, text)
    for found in form.finditer(text):
        text = text.replace(found[0], words(found))
    return text


def verbalize(text: str, postprocess: List[List[List[str]]]) -> str:
    """`text` with its numbers in Chinese words, then the container's `postprocess`: groups of [form, replacement],
    each a regular expression applied in the order written."""
    text = "".join(map(_half_width, text))
    for form, words in _BEFORE + _RULES:
        text = _rewritten(form, words, text)
    for group in postprocess:
        for form, words in group:
            text = re.sub(form, words, text)
    return text
