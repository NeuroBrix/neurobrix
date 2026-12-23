"""`zh_verbalizer`, the text brick of the contract's `text_rules`: what it writes is what the creator's own text front end
writes (`sentence_manager.SentenceNormalizer.normalize_regular`, played on these texts and on 200000 drawn ones)."""
from __future__ import annotations

import pytest

from neurobrix.core.components.zh_verbalizer import verbalize
from tests.unit.talker_facts import POSTPROCESS

CREATOR = {
    "The tower is 330 metres tall, built in 1889.": "The tower is 三三零 metres tall， built in 幺八八九",
    "It costs $25.50, i.e. 10% less at 8:30!": "It costs 二十五点五美元， ie 百分之十 less at 八点半！",
    "Hello world. How are you?": "Hello world How are you？",
    "埃菲尔铁塔高330米，建于1889年。": "埃菲尔铁塔高三百三十米，建于一八八九年。",
    "2023年01月02日": "二零二三年一月二日",
    "2023-01-02": "二零二三年一月二日",
    "8:30-12:30": "八点半至十二点半",
    "2:05:09": "两点零五分零九秒",
    "13812345678": "幺三八幺二三四五六七八",
    "+86 13812345678": "八六，幺三八幺二三四五六七八",
    "010-12345678": "零幺零至幺二三四五六七八",
    "400-820-8820": "四零零至八二零至八八二零",
    "-3°C": "零下三度",
    "京A12345": "京A幺二三四五",
    "140/90mmHg": "一百四十每九十毫米汞柱",
    "-1/2": "负二分之一",
    "3.5%": "百分之三点五",
    "2个": "两个",
    "2+个": "二多个",
    "3~5天": "三至五天",
    "100元-200元": "一百元至两百元",
    "10,000,000": "幺零零零零零零零",
    "0": "零",
    "007": "零零七",
    "0 00": "零 零零",
    "1.50": "一点五",
    ".5": "零点五",
    "10": "十",
    "110": "幺幺零",
    "20000": "二零零零零",
    "100000001": "幺零零零零零零零幺",
    "a=b": "a等于b",
    "x>3": "x大于三",
    "15ml": "十五毫升",
    "5cm²": "五平方厘米",
    "3㎡": "三平方米",
    "１２\u3000Ａ": "十二 A",
    "--1": "，负一",
    "1.2.3": "一点二零点三",
    "": "",
}


@pytest.mark.parametrize("text", CREATOR)
def test_a_text_is_written_as_its_creator_writes_it(text):
    assert verbalize(text, POSTPROCESS) == CREATOR[text]


def test_what_is_done_on_the_words_is_the_container_s_in_its_order():
    assert verbalize("a: 5!", []) == "a: \u4e94!"
    assert verbalize("ab", [[["a", "b"], ["b", "c"]], [["cc", "d"]]]) == "d"
