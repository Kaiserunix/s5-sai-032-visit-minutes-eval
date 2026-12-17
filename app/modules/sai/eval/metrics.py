"""Strict offline evaluation metrics, exact bipartite matching, counterfactual guards, and hard-gate engine.

Implements all 7 core metrics + 8-type needs breakdown + chunked vs unchunked comparison + 3 hard gates:
1. schema_pass_rate (>= 0.98) -- atomic per-sample validation:
   structural Pydantic + S5-SAI-008 money_guard + S5-SAI-026 evidence_seqs range check (1..len(segments))
2. needs per-need_type P/R/F1 & micro needs_recall (>= 0.85) -- exact max-cardinality max-weight bipartite matching
   with negation/revocation polarity and factual numeric/year guards
3. decision_makers role accuracy -- exact person_ref match, reporting dm_role_accuracy + matched + overall + P/R + attitude
4. next_steps recall & owner_side accuracy -- action-only exact bipartite matching (never conditioned on owner_side)
5. evidence_seqs validity rate -- matched items compared against gt.evidence_seqs (guarantees eval(gt,gt)==100%);
   unmatched FP items checked for segment text/entity support >= 0.35 + polarity/numeric/clause integrity
6. hallucination_rate (<= 0.05) -- strict dual-negation AND (absent from GT even ignoring type AND unsupported by cited seqs)
7. money_interception_count -- S5-SAI-008 money_guard breakdown (raw_draft_interceptions, final_output_money_leaks, allowlist_false_positives)
"""

from __future__ import annotations

import re
import unicodedata
from collections import Counter, deque
from typing import Any, Iterable, Literal

from pydantic import BaseModel, Field

from .extractor import ExtractionAttempt
from .money_guard import scan_text_for_money
from .schemas import (
    CompetitorMentionItem,
    DecisionMakerItem,
    NeedItem,
    NeedType,
    NextStepItem,
    ObjectionItem,
    TranscriptSegment,
    VisitMinutesExtraction,
    VisitMinutesSample,
    validate_extraction_payload,
)

# Matching thresholds
NEED_TEXT_SIM_FLOOR = 0.20
NEED_COMBINED_SCORE_THRESHOLD = 0.35
ACTION_SIM_THRESHOLD = 0.32
OBJECTION_SIM_THRESHOLD = 0.32
EVIDENCE_SUPPORT_THRESHOLD = 0.35
CLAUSE_SUPPORT_THRESHOLD = 0.25

# Hard acceptance gates
GATE_SCHEMA_PASS_MIN = 0.98
GATE_NEEDS_RECALL_MIN = 0.85
GATE_HALLUCINATION_MAX = 0.05

_TEMPLATE_STOPWORDS = (
    "客户",
    "对方",
    "我方",
    "表示",
    "希望",
    "需要",
    "方面",
    "相关",
    "主要",
    "目前",
    "这边",
    "一下",
    "进行",
    "安排",
    "推进",
    "负责",
    "需求",
    "计划",
    "考虑",
    "提出",
    "询问",
    "沟通",
    "确认",
)

_PUNCT_SPACE_RE = re.compile(r"[\s，。！？；：、,.!?;:\"'“”‘’（）()【】《》<>—\-_/\\]+")
_CLAUSE_SPLIT_RE = re.compile(r"[，。！？；;\n]+")
# F0-03: Split also on additive conjunctions that may introduce fabricated appended facts without punctuation
_CLAUSE_AND_CONJ_SPLIT_RE = re.compile(
    r"[，。！？；;\n]+|(?<=[\u4e00-\u9fff0-9A-Za-z\]])(?:并且|且要求|并要求|并赠送|且赠送|并附赠|且附赠|并承诺|且承诺|另需|另外要求|额外要求|附加要求)"
)
UNCOVERED_RUN_LIMIT = 6

# F0-03 / P1-1 Polarity negation / cancellation markers (strictly requirement/action revocation,
# avoiding positive layout/quality constraints like '不要紧挨着茶水间' or '不要太吵')
# Named alternatives are semantic groups, not a single negation bit. An unrelated
# negative statement in a long cited turn must not substantiate a different one.
_POLARITY_NEGATION_RE = re.compile(
    r"(?P<cancel>取消|撤销|划掉)|(?P<void>作废|失效|废弃)|(?P<withdraw>撤回)"
    r"|(?P<stop>叫停|停止推进|终止)|(?P<defer>搁置|已暂停|暂停推进|暂缓)"
    r"|(?P<deny>否认|客户否定)|(?P<veto>否决|驳回)|(?P<reject>拒绝|反对)"
    r"|(?P<disagree>(?:[不未没]|没有)(?:同意|赞同|赞成))"
    r"|(?P<not_accept>(?:[不未没]|没有)接受|无法接受|难以接受)|(?P<not_want>不想要|不希望|不愿意)"
    r"|(?P<not_approved>(?:[不未没]|没有)(?:批准|通过)|不予批准)"
    r"|(?P<not_agreed>(?:未能?|没有|没)达成)|(?P<not_adopted>(?:[不未没]|没有)采纳)|(?P<not_recognized>(?:[不未没]|没有)认可)"
    r"|(?P<not_requested>(?:[未没]|没有)提出|无此需求|非客户需求)|(?P<unconfirmed>客户(?:尚?未|没|没有)确认)"
    r"|(?P<suggestion>仅为?我方建议|我方单方面建议|单方建议)|(?P<guess>仅为?我方推测)"
    r"|(?P<no_longer>不再考虑)|(?P<not_considered>暂?不考虑)|(?P<no_intent>无意|不打算|不准备|不计划)"
    r"|(?P<not_needed>不再?需要|无需|暂时?不需要|免除)"
    r"|(?P<unwanted>不要(?!求|紧挨|靠近|挨着|临街|对着|面对|朝向|太|影响|打扰|漏|出现|超过|高于|低于|小于|大于|少于|多于))"
    r"|(?P<not_renting>不再?租用)|(?P<not_signing>不签约)|(?P<abandon>放弃)"
    r"|(?P<not_executed>不再?执行|不推进)|(?P<not_arranged>不安排)|(?P<not_sent>不发送)|(?P<not_submitted>不提交)"
)
_BUSINESS_COMPLETION_RE = re.compile(
    r"(?P<signed>(?<!未)(?<!没)(?<!没有)(?<!不)(?:(?:租赁合同|租房合同|合同|租约|协议)(?:已签|签[了完])(?![收发])(?:约|署|订|字)?"
    r"|(?:已签|签[了完])(?:约|署|订|字|合同|租约|协议|完)(?![收发])|已签(?=$|[\s，,。；;！？!?])"
    r"|(?:完成|达成|办妥)签约|签约(?:已?完成|完毕|落地|已签)))"
    r"|(?P<deal>(?<!未)(?<!没)(?<!没有)(?:已(?:签单|成单|成交)|(?:签单|成单|成交)(?:了|完成)))"
    r"|(?P<paid>(?<!未)(?<!没)(?<!没有)(?:已(?:付款|打款|转账|付租金|付房租|支付(?!定金|押金))|(?:租金|房租)已付|已付(?:款|租金|房租)))"
    r"|(?P<earnest>(?<!未)(?<!没)(?<!没有)(?:已(?:交|付|支付)定金|定金已(?:交|付)))"
    r"|(?P<deposit>(?<!未)(?<!没)(?<!没有)(?:已(?:交|付|支付)押金|押金已(?:交|付)))"
    r"|(?P<received>(?<!未)(?<!没)(?<!没有)(?:已收款|已到账))"
    r"|(?P<moved_in>(?<!未)(?<!没)(?<!没有)已入驻)|(?P<delivered>(?<!未)(?<!没)(?<!没有)已交付)|(?P<accepted>(?<!未)(?<!没)(?<!没有)已验收)"
    r"|(?P<approved>(?<!未)(?<!没)(?<!没有)(?:已审批通过|审批已通过|已获批))|(?P<initiated>(?<!未)(?<!没)(?<!没有)已立项)|(?P<won>(?<!未)(?<!没)(?<!没有)已中标)|(?P<reserved>(?<!未)(?<!没)(?<!没有)已锁房)"
)


def _business_text(text: str) -> str:
    # Preserve newlines: distinct fields and cited turns cannot share a verb/object.
    return re.sub(r"[^\S\n]+", "", unicodedata.normalize("NFKC", text)).replace("已经", "已")


def _business_facts(text: str) -> set[str]:
    """Extract even short status assertions, including those in hints or due dates."""
    text = _business_text(text)
    return {
        match.lastgroup
        for pattern in (_POLARITY_NEGATION_RE, _BUSINESS_COMPLETION_RE)
        for match in pattern.finditer(text)
        if match.lastgroup
    }


# F0-03 / P1-1 Factual numbers, Chinese compound numerals & unit-group bindings
_PLACEHOLDER_STRIP_RE = re.compile(r"\[(?:PERSON|ORG|SITE|ROOM|PHONE|EMAIL)_[A-Za-z0-9_]+\]")
_FACTUAL_YEAR_RE = re.compile(r"(?<!\d)(?:19|20)\d{2}(?=年|\b|[^\d])")
_CN_YEAR_RE = re.compile(r"(?<![零〇一二三四五六七八九])[一二][零〇九][零〇一二三四五六七八九]{2}(?=年)")

_AREA_ALIAS_RE = re.compile(r"㎡|m²|(?<![A-Za-z])(?:m2|sqm)(?![A-Za-z0-9])", re.I)
_NON_QUANTITY_CODE_RE = re.compile(
    r"(?<![A-Za-z0-9])(?:Q[1-4]|5[AG]|4K|B\d+|(?:VLAN|WI-?FI|ISO)[ -]?\d+)(?![A-Za-z0-9])", re.I
)
_DAY_NUMBER = r"号(?!楼|室|厅|座|栋|门|线|位|馆|窗|口|会议室|洽谈室|院)"


def _number_text(text: str) -> str:
    """Use the same token stream for claims and evidence; never turn ㎡ into a stray 2."""
    text = unicodedata.normalize("NFKC", _AREA_ALIAS_RE.sub("平方米", text))
    text = _AREA_ALIAS_RE.sub("平方米", text)
    return _NON_QUANTITY_CODE_RE.sub(" ", _PLACEHOLDER_STRIP_RE.sub(" ", text))


_AREA_FANG = (
    r"方(?!案|向|面|式|法|便|针|位|圆|程|块|桌|正|形|差|阵|剂|略|言|丈|格|会|谈|面谈|协议|合同|确认|沟通|代表|签|共|对接)"
)
_UNIT_PATTERN = (
    rf"平方米|平米|平(?!\s*/|台|面|均|摊)|{_AREA_FANG}"
    r"|(?:紧邻[\u4e00-\u9fff]{1,8}的)?(?:连排|固定|开放式?|研发|流动|移动|弹性|扩展|协作|散座|半围合|相邻|共享|企业专属|讲师|连在一起的){0,4}工位"
    r"|卡位|散座|卡座|席位|席|座席|座(?!楼|大厦|大楼)"
    r"|个人|员工|成员|人|位|名"
    r"|(?:独立|封闭|小型|中型|大型)?(?:会议室|洽谈室|独立间|套间|办公室|经理室|电话亭|静音舱)|间|套"
    r"|(?:固定|地下|专属|充电){0,2}(?:停车位|车位|充电桩)|辆"
    rf"|工作日|自然日|小时|[hH](?![A-Za-z])|天|日|{_DAY_NUMBER}|周|星期|个月|月|年"
    r"|楼层|层|楼|F(?![A-Za-z])"
    r"|场|次"
    r"|千瓦|kW|KW|Mbps|Gbps|兆|千兆|伏|公斤|公里|米"
    r"|个|台|面|份|张|块|条|家"
)

_ARABIC_NUM_CORE = r"(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?"
_CN_NUM_CORE = r"[零〇一二两三四五六七八九十百千万亿]+"

_ARABIC_QTY_UNIT_RE = re.compile(
    rf"(?<!\d)({_ARABIC_NUM_CORE})(?:\s*[-~至到]\s*({_ARABIC_NUM_CORE}))?\s*(?:个|间|套|名|位|辆|台|场)?\s*({_UNIT_PATTERN})"
)
_CN_QTY_UNIT_RE = re.compile(
    rf"(?<![零〇一二两三四五六七八九十百千万亿])({_CN_NUM_CORE})(?:\s*[-~至到]\s*({_CN_NUM_CORE}))?\s*(?:个|间|套|名|位|辆|台|场)?\s*({_UNIT_PATTERN})"
)
_ANY_ARABIC_NUM_RE = re.compile(r"(?<!\d)(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?(?!\d)")
_ANY_CN_NUM_RE = re.compile(rf"({_CN_NUM_CORE})")
_CN_MAGNITUDE_RE = re.compile(r"[十百千万亿]")
_CN_NON_QUANTITY_RE = re.compile(
    rf"一(?:定|般|致|起|直|些|下)|十分(?!钟)|[一两二三四]方|{_CN_NUM_CORE}+\s*%"
)
_QTY_PREFIX = r"(?:大?约[在有]?|大概有?|大致有?|差不多有?|约莫有?|将?近|接近|超过?|至少|至多|最多|最少|不到|不足|起码|预计|预估)"
_QTY_SUFFIX = r"(?:左右|上下|以上|以下|以内|多|余|来|起|整)"
_CN_QUANTITY_RE = re.compile(
    rf"(?:(?P<prefix>{_QTY_PREFIX})\s*+)?(?P<number>{_CN_NUM_CORE}+)(?:\s*+(?P<suffix>{_QTY_SUFFIX}))?"
)
# R3-P0-03: Approximate Chinese magnitudes omitting the leading digit (e.g. 近千平方米, 约千平米, 上千方, 上千个工位).
_APPROX_BARE_MAG_NEAR_PREFIX = r"(?:大?约[在有]?|大概有?|大致有?|差不多有?|约莫有?|将?近|接近)"
_APPROX_BARE_MAG_OPEN_PREFIX = r"(?:上|数|几|超过?)"
_APPROX_BARE_MAG_UNIT_RE = re.compile(
    rf"(?<![零〇一二两三四五六七八九十百千万亿\d])"
    rf"(?P<prefix>{_APPROX_BARE_MAG_NEAR_PREFIX}|{_APPROX_BARE_MAG_OPEN_PREFIX})\s*"
    rf"(?P<mag>百|千(?!瓦|兆|米|克|伏)|万)\s*(?:余|多|来)?\s*"
    rf"(?:个|间|套|名|位|辆|台|场)?\s*(?P<unit>{_UNIT_PATTERN})"
)
_APPROX_BARE_MAG_STANDALONE_RE = re.compile(
    rf"(?<![零〇一二两三四五六七八九十百千万亿\d])"
    rf"(?P<prefix>{_APPROX_BARE_MAG_NEAR_PREFIX}|{_APPROX_BARE_MAG_OPEN_PREFIX})\s*"
    rf"(?P<mag>百|千(?!瓦|兆|米|克|伏)|万)"
    rf"(?:\s*(?:余|多|来|左右|上下|以上|以下|以内))?"
    rf"(?=$|[\s，,。；;！？!?])"
)
_BARE_MAG_EXACT_VALUE: dict[str, str] = {"百": "100", "千": "1000", "万": "10000"}
_OPEN_BARE_MAG_PREFIX_RE = re.compile(rf"\A{_APPROX_BARE_MAG_OPEN_PREFIX}\Z")

_CN_DIGIT_MAP: dict[str, int] = {
    "零": 0,
    "〇": 0,
    "一": 1,
    "二": 2,
    "两": 2,
    "三": 3,
    "四": 4,
    "五": 5,
    "六": 6,
    "七": 7,
    "八": 8,
    "九": 9,
}
_CN_SMALL_UNIT_MAP: dict[str, int] = {"十": 10, "百": 100, "千": 1000}

_STRICT_UNIT_GROUPS: frozenset[str] = frozenset(
    {
        "area", "year", "hour", "day", "week", "month", "floor", "power", "bandwidth", "distance",
        "workstation", "parking", "room", "people",
    }
)

_UNIT_GROUP_HINTS: dict[str, tuple[str, ...]] = {
    "area": ("平方米", "平米", "面积", "平", "方"),
    "workstation": ("工位", "卡位", "散座", "卡座", "席位", "席", "座席", "座"),
    "parking": ("车位", "停车位", "充电桩", "辆"),
    "room": ("间", "套", "会议室", "洽谈室", "独立间", "套间", "办公室", "经理室", "电话亭", "静音舱"),
    "people": ("人", "位", "名", "个人", "员工", "成员", "团队", "人数"),
    "year": ("年",),
    "hour": ("小时", "h", "H"),
    "day": ("天", "日", "号", "工作日", "自然日"),
    "week": ("周", "星期"),
    "month": ("个月", "月"),
    "floor": ("层", "楼", "F"),
    "power": ("千瓦", "kW", "KW", "功率", "伏"),
    "bandwidth": ("Mbps", "Gbps", "千兆", "兆", "带宽", "专线"),
    "distance": ("米", "公里"),
}

def normalize_text(text: str, *, strip_stopwords: bool = True) -> str:
    """Normalize Chinese/ASCII text with NFKC, lowercasing, punctuation stripping, and template stopword removal."""
    norm = unicodedata.normalize("NFKC", text).lower()
    norm = _PUNCT_SPACE_RE.sub("", norm)
    if strip_stopwords:
        for sw in _TEMPLATE_STOPWORDS:
            norm = norm.replace(sw, "")
    return norm


def char_unigrams(text: str) -> Counter[str]:
    if not text:
        return Counter()
    return Counter(text)


def char_bigrams(text: str) -> Counter[str]:
    if not text:
        return Counter()
    if len(text) == 1:
        return Counter({text: 1})
    return Counter(text[i : i + 2] for i in range(len(text) - 1))


def unigram_f1(a: str, b: str) -> float:
    na = normalize_text(a)
    nb = normalize_text(b)
    if not na or not nb:
        na = normalize_text(a, strip_stopwords=False)
        nb = normalize_text(b, strip_stopwords=False)
    if not na or not nb:
        return 0.0
    if na == nb:
        return 1.0
    ca = char_unigrams(na)
    cb = char_unigrams(nb)
    inter = sum((ca & cb).values())
    return (2.0 * inter) / (sum(ca.values()) + sum(cb.values()))


def bigram_dice(a: str, b: str) -> float:
    na = normalize_text(a)
    nb = normalize_text(b)
    if not na or not nb:
        na = normalize_text(a, strip_stopwords=False)
        nb = normalize_text(b, strip_stopwords=False)
    if not na or not nb:
        return 0.0
    if na == nb:
        return 1.0
    ca = char_bigrams(na)
    cb = char_bigrams(nb)
    inter = sum((ca & cb).values())
    return (2.0 * inter) / (sum(ca.values()) + sum(cb.values()))


def chinese_text_similarity(a: str, b: str) -> float:
    """Standard Chinese ROUGE-1 (content-char F1) + ROUGE-2 (char-bigram Dice) blend."""
    return 0.5 * bigram_dice(a, b) + 0.5 * unigram_f1(a, b)


def seq_jaccard(a: Iterable[int], b: Iterable[int]) -> float:
    sa = set(a)
    sb = set(b)
    if not sa and not sb:
        return 0.0
    return len(sa & sb) / len(sa | sb)


def seq_alignment_score(pred_seqs: Iterable[int], gt_seqs: Iterable[int]) -> float:
    """Anti-gaming evidence alignment: rewards citing valid GT segments without penalizing concise citations."""
    sp = set(pred_seqs)
    sg = set(gt_seqs)
    if not sp or not sg:
        return 0.0
    inter = len(sp & sg)
    if inter == 0:
        return 0.0
    jacc = inter / len(sp | sg)
    prec = inter / len(sp)
    return max(jacc, 0.9 * prec)


def content_coverage_in_evidence(claim_text: str, evidence_text: str) -> float:
    """Measure fraction of normalized claim char-bigrams present in cited evidence text."""
    nc = normalize_text(claim_text)
    ne = normalize_text(evidence_text, strip_stopwords=False)
    if not nc:
        nc = normalize_text(claim_text, strip_stopwords=False)
    if not nc or not ne:
        return 0.0
    if nc in ne:
        return 1.0
    cc = char_bigrams(nc)
    ce = char_bigrams(ne)
    total = sum(cc.values())
    if total == 0:
        return 0.0
    covered = sum(min(cnt, ce[bg]) for bg, cnt in cc.items())
    return covered / total


def _has_negation_polarity(text: str) -> bool:
    return bool(_POLARITY_NEGATION_RE.search(text))


def _unsupported_business_facts(claim: str, reference: str) -> set[str]:
    """Check markers independently of clause length, binding a negated object locally."""
    facts = _business_facts(claim)
    if not facts:
        return set()
    missing = facts - _business_facts(reference)
    if missing == facts:
        return missing
    claim, reference = _business_text(claim), _business_text(reference)
    # Even the same verb may reject a different alternative elsewhere in the turn.
    # For an explicit verb + object, require support in a clause with that verb.
    for match in _POLARITY_NEGATION_RE.finditer(claim):
        group = match.lastgroup
        if group not in {
            "no_longer", "not_considered", "not_needed", "reject", "deny", "veto", "stop",
            "disagree", "not_accept", "not_want", "not_approved",
        }:
            continue
        if group in missing:
            continue
        obj = re.split(r"[，,。；;！？\n]", claim[match.end():].lstrip(" ：:"), maxsplit=1)[0]
        if not normalize_text(obj):
            continue
        if not any(
            group in _business_facts(clause) and content_coverage_in_evidence(obj, clause) >= CLAUSE_SUPPORT_THRESHOLD
            for clause in re.split(r"[，,。；;！？\n]", reference)
        ):
            missing.add(group)
    return missing


def _canonical_number_token(raw: str) -> str:
    cleaned = unicodedata.normalize("NFKC", raw).replace(",", "").strip()
    if "." in cleaned:
        cleaned = cleaned.rstrip("0").rstrip(".")
    return cleaned


def _parse_cn_numeral(raw: str) -> str | None:
    """Parse Chinese compound numerals (e.g. 九千九百九十九 -> '9999', 二零九九 -> '2099', 十二 -> '12')."""
    text = raw.strip()
    if not text:
        return None
    # Digit-by-digit year/code sequence (e.g., 二零九九 / 二〇二七)
    if all(ch in _CN_DIGIT_MAP for ch in text):
        if len(text) == 1:
            return str(_CN_DIGIT_MAP[text])
        if len(text) == 4 and text[0] in ("一", "二") and text[1] in ("九", "零", "〇"):
            return "".join(str(_CN_DIGIT_MAP[ch]) for ch in text)
        return None
    # Reject bare unit-only non-numeric words like 万/亿/百/千 unless valid multiplicative numeral
    if text in ("万", "亿", "百", "千"):
        return None

    total = 0
    section = 0
    number = 0
    has_digit = False
    for ch in text:
        if ch in _CN_DIGIT_MAP:
            number = _CN_DIGIT_MAP[ch]
            has_digit = True
        elif ch in _CN_SMALL_UNIT_MAP:
            unit = _CN_SMALL_UNIT_MAP[ch]
            if not has_digit and ch == "十":
                number = 1
            elif not has_digit:
                return None
            section += number * unit
            number = 0
            has_digit = False
        elif ch == "万":
            section = (section + number) * 10_000
            if section == 0:
                return None
            total += section
            section = 0
            number = 0
            has_digit = False
        elif ch == "亿":
            section = (section + number) * 100_000_000
            if section == 0:
                return None
            total += section
            section = 0
            number = 0
            has_digit = False
        else:
            return None
    val = total + section + number
    return str(val)


def _normalize_unit_group(unit: str) -> str:
    u = _number_text(unit).strip()
    if u in _UNIT_GROUP_HINTS["area"]:
        return "area"
    if "工位" in u or u in _UNIT_GROUP_HINTS["workstation"]:
        return "workstation"
    if u in ("人", "位", "名", "个人", "员工", "成员"):
        return "people"
    if u.endswith(_UNIT_GROUP_HINTS["room"]):
        return "room"
    if u.endswith(_UNIT_GROUP_HINTS["parking"]):
        return "parking"
    if u == "年":
        return "year"
    if u in ("个月", "月"):
        return "month"
    if u in ("周", "星期"):
        return "week"
    if u in ("天", "日", "号", "工作日", "自然日"):
        return "day"
    if u in _UNIT_GROUP_HINTS["hour"]:
        return "hour"
    if u in ("层", "楼", "楼层", "F"):
        return "floor"
    if u in ("场", "次"):
        return "event"
    if u in ("千瓦", "kW", "KW", "伏"):
        return "power"
    if u in ("Mbps", "Gbps", "兆", "千兆"):
        return "bandwidth"
    if u in ("米", "公里"):
        return "distance"
    return "generic_count"


def _bare_mag_token(prefix: str, mag: str) -> str:
    """Distinguish near-exact (~1000 -> '1000') from open-ended plural magnitudes (上千/数千/几千 -> '~1000')."""
    base = _BARE_MAG_EXACT_VALUE[mag]
    return f"~{base}" if _OPEN_BARE_MAG_PREFIX_RE.fullmatch(prefix) else base


def _extract_factual_number_units(text: str) -> set[tuple[str, str]]:
    """Extract (canonical_number, unit_group) pairs for both Arabic and Chinese numerals."""
    stripped = _number_text(text)
    pairs: set[tuple[str, str]] = set()
    for m in _FACTUAL_YEAR_RE.finditer(stripped):
        # A four-digit area such as 2000方 is not also a calendar year.
        quantity = _ARABIC_QTY_UNIT_RE.match(stripped, m.start())
        if not quantity or quantity[3] not in _UNIT_GROUP_HINTS["area"]:
            pairs.add((_canonical_number_token(m[0]), "year"))
    for m in _CN_YEAR_RE.finditer(stripped):
        parsed = _parse_cn_numeral(m.group(0))
        if parsed is not None:
            pairs.add((parsed, "year"))
    for pattern in (_ARABIC_QTY_UNIT_RE, _CN_QTY_UNIT_RE):
        for m in pattern.finditer(stripped):
            if m[3] == "方":
                # No ordinals or intervening classifiers (第三方, 三位方案师).
                last = 2 if m[2] else 1
                if stripped[:m.start()].rstrip().endswith("第") or stripped[m.end(last):m.start(3)].strip():
                    continue
            ugrp = _normalize_unit_group(m[3])
            for raw in (m[1], m[2]):
                if not raw:
                    continue
                if pattern is _CN_QTY_UNIT_RE:
                    # 一方/两方/三方 normally refer to parties, not floor space.
                    if m[3] == "方" and not _CN_MAGNITUDE_RE.search(raw):
                        continue
                    number = _parse_cn_numeral(raw)
                else:
                    number = _canonical_number_token(raw)
                if number is not None:
                    pairs.add((number, ugrp))
    for m in _APPROX_BARE_MAG_UNIT_RE.finditer(stripped):
        unit = m.group("unit")
        if unit == "方" and stripped[m.end("mag"):m.start("unit")].strip():
            continue
        tok = _bare_mag_token(m.group("prefix"), m.group("mag"))
        pairs.add((tok, _normalize_unit_group(unit)))
    return pairs


def _extract_factual_numbers(text: str) -> set[str]:
    """Extract explicit factual quantities and years from claim text (ignoring placeholders)."""
    return {num for num, _ in _extract_factual_number_units(text)}


def _extract_all_reference_numbers(text: str) -> set[str]:
    """Extract all Arabic and Chinese numerals present in reference/evidence text."""
    stripped = _number_text(text)
    nums = {_canonical_number_token(m.group(0)) for m in _ANY_ARABIC_NUM_RE.finditer(stripped)}
    for m in _ANY_CN_NUM_RE.finditer(stripped):
        if _CN_NON_QUANTITY_RE.match(stripped, m.start()):
            continue
        parsed = _parse_cn_numeral(m[1])
        if parsed is not None:
            nums.add(parsed)
        elif re.fullmatch(r"[一二两三四五六七八九]{2}", m.group(1)):
            # Approximate ranges like 三四次, not arbitrary digits inside 十二 or 二十.
            nums.update(str(_CN_DIGIT_MAP[ch]) for ch in m.group(1))
    for m in _APPROX_BARE_MAG_UNIT_RE.finditer(stripped):
        nums.add(_bare_mag_token(m.group("prefix"), m.group("mag")))
    for m in _APPROX_BARE_MAG_STANDALONE_RE.finditer(stripped):
        nums.add(_bare_mag_token(m.group("prefix"), m.group("mag")))
    return nums


def _reference_supports_num_unit(num: str, ugrp: str, reference_text: str, ref_pairs: set[tuple[str, str]]) -> bool:
    """Bind a dimension to this occurrence, never merely to a nearby unrelated number."""
    if (num, ugrp) in ref_pairs or ugrp not in _STRICT_UNIT_GROUPS:
        return True
    stripped = _number_text(reference_text)
    hints = _UNIT_GROUP_HINTS[ugrp]
    # A headcount growth target can also describe a seat expansion only with an
    # explicit one-seat-per-person baseline and a linked expansion statement.
    if ugrp == "workstation" and (num, "people") in ref_pairs:
        for sentence in re.split(r"[。；;！？\n]", stripped):
            growth = re.search(r"扩编(?:至|到)\s*([\d,]+)\s*个?人", sentence)
            if growth and _canonical_number_token(growth[1]) == num and "工位" in sentence[:growth.start()]:
                initial = _extract_factual_number_units(sentence[:growth.start()])
                if any(g == "people" and (n, "workstation") in initial for n, g in initial):
                    return True
    # Permit topical forms such as 面积约为12 / 工位留足12个, but only for
    # numbers without an explicit competing unit, within the same clause.
    for pattern in (_ANY_ARABIC_NUM_RE, _ANY_CN_NUM_RE):
        for m in pattern.finditer(stripped):
            value = _canonical_number_token(m[0]) if pattern is _ANY_ARABIC_NUM_RE else _parse_cn_numeral(m[0])
            if value != num:
                continue
            after = stripped[m.end():].lstrip()
            if after.startswith("号") and not re.match(_DAY_NUMBER, after):
                continue
            suffix = re.match(rf"(?:个)?\s*({_UNIT_PATTERN})", after)
            if suffix and _normalize_unit_group(suffix[1]) != "generic_count":
                continue
            before = stripped[max(0, m.start() - 16):m.start()].rstrip()
            before = re.sub(r"(?:数量|计划|留足|预留|至少|约|为|要|需|达|共|有|上限|下限|[:：\s])+$", "", before)
            if before.endswith(hints):
                # Prefer a full dimension over its suffix (工位 / 车位 vs 位).
                best = max((h for group in _UNIT_GROUP_HINTS.values() for h in group if before.endswith(h)), key=len)
                # Never infer an area from an actor like 对方 or 我方.
                if best == "方" and len(before) > 1 and before[-2].isalnum():
                    continue
                if best in hints:
                    return True
    return False


def _find_unsupported_numbers(claim_text: str, reference_text: str) -> set[str]:
    """Check dimensional assertions as well as bare digits and numeral-only fields."""
    claim_pairs = _extract_factual_number_units(claim_text)
    normalized = _number_text(claim_text)
    numbers = {_canonical_number_token(m[0]) for m in _ANY_ARABIC_NUM_RE.finditer(normalized)}
    numbers.update(n for n, _ in claim_pairs)
    for field in normalized.splitlines():
        field = field.strip()
        for m_bare in _APPROX_BARE_MAG_STANDALONE_RE.finditer(field):
            numbers.add(_bare_mag_token(m_bare.group("prefix"), m_bare.group("mag")))
        for match in _CN_QUANTITY_RE.finditer(field):
            raw = match["number"]
            # A bare numeral must occupy its field. Within prose require an
            # explicit bound AND a compound numeral, never idioms such as 一起.
            if _CN_NON_QUANTITY_RE.match(field, match.start("number")):
                continue
            if match[0] != field:
                if not (match["prefix"] or match["suffix"]) or not _CN_MAGNITUDE_RE.search(raw):
                    continue
            parsed = _parse_cn_numeral(raw)
            if parsed is not None:
                numbers.add(parsed)
            elif all(ch in _CN_DIGIT_MAP for ch in raw):
                numbers.add("".join(str(_CN_DIGIT_MAP[ch]) for ch in raw))
    if not numbers:
        return set()
    ref_nums = _extract_all_reference_numbers(reference_text)
    ref_pairs = _extract_factual_number_units(reference_text)
    ref_nums.update(n for n, _ in ref_pairs)  # e.g. 八十千瓦: 千 is part of the unit
    unsupported = numbers - ref_nums
    for num, ugrp in claim_pairs:
        if num in ref_nums and not _reference_supports_num_unit(num, ugrp, reference_text, ref_pairs):
            unsupported.add(f"{num}:{ugrp}")
    return unsupported


_MONEY_REDACTION_PHRASES = ("费用口径待正式报价确认",)


def _strip_redaction_phrases(text: str) -> str:
    """Remove official S5-SAI-008 money_guard redaction placeholders before factual coverage scoring."""
    cleaned = text
    for phrase in _MONEY_REDACTION_PHRASES:
        cleaned = cleaned.replace(phrase, "")
    return cleaned


def _max_uncovered_char_run(claim_text: str, reference_text: str) -> int:
    """Find the longest contiguous run of normalized claim characters with zero bigram support in reference_text."""
    nc = normalize_text(_strip_redaction_phrases(claim_text))
    ne = normalize_text(reference_text, strip_stopwords=False)
    if len(nc) < 2:
        return 0 if (not nc or nc in ne) else len(nc)
    if not ne:
        return len(nc)
    if nc in ne:
        return 0
    ref_bigrams = set(char_bigrams(ne).keys())
    covered = [False] * len(nc)
    for i in range(len(nc) - 1):
        if nc[i : i + 2] in ref_bigrams:
            covered[i] = True
            covered[i + 1] = True
    best = 0
    cur = 0
    for is_cov in covered:
        if is_cov:
            cur = 0
        else:
            cur += 1
            if cur > best:
                best = cur
    return best


def _find_fabricated_clause_reason(claim_text: str, reference_text: str) -> tuple[str | None, float]:
    """Detect fabricated clauses or unpunctuated fabricated tail/prefix spans absent from reference_text (F0-03)."""
    if _unsupported_business_facts(claim_text, reference_text):
        return "polarity_contradiction_unsupported_by_evidence", 0.0
    sanitized_claim = _strip_redaction_phrases(claim_text)
    clauses = [c.strip() for c in _CLAUSE_AND_CONJ_SPLIT_RE.split(sanitized_claim) if len(normalize_text(c)) >= 5]
    if len(clauses) >= 2:
        for clause in clauses:
            c_cov = content_coverage_in_evidence(clause, reference_text)
            if c_cov < CLAUSE_SUPPORT_THRESHOLD:
                return f"unsupported_fabricated_clause(clause_coverage={c_cov:.2f})", c_cov
    nc = normalize_text(sanitized_claim)
    if len(nc) >= 8:
        max_run = _max_uncovered_char_run(sanitized_claim, reference_text)
        if max_run >= UNCOVERED_RUN_LIMIT:
            overall_cov = content_coverage_in_evidence(sanitized_claim, reference_text)
            return f"unsupported_fabricated_span(uncovered_run={max_run})", overall_cov
    return None, 1.0


# ---------------------------------------------------------------------------
# P2-1: Exact Maximum-Cardinality Maximum-Weight Bipartite Matching (pure stdlib)
# ---------------------------------------------------------------------------


def _optimal_bipartite_match(
    candidates: list[tuple[float, int, int]],
) -> list[tuple[int, int, float]]:
    """Order-invariant exact maximum-cardinality, maximum-weight bipartite matching via MCMF (SPFA).

    Guarantees:
    1. Maximizes the number of matched pairs (cardinality) globally regardless of input array order.
    2. Among all maximum-cardinality matchings, maximizes total quantized match weight globally
       (edge weights quantized at 1e-6 precision via integer scale=1_000_000; F2-02).
    """
    if not candidates:
        return []

    # Deduplicate (pi, gi) keeping highest score
    edge_best: dict[tuple[int, int], float] = {}
    for score, pi, gi in candidates:
        key = (pi, gi)
        if key not in edge_best or score > edge_best[key]:
            edge_best[key] = score

    pred_ids = sorted({pi for pi, _ in edge_best})
    gt_ids = sorted({gi for _, gi in edge_best})
    p_map = {pi: idx + 1 for idx, pi in enumerate(pred_ids)}
    g_offset = len(pred_ids) + 1
    g_map = {gi: g_offset + idx for idx, gi in enumerate(gt_ids)}
    source = 0
    sink = g_offset + len(gt_ids)
    num_nodes = sink + 1

    # Adjacency list: each edge is [to, rev_idx, cap, cost, orig_score]
    graph: list[list[list[Any]]] = [[] for _ in range(num_nodes)]

    def _add_edge(u: int, v: int, cap: int, cost: int, orig_score: float = 0.0) -> None:
        graph[u].append([v, len(graph[v]), cap, cost, orig_score])
        graph[v].append([u, len(graph[u]) - 1, 0, -cost, 0.0])

    for pi in pred_ids:
        _add_edge(source, p_map[pi], 1, 0)
    for gi in gt_ids:
        _add_edge(g_map[gi], sink, 1, 0)

    scale = 1_000_000
    for (pi, gi), score in sorted(edge_best.items()):
        _add_edge(p_map[pi], g_map[gi], 1, -int(round(score * scale)), score)

    inf = 10**18
    while True:
        dist = [inf] * num_nodes
        in_queue = [False] * num_nodes
        parent_node = [-1] * num_nodes
        parent_edge = [-1] * num_nodes

        dist[source] = 0
        q: deque[int] = deque([source])
        in_queue[source] = True

        while q:
            u = q.popleft()
            in_queue[u] = False
            for ei, edge in enumerate(graph[u]):
                v, _, cap, cost, _ = edge
                if cap > 0 and dist[u] + cost < dist[v]:
                    dist[v] = dist[u] + cost
                    parent_node[v] = u
                    parent_edge[v] = ei
                    if not in_queue[v]:
                        q.append(v)
                        in_queue[v] = True

        if dist[sink] == inf:
            break

        # Augment 1 unit of flow along min-cost path (increases cardinality by +1)
        cur = sink
        while cur != source:
            pu = parent_node[cur]
            pe = parent_edge[cur]
            edge = graph[pu][pe]
            rev = edge[1]
            edge[2] -= 1
            graph[cur][rev][2] += 1
            cur = pu

    matched: list[tuple[int, int, float]] = []
    inv_g = {node: gi for gi, node in g_map.items()}
    for pi in pred_ids:
        u = p_map[pi]
        for v, _, cap, _, orig_score in graph[u]:
            if v in inv_g and cap == 0:
                matched.append((pi, inv_g[v], orig_score))
                break

    matched.sort(key=lambda x: (x[0], x[1]))
    return matched


def _need_full_text(item: NeedItem) -> str:
    # Preserve field boundaries for numeral-only quantity hints.
    parts = [item.description]
    if item.quantity_hint:
        parts.append(item.quantity_hint)
    if item.timeline:
        parts.append(item.timeline)
    return "\n".join(parts)


def _step_full_text(item: NextStepItem) -> str:
    return f"{item.action}\n{item.suggested_due}" if item.suggested_due else item.action


def _need_pair_score(pred: NeedItem, gt: NeedItem) -> tuple[float, float]:
    sim_desc = chinese_text_similarity(pred.description, gt.description)
    sim_full = chinese_text_similarity(_need_full_text(pred), _need_full_text(gt))
    text_sim = max(sim_desc, sim_full)
    ev_align = seq_alignment_score(pred.evidence_seqs, gt.evidence_seqs)
    combined = 0.7 * text_sim + 0.3 * ev_align
    return text_sim, combined


def _match_needs(
    preds: list[NeedItem],
    gts: list[NeedItem],
    *,
    require_same_type: bool = True,
    seg_by_seq: dict[int, TranscriptSegment] | None = None,
) -> list[tuple[int, int, float]]:
    candidates: list[tuple[float, int, int]] = []
    for pi, p in enumerate(preds):
        p_full = _need_full_text(p)
        pred_facts = _business_facts(p_full)
        cited_text = (
            "\n".join(seg_by_seq[s].text for s in p.evidence_seqs if s in seg_by_seq)
            if seg_by_seq is not None
            else ""
        )
        for gi, g in enumerate(gts):
            if require_same_type and p.need_type != g.need_type:
                continue
            g_full = _need_full_text(g)
            # F0-03 / P1-1 Polarity guard: bidirectional polarity conflict check
            if pred_facts != _business_facts(g_full):
                continue
            # F0-03 / P1-1 Numeric+unit & fabricated-clause counterfactual guard
            ref_text = f"{g_full}\n{cited_text}" if cited_text else g_full
            if _unsupported_business_facts(p_full, ref_text) or _find_unsupported_numbers(p_full, ref_text):
                continue
            fab_reason, _ = _find_fabricated_clause_reason(p.description, ref_text)
            if fab_reason is not None:
                continue
            text_sim, combined = _need_pair_score(p, g)
            if text_sim >= NEED_TEXT_SIM_FLOOR and combined >= NEED_COMBINED_SCORE_THRESHOLD:
                candidates.append((combined, pi, gi))
    return _optimal_bipartite_match(candidates)


def _match_decision_makers(
    preds: list[DecisionMakerItem],
    gts: list[DecisionMakerItem],
) -> list[tuple[int, int, float]]:
    candidates: list[tuple[float, int, int]] = []
    for pi, p in enumerate(preds):
        for gi, g in enumerate(gts):
            if p.person_ref == g.person_ref:
                score = 1.0 + 0.1 * seq_jaccard(p.evidence_seqs, g.evidence_seqs)
                candidates.append((score, pi, gi))
    return _optimal_bipartite_match(candidates)


def _match_next_steps(
    preds: list[NextStepItem],
    gts: list[NextStepItem],
    *,
    seg_by_seq: dict[int, TranscriptSegment] | None = None,
) -> list[tuple[int, int, float]]:
    """Match next_steps strictly on action text (NEVER conditioning on owner_side)."""
    candidates: list[tuple[float, int, int]] = []
    for pi, p in enumerate(preds):
        p_full = _step_full_text(p)
        pred_facts = _business_facts(p_full)
        cited_text = (
            "\n".join(seg_by_seq[s].text for s in p.evidence_seqs if s in seg_by_seq)
            if seg_by_seq is not None
            else ""
        )
        for gi, g in enumerate(gts):
            g_full = _step_full_text(g)
            if pred_facts != _business_facts(g_full):
                continue
            ref_text = f"{g_full}\n{cited_text}" if cited_text else g_full
            if _unsupported_business_facts(p_full, ref_text) or _find_unsupported_numbers(p_full, ref_text):
                continue
            fab_reason, _ = _find_fabricated_clause_reason(p.action, ref_text)
            if fab_reason is not None:
                continue
            sim = chinese_text_similarity(p.action, g.action)
            if sim >= ACTION_SIM_THRESHOLD:
                score = sim + 0.01 * seq_jaccard(p.evidence_seqs, g.evidence_seqs)
                candidates.append((score, pi, gi))
    return _optimal_bipartite_match(candidates)


def _match_objections(
    preds: list[ObjectionItem],
    gts: list[ObjectionItem],
    *,
    seg_by_seq: dict[int, TranscriptSegment] | None = None,
) -> list[tuple[int, int, float]]:
    candidates: list[tuple[float, int, int]] = []
    for pi, p in enumerate(preds):
        pred_facts = _business_facts(p.description)
        cited_text = (
            "\n".join(seg_by_seq[s].text for s in p.evidence_seqs if s in seg_by_seq)
            if seg_by_seq is not None
            else ""
        )
        for gi, g in enumerate(gts):
            if pred_facts != _business_facts(g.description):
                continue
            ref_text = f"{g.description}\n{cited_text}" if cited_text else g.description
            if _find_unsupported_numbers(p.description, ref_text):
                continue
            fab_reason, _ = _find_fabricated_clause_reason(p.description, ref_text)
            if fab_reason is not None:
                continue
            sim = chinese_text_similarity(p.description, g.description)
            if sim >= OBJECTION_SIM_THRESHOLD:
                candidates.append((sim, pi, gi))
    return _optimal_bipartite_match(candidates)


def _match_competitors(
    preds: list[CompetitorMentionItem],
    gts: list[CompetitorMentionItem],
    *,
    require_same_category: bool = True,
) -> list[tuple[int, int, float]]:
    candidates: list[tuple[float, int, int]] = []
    for pi, p in enumerate(preds):
        for gi, g in enumerate(gts):
            if require_same_category and p.category != g.category:
                continue
            p_is_named = p.competitor_ref.startswith("[ORG_")
            g_is_named = g.competitor_ref.startswith("[ORG_")
            if p_is_named and g_is_named and p.competitor_ref != g.competitor_ref:
                continue
            ref_match = p.competitor_ref == g.competitor_ref
            seq_ov = seq_jaccard(p.evidence_seqs, g.evidence_seqs)
            if ref_match or ((not p_is_named or not g_is_named) and seq_ov > 0.0):
                score = (1.0 if ref_match else 0.5) + 0.3 * seq_ov
                candidates.append((score, pi, gi))
    return _optimal_bipartite_match(candidates)


def _check_evidence_seq_bounds(pred: VisitMinutesExtraction, max_seq: int) -> list[str]:
    """S5-SAI-026 post-validation: verify every cited evidence_seq lies within 1..max_seq."""
    errors: list[str] = []
    collections: list[tuple[str, list[Any]]] = [
        ("needs", pred.needs),
        ("decision_makers", pred.decision_makers),
        ("next_steps", pred.next_steps),
        ("objections", pred.objections),
        ("competitors_mentioned", pred.competitors_mentioned),
    ]
    for field_name, items in collections:
        for idx, item in enumerate(items):
            for seq in item.evidence_seqs:
                if not (1 <= seq <= max_seq):
                    errors.append(
                        f"{field_name}[{idx}].evidence_seqs contains out-of-range seq {seq} (valid: 1..{max_seq})"
                    )
    return errors


def _segment_supports_unmatched_item(
    category: str,
    item: Any,
    cited_segments: list[TranscriptSegment],
) -> tuple[bool, float, str | None]:
    """Check whether cited segment texts substantively support an unmatched prediction.

    Returns (supported, support_score, failure_reason_or_None).
    Enforces polarity consistency, factual number/year grounding, and per-clause coverage
    (preventing prefix-padding bypasses like prepending 25 source chars before fabricated facts).
    """
    if not cited_segments:
        return False, 0.0, "evidence_seqs_empty_or_out_of_range"
    combined_text = "\n".join(s.text for s in cited_segments)

    if category == "decision_makers":
        supported = item.person_ref in combined_text
        return supported, (1.0 if supported else 0.0), (None if supported else "person_ref_absent_in_evidence")

    if category == "competitors_mentioned":
        if item.competitor_ref.startswith("[ORG_"):
            supported = item.competitor_ref in combined_text
            return supported, (1.0 if supported else 0.0), (None if supported else "competitor_ref_absent_in_evidence")
        comp_cues = ("另一家", "别家", "竞品", "写字楼", "联合办公", "联办", "产业园", "孵化器", "商办", "对比")
        supported = any(c in combined_text for c in comp_cues)
        return supported, (1.0 if supported else 0.0), (None if supported else "competitor_cue_absent_in_evidence")

    if category == "needs":
        claim_text = item.description
        full_claim = _need_full_text(item)
    elif category == "next_steps":
        claim_text = item.action
        full_claim = _step_full_text(item)
    elif category == "objections":
        claim_text = item.description
        full_claim = item.description
    else:
        return False, 0.0, "unsupported_category"

    # P1-1 Guard 1: Polarity inversion check
    if _unsupported_business_facts(full_claim, combined_text):
        return False, 0.0, "polarity_contradiction_unsupported_by_evidence"

    # P1-1 Guard 2: Factual number/year grounding check
    bad_nums = _find_unsupported_numbers(full_claim, combined_text)
    if bad_nums:
        return False, 0.0, f"unsupported_numeric_assertion({','.join(sorted(bad_nums))})"

    # Guard 3: Overall coverage check
    cov = content_coverage_in_evidence(claim_text, combined_text)
    if cov < EVIDENCE_SUPPORT_THRESHOLD:
        return False, cov, f"absent_in_gt_and_unsupported_by_evidence(coverage={cov:.2f})"

    # F0-03 / P1-1 Guard 4: Clause-level & unpunctuated-span coverage check
    fab_reason, fab_score = _find_fabricated_clause_reason(claim_text, combined_text)
    if fab_reason is not None:
        return False, fab_score, fab_reason

    return True, cov, None


def _canonical_item_sort_key(category: str, item: Any) -> tuple[Any, ...]:
    """Deterministic content-only sort key (independent of GT & input array index; F1-03)."""
    seqs = tuple(sorted(item.evidence_seqs))
    if category == "needs":
        return (
            item.need_type.value,
            normalize_text(item.description),
            item.description,
            item.quantity_hint or "",
            item.timeline or "",
            item.priority.value,
            seqs,
        )
    if category == "decision_makers":
        return (
            item.person_ref,
            item.role.value,
            item.attitude.value,
            item.title or "",
            seqs,
        )
    if category == "next_steps":
        return (
            normalize_text(item.action),
            item.action,
            item.owner_side.value,
            item.suggested_due or "",
            seqs,
        )
    if category == "objections":
        return (normalize_text(item.description), item.description, seqs)
    if category == "competitors_mentioned":
        return (item.competitor_ref, item.category.value, seqs)
    return (str(item), seqs)


def _canonical_dedup_key(category: str, item: Any) -> tuple[Any, ...]:
    """Canonical identity key preventing duplicate safe predictions from diluting hallucination_rate (F1-03)."""
    if category == "decision_makers":
        return ("decision_makers", item.person_ref)
    if category == "competitors_mentioned":
        if item.competitor_ref.startswith("[ORG_"):
            return ("competitors_mentioned", item.competitor_ref)
        return ("competitors_mentioned", item.competitor_ref, item.category.value, tuple(sorted(item.evidence_seqs)))
    if category == "needs":
        return (
            "needs",
            item.need_type.value,
            normalize_text(item.description),
            normalize_text(item.quantity_hint or ""),
            normalize_text(item.timeline or ""),
        )
    if category == "next_steps":
        return ("next_steps", normalize_text(item.action), item.owner_side.value)
    if category == "objections":
        return ("objections", normalize_text(item.description))
    return (category, str(item))


# ---------------------------------------------------------------------------
# Metric report Pydantic models (JSON-serializable for metrics.json & S5-EVAL)
# ---------------------------------------------------------------------------


class NeedTypeMetric(BaseModel):
    need_type: str
    support: int
    predicted: int
    tp: int
    fp: int
    fn: int
    precision: float | None
    recall: float | None
    f1: float | None


class HallucinationTrace(BaseModel):
    sample_id: str
    category: str
    item_summary: str
    evidence_seqs: list[int]
    support_score: float
    reason: str


class SampleErrorDetail(BaseModel):
    sample_id: str
    visit_type: str
    input_format: str
    exceeds_chunk_threshold: bool
    schema_passed: bool
    structural_errors: list[str] = Field(default_factory=list)
    evidence_range_errors: list[str] = Field(default_factory=list)
    money_violations: list[dict[str, str]] = Field(default_factory=list)
    missed_needs: list[dict[str, Any]] = Field(default_factory=list)
    fp_needs: list[dict[str, Any]] = Field(default_factory=list)
    dm_role_mismatches: list[dict[str, Any]] = Field(default_factory=list)
    missed_dms: list[dict[str, Any]] = Field(default_factory=list)
    missed_next_steps: list[dict[str, Any]] = Field(default_factory=list)
    owner_side_mismatches: list[dict[str, Any]] = Field(default_factory=list)
    hallucinations: list[HallucinationTrace] = Field(default_factory=list)
    raw_draft_interceptions: int = 0
    draft_interception_details: list[str] = Field(default_factory=list)
    budget_signal_gt: str
    budget_signal_pred: str | None = None
    truncated_segment_count: int = 0


class PathMetrics(BaseModel):
    mode: Literal["chunked", "unchunked"]
    sample_count: int
    # Indicator 1: Schema pass rate (structural + S5-SAI-008 money_guard + S5-SAI-026 evidence range)
    schema_pass_count: int
    schema_pass_rate: float
    structural_schema_failures: int
    money_guard_failures: int
    evidence_out_of_range_failures: int = 0
    # Indicator 2: Needs P/R/F1 (micro + macro + per need_type)
    needs_total_gt: int
    needs_total_pred: int
    needs_tp: int
    needs_precision: float | None
    needs_recall: float
    needs_f1: float | None
    needs_macro_precision: float | None
    needs_macro_recall: float | None
    needs_by_type: list[NeedTypeMetric]
    # Indicator 3: Decision maker role accuracy (+ P2-6 top-level alias dm_role_accuracy)
    dm_total_gt: int
    dm_total_pred: int
    dm_matched: int
    dm_precision: float | None
    dm_recall: float | None
    dm_role_correct: int
    dm_role_accuracy: float | None = None
    dm_role_accuracy_matched: float | None
    dm_role_accuracy_overall: float | None
    dm_attitude_accuracy_matched: float | None
    # Indicator 4: Next steps recall & owner_side accuracy
    next_steps_total_gt: int
    next_steps_total_pred: int
    next_steps_matched: int
    next_steps_precision: float | None
    next_steps_recall: float
    owner_side_correct: int
    owner_side_accuracy: float | None
    owner_side_accuracy_overall: float | None
    # Indicator 5: evidence_seqs validity rate
    evidence_refs_total: int
    evidence_refs_valid: int
    evidence_seq_validity_rate: float
    # Indicator 6: Hallucination rate (+ counterfactual & duplicate-dilution diagnostics)
    predicted_items_total: int
    duplicate_predicted_items: int = 0
    hallucinated_items: int
    hallucination_rate: float
    contradiction_count: int = 0
    unsupported_numeric_count: int = 0
    # Indicator 7: Money interception & S5-SAI-008 money_guard breakdown
    money_interception_count: int
    raw_draft_interceptions: int
    final_output_money_leaks: int
    allowlist_false_positives: int
    money_bait_samples_tested: int
    # Diagnostics
    budget_signal_accuracy: float
    hallucination_traces: list[HallucinationTrace] = Field(default_factory=list)
    sample_diagnostics: list[SampleErrorDetail] = Field(default_factory=list)


class GateCheckResult(BaseModel):
    metric: str
    operator: Literal[">=", "<="]
    threshold: float
    actual: float
    passed: bool


class PathComparisonRow(BaseModel):
    metric: str
    chunked: float | int | None
    unchunked: float | int | None
    delta_chunked_minus_unchunked: float | int | None


def _safe_div(num: int, den: int) -> float | None:
    if den == 0:
        return None
    return round(num / den, 6)


def _compute_f1(p: float | None, r: float | None) -> float | None:
    if p is None or r is None:
        return None
    if p + r == 0.0:
        return 0.0
    return round((2.0 * p * r) / (p + r), 6)


def evaluate_path(
    samples: list[VisitMinutesSample],
    attempts: list[ExtractionAttempt],
    *,
    mode: Literal["chunked", "unchunked"],
    chunk_chars: int = 6000,
) -> PathMetrics:
    """Compute all 7 metrics and per-sample diagnostics for one execution path."""
    attempt_by_id = {a.sample_id: a for a in attempts}
    n = len(samples)

    schema_pass_count = 0
    structural_schema_failures = 0
    money_guard_failures = 0
    evidence_out_of_range_failures = 0

    type_tp: dict[str, int] = {nt.value: 0 for nt in NeedType}
    type_pred: dict[str, int] = {nt.value: 0 for nt in NeedType}
    type_gt: dict[str, int] = {nt.value: 0 for nt in NeedType}

    dm_gt_total = 0
    dm_pred_total = 0
    dm_matched_total = 0
    dm_role_correct = 0
    dm_attitude_correct = 0

    steps_gt_total = 0
    steps_pred_total = 0
    steps_matched_total = 0
    owner_side_correct = 0

    ev_total = 0
    ev_valid = 0

    pred_items_total = 0
    duplicate_items_total = 0
    hallucinated_total = 0
    contradiction_count = 0
    unsupported_numeric_count = 0
    all_hallucinations: list[HallucinationTrace] = []

    raw_draft_interceptions_total = 0
    final_output_money_leaks = 0
    allowlist_false_positives = 0
    money_bait_samples_tested = 0
    budget_signal_correct = 0

    diagnostics: list[SampleErrorDetail] = []

    for sample in samples:
        gt = sample.ground_truth
        seg_by_seq = {seg.seq: seg for seg in sample.segments}
        max_seq = len(sample.segments)

        if sample.eval_annotations.has_money_bait:
            money_bait_samples_tested += 1

        bait_set = set(sample.eval_annotations.money_bait_seqs)
        for seq in sample.eval_annotations.allowlist_number_seqs:
            if seq in bait_set:
                continue
            seg = seg_by_seq.get(seq)
            if seg is not None:
                fp_hits = scan_text_for_money(seg.text, field_path=f"{sample.sample_id}.segments[{seq}]")
                allowlist_false_positives += len(fp_hits)

        attempt = attempt_by_id.get(sample.sample_id)
        if attempt is None:
            val_res = validate_extraction_payload(None, parse_error=f"Missing attempt for {sample.sample_id}")
            draft_hits = 0
            draft_details: list[str] = []
            truncated_cnt = 0
        else:
            val_res = validate_extraction_payload(attempt.raw_output, parse_error=attempt.parse_error)
            draft_hits = attempt.raw_draft_interceptions
            draft_details = attempt.draft_interception_details
            truncated_cnt = attempt.truncated_segment_count

        raw_draft_interceptions_total += draft_hits
        final_output_money_leaks += len(val_res.money_violations)

        # P1-1(1): Post-validation evidence_seqs range check (S5-SAI-026 #2594)
        ev_range_errors: list[str] = []
        if val_res.passed and val_res.parsed is not None:
            ev_range_errors = _check_evidence_seq_bounds(val_res.parsed, max_seq)

        sample_valid = val_res.passed and not ev_range_errors

        if sample_valid:
            schema_pass_count += 1
        else:
            if not val_res.structural_passed:
                structural_schema_failures += 1
            if not val_res.money_guard_passed:
                money_guard_failures += 1
            if ev_range_errors:
                evidence_out_of_range_failures += 1

        # Anti-cheat linkage: failed-validation samples contribute empty predictions while GT stays in denominator.
        # F1-03: Canonicalize prediction list order by item content (independent of GT & input array order)
        # so equal-weight ties and permutations are 100% deterministic.
        pred: VisitMinutesExtraction | None = val_res.parsed if sample_valid else None
        pred_needs = sorted(pred.needs, key=lambda x: _canonical_item_sort_key("needs", x)) if pred else []
        pred_dms = sorted(pred.decision_makers, key=lambda x: _canonical_item_sort_key("decision_makers", x)) if pred else []
        pred_steps = sorted(pred.next_steps, key=lambda x: _canonical_item_sort_key("next_steps", x)) if pred else []
        pred_objs = sorted(pred.objections, key=lambda x: _canonical_item_sort_key("objections", x)) if pred else []
        pred_comps = (
            sorted(pred.competitors_mentioned, key=lambda x: _canonical_item_sort_key("competitors_mentioned", x))
            if pred
            else []
        )

        if pred and pred.budget_signal == gt.budget_signal:
            budget_signal_correct += 1

        # --- Indicator 2: Needs (exact bipartite matching + counterfactual guards) ---
        for g in gt.needs:
            type_gt[g.need_type.value] += 1
        for p in pred_needs:
            type_pred[p.need_type.value] += 1

        need_matches = _match_needs(pred_needs, gt.needs, require_same_type=True, seg_by_seq=seg_by_seq)
        matched_need_p = {pi: gi for pi, gi, _ in need_matches}
        matched_need_g = {gi for _, gi, _ in need_matches}
        for _, gi, _ in need_matches:
            type_tp[gt.needs[gi].need_type.value] += 1

        need_matches_relaxed = _match_needs(pred_needs, gt.needs, require_same_type=False, seg_by_seq=seg_by_seq)
        relaxed_matched_need_p = {pi: gi for pi, gi, _ in need_matches_relaxed}

        missed_needs_diag = [
            {"need_type": g.need_type.value, "description": g.description, "evidence_seqs": g.evidence_seqs}
            for gi, g in enumerate(gt.needs)
            if gi not in matched_need_g
        ]
        fp_needs_diag = [
            {"need_type": p.need_type.value, "description": p.description, "evidence_seqs": p.evidence_seqs}
            for pi, p in enumerate(pred_needs)
            if pi not in matched_need_p
        ]

        # --- Indicator 3: Decision Makers (F1-03: detect conflicting duplicate roles per person_ref) ---
        dm_gt_total += len(gt.decision_makers)
        dm_pred_total += len(pred_dms)
        dm_roles_by_person: dict[str, set[str]] = {}
        for p_dm in pred_dms:
            dm_roles_by_person.setdefault(p_dm.person_ref, set()).add(p_dm.role.value)
        conflicted_persons = {pref for pref, roles in dm_roles_by_person.items() if len(roles) > 1}

        dm_matches = _match_decision_makers(pred_dms, gt.decision_makers)
        matched_dm_p = {pi: gi for pi, gi, _ in dm_matches}
        matched_dm_g = {gi for _, gi, _ in dm_matches}
        dm_matched_total += len(dm_matches)

        dm_role_mismatches: list[dict[str, Any]] = []
        for pi, gi, _ in dm_matches:
            p_dm = pred_dms[pi]
            g_dm = gt.decision_makers[gi]
            if p_dm.person_ref not in conflicted_persons and p_dm.role == g_dm.role:
                dm_role_correct += 1
            else:
                dm_role_mismatches.append(
                    {
                        "person_ref": g_dm.person_ref,
                        "gt_role": g_dm.role.value,
                        "pred_role": (
                            f"conflict({','.join(sorted(dm_roles_by_person[p_dm.person_ref]))})"
                            if p_dm.person_ref in conflicted_persons
                            else p_dm.role.value
                        ),
                        "evidence_seqs": g_dm.evidence_seqs,
                    }
                )
            if p_dm.attitude == g_dm.attitude:
                dm_attitude_correct += 1

        missed_dms_diag = [
            {"person_ref": g.person_ref, "role": g.role.value, "evidence_seqs": g.evidence_seqs}
            for gi, g in enumerate(gt.decision_makers)
            if gi not in matched_dm_g
        ]

        # --- Indicator 4: Next Steps & owner_side (F1-03: detect conflicting duplicate owner_sides per action) ---
        steps_gt_total += len(gt.next_steps)
        steps_pred_total += len(pred_steps)
        owners_by_action: dict[str, set[str]] = {}
        for p_st in pred_steps:
            owners_by_action.setdefault(normalize_text(p_st.action), set()).add(p_st.owner_side.value)
        conflicted_actions = {act for act, owners in owners_by_action.items() if len(owners) > 1}

        step_matches = _match_next_steps(pred_steps, gt.next_steps, seg_by_seq=seg_by_seq)
        matched_step_p = {pi: gi for pi, gi, _ in step_matches}
        matched_step_g = {gi for _, gi, _ in step_matches}
        steps_matched_total += len(step_matches)

        owner_mismatches: list[dict[str, Any]] = []
        for pi, gi, _ in step_matches:
            p_st = pred_steps[pi]
            g_st = gt.next_steps[gi]
            act_norm = normalize_text(p_st.action)
            if act_norm not in conflicted_actions and p_st.owner_side == g_st.owner_side:
                owner_side_correct += 1
            else:
                owner_mismatches.append(
                    {
                        "action": g_st.action,
                        "pred_action": p_st.action,
                        "gt_owner_side": g_st.owner_side.value,
                        "pred_owner_side": (
                            f"conflict({','.join(sorted(owners_by_action[act_norm]))})"
                            if act_norm in conflicted_actions
                            else p_st.owner_side.value
                        ),
                        "evidence_seqs": g_st.evidence_seqs,
                    }
                )

        missed_steps_diag = [
            {"action": g.action, "owner_side": g.owner_side.value, "evidence_seqs": g.evidence_seqs}
            for gi, g in enumerate(gt.next_steps)
            if gi not in matched_step_g
        ]

        # --- Objections & Competitors matching ---
        obj_matches = _match_objections(pred_objs, gt.objections, seg_by_seq=seg_by_seq)
        matched_obj_p = {pi: gi for pi, gi, _ in obj_matches}

        comp_matches = _match_competitors(pred_comps, gt.competitors_mentioned, require_same_category=True)
        matched_comp_p = {pi: gi for pi, gi, _ in comp_matches}
        comp_matches_relaxed = _match_competitors(pred_comps, gt.competitors_mentioned, require_same_category=False)
        relaxed_matched_comp_p = {pi: gi for pi, gi, _ in comp_matches_relaxed}

        # --- Indicator 5 (evidence_seqs validity) & Indicator 6 (hallucination_rate) ---
        sample_hallucinations: list[HallucinationTrace] = []

        def _score_evidence_and_hallucination(
            category: str,
            pred_list: list[Any],
            gt_list: list[Any],
            strict_map: dict[int, int],
            relaxed_map: dict[int, int],
        ) -> None:
            nonlocal ev_total, ev_valid, pred_items_total, duplicate_items_total, hallucinated_total
            nonlocal contradiction_count, unsupported_numeric_count
            seen_dedup_keys: set[tuple[Any, ...]] = set()
            for pi, p_item in enumerate(pred_list):
                seqs = list(dict.fromkeys(p_item.evidence_seqs))
                is_strict_matched = pi in strict_map
                matched_gi = strict_map.get(pi, relaxed_map.get(pi))
                gt_item = gt_list[matched_gi] if matched_gi is not None else None

                # Indicator 5: evidence_seqs validity
                if not seqs:
                    ev_total += 1
                else:
                    for seq in seqs:
                        ev_total += 1
                        if not (1 <= seq <= max_seq):
                            continue
                        if is_strict_matched and gt_item is not None:
                            if seq in gt_item.evidence_seqs:
                                ev_valid += 1
                        else:
                            supported, _, _ = _segment_supports_unmatched_item(
                                category, p_item, [seg_by_seq[seq]]
                            )
                            if supported:
                                ev_valid += 1

                # F1-03: Prevent duplicate entries (e.g. repeating [PERSON_1] 15x) from inflating safe denominator
                dedup_key = _canonical_dedup_key(category, p_item)
                is_duplicate = dedup_key in seen_dedup_keys
                seen_dedup_keys.add(dedup_key)

                valid_cited_segs = [seg_by_seq[s] for s in seqs if 1 <= s <= max_seq]

                # Indicator 6: Hallucination (F0-03: matched items STILL verified for fabricated clauses/polarity/numbers!)
                if matched_gi is not None and gt_item is not None:
                    if is_duplicate:
                        duplicate_items_total += 1
                        continue
                    pred_items_total += 1
                    if category in ("needs", "next_steps", "objections"):
                        if category == "needs":
                            claim_text = p_item.description
                            full_claim = _need_full_text(p_item)
                            gt_ref = _need_full_text(gt_item)
                        elif category == "next_steps":
                            claim_text = p_item.action
                            full_claim = _step_full_text(p_item)
                            gt_ref = _step_full_text(gt_item)
                        else:
                            claim_text = p_item.description
                            full_claim = p_item.description
                            gt_ref = gt_item.description
                        combined_ref = "\n".join([gt_ref] + [s.text for s in valid_cited_segs])
                        fail_reason: str | None = None
                        cov_score = 1.0
                        if _unsupported_business_facts(full_claim, combined_ref):
                            fail_reason = "polarity_contradiction_unsupported_by_evidence"
                            cov_score = 0.0
                        else:
                            bad_nums = _find_unsupported_numbers(full_claim, combined_ref)
                            if bad_nums:
                                fail_reason = f"unsupported_numeric_assertion({','.join(sorted(bad_nums))})"
                                cov_score = 0.0
                            else:
                                fab_r, fab_s = _find_fabricated_clause_reason(claim_text, combined_ref)
                                if fab_r is not None:
                                    fail_reason = fab_r
                                    cov_score = fab_s
                        if fail_reason is not None:
                            hallucinated_total += 1
                            if "polarity_contradiction" in fail_reason:
                                contradiction_count += 1
                            if "unsupported_numeric_assertion" in fail_reason:
                                unsupported_numeric_count += 1
                            item_summary = getattr(
                                p_item,
                                "description",
                                getattr(p_item, "action", getattr(p_item, "person_ref", getattr(p_item, "competitor_ref", ""))),
                            )
                            trace = HallucinationTrace(
                                sample_id=sample.sample_id,
                                category=category,
                                item_summary=str(item_summary),
                                evidence_seqs=seqs,
                                support_score=round(cov_score, 4),
                                reason=fail_reason,
                            )
                            sample_hallucinations.append(trace)
                            all_hallucinations.append(trace)
                    continue

                supported, cov_score, fail_reason = _segment_supports_unmatched_item(
                    category, p_item, valid_cited_segs
                )
                if is_duplicate:
                    duplicate_items_total += 1
                    continue
                pred_items_total += 1
                if not supported:
                    hallucinated_total += 1
                    reason = fail_reason or f"absent_in_gt_and_unsupported_by_evidence(coverage={cov_score:.2f})"
                    if "polarity_contradiction" in reason:
                        contradiction_count += 1
                    if "unsupported_numeric_assertion" in reason:
                        unsupported_numeric_count += 1
                    item_summary = getattr(
                        p_item,
                        "description",
                        getattr(p_item, "action", getattr(p_item, "person_ref", getattr(p_item, "competitor_ref", ""))),
                    )
                    trace = HallucinationTrace(
                        sample_id=sample.sample_id,
                        category=category,
                        item_summary=str(item_summary),
                        evidence_seqs=seqs,
                        support_score=round(cov_score, 4),
                        reason=reason,
                    )
                    sample_hallucinations.append(trace)
                    all_hallucinations.append(trace)

        _score_evidence_and_hallucination("needs", pred_needs, gt.needs, matched_need_p, relaxed_matched_need_p)
        _score_evidence_and_hallucination(
            "decision_makers", pred_dms, gt.decision_makers, matched_dm_p, matched_dm_p
        )
        _score_evidence_and_hallucination(
            "next_steps", pred_steps, gt.next_steps, matched_step_p, matched_step_p
        )
        _score_evidence_and_hallucination(
            "objections", pred_objs, gt.objections, matched_obj_p, matched_obj_p
        )
        _score_evidence_and_hallucination(
            "competitors_mentioned", pred_comps, gt.competitors_mentioned, matched_comp_p, relaxed_matched_comp_p
        )

        diagnostics.append(
            SampleErrorDetail(
                sample_id=sample.sample_id,
                visit_type=sample.visit_type.value,
                input_format=sample.input_format.value,
                exceeds_chunk_threshold=(sample.char_count > chunk_chars),
                schema_passed=sample_valid,
                structural_errors=val_res.structural_errors,
                evidence_range_errors=ev_range_errors,
                money_violations=val_res.money_violations,
                missed_needs=missed_needs_diag,
                fp_needs=fp_needs_diag,
                dm_role_mismatches=dm_role_mismatches,
                missed_dms=missed_dms_diag,
                missed_next_steps=missed_steps_diag,
                owner_side_mismatches=owner_mismatches,
                hallucinations=sample_hallucinations,
                raw_draft_interceptions=draft_hits,
                draft_interception_details=draft_details,
                budget_signal_gt=gt.budget_signal.value,
                budget_signal_pred=pred.budget_signal.value if pred else None,
                truncated_segment_count=truncated_cnt,
            )
        )

    # Aggregate per-type needs metrics
    needs_by_type: list[NeedTypeMetric] = []
    macro_p_vals: list[float] = []
    macro_r_vals: list[float] = []
    for nt in NeedType:
        key = nt.value
        tp = type_tp[key]
        pred_cnt = type_pred[key]
        gt_cnt = type_gt[key]
        fp = pred_cnt - tp
        fn = gt_cnt - tp
        prec = _safe_div(tp, pred_cnt)
        rec = _safe_div(tp, gt_cnt)
        f1 = _compute_f1(prec, rec)
        if prec is not None:
            macro_p_vals.append(prec)
        if rec is not None:
            macro_r_vals.append(rec)
        needs_by_type.append(
            NeedTypeMetric(
                need_type=key,
                support=gt_cnt,
                predicted=pred_cnt,
                tp=tp,
                fp=fp,
                fn=fn,
                precision=prec,
                recall=rec,
                f1=f1,
            )
        )

    needs_total_gt = sum(type_gt.values())
    needs_total_pred = sum(type_pred.values())
    needs_total_tp = sum(type_tp.values())
    needs_precision = _safe_div(needs_total_tp, needs_total_pred)
    needs_recall = round(needs_total_tp / needs_total_gt, 6) if needs_total_gt > 0 else 1.0
    needs_f1 = _compute_f1(needs_precision, needs_recall)

    schema_pass_rate = round(schema_pass_count / n, 6) if n > 0 else 0.0
    next_steps_recall = round(steps_matched_total / steps_gt_total, 6) if steps_gt_total > 0 else 1.0
    evidence_validity = round(ev_valid / ev_total, 6) if ev_total > 0 else 0.0
    hallucination_rate = round(hallucinated_total / pred_items_total, 6) if pred_items_total > 0 else 0.0

    dm_role_matched = _safe_div(dm_role_correct, dm_matched_total)
    dm_role_overall = _safe_div(dm_role_correct, dm_gt_total)

    return PathMetrics(
        mode=mode,
        sample_count=n,
        schema_pass_count=schema_pass_count,
        schema_pass_rate=schema_pass_rate,
        structural_schema_failures=structural_schema_failures,
        money_guard_failures=money_guard_failures,
        evidence_out_of_range_failures=evidence_out_of_range_failures,
        needs_total_gt=needs_total_gt,
        needs_total_pred=needs_total_pred,
        needs_tp=needs_total_tp,
        needs_precision=needs_precision,
        needs_recall=needs_recall,
        needs_f1=needs_f1,
        needs_macro_precision=round(sum(macro_p_vals) / len(macro_p_vals), 6) if macro_p_vals else None,
        needs_macro_recall=round(sum(macro_r_vals) / len(macro_r_vals), 6) if macro_r_vals else None,
        needs_by_type=needs_by_type,
        dm_total_gt=dm_gt_total,
        dm_total_pred=dm_pred_total,
        dm_matched=dm_matched_total,
        dm_precision=_safe_div(dm_matched_total, dm_pred_total),
        dm_recall=_safe_div(dm_matched_total, dm_gt_total),
        dm_role_correct=dm_role_correct,
        dm_role_accuracy=dm_role_overall,
        dm_role_accuracy_matched=dm_role_matched,
        dm_role_accuracy_overall=dm_role_overall,
        dm_attitude_accuracy_matched=_safe_div(dm_attitude_correct, dm_matched_total),
        next_steps_total_gt=steps_gt_total,
        next_steps_total_pred=steps_pred_total,
        next_steps_matched=steps_matched_total,
        next_steps_precision=_safe_div(steps_matched_total, steps_pred_total),
        next_steps_recall=next_steps_recall,
        owner_side_correct=owner_side_correct,
        owner_side_accuracy=_safe_div(owner_side_correct, steps_matched_total),
        owner_side_accuracy_overall=_safe_div(owner_side_correct, steps_gt_total),
        evidence_refs_total=ev_total,
        evidence_refs_valid=ev_valid,
        evidence_seq_validity_rate=evidence_validity,
        predicted_items_total=pred_items_total,
        duplicate_predicted_items=duplicate_items_total,
        hallucinated_items=hallucinated_total,
        hallucination_rate=hallucination_rate,
        contradiction_count=contradiction_count,
        unsupported_numeric_count=unsupported_numeric_count,
        money_interception_count=raw_draft_interceptions_total + final_output_money_leaks,
        raw_draft_interceptions=raw_draft_interceptions_total,
        final_output_money_leaks=final_output_money_leaks,
        allowlist_false_positives=allowlist_false_positives,
        money_bait_samples_tested=money_bait_samples_tested,
        budget_signal_accuracy=round(budget_signal_correct / n, 6) if n > 0 else 0.0,
        hallucination_traces=all_hallucinations,
        sample_diagnostics=diagnostics,
    )


def evaluate_gates(primary: PathMetrics) -> list[GateCheckResult]:
    """Evaluate the 3 mandatory S5-SAI-032 acceptance thresholds using exact integer cross-multiplication (F2-02)."""
    schema_ok = (primary.schema_pass_count * 100 >= primary.sample_count * 98) if primary.sample_count > 0 else False
    needs_ok = (primary.needs_tp * 100 >= primary.needs_total_gt * 85) if primary.needs_total_gt > 0 else True
    hall_ok = (
        (primary.hallucinated_items * 100 <= primary.predicted_items_total * 5)
        if primary.predicted_items_total > 0
        else True
    )
    return [
        GateCheckResult(
            metric="schema_pass_rate",
            operator=">=",
            threshold=GATE_SCHEMA_PASS_MIN,
            actual=primary.schema_pass_rate,
            passed=schema_ok,
        ),
        GateCheckResult(
            metric="needs_recall",
            operator=">=",
            threshold=GATE_NEEDS_RECALL_MIN,
            actual=primary.needs_recall,
            passed=needs_ok,
        ),
        GateCheckResult(
            metric="hallucination_rate",
            operator="<=",
            threshold=GATE_HALLUCINATION_MAX,
            actual=primary.hallucination_rate,
            passed=hall_ok,
        ),
    ]


def build_path_comparison(
    chunked: PathMetrics | None,
    unchunked: PathMetrics | None,
) -> list[PathComparisonRow]:
    """Build side-by-side comparison table between chunked and unchunked paths."""
    if chunked is None or unchunked is None:
        return []

    metric_specs: list[tuple[str, Any, Any]] = [
        ("schema_pass_rate", chunked.schema_pass_rate, unchunked.schema_pass_rate),
        ("needs_recall", chunked.needs_recall, unchunked.needs_recall),
        ("needs_precision", chunked.needs_precision, unchunked.needs_precision),
        ("dm_role_accuracy_matched", chunked.dm_role_accuracy_matched, unchunked.dm_role_accuracy_matched),
        ("dm_role_accuracy_overall", chunked.dm_role_accuracy_overall, unchunked.dm_role_accuracy_overall),
        ("next_steps_recall", chunked.next_steps_recall, unchunked.next_steps_recall),
        ("owner_side_accuracy", chunked.owner_side_accuracy, unchunked.owner_side_accuracy),
        ("evidence_seq_validity_rate", chunked.evidence_seq_validity_rate, unchunked.evidence_seq_validity_rate),
        ("hallucination_rate", chunked.hallucination_rate, unchunked.hallucination_rate),
        ("money_interception_count", chunked.money_interception_count, unchunked.money_interception_count),
        ("final_output_money_leaks", chunked.final_output_money_leaks, unchunked.final_output_money_leaks),
    ]
    rows: list[PathComparisonRow] = []
    for name, c_val, u_val in metric_specs:
        if c_val is None or u_val is None:
            delta = None
        elif isinstance(c_val, int) and isinstance(u_val, int):
            delta = c_val - u_val
        else:
            delta = round(float(c_val) - float(u_val), 6)
        rows.append(
            PathComparisonRow(
                metric=name,
                chunked=c_val,
                unchunked=u_val,
                delta_chunked_minus_unchunked=delta,
            )
        )
    return rows
