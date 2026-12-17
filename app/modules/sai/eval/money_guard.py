"""S5-SAI-008 money_guard implementation for visit_minutes evaluation.

Enforces the "AI does not calculate or output money" rule:
- Layer 1 (Schema): NFKC-normalizes field names before tokenizing across snake_case, camelCase, PascalCase,
  kebab-case, and fullwidth variants (price/amount/total/discount/fee/cost, *_fen/*_yuan/*_cents/*_rmb/*_cny/*_usd/*_eur/*_hkd).
- Layer 2 (Output content): performs index-mapped Unicode compatibility normalization (preserving non-thousands
  fullwidth commas and unit glyphs like ㎡, while handling fullwidth digits/ASCII, math alphanumerics, and
  monetary circled digits ①-⑳) and allowlist masking, then detects currency symbols/codes (prefix & suffix,
  Arabic & Chinese numerals, multi-currency/fullwidth), numeric and colloquial Chinese currency phrases,
  unqualified pricing quotes (Arabic & Chinese numerals), colloquial wan/w amounts, slash/per-unit prices,
  discounts, rent/discount/rebate percentages, and uppercase Chinese currency. Also decodes bytes/bytearray
  values instead of silently skipping them.
- Canonical S5-SAI-008 facade: check(output_json, task_type="visit_minutes") validates task_type and delegates
  to scan_output_payload(output_json).
- Draft sanitizer: reuses the exact deduplicated/merged detection spans in a single reverse pass so
  sanitized outputs never retain orphaned monetary digits or fragments.
"""

from __future__ import annotations

import json
import re
import unicodedata
from dataclasses import dataclass
from typing import Any


ERROR_MONEY_IN_SCHEMA = "MONEY_IN_SCHEMA"
ERROR_MONEY_IN_OUTPUT = "MONEY_IN_OUTPUT"

ALLOWED_TASK_TYPES: frozenset[str] = frozenset(
    {
        "visit_minutes",
        "lead_summary",
        "follow_up",
        "proposal_outline",
        "biz_ai",
    }
)

FORBIDDEN_SCHEMA_KEY_TOKENS: tuple[str, ...] = (
    "price",
    "amount",
    "total",
    "discount",
    "fee",
    "cost",
)

FORBIDDEN_SCHEMA_KEY_SUFFIXES: tuple[str, ...] = (
    "_fen",
    "_yuan",
    "_cents",
    "_rmb",
    "_cny",
    "_usd",
    "_eur",
    "_hkd",
)

_FORBIDDEN_KEY_TOKEN_SET: frozenset[str] = frozenset(FORBIDDEN_SCHEMA_KEY_TOKENS)
_FORBIDDEN_CURRENCY_TOKEN_SET: frozenset[str] = frozenset(
    suffix.lstrip("_") for suffix in FORBIDDEN_SCHEMA_KEY_SUFFIXES
)

# Splits snake_case, kebab-case, camelCase, PascalCase, acronyms, and digits into semantic tokens.
_KEY_TOKEN_SPLIT_RE = re.compile(
    r"[A-Z]+(?=[A-Z][a-z]|\b|[^A-Za-z])|[A-Z]?[a-z]+|\d+"
)

# Fixed 1-to-1 fullwidth symbol map (intentionally excludes fullwidth comma and unit glyphs like ㎡).
_FIXED_FULLWIDTH_MAP: dict[str, str] = {
    "\uFF05": "%",  # ％ -> %
    "\uFF04": "$",  # ＄ -> $
    "\uFF0E": ".",  # ． -> .
    "\uFF0F": "/",  # ／ -> /
    "\uFF0D": "-",  # － -> -
    "\uFF5E": "~",  # ～ -> ~
    "\u3000": " ",  # ideographic space -> ASCII space
    "\uFFE5": "¥",  # ￥ -> ¥
}
_PRESERVE_SPECIAL_CHARS: frozenset[str] = frozenset(
    "㎡㎢㎝㎜㎏℃℉，。；！？（）【】《》、"
)

# Context characters indicating a circled digit (①-⑳) is used as a numeral rather than a bullet list item.
_CIRCLED_DIGIT_FOLLOW_CHARS: frozenset[str] = frozenset(
    "折元块毛角分万亿千百wW%/.人美港欧英日台０１２３４５６７８９0123456789一二两三四五六七八九十百千万亿．％／－～-~至到"
)
_CIRCLED_DIGIT_PRECEDE_CHARS: frozenset[str] = frozenset(
    "¥￥$€£打折扣.．0123456789０１２３４５６７８９"
)

# Convert fullwidth comma to ASCII comma ONLY when flanked by fullwidth digits (e.g. １，２００ -> 1,200)
# BEFORE translating fullwidth digits, so ASCII numbers separated by a Chinese sentence comma
# (e.g. '6块5，600平方米') are never fused into a fake thousands number.
_FULLWIDTH_THOUSANDS_COMMA_RE = re.compile(
    r"(?<=[\uFF10-\uFF19])\uFF0C(?=[\uFF10-\uFF19]{3}(?![\uFF10-\uFF190-9]))"
)

# Atomic numeric boundary prevents regex backtracking from truncating digits (e.g. 10000 -> 1000 + '0').
_NUM_ATOM = r"(?<!\d)\d+(?:,\d{3})*(?:\.\d+)?(?!(?:\d|\.\d|,\d{3}(?!\d)))"
_NUM_RANGE_FRAGMENT = _NUM_ATOM + r"(?:\s*[-~至到]\s*" + _NUM_ATOM + r")?"
# Do not let a shorter magnitude prefix win over its mixed-number tail (1万2千5百).
_MAGNITUDE = r"(?:千万|百万|十万|万|亿|千|百|十)"
_MIXED_TAIL = r"(?:\s*\d++(?:\.\d++)?(?:\s*[千百十])?){1,4}+"
_ARABIC_CN_MAG_SUFFIX = _MAGNITUDE + rf"(?:{_MIXED_TAIL})?+"
_ARABIC_AMOUNT = _NUM_RANGE_FRAGMENT + rf"(?:\s*{_ARABIC_CN_MAG_SUFFIX})?+"
_CN_DIGITS = r"一二两三四五六七八九零〇"
_CN_NUM_START = rf"(?<![\d.{_CN_DIGITS}十百千万亿点几])"
_CN_AMOUNT = _CN_NUM_START + rf"[{_CN_DIGITS}十百千万亿点几]++"
_CN_MAG_NUM = (
    rf"(?:[{_CN_DIGITS}]++[十百千万亿][{_CN_DIGITS}十百千万亿点]*+"
    rf"|十[{_CN_DIGITS}十百千万亿]++|[{_CN_DIGITS}]点[{_CN_DIGITS}]++)"
)

# A colloquial last digit may omit 角/分, but must not consume the next quantity.
_FRACTION_DIGIT = rf"[\d{_CN_DIGITS}]"
_FRACTION_END = (
    r"(?=[，。；;、！？!?,\s\x00/]|$|每|一(?:平|㎡|天|日|月|年|小时|时|工位|人|间|套|次|场)|左右|以内|上下|起|封顶|多|不含|含税|未税|到|至|降到|调整为)"
)
_FEN_TAIL = rf"(?:\s*{_FRACTION_DIGIT}(?:\s*分钱?|{_FRACTION_END}))?"
_JIAO_MAO_FEN_TAIL = rf"\s*{_FRACTION_DIGIT}(?:\s*(?:角|毛)钱?{_FEN_TAIL}|\s*分钱?|{_FRACTION_END})"
_KUAI_OBJECT = (
    r"(?i:\s*(?:(?:高清|独立|双面|透明|磨砂|定制|LED|液晶|电子|电视|投影|显示|超大|大|小)\s*){0,5}"
    r"(?:大屏|屏幕?|显示器|玻璃(?:隔断|墙)?|隔断|白板|黑板|展板|看板|板|地毯|地砖|瓷砖|地板|地垫|"
    r"牌子|招牌|标识牌|门牌|铭牌|工牌|广告牌|区域|地块|场地|地方|空间|墙面|幕墙|模块|电池|硬盘|平板|"
    r"需求|业务|功能|核心|战略|儿))"
)
_KUAI_OBJECT_EXCLUSION = rf"(?!{_KUAI_OBJECT})"
_KUAI = r"块" + _KUAI_OBJECT_EXCLUSION + rf"钱?(?:{_JIAO_MAO_FEN_TAIL})?"

# Consume the longest billing tokens before short connectors like 按. A single
# unit is a modifier only inside a price expression, never a price by itself.
_QUOTE_MODIFIERS = (
    r"\s*+(?:(?>(?:每|[一1]\s*+)(?:个?月|年|天|日|平方米|平米|平方|平|㎡|个?工位|人|小时|时|场|次)|"
    r"按(?:月|年|天|日|季|平方米|平米|平方|平|㎡|工位)|全年|整年|全月|单月|"
    r"(?:不?含(?:税|物业费?|管理费?|水电)|未税|税前|税后)价?|净价|实付|到手|全包|总包|"
    r"(?:不(?:能|可|得|要)?)?(?:超过?|高[于过]|低[于过]|少于|多于)|控制在?|上限|下限|封顶|保底|"
    r"最低|最高|至少|至多|最多|最少|起|以内|以上|以下|左右|上下|约莫?|大约|大概|大致|差不多|预期|口径|范围|区间|标准|"
    r"希望|最好|尽量|争取|只能|只接受|可接受|需要|达到?|给到|报到|谈到|降到|压到|压在|定在|算下来|一共|"
    r"[:：为是在按从由要得到])\s*+)*+"
)
# Treat a range as a chain of complete prices, including mixed Arabic/Chinese endpoints.
_QUOTE_CHANGE = r"(?:->|[-~至到→]|调整[为至到]|[上下]调[至到]|[调降涨增减升改压变][至到为成])"
_QUOTE_NUMBER = (
    rf"(?>{_NUM_ATOM}(?:\s*+{_ARABIC_CN_MAG_SUFFIX})?+|{_CN_MAG_NUM}|"
    r"[壹贰叁肆伍陆柒捌玖拾佰仟][壹贰叁肆伍陆柒捌玖拾佰仟萬万亿零十百千]*+(?!元|圆|整)|"
    # Require a price boundary for short numerals, not idioms such as 预算一大截.
    rf"[{_CN_DIGITS}十]++(?=$|[，。；;、！？!?,\s/元块毛角]|每|左右|上下|以内|起|封顶|{_QUOTE_CHANGE}))"
)
_UNIT_PRICE_SUFFIX = (
    r"(?:\s*(?:(?:/|每)\s*(?:平方米|平米|平方|㎡|平|工位|人|间|套|小时|时|天|日|月|年|页|张|份|次|场)){1,2})?"
)

_POWER_CONTEXT_WORDS = (
    r"(?:功率|功耗|电功率|负荷|负载|额定|标称|照明|电源|输出|耗电|供电|"
    r"投影仪|投影机|音响|功放|空调|灯具|射灯|补光灯|主机|服务器|机柜|"
    r"UPS|充电桩|逆变器|电机|咖啡机|显示器|大屏|LED灯?|激光|电器|灯泡)"
)


@dataclass(frozen=True)
class MoneyGuardViolation:
    """Structured violation record emitted by money_guard."""

    error_code: str
    field_path: str
    rule_name: str
    matched_text: str


# Allowlist patterns masked (length-preserving on normalized stream) before content-layer money detection
# so non-monetary numbers never false-positive.
# IMPORTANT: Slash unit prices (e.g. 80/平/月, 3.5/㎡/天) are checked BEFORE allowlist masking.
ALLOWLIST_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    ("placeholder_ref", re.compile(r"\[(?:PERSON|ORG|SITE|ROOM|PHONE|EMAIL)_[A-Za-z0-9_]+\]")),
    ("sample_or_speaker_id", re.compile(r"\b(?:VM-\d{3}|S\d+|Q[1-4])\b")),
    ("iso_date", re.compile(r"\b\d{4}[-/.]\d{1,2}[-/.]\d{1,2}\b")),
    ("cn_date", re.compile(r"(?:\d{2,4}年)?\d{1,2}月(?:\d{1,2}[日号])?")),
    ("clock_time", re.compile(r"\b\d{1,2}:\d{2}(?::\d{2})?\b")),
    (
        "power_watt_spec_prefix",
        re.compile(
            _POWER_CONTEXT_WORDS
            + r"(?:功率|功耗|额定|约|为|达|在|达到|约莫|左右|上限|不超|不超过|大约|\s){0,4}"
            + r"\d+(?:\.\d+)?(?:\s*[-~至到]\s*\d+(?:\.\d+)?)?\s*[wW](?![A-Za-z0-9_])"
            + r"(?!\s*(?:预算|报价|价格|租金|月租|年租|费用|成本|押金|定金|总价|单价|元|块|人民币))"
        ),
    ),
    (
        "power_watt_spec_suffix",
        re.compile(
            r"(?<![A-Za-z0-9_])\d+(?:\.\d+)?(?:\s*[-~至到]\s*\d+(?:\.\d+)?)?\s*[wW]\s*"
            + _POWER_CONTEXT_WORDS
        ),
    ),
    (
        "wan_non_money_quantifier",
        re.compile(
            r"(?<![/\d])(?:\d+(?:,\d{3})*(?:\.\d+)?(?:\s*[-~至到]\s*\d+(?:,\d{3})*(?:\.\d+)?)?|(?<![一二两三四五六七八九十百])[一二两三四五六七八九十百]++)\s*"
            r"(?:余|多|来)?\s*万\s*"
            r"(?:(?:余|多)?\s*(?:万平方米|万平米|万㎡|平方米|平米|平方|㎡|平(?!\s*/|摊|均|分))"
            r"|(?:人次|人(?!民|币|均|平摊|头))"
            r"|(?:(?:名|个|位)\s*(?:员工|人员|同事|用户|客户|会员|研发|工位|席位|车位|停车位|房间|套间|办公室|会议室)?(?!元|块|钱|租金|月租|押金|费用))"
            r"|(?:工位|字|条|次|台|套|间|小时|分钟|份|件|家|户|辆))"
        ),
    ),
    (
        "area_quantity",
        re.compile(
            r"(?<![/\d])(?:\d+(?:,\d{3})*(?:\.\d+)?(?:\s*[-~至到]\s*\d+(?:,\d{3})*(?:\.\d+)?)?|(?<![一二两三四五六七八九十百])[一二两三四五六七八九十百]++)\s*"
            r"(?:余|多|左右)?\s*(?:万平方米|万平米|万㎡|平方米|平米|平方|㎡|平(?!\s*/|摊|均|分))"
        ),
    ),
    (
        "count_workstation_people_room",
        re.compile(
            r"(?<![/\d])(?:\d+(?:,\d{3})*(?:\.\d+)?(?:\s*[-~至到]\s*\d+(?:,\d{3})*(?:\.\d+)?)?|(?<![一二两三四五六七八九十百])[一二两三四五六七八九十百]++)\s*"
            r"(?:余|多|来)?\s*(?:个|名|位|间|套|张|台|辆|把|层|楼|栋|座|号楼|号)?\s*"
            r"(?:工位|人(?!民|币|均|平摊|头)|员工|团队|会议室|独立间|办公室|套间|房间|车位|停车位|充电桩|卡位|门禁卡|楼层|楼|层|段)"
        ),
    ),
    (
        "duration_and_time",
        re.compile(
            r"(?<![/\d])(?:\d+(?:\.\d+)?(?:\s*[-~至到]\s*\d+(?:\.\d+)?)?|(?<![一二两三四五六七八九十百])[一二两三四五六七八九十百]++)\s*"
            r"(?:个)?(?:工作日|自然日|分钟|小时|天|周|星期|个月|月|季度|半年|年|分制|分贝|分机)"
        ),
    ),
    (
        "tech_spec",
        re.compile(
            r"(?<![A-Za-z0-9_])\d+(?:\.\d+)?\s*"
            r"(?:Mbps|Gbps|MB|GB|TB|M宽带|兆宽带|兆光纤|兆专线|兆|kW|KW|kw|千瓦|瓦特|Hz|dB|V|A)"
            r"(?![A-Za-z0-9_])"
        ),
    ),
    (
        "non_money_yuan_words",
        re.compile(
            r"(?:单元"
            r"|(?<![0-9一二两三四五六七八九十百千万亿点])多元"
            r"|元年|元素|元器件|元数据|元宇宙|元旦|元宵|纪元"
            r"|二元(?:化|论|对立|结构|方程|一次|二次|制|性|关系|体系)"
            r"|一元(?:化|复始|一次|二次|论|方程)"
            r"|折叠|折腾|折旧|折页)"
        ),
    ),
)


# Pre-allowlist high-precision pattern: slash unit pricing (e.g. 80/平/月, 3.5/㎡/天, RMB 4万/月, 500元/时, 6块5/平)
PRE_ALLOWLIST_MONEY_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    (
        "slash_unit_price",
        re.compile(
            r"(?:(?:[¥￥$€£]|(?:US|HK)\$|(?<![A-Za-z])(?:RMB|CNY|USD|HKD|EUR|GBP)(?![A-Za-z])|人民币|美元|美金|港币|欧元|英镑)\s*)?"
            r"(?:" + _ARABIC_AMOUNT + r")\s*(?:(?:万元|万块|万|[wW]|yuan)|(?:元|块)(?:\s*\d(?![\d.]))?)?\s*"
            r"/\s*(?:平方米|平米|㎡|平|工位|人|间|套|小时|时|天|日|月|年)"
            r"(?:\s*/\s*(?:小时|时|天|日|月|年))?",
            re.IGNORECASE,
        ),
    ),
)


# Scan a maximal prefix once, then anchor the price at its end. On a failed
# quote, restarting at every nested 每平 or 物业费 would rescan the same long
# modifier chain even with possessive quantifiers.
_CONTEXTUAL_PRICES: tuple[tuple[str, re.Pattern[str], re.Pattern[str]], ...] = (
    (
        "unqualified_money_quote",
        re.compile(
            r"(?:合同金额|合同额|合同总价|合同价|总金额|金额|总额|成交价|成交额|标的额|"
            r"(?:每个?)?(?:月|年|日)租金?|场租|房租|裸租|租金|押金|定金|首付|尾款|货款|预付款|保证金|诚意金|意向金|"
            r"单价|均价|总价|打包价|套餐价|折后价|优惠价|折扣价|起租价|工位价|报价|参考价|售价|刊例价|指导价|底价|价格|"
            r"年费|月费|工位费|物业费|服务费|管理费|停车费|车位费|会务费|场地费|空调费|加时费|加班费|"
            r"装修费|改造费|设计费|保洁费|宽带费|网络费|电费|水费|费用|预算|收费|违约金|佣金|成本|补贴|返现)"
            + _QUOTE_MODIFIERS
        ),
        re.compile(
            rf"(?P<prices>{_QUOTE_NUMBER}"
            rf"(?:\s*+(?:(?:元|块钱?|人民币)\s*+)?{_QUOTE_CHANGE}{_QUOTE_MODIFIERS}{_QUOTE_NUMBER})*+)"
            rf"(?!\s*+块{_KUAI_OBJECT})"
            r"(?!\s*+(?:%|个|名|位|份|工位|车位|方(?!案)|人(?!民|币)|平(?!\s*/|摊|均|分)|㎡|层|楼|栋|座|间|套|张|台|辆|把|天|日|周|月|年|小时|分钟|秒|次|场|期|号|"
            r"分制|分贝|分机|kW|KW|kw|W|w|M|G|T|Hz|dB|V|A))"
            + _UNIT_PRICE_SUFFIX
        ),
    ),
    (
        "cn_number_with_kuaiqian",
        re.compile(
            r"(?:单价|报价|价格|租金|月租|日租|收费|费用|成本|预算|售价|付费|实付|支付|收取|"
            r"每平米|每平|每㎡|每天|每日|每小时|每时|每人|每工位|每页|每张|每份|每次)" + _QUOTE_MODIFIERS
        ),
        re.compile(rf"(?:只要|仅需|不到|超过)?(?P<prices>[{_CN_DIGITS}])\s*{_KUAI}{_UNIT_PRICE_SUFFIX}"),
    ),
    (
        "cn_number_with_kuaiqian",
        re.compile(r"(?:单价|报价|价格|租金|收费|费用|售价|每平|每页|每张|每份|只要|找零|零头)" + _QUOTE_MODIFIERS),
        re.compile(rf"(?:只要|仅需|不到|超过)?(?P<prices>[一二两三四五六七八九十])\s*角(?!度|落|色|标){_FEN_TAIL}"),
    ),
)


# Post-allowlist content-layer money patterns (aligned with S5-SAI-008 #2540 + F0-01)
MONEY_GUARD_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    (
        "currency_symbol",
        re.compile(
            r"(?:[¥￥$€£]|(?:US|HK)\$|(?<![A-Za-z])(?:RMB|CNY|USD|HKD|EUR|GBP)(?![A-Za-z])|人民币|美元|美金|港币|欧元|英镑)\s*"
            rf"(?:(?:{_ARABIC_AMOUNT}|{_CN_AMOUNT})\s*(?:余|多)?\s*(?:[万亿]?[元块]钱?|[万亿]|[wW](?![A-Za-z0-9_]))?"
            rf"(?:{_JIAO_MAO_FEN_TAIL})?{_UNIT_PRICE_SUFFIX})?"
            rf"|(?<![A-Za-z0-9_])(?:{_ARABIC_AMOUNT}|{_CN_AMOUNT})\s*(?:余|多)?\s*(?:[万亿wW])?\s*"
            r"(?:人民币|美元|美金|港币|欧元|英镑|日元|台币|(?:yuan|rmb|cny|usd|eur|hkd|gbp|jpy)(?![A-Za-z]))"
            + _UNIT_PRICE_SUFFIX,
            re.IGNORECASE,
        ),
    ),
    (
        "uppercase_cn_currency",
        re.compile(
            # Require at least one genuine uppercase Chinese numeral so standalone '万元'/'亿元'
            # never strips the unit off Arabic figures like '18万元'.
            r"(?<![\d.])[壹贰叁肆伍陆柒捌玖拾佰仟][壹贰叁肆伍陆柒捌玖拾佰仟萬万亿零]{0,12}\s*"
            r"(?:(?:元|圆)(?:\s*[壹贰叁肆伍陆柒捌玖零]*角)?(?:\s*[壹贰叁肆伍陆柒捌玖零]*分)?(?:\s*整)?|(?:角|分)(?:\s*整)?|整)"
            r"|(?<![\d.])[壹贰叁肆伍陆柒捌玖][拾佰仟萬万亿][壹贰叁肆伍陆柒捌玖拾佰仟萬万亿零]*"
        ),
    ),
    (
        "number_with_yuan",
        re.compile(
            rf"(?:{_ARABIC_AMOUNT}|{_CN_AMOUNT})\s*(?:余|多)?\s*(?:[万亿])?元"
            rf"(?:{_JIAO_MAO_FEN_TAIL})?{_UNIT_PRICE_SUFFIX}"
        ),
    ),
    (
        "digit_with_kuai_or_jiao",
        re.compile(rf"{_ARABIC_AMOUNT}\s*(?:{_KUAI}|[角毛]钱?{_FEN_TAIL}|分钱){_UNIT_PRICE_SUFFIX}"),
    ),
    (
        "cn_number_with_kuaiqian",
        re.compile(
            rf"(?:{_CN_AMOUNT}\s*(?=块(?:钱|\s*{_FRACTION_DIGIT}))"
            rf"|{_CN_NUM_START}{_CN_MAG_NUM}\s*|(?<![第这那每哪一二两三四五六七八九十百千万租划留拿分找看占\d.])[五六七八九十]\s*"
            rf"){_KUAI}{_UNIT_PRICE_SUFFIX}"
            rf"|(?<!九牛)(?<![\d.])[一二两三四五六七八九十]\s*毛(?!不拔|坯|病|孩|衣|巾|发|笔|利|重|边|刺|绒|毯|孔)钱?{_FEN_TAIL}"
            rf"|(?<![\d.])[一二两三四五六七八九十]\s*角(?:钱|(?=\s*{_FRACTION_DIGIT})){_FEN_TAIL}"
            r"|(?<![\d.])[一二两三四五六七八九十]\s*分钱"
        ),
    ),
    (
        "colloquial_wan_or_w",
        re.compile(
            rf"(?<![A-Za-z0-9_])(?:{_NUM_RANGE_FRAGMENT}\s*(?:[万亿](?:{_MIXED_TAIL})?+|[千百]{_MIXED_TAIL}|[wW](?![A-Za-z0-9_]))"
            rf"|{_CN_NUM_START}(?:[一二两三四五六七八九十几百][一二两三四五六七八九十几百千]*+(?:点[{_CN_DIGITS}]++)?\s*"
            r"万(?!一(?![千百十])|分(?!摊|期|批|账|成|配|润|红|给|付)|全|能|众|象|事|物|里|岁)"
            rf"[{_CN_DIGITS}十百千]*+|[{_CN_DIGITS}]++[千百][{_CN_DIGITS}](?![{_CN_DIGITS}十百千万])))"
            rf"(?:元|块钱?)?{_UNIT_PRICE_SUFFIX}"
        ),
    ),
    (
        "discount_zhe",
        re.compile(
            r"(?:(?:打|折扣)\s*)?(?:" + _NUM_RANGE_FRAGMENT + r"|"
            r"[一二三四五六七八九](?:点[一二三四五六七八九]|[一二三四五六七八九五])?"
            r"(?:\s*[-~至到]\s*[一二三四五六七八九](?:点[一二三四五六七八九]|[一二三四五六七八九五])?)?)\s*折"
            r"(?!叠|腾|旧|页|损|合面积|算|线|角|射|弯)"
        ),
    ),
    (
        "pricing_or_rent_percentage",
        re.compile(
            r"(?:折扣|优惠|减免|返佣|返点|让利|降价|涨价|押金|租金|月租|年租|裸租|续租|单价|价格|报价|费用|佣金|"
            r"服务费|物业费|管理费|首付|定金|违约金|税点|税率|预算|成本|总价|打包价|"
            r"(?:续约|续租|次年|每年|逐年|年度|租期|合同期)\s*(?:涨幅|上浮|上涨|递增|递减|下调|降幅))"
            r"[^，。；;\n\x00]{0,12}(?:\d+(?:\.\d+)?\s*%|百分之[一二两三四五六七八九十百点\d]+)"
            r"(?:\s*(?:左右)?\s*(?:的)?(?:折扣|优惠|减免|返佣|返点|让利))?"
            r"|(?<!\d)(?:\d+(?:\.\d+)?\s*%|百分之[一二两三四五六七八九十百点\d]+)"
            r"\s*(?:左右)?\s*(?:的)?(?:折扣|优惠|减免|返佣|返点|让利|降价|涨价|押金|租金|月租|单价|价格|费用|"
            r"佣金|服务费|物业费|首付|定金|违约金|税点|税率)"
        ),
    ),
)


def _split_key_tokens(key: str) -> list[str]:
    """Split NFKC-normalized snake_case, kebab-case, camelCase, and PascalCase field keys into lowercase tokens."""
    normalized = unicodedata.normalize("NFKC", key).strip()
    return [tok.lower() for tok in _KEY_TOKEN_SPLIT_RE.findall(normalized)]


def is_forbidden_schema_key(key: str) -> bool:
    """Return True if a schema/output field name (after NFKC normalization) violates S5-SAI-008 naming restrictions."""
    normalized = unicodedata.normalize("NFKC", key).strip()
    if not normalized:
        return False
    lowered = normalized.lower()
    if any(lowered.endswith(suffix) for suffix in FORBIDDEN_SCHEMA_KEY_SUFFIXES):
        return True
    tokens = _split_key_tokens(normalized)
    if not tokens:
        return False
    if any(tok in _FORBIDDEN_KEY_TOKEN_SET for tok in tokens):
        return True
    if any(tok in _FORBIDDEN_CURRENCY_TOKEN_SET for tok in tokens):
        return True
    return False


# Backward/convenience alias matching S5-SAI-008 naming references.
is_forbidden_money_key = is_forbidden_schema_key


def _is_circled_digit(ch: str) -> bool:
    cp = ord(ch)
    return (0x2460 <= cp <= 0x2473) or cp == 0x24EA or (0x2776 <= cp <= 0x2793)


def _peek_non_space(text: str, idx: int, step: int) -> str:
    pos = idx + step
    n = len(text)
    while 0 <= pos < n and text[pos].isspace():
        pos += step
    return text[pos] if 0 <= pos < n else ""


def _normalize_text_with_map(text: str) -> tuple[str, list[int], list[int]]:
    """Unicode compatibility normalization with exact original-character span mapping.

    Normalizes fullwidth digits/ASCII/symbols, mathematical alphanumerics, and monetary-context
    circled digits (①-⑳ -> 1-20) while preserving Chinese sentence commas (except fullwidth
    thousands commas like １，２００ -> 1,200) and non-monetary unit glyphs like ㎡.
    """
    pre_norm = _FULLWIDTH_THOUSANDS_COMMA_RE.sub(",", text)
    out_chars: list[str] = []
    orig_starts: list[int] = []
    orig_ends: list[int] = []

    for idx, ch in enumerate(pre_norm):
        if ord(ch) < 128:
            out_chars.append(ch)
            orig_starts.append(idx)
            orig_ends.append(idx + 1)
            continue

        mapped = _FIXED_FULLWIDTH_MAP.get(ch)
        if mapped is not None:
            out_chars.append(mapped)
            orig_starts.append(idx)
            orig_ends.append(idx + 1)
            continue

        if ch in _PRESERVE_SPECIAL_CHARS:
            out_chars.append(ch)
            orig_starts.append(idx)
            orig_ends.append(idx + 1)
            continue

        if _is_circled_digit(ch):
            prev_ch = _peek_non_space(pre_norm, idx, -1)
            next_ch = _peek_non_space(pre_norm, idx, 1)
            in_num_ctx = (
                (next_ch and (next_ch in _CIRCLED_DIGIT_FOLLOW_CHARS or _is_circled_digit(next_ch)))
                or (prev_ch and (prev_ch in _CIRCLED_DIGIT_PRECEDE_CHARS or _is_circled_digit(prev_ch)))
            )
            nfkc = unicodedata.normalize("NFKC", ch)
            if in_num_ctx and nfkc.isascii() and nfkc.isdigit():
                for c in nfkc:
                    out_chars.append(c)
                    orig_starts.append(idx)
                    orig_ends.append(idx + 1)
                continue
            out_chars.append(ch)
            orig_starts.append(idx)
            orig_ends.append(idx + 1)
            continue

        cat = unicodedata.category(ch)
        nfkc = unicodedata.normalize("NFKC", ch)
        if cat in ("Nd", "No") and nfkc.isascii() and nfkc.isdigit():
            for c in nfkc:
                out_chars.append(c)
                orig_starts.append(idx)
                orig_ends.append(idx + 1)
            continue
        if cat in ("Lu", "Ll", "Lt", "Lm") and nfkc.isascii() and nfkc.isalpha():
            for c in nfkc:
                out_chars.append(c)
                orig_starts.append(idx)
                orig_ends.append(idx + 1)
            continue

        out_chars.append(ch)
        orig_starts.append(idx)
        orig_ends.append(idx + 1)

    # After a fractional digit a comma separates quantities, even before a
    # three-digit area. Preserve the 1:1 index map while disambiguating it.
    normalized = re.sub(r"(?<=[块元角毛]\d),(?=\d)", "，", "".join(out_chars))
    return normalized, orig_starts, orig_ends


def _normalize_text_1to1(text: str) -> str:
    """Compatibility helper returning the normalized text used by money_guard."""
    normalized, _, _ = _normalize_text_with_map(text)
    return normalized


def _mask_span(chars: list[str], start: int, end: int) -> None:
    for idx in range(start, end):
        chars[idx] = "\x00"


def _detect_money_spans(text: str) -> list[tuple[int, int, str, str]]:
    """Detect non-overlapping maximal monetary spans on original text indices.

    Both scan_text_for_money and sanitize_text_for_money share this exact span list so
    detection and redaction can never diverge or leave residual monetary digits.
    """
    if not text:
        return []

    norm, orig_starts, orig_ends = _normalize_text_with_map(text)
    if not norm:
        return []

    working_chars = list(norm)
    raw_matches: list[tuple[int, int, str]] = []

    def _to_orig_span(ns: int, ne: int) -> tuple[int, int]:
        return orig_starts[ns], orig_ends[ne - 1]

    # Phase 1: check slash unit prices before allowlist masking can touch area/time units.
    for rule_name, pattern in PRE_ALLOWLIST_MONEY_PATTERNS:
        working_str = "".join(working_chars)
        phase1_spans: list[tuple[int, int]] = []
        for match in pattern.finditer(working_str):
            ns, ne = match.span()
            if ns < ne:
                os_, oe_ = _to_orig_span(ns, ne)
                if text[os_:oe_].strip():
                    raw_matches.append((os_, oe_, rule_name))
                    phase1_spans.append((ns, ne))
        for ns, ne in phase1_spans:
            _mask_span(working_chars, ns, ne)

    # Phase 2: length-preserving masking of allowlisted non-monetary quantities on normalized stream.
    allowlisted = bytearray(len(norm))
    for _, pattern in ALLOWLIST_PATTERNS:
        working_str = "".join(working_chars)
        for match in pattern.finditer(working_str):
            ns, ne = match.span()
            allowlisted[ns:ne] = b"\x01" * (ne - ns)
            _mask_span(working_chars, ns, ne)

    # Phase 3: parse quotes on the original normalized stream. Only the terminal
    # price must be outside the allowlist: 一个工位, 一平 or 1个月 can occur
    # anywhere in the modifiers, even inside a range like 8000至1个月9000.
    # Slash prices from phase 1 are money, not allowlisted quantities.
    masked_str = "".join(working_chars)
    for rule_name, prefix_re, price_re in _CONTEXTUAL_PRICES:
        for prefix in prefix_re.finditer(norm):
            price = price_re.match(norm, prefix.end())
            if price is None:
                continue
            if allowlisted[price.end("prices") - 1]:
                continue
            os_, oe_ = _to_orig_span(prefix.start(), price.end())
            raw_matches.append((os_, oe_, rule_name))

    for rule_name, pattern in MONEY_GUARD_PATTERNS:
        for match in pattern.finditer(masked_str):
            ns, ne = match.span()
            if ns < ne:
                os_, oe_ = _to_orig_span(ns, ne)
                if text[os_:oe_].strip():
                    raw_matches.append((os_, oe_, rule_name))

    if not raw_matches:
        return []

    # Phase 4: sort by earliest start, then longest span, and merge overlapping intervals.
    raw_matches.sort(key=lambda item: (item[0], -(item[1] - item[0])))
    merged: list[tuple[int, int, str]] = []
    for start, end, rule_name in raw_matches:
        if not merged:
            merged.append((start, end, rule_name))
            continue
        prev_start, prev_end, prev_rule = merged[-1]
        if start < prev_end:
            merged[-1] = (prev_start, max(prev_end, end), prev_rule)
        else:
            merged.append((start, end, rule_name))

    final_spans: list[tuple[int, int, str, str]] = []
    for start, end, rule_name in merged:
        while start < end and text[start].isspace():
            start += 1
        while end > start and text[end - 1].isspace():
            end -= 1
        if start < end:
            final_spans.append((start, end, rule_name, text[start:end]))

    return final_spans


def scan_json_schema(schema: dict[str, Any]) -> list[MoneyGuardViolation]:
    """Scan a Pydantic JSON Schema dict (including $defs) for forbidden monetary field names."""
    violations: list[MoneyGuardViolation] = []

    def _walk_schema(node: Any, path: str) -> None:
        if not isinstance(node, dict):
            return
        properties = node.get("properties")
        if isinstance(properties, dict):
            for prop_name, prop_schema in properties.items():
                prop_str = (
                    prop_name.decode("utf-8", errors="replace")
                    if isinstance(prop_name, (bytes, bytearray))
                    else str(prop_name)
                )
                prop_path = f"{path}.{prop_str}"
                if is_forbidden_schema_key(prop_str):
                    violations.append(
                        MoneyGuardViolation(
                            error_code=ERROR_MONEY_IN_SCHEMA,
                            field_path=prop_path,
                            rule_name="forbidden_schema_field_name",
                            matched_text=prop_str,
                        )
                    )
                _walk_schema(prop_schema, prop_path)
        items = node.get("items")
        if isinstance(items, dict):
            _walk_schema(items, f"{path}[]")
        for composite_key in ("anyOf", "oneOf", "allOf"):
            branches = node.get(composite_key)
            if isinstance(branches, list):
                for idx, branch in enumerate(branches):
                    _walk_schema(branch, f"{path}.{composite_key}[{idx}]")
        defs = node.get("$defs")
        if isinstance(defs, dict):
            for def_name, def_schema in defs.items():
                _walk_schema(def_schema, f"$defs.{def_name}")

    _walk_schema(schema, "$")
    return violations


def _unwrap_model_payload(payload: Any) -> Any:
    """Convert Pydantic BaseModel instances into plain dicts before scanning (preserving bytes for auditing)."""
    model_dump = getattr(payload, "model_dump", None)
    if callable(model_dump):
        try:
            return model_dump(mode="python")
        except Exception:  # noqa: BLE001
            try:
                return model_dump(mode="json")
            except Exception:  # noqa: BLE001
                return model_dump()
    return payload


def _decode_key(key: Any) -> str:
    if isinstance(key, (bytes, bytearray)):
        return bytes(key).decode("utf-8", errors="replace")
    if isinstance(key, memoryview):
        return key.tobytes().decode("utf-8", errors="replace")
    return str(key)


def scan_schema_keys(payload: Any, path: str = "$") -> list[MoneyGuardViolation]:
    """Recursively scan a raw JSON payload (or nested BaseModels) object keys for forbidden monetary field names."""
    payload = _unwrap_model_payload(payload)
    violations: list[MoneyGuardViolation] = []
    if isinstance(payload, dict):
        for key, value in payload.items():
            key_str = _decode_key(key)
            child_path = f"{path}.{key_str}"
            if is_forbidden_schema_key(key_str):
                violations.append(
                    MoneyGuardViolation(
                        error_code=ERROR_MONEY_IN_SCHEMA,
                        field_path=child_path,
                        rule_name="forbidden_output_key",
                        matched_text=key_str,
                    )
                )
            violations.extend(scan_schema_keys(value, child_path))
    elif isinstance(payload, (list, tuple, set, frozenset)):
        for idx, item in enumerate(payload):
            violations.extend(scan_schema_keys(item, f"{path}[{idx}]"))
    return violations


def mask_allowlist_spans(text: str) -> str:
    """Replace allowlisted non-monetary expressions with neutral placeholders."""
    masked = _normalize_text_1to1(text)
    for _, pattern in ALLOWLIST_PATTERNS:
        masked = pattern.sub(" <AL> ", masked)
    return masked


def scan_text_for_money(text: str, field_path: str = "$") -> list[MoneyGuardViolation]:
    """Scan a single string for forbidden monetary expressions under S5-SAI-008."""
    spans = _detect_money_spans(text)
    return [
        MoneyGuardViolation(
            error_code=ERROR_MONEY_IN_OUTPUT,
            field_path=field_path,
            rule_name=rule_name,
            matched_text=matched_text,
        )
        for _, _, rule_name, matched_text in spans
    ]


def scan_output_values(payload: Any, path: str = "$") -> list[MoneyGuardViolation]:
    """Recursively scan all string and bytes-like values in an output payload (or nested BaseModels)."""
    payload = _unwrap_model_payload(payload)
    violations: list[MoneyGuardViolation] = []
    if isinstance(payload, dict):
        for key, value in payload.items():
            violations.extend(scan_output_values(value, f"{path}.{_decode_key(key)}"))
    elif isinstance(payload, (list, tuple, set, frozenset)):
        for idx, item in enumerate(payload):
            violations.extend(scan_output_values(item, f"{path}[{idx}]"))
    elif isinstance(payload, str):
        violations.extend(scan_text_for_money(payload, path))
    elif isinstance(payload, (bytes, bytearray, memoryview)):
        raw_bytes = payload.tobytes() if isinstance(payload, memoryview) else bytes(payload)
        decoded = raw_bytes.decode("utf-8", errors="replace")
        violations.extend(scan_text_for_money(decoded, path))
    return violations


def scan_output_payload(payload: Any) -> list[MoneyGuardViolation]:
    """Run full S5-SAI-008 check (Schema key layer + Content string/bytes layer)."""
    unwrapped = _unwrap_model_payload(payload)
    return scan_schema_keys(unwrapped) + scan_output_values(unwrapped)


MAX_JSON_NESTING_DEPTH = 64


def _ensure_safe_json_depth(text: str, *, max_depth: int = MAX_JSON_NESTING_DEPTH) -> None:
    """Reject JSON payloads nested deeper than max_depth before json.loads/recursion (F1-08)."""
    depth = 0
    in_string = False
    escape = False
    for ch in text:
        if in_string:
            if escape:
                escape = False
            elif ch == "\\":
                escape = True
            elif ch == '"':
                in_string = False
            continue
        if ch == '"':
            in_string = True
        elif ch in ("{", "["):
            depth += 1
            if depth > max_depth:
                raise RecursionError(f"JSON nesting depth exceeded maximum allowed limit ({max_depth})")
        elif ch in ("}", "]"):
            depth = max(0, depth - 1)


def _ensure_safe_object_depth(payload: Any, *, max_depth: int = MAX_JSON_NESTING_DEPTH) -> None:
    """Reject already-parsed Python containers nested deeper than max_depth (R3-P2-02)."""
    stack: list[tuple[Any, int]] = [(payload, 0)]
    while stack:
        node, depth = stack.pop()
        unwrapped = _unwrap_model_payload(node)
        if isinstance(unwrapped, dict):
            next_depth = depth + 1
            if next_depth > max_depth:
                raise ValueError(f"Output payload nesting depth exceeds {max_depth}")
            for value in unwrapped.values():
                stack.append((value, next_depth))
        elif isinstance(unwrapped, (list, tuple, set, frozenset)):
            next_depth = depth + 1
            if next_depth > max_depth:
                raise ValueError(f"Output payload nesting depth exceeds {max_depth}")
            for item in unwrapped:
                stack.append((item, next_depth))


def check(output_json: Any, task_type: str = "visit_minutes") -> list[MoneyGuardViolation]:
    """S5-SAI-008 (#2540) canonical facade: validate task_type and scan output_json for money violations."""
    if not isinstance(task_type, str) or not task_type.strip() or task_type not in ALLOWED_TASK_TYPES:
        raise ValueError(
            f"Unsupported task_type {task_type!r} for money_guard.check; "
            f"expected one of {sorted(ALLOWED_TASK_TYPES)}"
        )
    if isinstance(output_json, (str, bytes, bytearray, memoryview)):
        text = output_json if isinstance(output_json, str) else bytes(output_json).decode("utf-8", errors="replace")
        text = text.strip()
        if text.startswith(("{", "[")):
            try:
                _ensure_safe_json_depth(text)
                parsed = json.loads(text)
            except RecursionError as exc:
                raise ValueError(f"JSON nesting depth exceeds {MAX_JSON_NESTING_DEPTH}") from exc
            except json.JSONDecodeError:
                pass  # Even malformed drafts must still pass the text scan.
            else:
                if isinstance(parsed, (dict, list)):
                    return scan_output_payload(parsed)
        return scan_output_values(text)
    _ensure_safe_object_depth(output_json)
    return scan_output_payload(output_json)


def sanitize_text_for_money(
    text: str,
    *,
    replacement: str = "费用口径待正式报价确认",
    field_path: str = "draft",
) -> tuple[str, list[MoneyGuardViolation]]:
    """Intercept and neutralize monetary expressions in draft text so final outputs stay 0-leak.

    Reuses the exact deduplicated/merged spans from _detect_money_spans in a single reverse pass,
    guaranteeing zero residual monetary digits or fragments.

    Returns (sanitized_text, intercepted_violations).
    """
    spans = _detect_money_spans(text)
    if not spans:
        return text, []

    violations = [
        MoneyGuardViolation(
            error_code=ERROR_MONEY_IN_OUTPUT,
            field_path=field_path,
            rule_name=rule_name,
            matched_text=matched_text,
        )
        for _, _, rule_name, matched_text in spans
    ]

    # Single-pass reverse replacement over the merged non-overlapping spans on original text.
    sanitized = text
    for start, end, _, _ in reversed(spans):
        sanitized = sanitized[:start] + replacement + sanitized[end:]

    # Collapse repeated replacement phrases and stray duplicate separators.
    dup_re = re.compile(rf"(?:{re.escape(replacement)}[、，,\s/]*){{2,}}")
    sanitized = dup_re.sub(replacement, sanitized)
    sanitized = re.sub(r"\s{2,}", " ", sanitized).strip()

    # Defensive re-check: if nested/chained monetary context still triggers after redaction,
    # run at most one additional span pass before falling back to safe neutral text.
    residual_spans = _detect_money_spans(sanitized)
    if residual_spans:
        for start, end, _, _ in reversed(residual_spans):
            sanitized = sanitized[:start] + replacement + sanitized[end:]
        sanitized = dup_re.sub(replacement, sanitized)
        sanitized = re.sub(r"\s{2,}", " ", sanitized).strip()

    if _detect_money_spans(sanitized):
        sanitized = replacement

    return sanitized, violations
