"""Offline dual-path extractor and hardened pluggable local adapters for S5-SAI-032.

Supports:
- Dual execution paths aligned with S5-SAI-027 (#2589):
  * chunked: segment-boundary chunking using SAI_MINUTES_CHUNK_CHARS (default 6000)
    with SAI_MINUTES_CHUNK_OVERLAP_SEGMENTS (default 2) overlapping segments,
    per-chunk local extraction, and cross-chunk merge/deduplication.
  * unchunked: single-window extraction capped at SAI_EVAL_UNCHUNKED_MAX_CHARS (default 6000)
    on complete segment boundaries (aligned with chunk threshold for honest comparison).
- Three pluggable adapters (SAI_EVAL_EXTRACTOR=baseline|file|http_local), zero foreign SDKs:
  * http_local enforces explicit loopback + RFC1918 CIDR allowlist (no ULA/TEST-NET/doc IPs),
    forbids userinfo/invalid ports/proxies/redirects, caps response size, and classifies
    transport failures as LocalHttpExecutionError (exit code 2).
"""

from __future__ import annotations

import http.client
import ipaddress
import json
import math
import os
import re
import socket
import ssl
import time
import urllib.error
import urllib.parse
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable, Literal, Protocol

from .money_guard import (
    MAX_JSON_NESTING_DEPTH,
    _ensure_safe_json_depth,
    sanitize_text_for_money,
    scan_text_for_money,
)
from .schemas import (
    DEFAULT_CHUNK_CHARS,
    DEFAULT_CHUNK_OVERLAP_SEGMENTS,
    Attitude,
    BudgetSignal,
    CompetitorCategory,
    DecisionMakerRole,
    ExtractionInput,
    InputFormat,
    NeedType,
    OwnerSide,
    PredictionFileRecord,
    Priority,
    SpeakerRole,
    TranscriptSegment,
)

MAX_HTTP_RESPONSE_BYTES = 5 * 1024 * 1024  # 5 MiB cap for local HTTP adapter
DEFAULT_HTTP_TIMEOUT_SECONDS = 60.0  # S5-EVAL-003 (#1987) default 60s
DEFAULT_HTTP_MAX_RETRIES = 1  # S5-EVAL-003 (#1987) single retry on transient network failure

_INPUT_PHONE_PII_RE = re.compile(r"(?<!\d)1[3-9]\d{9}(?!\d)")
_INPUT_EMAIL_PII_RE = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}")
_STRICT_ORG_REF_RE = re.compile(r"\A\[ORG_\d+\]\Z")
_STRICT_SPEAKER_LABEL_RE = re.compile(r"\AS\d+\Z")

_ALLOWED_IPV4_NETWORKS = (
    ipaddress.ip_network("127.0.0.0/8"),
    ipaddress.ip_network("10.0.0.0/8"),
    ipaddress.ip_network("172.16.0.0/12"),
    ipaddress.ip_network("192.168.0.0/16"),
)
_ALLOWED_IPV6_NETWORKS = (
    ipaddress.ip_network("::1/128"),
)


class ExternalEndpointForbiddenError(ValueError):
    """Raised when http_local adapter is pointed at a non-loopback / non-RFC1918 endpoint."""


class LocalHttpExecutionError(RuntimeError):
    """Raised when local HTTP transport fails (network/timeout/non-2xx/redirect/oversized response)."""


def _parse_strict_int_env(name: str, raw: str, *, min_value: int) -> int:
    stripped = raw.strip()
    if not re.fullmatch(r"[+-]?\d+", stripped):
        raise ValueError(f"Environment variable {name} must be an integer, got {raw!r}")
    val = int(stripped)
    if val < min_value:
        raise ValueError(f"Environment variable {name} must be >= {min_value}, got {val}")
    return val


def _parse_strict_float_env(name: str, raw: str, *, min_value: float) -> float:
    stripped = raw.strip()
    try:
        val = float(stripped)
    except ValueError as exc:
        raise ValueError(f"Environment variable {name} must be a number, got {raw!r}") from exc
    if not (val >= min_value) or val == float("inf"):
        raise ValueError(f"Environment variable {name} must be >= {min_value}, got {val}")
    return val


@dataclass
class ExtractorConfig:
    """Environment-driven extractor configuration (no hardcoded secrets)."""

    extractor_type: Literal["baseline", "file", "http_local"] = "baseline"
    chunk_chars: int = DEFAULT_CHUNK_CHARS
    chunk_overlap_segments: int = DEFAULT_CHUNK_OVERLAP_SEGMENTS
    unchunked_max_chars: int = DEFAULT_CHUNK_CHARS
    prompt_version: str = "v1"
    predictions_path: Path | None = None
    local_endpoint: str | None = None
    local_api_key: str | None = None
    http_timeout_seconds: float = DEFAULT_HTTP_TIMEOUT_SECONDS
    http_max_retries: int = DEFAULT_HTTP_MAX_RETRIES

    def __post_init__(self) -> None:
        if isinstance(self.chunk_chars, bool) or not isinstance(self.chunk_chars, int) or self.chunk_chars < 1:
            raise ValueError(f"chunk_chars must be a positive integer >= 1, got {self.chunk_chars!r}")
        if (
            isinstance(self.chunk_overlap_segments, bool)
            or not isinstance(self.chunk_overlap_segments, int)
            or self.chunk_overlap_segments < 0
        ):
            raise ValueError(
                f"chunk_overlap_segments must be a non-negative integer >= 0, got {self.chunk_overlap_segments!r}"
            )
        if (
            isinstance(self.unchunked_max_chars, bool)
            or not isinstance(self.unchunked_max_chars, int)
            or self.unchunked_max_chars < 1
        ):
            raise ValueError(
                f"unchunked_max_chars must be a positive integer >= 1, got {self.unchunked_max_chars!r}"
            )
        if (
            isinstance(self.http_timeout_seconds, bool)
            or not isinstance(self.http_timeout_seconds, (int, float))
            or self.http_timeout_seconds <= 0
            or self.http_timeout_seconds == float("inf")
        ):
            raise ValueError(
                f"http_timeout_seconds must be a finite positive number, got {self.http_timeout_seconds!r}"
            )
        if (
            isinstance(self.http_max_retries, bool)
            or not isinstance(self.http_max_retries, int)
            or self.http_max_retries < 0
        ):
            raise ValueError(f"http_max_retries must be a non-negative integer >= 0, got {self.http_max_retries!r}")
        if self.extractor_type not in ("baseline", "file", "http_local"):
            raise ValueError(f"Unsupported extractor_type: {self.extractor_type!r}")

    @classmethod
    def from_env(cls) -> ExtractorConfig:
        extractor_raw = os.getenv("SAI_EVAL_EXTRACTOR", "baseline").strip().lower()
        if extractor_raw not in ("baseline", "file", "http_local"):
            raise ValueError(
                f"Invalid SAI_EVAL_EXTRACTOR={extractor_raw!r}; expected one of baseline|file|http_local"
            )

        if os.getenv("SAI_MINUTES_CHUNK_CHARS") is not None:
            chunk_chars = _parse_strict_int_env(
                "SAI_MINUTES_CHUNK_CHARS", os.environ["SAI_MINUTES_CHUNK_CHARS"], min_value=1
            )
        elif os.getenv("SAI_EVAL_CHUNK_THRESHOLD") is not None:
            chunk_chars = _parse_strict_int_env(
                "SAI_EVAL_CHUNK_THRESHOLD", os.environ["SAI_EVAL_CHUNK_THRESHOLD"], min_value=1
            )
        else:
            chunk_chars = DEFAULT_CHUNK_CHARS

        if os.getenv("SAI_MINUTES_CHUNK_OVERLAP_SEGMENTS") is not None:
            overlap = _parse_strict_int_env(
                "SAI_MINUTES_CHUNK_OVERLAP_SEGMENTS",
                os.environ["SAI_MINUTES_CHUNK_OVERLAP_SEGMENTS"],
                min_value=0,
            )
        else:
            overlap = DEFAULT_CHUNK_OVERLAP_SEGMENTS

        if os.getenv("SAI_EVAL_UNCHUNKED_MAX_CHARS") is not None:
            unchunked_max = _parse_strict_int_env(
                "SAI_EVAL_UNCHUNKED_MAX_CHARS",
                os.environ["SAI_EVAL_UNCHUNKED_MAX_CHARS"],
                min_value=1,
            )
        else:
            unchunked_max = chunk_chars

        timeout_s = (
            _parse_strict_float_env(
                "SAI_EVAL_HTTP_TIMEOUT_SECONDS", os.environ["SAI_EVAL_HTTP_TIMEOUT_SECONDS"], min_value=0.1
            )
            if os.getenv("SAI_EVAL_HTTP_TIMEOUT_SECONDS") is not None
            else DEFAULT_HTTP_TIMEOUT_SECONDS
        )
        max_retries = (
            _parse_strict_int_env("SAI_EVAL_HTTP_MAX_RETRIES", os.environ["SAI_EVAL_HTTP_MAX_RETRIES"], min_value=0)
            if os.getenv("SAI_EVAL_HTTP_MAX_RETRIES") is not None
            else DEFAULT_HTTP_MAX_RETRIES
        )

        pred_env = os.getenv("SAI_EVAL_PREDICTIONS_PATH")
        return cls(
            extractor_type=extractor_raw,  # type: ignore[arg-type]
            chunk_chars=chunk_chars,
            chunk_overlap_segments=overlap,
            unchunked_max_chars=unchunked_max,
            prompt_version=os.getenv("SAI_EVAL_PROMPT_VERSION", "v1").strip() or "v1",
            predictions_path=Path(pred_env) if pred_env else None,
            local_endpoint=os.getenv("SAI_EVAL_LOCAL_ENDPOINT") or None,
            local_api_key=os.getenv("SAI_EVAL_LOCAL_API_KEY") or None,
            http_timeout_seconds=timeout_s,
            http_max_retries=max_retries,
        )


@dataclass
class ExtractionAttempt:
    """Raw output wrapper returned by an extractor before strict schema + money_guard validation."""

    sample_id: str
    mode: Literal["chunked", "unchunked"]
    raw_output: Any
    parse_error: str | None = None
    raw_draft_interceptions: int = 0
    draft_interception_details: list[str] = field(default_factory=list)
    chunks_processed: int = 1
    truncated_segment_count: int = 0
    latency_ms: float | None = None
    token_usage: dict[str, Any] | None = None


class BaseExtractor(Protocol):
    name: str

    def extract(
        self,
        item: ExtractionInput,
        *,
        mode: Literal["chunked", "unchunked"],
        config: ExtractorConfig,
    ) -> ExtractionAttempt: ...


# ---------------------------------------------------------------------------
# Segment-aware chunking (S5-SAI-027) & single-window truncation
# ---------------------------------------------------------------------------


def _rendered_segment_len(seg: TranscriptSegment, input_format: InputFormat) -> int:
    if input_format == InputFormat.TRANSCRIPT:
        return len(f"{seg.speaker_role.value}：{seg.text}")
    return len(seg.text)


def _total_rendered_len(segments: list[TranscriptSegment], input_format: InputFormat) -> int:
    if not segments:
        return 0
    return sum(_rendered_segment_len(s, input_format) for s in segments) + max(0, len(segments) - 1)


def _segment_text_budget(limit: int, input_format: InputFormat, name: str) -> int:
    if isinstance(limit, bool) or not isinstance(limit, int) or limit < 1:
        raise ValueError(f"{name} must be a positive integer >= 1, got {limit!r}")
    prefix_len = len("我方：") if input_format == InputFormat.TRANSCRIPT else 0
    if limit <= prefix_len:
        raise ValueError(f"{name} must be >= {prefix_len + 1} for a transcript prefix and nonblank text")
    return limit - prefix_len


def _split_oversized_segment(
    seg: TranscriptSegment,
    *,
    input_format: InputFormat,
    max_chars: int,
) -> list[TranscriptSegment]:
    """Split a single segment exceeding max_chars into hard-capped pieces preserving seq & speaker metadata (F1-06)."""
    text_budget = _segment_text_budget(max_chars, input_format, "max_chars")
    if len(seg.text) <= text_budget:
        return [seg]
    pieces: list[TranscriptSegment] = []
    placeholders = _PLACEHOLDER_TOKEN_RE.finditer(seg.text)
    token = next(placeholders, None)
    pos = 0
    total = len(seg.text)
    while pos < total:
        end = min(total, pos + text_budget)
        # Avoid cutting in the middle of a [PERSON_n]/[ORG_n] placeholder when budget allows
        while token and token.end() <= end:
            token = next(placeholders, None)
        if token and pos < token.start() < end:
            end = token.start()
        chunk_txt = seg.text[pos:end].strip()
        pos = end
        if not chunk_txt:
            continue
        pieces.append(
            TranscriptSegment(
                seq=seg.seq,
                speaker_role=seg.speaker_role,
                speaker_label=seg.speaker_label,
                text=chunk_txt,
            )
        )
    return pieces


def chunk_segments(
    segments: list[TranscriptSegment],
    *,
    input_format: InputFormat,
    chunk_chars: int = DEFAULT_CHUNK_CHARS,
    overlap_segments: int = DEFAULT_CHUNK_OVERLAP_SEGMENTS,
) -> list[list[TranscriptSegment]]:
    """Split segments along speaker-turn boundaries with N-segment overlap and hard per-chunk cap (S5-SAI-027 / F1-06)."""
    _segment_text_budget(chunk_chars, input_format, "chunk_chars")
    if isinstance(overlap_segments, bool) or not isinstance(overlap_segments, int) or overlap_segments < 0:
        raise ValueError(f"overlap_segments must be a non-negative integer >= 0, got {overlap_segments!r}")

    if not segments:
        return []

    # F1-06: Enforce hard per-segment cap so no single oversized segment bypasses chunk_chars
    bounded_segments: list[TranscriptSegment] = []
    for seg in segments:
        if _rendered_segment_len(seg, input_format) > chunk_chars:
            bounded_segments.extend(_split_oversized_segment(seg, input_format=input_format, max_chars=chunk_chars))
        else:
            bounded_segments.append(seg)

    if _total_rendered_len(bounded_segments, input_format) <= chunk_chars or len(bounded_segments) <= 1:
        return [list(bounded_segments)]

    chunks: list[list[TranscriptSegment]] = []
    start = 0
    n = len(bounded_segments)
    while start < n:
        cur_chars = 0
        end = start
        while end < n:
            seg_len = _rendered_segment_len(bounded_segments[end], input_format) + (1 if end > start else 0)
            if end > start and cur_chars + seg_len > chunk_chars:
                break
            cur_chars += seg_len
            end += 1
        chunks.append(bounded_segments[start:end])
        if end >= n:
            break
        # Guarantee strictly monotonic forward progress without ever skipping segments.
        next_start = max(start + 1, end - overlap_segments)
        start = next_start
    return chunks


def truncate_segments_unchunked(
    segments: list[TranscriptSegment],
    *,
    input_format: InputFormat,
    max_chars: int = DEFAULT_CHUNK_CHARS,
) -> tuple[list[TranscriptSegment], int]:
    """Keep segments strictly within single-window budget (hard-truncating an oversized first segment); return (kept, dropped_count)."""
    _segment_text_budget(max_chars, input_format, "max_chars")

    if not segments:
        return [], 0
    if _total_rendered_len(segments, input_format) <= max_chars:
        return list(segments), 0

    kept: list[TranscriptSegment] = []
    cur_chars = 0
    for seg in segments:
        seg_len = _rendered_segment_len(seg, input_format) + (1 if kept else 0)
        if cur_chars + seg_len > max_chars:
            if not kept:
                # F1-06: Hard cap first segment so unchunked window never silently exceeds max_chars
                pieces = _split_oversized_segment(seg, input_format=input_format, max_chars=max_chars)
                kept.append(pieces[0])
            break
        kept.append(seg)
        cur_chars += seg_len
    return kept, len(segments) - len(kept)


# ---------------------------------------------------------------------------
# General-purpose Chinese commercial-space leasing offline baseline extractor
# ---------------------------------------------------------------------------

_PERSON_RE = re.compile(r"\[PERSON_\d+\]")
_ORG_RE = re.compile(r"\[ORG_\d+\]")
# F2-06: Strictly align placeholder token protection with S5-SAI-002 ([PERSON_n] / [ORG_n] only)
_PLACEHOLDER_TOKEN_RE = re.compile(r"\[(?:PERSON|ORG)_\d+\]")
_SENTENCE_SPLIT_RE = re.compile(r"[。！？；;\n]+")
# P1-2: Protect thousands-separator commas (e.g. '1,100平方米', '1,200,000') from subclause splitting.
_SUBCLAUSE_SPLIT_RE = re.compile(r"[，]+|(?<!\d),+|,(?!(?:\d{3})+(?!\d))")

_NEED_KEYWORDS: dict[NeedType, tuple[str, ...]] = {
    NeedType.PRIVATE_OFFICE: (
        "独立办公室",
        "独立办公间",
        "独立办公套间",
        "独立静音套间",
        "独立封闭办公室",
        "独立封闭定制办公室",
        "独立办公空间",
        "独立办公区",
        "独立套间",
        "独立间",
        "封闭办公",
        "定制办公室",
        "定制办公间",
        "教研套间",
        "精装套间",
        "独立精装",
        "整层",
        "独栋",
        "套间",
        "小套间",
    ),
    NeedType.WORKSTATION: (
        "开放式协作工位",
        "连排固定工位",
        "固定研发工位",
        "开放散座工位",
        "开放工位",
        "固定工位",
        "移动工位",
        "流动工位",
        "弹性扩展工位",
        "弹性工位",
        "共享工位",
        "灵活工位",
        "开放散座",
        "散座",
        "卡位",
        "办公位",
        "工位",
    ),
    NeedType.MEETING_ROOM: (
        "评审会议室",
        "视频会议室",
        "全景会议室",
        "多媒体会议室",
        "大会议室",
        "中型会议室",
        "小会议室",
        "会议室",
        "洽谈室",
        "提案室",
        "讨论室",
        "电话亭",
        "静音舱",
        "面试间",
    ),
    NeedType.REGISTERED_ADDRESS: (
        "工商注册地址",
        "红本工商注册",
        "红本注册",
        "营业执照注册地址",
        "注册地址变更",
        "工商注册变更",
        "注册迁移",
        "主体注册",
        "工商注册",
        "注册地址",
        "注册挂靠",
        "挂靠地址",
        "工商变更",
        "地址变更",
        "迁址",
        "营业执照",
        "开票地址",
        "开户地址",
        "税务登记",
        "税务备案",
        "工商新设",
        "红本场地",
        "场地备案",
        "一址多照",
        "场地证明",
    ),
    NeedType.RESOURCE_MATCHING: (
        "资源对接",
        "产业资源",
        "产业生态",
        "生态对接",
        "生态合作",
        "创投机构",
        "投融资对接",
        "产业基金",
        "政策申报",
        "政策补贴",
        "补贴申报",
        "政策辅导",
        "专精特新",
        "高企",
        "产业链对接",
        "供应链对接",
        "供应链",
        "上下游对接",
        "渠道对接",
        "客户引荐",
        "定向引荐",
        "资源引荐",
        "产投",
        "业务对接",
        "技术共创",
        "联合实验室",
        "跨境认证",
        "生态推广",
        "融资对接",
    ),
    NeedType.EVENT: (
        "多功能培训活动厅",
        "培训活动厅",
        "旗舰主活动厅",
        "主活动厅",
        "活动厅",
        "活动场地",
        "小活动场",
        "多功能活动",
        "多功能场地",
        "路演厅",
        "路演场地",
        "闭门路演",
        "沙龙厅",
        "沙龙场地",
        "分享沙龙",
        "技术沙龙",
        "沙龙",
        "发布会",
        "行业论坛",
        "合规峰会",
        "峰会",
        "生态大会",
        "黑客松",
        "共创会",
        "选品会",
        "公开课",
        "训练营",
        "分享会",
        "宣讲会",
        "团建场地",
        "办路演",
        "办活动",
    ),
    NeedType.MEMBERSHIP: (
        "企业会员",
        "会员服务包",
        "会员服务",
        "会员权益",
        "会员包",
        "全国跨城会员",
        "跨城会员",
        "跨城通卡",
        "多城市通卡",
        "全国通卡",
        "跨城通办",
        "跨店办公",
        "通卡",
        "高速对称宽带",
        "咖啡茶歇",
        "现磨咖啡",
        "打印额度",
        "文印",
        "茶歇",
        "前台代收",
        "访客预约",
        "行政托管",
        "社群权益",
        "社群活动",
        "贵宾接待室",
        "企服权益",
        "会员卡",
    ),
    NeedType.OTHER: (
        "独立弱电机房",
        "弱电机房",
        "独立机房",
        "双因子门禁",
        "夜班门禁",
        "24h夜班门禁",
        "剪辑审片室",
        "剪辑室",
        "审片室",
        "母婴室",
        "直播室",
        "样品间",
        "样品储物",
        "模型展示",
        "暂存间",
        "储物间",
        "库房",
        "仓储",
        "独立新风空调",
        "24小时空调",
        "延时空调",
        "夜间空调",
        "隔音改造",
        "门缝隔音",
        "静音密封条",
        "停车位",
        "地下车位",
        "固定车位",
        "充电桩",
        "专线网络",
        "独立宽带",
        "千兆专线",
        "双线千兆",
        "独立VLAN",
        "门禁考勤",
        "独立排风",
        "货梯",
        "三相电",
        "承重",
        "宠物友好",
        "LOGO墙",
        "机房",
        "机柜",
        "车位",
    ),
}

_EXPLICIT_WORKSTATION_CUES = (
    "开放式协作工位",
    "连排固定工位",
    "固定研发工位",
    "开放散座工位",
    "开放工位",
    "固定工位",
    "流动工位",
    "移动工位",
    "弹性工位",
    "弹性扩展工位",
    "共享工位",
    "灵活工位",
    "开放散座",
    "散座",
    "卡位",
)

_DEMAND_CUES = (
    "需要",
    "需",
    "希望",
    "想",
    "计划",
    "打算",
    "准备",
    "看中",
    "看重",
    "关注",
    "必须",
    "要求",
    "考虑",
    "配",
    "配套",
    "配备",
    "安排",
    "解决",
    "扩展",
    "新增",
    "增加",
    "升级",
    "扩招",
    "落地",
    "预留",
    "支持",
    "提供",
    "有没有",
    "最好有",
    "得有",
    "刚需",
    "诉求",
    "要",
    "优先",
    "打算要",
    "偏爱",
    "偏好",
    "承接",
    "举办",
    "高频用",
    "常用",
    "开通",
    "对接",
    "引荐",
    "办理",
    "划出",
    "隔出",
    "保障",
    "加装",
    "含在",
    "包含",
    "纳入",
    "覆盖",
    "享受",
    "享有",
    "使用",
    "能不能",
    "可以",
)

_OUR_RECAP_CUES = (
    "您刚才提到",
    "您这边需要",
    "贵司需要",
    "帮您确认一下需求",
    "汇总一下您的核心需求",
    "确认一下您的需求",
)

_NEGATION_CUES = (
    "不需要",
    "不要",
    "暂不考虑",
    "暂时不需要",
    "暂不需要",
    "不考虑",
    "不再需要",
    "不再考虑",
    "不再",
    "不用",
    "不租",
    "取消",
    "作废",
    "划掉",
    "划改",
    "放弃",
    "先不用",
    "不用了",
    "不打算",
    "排除",
    "彻底放弃",
    "砍掉",
)

# P1-2: Revision/override cues indicating an updated confirmed headcount/area replaces an earlier estimate.
_REVISION_OVERRIDE_CUES = (
    "推翻",
    "改按",
    "统一按",
    "调整为",
    "改成",
    "改为",
    "换成",
    "最终按",
    "最终确认",
    "最新按",
    "扩编至",
    "扩编到",
    "扩至",
    "扩到",
    "上调至",
    "修订为",
    "新口径",
    "按最新",
)

_OLD_CONTEXT_PREFIXES = (
    "现在租的",
    "目前租的",
    "原来的",
    "老办公室",
    "现有工位",
    "原本工位",
    "隔壁那家",
    "隔壁会议室",
    "之前租的",
    "以前我们在外面",
    "最初只想",
    "起初只想",
    "起初打算",
    "最早想",
)

# General hypothetical-consequence warning filter: avoids treating undesirable fallback scenarios
# (e.g. "如果按旧口径...就得砸墙/被迫拆出去租散座") as positive space needs.
_HYPOTHETICAL_WARNING_RE = re.compile(
    r"(?:如果|要是|假如|倘若)[^。！？；;]{0,40}(?:就得|被迫|砸墙|拆出去|二次改造|返工|白花|浪费|爆满|坐不下)"
)

_LOCATION_ANCHOR_SUFFIXES = ("附近", "内部", "旁边", "对面", "门口", "走廊", "本身", "之外", "以外", "里", "内", "中")

_HW_NON_NEED_PREFIXES = (
    "【",
    "参会",
    "到场",
    "价格",
    "预算",
    "竞品",
    "待办",
    "签前待办",
    "后续待办",
    "双方待办",
    "下一步",
    "Follow-up",
    "follow-up",
    "TODO",
    "Todo",
    "Action",
    "顾虑",
    "异议",
    "卡点",
    "结论",
    "备注",
    "聊了约",
)

_HIGH_PRIORITY_CUES = ("必须", "刚需", "强刚需", "核心", "首要", "一定要", "优先", "硬性", "重点", "急需", "急办", "马上", "尽快", "底线", "最要命")
_LOW_PRIORITY_CUES = ("顺便", "有的话更好", "以后再说", "远期", "不急", "可选", "次要", "备用", "锦上添花", "后期再看", "优先级低", "偶尔")

# P1-2: Support thousands-separated numbers like '1,100平方米'
_QUANTITY_HINT_RE = re.compile(
    r"(?:(?:\d{1,3}(?:,\d{3})+|\d+)(?:[-~至到](?:\d{1,3}(?:,\d{3})+|\d+))?)\s*(?:个|间|套|名|位|辆|台|场)?\s*"
    r"(?:连排固定工位|固定研发工位|研发工位|固定工位|开放工位|流动工位|移动工位|弹性工位|工位|人|独立间|办公室|套间|会议室|平方米|平米|㎡|平(?!\s*/)|车位|停车位|充电桩|小时)"
)

_TIMELINE_RE = re.compile(
    r"(?:本|下|下下)?(?:月底前|月初|月中|季度末前|季度|周内)|(?:明年|今年)?Q[1-4](?:初|中|底|前)?"
    r"|(?:今年|明年)?\d{1,2}月(?:\d{1,2}[日号]|初|中旬|底|前)?"
    r"|\d+个?(?:月|周|工作日)内|两周内|半个月内|半年内|年底前|春节前|元旦后|下周[一二三四五六日天]?|近期|尽快"
)

_DISCOURSE_FILLER_RE = re.compile(
    r"^(?:(?:好的|行|对对对|对|嗯|是的|没问题|说实话|其实|另外|此外|顺便|还有|而且|不过|但是|所以|那么|那|哦对了|我插一句|我再补充一个[^：:，,]*|接下来[^：:，,]*)[，,：:\s]*)+"
)
_LABEL_PREFIX_RE = re.compile(
    r"^(?:(?:第[一二三四五六七八九十]+[条项个块步]|核心需求\d*|强刚需\d*|需求\d*|空间|注册|资源|会员|活动|其他配套|其他|待办[-—]?(?:我方|对方)?|我方待办|对方待办|下一步|后续动作)[^：:]{0,12}[：:]\s*)"
)

_PRIVATE_OFFICE_FLEX_RE = re.compile(r"独立[^\s，。；;]{0,6}(?:办公室|办公间|办公区|办公整区|整区|办公空间|办公|套间)")
_RESOURCE_MATCH_FLEX_RE = re.compile(
    r"(?:对接[^\s，。；;]{0,12}(?:会员企业|企业|机构|基金|资源|渠道|伙伴)|生态(?:赋能|联动|合作|圈)|社区[^\s，。；;]{0,10}会员企业)"
)

_CLOSING_WRAPUP_CUES = (
    "今天聊下来",
    "总体看下来",
    "整体看下来",
    "就这么安排",
    "非常满意",
    "太感谢",
    "辛苦您",
    "期待本周",
    "期待下周",
    "回头我把",
    "我们今天先到这",
    "感谢您今天",
    "总体很认可",
    "认领第",
    "承接：",
    "方便社区运营提前",
    "非常有实际帮助",
    "非常有帮助",
    "只要明天",
    "我这边主要是把",
    "确认稳妥",
)

_TYPE_SCOPED_MODIFIERS: dict[NeedType, tuple[str, ...]] = {
    NeedType.PRIVATE_OFFICE: (
        "独立", "封闭", "定制", "静音", "采光", "朝南", "层高", "套间", "整层", "整区", "扩租", "弹性",
        "前台", "总裁", "总监", "合伙人", "财务室", "档案室", "茶室", "尽调室", "防静电", "联调室", "平米", "平方米", "㎡",
    ),
    NeedType.WORKSTATION: ("工位", "开放", "固定", "连排", "弹性", "扩展", "散座", "流动", "加座", "协作", "研发", "实习生", "隔离", "外协", "外包"),
    NeedType.MEETING_ROOM: ("会议室", "洽谈室", "提案室", "评审", "高清", "大屏", "投屏", "视频", "全景", "隔音", "保密", "电话亭", "静音舱", "预约", "色准", "白板", "录播", "广角"),
    NeedType.REGISTERED_ADDRESS: ("工商", "注册", "红本", "营业执照", "变更", "迁址", "挂靠", "一址多照", "核查", "年审", "税务", "开户", "开票", "场地证明", "备案", "药监", "唯一室号", "独立编码"),
    NeedType.RESOURCE_MATCHING: ("资源", "对接", "创投", "基金", "产投", "政策", "补贴", "申报", "辅导", "高企", "专精特新", "供应链", "注塑", "声学", "模组", "生态", "引荐", "实验室", "高校", "认证", "共创", "会员企业", "律所", "知产", "跨境", "电商", "银行"),
    NeedType.EVENT: ("活动", "路演", "沙龙", "峰会", "发布会", "论坛", "训练营", "公开课", "选品会", "共创会", "黑客松", "大会", "报告厅", "研讨会", "订货会", "投影", "大屏", "签到", "茶歇", "摆台", "锁档", "多功能", "课桌"),
    NeedType.MEMBERSHIP: ("会员", "通卡", "跨城", "跨店", "多城市", "全国", "咖啡", "茶歇", "打印", "文印", "访客", "登记", "预约", "门禁", "宽带", "无线", "网络", "对称", "前台", "社群", "贵宾", "接待室", "快递"),
    NeedType.OTHER: ("机房", "弱电", "双因子", "门禁", "考勤", "VLAN", "双线", "审计日志", "隔音", "改造", "密封条", "直播室", "剪辑", "审片", "母婴室", "样品", "模型", "暂存间", "储物", "门锁", "空调", "新风", "延时", "夜间", "夜班", "24小时", "24h", "车位", "充电桩", "快充", "卸货", "货梯", "三相电", "承重", "排风", "宠物", "LOGO墙", "光纤", "UPS", "消防"),
}

_TITLE_RE = re.compile(
    r"(?:联合创始人|创始人|首席执行官|CEO|CTO|COO|CFO|VP|副总裁|执行合伙人|管理合伙人|合伙人|总经理|总裁"
    r"|行政总监|人事总监|财务总监|法务总监|采购总监|运营总监|研发总监|市场总监|技术总监|设计总监|内容总监|产品总监|总监"
    r"|技术负责人|项目负责人|行政负责人|采购负责人|财务负责人|业务负责人|算法负责人|负责人"
    r"|行政主管|剪辑主管|运营主管|行政经理|人事经理|采购经理|财务经理|法务经理|运营经理|项目经理|制片统筹|法务|经理|主管|老板)"
)

_DM_ROLE_CUES: list[tuple[DecisionMakerRole, tuple[str, ...]]] = [
    (
        DecisionMakerRole.DECISION_MAKER,
        (
            "拍板", "最终决定", "最终拍板", "实控", "签字权", "审批权", "定夺", "老板", "创始人",
            "联合创始人", "CEO", "总经理", "总裁", "执行合伙人", "管理合伙人", "一把手", "主理人", "最终批准", "预算拍板",
        ),
    ),
    (
        DecisionMakerRole.GATEKEEPER,
        (
            "财务", "法务", "采购", "合规", "把关", "审核条款", "条款审核", "供应商资质", "资质准入",
            "卡流程", "控预算", "费用测算", "风控", "资质审核", "合同审核", "审批把关", "预算审核", "审计",
        ),
    ),
    (
        DecisionMakerRole.USER,
        (
            "实际办公", "一线使用", "团队日常", "日常使用", "日常作业", "使用者", "使用方", "落地执行",
            "平时管行政", "行政主管", "行政经理", "人力行政", "人事行政", "运营经理", "剪辑主管", "制片统筹",
            "教研", "员工体验", "日常通勤",
        ),
    ),
    (
        DecisionMakerRole.INFLUENCER,
        (
            "专业建议", "提建议", "建议", "推荐", "主推", "技术评估", "参谋", "影响力", "牵头", "统筹推进",
            "CTO", "COO", "VP", "副总裁", "设计总监", "内容总监", "技术总监", "研发总监", "产品总监",
            "市场总监", "运营总监", "总监", "负责人", "合伙人", "帮着推",
        ),
    ),
]

_ATTITUDE_CUES: list[tuple[Attitude, tuple[str, ...]]] = [
    (
        Attitude.SKEPTICAL,
        ("担心", "顾虑", "怀疑", "不太确定", "犹豫", "挑刺", "偏贵", "太贵", "偏小", "偏远", "隔音", "吵", "质疑", "纠结", "不太满意", "有保留", "持怀疑", "反对", "偏犹豫"),
    ),
    (
        Attitude.SUPPORTIVE,
        ("很满意", "满意", "认可", "很喜欢", "挺认可", "挺好", "不错", "很支持", "支持", "倾向", "优先考虑", "符合预期", "没问题", "推进", "看中", "主推", "意愿偏支持"),
    ),
    (
        Attitude.NEUTRAL,
        ("中立", "暂中立", "客观", "再对比", "对比看看", "走流程", "了解情况", "先看看", "评估一下", "观望"),
    ),
]

_NEXT_STEP_CUES = (
    "发一份", "打包发", "发送", "发给", "发过去", "发过来", "发到群里", "发进", "发出", "递交", "交付", "复核",
    "发方案", "发平面图", "发视频", "发合同", "发清单", "发资料", "发手册", "发样本", "发对比表", "提供", "提交",
    "安排", "协调", "组织", "汇总", "核实", "敲定", "审阅", "确认", "回复", "反馈", "拉会", "拉群",
    "约复看", "约带看", "约个时间", "复看", "复访", "二看", "预约复看", "预约带看", "预约参观", "预约拜访",
    "预约时间", "整理", "报批", "内部沟通", "内部汇报", "内部确认", "内部审批", "内部商议", "汇报", "同步",
    "对接", "起草", "出方案", "回传", "补发", "走流程", "走法务", "走审批", "评审", "给答复", "给反馈",
    "核对", "盖章", "签约", "寄送", "寄出", "邮寄",
)

_STRONG_NEXT_STEP_VERBS = (
    "发一份", "打包发", "发送", "发给", "发过去", "发过来", "发到群里", "发进", "发出", "递交",
    "正式交付", "正式提交", "正式发送", "正式反馈", "发方案", "发平面图", "发视频", "发合同", "发清单",
    "发资料", "提交", "协调", "敲定", "回传", "补发", "起草", "约复看", "约带看", "预约复看", "预约带看",
    "报批", "走法务", "走审批", "内部审批", "内部商议", "内部汇报", "汇报管理层", "给反馈", "给答复",
    "回复", "寄送", "邮寄",
)

# F1-04 & F2-04: Past-event cues excluding future-conditional '完了再/完了后/完了就'
_PAST_DONE_CUES = (
    "已经发了",
    "之前看过",
    "上周看过",
    "上周电话",
    "初步沟通时",
    "做过一次",
    "昨天发过",
    "已完成",
    "已经提交",
    "早已",
    "刚才看了",
    "上次初访",
    "看过附近",
    "已经和",
    "每天要",
    "每周",
    "顺便核实",
    "顺手再核实",
    "已经核实完",
    "刚刚核实完",
    "行程安排",
    "跨部门组织",
    "目前为您预留",
)

_COMPLETED_WITHOUT_FUTURE_FOLLOWUP_RE = re.compile(
    r"核实完了(?!再|后|就|立刻|马上|第一时间|同步|发|给|提交|安排|通知)"
)
_FUTURE_CONDITIONAL_AFTER_DONE_RE = re.compile(
    r"完了(?:再|后|就|立刻|马上|第一时间|同步|发|给|提交|安排|通知)"
)


def _is_past_done_clause(text: str) -> bool:
    """Return True for past-completed recaps while preserving future-conditional '核实完了再发送' (F2-04)."""
    if any(past in text for past in _PAST_DONE_CUES):
        return True
    if _COMPLETED_WITHOUT_FUTURE_FOLLOWUP_RE.search(text) and not _FUTURE_CONDITIONAL_AFTER_DONE_RE.search(text):
        return True
    return False

_FUTURE_ACTION_ANCHOR_RE = re.compile(
    r"(?:今天(?:下午|晚上|下班前)?|今晚|明天|后天|本周[一二三四五六日天]|下周[一二三四五六日天]?|周[一二三四五六日天](?:前|上午|下午|中午前)?"
    r"|月底前|\d+个?工作日|两周内|会后|回去|最晚|签前|签约前|待办|下一步|行动计划|认领|承接|稍后|回头|立刻启动|尽快)"
)

# P1-11: Safe prefix stripper that ONLY removes item numbering and leading deadline phrases,
# NEVER matching across [PERSON_n]/[ORG_n] placeholders or core action verbs (提交/发送/交付/发出/递交).
_STEP_DEADLINE_LEADIN_RE = re.compile(
    r"^(?:(?:第[一二三四五六七八九十]+[项条步][，,：:\s]*)?"
    r"(?:在)?(?:最晚)?(?:今天(?:上午|下午|晚上|下班前)?|今晚|明天(?:上午|中午|下午|前)?|后天(?:上午|中午前|下午|前)?|"
    r"本周[一二三四五六日天]?(?:上午|中午前|下午|下班前|五点前|三点前|十二点前|前)?|"
    r"下周[一二三四五六日天]?(?:上午|中午前|下午|下班前|五点前|三点前|十二点前|前)?|"
    r"\d+个?工作日内|两周内|月底前|\d{1,2}月\d{1,2}[日号]前)(?:之?前)?[，,\s]*"
    r"(?:我方|我们|我会|我先|我来|贵司|对方)?(?:马上|先)?(?:把)?)"
)

_DUE_HINT_RE = re.compile(
    r"(?:今天(?:上午|下午|晚上|下班前)?|今晚|明天(?:上午|中午|下午|前)?|后天(?:上午|中午前|下午|前)?|本?周[一二三四五六日天](?:上午|中午前|下午|前)?"
    r"|下周[一二三四五六日天]?(?:上午|中午前|下午|前|初|中)?|\d+个?工作日内|\d+天内|两周内|月底前|本月底|\d{1,2}月\d{1,2}[日号](?:前)?|会后|稍后|回头)"
)

_OBJECTION_CUES = (
    "担心", "顾虑", "不太满意", "不满意", "问题在于", "偏高", "偏贵", "太贵", "超预算", "成本压力",
    "成本高", "太远", "交通不便", "地铁远", "停车难", "停车位紧张", "车位不够", "隔音", "太吵", "噪音",
    "采光一般", "偏暗", "面积偏小", "空间偏小", "不够大", "不好扩", "扩容难", "审批慢", "流程长",
    "租期太长", "死板", "不够灵活", "网络不稳定", "信号差", "空调", "异味", "电梯慢", "门禁麻烦",
    "注册周期", "违约条款", "一址多照", "迁出", "挑刺",
)

_COMPETITOR_GENERIC_CUES = (
    "另一家", "别家", "竞品", "对面写字楼", "旁边写字楼", "其他联合办公", "传统写字楼", "联办竞品", "备选空间",
)

_COMPETITOR_CATEGORY_CUES: list[tuple[CompetitorCategory, tuple[str, ...]]] = [
    (CompetitorCategory.COWORKING, ("联合办公", "联办", "共享办公", "众创空间", "社区空间", "服务式办公", "品牌空间")),
    (CompetitorCategory.TRADITIONAL_OFFICE, ("传统写字楼", "传统甲级写字楼", "写字楼", "商务楼", "大厦", "甲级", "乙级", "办公楼")),
    (CompetitorCategory.INDUSTRIAL_PARK, ("产业园", "科技园", "孵化器", "加速器", "科创园", "园区")),
    (CompetitorCategory.SELF_LEASE, ("自租", "商办", "毛坯", "自装", "独栋自租", "散租")),
]

_FINANCING_NOISE_CUES = ("融资", "天使轮", "Pre-A", "A轮", "B轮", "C轮", "估值", "营收", "销售额", "融了")

_BUDGET_SENSITIVE_STRONG = (
    "预算紧张", "预算有限", "预算抓得很紧", "抓得很紧", "控成本", "成本敏感", "价格敏感", "预算敏感",
    "成本压力", "嫌贵", "偏贵", "太贵", "超预算", "压价", "压我", "砍价", "砍9折", "砍八折",
    "接受不了", "价格博弈", "价格卡点", "便宜一大截", "才好谈", "比价", "降价", "涨幅不超", "卡得非常死", "卡得很紧",
)

_BUDGET_SENSITIVE_SOFT = ("折扣", "打折", "优惠", "免租期", "返佣", "减免", "性价比", "便宜")

_BUDGET_CLEAR_STRONG = (
    "预算明确", "预算已批", "批了预算", "有明确预算", "预算充足", "预算批复", "年度预算", "办公预算",
    "租金预算", "总预算", "月预算", "预算范围", "预算内可谈", "预算封顶", "预算大概", "预算在",
    "预算够", "预算没问题", "预算口径",
)

_SPACE_BUDGET_CONTEXT = ("预算", "月租", "年租", "租金", "总包", "封顶", "投入", "支出", "办公费用", "场地费用")

_ROLE_PRIORITY: dict[DecisionMakerRole, int] = {
    DecisionMakerRole.DECISION_MAKER: 4,
    DecisionMakerRole.GATEKEEPER: 3,
    DecisionMakerRole.INFLUENCER: 2,
    DecisionMakerRole.USER: 1,
}

_PRIORITY_RANK: dict[Priority, int] = {
    Priority.HIGH: 3,
    Priority.MEDIUM: 2,
    Priority.LOW: 1,
}


def _simple_dice(a: str, b: str) -> float:
    na = re.sub(r"[\s，。！？；：、,.!?;:（）()\[\]]+", "", a.lower())
    nb = re.sub(r"[\s，。！？；：、,.!?;:（）()\[\]]+", "", b.lower())
    if not na or not nb:
        return 0.0
    if na == nb:
        return 1.0
    ca = Counter(na[i : i + 2] for i in range(max(1, len(na) - 1))) if len(na) > 1 else Counter({na: 1})
    cb = Counter(nb[i : i + 2] for i in range(max(1, len(nb) - 1))) if len(nb) > 1 else Counter({nb: 1})
    inter = sum((ca & cb).values())
    return (2.0 * inter) / (sum(ca.values()) + sum(cb.values()))


_ITEM_FRAMING_RE = re.compile(
    r"^(?:我们|我方|对方|客户|贵司|这边|明天|后天|今天|本周[一二三四五六日]?|下周[一二三四五六日]?|"
    r"上午|下午|中午|晚上|今晚|向客户|给客户|向对方|给对方|正式|尽快|麻烦|请|现在|目前|最|比较|还是|主要|"
    r"担心的?|顾虑的?|园区的|空间的|[，,：:])+"
)
_ITEM_ENTITY_RE = re.compile(
    r"\[(?:org|person)_\d+\]|[a-z0-9]+(?:号楼|座|区|期|栋|方案)?"
    r"|[一二三四五六七八九十甲乙丙丁东西南北]+(?:号楼|座|区|期|栋|方案)"
    r"|方案[一二三四五六七八九十甲乙丙丁]+"
)


def _should_merge_business_items(left: str, right: str) -> bool:
    """Common action/objection identity test, both within and across chunks."""
    a, b = _business_item_text(left), _business_item_text(right)
    if a == b:
        return True
    if _business_item_entities(a) != _business_item_entities(b):
        return False
    a, b = (_ITEM_FRAMING_RE.sub("", t) or t for t in (a, b))
    if a == b:
        return True
    if _simple_dice(a, b) < 0.72:
        return False
    # Long shared boilerplate can otherwise hide entirely different deliverables.
    start = 0
    while start < min(len(a), len(b)) and a[start] == b[start]:
        start += 1
    x, y = a[start:], b[start:]
    while x and y and x[-1] == y[-1]:
        x, y = x[:-1], y[:-1]
    if x and y:
        if re.search(r"[a-z0-9]", x + y) or _has_contrasting_business_diff(x, y):
            return False
        cx, cy = (re.findall(r"[\u4e00-\u9fff]", t) for t in (x, y))
        if min(len(cx), len(cy)) >= 2 and len(set(cx) & set(cy)) * 2 < min(len(cx), len(cy)):
            return False
    return True


def _trim_text(text: str, max_len: int) -> str:
    """Trim text to <= max_len without ever slicing through a [PERSON_n]/[ORG_n] placeholder (P1-11)."""
    cleaned = re.sub(r"\s+", " ", text).strip(" ，,。；;：:、-")
    if len(cleaned) <= max_len:
        return cleaned

    cut_limit = max_len
    # Ensure we never slice in the middle of a placeholder token like [PERSON_4]
    for m in _PLACEHOLDER_TOKEN_RE.finditer(cleaned):
        if m.start() < cut_limit < m.end():
            cut_limit = m.start()
            break

    cut = cleaned[:cut_limit]
    for sep in ("，", "、", ",", " "):
        idx = cut.rfind(sep)
        if idx >= max_len // 2:
            # Verify sep is not inside a thousands-separated number
            if sep == "," and idx > 0 and idx + 1 < len(cut) and cut[idx - 1].isdigit() and cut[idx + 1].isdigit():
                continue
            return cut[:idx].strip(" ，,。；;：:、-")
    return cut.rstrip(" ，,。；;：:、-[")


_PREAMBLE_COLON_RE = re.compile(
    r"^(?:[^：:]{12,42}(?:诉求|需求|机制|痛点|问题|要求|安排|冗余|合规|考虑|对接|条件))[：:]\s*"
)


def _clean_clause_prefix(clause: str) -> str:
    text = clause.strip()
    for _ in range(3):
        updated = _LABEL_PREFIX_RE.sub("", text).strip()
        updated = _PREAMBLE_COLON_RE.sub("", updated).strip()
        updated = _DISCOURSE_FILLER_RE.sub("", updated).strip()
        if updated == text:
            break
        text = updated
    return text


def _is_negated_around_keyword(clause: str, keyword: str) -> bool:
    idx = clause.find(keyword)
    if idx < 0:
        return False
    # Split on clause commas while preserving thousands-separated numbers
    sub_parts = _SUBCLAUSE_SPLIT_RE.split(clause)
    sub = next((p for p in sub_parts if keyword in p), clause)
    rel = sub.find(keyword)
    if rel < 0:
        return False
    prefix = sub[max(0, rel - 10) : rel]
    suffix = sub[rel + len(keyword) : rel + len(keyword) + 8]
    # In 不要把 X ... the negation governs the following operation, not X itself.
    prefix = prefix.replace("不要把", "")
    if any(neg in prefix for neg in _NEGATION_CUES):
        return True
    if any(neg in suffix for neg in ("不要", "不需要", "不再需要", "不用", "不租", "取消", "作废", "划掉", "先不考虑", "不考虑", "暂不需要", "放弃", "砍掉")):
        return True
    return False


def _is_location_anchor(clause: str, keyword: str) -> bool:
    idx = clause.find(keyword)
    if idx < 0:
        return False
    after = clause[idx + len(keyword) : idx + len(keyword) + 4]
    before = clause[max(0, idx - 5) : idx]
    if any(after.startswith(suf) for suf in _LOCATION_ANCHOR_SUFFIXES):
        return True
    if any(pre in before for pre in ("原有", "现有", "原本", "原来", "隔壁", "比")):
        return True
    return False


_CHANGE_RE = re.compile(
    r"调整为|改为|改成|换成|调至|调到|增至|增到|扩至|扩到|扩大到|扩充为|缩至|缩减为|减至|降到|变为|变成|→|->"
)
_CONDITIONAL_CHANGE_RE = re.compile(r"(?:如果|要是|假如|倘若)[^。！？；;]{0,40}再[^，；]{0,12}(?:改为|换成|改成|升级|调整为)")
_REVISION_LEFT_CUES = (*_NEGATION_CUES, "原本", "原先", "原", "之前", "弃", "旧口径")


def _extract_positive_subclause(clause: str) -> str:
    """Keep the live subject and target, not the superseded quantity or cancelled category."""
    # A contingent future upgrade is not a present replacement of the live request.
    if conditional := _CONDITIONAL_CHANGE_RE.search(clause):
        clause = clause[:conditional.start()].rstrip(" ，,")
    overturn = re.search(r"推翻[^，。；;]{0,24}[，,]\s*", clause)
    if overturn and clause[overturn.end():].strip():
        clause = clause[overturn.end():].strip()
    changes = list(_CHANGE_RE.finditer(clause))
    if not changes:
        return clause
    change = changes[-1]
    left, target = clause[:change.start()], clause[change.end():].strip()
    if not target:
        return clause
    source = re.search(r"[从由](?=[^，。；;]*[，,]?$)", left)
    old_qty = _QUANTITY_HINT_RE.search(left)
    if not source and old_qty and not left[old_qty.end():].strip(" ，,") and re.match(r"(?:需要)?\d", target):
        source = old_qty
    if source:
        subject = left[:source.start()]
        # A target naming a different category replaces (rather than qualifies)
        # the old subject. Only carry the subject across a genuine ellipsis.
        first_target = _SUBCLAUSE_SPLIT_RE.split(target, maxsplit=1)[0]
        if any(cue in subject for cue in _NEGATION_CUES) or any(
            kw in first_target for keywords in _NEED_KEYWORDS.values() for kw in keywords
        ):
            return target
        # Ellipsis: 从90个固定工位调整为110个 / 工位数量从90个调整为110个.
        count = re.match(r"(?:需要)?\d[\d,]*个(?=$|[，,。；;\s])", target)
        if count:
            noun = next((kw for kw in _NEED_KEYWORDS[NeedType.WORKSTATION] if kw in left), None)
            if noun:
                target = target[:count.end()] + noun + target[count.end():]
        return subject + change[0] + target if subject else target
    if any(cue in left for cue in _REVISION_LEFT_CUES):
        return target
    return clause


def _revoked_types(raw: str, active: str) -> Iterable[NeedType]:
    """A replacement can revoke one type while affirming another in the very same turn."""
    old_parts = _SUBCLAUSE_SPLIT_RE.split(raw)
    new_parts = _SUBCLAUSE_SPLIT_RE.split(active)
    replaced = ""
    if raw != active and not _CONDITIONAL_CHANGE_RE.search(raw):
        if change := _CHANGE_RE.search(raw):
            # Do not revoke an unrelated need mentioned before the replaced clause.
            replaced = _SUBCLAUSE_SPLIT_RE.split(raw[:change.start()].rstrip(" ，,"))[-1]
    for need_type, keywords in _NEED_KEYWORDS.items():
        mentioned = [kw for kw in keywords if kw in raw]
        if not mentioned:
            continue
        if not any(kw in replaced for kw in mentioned) and not any(
            _is_negated_around_keyword(part, kw) for part in old_parts for kw in mentioned
        ):
            continue
        if not any(kw in part and not _is_negated_around_keyword(part, kw) for part in new_parts for kw in keywords):
            yield need_type


_NEXT_STEP_COMMA_SPLIT_RE = re.compile(
    r"(?:[，]+|(?<!\d),+|,(?!(?:\d{3})+(?!\d)))\s*"
    r"(?=(?:请(?:我方|贵司|对方|您|我们|帮忙)?|麻烦(?:我方|贵司|对方|您)?|贵司|对方|客户|我方|"
    r"我们(?:这边|明天|后天|下周|本周|回去|会|将|来|先)|我(?:明天|后天|下周|本周|回去|这边|会|将|来|先|把|发|安排|整理|同步)|"
    r"您(?:这边|回去|内部)?|\[PERSON_\d+\]|同时|另外|然后|此外|另需))"
)


def _split_next_step_clauses(clause: str) -> list[str]:
    """Split compound next-step sentences when a new owner/actor begins after a comma."""
    parts = [p.strip(" ，,；;") for p in _NEXT_STEP_COMMA_SPLIT_RE.split(clause) if p.strip(" ，,；;")]
    return parts if parts else [clause]


def _salience_score(text: str, need_type: NeedType) -> float:
    """Score how information-dense and type-relevant a candidate need description is."""
    score = 0.0
    for kw in _NEED_KEYWORDS[need_type]:
        if kw in text:
            score += 2.2
    for mod in _TYPE_SCOPED_MODIFIERS[need_type]:
        if mod in text:
            score += 1.4
    if need_type in (NeedType.PRIVATE_OFFICE, NeedType.WORKSTATION, NeedType.MEETING_ROOM, NeedType.EVENT, NeedType.OTHER):
        if _QUANTITY_HINT_RE.search(text):
            score += 2.0
    if need_type == NeedType.OTHER and "面积" in text and _CHANGE_RE.search(text):
        score += 2.2
    if _TIMELINE_RE.search(text):
        score += 0.8
    if any(wrap in text for wrap in _CLOSING_WRAPUP_CUES):
        score -= 5.0
    if any(
        fluff in text
        for fluff in (
            "这些如果都能", "最容易被忽略", "我们绝对偏好", "非常实用", "刚需是",
            "跟上节奏", "请来了", "怎么配", "说清楚", "痛点想确认", "讲细一点", "两种截然不同",
        )
    ):
        score -= 3.5
    if len(text) < 8:
        score -= 1.5
    return score


def _synthesize_need_description(
    seg_text: str,
    matched_sentence: str,
    need_type: NeedType,
    matched_kw: str,
) -> str:
    """Build a concise, high-salience description from the topic sentence/segment."""
    sentences = [s.strip() for s in _SENTENCE_SPLIT_RE.split(seg_text) if s.strip()]
    target_idx = 0
    for idx, sent in enumerate(sentences):
        if matched_sentence in sent or sent in matched_sentence or _extract_positive_subclause(sent) == matched_sentence:
            target_idx = idx
            break

    candidate_sentences: list[str] = []
    if sentences:
        # A corrected headcount can introduce the actual space request in the
        # next sentence. Carry only the affirmative revision, never the old figure.
        if target_idx and need_type in (NeedType.PRIVATE_OFFICE, NeedType.WORKSTATION):
            previous = sentences[target_idx - 1]
            revised = _extract_positive_subclause(previous)
            if revised != previous and _QUANTITY_HINT_RE.search(revised) and any(
                cue in revised for cue in ("统一按", "改按", "调整为", "最新按", "最终按")
            ):
                candidate_sentences.append(revised)
        candidate_sentences.append(sentences[target_idx])
        if target_idx + 1 < len(sentences):
            cur_clean = _clean_clause_prefix(sentences[target_idx])
            if (
                len(cur_clean) < 36
                or "：" in sentences[target_idx]
                or "——" in sentences[target_idx]
                or any(
                    intro in sentences[target_idx]
                    for intro in ("跟上节奏", "讲细一点", "请来了", "痛点", "第一项", "第二项", "第三项", "第一块", "第二件事")
                )
            ):
                candidate_sentences.append(sentences[target_idx + 1])
    else:
        candidate_sentences = [matched_sentence]

    units: list[tuple[int, str, float]] = []
    pos = 0
    for sent in candidate_sentences:
        sent_pos = _extract_positive_subclause(sent)
        for sub in _SUBCLAUSE_SPLIT_RE.split(sent_pos):
            cleaned = _clean_clause_prefix(sub)
            if len(cleaned) < 4:
                continue
            if any(neg in cleaned for neg in _NEGATION_CUES) and matched_kw in cleaned:
                continue
            if any(old in cleaned for old in _OLD_CONTEXT_PREFIXES):
                continue
            sc = _salience_score(cleaned, need_type)
            if matched_kw in cleaned:
                sc += 2.0
            units.append((pos, cleaned, sc))
            pos += 1

    if not units:
        return _clean_clause_prefix(matched_sentence)

    ranked = sorted(units, key=lambda x: (-x[2], x[0]))
    selected: list[tuple[int, str]] = []
    budget = 60
    for order_idx, text_piece, sc in ranked:
        if selected and sc < 0.0:
            continue
        if selected and sc < 1.2 and budget < 24:
            continue
        add_len = len(text_piece) + (1 if selected else 0)
        if add_len <= budget:
            selected.append((order_idx, text_piece))
            budget -= add_len
        elif not selected:
            selected.append((order_idx, _trim_text(text_piece, 64)))
            break

    selected.sort(key=lambda x: x[0])
    return "，".join(piece for _, piece in selected)


def _infer_need_priority(clause: str) -> Priority:
    if any(cue in clause for cue in _HIGH_PRIORITY_CUES):
        return Priority.HIGH
    if any(cue in clause for cue in _LOW_PRIORITY_CUES):
        return Priority.LOW
    return Priority.MEDIUM


def _extract_entity_local_context(
    text: str,
    match_idx: int,
    all_matches: list[re.Match[str]],
    *,
    tight_comma_split: bool = False,
) -> str:
    """Slice a tight context window for one [PERSON_n]/[ORG_n] that NEVER crosses another sibling placeholder."""
    cur = all_matches[match_idx]
    prev_end = all_matches[match_idx - 1].end() if match_idx > 0 else 0
    next_start = all_matches[match_idx + 1].start() if match_idx + 1 < len(all_matches) else len(text)

    left = max(prev_end, cur.start() - 18)
    right = min(next_start, cur.end() + 36)
    window = text[left:right]

    rel_pos = cur.start() - left
    left_part = window[:rel_pos]
    right_part = window[rel_pos:]
    for sep in ("+", "；", "。", "\n"):
        l_idx = left_part.rfind(sep)
        if l_idx >= 0:
            left_part = left_part[l_idx + 1 :]
        r_idx = right_part.find(sep)
        if r_idx >= 0:
            right_part = right_part[:r_idx]
    if tight_comma_split:
        # F1-05: Trim left_part at comma so a previous sibling entity's trailing category never bleeds left into this entity,
        # while keeping right_part intact for appositives like "[ORG_3]，跟你们同属全国连锁联合办公品牌".
        for sep in ("，", ","):
            l_idx = left_part.rfind(sep)
            if l_idx >= 0:
                left_part = left_part[l_idx + 1 :]
    for intro_boundary in ("旁边", "左手边", "右手边", "另一位", "这位是", "那边是", "另一家", "而", "也看过", "还看过"):
        r_idx = right_part.find(intro_boundary)
        if r_idx > len(cur.group(0)):
            right_part = right_part[:r_idx]
    return (left_part + right_part).strip()


def _infer_dm_role(context: str, title: str | None) -> tuple[DecisionMakerRole, bool]:
    """Infer role and return (role, matched_explicit_cue)."""
    if title:
        if any(t in title for t in ("创始人", "联合创始人", "CEO", "总经理", "总裁", "老板", "执行合伙人", "管理合伙人")):
            return DecisionMakerRole.DECISION_MAKER, True
        if any(t in title for t in ("财务", "法务", "采购", "合规", "风控")):
            return DecisionMakerRole.GATEKEEPER, True
        if any(t in title for t in ("行政主管", "行政经理", "人力行政", "运营经理", "剪辑主管", "制片统筹")):
            return DecisionMakerRole.USER, True
        if any(t in title for t in ("客户总监", "设计总监", "内容总监", "技术总监", "研发总监", "产品总监", "市场总监", "大客户总监", "研发副总裁", "CTO", "COO")):
            return DecisionMakerRole.INFLUENCER, True

    combined = f"{title or ''} {context}"
    for role, cues in _DM_ROLE_CUES:
        if any(cue in combined for cue in cues):
            return role, True
    return DecisionMakerRole.INFLUENCER, False


def _infer_attitude(context: str) -> Attitude:
    for attitude, cues in _ATTITUDE_CUES:
        if any(cue in context for cue in cues):
            return attitude
    return Attitude.UNSTATED


_RECIPIENT_PERSON_RE = re.compile(
    r"(?:发给|同步给|发一份给|交给|递交给|汇报给|抄送给|抄送|给|向|约|陪|带)\s*[^\s，。；;]{0,6}?\[PERSON_\d+\]"
)


def _has_client_person_actor(clause: str) -> bool:
    """Return True if [PERSON_n] appears as an actor rather than solely as a recipient/object."""
    all_refs = list(_PERSON_RE.finditer(clause))
    if not all_refs:
        return False
    recipient_spans = [(m.start(), m.end()) for m in _RECIPIENT_PERSON_RE.finditer(clause)]
    for m in all_refs:
        is_recipient = any(r_start <= m.start() and m.end() <= r_end for r_start, r_end in recipient_spans)
        if not is_recipient:
            return True
    return False


def _infer_owner_side(clause: str, seg: TranscriptSegment, input_format: InputFormat) -> OwnerSide:
    if any(p in clause for p in ("待办-我方", "我方待办", "我方：", "[我方]")):
        return OwnerSide.OUR_SIDE
    if any(p in clause for p in ("待办-对方", "对方待办", "对方：", "客户待办", "[对方]")):
        return OwnerSide.CLIENT_SIDE

    our_explicit = (
        "我方", "我们这边", "我这边", "招商这边", "招商经理", "运营这边", "园区这边", "空间这边",
        "工程部", "物业工程", "帮您", "给您", "为您", "发给您", "我回去整理", "我来安排", "我先整理",
        "我明天", "我后天", "我下周", "我本周", "我把", "我发", "我安排", "我整理", "我约", "我同步",
        "我提供", "我寄", "我起草", "我核实", "我协调", "安排带看", "发方案", "发平面图", "发视频",
        "发合同模板", "准备模板", "安排复看", "约复看", "出方案", "打包发",
    )
    client_explicit = (
        "对方", "贵司", "客户", "他们内部", "回去汇报", "汇报管理层", "内部审批", "内部确认",
        "内部沟通", "内部评审", "内部商议", "给反馈", "给答复", "回复内部", "提供执照", "提供营业执照",
        "提供资料", "提供.*清单", "确认人数", "确认需求", "确认.*日期", "确认.*时间", "回传盖章",
        "反馈意见", "走内部流程", "走法务", "组织法务", "审阅租赁条款", "汇总.*反馈",
    )
    has_our = any(cue in clause for cue in our_explicit)
    if input_format == InputFormat.TRANSCRIPT and seg.speaker_role == SpeakerRole.CLIENT_SIDE:
        our_client_override = ("我方", "贵司招商", "园区这边", "空间这边", "招商这边", "招商经理", "运营这边", "你们发", "您这边发", "麻烦您发")
        has_our = any(cue in clause for cue in our_client_override)
    has_client = any(re.search(cue, clause) if ".*" in cue else (cue in clause) for cue in client_explicit) or _has_client_person_actor(clause)
    if has_our and not has_client:
        return OwnerSide.OUR_SIDE
    if has_client and not has_our:
        return OwnerSide.CLIENT_SIDE
    if input_format == InputFormat.TRANSCRIPT:
        return OwnerSide.OUR_SIDE if seg.speaker_role == SpeakerRole.OUR_SIDE else OwnerSide.CLIENT_SIDE
    if any(cue in clause for cue in ("确认", "反馈", "回复", "汇报", "审批", "评估", "决定", "商议")):
        return OwnerSide.CLIENT_SIDE
    return OwnerSide.OUR_SIDE


def _infer_competitor_category(clause: str, *, entity_ref: str | None = None) -> tuple[CompetitorCategory, bool]:
    """Infer competitor category by nearest cue to entity_ref in local clause (F1-05)."""
    anchor_pos = clause.find(entity_ref) if entity_ref else -1
    best_cat: CompetitorCategory | None = None
    best_dist = 10**9
    best_len = -1
    for cat, cues in _COMPETITOR_CATEGORY_CUES:
        for cue in cues:
            idx = clause.find(cue)
            if idx < 0:
                continue
            if anchor_pos >= 0:
                anchor_end = anchor_pos + len(entity_ref or "")
                dist = (idx - anchor_end) if idx >= anchor_end else (anchor_pos - (idx + len(cue)) + 1)
            else:
                dist = idx
            if dist < best_dist or (dist == best_dist and len(cue) > best_len):
                best_dist = dist
                best_len = len(cue)
                best_cat = cat
    if best_cat is not None:
        return best_cat, True
    return CompetitorCategory.OTHER, False


def _pick_quantity_hint(text: str, need_type: NeedType) -> str | None:
    """Select the best non-monetary quantity hint matching the target need_type."""
    changes = list(_CHANGE_RE.finditer(text))
    target = text[changes[-1].end():] if changes else text
    clean_matches = [m[0].strip() for m in _QUANTITY_HINT_RE.finditer(target) if not scan_text_for_money(m[0])]
    if not clean_matches and changes:
        if need_type == NeedType.WORKSTATION and (count := re.match(r"\s*(?:需要)?(\d[\d,]*个)(?=$|[，,。；;\s])", target)):
            noun = next((kw for kw in _NEED_KEYWORDS[need_type] if kw in text[:changes[-1].start()]), "工位")
            return count[1] + noun
        clean_matches = [m[0].strip() for m in _QUANTITY_HINT_RE.finditer(text) if not scan_text_for_money(m[0])]
    if not clean_matches:
        return None
    if need_type == NeedType.PRIVATE_OFFICE:
        # Prefer area or headcount for private office
        for m in clean_matches:
            if any(u in m for u in ("平方米", "平米", "㎡", "平")):
                return m
        for m in clean_matches:
            if "人" in m:
                return m
    elif need_type == NeedType.WORKSTATION:
        for m in clean_matches:
            if "工位" in m:
                return m
    elif need_type == NeedType.MEETING_ROOM:
        for m in clean_matches:
            if any(u in m for u in ("会议室", "间", "人")):
                return m
    return clean_matches[0]


def _extract_from_chunk(
    segments: list[TranscriptSegment],
    *,
    item: ExtractionInput,
) -> tuple[
    dict[str, Any],
    set[tuple[int, str]],
    dict[str, bool],
    dict[str, bool],
    list[dict[str, Any]],
    dict[str, int],
]:
    """Run local rule-based extraction on one chunk (only sees segments within this chunk).

    Returns (output_dict, intercepted_keys, dm_explicit_role_map, competitor_explicit_cat_map,
             need_states, revoked_need_seqs).
    """
    intercepted_keys: set[tuple[int, str]] = set()
    needs: list[dict[str, Any]] = []
    need_salience: list[float] = []
    need_seq_scores: list[dict[int, float]] = []
    need_qty_revised: list[bool] = []
    need_revision_seq: list[int | None] = []
    need_desc_seqs: list[set[int]] = []
    revoked_need_seqs: dict[str, int] = {}
    decision_makers: dict[str, dict[str, Any]] = {}
    dm_explicit_role: dict[str, bool] = {}
    next_steps: list[dict[str, Any]] = []
    objections: list[dict[str, Any]] = []
    # P1-11: Key competitors by competitor_ref (not (ref, category)) to avoid conflicting duplicates.
    competitors: dict[str, dict[str, Any]] = {}
    competitor_cat_explicit: dict[str, bool] = {}

    sensitive_strong = 0
    sensitive_soft = 0
    clear_strong = 0
    clear_money_in_budget = 0

    def _record_and_sanitize(text: str, seq: int, path: str) -> str:
        sanitized, hits = sanitize_text_for_money(text, field_path=path)
        for h in hits:
            intercepted_keys.add((seq, h.matched_text))
        return sanitized

    for seg in segments:
        sentences = [c.strip() for c in _SENTENCE_SPLIT_RE.split(seg.text) if c.strip()]
        is_hw = item.input_format == InputFormat.HANDWRITTEN_NOTES

        # 1. Budget signal cues (ignore pure financing / revenue figures)
        if is_hw or seg.speaker_role == SpeakerRole.CLIENT_SIDE:
            for sent in sentences:
                is_financing_only = any(fc in sent for fc in _FINANCING_NOISE_CUES) and not any(
                    sc in sent for sc in _SPACE_BUDGET_CONTEXT
                )
                if is_financing_only:
                    continue
                if any(cue in sent for cue in _BUDGET_SENSITIVE_STRONG):
                    sensitive_strong += 1
                if any(cue in sent for cue in _BUDGET_SENSITIVE_SOFT):
                    sensitive_soft += 1
                if any(cue in sent for cue in _BUDGET_CLEAR_STRONG):
                    clear_strong += 1
                if any(sc in sent for sc in _SPACE_BUDGET_CONTEXT) and scan_text_for_money(sent):
                    clear_money_in_budget += 1

        # 2. Needs extraction
        is_hw_non_need = is_hw and any(seg.text.strip().startswith(p) for p in _HW_NON_NEED_PREFIXES)
        is_closing_deliverable_seg = (
            not is_hw
            and seg.speaker_role == SpeakerRole.OUR_SIDE
            and any(c in seg.text for c in ("发平面图", "发方案", "发给您", "打包发", "发一份"))
        )
        can_extract_need = (
            (is_hw and not is_hw_non_need)
            or (not is_hw and seg.speaker_role == SpeakerRole.CLIENT_SIDE)
            or (not is_hw and not is_closing_deliverable_seg and any(cue in seg.text for cue in _OUR_RECAP_CUES))
        )
        if can_extract_need:
            is_wrapup_seg = (not is_hw) and any(w in seg.text for w in _CLOSING_WRAPUP_CUES)
            seg_has_revision = any(rev in seg.text for rev in _REVISION_OVERRIDE_CUES)
            for raw_sent in sentences:
                if _HYPOTHETICAL_WARNING_RE.search(raw_sent):
                    continue
                sent = _extract_positive_subclause(raw_sent)
                is_revision_sent = seg_has_revision or bool(_CHANGE_RE.search(raw_sent) and sent != raw_sent)
                for rev_nt in _revoked_types(raw_sent, sent):
                    revoked_need_seqs[rev_nt.value] = max(revoked_need_seqs.get(rev_nt.value, -1), seg.seq)

                if is_wrapup_seg and not any(c in raw_sent for c in ("补充", "新增", "刚需", "还需要", "另外需要")):
                    continue
                if any(old in raw_sent for old in _OLD_CONTEXT_PREFIXES) and not _CHANGE_RE.search(raw_sent) and not any(
                    pos_c in raw_sent for pos_c in ("需要", "计划", "想", "打算", "改为", "换成", "必须", "急需")
                ):
                    continue
                has_demand_intent = (
                    is_hw
                    or any(cue in sent for cue in _DEMAND_CUES)
                    or bool(_QUANTITY_HINT_RE.search(sent))
                    or (is_revision_sent and sent != raw_sent)
                )
                if not has_demand_intent:
                    continue

                matched_types: list[tuple[NeedType, str]] = []
                for need_type, keywords in _NEED_KEYWORDS.items():
                    matched_kw = next((kw for kw in keywords if kw in sent), None)
                    if not matched_kw and need_type == NeedType.PRIVATE_OFFICE:
                        m_po = _PRIVATE_OFFICE_FLEX_RE.search(sent)
                        matched_kw = m_po.group(0) if m_po else None
                    if not matched_kw and need_type == NeedType.RESOURCE_MATCHING:
                        m_rm = _RESOURCE_MATCH_FLEX_RE.search(sent)
                        matched_kw = m_rm.group(0) if m_rm else None
                    if not matched_kw:
                        continue
                    if _is_negated_around_keyword(sent, matched_kw):
                        continue
                    if _is_location_anchor(sent, matched_kw):
                        continue
                    matched_types.append((need_type, matched_kw))

                # An area-only revision does not imply a particular kind of room.
                if not matched_types and is_revision_sent and "面积" in sent and _QUANTITY_HINT_RE.search(sent):
                    matched_types.append((NeedType.OTHER, "面积"))
                if not matched_types:
                    continue

                present_types = {nt for nt, _ in matched_types}
                if NeedType.PRIVATE_OFFICE in present_types and NeedType.WORKSTATION in present_types:
                    has_explicit_ws = any(cue in sent for cue in _EXPLICIT_WORKSTATION_CUES)
                    has_additive_ws = any(c in sent for c in ("配", "另加", "外加", "再加上", "以及", "和", "除了")) and has_explicit_ws
                    if not has_additive_ws:
                        matched_types = [(nt, kw) for nt, kw in matched_types if nt != NeedType.WORKSTATION]

                if NeedType.MEMBERSHIP in present_types and NeedType.OTHER in present_types:
                    other_kw = next((kw for nt, kw in matched_types if nt == NeedType.OTHER), "")
                    if other_kw in ("独立宽带", "专线网络", "24小时门禁", "门禁", "夜班门禁"):
                        matched_types = [(nt, kw) for nt, kw in matched_types if nt != NeedType.OTHER]

                if NeedType.EVENT in present_types and NeedType.MEETING_ROOM in present_types:
                    if not any(kw in sent for kw in ("会议室", "洽谈室", "电话亭", "静音舱", "提案室")):
                        matched_types = [(nt, kw) for nt, kw in matched_types if nt != NeedType.MEETING_ROOM]

                if NeedType.OTHER in {nt for nt, _ in matched_types}:
                    other_kw = next((kw for nt, kw in matched_types if nt == NeedType.OTHER), "")
                    specialized_other = (
                        "弱电机房", "独立机房", "双因子门禁", "夜班门禁", "24h夜班门禁", "剪辑审片室", "剪辑室",
                        "审片室", "母婴室", "直播室", "样品间", "样品储物", "模型展示", "暂存间", "独立新风空调",
                        "24小时空调", "延时空调", "夜间空调", "隔音改造", "门缝隔音", "静音密封条", "独立排风",
                        "三相电", "宠物友好", "充电桩", "专线网络", "千兆专线", "双线千兆", "独立VLAN", "门禁考勤",
                        "独立宽带", "LOGO墙",
                    )
                    is_strong_other = other_kw == "面积" or (other_kw in specialized_other) or any(
                        c in sent for c in ("必须", "刚需", "强刚需", "改造", "加装", "划出", "隔出", "配置", "配套", "保障", "单独", "专用")
                    )
                    is_co_mentioned_with_core = len(matched_types) > 1 and other_kw in ("车位", "停车位", "机房", "机柜", "货梯", "承重")
                    if (not is_strong_other) or is_co_mentioned_with_core:
                        matched_types = [(nt, kw) for nt, kw in matched_types if nt != NeedType.OTHER]

                for need_type, matched_kw in matched_types:
                    raw_desc = _synthesize_need_description(seg.text, sent, need_type, matched_kw)
                    safe_desc = _trim_text(
                        _record_and_sanitize(raw_desc, seg.seq, f"needs.{need_type.value}"),
                        80,
                    )
                    if len(safe_desc) < 4:
                        continue
                    sal = _salience_score(safe_desc, need_type)
                    min_sal = 3.2 if need_type == NeedType.OTHER and not is_hw else 1.5
                    if sal < min_sal and not is_hw:
                        continue
                    qty_hint = _pick_quantity_hint(raw_desc, need_type) or _pick_quantity_hint(sent, need_type)
                    tl_m = _TIMELINE_RE.search(raw_desc) or _TIMELINE_RE.search(sent)
                    timeline = tl_m.group(0).strip() if tl_m else None
                    priority = _infer_need_priority(sent)

                    merged = False
                    for ex_idx, existing in enumerate(needs):
                        if existing["need_type"] != need_type.value:
                            continue
                        sim = _simple_dice(existing["description"], safe_desc)
                        near_seq = abs(seg.seq - existing["evidence_seqs"][-1]) <= 2
                        should_merge = (
                            need_type != NeedType.OTHER
                            or sim >= 0.25
                            or near_seq
                            or seg.seq in existing["evidence_seqs"]
                            or (sal < 4.8 and need_salience[ex_idx] < 4.8)
                        )
                        if should_merge:
                            prev_sal = need_salience[ex_idx]
                            seq_scores = need_seq_scores[ex_idx]
                            seq_scores[seg.seq] = max(seq_scores.get(seg.seq, -99.0), sal)
                            if is_revision_sent or sal > prev_sal + 0.8:
                                existing["description"] = safe_desc
                                need_salience[ex_idx] = max(prev_sal, sal)
                                need_desc_seqs[ex_idx] = {seg.seq}
                            elif len(existing["description"]) < 36 and sal >= 3.2 and sim < 0.35:
                                combined_desc = _trim_text(f"{existing['description']}，{safe_desc}", 72)
                                if len(combined_desc) > len(existing["description"]):
                                    existing["description"] = combined_desc
                                    need_salience[ex_idx] = max(prev_sal, sal)
                                    need_desc_seqs[ex_idx].add(seg.seq)
                            # F1-04 / P1-2: Override old quantity_hint when a revision/re-confirmation turn gives a new scale!
                            if qty_hint and (
                                not existing["quantity_hint"]
                                or is_revision_sent
                                or (not need_qty_revised[ex_idx] and sal > prev_sal + 0.8)
                            ):
                                existing["quantity_hint"] = qty_hint
                                if is_revision_sent:
                                    need_qty_revised[ex_idx] = True
                                    need_revision_seq[ex_idx] = seg.seq
                            elif is_revision_sent:
                                need_qty_revised[ex_idx] = True
                                need_revision_seq[ex_idx] = seg.seq
                            if timeline and (not existing["timeline"] or is_revision_sent):
                                existing["timeline"] = timeline
                            if _PRIORITY_RANK[priority] > _PRIORITY_RANK[Priority(existing["priority"])]:
                                existing["priority"] = priority.value
                            merged = True
                            break
                    if not merged:
                        needs.append(
                            {
                                "need_type": need_type.value,
                                "description": safe_desc,
                                "quantity_hint": qty_hint,
                                "timeline": timeline,
                                "priority": priority.value,
                                "evidence_seqs": [seg.seq],
                            }
                        )
                        need_salience.append(sal)
                        need_seq_scores.append({seg.seq: sal})
                        need_qty_revised.append(is_revision_sent)
                        need_revision_seq.append(seg.seq if is_revision_sent else None)
                        need_desc_seqs.append({seg.seq})

        # 3. Decision makers extraction (person-bounded local context to prevent cross-person role bleed)
        person_matches = list(_PERSON_RE.finditer(seg.text))
        for m_idx, pm in enumerate(person_matches):
            pref = pm.group(0)
            local_ctx = _extract_entity_local_context(seg.text, m_idx, person_matches)
            title_m = _TITLE_RE.search(local_ctx)
            title = title_m.group(0) if title_m else None
            role, has_explicit = _infer_dm_role(local_ctx, title)
            if not has_explicit and len(person_matches) == 1 and (pref not in decision_makers or not dm_explicit_role.get(pref)):
                role_full, has_explicit_full = _infer_dm_role(seg.text, title)
                if has_explicit_full:
                    role, has_explicit = role_full, True
            attitude = _infer_attitude(local_ctx)
            if attitude == Attitude.UNSTATED and len(person_matches) == 1:
                attitude = _infer_attitude(seg.text)

            if pref not in decision_makers:
                decision_makers[pref] = {
                    "person_ref": pref,
                    "title": title,
                    "role": role.value,
                    "attitude": attitude.value,
                    "evidence_seqs": [seg.seq],
                }
                dm_explicit_role[pref] = has_explicit
            else:
                dm = decision_makers[pref]
                if seg.seq not in dm["evidence_seqs"]:
                    dm["evidence_seqs"].append(seg.seq)
                if not dm["title"] and title:
                    dm["title"] = title
                if has_explicit:
                    if not dm_explicit_role[pref]:
                        dm["role"] = role.value
                        dm_explicit_role[pref] = True
                if dm["attitude"] == Attitude.UNSTATED.value and attitude != Attitude.UNSTATED:
                    dm["attitude"] = attitude.value

        # 4. Next steps extraction (safe placeholder-preserving cleaning; P1-11, F1-05, F2-04)
        is_hw_step_line = is_hw and any(
            seg.text.strip().startswith(p)
            for p in ("待办", "签前待办", "后续待办", "双方待办", "下一步", "我方待办", "对方待办", "后续", "Follow-up", "follow-up", "TODO", "Todo", "Action")
        )
        for raw_step_sent in sentences:
            if _is_past_done_clause(raw_step_sent):
                continue
            has_action_colon = "：" in raw_step_sent and any(
                hdr in raw_step_sent.split("：", 1)[0]
                for hdr in ("第一", "第二", "第三", "第四", "第五", "待办", "认领", "承接", "行动", "下一步", "我方", "对方")
            )
            step_clauses = [raw_step_sent] if has_action_colon else _split_next_step_clauses(raw_step_sent)
            for clause in step_clauses:
                if _is_past_done_clause(clause):
                    continue
                if not any(cue in clause for cue in _NEXT_STEP_CUES):
                    continue
                if "？" in clause and not any(c in clause for c in ("安排", "确认", "发", "提供", "约", "同步")):
                    continue
                has_future_anchor = bool(_FUTURE_ACTION_ANCHOR_RE.search(clause))
                has_strong_verb = any(v in clause for v in _STRONG_NEXT_STEP_VERBS)
                if not (
                    is_hw_step_line
                    or has_action_colon
                    or (
                        has_future_anchor
                        and (has_strong_verb or any(c in clause for c in ("确认", "汇报", "审阅", "汇总", "核实", "提供", "安排", "组织")))
                    )
                ):
                    continue
                action_src = clause.split("：", 1)[1].strip() if has_action_colon else clause
                action_src = _STEP_DEADLINE_LEADIN_RE.sub("", _clean_clause_prefix(action_src)).strip()
                if len(action_src) < 6:
                    action_src = _clean_clause_prefix(clause)
                safe_action = _trim_text(
                    _record_and_sanitize(action_src, seg.seq, "next_steps.action"),
                    50,
                )
                if len(safe_action) < 4:
                    continue
                owner_side = _infer_owner_side(clause, seg, item.input_format)
                due_m = _DUE_HINT_RE.search(clause)
                suggested_due = due_m.group(0).strip() if due_m else None

                # F1-05: Tighten dedup threshold to >= 0.72 so distinct same-seq actions survive
                merged = False
                for existing in next_steps:
                    if existing["owner_side"] == owner_side.value and _should_merge_business_items(existing["action"], safe_action):
                        if seg.seq not in existing["evidence_seqs"]:
                            existing["evidence_seqs"].append(seg.seq)
                        if not existing["suggested_due"] and suggested_due:
                            existing["suggested_due"] = suggested_due
                        merged = True
                        break
                if not merged:
                    next_steps.append(
                        {
                            "action": safe_action,
                            "owner_side": owner_side.value,
                            "suggested_due": suggested_due,
                            "evidence_seqs": [seg.seq],
                        }
                    )

        # 5. Objections extraction (F1-05: tighten dedup threshold to >= 0.72)
        if is_hw or seg.speaker_role == SpeakerRole.CLIENT_SIDE:
            for sent in sentences:
                if not any(cue in sent for cue in _OBJECTION_CUES):
                    continue
                cleaned_obj = _clean_clause_prefix(sent)
                safe_obj = _trim_text(
                    _record_and_sanitize(cleaned_obj, seg.seq, "objections.description"),
                    80,
                )
                if len(safe_obj) < 4:
                    continue
                merged = False
                for existing in objections:
                    if _should_merge_business_items(existing["description"], safe_obj):
                        if seg.seq not in existing["evidence_seqs"]:
                            existing["evidence_seqs"].append(seg.seq)
                        merged = True
                        break
                if not merged:
                    objections.append({"description": safe_obj, "evidence_seqs": [seg.seq]})

        # 6. Competitors mentioned extraction (F1-05 / P1-11: comma-tight local clause + nearest category cue)
        org_matches = [m for m in _ORG_RE.finditer(seg.text) if m.group(0) != item.visit_context.org_ref]
        if org_matches:
            for o_idx, om in enumerate(org_matches):
                cref = om.group(0)
                local_org_ctx = _extract_entity_local_context(
                    seg.text, o_idx, org_matches, tight_comma_split=True
                )
                cat, is_explicit_cat = _infer_competitor_category(local_org_ctx, entity_ref=cref)
                if not is_explicit_cat and len(org_matches) == 1:
                    cat_full, is_explicit_full = _infer_competitor_category(seg.text, entity_ref=cref)
                    if is_explicit_full:
                        cat, is_explicit_cat = cat_full, True
                if cref not in competitors:
                    competitors[cref] = {
                        "competitor_ref": cref,
                        "category": cat.value,
                        "evidence_seqs": [seg.seq],
                    }
                    competitor_cat_explicit[cref] = is_explicit_cat
                else:
                    if seg.seq not in competitors[cref]["evidence_seqs"]:
                        competitors[cref]["evidence_seqs"].append(seg.seq)
                    if is_explicit_cat and not competitor_cat_explicit[cref]:
                        competitors[cref]["category"] = cat.value
                        competitor_cat_explicit[cref] = True
        elif any(cue in seg.text for cue in _COMPETITOR_GENERIC_CUES):
            cat, is_explicit_cat = _infer_competitor_category(seg.text)
            cref = "未具名竞品"
            if cref not in competitors:
                competitors[cref] = {
                    "competitor_ref": cref,
                    "category": cat.value,
                    "evidence_seqs": [seg.seq],
                }
                competitor_cat_explicit[cref] = is_explicit_cat
            else:
                if seg.seq not in competitors[cref]["evidence_seqs"]:
                    competitors[cref]["evidence_seqs"].append(seg.seq)
                if is_explicit_cat and not competitor_cat_explicit[cref]:
                    competitors[cref]["category"] = cat.value
                    competitor_cat_explicit[cref] = True

    # F1-04: Drop needs explicitly revoked by a later (or same) cancellation turn within this chunk
    active_indices: list[int] = []
    for ex_idx, need in enumerate(needs):
        rev_seq = revoked_need_seqs.get(need["need_type"])
        max_ev_seq = max(need_seq_scores[ex_idx].keys()) if need_seq_scores[ex_idx] else max(need["evidence_seqs"])
        if rev_seq is not None and rev_seq >= max_ev_seq:
            continue
        active_indices.append(ex_idx)

    # Prune noisy secondary evidence_seqs per active need while retaining peak-salience turns
    # and re-grounding quantity_hint/timeline strictly to retained evidence_seqs.
    seg_text_by_seq = {seg.seq: seg.text for seg in segments}
    final_needs: list[dict[str, Any]] = []
    need_states: list[dict[str, Any]] = []
    for ex_idx in active_indices:
        need = needs[ex_idx]
        seq_scores = need_seq_scores[ex_idx]
        if len(seq_scores) > 1:
            peak = max(seq_scores.values())
            kept = [
                sq
                for sq, sc in sorted(seq_scores.items(), key=lambda x: (-x[1], x[0]))
                if sc >= peak * 0.85 and sc >= 2.5
            ][:2]
            need["evidence_seqs"] = sorted(kept) if kept else [max(seq_scores, key=lambda sq: seq_scores[sq])]

        kept_text = "\n".join(seg_text_by_seq[sq] for sq in need["evidence_seqs"] if sq in seg_text_by_seq)
        nt_enum = NeedType(need["need_type"])
        desc_qty = _pick_quantity_hint(need["description"], nt_enum)
        if desc_qty:
            need["quantity_hint"] = desc_qty
        elif need["quantity_hint"] and need["quantity_hint"] not in kept_text:
            need["quantity_hint"] = _pick_quantity_hint(kept_text, nt_enum)

        desc_tl_m = _TIMELINE_RE.search(need["description"])
        if desc_tl_m:
            need["timeline"] = desc_tl_m.group(0).strip()
        elif need["timeline"] and need["timeline"] not in kept_text:
            kept_tl_m = _TIMELINE_RE.search(kept_text)
            need["timeline"] = kept_tl_m.group(0).strip() if kept_tl_m else None

        final_needs.append(need)
        need_states.append(
            {
                "is_revised": need_qty_revised[ex_idx],
                "revision_seq": need_revision_seq[ex_idx],
                "max_seq": max(seq_scores.keys()) if seq_scores else max(need["evidence_seqs"]),
            }
        )
    needs = final_needs

    # Budget signal resolution
    clear_total = clear_strong * 2 + clear_money_in_budget
    sensitive_total = sensitive_strong * 2 + (1 if sensitive_soft >= 2 else 0)
    if clear_total > 0 and clear_total >= sensitive_total:
        budget_signal = BudgetSignal.CLEAR.value
    elif sensitive_strong > 0 or sensitive_soft > 0:
        budget_signal = BudgetSignal.SENSITIVE.value
    else:
        budget_signal = BudgetSignal.UNMENTIONED.value

    summary = _build_summary(
        visit_type=item.visit_type.value,
        org_ref=item.visit_context.org_ref,
        needs=needs,
        decision_makers=list(decision_makers.values()),
        next_steps=next_steps,
        objections=objections,
        budget_signal=budget_signal,
    )

    return (
        {
            "summary": summary,
            "needs": needs,
            "decision_makers": list(decision_makers.values()),
            "next_steps": next_steps,
            "objections": objections,
            "competitors_mentioned": list(competitors.values()),
            "budget_signal": budget_signal,
        },
        intercepted_keys,
        dm_explicit_role,
        competitor_cat_explicit,
        need_states,
        revoked_need_seqs,
    )


def _build_summary(
    *,
    visit_type: str,
    org_ref: str,
    needs: list[dict[str, Any]],
    decision_makers: list[dict[str, Any]],
    next_steps: list[dict[str, Any]],
    objections: list[dict[str, Any]],
    budget_signal: str,
) -> str:
    need_types = list(dict.fromkeys(n["need_type"] for n in needs))
    dm_refs = [d["person_ref"] for d in decision_makers[:4]]
    parts = [f"本次与{org_ref}开展{visit_type}沟通。"]
    if need_types:
        parts.append(f"核心诉求覆盖{len(needs)}项（{', '.join(need_types[:5])}）。")
    else:
        parts.append("暂未提取到明确空间或服务需求。")
    if dm_refs:
        parts.append(f"涉及关键联系人{'、'.join(dm_refs)}。")
    if objections:
        parts.append(f"客户提出{len(objections)}项主要顾虑。")
    parts.append(f"预算信号为「{budget_signal}」，明确后续跟进动作{len(next_steps)}项。")
    summary = "".join(parts)
    safe_summary, _ = sanitize_text_for_money(summary, field_path="summary")
    return _trim_text(safe_summary, 300) or f"本次与{org_ref}开展{visit_type}拜访沟通。"


def _merge_chunk_outputs(
    chunk_outputs: list[dict[str, Any]],
    *,
    item: ExtractionInput,
    chunk_dm_explicit: list[dict[str, bool]] | None = None,
    chunk_comp_explicit: list[dict[str, bool]] | None = None,
    chunk_need_states: list[list[dict[str, Any]]] | None = None,
    chunk_revoked_needs: list[dict[str, int]] | None = None,
) -> dict[str, Any]:
    """Merge per-chunk VisitMinutesExtraction dicts with revision/revocation state and >=0.72 dedup (F1-04/F1-05)."""
    if len(chunk_outputs) == 1:
        return chunk_outputs[0]

    dm_exp_list = chunk_dm_explicit or [{} for _ in chunk_outputs]
    comp_exp_list = chunk_comp_explicit or [{} for _ in chunk_outputs]
    need_states_list = chunk_need_states or [
        [
            {"is_revised": any(rev in n["description"] for rev in _REVISION_OVERRIDE_CUES), "revision_seq": None, "max_seq": max(n["evidence_seqs"])}
            for n in out["needs"]
        ]
        for out in chunk_outputs
    ]
    global_revoked: dict[str, int] = {}
    for rev_map in chunk_revoked_needs or []:
        for nt_key, seq_val in rev_map.items():
            global_revoked[nt_key] = max(global_revoked.get(nt_key, -1), seq_val)

    merged_needs: list[dict[str, Any]] = []
    merged_need_states: list[dict[str, Any]] = []
    for out, states in zip(chunk_outputs, need_states_list):
        for need, st in zip(out["needs"], states):
            matched = False
            for idx, ex in enumerate(merged_needs):
                if ex["need_type"] != need["need_type"]:
                    continue
                overlap_seq = bool(set(ex["evidence_seqs"]) & set(need["evidence_seqs"]))
                sim = _simple_dice(ex["description"], need["description"])
                if ex["need_type"] != NeedType.OTHER.value or sim >= 0.35 or (overlap_seq and sim >= 0.20):
                    ex_st = merged_need_states[idx]
                    ex["evidence_seqs"] = sorted(set(ex["evidence_seqs"]) | set(need["evidence_seqs"]))
                    new_rev = bool(st.get("is_revised"))
                    new_rev_seq = st.get("revision_seq") or st.get("max_seq", max(need["evidence_seqs"]))
                    old_rev_seq = ex_st.get("revision_seq") or ex_st.get("max_seq", max(ex["evidence_seqs"]))
                    # F1-04: Explicit later-turn revision strictly overrides earlier estimate across chunks!
                    if new_rev and (not ex_st.get("is_revised") or new_rev_seq >= old_rev_seq):
                        ex["description"] = need["description"]
                        if need["quantity_hint"]:
                            ex["quantity_hint"] = need["quantity_hint"]
                        if need["timeline"]:
                            ex["timeline"] = need["timeline"]
                        ex_st["is_revised"] = True
                        ex_st["revision_seq"] = new_rev_seq
                    else:
                        if not ex_st.get("is_revised") and _salience_score(
                            need["description"], NeedType(need["need_type"])
                        ) > _salience_score(ex["description"], NeedType(ex["need_type"])) + 0.5:
                            ex["description"] = need["description"]
                        if need["quantity_hint"] and not ex["quantity_hint"]:
                            ex["quantity_hint"] = need["quantity_hint"]
                        if need["timeline"] and not ex["timeline"]:
                            ex["timeline"] = need["timeline"]
                    ex_st["max_seq"] = max(ex_st.get("max_seq", 0), st.get("max_seq", max(need["evidence_seqs"])))
                    if _PRIORITY_RANK[Priority(need["priority"])] > _PRIORITY_RANK[Priority(ex["priority"])]:
                        ex["priority"] = need["priority"]
                    matched = True
                    break
            if not matched:
                merged_needs.append({**need, "evidence_seqs": sorted(set(need["evidence_seqs"]))})
                merged_need_states.append(dict(st))

    # F1-04: Apply cross-chunk pure revocations (drop needs revoked at >= their latest positive seq)
    filtered_needs: list[dict[str, Any]] = []
    for ex, ex_st in zip(merged_needs, merged_need_states):
        rev_seq = global_revoked.get(ex["need_type"])
        latest_pos_seq = max(ex_st.get("max_seq", 0), max(ex["evidence_seqs"]))
        if rev_seq is not None and rev_seq >= latest_pos_seq:
            continue
        filtered_needs.append(ex)
    merged_needs = filtered_needs

    # P1-3: Explicit role protection -- never let fallback 'influencer' overwrite an explicit role (e.g. 'user')
    merged_dms: dict[str, dict[str, Any]] = {}
    merged_dm_explicit: dict[str, bool] = {}
    for out, exp_map in zip(chunk_outputs, dm_exp_list):
        for dm in out["decision_makers"]:
            pref = dm["person_ref"]
            is_exp = bool(exp_map.get(pref, False))
            if pref not in merged_dms:
                merged_dms[pref] = {**dm, "evidence_seqs": sorted(set(dm["evidence_seqs"]))}
                merged_dm_explicit[pref] = is_exp
            else:
                ex = merged_dms[pref]
                ex["evidence_seqs"] = sorted(set(ex["evidence_seqs"]) | set(dm["evidence_seqs"]))
                if not ex["title"] and dm["title"]:
                    ex["title"] = dm["title"]
                prev_exp = merged_dm_explicit[pref]
                if is_exp and not prev_exp:
                    ex["role"] = dm["role"]
                    merged_dm_explicit[pref] = True
                elif is_exp and prev_exp:
                    if _ROLE_PRIORITY[DecisionMakerRole(dm["role"])] > _ROLE_PRIORITY[DecisionMakerRole(ex["role"])]:
                        ex["role"] = dm["role"]
                # If is_exp is False and prev_exp is True: keep existing explicit role intact!
                if ex["attitude"] == Attitude.UNSTATED.value and dm["attitude"] != Attitude.UNSTATED.value:
                    ex["attitude"] = dm["attitude"]

    # F1-05: Tighten cross-chunk action dedup to >= 0.72 so distinct similar actions survive
    merged_steps: list[dict[str, Any]] = []
    for out in chunk_outputs:
        for step in out["next_steps"]:
            matched = False
            for ex in merged_steps:
                if ex["owner_side"] != step["owner_side"]:
                    continue
                if _should_merge_business_items(ex["action"], step["action"]):
                    ex["evidence_seqs"] = sorted(set(ex["evidence_seqs"]) | set(step["evidence_seqs"]))
                    if not ex["suggested_due"] and step["suggested_due"]:
                        ex["suggested_due"] = step["suggested_due"]
                    matched = True
                    break
            if not matched:
                merged_steps.append({**step, "evidence_seqs": sorted(set(step["evidence_seqs"]))})

    # F1-05: Tighten cross-chunk objection dedup to >= 0.72 so distinct similar objections survive
    merged_objections: list[dict[str, Any]] = []
    for out in chunk_outputs:
        for obj in out["objections"]:
            matched = False
            for ex in merged_objections:
                if _should_merge_business_items(ex["description"], obj["description"]):
                    ex["evidence_seqs"] = sorted(set(ex["evidence_seqs"]) | set(obj["evidence_seqs"]))
                    matched = True
                    break
            if not matched:
                merged_objections.append({**obj, "evidence_seqs": sorted(set(obj["evidence_seqs"]))})

    # P1-11: Deduplicate competitors by competitor_ref preferring explicit non-'其他' category
    merged_competitors: dict[str, dict[str, Any]] = {}
    merged_comp_exp: dict[str, bool] = {}
    for out, c_exp_map in zip(chunk_outputs, comp_exp_list):
        for comp in out["competitors_mentioned"]:
            cref = comp["competitor_ref"]
            is_exp = bool(c_exp_map.get(cref, comp["category"] != CompetitorCategory.OTHER.value))
            if cref not in merged_competitors:
                merged_competitors[cref] = {**comp, "evidence_seqs": sorted(set(comp["evidence_seqs"]))}
                merged_comp_exp[cref] = is_exp
            else:
                merged_competitors[cref]["evidence_seqs"] = sorted(
                    set(merged_competitors[cref]["evidence_seqs"]) | set(comp["evidence_seqs"])
                )
                if is_exp and not merged_comp_exp[cref]:
                    merged_competitors[cref]["category"] = comp["category"]
                    merged_comp_exp[cref] = True

    signals = [out["budget_signal"] for out in chunk_outputs]
    clear_cnt = signals.count(BudgetSignal.CLEAR.value)
    sens_cnt = signals.count(BudgetSignal.SENSITIVE.value)
    if clear_cnt > 0 and clear_cnt >= sens_cnt:
        budget_signal = BudgetSignal.CLEAR.value
    elif sens_cnt > 0:
        budget_signal = BudgetSignal.SENSITIVE.value
    else:
        budget_signal = BudgetSignal.UNMENTIONED.value

    summary = _build_summary(
        visit_type=item.visit_type.value,
        org_ref=item.visit_context.org_ref,
        needs=merged_needs,
        decision_makers=list(merged_dms.values()),
        next_steps=merged_steps,
        objections=merged_objections,
        budget_signal=budget_signal,
    )

    return {
        "summary": summary,
        "needs": merged_needs,
        "decision_makers": list(merged_dms.values()),
        "next_steps": merged_steps,
        "objections": merged_objections,
        "competitors_mentioned": list(merged_competitors.values()),
        "budget_signal": budget_signal,
    }


# A one-character substitution can change the deliverable, not merely the wording.
# Match complete locations even when only one side specifies a location or phase.
_LOCATION_PHASE_ENTITY_RE = re.compile(
    r"[东西南北左右上下中](?:侧|面|翼|边|端|部|区|座|栋|楼|门|入口|出口|口|塔|馆|厅|苑|院)"
    r"|[一二三四五六七八九十甲乙丙丁]+(?:号|楼|层|馆|厅|塔|标段)"
)
_CONTRAST_FAMILIES = tuple(map(frozenset, (
    "东西南北", "左右中", "上下中", "前后", "内外", "新旧", "主副", "正反", "首尾", "初终", "原现", "早晚",
    "甲乙丙丁", "一二三四五六七八九十",
)))


def _business_item_text(text: str) -> str:
    """Ignore punctuation and equivalent degree adverbs, but retain decimal points."""
    compact = re.sub(r"[\s，。！？；：、!?;:（）()]+|[,.](?!\d)", "", text.lower())
    return re.sub(r"太(?=[长短久窄宽远近高低贵慢吵小大])", "过", compact)


def _business_item_entities(text: str) -> tuple[list[str], list[str]]:
    return _ITEM_ENTITY_RE.findall(text), _LOCATION_PHASE_ENTITY_RE.findall(text)


def _has_contrasting_business_diff(x: str, y: str) -> bool:
    """Compare only the differing cores; shared words cannot supply a contrast."""
    left, right = set(x), set(y)
    only_left, only_right = left - right, right - left
    return any(family & only_left and family & only_right for family in _CONTRAST_FAMILIES)


def _prepare_budget_drafts(
    segments: list[TranscriptSegment], intercepted: set[tuple[int, str]],
) -> list[TranscriptSegment]:
    """A quote-only turn is a budget draft, not a spatial need.

    Reduce it to a non-numeric cue after chunking. Mixed turns still go through
    the individual need/action/objection sanitizers with their context intact.
    """
    prepared: list[TranscriptSegment] = []
    for seg in segments:
        draft = seg.text.strip().rstrip("。！？；;").strip()
        if draft and not _SENTENCE_SPLIT_RE.search(draft):
            # A standalone fee quote need not imply a declared customer budget.
            cue = "预算明确" if any(w in draft for w in _SPACE_BUDGET_CONTEXT) else "费用口径待正式报价确认"
            safe, hits = sanitize_text_for_money(draft, replacement=cue, field_path="budget_signal")
            if len(hits) == 1 and hits[0].rule_name == "unqualified_money_quote" and hits[0].matched_text == draft:
                intercepted.add((seg.seq, draft))
                seg = seg.model_copy(update={"text": safe})
        prepared.append(seg)
    return prepared


class BaselineExtractor:
    """Pure-local, deterministic, zero-external-dependency rule baseline extractor."""

    name = "baseline"

    def extract(
        self,
        item: ExtractionInput,
        *,
        mode: Literal["chunked", "unchunked"],
        config: ExtractorConfig,
    ) -> ExtractionAttempt:
        if mode == "unchunked":
            kept_segments, dropped = truncate_segments_unchunked(
                item.segments,
                input_format=item.input_format,
                max_chars=config.unchunked_max_chars,
            )
            intercepted: set[tuple[int, str]] = set()
            prepared = _prepare_budget_drafts(kept_segments, intercepted)
            output, field_hits, _, _, _, _ = _extract_from_chunk(prepared, item=item)
            intercepted.update(field_hits)
            return ExtractionAttempt(
                sample_id=item.sample_id,
                mode=mode,
                raw_output=output,
                raw_draft_interceptions=len(intercepted),
                draft_interception_details=[f"seq={s}:{txt}" for s, txt in sorted(intercepted)],
                chunks_processed=1,
                truncated_segment_count=dropped,
            )

        chunks = chunk_segments(
            item.segments,
            input_format=item.input_format,
            chunk_chars=config.chunk_chars,
            overlap_segments=config.chunk_overlap_segments,
        )
        chunk_outputs: list[dict[str, Any]] = []
        chunk_dm_exps: list[dict[str, bool]] = []
        chunk_comp_exps: list[dict[str, bool]] = []
        chunk_need_states: list[list[dict[str, Any]]] = []
        chunk_revoked: list[dict[str, int]] = []
        all_intercepted: set[tuple[int, str]] = set()
        for chunk in chunks:
            prepared = _prepare_budget_drafts(chunk, all_intercepted)
            out, intercepted, dm_exp, comp_exp, n_states, rev_map = _extract_from_chunk(prepared, item=item)
            chunk_outputs.append(out)
            chunk_dm_exps.append(dm_exp)
            chunk_comp_exps.append(comp_exp)
            chunk_need_states.append(n_states)
            chunk_revoked.append(rev_map)
            all_intercepted.update(intercepted)

        merged = _merge_chunk_outputs(
            chunk_outputs,
            item=item,
            chunk_dm_explicit=chunk_dm_exps,
            chunk_comp_explicit=chunk_comp_exps,
            chunk_need_states=chunk_need_states,
            chunk_revoked_needs=chunk_revoked,
        )
        return ExtractionAttempt(
            sample_id=item.sample_id,
            mode=mode,
            raw_output=merged,
            raw_draft_interceptions=len(all_intercepted),
            draft_interception_details=[f"seq={s}:{txt}" for s, txt in sorted(all_intercepted)],
            chunks_processed=len(chunks),
            truncated_segment_count=0,
        )


# ---------------------------------------------------------------------------
# File prediction adapter (P1-9: strict mode/duplicate/negative-count validation)
# ---------------------------------------------------------------------------


class FilePredictionExtractor:
    """Loads predictions from a local JSONL file with strict order-independent integrity checks (F1-10)."""

    name = "file"

    def __init__(self, predictions_path: Path) -> None:
        self.predictions_path = predictions_path
        self._records_by_mode: dict[tuple[str, str], PredictionFileRecord] = {}
        self._records_default: dict[str, PredictionFileRecord] = {}
        self.provided_modes: set[str] = set()
        self._load(predictions_path)

    @property
    def has_dual_path_modes(self) -> bool:
        """True only when predictions supply both 'chunked' and 'unchunked' records (prefer has_complete_dual_path)."""
        return {"chunked", "unchunked"}.issubset(self.provided_modes)

    def has_complete_dual_path(self, sample_ids: Iterable[str]) -> bool:
        """F1-10: True ONLY when every evaluated sample_id has independent 'chunked' AND 'unchunked' records."""
        ids = list(sample_ids)
        if not ids:
            return False
        return all((sid, "chunked") in self._records_by_mode and (sid, "unchunked") in self._records_by_mode for sid in ids)

    def coverage_mode(self, sample_ids: Iterable[str]) -> Literal[
        "complete_dual_path", "default_mode_reused", "single_mode_only", "partial_dual_path"
    ]:
        """Classify prediction file dual-path coverage honestly for reporting (F1-10)."""
        ids = list(sample_ids)
        if self.has_complete_dual_path(ids):
            return "complete_dual_path"
        if not self.provided_modes:
            return "default_mode_reused"
        if len(self.provided_modes) == 1 and not self._records_default:
            return "single_mode_only"
        return "partial_dual_path"

    def _register_record(self, rec: PredictionFileRecord, *, line_no: int) -> None:
        """Order-independent conflict check shared by valid and salvaged-corrupt lines (F1-10)."""
        sid = rec.sample_id
        if rec.mode is not None:
            key = (sid, rec.mode)
            if key in self._records_by_mode or sid in self._records_default:
                raise ValueError(
                    f"Duplicate prediction entry for sample_id={sid!r}, mode={rec.mode!r} at line {line_no}"
                )
            self._records_by_mode[key] = rec
            self.provided_modes.add(rec.mode)
        else:
            if sid in self._records_default or any(k[0] == sid for k in self._records_by_mode):
                raise ValueError(f"Duplicate prediction entry for sample_id={sid!r} at line {line_no}")
            self._records_default[sid] = rec

    def _load(self, path: Path) -> None:
        if not path.exists():
            raise FileNotFoundError(f"Predictions file not found: {path}")
        raw_bytes = path.read_bytes()
        if raw_bytes.startswith(b"\xef\xbb\xbf"):
            raise ValueError(f"Predictions file {path} must be UTF-8 without BOM")
        text = raw_bytes.decode("utf-8")
        # F1-15: Split strictly on physical line breaks (\n / \r\n), NOT str.splitlines()
        lines = text.replace("\r\n", "\n").replace("\r", "\n").split("\n")
        loaded_count = 0
        for line_no, raw_line in enumerate(lines, start=1):
            stripped = raw_line.strip()
            if not stripped:
                continue
            loaded_count += 1
            try:
                _ensure_safe_json_depth(stripped, max_depth=MAX_JSON_NESTING_DEPTH)
                obj = json.loads(stripped)
            except (json.JSONDecodeError, RecursionError) as exc:
                if isinstance(exc, RecursionError):
                    raise ValueError(f"Line {line_no} of {path} exceeds JSON nesting depth limit") from exc
                # Salvage sample_id for intentionally corrupted single-sample Schema negative tests;
                # run through the SAME _register_record conflict check for order-independence (F1-10).
                sid_m = re.search(r'"sample_id"\s*:\s*"(VM-\d{3})"', stripped)
                if not sid_m:
                    raise ValueError(
                        f"Invalid JSON at line {line_no} of {path} without identifiable sample_id: {exc.msg}"
                    ) from exc
                sid = sid_m.group(1)
                mode_m = re.search(r'"mode"\s*:\s*"(chunked|unchunked)"', stripped)
                salvaged_mode = mode_m.group(1) if mode_m else None
                self._register_record(
                    PredictionFileRecord(
                        sample_id=sid,
                        mode=salvaged_mode,  # type: ignore[arg-type]
                        parse_error=f"Invalid JSON at line {line_no}: {exc.msg}",
                    ),
                    line_no=line_no,
                )
                continue

            if not isinstance(obj, dict) or "sample_id" not in obj or not isinstance(obj["sample_id"], str):
                raise ValueError(
                    f"Line {line_no} of {path} must be a JSON object containing string 'sample_id'"
                )

            sid = obj["sample_id"].strip()
            if not sid:
                raise ValueError(f"Line {line_no} of {path} has empty 'sample_id'")

            mode_val = obj.get("mode")
            if mode_val is not None and mode_val not in ("chunked", "unchunked"):
                raise ValueError(
                    f"Line {line_no} of {path} has invalid mode={mode_val!r}; expected 'chunked', 'unchunked', or null"
                )

            raw_draft = obj.get("raw_draft_interceptions", 0)
            if raw_draft is None:
                raw_draft = 0
            if isinstance(raw_draft, bool) or not isinstance(raw_draft, int) or raw_draft < 0:
                raise ValueError(
                    f"Line {line_no} of {path}: raw_draft_interceptions must be a non-negative integer, got {raw_draft!r}"
                )

            raw_details = obj.get("draft_interception_details", [])
            if raw_details is None:
                raw_details = []
            if not isinstance(raw_details, list) or not all(isinstance(x, str) for x in raw_details):
                raise ValueError(
                    f"Line {line_no} of {path}: draft_interception_details must be a list of strings"
                )

            raw_output = obj.get(
                "raw_output",
                obj.get("prediction", obj.get("extraction", obj.get("output"))),
            )
            parse_err = obj.get("parse_error")
            rec = PredictionFileRecord(
                sample_id=sid,
                mode=mode_val,
                raw_output=raw_output,
                parse_error=str(parse_err) if parse_err is not None else None,
                raw_draft_interceptions=raw_draft,
                draft_interception_details=raw_details,
            )
            self._register_record(rec, line_no=line_no)

        if loaded_count == 0:
            raise ValueError(f"Predictions file {path} is empty (contains 0 records)")

    def extract(
        self,
        item: ExtractionInput,
        *,
        mode: Literal["chunked", "unchunked"],
        config: ExtractorConfig,
    ) -> ExtractionAttempt:
        rec = self._records_by_mode.get((item.sample_id, mode)) or self._records_default.get(item.sample_id)
        if rec is None:
            return ExtractionAttempt(
                sample_id=item.sample_id,
                mode=mode,
                raw_output=None,
                parse_error=f"Missing prediction entry for sample_id={item.sample_id} (mode={mode})",
            )
        return ExtractionAttempt(
            sample_id=item.sample_id,
            mode=mode,
            raw_output=rec.raw_output,
            parse_error=rec.parse_error,
            raw_draft_interceptions=rec.raw_draft_interceptions,
            draft_interception_details=rec.draft_interception_details,
        )


# ---------------------------------------------------------------------------
# P0-3 & P1-10: Hardened Local-Only HTTP Adapter (Explicit CIDR, No Proxy/Redirect, Size Cap)
# ---------------------------------------------------------------------------


def _is_allowed_local_ip(ip_obj: ipaddress.IPv4Address | ipaddress.IPv6Address) -> bool:
    """Strictly allow ONLY 127.0.0.0/8, ::1/128, and IPv4 RFC1918 (10/8, 172.16/12, 192.168/16)."""
    if isinstance(ip_obj, ipaddress.IPv6Address) and ip_obj.ipv4_mapped is not None:
        ip_obj = ip_obj.ipv4_mapped
    if isinstance(ip_obj, ipaddress.IPv4Address):
        return any(ip_obj in net for net in _ALLOWED_IPV4_NETWORKS)
    return any(ip_obj in net for net in _ALLOWED_IPV6_NETWORKS)


def _resolve_and_validate_local_endpoint(url: str) -> tuple[urllib.parse.SplitResult, str]:
    """Validate URL against explicit loopback/RFC1918 policy and return (parsed_url, verified_ip_str)."""
    parsed = urllib.parse.urlsplit(url)
    if parsed.scheme not in ("http", "https"):
        raise ExternalEndpointForbiddenError(f"Unsupported URL scheme: {parsed.scheme!r}")
    if parsed.username is not None or parsed.password is not None or "@" in parsed.netloc:
        raise ExternalEndpointForbiddenError("Endpoint URL must not contain userinfo credentials")

    try:
        port = parsed.port
    except ValueError as exc:
        raise ExternalEndpointForbiddenError(f"Invalid port in endpoint URL: {exc}") from exc
    if port is not None and not (1 <= port <= 65535):
        raise ExternalEndpointForbiddenError(f"Port out of valid range (1..65535): {port}")

    host = parsed.hostname
    if not host:
        raise ExternalEndpointForbiddenError("Endpoint URL must include a valid hostname")

    lowered = host.lower()
    effective_port = port or (443 if parsed.scheme == "https" else 80)

    try:
        ip_obj = ipaddress.ip_address(lowered)
    except ValueError:
        # Only allow localhost or explicit internal/local hostnames; reject all public domains immediately.
        is_internal_name = lowered == "localhost" or "." not in lowered or lowered.endswith((".local", ".internal", ".lan"))
        if not is_internal_name:
            raise ExternalEndpointForbiddenError(
                f"External hostname {host!r} is forbidden by data-sovereignty policy"
            )
        try:
            infos = socket.getaddrinfo(host, effective_port, type=socket.SOCK_STREAM)
        except OSError as exc:
            raise ExternalEndpointForbiddenError(
                f"Cannot verify private resolution for hostname {host!r}: {exc}"
            ) from exc
        resolved_ips = [ipaddress.ip_address(info[4][0]) for info in infos]
        if not resolved_ips or not all(_is_allowed_local_ip(ip) for ip in resolved_ips):
            raise ExternalEndpointForbiddenError(
                f"Hostname {host!r} resolved to non-allowlisted address; external egress is forbidden"
            )
        return parsed, str(resolved_ips[0])

    if not _is_allowed_local_ip(ip_obj):
        raise ExternalEndpointForbiddenError(
            f"Non-allowlisted IP endpoint {host!r} is forbidden (allowed: loopback & IPv4 RFC1918 only)"
        )
    return parsed, str(ip_obj)


def validate_local_endpoint(url: str) -> str:
    """Validate that url strictly targets loopback or IPv4 RFC1918 without userinfo or invalid port."""
    _resolve_and_validate_local_endpoint(url)
    return url


def _connect_pinned_ip(pinned_ip: str, port: int, timeout: float | None) -> socket.socket:
    """Open a TCP socket directly to a validated IP literal without invoking DNS resolution again (F0-02)."""
    ip_obj = ipaddress.ip_address(pinned_ip)
    if not _is_allowed_local_ip(ip_obj):
        raise ExternalEndpointForbiddenError(f"Refusing to connect to non-allowlisted IP {pinned_ip!r}")
    if isinstance(ip_obj, ipaddress.IPv6Address) and ip_obj.ipv4_mapped is not None:
        ip_obj = ip_obj.ipv4_mapped
    family = socket.AF_INET6 if ip_obj.version == 6 else socket.AF_INET
    sock = socket.socket(family, socket.SOCK_STREAM)
    try:
        if timeout is not None:
            sock.settimeout(timeout)
        sock.connect((str(ip_obj), port))
        return sock
    except Exception:
        sock.close()
        raise


class _PinnedHTTPConnection(http.client.HTTPConnection):
    """HTTPConnection pinned to an already-validated local/RFC1918 IP (no secondary DNS lookup; F0-02)."""

    def __init__(self, pinned_ip: str, port: int, *, timeout: float) -> None:
        super().__init__(pinned_ip, port=port, timeout=timeout)
        self._pinned_ip = pinned_ip

    def connect(self) -> None:
        self.sock = _connect_pinned_ip(self._pinned_ip, self.port, self.timeout)


class _PinnedHTTPSConnection(http.client.HTTPSConnection):
    """HTTPSConnection pinned to a verified IP while preserving TLS SNI & certificate hostname check (F0-02)."""

    def __init__(
        self,
        pinned_ip: str,
        port: int,
        *,
        tls_hostname: str,
        timeout: float,
        context: ssl.SSLContext | None = None,
    ) -> None:
        ssl_ctx = context or ssl.create_default_context()
        super().__init__(pinned_ip, port=port, timeout=timeout, context=ssl_ctx)
        self._pinned_ip = pinned_ip
        self._tls_hostname = tls_hostname

    def connect(self) -> None:
        raw_sock = _connect_pinned_ip(self._pinned_ip, self.port, self.timeout)
        try:
            self.sock = self._context.wrap_socket(raw_sock, server_hostname=self._tls_hostname)
        except Exception:
            raw_sock.close()
            raise


# Keep the outbound boundary independent of the offline verifier. Check candidate
# structure before checksums, and never echo offending values or keys in errors.
_INPUT_UUID_RE = re.compile(r"[0-9a-f]{8}(?:-[0-9a-f]{4}){3}-[0-9a-f]{12}", re.IGNORECASE)
_INPUT_PHONE_EXT_RE = re.compile(
    r"(?<![A-Za-z0-9])(?:"
    r"(?:\+?86|0086)[ \t-]?1[3-9]\d(?:(?P<csep>[ \t-])\d{4}(?P=csep)\d{4}|\d{8})"
    r"|1[3-9]\d(?P<msep>[ \t-])\d{4}(?P=msep)\d{4}"
    r")(?![A-Za-z0-9])"
)
_INPUT_LANDLINE_RE = re.compile(
    r"(?<!\d)(?:0\d{2,3}-\d{7,8}|[48]00-?\d{3}-?\d{4}|(?:010|02[0-57-9])[1-9]\d{7}|0[3-9]\d{2}[1-9]\d{6,7})(?!\d)"
)
_INPUT_ID_RE = re.compile(
    r"(?<!\d)[1-9]\d{5}(?:19|20)\d{2}(?:0[1-9]|1[0-2])(?:0[1-9]|[12]\d|3[01])\d{3}[\dXx](?!\d)"
)
# Do not rely on an exhaustive issuer table. Unix milliseconds in the 17... era
# are timestamps even when the final digit happens to satisfy the checksum.
_INPUT_CARD_RE = re.compile(r"(?<!\d)(?!17\d{11}(?!\d))[1-9]\d{12,18}(?!\d)")
_INPUT_GROUPED_CARD_RE = re.compile(
    r"(?<![A-Za-z0-9])(?:"
    r"(?:\d{4}(?P<gsep>[ \t-])){3}\d{1,4}(?:(?P=gsep)\d{1,3})?"
    r"|\d{4}(?P<asep>[ \t-])\d{6}(?P=asep)\d{5}"
    r")(?![A-Za-z0-9])"
)
_USCC_ALPHABET = "0123456789ABCDEFGHJKLMNPQRTUWXY"
_INPUT_USCC_RE = re.compile(
    rf"(?<![A-Za-z0-9])[159Y][{_USCC_ALPHABET}][0-9]{{6}}[{_USCC_ALPHABET}]{{10}}(?![A-Za-z0-9])"
)
_INPUT_ADDRESS_RE = re.compile(
    r"(?:(?:北京市|上海市|天津市|重庆市|[\u4e00-\u9fa5]{2,5}省|[\u4e00-\u9fa5]{2,6}自治区)"
    r"(?:[\u4e00-\u9fa5]{1,6}(?:市|盟|自治州|地区))?|[\u4e00-\u9fa5]{2,5}市)"
    r"[\u4e00-\u9fa5]{1,6}(?:市|区|县|旗|镇)[\u4e00-\u9fa5]{1,12}(?:路|街|大道|巷|弄)\d{1,5}号"
)
_INPUT_PLATE_RE = re.compile(
    r"(?<![A-Za-z0-9])[京津沪渝冀豫云辽黑湘皖鲁新苏浙赣鄂桂甘晋蒙陕吉闽贵粤青藏川宁琼]"
    r"[A-HJ-NP-Z]·?(?=[A-HJ-NP-Z0-9]*\d)[A-HJ-NP-Z0-9]{4,5}[A-HJ-NP-Z0-9挂学警港澳](?![A-Za-z0-9])"
)


def _valid_cn_id(value: str) -> bool:
    weights = (7, 9, 10, 5, 8, 4, 2, 1, 6, 3, 7, 9, 10, 5, 8, 4, 2)
    total = sum(int(d) * w for d, w in zip(value, weights))
    return value[-1].upper() == "10X98765432"[total % 11]


def _valid_luhn(value: str) -> bool:
    total = 0
    for index, ch in enumerate(reversed(value)):
        digit = int(ch) * (2 if index % 2 else 1)
        total += digit - 9 if digit > 9 else digit
    return total % 10 == 0


def _valid_uscc(value: str) -> bool:
    weights = (1, 3, 9, 27, 19, 26, 16, 17, 20, 29, 25, 13, 8, 24, 10, 30, 28)
    total = sum(_USCC_ALPHABET.index(d) * w for d, w in zip(value, weights))
    return value[2:8] != "999999" and value[-1] == _USCC_ALPHABET[-total % 31]


def _input_pii_kind(text: str) -> str | None:
    if _INPUT_UUID_RE.fullmatch(text):
        return None
    scrubbed = _INPUT_UUID_RE.sub(" ", text)
    if _INPUT_PHONE_PII_RE.search(scrubbed) or _INPUT_PHONE_EXT_RE.search(scrubbed):
        return "phone"
    if "@" in scrubbed and _INPUT_EMAIL_PII_RE.search(scrubbed):
        return "email"
    if _INPUT_LANDLINE_RE.search(scrubbed):
        return "landline"
    if any(_valid_cn_id(m[0]) for m in _INPUT_ID_RE.finditer(scrubbed)):
        return "cn_id"
    if any(_valid_luhn(m[0]) for m in _INPUT_CARD_RE.finditer(scrubbed)):
        return "bank_card"
    for m in _INPUT_GROUPED_CARD_RE.finditer(scrubbed):
        compact = re.sub(r"[ \t-]+", "", m[0])
        if _INPUT_CARD_RE.fullmatch(compact) and _valid_luhn(compact):
            return "bank_card"
    if any(_valid_uscc(m[0]) for m in _INPUT_USCC_RE.finditer(scrubbed)):
        return "uscc"
    if "号" in scrubbed and _INPUT_ADDRESS_RE.search(scrubbed):
        return "detail_address"
    if _INPUT_PLATE_RE.search(scrubbed):
        return "license_plate"
    return None


def _validate_outbound_payload_sanitized(payload: Any) -> None:
    """Check all JSON keys and leaves without echoing them or recursing on user data."""
    pending = [payload]
    seen: set[int] = set()
    while pending:
        node = pending.pop()
        if isinstance(node, (dict, list, tuple)):
            # Shared subtrees need only one check; json.dumps rejects actual cycles.
            if id(node) in seen:
                continue
            seen.add(id(node))
            if isinstance(node, dict):
                pending.extend(node.keys())
                pending.extend(node.values())
            else:
                pending.extend(node)
            continue
        if isinstance(node, str):
            text = node
        elif isinstance(node, (bytes, bytearray)):
            text = node.decode("utf-8", errors="replace")
        elif isinstance(node, int) and not isinstance(node, bool):
            text = str(abs(node))
        elif isinstance(node, float) and math.isfinite(node) and node.is_integer() and abs(node) >= 10**9:
            text = str(int(abs(node)))
        else:
            continue
        kind = _input_pii_kind(text)
        if kind:
            raise ValueError(f"Refusing to send plaintext {kind} PII over http_local")


def _validate_http_input_sanitized(item: ExtractionInput) -> dict[str, Any]:
    """Validate and return the exact outbound snapshot, including nested free-form keys."""
    if not isinstance(item.visit_context.org_ref, str) or not _STRICT_ORG_REF_RE.fullmatch(item.visit_context.org_ref):
        raise ValueError("Refusing to send unsanitized org_ref over http_local; expected '[ORG_n]'")
    for seg in item.segments:
        if seg.speaker_label is not None and (
            not isinstance(seg.speaker_label, str) or not _STRICT_SPEAKER_LABEL_RE.fullmatch(seg.speaker_label)
        ):
            raise ValueError("Refusing to send non-standard speaker_label over http_local; expected 'S<n>'")

    # R3-P0-04: Validate raw Python attributes BEFORE model_dump() so non-string int keys never emit
    # Pydantic serialization warnings that could echo offending values.
    _validate_outbound_payload_sanitized(
        {
            "org_ref": item.visit_context.org_ref,
            "our_participants": item.visit_context.our_participants,
            "lead_current_needs": item.visit_context.lead_current_needs,
            "raw_text": item.raw_text,
            "segments": [seg.text for seg in item.segments],
        }
    )
    payload = item.model_dump(mode="json")
    _validate_outbound_payload_sanitized(payload)
    return payload


def _expected_response_length(resp: http.client.HTTPResponse, max_bytes: int) -> int | None:
    """getheader joins repeated headers with commas; require identical decimal lengths."""
    transfer = (resp.getheader("Transfer-Encoding") or "").lower()
    header = resp.getheader("Content-Length")
    if header is None:
        return None
    parts = [part.strip() for part in header.split(",")]
    if not all(re.fullmatch(r"[0-9]+", part) for part in parts):
        raise LocalHttpExecutionError("Invalid Content-Length in local HTTP response")
    lengths = {part.lstrip("0") or "0" for part in parts}
    if len(lengths) != 1:
        raise LocalHttpExecutionError("Conflicting Content-Length headers in local HTTP response")
    if "chunked" in transfer:
        return None
    length = lengths.pop()
    if len(length) > len(str(max_bytes)) or int(length) > max_bytes:
        raise LocalHttpExecutionError(f"Local HTTP response Content-Length exceeded maximum allowed size ({max_bytes} bytes)")
    return int(length)


def post_json_local(
    url: str,
    payload: dict[str, Any],
    *,
    api_key: str | None = None,
    timeout: float = DEFAULT_HTTP_TIMEOUT_SECONDS,
    max_bytes: int = MAX_HTTP_RESPONSE_BYTES,
    max_retries: int = DEFAULT_HTTP_MAX_RETRIES,
) -> bytes:
    """POST JSON to a validated local/RFC1918 endpoint with HTTP+HTTPS IP pinning, no proxy, no redirect, retry, and size cap."""
    if isinstance(max_bytes, bool) or not isinstance(max_bytes, int) or max_bytes < 1:
        raise ValueError(f"max_bytes must be a positive integer >= 1, got {max_bytes!r}")
    if isinstance(timeout, bool) or not isinstance(timeout, (int, float)) or timeout <= 0 or timeout == float("inf"):
        raise ValueError(f"timeout must be a finite positive number, got {timeout!r}")
    if isinstance(max_retries, bool) or not isinstance(max_retries, int) or max_retries < 0:
        raise ValueError(f"max_retries must be a non-negative integer >= 0, got {max_retries!r}")

    parsed, verified_ip = _resolve_and_validate_local_endpoint(url)
    host = parsed.hostname or verified_ip
    effective_port = parsed.port or (443 if parsed.scheme == "https" else 80)
    request_target = parsed.path or "/"
    if parsed.query:
        request_target = f"{request_target}?{parsed.query}"

    headers = {
        "Host": parsed.netloc,
        "Content-Type": "application/json; charset=utf-8",
        "Connection": "close",
    }
    if api_key:
        headers["Authorization"] = f"Bearer {api_key}"

    # Every caller, including the registry, must pass admission before any retry.
    _validate_outbound_payload_sanitized(payload)
    body_bytes = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    last_error: LocalHttpExecutionError | None = None

    for attempt_idx in range(max_retries + 1):
        conn: http.client.HTTPConnection | None = None
        try:
            if parsed.scheme == "https":
                conn = _PinnedHTTPSConnection(
                    verified_ip,
                    effective_port,
                    tls_hostname=host,
                    timeout=float(timeout),
                )
            else:
                conn = _PinnedHTTPConnection(verified_ip, effective_port, timeout=float(timeout))

            conn.request("POST", request_target, body=body_bytes, headers=headers)
            resp = conn.getresponse()
            status = int(resp.status)

            # Never follow or retry HTTP 3xx redirects
            if 300 <= status < 400:
                location = resp.getheader("Location") or ""
                raise LocalHttpExecutionError(
                    f"HTTP redirect ({status} -> {location!r}) is forbidden by local-only data-sovereignty policy"
                )

            if not (200 <= status < 300):
                err = LocalHttpExecutionError(f"Local HTTP endpoint returned non-2xx status: {status} ({resp.reason})")
                # S5-EVAL-003 (#1987): retry transient 502/503/504 at most max_retries times; never retry 4xx
                if status in (502, 503, 504) and attempt_idx < max_retries:
                    last_error = err
                    continue
                raise err

            expected_length = _expected_response_length(resp, max_bytes)
            raw_bytes = resp.read(max_bytes + 1)
            if len(raw_bytes) > max_bytes:
                raise LocalHttpExecutionError(
                    f"Local HTTP response exceeded maximum allowed size ({max_bytes} bytes)"
                )
            if expected_length is not None and len(raw_bytes) < expected_length:
                raise LocalHttpExecutionError(
                    f"Truncated local HTTP response: Content-Length {expected_length}, read {len(raw_bytes)} "
                    f"bytes ({expected_length - len(raw_bytes)} bytes short)"
                )
            return raw_bytes
        except ExternalEndpointForbiddenError:
            raise
        except LocalHttpExecutionError as exc:
            # Do not retry policy rejections (redirect/oversized/4xx/non-retryable status)
            raise exc
        except (
            http.client.HTTPException,
            urllib.error.URLError,
            ssl.SSLError,
            TimeoutError,
            OSError,
            ValueError,
        ) as exc:
            last_error = LocalHttpExecutionError(f"Local HTTP transport failure: {exc}")
            if attempt_idx < max_retries:
                continue
            raise last_error from exc
        finally:
            if conn is not None:
                try:
                    conn.close()
                except Exception:
                    pass

    assert last_error is not None
    raise last_error


class HttpLocalExtractor:
    """Local/intranet-only HTTP extractor compatible with S5-EVAL-003 invoke protocol."""

    name = "http_local"

    def __init__(
        self,
        endpoint: str,
        *,
        api_key: str | None = None,
        timeout: float = DEFAULT_HTTP_TIMEOUT_SECONDS,
        max_bytes: int = MAX_HTTP_RESPONSE_BYTES,
        max_retries: int = DEFAULT_HTTP_MAX_RETRIES,
    ) -> None:
        if isinstance(max_bytes, bool) or not isinstance(max_bytes, int) or max_bytes < 1:
            raise ValueError(f"max_bytes must be a positive integer >= 1, got {max_bytes!r}")
        self.endpoint = validate_local_endpoint(endpoint)
        self.api_key = api_key
        self.timeout = timeout
        self.max_bytes = max_bytes
        self.max_retries = max_retries

    def extract(
        self,
        item: ExtractionInput,
        *,
        mode: Literal["chunked", "unchunked"],
        config: ExtractorConfig,
    ) -> ExtractionAttempt:
        # F1-11: Enforce pre-egress sanitization gate before transmitting input over http_local
        checked_input = _validate_http_input_sanitized(item)

        payload = {
            "eval_mode": True,
            "task": "visit_minutes",
            "mode": mode,
            "prompt_version": config.prompt_version,
            "chunk_chars": config.chunk_chars,
            "chunk_overlap_segments": config.chunk_overlap_segments,
            "unchunked_max_chars": config.unchunked_max_chars,
            "input": checked_input,
        }
        # F1-08 / P1-10: Transport/HTTP errors raise LocalHttpExecutionError (mapped to exit code 2),
        # while invalid JSON on HTTP 200 becomes a schema parse failure for quality scoring.
        t0 = time.perf_counter()
        raw_bytes = post_json_local(
            self.endpoint,
            payload,
            api_key=self.api_key,
            timeout=self.timeout,
            max_bytes=self.max_bytes,
            max_retries=self.max_retries,
        )
        measured_latency_ms = round((time.perf_counter() - t0) * 1000.0, 3)

        try:
            text_body = raw_bytes.decode("utf-8")
            _ensure_safe_json_depth(text_body, max_depth=MAX_JSON_NESTING_DEPTH)
            decoded = json.loads(text_body)
        except RecursionError as exc:
            raise LocalHttpExecutionError(f"Local HTTP response JSON exceeded maximum nesting depth: {exc}") from exc
        except (UnicodeDecodeError, json.JSONDecodeError) as exc:
            return ExtractionAttempt(
                sample_id=item.sample_id,
                mode=mode,
                raw_output=None,
                parse_error=f"Invalid JSON from local endpoint: {exc}",
                latency_ms=measured_latency_ms,
                token_usage=None,
            )

        token_usage: dict[str, Any] | None = None
        latency_ms: float | None = measured_latency_ms
        if isinstance(decoded, dict) and "output" in decoded:
            raw_out = decoded["output"]
            raw_draft = decoded.get("raw_draft_interceptions", 0)
            if raw_draft is None:
                raw_draft = 0
            # F1-08: Reject invalid or negative raw_draft_interceptions instead of silently clamping to 0
            if isinstance(raw_draft, bool) or not isinstance(raw_draft, int) or raw_draft < 0:
                raise LocalHttpExecutionError(
                    f"Local HTTP response returned invalid raw_draft_interceptions={raw_draft!r}; expected integer >= 0"
                )
            draft_hits = raw_draft
            raw_lat = decoded.get("latency_ms")
            if raw_lat is not None and not isinstance(raw_lat, bool) and isinstance(raw_lat, (int, float)) and raw_lat >= 0:
                latency_ms = round(float(raw_lat), 3)
            raw_tok = decoded.get("token_usage")
            if isinstance(raw_tok, dict):
                token_usage = raw_tok
        else:
            raw_out = decoded
            draft_hits = 0

        return ExtractionAttempt(
            sample_id=item.sample_id,
            mode=mode,
            raw_output=raw_out,
            raw_draft_interceptions=draft_hits,
            latency_ms=latency_ms,
            token_usage=token_usage,
        )


def build_extractor(config: ExtractorConfig) -> BaseExtractor:
    """Instantiate configured extractor adapter, strictly respecting explicit extractor_type (P1-9)."""
    if config.extractor_type == "baseline":
        return BaselineExtractor()
    if config.extractor_type == "file":
        if config.predictions_path is None:
            raise ValueError("SAI_EVAL_EXTRACTOR=file requires --predictions or SAI_EVAL_PREDICTIONS_PATH")
        return FilePredictionExtractor(config.predictions_path)
    if config.extractor_type == "http_local":
        if not config.local_endpoint:
            raise ValueError("SAI_EVAL_EXTRACTOR=http_local requires SAI_EVAL_LOCAL_ENDPOINT")
        return HttpLocalExtractor(
            config.local_endpoint,
            api_key=config.local_api_key,
            timeout=config.http_timeout_seconds,
            max_retries=config.http_max_retries,
        )
    raise ValueError(f"Unsupported extractor_type: {config.extractor_type!r}")
