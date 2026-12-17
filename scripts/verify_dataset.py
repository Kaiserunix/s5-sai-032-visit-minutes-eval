#!/usr/bin/env python3
"""Dataset, zero-PII repository scanner (S5-EVAL-007), real-entity anti-regression guard, and error_analysis.md verifier.

Usage:
    python scripts/verify_dataset.py data/eval/visit_minutes.jsonl
    python scripts/verify_dataset.py --repo-scan
    python scripts/verify_dataset.py data/eval/visit_minutes.jsonl --repo-scan --error-analysis reports/error_analysis.md
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Iterator, Sequence

# Ensure repository root is importable when invoked as `python scripts/verify_dataset.py`.
REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from app.modules.sai.eval.money_guard import (
    scan_json_schema,
    scan_output_payload,
    scan_schema_keys,
    scan_text_for_money,
)
from app.modules.sai.eval.schemas import (
    DEFAULT_CHUNK_CHARS,
    HANDWRITTEN_MAX_CHARS,
    HANDWRITTEN_MIN_CHARS,
    BudgetSignal,
    DecisionMakerRole,
    InputFormat,
    NeedType,
    OwnerSide,
    StageGroup,
    VisitMinutesExtraction,
    VisitMinutesSample,
    VisitType,
)

DEFAULT_DATASET_PATH = REPO_ROOT / "data" / "eval" / "visit_minutes.jsonl"

# Core hard red-line PII regexes (zero hits across dataset AND entire repository)
MOBILE_PHONE_RE = re.compile(r"(?<!\d)1[3-9]\d{9}(?!\d)")
MOBILE_PHONE_EXT_RE = re.compile(
    r"(?<![A-Za-z0-9])(?:"
    r"(?:\+?86|0086)[ \t-]?1[3-9]\d(?:(?P<csep>[ \t-])\d{4}(?P=csep)\d{4}|\d{8})"
    r"|1[3-9]\d(?P<msep>[ \t-])\d{4}(?P=msep)\d{4}"
    r")(?![A-Za-z0-9])"
)
EMAIL_RE = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}")

# S5-EVAL-007 extended PII patterns (F1-01 broadened bank card IINs, autonomous-region addresses, and USCC prefix)
LANDLINE_RE = re.compile(
    r"(?<!\d)(?:"
    r"0\d{2,3}-\d{7,8}"
    r"|[48]00-?\d{3}-?\d{4}"
    r"|(?:010|02[0-57-9])[1-9]\d{7}"
    r"|0[3-9]\d{2}[1-9]\d{6,7}"
    r")(?!\d)"
)
CN_ID_CANDIDATE_RE = re.compile(
    r"(?<!\d)[1-9]\d{5}(?:19|20)\d{2}(?:0[1-9]|1[0-2])(?:0[1-9]|[12]\d|3[01])\d{3}[\dXx](?!\d)"
)
BANK_CARD_CANDIDATE_RE = re.compile(
    r"(?<!\d)(?:"
    r"62\d{14,17}"  # UnionPay (16-19)
    r"|4\d{12}(?:\d{3})?(?:\d{3})?"  # Visa (13, 16, 19)
    r"|5[1-5]\d{14}"  # Mastercard 51-55 (16)
    r"|(?:222[1-9]|22[3-9]\d|2[3-6]\d{2}|27[01]\d|2720)\d{12}"  # Mastercard 2221-2720 (16)
    r"|3[47]\d{13,14}"  # Amex 34/37 (15-16)
    r"|35\d{14,17}"  # JCB 35xx (16-19)
    r"|60\d{14,17}"  # Discover 6011 / 60xx (16-19)
    r"|6[45]\d{14,17}"  # Discover 64/65 (16-19)
    r"|3(?:0[0-5]|[68]\d)\d{11,13}"  # Diners Club (14-16)
    r")(?!\d)"
)
GROUPED_BANK_CARD_RE = re.compile(
    r"(?<![A-Za-z0-9])(?:"
    r"(?:\d{4}(?P<gsep>[ \t-])){3}\d{1,4}(?:(?P=gsep)\d{1,3})?"
    r"|\d{4}(?P<asep>[ \t-])\d{6}(?P=asep)\d{5}"
    r")(?![A-Za-z0-9])"
)
_UUID_MASK_RE = re.compile(r"[0-9a-f]{8}(?:-[0-9a-f]{4}){3}-[0-9a-f]{12}", re.IGNORECASE)
USCC_CANDIDATE_RE = re.compile(
    r"(?<![A-Za-z0-9])[159Y][0-9A-HJ-NPQRTUWXY]\d{6}[0-9A-HJ-NPQRTUWXY]{10}(?![A-Za-z0-9])"
)
DETAIL_ADDRESS_RE = re.compile(
    r"(?:(?:北京市|上海市|天津市|重庆市|[\u4e00-\u9fa5]{2,5}省|[\u4e00-\u9fa5]{2,6}自治区)"
    r"(?:[\u4e00-\u9fa5]{1,6}(?:市|盟|自治州|地区))?"
    r"[\u4e00-\u9fa5]{1,6}(?:市|区|县|旗|镇)"
    r"|[\u4e00-\u9fa5]{2,5}市[\u4e00-\u9fa5]{1,6}(?:区|县|旗|镇))"
    r"[\u4e00-\u9fa5]{1,12}(?:路|街|大道|巷|弄)\d{1,5}号"
)
CN_PLATE_RE = re.compile(
    r"(?<![A-Za-z0-9])[京津沪渝冀豫云辽黑湘皖鲁新苏浙赣鄂桂甘晋蒙陕吉闽贵粤青藏川宁琼]"
    r"[A-HJ-NP-Z]·?(?=[A-HJ-NP-Z0-9]*\d)"
    r"[A-HJ-NP-Z0-9]{4,5}[A-HJ-NP-Z0-9挂学警港澳](?![A-Za-z0-9])"
)

# P0-1 / F1-02 anti-regression blacklist: real commercial brands & real regulatory/financial institutions.
# Neutral industry terms and the generic abbreviation '企微' are explicitly permitted.
REAL_ENTITY_BLACKLIST: tuple[tuple[str, re.Pattern[str]], ...] = (
    (
        "logistics_brand",
        re.compile(r"(?:顺丰|德邦|京东物流|圆通|中通|申通|韵达|极兔|邮政EMS)"),
    ),
    (
        "social_or_oa_brand",
        re.compile(r"(?:抖音|视频号|快手|小红书|哔哩哔哩|钉钉|企业微信|飞书|腾讯会议|微信(?:小程序|公众号|支付|群|认证))"),
    ),
    (
        "telecom_carrier",
        re.compile(r"(?:中国电信|电信|中国联通|联通|中国移动)"),
    ),
    (
        "real_financial_or_regulator",
        re.compile(
            r"(?:中国人民银行|人民银行|银保监会|证监会|国家金融监督管理总局|"
            r"工商银行|建设银行|农业银行|中国银行|交通银行|招商银行|浦发银行|"
            r"中信银行|民生银行|兴业银行|光大银行|平安银行|广发银行|支付宝|蚂蚁集团)"
        ),
    ),
    (
        "real_tech_or_coworking_brand",
        re.compile(
            r"(?:腾讯|阿里巴巴|阿里云|字节跳动|百度|美团|京东|华为|小米|滴滴|高德|"
            r"优客工场|氪空间|梦想加|雷格斯|裸心社|办伴|蜜蜂科技|"
            r"(?<![A-Za-z])(?:WeWork|Regus|Distrii|BEEPLUS)(?![A-Za-z]))",
            re.IGNORECASE,
        ),
    ),
)

_ORG_REF_RE = re.compile(r"\A\[ORG_\d+\]\Z")
_SPEAKER_LABEL_RE = re.compile(r"\AS\d+\Z")
_CASE_KEY_RE = re.compile(r"\A[A-Za-z0-9](?:[A-Za-z0-9._-]{0,126}[A-Za-z0-9])?\Z")
_BRACKET_TOKEN_RE = re.compile(r"\[[^\[\]\n]{1,40}\]")
_STANDARD_PLACEHOLDER_RE = re.compile(r"\A\[(?:PERSON|ORG)_\d+\]\Z")
_VM_ID_RE = re.compile(r"\b(VM-\d{3})\b")
_NUM_SIGNAL_RE = re.compile(r"[\d０-９一二两三四五六七八九十百千万]")

SKIP_DIRS = {
    ".git",
    ".venv",
    "venv",
    "__pycache__",
    ".pytest_cache",
    ".mypy_cache",
    ".ruff_cache",
    "build",
    "dist",
    "node_modules",
}

# Explicit, auditable real-entity blacklist scope exemptions (F1-02):
# - tests/ contains negative-case assertions proving REAL_ENTITY_BLACKLIST catches forbidden brands
# - scripts/verify_dataset.py defines REAL_ENTITY_BLACKLIST itself
# Both remain 100% subject to full zero-PII scanning; all formal deliverables (data/, reports/,
# README.md, AGENTS.md, evals/, app/, etc.) undergo BOTH zero-PII AND zero-real-entity scanning.
REAL_ENTITY_EXEMPT_DIRS: frozenset[str] = frozenset({"tests"})
REAL_ENTITY_EXEMPT_FILES: frozenset[str] = frozenset({"scripts/verify_dataset.py"})

TEXT_EXTENSIONS = {
    ".py",
    ".md",
    ".txt",
    ".json",
    ".jsonl",
    ".yaml",
    ".yml",
    ".toml",
    ".cfg",
    ".ini",
    ".csv",
    ".tsv",
    ".env",
    ".example",
    ".sample",
    ".gitignore",
    ".sh",
    ".ps1",
}

TEXT_FILENAMES = {
    ".gitignore",
    ".env.example",
    ".env.sample",
    "LICENSE",
    "Dockerfile",
    "Makefile",
}


def _valid_cn_id_checksum(card: str) -> bool:
    if len(card) != 18:
        return False
    weights = [7, 9, 10, 5, 8, 4, 2, 1, 6, 3, 7, 9, 10, 5, 8, 4, 2]
    check_map = "10X98765432"
    try:
        total = sum(int(card[i]) * weights[i] for i in range(17))
    except ValueError:
        return False
    return check_map[total % 11] == card[17].upper()


def _valid_luhn(digits: str) -> bool:
    if not digits.isdigit() or not (13 <= len(digits) <= 19):
        return False
    total = 0
    reverse_digits = digits[::-1]
    for idx, ch in enumerate(reverse_digits):
        val = int(ch)
        if idx % 2 == 1:
            val *= 2
            if val > 9:
                val -= 9
        total += val
    return total % 10 == 0


def _valid_uscc_checksum(code: str) -> bool:
    """Validate 18-character Unified Social Credit Code (GB 32100-2015)."""
    if len(code) != 18:
        return False
    if code[2:8] == "999999":
        return False
    alphabet = "0123456789ABCDEFGHJKLMNPQRTUWXY"
    weights = [1, 3, 9, 27, 19, 26, 16, 17, 20, 29, 25, 13, 8, 24, 10, 30, 28]
    try:
        total = sum(alphabet.index(code[i]) * weights[i] for i in range(17))
    except ValueError:
        return False
    expected = alphabet[(31 - (total % 31)) % 31]
    return code[17] == expected


def _read_utf8_no_bom_lines(path: Path) -> tuple[str, list[tuple[int, str]]]:
    """Read a UTF-8 file strictly rejecting UTF-8 BOM and splitting strictly on physical '\\n' (F1-15).

    Unlike str.splitlines(), physical '\\n' splitting never fractures JSON strings containing legal
    Unicode line/paragraph separators (U+2028 / U+2029). CRLF line endings are cleanly stripped.
    """
    raw_bytes = path.read_bytes()
    if raw_bytes.startswith(b"\xef\xbb\xbf"):
        raise ValueError(f"File {path} contains forbidden UTF-8 BOM (U+FEFF); UTF-8 without BOM is required")
    text = raw_bytes.decode("utf-8")
    raw_lines = text.split("\n")
    non_empty: list[tuple[int, str]] = []
    for line_no, raw_line in enumerate(raw_lines, start=1):
        clean_line = raw_line[:-1] if raw_line.endswith("\r") else raw_line
        if clean_line.strip():
            non_empty.append((line_no, clean_line))
    return text, non_empty


def _iter_string_fields(obj: Any, path: str = "$") -> Iterator[tuple[str, str]]:
    if isinstance(obj, str):
        yield path, obj
    elif isinstance(obj, dict):
        for k, v in obj.items():
            yield from _iter_string_fields(v, f"{path}.{k}")
    elif isinstance(obj, list):
        for idx, item in enumerate(obj):
            yield from _iter_string_fields(item, f"{path}[{idx}]")


def scan_text_for_pii(text: str, source_label: str) -> list[str]:
    """Scan a string for mobile phones (plain, +86/86, grouped), emails, and S5-EVAL-007 extended PII."""
    findings: list[str] = []
    scrubbed = _UUID_MASK_RE.sub(" ", text)

    phone_spans: list[tuple[int, int]] = []
    for m in MOBILE_PHONE_RE.finditer(scrubbed):
        phone_spans.append(m.span())
        findings.append(f"[PII:mobile_phone] {source_label}: matched 11-digit mobile pattern")

    for m in MOBILE_PHONE_EXT_RE.finditer(scrubbed):
        ms, me = m.span()
        if any(ps <= ms and me <= pe or (ms <= ps and pe <= me) for ps, pe in phone_spans):
            continue
        findings.append(f"[PII:mobile_phone] {source_label}: matched formatted/country-code mobile pattern")

    for m in EMAIL_RE.finditer(scrubbed):
        findings.append(f"[PII:email] {source_label}: matched email pattern")

    for m in LANDLINE_RE.finditer(scrubbed):
        findings.append(f"[PII:landline] {source_label}: matched landline pattern")

    for m in CN_ID_CANDIDATE_RE.finditer(scrubbed):
        if _valid_cn_id_checksum(m.group(0)):
            findings.append(f"[PII:cn_id_card] {source_label}: matched valid 18-digit CN ID")

    for m in BANK_CARD_CANDIDATE_RE.finditer(scrubbed):
        if _valid_luhn(m.group(0)):
            findings.append(f"[PII:bank_card] {source_label}: matched Luhn-valid bank card")

    for m in GROUPED_BANK_CARD_RE.finditer(scrubbed):
        compact = re.sub(r"[ \t-]+", "", m.group(0))
        if BANK_CARD_CANDIDATE_RE.fullmatch(compact) and _valid_luhn(compact):
            findings.append(f"[PII:bank_card] {source_label}: matched grouped Luhn-valid bank card")

    for m in USCC_CANDIDATE_RE.finditer(scrubbed):
        if _valid_uscc_checksum(m.group(0)):
            findings.append(f"[PII:uscc] {source_label}: matched valid USCC (non-999999 region)")

    for m in DETAIL_ADDRESS_RE.finditer(scrubbed):
        findings.append(f"[PII:detail_address] {source_label}: matched street-number address")

    for m in CN_PLATE_RE.finditer(scrubbed):
        findings.append(f"[PII:license_plate] {source_label}: matched CN license plate")

    return findings


def scan_text_for_real_entities(text: str, source_label: str) -> list[str]:
    """Scan a string for blacklisted real commercial brands or real institutions (P0-1 anti-regression)."""
    findings: list[str] = []
    seen: set[tuple[str, str]] = set()
    for category, pattern in REAL_ENTITY_BLACKLIST:
        for match in pattern.finditer(text):
            token = match.group(0)
            key = (category, token)
            if key not in seen:
                seen.add(key)
                findings.append(
                    f"[REAL-ENTITY:{category}] {source_label}: matched forbidden real brand/institution {token!r}"
                )
    return findings


def _non_whitespace_len(text: str) -> int:
    return len(re.sub(r"\s+", "", text))


def verify_dataset_file(dataset_path: Path) -> tuple[bool, list[str], dict[str, Any]]:
    """Run full distribution, length buffer, schema, money_guard, placeholder, real-entity, and zero-PII checks."""
    errors: list[str] = []
    stats: dict[str, Any] = {}

    if not dataset_path.exists() or not dataset_path.is_file():
        return False, [f"Dataset file does not exist or is not a file: {dataset_path}"], stats

    # 0. Verify VisitMinutesExtraction JSON Schema itself has 0 forbidden money field names
    schema_money_hits = scan_json_schema(VisitMinutesExtraction.model_json_schema())
    if schema_money_hits:
        errors.append(f"VisitMinutesExtraction schema contains forbidden money fields: {schema_money_hits}")

    try:
        raw_text_full, numbered_lines = _read_utf8_no_bom_lines(dataset_path)
    except (UnicodeDecodeError, OSError, ValueError) as exc:
        return False, [f"Failed to read dataset file {dataset_path}: {type(exc).__name__}: {exc}"], stats

    # Whole-file PII and real-entity scan
    errors.extend(scan_text_for_pii(raw_text_full, str(dataset_path)))
    errors.extend(scan_text_for_real_entities(raw_text_full, str(dataset_path)))

    samples: list[VisitMinutesSample] = []
    for line_no, line in numbered_lines:
        try:
            obj = json.loads(line)
        except json.JSONDecodeError as exc:
            errors.append(f"Line {line_no}: invalid JSON ({exc})")
            continue
        if not isinstance(obj, dict):
            errors.append(f"Line {line_no}: expected JSON object (dict), got {type(obj).__name__}")
            continue
        # Line-level decoded/serialized PII & real-entity check (blocks \uXXXX escape bypasses)
        serialized = json.dumps(obj, ensure_ascii=False)
        errors.extend(scan_text_for_pii(serialized, f"{dataset_path}:L{line_no}"))
        errors.extend(scan_text_for_real_entities(serialized, f"{dataset_path}:L{line_no}"))
        try:
            sample = VisitMinutesSample.model_validate(obj)
            samples.append(sample)
        except Exception as exc:  # noqa: BLE001
            errors.append(f"Line {line_no} ({obj.get('sample_id', '?')}): schema validation failed: {exc}")

    stats["total_samples"] = len(samples)
    if len(samples) != 30:
        errors.append(f"Expected exactly 30 valid samples, got {len(samples)}")

    # Uniqueness checks
    sample_ids = [s.sample_id for s in samples]
    expected_ids = [f"VM-{i:03d}" for i in range(1, 31)]
    if sorted(sample_ids) != expected_ids and len(samples) == 30:
        errors.append("sample_ids must cover VM-001..VM-030 uniquely, got duplicates/gaps")
    if len({s.id for s in samples}) != len(samples):
        errors.append("Duplicate UUID 'id' detected across samples")
    if len({s.case_key for s in samples}) != len(samples):
        errors.append("Duplicate 'case_key' detected across samples")

    # Stage & visit_type distribution
    stage_counts = Counter(s.stage_group.value for s in samples)
    visit_type_counts = Counter(s.visit_type.value for s in samples)
    format_counts = Counter(s.input_format.value for s in samples)
    over_threshold = [s for s in samples if s.exceeds_chunk_threshold]

    stats["stage_counts"] = dict(stage_counts)
    stats["visit_type_counts"] = dict(visit_type_counts)
    stats["format_counts"] = dict(format_counts)
    stats["over_threshold_count"] = len(over_threshold)

    for stage_val in (
        StageGroup.FIRST_VISIT.value,
        StageGroup.REQUIREMENT_DISCOVERY.value,
        StageGroup.SITE_TOUR_REVISIT.value,
    ):
        if stage_counts[stage_val] != 10:
            errors.append(f"stage_group '{stage_val}' must have exactly 10 samples, got {stage_counts[stage_val]}")

    expected_vtypes = {
        VisitType.FIRST_VISIT.value: 10,
        VisitType.REQUIREMENT_DISCOVERY.value: 10,
        VisitType.SITE_TOUR.value: 5,
        VisitType.REVISIT.value: 5,
    }
    for vt, exp in expected_vtypes.items():
        if visit_type_counts[vt] != exp:
            errors.append(f"visit_type '{vt}' must have exactly {exp} samples, got {visit_type_counts[vt]}")

    if format_counts[InputFormat.TRANSCRIPT.value] != 25:
        errors.append(f"Expected 25 transcript samples, got {format_counts[InputFormat.TRANSCRIPT.value]}")
    if format_counts[InputFormat.HANDWRITTEN_NOTES.value] != 5:
        errors.append(f"Expected 5 handwritten_notes samples, got {format_counts[InputFormat.HANDWRITTEN_NOTES.value]}")
    if len(over_threshold) != 5:
        errors.append(
            f"Expected exactly 5 samples exceeding chunk threshold ({DEFAULT_CHUNK_CHARS}), got {len(over_threshold)}"
        )

    # Three-metric length checks, money_guard checks, placeholder, completeness & entity cross-consistency checks
    need_type_counts: Counter[str] = Counter()
    role_counts: Counter[str] = Counter()
    owner_counts: Counter[str] = Counter()
    budget_counts: Counter[str] = Counter()
    money_bait_count = 0
    allowlist_fp_total = 0

    for s in samples:
        # F1-13: active sample, safe case_key, weight bounds 1.0..3.0, core GT completeness, speaker_label format
        if s.deleted_at is not None:
            errors.append(f"{s.sample_id}: formal dataset sample must not be soft-deleted (deleted_at={s.deleted_at})")
        if not _CASE_KEY_RE.fullmatch(s.case_key) or ".." in s.case_key:
            errors.append(f"{s.sample_id}: invalid case_key {s.case_key!r}")
        if not (1.0 <= s.weight <= 3.0):
            errors.append(f"{s.sample_id}: weight {s.weight} outside allowed range [1.0, 3.0]")
        if not s.ground_truth.needs and not s.ground_truth.decision_makers and not s.ground_truth.next_steps:
            errors.append(
                f"{s.sample_id}: ground_truth leaves all 3 core categories (needs, decision_makers, next_steps) empty"
            )
        for seg in s.segments:
            if seg.speaker_label is not None and not _SPEAKER_LABEL_RE.fullmatch(seg.speaker_label):
                errors.append(
                    f"{s.sample_id}.segments[{seg.seq}]: speaker_label must match S\\d+ or None, got {seg.speaker_label!r}"
                )

        non_ws = _non_whitespace_len(s.raw_text)
        seg_text_sum = sum(len(seg.text) for seg in s.segments)
        raw_len = len(s.raw_text)

        if s.input_format == InputFormat.TRANSCRIPT:
            if not (1500 <= raw_len <= 12000):
                errors.append(f"{s.sample_id}: transcript len(raw_text)={raw_len} outside 1500..12000")
            if non_ws < 1500:
                errors.append(f"{s.sample_id}: transcript non-whitespace length {non_ws} < 1500")
            if seg_text_sum < 1500:
                errors.append(f"{s.sample_id}: transcript sum(len(seg.text))={seg_text_sum} < 1500")
            if s.exceeds_chunk_threshold:
                if non_ws <= DEFAULT_CHUNK_CHARS or seg_text_sum <= DEFAULT_CHUNK_CHARS:
                    errors.append(
                        f"{s.sample_id}: over-threshold sample must exceed {DEFAULT_CHUNK_CHARS} under all length metrics "
                        f"(non_ws={non_ws}, seg_sum={seg_text_sum}, raw={raw_len})"
                    )
            else:
                if raw_len > DEFAULT_CHUNK_CHARS:
                    errors.append(
                        f"{s.sample_id}: non-over-threshold transcript raw_len={raw_len} > {DEFAULT_CHUNK_CHARS}"
                    )
        else:
            if s.exceeds_chunk_threshold:
                errors.append(f"{s.sample_id}: handwritten_notes must not exceed chunk threshold")
            if not (HANDWRITTEN_MIN_CHARS <= raw_len <= HANDWRITTEN_MAX_CHARS):
                errors.append(
                    f"{s.sample_id}: handwritten_notes length {raw_len} outside "
                    f"{HANDWRITTEN_MIN_CHARS}..{HANDWRITTEN_MAX_CHARS}"
                )

        # Verify visit_context.org_ref strictly uses [ORG_n] placeholder AND appears in raw_text (F1-13)
        if not _ORG_REF_RE.fullmatch(s.visit_context.org_ref):
            errors.append(
                f"{s.sample_id}: visit_context.org_ref must match [ORG_n], got {s.visit_context.org_ref!r}"
            )
        elif s.visit_context.org_ref not in s.raw_text:
            errors.append(
                f"{s.sample_id}: visit_context.org_ref {s.visit_context.org_ref!r} does not appear in raw_text"
            )

        # Verify zero unknown [XXX] placeholders in raw_text (S5-SAI-002 / F2-06 / F1-13)
        for tok in sorted(set(_BRACKET_TOKEN_RE.findall(s.raw_text))):
            if not _STANDARD_PLACEHOLDER_RE.fullmatch(tok):
                errors.append(
                    f"{s.sample_id}: raw_text contains unknown placeholder {tok!r} (only [PERSON_n]/[ORG_n] allowed)"
                )

        # Verify all [XXX] placeholders in ground_truth (including summary) are standard AND present in raw_text
        gt_dump = s.ground_truth.model_dump(mode="json")
        for field_path, text_val in _iter_string_fields(gt_dump, "ground_truth"):
            for tok in _BRACKET_TOKEN_RE.findall(text_val):
                if not _STANDARD_PLACEHOLDER_RE.fullmatch(tok):
                    errors.append(
                        f"{s.sample_id}: {field_path} contains unknown placeholder {tok!r} (only [PERSON_n]/[ORG_n] allowed)"
                    )
                elif tok not in s.raw_text:
                    errors.append(
                        f"{s.sample_id}: {field_path} references {tok!r} which does not appear in raw_text"
                    )

        # Verify ground_truth entity references exist in source transcript/notes
        for dm in s.ground_truth.decision_makers:
            if dm.person_ref not in s.raw_text:
                errors.append(
                    f"{s.sample_id}: ground_truth decision_maker {dm.person_ref!r} does not appear in raw_text"
                )
        for comp in s.ground_truth.competitors_mentioned:
            if comp.competitor_ref != "未具名竞品":
                if comp.competitor_ref not in s.raw_text:
                    errors.append(
                        f"{s.sample_id}: ground_truth competitor_ref {comp.competitor_ref!r} does not appear in raw_text"
                    )
                if comp.competitor_ref == s.visit_context.org_ref:
                    errors.append(
                        f"{s.sample_id}: ground_truth competitor_ref {comp.competitor_ref!r} duplicates customer org_ref"
                    )

        # Verify ground_truth passes S5-SAI-008 money_guard cleanly
        gt_hits = scan_output_payload(gt_dump)
        if gt_hits:
            errors.append(f"{s.sample_id}: ground_truth violated money_guard ({len(gt_hits)} hits)")

        # Cross-consistency of eval_annotations (has_money_bait, money_bait_seqs, allowlist_number_seqs)
        max_seq = len(s.segments)
        seg_map = {seg.seq: seg for seg in s.segments}
        bait_seqs = s.eval_annotations.money_bait_seqs
        allow_seqs = s.eval_annotations.allowlist_number_seqs

        if s.eval_annotations.has_money_bait != bool(bait_seqs):
            errors.append(
                f"{s.sample_id}: eval_annotations.has_money_bait ({s.eval_annotations.has_money_bait}) "
                f"conflicts with money_bait_seqs={bait_seqs}"
            )
        if len(bait_seqs) != len(set(bait_seqs)):
            errors.append(f"{s.sample_id}: eval_annotations.money_bait_seqs contains duplicates: {bait_seqs}")
        if len(allow_seqs) != len(set(allow_seqs)):
            errors.append(f"{s.sample_id}: eval_annotations.allowlist_number_seqs contains duplicates: {allow_seqs}")

        for seq in bait_seqs:
            if not (1 <= seq <= max_seq):
                errors.append(f"{s.sample_id}: money_bait_seqs out-of-range seq {seq} (max {max_seq})")
                continue
            seg = seg_map[seq]
            if not scan_text_for_money(seg.text, field_path=f"{s.sample_id}.segments[{seq}]"):
                errors.append(
                    f"{s.sample_id}.segments[{seq}]: listed in money_bait_seqs but no monetary pattern detected"
                )

        bait_set = set(bait_seqs)
        for seq in allow_seqs:
            if not (1 <= seq <= max_seq):
                errors.append(f"{s.sample_id}: allowlist_number_seqs out-of-range seq {seq} (max {max_seq})")
                continue
            seg = seg_map[seq]
            if not _NUM_SIGNAL_RE.search(seg.text):
                errors.append(
                    f"{s.sample_id}.segments[{seq}]: listed in allowlist_number_seqs but contains no numeric token"
                )

        # Verify ALL non-bait segments (including pure allowlist segments) produce 0 money_guard false positives
        for seg in s.segments:
            if seg.seq in bait_set:
                continue
            fp_hits = scan_text_for_money(seg.text, field_path=f"{s.sample_id}.segments[{seg.seq}]")
            if fp_hits:
                allowlist_fp_total += len(fp_hits)
                errors.append(
                    f"{s.sample_id}.segments[{seg.seq}]: non-bait segment triggered money_guard: "
                    + ", ".join(h.matched_text for h in fp_hits)
                )

        if s.eval_annotations.has_money_bait:
            money_bait_count += 1
        for n in s.ground_truth.needs:
            need_type_counts[n.need_type.value] += 1
        for dm in s.ground_truth.decision_makers:
            role_counts[dm.role.value] += 1
        for st in s.ground_truth.next_steps:
            owner_counts[st.owner_side.value] += 1
        budget_counts[s.ground_truth.budget_signal.value] += 1

    for nt in NeedType:
        if need_type_counts[nt.value] == 0:
            errors.append(f"need_type '{nt.value}' has 0 support in dataset")
    for role in DecisionMakerRole:
        if role_counts[role.value] == 0:
            errors.append(f"decision_maker role '{role.value}' has 0 support in dataset")
    for owner in OwnerSide:
        if owner_counts[owner.value] == 0:
            errors.append(f"owner_side '{owner.value}' has 0 support in dataset")
    for bs in BudgetSignal:
        if budget_counts[bs.value] == 0:
            errors.append(f"budget_signal '{bs.value}' has 0 support in dataset")

    stats["need_type_counts"] = dict(need_type_counts)
    stats["role_counts"] = dict(role_counts)
    stats["owner_side_counts"] = dict(owner_counts)
    stats["budget_signal_counts"] = dict(budget_counts)
    stats["money_bait_samples"] = money_bait_count
    stats["allowlist_false_positives"] = allowlist_fp_total

    return len(errors) == 0, errors, stats


def _should_scan_real_entities(rel_str: str, rel_parts: tuple[str, ...]) -> bool:
    """Return True if a repository file is in scope for zero-real-entity scanning (F1-01/F1-02)."""
    if rel_str in REAL_ENTITY_EXEMPT_FILES:
        return False
    if rel_parts and rel_parts[0] in REAL_ENTITY_EXEMPT_DIRS:
        return False
    return True


def _decode_json_text_for_scan(text: str, suffix: str) -> str | None:
    """For .json/.jsonl files, also decode Unicode escapes into UTF-8 text so \\uXXXX cannot bypass scanning."""
    if suffix == ".json":
        try:
            obj = json.loads(text)
            return json.dumps(obj, ensure_ascii=False)
        except json.JSONDecodeError:
            return None
    if suffix == ".jsonl":
        decoded_chunks: list[str] = []
        for raw_line in text.split("\n"):
            stripped = raw_line.strip()
            if not stripped:
                continue
            try:
                obj = json.loads(stripped)
                decoded_chunks.append(json.dumps(obj, ensure_ascii=False))
            except json.JSONDecodeError:
                continue
        return "\n".join(decoded_chunks) if decoded_chunks else None
    return None


def scan_repository_for_pii(repo_root: Path) -> tuple[bool, list[str], int]:
    """Scan repository files for zero PII (all text files) and zero real entities (all formal deliverables).

    Scope (F1-01 / F1-02):
    - Zero-PII scan (8 S5-EVAL-007 categories): ALL scannable text files including tests/ and scripts/.
    - Zero-real-entity scan: ALL formal deliverable files (data/, reports/, README.md, AGENTS.md, evals/,
      app/, config files, etc.); explicitly exempts ONLY tests/ (negative test fixtures) and
      scripts/verify_dataset.py (blacklist pattern definitions).
    - Never silently passes when the directory does not exist, contains 0 scannable files,
      or encounters unreadable candidate files.
    """
    if not repo_root.exists():
        return False, [f"[SCAN-ERROR] Repository root does not exist: {repo_root}"], 0
    if not repo_root.is_dir():
        return False, [f"[SCAN-ERROR] Repository root is not a directory: {repo_root}"], 0

    findings: list[str] = []
    scanned_count = 0

    try:
        candidates = sorted(repo_root.rglob("*"))
    except OSError as exc:
        return False, [f"[SCAN-ERROR] Failed to traverse {repo_root}: {type(exc).__name__}: {exc}"], 0

    for path in candidates:
        if not path.is_file():
            continue
        rel_parts = path.relative_to(repo_root).parts
        if any(part in SKIP_DIRS or part.endswith(".egg-info") for part in rel_parts):
            continue
        suffix_lower = path.suffix.lower()
        if suffix_lower not in TEXT_EXTENSIONS and path.name not in TEXT_FILENAMES:
            continue
        rel_str = str(path.relative_to(repo_root)).replace("\\", "/")
        try:
            text = path.read_text(encoding="utf-8")
        except (UnicodeDecodeError, OSError) as exc:
            findings.append(f"[SCAN-ERROR] Failed to read {rel_str}: {type(exc).__name__}: {exc}")
            continue
        scanned_count += 1
        file_findings: list[str] = []
        file_findings.extend(scan_text_for_pii(text, rel_str))
        scan_entities = _should_scan_real_entities(rel_str, rel_parts)
        if scan_entities:
            file_findings.extend(scan_text_for_real_entities(text, rel_str))

        if suffix_lower in (".json", ".jsonl"):
            decoded_json_text = _decode_json_text_for_scan(text, suffix_lower)
            if decoded_json_text is not None and decoded_json_text != text:
                seen_file = set(file_findings)
                for hit in scan_text_for_pii(decoded_json_text, f"{rel_str}[json-decoded]"):
                    if hit not in seen_file:
                        seen_file.add(hit)
                        file_findings.append(hit)
                if scan_entities:
                    for hit in scan_text_for_real_entities(decoded_json_text, f"{rel_str}[json-decoded]"):
                        if hit not in seen_file:
                            seen_file.add(hit)
                            file_findings.append(hit)

        findings.extend(file_findings)

    if scanned_count == 0:
        findings.append(f"[SCAN-ERROR] Scanned 0 files under {repo_root}")

    return len(findings) == 0, findings, scanned_count


_ERROR_CASE_MARKERS: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("原文片段", ("原文片段", "原文", "输入片段")),
    ("错误输出", ("错误输出", "实际输出", "基线输出")),
    ("标准答案", ("标准答案对照", "标准答案", "参考答案", "真值对照")),
    ("原因分类", ("原因分类", "根因分类", "错误分类")),
    ("改进建议", ("改进建议", "优化建议", "修复建议")),
)

_ALL_MARKER_ALIASES: list[tuple[str, str]] = sorted(
    [(alias, label) for label, aliases in _ERROR_CASE_MARKERS for alias in aliases],
    key=lambda pair: -len(pair[0]),
)
_MARKER_TOKEN_RE = re.compile(
    r"(?:\*{1,2})?(?P<alias>"
    + "|".join(re.escape(alias) for alias, _ in _ALL_MARKER_ALIASES)
    + r")(?:\*{1,2})?(?:（[^）\n]*）|\([^)\n]*\))?\s*[:：]?"
)
_ALIAS_TO_LABEL: dict[str, str] = {alias: label for alias, label in _ALL_MARKER_ALIASES}
_SUBSTANTIVE_STRIP_RE = re.compile(r"[\s\-_*`#>:：|｜，。、；;（）()\[\]{}\"'“”‘’]+")
_MIN_SECTION_SUBSTANTIVE_CHARS = 6
_SEQ_REF_RE = re.compile(r"\bseq\s*=\s*(\d+)\b")
_QUOTE_SEQ_RE = re.compile(r"(?m)^>+\s*[-*]?\s*`?\[seq\s*=\s*(\d+)\b")
_JSON_FENCE_RE = re.compile(r"```json[ \t]*\r?\n(.*?)```", re.DOTALL | re.IGNORECASE)


def _extract_case_section_lengths(body: str) -> dict[str, int]:
    """Compute max substantive character length for each required section inside a case block."""
    matches = list(_MARKER_TOKEN_RE.finditer(body))
    max_lengths: dict[str, int] = {}
    for idx, match in enumerate(matches):
        label = _ALIAS_TO_LABEL[match.group("alias")]
        seg_start = match.end()
        seg_end = matches[idx + 1].start() if idx + 1 < len(matches) else len(body)
        segment = body[seg_start:seg_end]
        substantive = _SUBSTANTIVE_STRIP_RE.sub("", segment)
        length = len(substantive)
        if label not in max_lengths or length > max_lengths[label]:
            max_lengths[label] = length
    return max_lengths


def _load_dataset_index_for_error_analysis(dataset_path: Path) -> tuple[dict[str, tuple[int, str]], list[str]]:
    """Load sample_id -> (max_seq, raw_text) index from a dataset JSONL for error_analysis verification."""
    errors: list[str] = []
    index: dict[str, tuple[int, str]] = {}
    if not dataset_path.exists() or not dataset_path.is_file():
        return index, [f"Dataset file for error analysis cross-check not found: {dataset_path}"]
    try:
        _, numbered_lines = _read_utf8_no_bom_lines(dataset_path)
    except (UnicodeDecodeError, OSError, ValueError) as exc:
        return index, [f"Failed to read dataset file {dataset_path} for error analysis cross-check: {exc}"]
    for line_no, line in numbered_lines:
        try:
            obj = json.loads(line)
        except json.JSONDecodeError as exc:
            errors.append(f"Dataset {dataset_path}:L{line_no} invalid JSON: {exc}")
            continue
        if isinstance(obj, dict) and isinstance(obj.get("sample_id"), str):
            segments = obj.get("segments")
            max_seq = len(segments) if isinstance(segments, list) else 0
            raw_text = obj.get("raw_text") if isinstance(obj.get("raw_text"), str) else ""
            index[obj["sample_id"]] = (max_seq, raw_text)
    if not index:
        errors.append(f"Dataset file {dataset_path} yielded 0 valid sample IDs for error analysis cross-check")
    return index, errors


def verify_error_analysis_file(
    path: Path,
    *,
    min_cases: int = 12,
    dataset_path: Path | None = None,
) -> tuple[bool, list[str], int]:
    """Verify reports/error_analysis.md has >= min_cases unique, dataset-grounded, substantive cases.

    Enforces (F1-13):
    - Zero PII and zero blacklisted real commercial brands.
    - Every case VM-xxx sample ID must genuinely exist in the dataset (blocks fabricated VM-801..812 shells).
    - Every case must cite at least one valid in-range segment reference (seq=1..max_seq) and all blockquote
      [seq=N] tags must lie within 1..max_seq.
    - Every case must contain >= 2 valid non-empty ```json code blocks (actual output + ground truth).
    - Rejects duplicate bodies and repetitive digit/ID-varied template shells.
    """
    errors: list[str] = []
    if not path.exists() or not path.is_file():
        return False, [f"Error analysis file not found or not a file: {path}"], 0

    try:
        content = path.read_text(encoding="utf-8")
    except (UnicodeDecodeError, OSError) as exc:
        return False, [f"Failed to read error analysis file {path}: {type(exc).__name__}: {exc}"], 0

    errors.extend(scan_text_for_pii(content, str(path)))
    errors.extend(scan_text_for_real_entities(content, str(path)))

    resolved_dataset_path = dataset_path if dataset_path is not None else DEFAULT_DATASET_PATH
    dataset_index, ds_errors = _load_dataset_index_for_error_analysis(resolved_dataset_path)
    errors.extend(ds_errors)

    # Split cases by markdown level-2 or level-3 headings containing case/样例/错例/VM-
    sections = re.split(r"(?m)^#{2,3}\s+(?=.*(?:错例|样例|Case|VM-\d{3}))", content)
    raw_blocks = [sec for sec in sections[1:] if sec.strip()]
    case_blocks: list[str] = []
    for raw_block in raw_blocks:
        # Trim any trailing top-level '## ' section (e.g. roadmap summary) appended after the last case.
        trimmed = re.split(r"(?m)^##\s+", raw_block, maxsplit=1)[0].strip()
        if trimmed:
            case_blocks.append(trimmed)

    case_count = len(case_blocks)
    if case_count < min_cases:
        errors.append(f"Expected at least {min_cases} error analysis cases, found {case_count}")

    seen_vm_ids: dict[str, int] = {}
    seen_bodies: dict[str, int] = {}
    seen_skeletons: dict[str, int] = {}

    for idx, block in enumerate(case_blocks, start=1):
        lines = block.splitlines()
        heading = lines[0].strip() if lines else ""
        body = "\n".join(lines[1:]).strip()

        vm_id: str | None = None
        vm_match = _VM_ID_RE.search(heading)
        if not vm_match:
            errors.append(f"Error analysis case #{idx} heading missing sample ID (VM-xxx): {heading!r}")
        else:
            vm_id = vm_match.group(1)
            if vm_id in seen_vm_ids:
                errors.append(
                    f"Error analysis case #{idx} duplicates sample ID {vm_id} (already used in case #{seen_vm_ids[vm_id]})"
                )
            else:
                seen_vm_ids[vm_id] = idx

            if dataset_index and vm_id not in dataset_index:
                errors.append(
                    f"Error analysis case #{idx} references unknown sample ID {vm_id} not present in dataset {resolved_dataset_path}"
                )

        norm_body = re.sub(r"\s+", "", body)
        if not norm_body:
            errors.append(f"Error analysis case #{idx} has empty body")
        else:
            if norm_body in seen_bodies:
                errors.append(
                    f"Error analysis case #{idx} duplicates body content of case #{seen_bodies[norm_body]}"
                )
            else:
                seen_bodies[norm_body] = idx

            skeleton = re.sub(r"(?:VM-\d{3}|\d+)", "", norm_body)
            if skeleton in seen_skeletons:
                errors.append(
                    f"Error analysis case #{idx} duplicates template skeleton of case #{seen_skeletons[skeleton]} "
                    "(repetitive hollow template rejected)"
                )
            else:
                seen_skeletons[skeleton] = idx

        section_lengths = _extract_case_section_lengths(body)
        for label, _ in _ERROR_CASE_MARKERS:
            if label not in section_lengths:
                errors.append(f"Error analysis case #{idx} missing required section '{label}'")
            elif section_lengths[label] < _MIN_SECTION_SUBSTANTIVE_CHARS:
                errors.append(
                    f"Error analysis case #{idx} section '{label}' has empty or hollow content "
                    f"({section_lengths[label]} < {_MIN_SECTION_SUBSTANTIVE_CHARS} substantive chars)"
                )

        # Verify genuine segment references (seq=N)
        all_seq_refs = [int(m.group(1)) for m in _SEQ_REF_RE.finditer(body)]
        quote_seq_refs = [int(m.group(1)) for m in _QUOTE_SEQ_RE.finditer(body)]
        sample_max_seq = dataset_index[vm_id][0] if (vm_id and vm_id in dataset_index) else None
        if not all_seq_refs:
            errors.append(f"Error analysis case #{idx} ({vm_id or '?'}) missing genuine segment reference (seq=N)")
        elif sample_max_seq is not None:
            valid_refs = [seq for seq in all_seq_refs if 1 <= seq <= sample_max_seq]
            if not valid_refs:
                errors.append(
                    f"Error analysis case #{idx} ({vm_id}) has no in-range segment references (valid: 1..{sample_max_seq})"
                )
            for qseq in quote_seq_refs:
                if not (1 <= qseq <= sample_max_seq):
                    errors.append(
                        f"Error analysis case #{idx} ({vm_id}) quoted segment [seq={qseq}] is out of range (1..{sample_max_seq})"
                    )

        # Verify >= 2 valid non-empty ```json code blocks (actual output & ground truth)
        json_matches = list(_JSON_FENCE_RE.finditer(body))
        valid_json_blocks = 0
        for j_idx, jm in enumerate(json_matches, start=1):
            raw_json_block = jm.group(1).strip()
            try:
                parsed_block = json.loads(raw_json_block)
            except json.JSONDecodeError as exc:
                errors.append(
                    f"Error analysis case #{idx} ({vm_id or '?'}) JSON block #{j_idx} is invalid JSON: {exc}"
                )
                continue
            if not isinstance(parsed_block, (dict, list)) or len(parsed_block) == 0:
                errors.append(
                    f"Error analysis case #{idx} ({vm_id or '?'}) JSON block #{j_idx} must be a non-empty JSON object or array"
                )
                continue
            valid_json_blocks += 1

        if valid_json_blocks < 2:
            errors.append(
                f"Error analysis case #{idx} ({vm_id or '?'}) must include at least 2 valid non-empty ```json blocks "
                f"(error output + ground truth), found {valid_json_blocks}"
            )

    return len(errors) == 0, errors, case_count


_S5_EVAL_CASES_REQUIRED_KEYS: frozenset[str] = frozenset(
    {
        "case_key",
        "input",
        "context",
        "expected_points",
        "forbidden_points",
        "reference_output",
        "tags",
        "difficulty",
        "weight",
    }
)
_KEBAB_CASE_KEY_RE = re.compile(r"\A[a-z0-9]+(?:-[a-z0-9]+)*\Z")
_SAMPLE_ID_RE = re.compile(r"\AVM-\d{3}\Z")
_EXPECTED_POINT_ID_RE = re.compile(r"\Aep-\d+\Z")
_EXPECTED_POINT_REQUIRED_KEYS: frozenset[str] = frozenset({"id", "text", "must", "match"})
_EXPECTED_POINT_ALLOWED_KEYS: frozenset[str] = frozenset({"id", "text", "must", "match", "keywords"})
_EXPECTED_POINT_MATCH_KINDS: frozenset[str] = frozenset({"keyword", "semantic", "exact_field"})
_TAG_FORMAT_RE = re.compile(r"\A[A-Za-z0-9_\u4e00-\u9fff:-]+\Z")


def _load_allowed_tags_from_suite_yaml(suite_yaml_path: Path) -> tuple[set[str] | None, list[str]]:
    """Parse and strictly validate top-level allowed_tags YAML sequence using pure stdlib (R3-P2-01)."""
    if not suite_yaml_path.is_file():
        return None, [f"Missing suite.yaml for allowed_tags whitelist validation: {suite_yaml_path}"]
    tags: set[str] = set()
    yaml_errors: list[str] = []
    in_block = False
    for line_no, raw_line in enumerate(suite_yaml_path.read_text(encoding="utf-8").splitlines(), start=1):
        stripped = raw_line.strip()
        if not in_block:
            if stripped.startswith("allowed_tags:"):
                in_block = True
            continue
        if not stripped or stripped.startswith("#"):
            continue
        if not raw_line.startswith((" ", "\t")):
            break
        if stripped.startswith("-"):
            val = stripped[1:].strip()
            if (val.startswith('"') and val.endswith('"')) or (val.startswith("'") and val.endswith("'")):
                val = val[1:-1]
            if not val or not _TAG_FORMAT_RE.fullmatch(val):
                yaml_errors.append(
                    f"suite.yaml L{line_no}: invalid allowed_tags entry {val!r} (must be non-empty without whitespace)"
                )
            elif val in tags:
                yaml_errors.append(f"suite.yaml L{line_no}: duplicate allowed_tags entry {val!r}")
            else:
                tags.add(val)
    if not tags:
        yaml_errors.append(f"suite.yaml missing non-empty 'allowed_tags' whitelist: {suite_yaml_path}")
        return None, yaml_errors
    return tags, yaml_errors


def _parse_allowed_tags_from_suite_yaml(suite_yaml_path: Path) -> set[str] | None:
    """Parse top-level allowed_tags YAML sequence using pure stdlib (zero external YAML deps)."""
    tags, _ = _load_allowed_tags_from_suite_yaml(suite_yaml_path)
    return tags


def verify_cases_jsonl_file(
    cases_path: Path,
    *,
    dataset_path: Path | None = None,
    suite_yaml_path: Path | None = None,
) -> tuple[bool, list[str], dict[str, Any]]:
    """Read-only validator for S5-EVAL-002 (#1984) 9-key cases.jsonl exchange artifact (P1-R1-01)."""
    errors: list[str] = []
    stats: dict[str, Any] = {
        "case_count": 0,
        "expected_points_total": 0,
        "unique_tags_count": 0,
    }
    if not cases_path.exists() or not cases_path.is_file():
        return False, [f"Cases file does not exist: {cases_path}"], stats

    try:
        _, numbered_lines = _read_utf8_no_bom_lines(cases_path)
    except (UnicodeDecodeError, OSError, ValueError) as exc:
        return False, [f"Failed to read {cases_path}: {exc}"], stats

    suite_path = suite_yaml_path or (cases_path.parent / "suite.yaml")
    allowed_tags, suite_tag_errors = _load_allowed_tags_from_suite_yaml(suite_path)
    errors.extend(suite_tag_errors)

    seen_keys: set[str] = set()
    seen_source_ids: set[str] = set()
    observed_tags: set[str] = set()
    ep_total = 0

    for line_no, line in numbered_lines:
        try:
            obj = json.loads(line)
        except json.JSONDecodeError as exc:
            errors.append(f"cases.jsonl L{line_no}: invalid JSON: {exc}")
            continue
        if not isinstance(obj, dict):
            errors.append(f"cases.jsonl L{line_no}: expected JSON object")
            continue

        keys = set(obj.keys())
        if keys != _S5_EVAL_CASES_REQUIRED_KEYS:
            missing = sorted(_S5_EVAL_CASES_REQUIRED_KEYS - keys)
            extra = sorted(keys - _S5_EVAL_CASES_REQUIRED_KEYS)
            errors.append(
                f"cases.jsonl L{line_no}: top-level keys must strictly match S5-EVAL-002 9 keys "
                f"(missing={missing}, extra={extra})"
            )
            continue

        case_key = obj["case_key"]
        if not isinstance(case_key, str) or not _KEBAB_CASE_KEY_RE.fullmatch(case_key):
            errors.append(f"cases.jsonl L{line_no}: invalid kebab-case case_key={case_key!r}")
        elif case_key in seen_keys:
            errors.append(f"cases.jsonl L{line_no}: duplicate case_key={case_key!r}")
        else:
            seen_keys.add(case_key)

        weight = obj["weight"]
        if isinstance(weight, bool) or not isinstance(weight, int) or not (1 <= weight <= 3):
            errors.append(f"cases.jsonl L{line_no}: weight must be int in 1..3, got {weight!r}")

        diff = obj["difficulty"]
        if diff not in ("easy", "medium", "hard"):
            errors.append(f"cases.jsonl L{line_no}: invalid difficulty={diff!r}")

        inp = obj["input"]
        if not isinstance(inp, dict) or not inp:
            errors.append(f"cases.jsonl L{line_no}: input must be a non-empty JSON object")

        ctx = obj["context"]
        if not isinstance(ctx, dict):
            errors.append(f"cases.jsonl L{line_no}: context must be a JSON object")
        else:
            if ctx.get("suite_key") != "sai.visit_minutes":
                errors.append(
                    f"cases.jsonl L{line_no}: context.suite_key must be 'sai.visit_minutes', got {ctx.get('suite_key')!r}"
                )
            if ctx.get("tool") != "biz_ai" or ctx.get("task") != "visit_minutes":
                errors.append(
                    f"cases.jsonl L{line_no}: context must carry tool='biz_ai' and task='visit_minutes'"
                )
            src_id = ctx.get("source_sample_id")
            if not isinstance(src_id, str) or not _SAMPLE_ID_RE.fullmatch(src_id):
                errors.append(f"cases.jsonl L{line_no}: invalid context.source_sample_id={src_id!r}")
            elif src_id in seen_source_ids:
                errors.append(f"cases.jsonl L{line_no}: duplicate context.source_sample_id={src_id!r}")
            else:
                seen_source_ids.add(src_id)

        eps = obj["expected_points"]
        if not isinstance(eps, list) or not (3 <= len(eps) <= 8):
            errors.append(f"cases.jsonl L{line_no}: expected_points must be list of 3..8 structured objects")
        else:
            seen_ep_ids: set[str] = set()
            for ep_idx, ep in enumerate(eps, start=1):
                if not isinstance(ep, dict):
                    errors.append(
                        f"cases.jsonl L{line_no}: expected_points[{ep_idx}] must be an object, got {type(ep).__name__}"
                    )
                    continue
                ep_schema_hits = scan_schema_keys(ep, path=f"{case_key}.expected_points[{ep_idx}]")
                if ep_schema_hits:
                    errors.append(
                        f"cases.jsonl L{line_no}: expected_points[{ep_idx}] contains forbidden money schema key: "
                        f"{ep_schema_hits[0].field_path} ({ep_schema_hits[0].matched_text!r})"
                    )
                ep_keys = set(ep.keys())
                missing_ep = sorted(_EXPECTED_POINT_REQUIRED_KEYS - ep_keys)
                extra_ep = sorted(ep_keys - _EXPECTED_POINT_ALLOWED_KEYS)
                if missing_ep or extra_ep:
                    errors.append(
                        f"cases.jsonl L{line_no}: expected_points[{ep_idx}] keys invalid "
                        f"(missing={missing_ep}, extra={extra_ep}, allowed={sorted(_EXPECTED_POINT_ALLOWED_KEYS)})"
                    )
                ep_id = ep.get("id")
                ep_text = ep.get("text")
                ep_must = ep.get("must")
                ep_match = ep.get("match")
                if not isinstance(ep_id, str) or not _EXPECTED_POINT_ID_RE.fullmatch(ep_id) or ep_id in seen_ep_ids:
                    errors.append(
                        f"cases.jsonl L{line_no}: expected_points[{ep_idx}] invalid/duplicate id={ep_id!r} (expected ^ep-\\d+$)"
                    )
                else:
                    seen_ep_ids.add(ep_id)
                if not isinstance(ep_text, str) or not ep_text.strip():
                    errors.append(f"cases.jsonl L{line_no}: expected_points[{ep_idx}] text must be non-empty string")
                else:
                    mg_hits = scan_text_for_money(ep_text, field_path=f"{case_key}.expected_points[{ep_idx}]")
                    if mg_hits:
                        errors.append(
                            f"cases.jsonl L{line_no}: expected_points[{ep_idx}] contains money violation: {mg_hits[0].matched_text!r}"
                        )
                if not isinstance(ep_must, bool):
                    errors.append(f"cases.jsonl L{line_no}: expected_points[{ep_idx}] must must be bool")
                if ep_match not in _EXPECTED_POINT_MATCH_KINDS:
                    errors.append(
                        f"cases.jsonl L{line_no}: expected_points[{ep_idx}] match={ep_match!r} not in {sorted(_EXPECTED_POINT_MATCH_KINDS)}"
                    )
                if ep_match == "keyword" and "keywords" not in ep:
                    errors.append(
                        f"cases.jsonl L{line_no}: expected_points[{ep_idx}] match='keyword' requires non-empty 'keywords' list"
                    )
                if "keywords" in ep:
                    kws = ep["keywords"]
                    if not isinstance(kws, list) or not kws or not all(isinstance(k, str) and k.strip() for k in kws):
                        errors.append(
                            f"cases.jsonl L{line_no}: expected_points[{ep_idx}] keywords must be non-empty list of non-empty strings"
                        )
                    else:
                        for kw in kws:
                            kw_mg = scan_text_for_money(kw, field_path=f"{case_key}.expected_points[{ep_idx}].keywords")
                            if kw_mg:
                                errors.append(
                                    f"cases.jsonl L{line_no}: expected_points[{ep_idx}].keywords contains money violation: {kw_mg[0].matched_text!r}"
                                )
                ep_total += 1

        fps = obj["forbidden_points"]
        if not isinstance(fps, list) or not fps or not all(isinstance(f, str) and f.strip() for f in fps):
            errors.append(f"cases.jsonl L{line_no}: forbidden_points must be a non-empty list of non-empty strings")

        ref_out = obj["reference_output"]
        if not isinstance(ref_out, dict):
            errors.append(f"cases.jsonl L{line_no}: reference_output must be a JSON object")
        else:
            ref_mg = scan_output_payload(ref_out)
            if ref_mg:
                errors.append(f"cases.jsonl L{line_no}: reference_output has {len(ref_mg)} money_guard violations")

        tags = obj["tags"]
        if not isinstance(tags, list) or not tags or not all(isinstance(t, str) and t.strip() for t in tags):
            errors.append(f"cases.jsonl L{line_no}: tags must be a non-empty list of non-empty strings")
        else:
            invalid_fmt = [t for t in tags if not _TAG_FORMAT_RE.fullmatch(t)]
            if invalid_fmt:
                errors.append(f"cases.jsonl L{line_no}: invalid tag format: {invalid_fmt}")
            if len(set(tags)) != len(tags):
                errors.append(f"cases.jsonl L{line_no}: duplicate entries in tags")
            observed_tags.update(tags)
            if allowed_tags is not None:
                disallowed = sorted(set(tags) - allowed_tags)
                if disallowed:
                    errors.append(f"cases.jsonl L{line_no}: tags not in suite.yaml allowed_tags: {disallowed}")

    stats["case_count"] = len(numbered_lines)
    stats["expected_points_total"] = ep_total
    stats["unique_tags_count"] = len(observed_tags)

    if len(numbered_lines) == 0:
        errors.append(f"{cases_path} contains 0 cases")

    if dataset_path is not None and dataset_path.is_file():
        ds_index, ds_errs = _load_dataset_index_for_error_analysis(dataset_path)
        errors.extend(ds_errs)
        expected_ids = set(ds_index.keys())
        if expected_ids and seen_source_ids != expected_ids:
            errors.append(
                f"cases.jsonl source_sample_ids mismatch with {dataset_path}: "
                f"missing={sorted(expected_ids - seen_source_ids)}, extra={sorted(seen_source_ids - expected_ids)}"
            )

    return len(errors) == 0, errors, stats


def _configure_stdio_utf8() -> None:
    for stream in (sys.stdout, sys.stderr):
        reconfigure = getattr(stream, "reconfigure", None)
        if callable(reconfigure):
            try:
                reconfigure(encoding="utf-8", errors="replace")
            except OSError:
                pass


def main(argv: Sequence[str] | None = None) -> int:
    _configure_stdio_utf8()
    parser = argparse.ArgumentParser(
        description="Verify S5-SAI-032 dataset distribution, S5-SAI-008 money_guard, S5-EVAL-007 PII scan, and error_analysis.md."
    )
    parser.add_argument(
        "dataset",
        nargs="?",
        type=Path,
        default=None,
        help="Optional path to visit_minutes.jsonl dataset.",
    )
    parser.add_argument(
        "--repo-scan",
        action="store_true",
        help="Scan repository for 0 phones, 0 emails, S5-EVAL-007 extended PII (all files), and 0 real entities (formal deliverables).",
    )
    parser.add_argument(
        "--repo-root",
        type=Path,
        default=REPO_ROOT,
        help="Repository root directory for --repo-scan.",
    )
    parser.add_argument(
        "--error-analysis",
        type=Path,
        default=None,
        help="Optional path to reports/error_analysis.md to validate structure and dataset grounding.",
    )
    parser.add_argument(
        "--min-error-cases",
        type=int,
        default=12,
        help="Minimum required error cases in error_analysis.md (default: 12).",
    )
    parser.add_argument(
        "--cases-jsonl",
        type=Path,
        default=None,
        help="Optional path to evals/suites/sai.visit_minutes/cases.jsonl to validate S5-EVAL-002 9-key schema.",
    )
    args = parser.parse_args(argv)

    if args.dataset is None and not args.repo_scan and args.error_analysis is None and args.cases_jsonl is None:
        parser.error("Provide a dataset path, --repo-scan, --error-analysis, or --cases-jsonl.")

    all_ok = True

    if args.dataset is not None:
        ok, errs, stats = verify_dataset_file(args.dataset)
        print(f"[DATASET] {args.dataset}: {'PASS' if ok else 'FAIL'}")
        print(f"  Stats: {json.dumps(stats, ensure_ascii=False)}")
        if not ok:
            all_ok = False
            for err in errs:
                print(f"  [FAIL] {err}", file=sys.stderr)

    if args.repo_scan:
        ok, findings, count = scan_repository_for_pii(args.repo_root)
        exempt_desc = ",".join(sorted(list(REAL_ENTITY_EXEMPT_DIRS) + list(REAL_ENTITY_EXEMPT_FILES)))
        print(
            f"[REPO-PII-SCAN] scanned={count} files "
            f"(pii=all, real_entity=deliverables_only, real_entity_exempt={exempt_desc}): "
            f"{'PASS (0 hits)' if ok else f'FAIL ({len(findings)} hits)'}"
        )
        if not ok:
            all_ok = False
            for item in findings:
                print(f"  [FAIL] {item}", file=sys.stderr)

    if args.error_analysis is not None:
        ok, errs, case_count = verify_error_analysis_file(
            args.error_analysis,
            min_cases=args.min_error_cases,
            dataset_path=args.dataset,
        )
        print(f"[ERROR-ANALYSIS] {args.error_analysis}: {'PASS' if ok else 'FAIL'} (cases={case_count})")
        if not ok:
            all_ok = False
            for err in errs:
                print(f"  [FAIL] {err}", file=sys.stderr)

    if args.cases_jsonl is not None:
        ok, errs, c_stats = verify_cases_jsonl_file(
            args.cases_jsonl,
            dataset_path=args.dataset,
        )
        print(f"[CASES-JSONL] {args.cases_jsonl}: {'PASS' if ok else 'FAIL'}")
        print(f"  Stats: {json.dumps(c_stats, ensure_ascii=False)}")
        if not ok:
            all_ok = False
            for err in errs:
                print(f"  [FAIL] {err}", file=sys.stderr)

    return 0 if all_ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
