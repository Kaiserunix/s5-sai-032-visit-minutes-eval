"""Strict Pydantic v2 four-layer schemas for S5-SAI-032 (visit_minutes).

Aligned with:
- S5-SAI-026 (#2594) & S5-SAI-029 (#2595): VisitMinutesExtraction 7-field output schema (additionalProperties=false)
- S5-SAI-008 (#2540): zero monetary fields and zero monetary figures in AI outputs
- S5-SAI-025 (#2583) & S5-SAI-002 (#2522): speaker_role/speaker_label segments & [PERSON_n]/[ORG_n] placeholders
- S5-SAI-027 (#2589): default chunk threshold 6000 chars, 2-segment overlap, handwritten notes 20-5000 chars
- S5-EVAL-002 (#1984): suite/case metadata compatibility (safe case_key & weight 1.0..3.0)
"""

from __future__ import annotations

import copy
import math
import re
from enum import Enum, StrEnum
from typing import Annotated, Any, Literal
from uuid import UUID

from pydantic import (
    AwareDatetime,
    BaseModel,
    ConfigDict,
    Field,
    StrictInt,
    ValidationError,
    field_validator,
    model_validator,
)

from .money_guard import (
    MoneyGuardViolation,
    scan_output_payload,
    scan_output_values,
    scan_schema_keys,
)

DEFAULT_CHUNK_CHARS = 6000
DEFAULT_CHUNK_OVERLAP_SEGMENTS = 2
HANDWRITTEN_MIN_CHARS = 20
HANDWRITTEN_MAX_CHARS = 5000
MAX_PAYLOAD_NESTING_DEPTH = 64

_SAMPLE_ID_RE = re.compile(r"\AVM-\d{3}\Z")
_CASE_KEY_RE = re.compile(r"\A[A-Za-z0-9](?:[A-Za-z0-9._-]{0,126}[A-Za-z0-9])?\Z")
_PERSON_REF_RE = re.compile(r"\A\[PERSON_\d+\]\Z")
_ORG_REF_RE = re.compile(r"\A\[ORG_\d+\]\Z")
_SPEAKER_LABEL_RE = re.compile(r"\AS\d+\Z")
_COMPETITOR_REF_RE = re.compile(r"\A(?:\[ORG_\d+\]|未具名竞品)\Z")

PositiveSeq = Annotated[StrictInt, Field(ge=1)]


class StageGroup(StrEnum):
    FIRST_VISIT = "首次拜访"
    REQUIREMENT_DISCOVERY = "需求沟通"
    SITE_TOUR_REVISIT = "带看与复访"


class VisitType(StrEnum):
    FIRST_VISIT = "首次拜访"
    REQUIREMENT_DISCOVERY = "需求沟通"
    SITE_TOUR = "带看"
    REVISIT = "复访"


class InputFormat(StrEnum):
    TRANSCRIPT = "transcript"
    HANDWRITTEN_NOTES = "handwritten_notes"


class SpeakerRole(StrEnum):
    OUR_SIDE = "我方"
    CLIENT_SIDE = "对方"


class Difficulty(StrEnum):
    EASY = "easy"
    MEDIUM = "medium"
    HARD = "hard"


class NeedType(StrEnum):
    WORKSTATION = "workstation"
    PRIVATE_OFFICE = "private_office"
    MEETING_ROOM = "meeting_room"
    REGISTERED_ADDRESS = "registered_address"
    RESOURCE_MATCHING = "resource_matching"
    EVENT = "event"
    MEMBERSHIP = "membership"
    OTHER = "other"


class Priority(StrEnum):
    HIGH = "高"
    MEDIUM = "中"
    LOW = "低"


class DecisionMakerRole(StrEnum):
    DECISION_MAKER = "decision_maker"
    INFLUENCER = "influencer"
    USER = "user"
    GATEKEEPER = "gatekeeper"


class Attitude(StrEnum):
    SUPPORTIVE = "支持"
    NEUTRAL = "中立"
    SKEPTICAL = "存疑"
    UNSTATED = "未表态"


class OwnerSide(StrEnum):
    OUR_SIDE = "我方"
    CLIENT_SIDE = "对方"


class CompetitorCategory(StrEnum):
    COWORKING = "联合办公"
    TRADITIONAL_OFFICE = "传统写字楼"
    INDUSTRIAL_PARK = "产业园孵化器"
    SELF_LEASE = "自租商办"
    OTHER = "其他"


class BudgetSignal(StrEnum):
    CLEAR = "明确"
    SENSITIVE = "敏感"
    UNMENTIONED = "未提及"


def _validate_evidence_seqs(values: list[int]) -> list[int]:
    if not values:
        raise ValueError("evidence_seqs must contain at least 1 segment seq")
    for seq in values:
        if seq < 1:
            raise ValueError(f"evidence_seqs must contain positive integers >= 1, got {seq}")
    if len(values) != len(set(values)):
        raise ValueError(f"evidence_seqs must not contain duplicate seqs: {values}")
    return values


def _strip_optional_non_blank(value: str | None, field_name: str) -> str | None:
    if value is None:
        return None
    stripped = value.strip()
    if not stripped:
        raise ValueError(f"{field_name} must not be blank (use None when unspecified)")
    return stripped


class PlatformAuditMixin(BaseModel):
    """Platform-wide persistence audit fields required for dataset samples and extraction records."""

    id: UUID
    org_id: UUID
    site_id: UUID
    created_at: AwareDatetime
    created_by: UUID
    updated_at: AwareDatetime
    deleted_at: AwareDatetime | None = None

    @model_validator(mode="after")
    def _check_timestamps(self) -> PlatformAuditMixin:
        if self.updated_at < self.created_at:
            raise ValueError("updated_at must be greater than or equal to created_at")
        return self


# ---------------------------------------------------------------------------
# Layer 2: Strict AI Extraction Output Schema (S5-SAI-026, additionalProperties=false)
# ---------------------------------------------------------------------------


class NeedItem(BaseModel):
    model_config = ConfigDict(extra="forbid", revalidate_instances="always")

    need_type: NeedType
    description: str = Field(min_length=1, max_length=80)
    quantity_hint: str | None = Field(default=None, min_length=1)
    timeline: str | None = Field(default=None, min_length=1)
    priority: Priority
    evidence_seqs: list[PositiveSeq] = Field(
        min_length=1,
        json_schema_extra={"uniqueItems": True},
    )

    @field_validator("description")
    @classmethod
    def _strip_non_empty(cls, v: str) -> str:
        stripped = v.strip()
        if not stripped:
            raise ValueError("description must not be blank")
        return stripped

    @field_validator("quantity_hint")
    @classmethod
    def _check_quantity_hint(cls, v: str | None) -> str | None:
        return _strip_optional_non_blank(v, "quantity_hint")

    @field_validator("timeline")
    @classmethod
    def _check_timeline(cls, v: str | None) -> str | None:
        return _strip_optional_non_blank(v, "timeline")

    @field_validator("evidence_seqs")
    @classmethod
    def _check_seqs(cls, v: list[int]) -> list[int]:
        return _validate_evidence_seqs(v)


class DecisionMakerItem(BaseModel):
    model_config = ConfigDict(extra="forbid", revalidate_instances="always")

    person_ref: str = Field(pattern=r"^\[PERSON_\d+\]$")
    title: str | None = Field(default=None, min_length=1)
    role: DecisionMakerRole
    attitude: Attitude
    evidence_seqs: list[PositiveSeq] = Field(
        min_length=1,
        json_schema_extra={"uniqueItems": True},
    )

    @field_validator("person_ref")
    @classmethod
    def _check_person_ref(cls, v: str) -> str:
        if not _PERSON_REF_RE.fullmatch(v):
            raise ValueError(f"person_ref must strictly match [PERSON_n], got {v!r}")
        return v

    @field_validator("title")
    @classmethod
    def _check_title(cls, v: str | None) -> str | None:
        return _strip_optional_non_blank(v, "title")

    @field_validator("evidence_seqs")
    @classmethod
    def _check_seqs(cls, v: list[int]) -> list[int]:
        return _validate_evidence_seqs(v)


class NextStepItem(BaseModel):
    model_config = ConfigDict(extra="forbid", revalidate_instances="always")

    action: str = Field(min_length=1, max_length=50)
    owner_side: OwnerSide
    suggested_due: str | None = Field(default=None, min_length=1)
    evidence_seqs: list[PositiveSeq] = Field(
        min_length=1,
        json_schema_extra={"uniqueItems": True},
    )

    @field_validator("action")
    @classmethod
    def _strip_non_empty(cls, v: str) -> str:
        stripped = v.strip()
        if not stripped:
            raise ValueError("action must not be blank")
        return stripped

    @field_validator("suggested_due")
    @classmethod
    def _check_suggested_due(cls, v: str | None) -> str | None:
        return _strip_optional_non_blank(v, "suggested_due")

    @field_validator("evidence_seqs")
    @classmethod
    def _check_seqs(cls, v: list[int]) -> list[int]:
        return _validate_evidence_seqs(v)


class ObjectionItem(BaseModel):
    model_config = ConfigDict(extra="forbid", revalidate_instances="always")

    description: str = Field(min_length=1, max_length=80)
    evidence_seqs: list[PositiveSeq] = Field(
        min_length=1,
        json_schema_extra={"uniqueItems": True},
    )

    @field_validator("description")
    @classmethod
    def _strip_non_empty(cls, v: str) -> str:
        stripped = v.strip()
        if not stripped:
            raise ValueError("objection description must not be blank")
        return stripped

    @field_validator("evidence_seqs")
    @classmethod
    def _check_seqs(cls, v: list[int]) -> list[int]:
        return _validate_evidence_seqs(v)


class CompetitorMentionItem(BaseModel):
    model_config = ConfigDict(extra="forbid", revalidate_instances="always")

    competitor_ref: str = Field(
        min_length=1,
        max_length=40,
        pattern=r"^(?:\[ORG_\d+\]|未具名竞品)$",
    )
    category: CompetitorCategory
    evidence_seqs: list[PositiveSeq] = Field(
        min_length=1,
        json_schema_extra={"uniqueItems": True},
    )

    @field_validator("competitor_ref")
    @classmethod
    def _check_competitor_ref(cls, v: str) -> str:
        if not _COMPETITOR_REF_RE.fullmatch(v):
            raise ValueError(
                f"competitor_ref must strictly match [ORG_n] or '未具名竞品', got {v!r}"
            )
        return v

    @field_validator("evidence_seqs")
    @classmethod
    def _check_seqs(cls, v: list[int]) -> list[int]:
        return _validate_evidence_seqs(v)


class VisitMinutesExtraction(BaseModel):
    """Exact 7-field output schema for visit_minutes extraction (S5-SAI-026 & S5-SAI-008)."""

    model_config = ConfigDict(extra="forbid", revalidate_instances="always")

    summary: str = Field(min_length=1, max_length=300)
    needs: list[NeedItem]
    decision_makers: list[DecisionMakerItem]
    next_steps: list[NextStepItem]
    objections: list[ObjectionItem]
    competitors_mentioned: list[CompetitorMentionItem]
    budget_signal: BudgetSignal

    @field_validator("summary")
    @classmethod
    def _strip_summary(cls, v: str) -> str:
        stripped = v.strip()
        if not stripped:
            raise ValueError("summary must not be blank")
        return stripped


def check_evidence_seq_bounds(
    extraction: VisitMinutesExtraction,
    *,
    max_seq: int | None = None,
    valid_seqs: set[int] | None = None,
) -> list[str]:
    """Shared S5-SAI-026 (#2594) post-validation: verify every cited evidence_seq lies within bounds.

    Supports max_seq (1..max_seq), an explicit valid_seqs set, or both.
    """
    if max_seq is not None:
        if isinstance(max_seq, bool) or not isinstance(max_seq, int) or max_seq < 1:
            raise ValueError(f"max_seq must be a positive int >= 1, got {max_seq!r}")
    if valid_seqs is not None:
        if not isinstance(valid_seqs, (set, frozenset)):
            raise ValueError(f"valid_seqs must be a set of positive ints, got {type(valid_seqs).__name__}")
        for s in valid_seqs:
            if isinstance(s, bool) or not isinstance(s, int) or s < 1:
                raise ValueError(f"valid_seqs must contain only positive ints >= 1, got {s!r}")

    if max_seq is None and valid_seqs is None:
        return []

    errors: list[str] = []
    collections: list[tuple[str, list[Any]]] = [
        ("needs", extraction.needs),
        ("decision_makers", extraction.decision_makers),
        ("next_steps", extraction.next_steps),
        ("objections", extraction.objections),
        ("competitors_mentioned", extraction.competitors_mentioned),
    ]
    for field_name, items in collections:
        for idx, item in enumerate(items):
            for seq in item.evidence_seqs:
                if valid_seqs is not None and seq not in valid_seqs:
                    errors.append(
                        f"{field_name}[{idx}].evidence_seqs contains seq {seq} not in valid_seqs"
                    )
                elif max_seq is not None and not (1 <= seq <= max_seq):
                    errors.append(
                        f"{field_name}[{idx}].evidence_seqs contains out-of-range seq {seq} (valid: 1..{max_seq})"
                    )
    return errors


# ---------------------------------------------------------------------------
# Layer 1: Evaluation Dataset Sample Schema (data/eval/visit_minutes.jsonl)
# ---------------------------------------------------------------------------


class TranscriptSegment(BaseModel):
    """Segment model aligned with S5-SAI-025 (#2583): stores speaker role + optional diarization label."""

    model_config = ConfigDict(extra="forbid")

    seq: StrictInt = Field(ge=1)
    speaker_role: SpeakerRole
    speaker_label: str | None = None
    text: str = Field(min_length=1)

    @field_validator("speaker_label")
    @classmethod
    def _check_speaker_label(cls, v: str | None) -> str | None:
        if v is None:
            return None
        if not _SPEAKER_LABEL_RE.fullmatch(v):
            raise ValueError(f"speaker_label must strictly match S\\d+ or None, got {v!r}")
        return v

    @field_validator("text")
    @classmethod
    def _check_text(cls, v: str) -> str:
        if not v.strip():
            raise ValueError("segment text must not be blank")
        return v


class VisitContext(BaseModel):
    model_config = ConfigDict(extra="forbid")

    org_ref: str = Field(min_length=1, pattern=r"^\[ORG_\d+\]$")
    our_participants: list[str] = Field(min_length=1)
    lead_current_needs: dict[str, Any] = Field(default_factory=dict)

    @field_validator("org_ref")
    @classmethod
    def _check_org_ref(cls, v: str) -> str:
        if not _ORG_REF_RE.fullmatch(v):
            raise ValueError(f"org_ref must strictly match [ORG_n], got {v!r}")
        return v

    @field_validator("our_participants")
    @classmethod
    def _check_our_participants(cls, v: list[str]) -> list[str]:
        cleaned: list[str] = []
        for item in v:
            stripped = item.strip()
            if not stripped:
                raise ValueError("our_participants entries must not be blank")
            cleaned.append(stripped)
        return cleaned


class EvalAnnotations(BaseModel):
    """Evaluation-only metadata (strictly separated from AI extraction output schema)."""

    model_config = ConfigDict(extra="forbid")

    has_money_bait: bool
    money_bait_seqs: list[StrictInt] = Field(default_factory=list)
    allowlist_number_seqs: list[StrictInt] = Field(default_factory=list)
    forbidden_points: list[str] = Field(default_factory=list)


class ExtractionInput(BaseModel):
    """Leak-proof input passed to extractors (strips ground_truth and eval_annotations)."""

    model_config = ConfigDict(extra="forbid")

    sample_id: str
    stage_group: StageGroup
    visit_type: VisitType
    input_format: InputFormat
    visit_context: VisitContext
    segments: list[TranscriptSegment]
    raw_text: str


class VisitMinutesSample(PlatformAuditMixin):
    """Single JSONL evaluation sample with strict structural, length, and S5-SAI-008 invariants."""

    model_config = ConfigDict(extra="forbid")

    sample_id: str
    case_key: str = Field(min_length=1, max_length=128)
    task: Literal["visit_minutes"] = "visit_minutes"
    stage_group: StageGroup
    visit_type: VisitType
    input_format: InputFormat
    char_count: StrictInt = Field(ge=1)
    exceeds_chunk_threshold: bool
    tags: list[str] = Field(default_factory=list)
    difficulty: Difficulty
    weight: float = Field(default=1.0, ge=1.0, le=3.0)
    scenario_profile: str | None = None
    visit_context: VisitContext
    segments: list[TranscriptSegment] = Field(min_length=1)
    raw_text: str = Field(min_length=1)
    ground_truth: VisitMinutesExtraction
    eval_annotations: EvalAnnotations

    @field_validator("sample_id")
    @classmethod
    def _check_sample_id(cls, v: str) -> str:
        if not _SAMPLE_ID_RE.fullmatch(v):
            raise ValueError(f"sample_id must strictly match ^VM-\\d{{3}}\\Z, got {v!r}")
        return v

    @field_validator("case_key")
    @classmethod
    def _check_case_key(cls, v: str) -> str:
        if not _CASE_KEY_RE.fullmatch(v) or ".." in v:
            raise ValueError(
                f"case_key must contain only safe identifier chars [A-Za-z0-9._-] without '..', got {v!r}"
            )
        return v

    @field_validator("weight", mode="before")
    @classmethod
    def _check_weight(cls, v: Any) -> Any:
        if isinstance(v, bool):
            raise ValueError("weight must be a number in [1.0, 3.0], not bool")
        if isinstance(v, (int, float)) and not math.isfinite(float(v)):
            raise ValueError(f"weight must be finite, got {v!r}")
        return v

    @model_validator(mode="after")
    def _check_sample_consistency(self) -> VisitMinutesSample:
        # 1. stage_group <-> visit_type consistency
        stage_map = {
            VisitType.FIRST_VISIT: StageGroup.FIRST_VISIT,
            VisitType.REQUIREMENT_DISCOVERY: StageGroup.REQUIREMENT_DISCOVERY,
            VisitType.SITE_TOUR: StageGroup.SITE_TOUR_REVISIT,
            VisitType.REVISIT: StageGroup.SITE_TOUR_REVISIT,
        }
        if stage_map[self.visit_type] != self.stage_group:
            raise ValueError(
                f"visit_type {self.visit_type!r} is incompatible with stage_group {self.stage_group!r}"
            )

        # 2. Continuous 1..N segment seqs
        expected_seqs = list(range(1, len(self.segments) + 1))
        actual_seqs = [seg.seq for seg in self.segments]
        if actual_seqs != expected_seqs:
            raise ValueError(f"segments.seq must be continuous 1..{len(self.segments)}, got {actual_seqs[:10]}...")

        # 3. raw_text & char_count & exceeds_chunk_threshold consistency
        if self.char_count != len(self.raw_text):
            raise ValueError(
                f"char_count ({self.char_count}) must equal len(raw_text) ({len(self.raw_text)})"
            )
        if self.exceeds_chunk_threshold != (self.char_count > DEFAULT_CHUNK_CHARS):
            raise ValueError(
                f"exceeds_chunk_threshold ({self.exceeds_chunk_threshold}) must equal char_count > {DEFAULT_CHUNK_CHARS}"
            )

        if self.input_format == InputFormat.TRANSCRIPT:
            expected_raw = "\n".join(f"{s.speaker_role.value}：{s.text}" for s in self.segments)
            if self.raw_text != expected_raw:
                raise ValueError(
                    "For transcript samples, raw_text must equal '\\n'.join(f'{s.speaker_role}：{s.text}' for s in segments)"
                )
        else:
            if not (HANDWRITTEN_MIN_CHARS <= len(self.raw_text) <= HANDWRITTEN_MAX_CHARS):
                raise ValueError(
                    f"handwritten_notes length must be within {HANDWRITTEN_MIN_CHARS}..{HANDWRITTEN_MAX_CHARS}, got {len(self.raw_text)}"
                )
            non_empty_lines = [line.strip() for line in self.raw_text.splitlines() if line.strip()]
            seg_lines = [s.text.strip() for s in self.segments]
            if non_empty_lines != seg_lines:
                raise ValueError(
                    "For handwritten_notes, non-empty lines in raw_text must match segments text 1-to-1"
                )
            for seg in self.segments:
                if seg.speaker_role != SpeakerRole.OUR_SIDE or seg.speaker_label is not None:
                    raise ValueError(
                        "For handwritten_notes, all segments must have speaker_role='我方' and speaker_label=None"
                    )

        # 4. Validate all evidence_seqs and annotation seqs within 1..len(segments) via shared helper
        max_seq = len(self.segments)
        gt_oob = check_evidence_seq_bounds(self.ground_truth, max_seq=max_seq)
        if gt_oob:
            raise ValueError(f"ground_truth.{gt_oob[0]}")

        for field_name, seqs in (
            ("money_bait_seqs", self.eval_annotations.money_bait_seqs),
            ("allowlist_number_seqs", self.eval_annotations.allowlist_number_seqs),
        ):
            for seq in seqs:
                if not (1 <= seq <= max_seq):
                    raise ValueError(f"eval_annotations.{field_name} contains out-of-range seq {seq} (max {max_seq})")

        # 5. Enforce ground_truth itself passes S5-SAI-008 money_guard with 0 violations
        gt_dump = self.ground_truth.model_dump(mode="json")
        gt_money_violations = scan_schema_keys(gt_dump) + scan_output_values(gt_dump)
        if gt_money_violations:
            summary = "; ".join(f"{v.error_code}@{v.field_path}:{v.matched_text}" for v in gt_money_violations[:5])
            raise ValueError(f"ground_truth violated S5-SAI-008 money_guard: {summary}")

        return self

    def to_extraction_input(self) -> ExtractionInput:
        """Create an isolated, leak-proof ExtractionInput with deep-copied mutable fields (F1-11)."""
        return ExtractionInput(
            sample_id=self.sample_id,
            stage_group=self.stage_group,
            visit_type=self.visit_type,
            input_format=self.input_format,
            visit_context=copy.deepcopy(self.visit_context),
            segments=copy.deepcopy(self.segments),
            raw_text=self.raw_text,
        )


# ---------------------------------------------------------------------------
# Layer 3 & Layer 4: Persistence Record & Permissive Prediction File Loader
# ---------------------------------------------------------------------------


class VisitMinutesExtractionRecord(PlatformAuditMixin):
    """Platform persistence envelope wrapping a validated VisitMinutesExtraction."""

    model_config = ConfigDict(extra="forbid")

    schema_version: Literal["1.0.0"] = "1.0.0"
    sample_id: str
    mode: Literal["chunked", "unchunked"]
    extractor: str
    prompt_version: str = "v1"
    extraction: VisitMinutesExtraction

    @model_validator(mode="after")
    def _check_extraction_money_guard(self) -> VisitMinutesExtractionRecord:
        ext_dump = self.extraction.model_dump(mode="json")
        violations = scan_schema_keys(ext_dump) + scan_output_values(ext_dump)
        if violations:
            summary = "; ".join(f"{v.error_code}@{v.field_path}:{v.matched_text}" for v in violations[:5])
            raise ValueError(f"extraction violated S5-SAI-008 money_guard: {summary}")
        return self


class PredictionFileRecord(BaseModel):
    """Permissive record for loading external prediction JSONL without crashing on bad payloads."""

    sample_id: str
    mode: Literal["chunked", "unchunked"] | None = None
    raw_output: Any = None
    parse_error: str | None = None
    raw_draft_interceptions: StrictInt = Field(default=0, ge=0)
    draft_interception_details: list[str] = Field(default_factory=list)


class ExtractionValidationResult(BaseModel):
    """Unified result of validating a raw extraction output against S5-SAI-026 + S5-SAI-008."""

    passed: bool
    structural_passed: bool
    money_guard_passed: bool
    evidence_bounds_passed: bool = True
    parsed: VisitMinutesExtraction | None = None
    structural_errors: list[str] = Field(default_factory=list)
    evidence_bounds_errors: list[str] = Field(default_factory=list)
    money_violations: list[dict[str, str]] = Field(default_factory=list)
    error_codes: list[str] = Field(default_factory=list)


def _dump_model_to_raw_dict(model: BaseModel) -> dict[str, Any]:
    """Extract raw field values from a BaseModel without trusting prior validation or coercing bytes."""
    try:
        dumped = model.model_dump(mode="python")
        if isinstance(dumped, dict):
            return dumped
    except Exception:  # noqa: BLE001
        pass
    raw: dict[str, Any] = {}
    for field_name in type(model).model_fields:
        if hasattr(model, field_name):
            raw[field_name] = getattr(model, field_name)
    extra = getattr(model, "model_extra", None)
    if isinstance(extra, dict):
        raw.update(extra)
    return raw


def _normalize_untrusted_payload(
    value: Any,
    *,
    path: str = "$",
    depth: int = 0,
    errors: list[str],
) -> Any:
    """Recursively expand nested BaseModel instances into plain dict/list and reject binary bytes values (F1-07)."""
    if depth > MAX_PAYLOAD_NESTING_DEPTH:
        errors.append(f"{path}: payload nesting depth exceeds limit ({MAX_PAYLOAD_NESTING_DEPTH})")
        return None

    if isinstance(value, (bytes, bytearray, memoryview)):
        errors.append(
            f"{path}: binary value ({type(value).__name__}) is forbidden in JSON extraction payload"
        )
        return value

    if isinstance(value, BaseModel):
        raw_dict = _dump_model_to_raw_dict(value)
        return _normalize_untrusted_payload(raw_dict, path=path, depth=depth + 1, errors=errors)

    if isinstance(value, Enum):
        return _normalize_untrusted_payload(value.value, path=path, depth=depth + 1, errors=errors)

    if isinstance(value, dict):
        normalized_dict: dict[Any, Any] = {}
        for k, v in value.items():
            if isinstance(k, (bytes, bytearray, memoryview)):
                raw_key_bytes = k.tobytes() if isinstance(k, memoryview) else bytes(k)
                decoded_k = raw_key_bytes.decode("utf-8", errors="replace")
                errors.append(
                    f"{path}.{decoded_k}: binary key ({type(k).__name__}) is forbidden in JSON extraction payload"
                )
                norm_k: Any = decoded_k
            elif isinstance(k, Enum):
                norm_k = k.value
            else:
                norm_k = k
            child_path = f"{path}.{norm_k}"
            normalized_dict[norm_k] = _normalize_untrusted_payload(
                v, path=child_path, depth=depth + 1, errors=errors
            )
        return normalized_dict

    if isinstance(value, (list, tuple)):
        return [
            _normalize_untrusted_payload(item, path=f"{path}[{idx}]", depth=depth + 1, errors=errors)
            for idx, item in enumerate(value)
        ]

    return value


def validate_extraction_payload(
    raw_output: Any,
    *,
    parse_error: str | None = None,
    max_seq: int | None = None,
    valid_seqs: set[int] | None = None,
) -> ExtractionValidationResult:
    """Validate an untrusted extraction payload against VisitMinutesExtraction + S5-SAI-008 money_guard.

    - Recursively expands nested BaseModel instances into plain dict/list so mutated instances can never bypass
      re-validation (F1-07).
    - Explicitly rejects bytes/bytearray/memoryview values anywhere in the payload while still decoding and
      scanning them with money_guard so UTF-8 bytes can never slip through Pydantic str coercion (F1-07).
    - Re-scans the validated Pydantic output to guarantee zero post-coercion money leaks.
    - Optionally validates every cited evidence_seq against max_seq and/or valid_seqs (S5-SAI-026 / F2-08).
    """
    if max_seq is not None:
        if isinstance(max_seq, bool) or not isinstance(max_seq, int) or max_seq < 1:
            raise ValueError(f"max_seq must be a positive int >= 1, got {max_seq!r}")
    if valid_seqs is not None:
        if not isinstance(valid_seqs, (set, frozenset)):
            raise ValueError(f"valid_seqs must be a set of positive ints, got {type(valid_seqs).__name__}")
        for s in valid_seqs:
            if isinstance(s, bool) or not isinstance(s, int) or s < 1:
                raise ValueError(f"valid_seqs must contain only positive ints >= 1, got {s!r}")

    if parse_error is not None:
        return ExtractionValidationResult(
            passed=False,
            structural_passed=False,
            money_guard_passed=True,
            evidence_bounds_passed=True,
            parsed=None,
            structural_errors=[parse_error],
            evidence_bounds_errors=[],
            money_violations=[],
            error_codes=["JSON_PARSE_ERROR"],
        )

    pre_structural_errors: list[str] = []
    normalized_payload = _normalize_untrusted_payload(raw_output, errors=pre_structural_errors)

    money_hits: list[MoneyGuardViolation] = []
    if isinstance(normalized_payload, (dict, list, tuple, set, frozenset)):
        money_hits.extend(scan_schema_keys(normalized_payload))
        money_hits.extend(scan_output_values(normalized_payload))
    elif isinstance(normalized_payload, (str, bytes, bytearray, memoryview)):
        money_hits.extend(scan_output_values(normalized_payload))

    structural_errors: list[str] = list(pre_structural_errors)
    parsed: VisitMinutesExtraction | None = None
    if not any("nesting depth exceeds limit" in err for err in pre_structural_errors):
        try:
            parsed = VisitMinutesExtraction.model_validate(normalized_payload)
        except ValidationError as exc:
            for err in exc.errors():
                loc = ".".join(str(part) for part in err.get("loc", ()))
                structural_errors.append(f"{loc or '$'}: {err.get('msg', 'validation error')}")

    # Post-validation re-scan of canonical Pydantic output to prevent any coercion-based money bypass.
    if parsed is not None:
        seen_hits = {(h.error_code, h.field_path, h.rule_name, h.matched_text) for h in money_hits}
        for hit in scan_output_payload(parsed.model_dump(mode="json")):
            sig = (hit.error_code, hit.field_path, hit.rule_name, hit.matched_text)
            if sig not in seen_hits:
                seen_hits.add(sig)
                money_hits.append(hit)

    structural_passed = parsed is not None and not structural_errors
    money_guard_passed = len(money_hits) == 0

    evidence_bounds_errors: list[str] = []
    if structural_passed and parsed is not None and (max_seq is not None or valid_seqs is not None):
        evidence_bounds_errors = check_evidence_seq_bounds(
            parsed,
            max_seq=max_seq,
            valid_seqs=valid_seqs,
        )
    evidence_bounds_passed = len(evidence_bounds_errors) == 0

    error_codes: list[str] = []
    if not structural_passed:
        error_codes.append("SCHEMA_VALIDATION_ERROR")
    if not evidence_bounds_passed:
        error_codes.append("EVIDENCE_SEQ_OUT_OF_RANGE")
    for hit in money_hits:
        if hit.error_code not in error_codes:
            error_codes.append(hit.error_code)

    overall_passed = structural_passed and money_guard_passed and evidence_bounds_passed
    return ExtractionValidationResult(
        passed=overall_passed,
        structural_passed=structural_passed,
        money_guard_passed=money_guard_passed,
        evidence_bounds_passed=evidence_bounds_passed,
        parsed=parsed if overall_passed else None,
        structural_errors=structural_errors,
        evidence_bounds_errors=evidence_bounds_errors,
        money_violations=[
            {
                "error_code": hit.error_code,
                "field_path": hit.field_path,
                "rule_name": hit.rule_name,
                "matched_text": hit.matched_text,
            }
            for hit in money_hits
        ],
        error_codes=error_codes,
    )
