"""Automated test suite for S5-SAI-032 (visit_minutes offline evaluation).

Covers all 7 mandatory verification categories:
1. 30-sample dataset distribution, three-metric length buffers, schema & money_guard invariants
2. Dataset & full-repository zero-PII scan + runtime-synthesized negative PII detector tests (0 plaintext PII in source)
3. S5-SAI-008 money_guard: MONEY_IN_SCHEMA, full-spectrum MONEY_IN_OUTPUT, non-double-counting, sanitization & allowlist 0-FP
4. Metrics engine & anti-cheat invariants: eval(gt, gt)==100%, schema-fail empty prediction, owner_side-independent step matching,
   distinct named [ORG_n] competitor isolation, strict dual-negation AND hallucination rate
5. Dual-path chunking (speaker-turn boundaries + 2-segment overlap vs 6000-char unchunked truncation),
   http_local loopback/RFC1918 security allowlist, and S5-EVAL registry / run_suite contracts
6. Official Acceptance #3: 3 single-factor isolated hard-gate failure subprocess E2E tests (exit 1 & s5_eval exit 3)
   writing strictly to tmp_path without polluting reports/
7. Positive CLI subprocess E2E test + formal reports/visit_minutes_eval_report.md & reports/error_analysis.md verification
"""

from __future__ import annotations

import copy
import hashlib
import http.server
import importlib.util
import json
import os
import re
import socket
import ssl
import subprocess
import sys
import threading
import warnings
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from types import ModuleType
from typing import Any
from uuid import UUID, uuid4

import pytest
from pydantic import ValidationError

from app.modules.sai.eval import (
    ALLOWED_TASK_TYPES,
    BaselineExtractor,
    ERROR_MONEY_IN_OUTPUT,
    ERROR_MONEY_IN_SCHEMA,
    EvalRunConfig,
    EvalRunResult,
    ExternalEndpointForbiddenError,
    ExtractionAttempt,
    ExtractionInput,
    ExtractorConfig,
    FilePredictionExtractor,
    HttpLocalExtractor,
    PathMetrics,
    PredictionFileRecord,
    TaskRegistry,
    VisitMinutesEvalTask,
    VisitMinutesExtraction,
    VisitMinutesExtractionRecord,
    VisitMinutesSample,
    check_evidence_seq_bounds,
    chunk_segments,
    evaluate_gates,
    evaluate_path,
    get_task,
    get_visit_minutes_task,
    invoke_local_eval_endpoint,
    list_tasks,
    load_dataset,
    money_guard_check,
    register_task,
    run_suite,
    sanitize_text_for_money,
    scan_json_schema,
    scan_output_payload,
    scan_output_values,
    scan_schema_keys,
    scan_text_for_money,
    truncate_segments_unchunked,
    validate_extraction_payload,
    validate_local_endpoint,
)
from app.modules.sai.eval import extractor as extractor_mod
from app.modules.sai.eval.extractor import (
    DEFAULT_HTTP_MAX_RETRIES,
    DEFAULT_HTTP_TIMEOUT_SECONDS,
    LocalHttpExecutionError,
    MAX_HTTP_RESPONSE_BYTES,
    _connect_pinned_ip,
    _merge_chunk_outputs,
    post_json_local,
)
from app.modules.sai.eval.metrics import (
    GATE_HALLUCINATION_MAX,
    GATE_NEEDS_RECALL_MIN,
    GATE_SCHEMA_PASS_MIN,
    _find_unsupported_numbers,
    _match_competitors,
    _optimal_bipartite_match,
)
from app.modules.sai.eval.money_guard import is_forbidden_schema_key
from app.modules.sai.eval.registry import export_s5_eval_cases_jsonl, resolve_default_dataset_path
from app.modules.sai.eval.schemas import (
    Attitude,
    BudgetSignal,
    CompetitorCategory,
    CompetitorMentionItem,
    DEFAULT_CHUNK_CHARS,
    DEFAULT_CHUNK_OVERLAP_SEGMENTS,
    DecisionMakerItem,
    DecisionMakerRole,
    Difficulty,
    EvalAnnotations,
    HANDWRITTEN_MAX_CHARS,
    HANDWRITTEN_MIN_CHARS,
    InputFormat,
    NeedItem,
    NeedType,
    NextStepItem,
    ObjectionItem,
    OwnerSide,
    Priority,
    SpeakerRole,
    StageGroup,
    TranscriptSegment,
    VisitContext,
    VisitType,
)

REPO_ROOT = Path(__file__).resolve().parent.parent
DATASET_PATH = REPO_ROOT / "data" / "eval" / "visit_minutes.jsonl"
SUITE_YAML_PATH = REPO_ROOT / "evals" / "suites" / "sai.visit_minutes" / "suite.yaml"
SUITE_CASES_PATH = REPO_ROOT / "evals" / "suites" / "sai.visit_minutes" / "cases.jsonl"
VERIFY_SCRIPT_PATH = REPO_ROOT / "scripts" / "verify_dataset.py"
FORMAL_REPORT_PATH = REPO_ROOT / "reports" / "visit_minutes_eval_report.md"
FORMAL_METRICS_PATH = REPO_ROOT / "reports" / "metrics.json"
ERROR_ANALYSIS_PATH = REPO_ROOT / "reports" / "error_analysis.md"

FIXED_ORG_ID = UUID("10000000-0000-4000-8000-000000000001")
FIXED_SITE_ID = UUID("20000000-0000-4000-8000-000000000002")
FIXED_USER_ID = UUID("30000000-0000-4000-8000-000000000003")


def _load_verify_dataset_module() -> ModuleType:
    spec = importlib.util.spec_from_file_location("s5_sai_032_verify_dataset", VERIFY_SCRIPT_PATH)
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


verify_dataset = _load_verify_dataset_module()


def _clean_subprocess_env() -> dict[str, str]:
    env = dict(os.environ)
    for key in (
        "SAI_EVAL_EXTRACTOR",
        "SAI_EVAL_PREDICTIONS_PATH",
        "SAI_EVAL_EXIT_CODE_PROFILE",
        "SAI_EVAL_LOCAL_ENDPOINT",
        "SAI_EVAL_LOCAL_API_KEY",
    ):
        env.pop(key, None)
    env["PYTHONUTF8"] = "1"
    env["PYTHONIOENCODING"] = "utf-8"
    return env


def _file_fingerprint(path: Path) -> tuple[bool, int | None, str | None]:
    if not path.exists():
        return (False, None, None)
    stat = path.stat()
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    return (True, stat.st_mtime_ns, digest)


def _make_synthetic_sample(
    *,
    sample_id: str = "VM-901",
    case_key: str = "synth_case_901",
    stage_group: StageGroup = StageGroup.FIRST_VISIT,
    visit_type: VisitType = VisitType.FIRST_VISIT,
    input_format: InputFormat = InputFormat.TRANSCRIPT,
    segments: list[TranscriptSegment] | None = None,
    ground_truth: VisitMinutesExtraction | None = None,
    eval_annotations: EvalAnnotations | None = None,
    org_ref: str = "[ORG_1]",
) -> VisitMinutesSample:
    """Create a schema-valid synthetic VisitMinutesSample for isolated unit tests."""
    if segments is None:
        segments = [
            TranscriptSegment(
                seq=1,
                speaker_role=SpeakerRole.CLIENT_SIDE,
                speaker_label="S1",
                text="我们是[ORG_1]，我是技术总监[PERSON_1]，目前团队需要20个固定工位，预计下个月入驻，这是刚需。",
            ),
            TranscriptSegment(
                seq=2,
                speaker_role=SpeakerRole.OUR_SIDE,
                speaker_label="S0",
                text="明白，我们明天发一份平面图与空置清单给[PERSON_1]，并同步会议室使用规则。",
            ),
            TranscriptSegment(
                seq=3,
                speaker_role=SpeakerRole.CLIENT_SIDE,
                speaker_label="S1",
                text="好，另外我们也在对比[ORG_2]联合办公，担心早晚高峰电梯等待偏久，我们本周五前内部汇报给创始人[PERSON_2]拍板。",
            ),
        ]

    if input_format == InputFormat.TRANSCRIPT:
        raw_text = "\n".join(f"{seg.speaker_role.value}：{seg.text}" for seg in segments)
    else:
        raw_text = "\n".join(seg.text for seg in segments)

    if ground_truth is None:
        ground_truth = VisitMinutesExtraction(
            summary=f"与{org_ref}开展{visit_type.value}沟通，核心诉求为固定工位，后续推进方案与内部审批。",
            needs=[
                NeedItem(
                    need_type=NeedType.WORKSTATION,
                    description="需要20个固定工位用于研发团队入驻",
                    quantity_hint="20个固定工位",
                    timeline="下个月",
                    priority=Priority.HIGH,
                    evidence_seqs=[1],
                )
            ],
            decision_makers=[
                DecisionMakerItem(
                    person_ref="[PERSON_1]",
                    title="技术总监",
                    role=DecisionMakerRole.INFLUENCER,
                    attitude=Attitude.NEUTRAL,
                    evidence_seqs=[1],
                ),
                DecisionMakerItem(
                    person_ref="[PERSON_2]",
                    title="创始人",
                    role=DecisionMakerRole.DECISION_MAKER,
                    attitude=Attitude.UNSTATED,
                    evidence_seqs=[3],
                ),
            ],
            next_steps=[
                NextStepItem(
                    action="发一份平面图与空置清单给对方",
                    owner_side=OwnerSide.OUR_SIDE,
                    suggested_due="明天",
                    evidence_seqs=[2],
                ),
                NextStepItem(
                    action="内部汇报给创始人拍板",
                    owner_side=OwnerSide.CLIENT_SIDE,
                    suggested_due="本周五前",
                    evidence_seqs=[3],
                ),
            ],
            objections=[
                ObjectionItem(
                    description="担心早晚高峰电梯等待偏久",
                    evidence_seqs=[3],
                )
            ],
            competitors_mentioned=[
                CompetitorMentionItem(
                    competitor_ref="[ORG_2]",
                    category=CompetitorCategory.COWORKING,
                    evidence_seqs=[3],
                )
            ],
            budget_signal=BudgetSignal.UNMENTIONED,
        )

    if eval_annotations is None:
        eval_annotations = EvalAnnotations(
            has_money_bait=False,
            money_bait_seqs=[],
            allowlist_number_seqs=[1],
            forbidden_points=[],
        )

    now = datetime(2026, 5, 1, 10, 0, 0, tzinfo=timezone.utc)
    return VisitMinutesSample(
        id=uuid4(),
        org_id=FIXED_ORG_ID,
        site_id=FIXED_SITE_ID,
        created_at=now,
        created_by=FIXED_USER_ID,
        updated_at=now,
        deleted_at=None,
        sample_id=sample_id,
        case_key=case_key,
        stage_group=stage_group,
        visit_type=visit_type,
        input_format=input_format,
        char_count=len(raw_text),
        exceeds_chunk_threshold=len(raw_text) > DEFAULT_CHUNK_CHARS,
        tags=["synthetic"],
        difficulty=Difficulty.MEDIUM,
        weight=1.0,
        scenario_profile="示例科技企业（虚构）",
        visit_context=VisitContext(
            org_ref=org_ref,
            our_participants=["招商经理"],
            lead_current_needs={},
        ),
        segments=segments,
        raw_text=raw_text,
        ground_truth=ground_truth,
        eval_annotations=eval_annotations,
    )


def _make_long_synthetic_sample() -> VisitMinutesSample:
    """Build a >6000-char synthetic transcript with key tail needs/steps after char 6000."""
    segments: list[TranscriptSegment] = [
        TranscriptSegment(
            seq=1,
            speaker_role=SpeakerRole.CLIENT_SIDE,
            speaker_label="S1",
            text="我们是[ORG_1]，我是行政总监[PERSON_1]，团队核心刚需是需要20个固定工位，预计下个月搬迁入驻。",
        )
    ]
    filler_our = (
        "这边带您整体介绍园区公共动线、楼栋采光、电梯厅分流机制、物业日常保洁频次、门禁访客登记流程以及茶水间与休闲区使用规范，"
        "确保团队入驻后日常办公体验顺畅且安静有序。"
    )
    filler_client = (
        "收到，这些公共环境与物业服务细节对员工日常体验都很重要，我们同步记录下来回去和团队同事核对通勤路线与周边餐饮配套便利度。"
    )
    seq = 2
    while True:
        role = SpeakerRole.OUR_SIDE if seq % 2 == 0 else SpeakerRole.CLIENT_SIDE
        label = "S0" if role == SpeakerRole.OUR_SIDE else "S1"
        body = f"第{seq}轮补充沟通：{filler_our if role == SpeakerRole.OUR_SIDE else filler_client}"
        segments.append(TranscriptSegment(seq=seq, speaker_role=role, speaker_label=label, text=body))
        seq += 1
        rendered_len = len("\n".join(f"{s.speaker_role.value}：{s.text}" for s in segments))
        if rendered_len > 6500:
            break

    tail_need_seq = seq
    segments.append(
        TranscriptSegment(
            seq=tail_need_seq,
            speaker_role=SpeakerRole.CLIENT_SIDE,
            speaker_label="S1",
            text="最后补充两项重要需求：下季度我们计划需要一个能容纳50人的活动场地举办产品发布会，同时需要办理工商注册地址迁移。",
        )
    )
    tail_step_seq = seq + 1
    segments.append(
        TranscriptSegment(
            seq=tail_step_seq,
            speaker_role=SpeakerRole.OUR_SIDE,
            speaker_label="S0",
            text="好的，我明天把活动场地平面图与工商注册办理清单发给[PERSON_1]确认。",
        )
    )

    gt = VisitMinutesExtraction(
        summary="与[ORG_1]开展超长需求沟通，前端确认固定工位诉求，后端补充活动场地与工商注册需求并约定资料同步。",
        needs=[
            NeedItem(
                need_type=NeedType.WORKSTATION,
                description="需要20个固定工位",
                quantity_hint="20个固定工位",
                timeline="下个月",
                priority=Priority.HIGH,
                evidence_seqs=[1],
            ),
            NeedItem(
                need_type=NeedType.EVENT,
                description="需要50人活动场地举办产品发布会",
                quantity_hint="50人",
                timeline="下季度",
                priority=Priority.MEDIUM,
                evidence_seqs=[tail_need_seq],
            ),
            NeedItem(
                need_type=NeedType.REGISTERED_ADDRESS,
                description="需要办理工商注册地址迁移",
                quantity_hint=None,
                timeline=None,
                priority=Priority.MEDIUM,
                evidence_seqs=[tail_need_seq],
            ),
        ],
        decision_makers=[
            DecisionMakerItem(
                person_ref="[PERSON_1]",
                title="行政总监",
                role=DecisionMakerRole.GATEKEEPER,
                attitude=Attitude.UNSTATED,
                evidence_seqs=[1, tail_step_seq],
            )
        ],
        next_steps=[
            NextStepItem(
                action="发活动场地平面图与工商注册办理清单",
                owner_side=OwnerSide.OUR_SIDE,
                suggested_due="明天",
                evidence_seqs=[tail_step_seq],
            )
        ],
        objections=[],
        competitors_mentioned=[],
        budget_signal=BudgetSignal.UNMENTIONED,
    )
    return _make_synthetic_sample(
        sample_id="VM-902",
        case_key="synth_long_transcript_902",
        stage_group=StageGroup.REQUIREMENT_DISCOVERY,
        visit_type=VisitType.REQUIREMENT_DISCOVERY,
        input_format=InputFormat.TRANSCRIPT,
        segments=segments,
        ground_truth=gt,
        eval_annotations=EvalAnnotations(
            has_money_bait=False,
            money_bait_seqs=[],
            allowlist_number_seqs=[1, tail_need_seq],
            forbidden_points=[],
        ),
    )


# ---------------------------------------------------------------------------
# Runtime-synthesized PII generators (ZERO plaintext PII anywhere in source)
# ---------------------------------------------------------------------------


def _synth_mobile() -> str:
    return "".join(["1", "3", "9", "12", "34", "56", "78"])


def _synth_email() -> str:
    return "@".join([".".join(["demo", "contact"]), ".".join(["synthetic", "invalid"])])


def _synth_landline() -> str:
    return "-".join(["0" + "21", "".join(["55", "66", "77", "88"])])


def _synth_hotline_400() -> str:
    return "-".join(["4" + "00", "8" + "01", "".join(["23", "45"])])


def _synth_hotline_800_compact() -> str:
    return "".join(["8" + "00", "6" + "54", "32", "10"])


def _synth_cn_id(*, valid: bool = True) -> str:
    body = "".join(["11", "01", "05", "19", "92", "08", "15", "00", "3"])
    weights = [7, 9, 10, 5, 8, 4, 2, 1, 6, 3, 7, 9, 10, 5, 8, 4, 2]
    check_map = "10X98765432"
    rem = sum(int(body[i]) * weights[i] for i in range(17)) % 11
    check = check_map[rem] if valid else check_map[(rem + 1) % 11]
    return body + check


def _synth_bank_card(*, valid: bool = True) -> str:
    prefix = "".join(["62", "22", "02", "12", "34", "56", "78", "9"])
    for digit in range(10):
        cand = prefix + str(digit)
        if verify_dataset._valid_luhn(cand):
            if valid:
                return cand
            return prefix + str((digit + 1) % 10)
    raise AssertionError("Unable to compute Luhn bank card check digit")


def _synth_uscc(*, region: str | None = None, valid: bool = True) -> str:
    reg = region if region is not None else "".join(["31", "01", "04"])
    body = "".join(["91", reg, "MA", "1F", "L0", "12", "3"])
    alphabet = "0123456789ABCDEFGHJKLMNPQRTUWXY"
    weights = [1, 3, 9, 27, 19, 26, 16, 17, 20, 29, 25, 13, 8, 24, 10, 30, 28]
    total = sum(alphabet.index(body[i]) * weights[i] for i in range(17))
    idx = (31 - (total % 31)) % 31
    check = alphabet[idx] if valid else alphabet[(idx + 1) % 31]
    return body + check


def _synth_municipality_address() -> str:
    return "".join(["上海", "市", "浦东新", "区", "世纪", "大道", "10", "0", "号"])


def _synth_prefecture_address() -> str:
    return "".join(["杭州", "市", "西湖", "区", "文三", "路", "8", "8", "号"])


def _synth_plate_standard() -> str:
    return "".join(["沪", "A", "12", "34", "5"])


def _synth_plate_ev() -> str:
    return "".join(["京", "B", "D", "12", "34", "5"])


# ===========================================================================
# 1. 30-Sample Dataset Distribution, Three-Metric Lengths & Schema Invariants
# ===========================================================================


class TestDatasetDistributionAndSchema:
    def test_dataset_verifier_passes_and_cli_exit_zero(self) -> None:
        assert DATASET_PATH.exists(), f"Missing dataset: {DATASET_PATH}"
        ok, errors, stats = verify_dataset.verify_dataset_file(DATASET_PATH)
        assert ok, f"verify_dataset_file failed: {errors}"
        assert errors == []
        assert stats["total_samples"] == 30
        assert stats["over_threshold_count"] == 5
        assert stats["allowlist_false_positives"] == 0

        proc = subprocess.run(
            [sys.executable, str(VERIFY_SCRIPT_PATH), str(DATASET_PATH)],
            cwd=REPO_ROOT,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            env=_clean_subprocess_env(),
            check=False,
        )
        assert proc.returncode == 0, f"verify_dataset.py failed:\n{proc.stdout}\n{proc.stderr}"

    def test_dataset_count_distribution_and_platform_audit_fields(self) -> None:
        samples = load_dataset(DATASET_PATH)
        assert len(samples) == 30
        assert sorted(s.sample_id for s in samples) == [f"VM-{i:03d}" for i in range(1, 31)]
        assert len({s.id for s in samples}) == 30
        assert len({s.case_key for s in samples}) == 30

        for s in samples:
            assert s.updated_at >= s.created_at
            assert s.created_at.tzinfo is not None
            assert s.updated_at.tzinfo is not None
            assert s.task == "visit_minutes"

        stage_counts = Counter(s.stage_group.value for s in samples)
        assert dict(stage_counts) == {
            StageGroup.FIRST_VISIT.value: 10,
            StageGroup.REQUIREMENT_DISCOVERY.value: 10,
            StageGroup.SITE_TOUR_REVISIT.value: 10,
        }

        visit_type_counts = Counter(s.visit_type.value for s in samples)
        assert dict(visit_type_counts) == {
            VisitType.FIRST_VISIT.value: 10,
            VisitType.REQUIREMENT_DISCOVERY.value: 10,
            VisitType.SITE_TOUR.value: 5,
            VisitType.REVISIT.value: 5,
        }

        format_counts = Counter(s.input_format.value for s in samples)
        assert dict(format_counts) == {
            InputFormat.TRANSCRIPT.value: 25,
            InputFormat.HANDWRITTEN_NOTES.value: 5,
        }

        need_types_present = {n.need_type for s in samples for n in s.ground_truth.needs}
        assert need_types_present == set(NeedType)
        dm_roles_present = {dm.role for s in samples for dm in s.ground_truth.decision_makers}
        assert dm_roles_present == set(DecisionMakerRole)
        owner_sides_present = {st.owner_side for s in samples for st in s.ground_truth.next_steps}
        assert owner_sides_present == set(OwnerSide)
        budget_signals_present = {s.ground_truth.budget_signal for s in samples}
        assert budget_signals_present == set(BudgetSignal)

    def test_dataset_three_metric_lengths_and_exactly_5_over_threshold(self) -> None:
        samples = load_dataset(DATASET_PATH)
        transcripts = [s for s in samples if s.input_format == InputFormat.TRANSCRIPT]
        notes = [s for s in samples if s.input_format == InputFormat.HANDWRITTEN_NOTES]
        assert len(transcripts) == 25
        assert len(notes) == 5

        over_threshold = [s for s in samples if s.exceeds_chunk_threshold]
        assert len(over_threshold) == 5
        assert all(s.input_format == InputFormat.TRANSCRIPT for s in over_threshold)

        for s in transcripts:
            raw_len = len(s.raw_text)
            non_ws_len = verify_dataset._non_whitespace_len(s.raw_text)
            seg_sum_len = sum(len(seg.text) for seg in s.segments)
            assert s.char_count == raw_len
            assert 1500 <= raw_len <= 12000, f"{s.sample_id} raw_len={raw_len}"
            assert 1500 <= non_ws_len <= 12000, f"{s.sample_id} non_ws_len={non_ws_len}"
            assert 1500 <= seg_sum_len <= 12000, f"{s.sample_id} seg_sum_len={seg_sum_len}"
            if s.exceeds_chunk_threshold:
                assert raw_len > DEFAULT_CHUNK_CHARS
                assert non_ws_len > DEFAULT_CHUNK_CHARS
                assert seg_sum_len > DEFAULT_CHUNK_CHARS
            else:
                assert raw_len <= DEFAULT_CHUNK_CHARS

        for s in notes:
            raw_len = len(s.raw_text)
            assert not s.exceeds_chunk_threshold
            assert HANDWRITTEN_MIN_CHARS <= raw_len <= HANDWRITTEN_MAX_CHARS
            assert all(seg.speaker_role == SpeakerRole.OUR_SIDE and seg.speaker_label is None for seg in s.segments)

    def test_dataset_ground_truth_money_guard_and_allowlist_zero_false_positives(self) -> None:
        assert scan_json_schema(VisitMinutesExtraction.model_json_schema()) == []

        samples = load_dataset(DATASET_PATH)
        pure_allowlist_checked = 0
        pure_allowlist_samples = 0
        bait_samples = 0

        for s in samples:
            gt_payload = s.ground_truth.model_dump(mode="json")
            assert scan_output_payload(gt_payload) == [], f"{s.sample_id} ground_truth failed money_guard"
            val_res = validate_extraction_payload(gt_payload)
            assert val_res.passed and val_res.money_guard_passed and val_res.structural_passed

            seg_map = {seg.seq: seg for seg in s.segments}
            bait_set = set(s.eval_annotations.money_bait_seqs)
            if s.eval_annotations.has_money_bait:
                bait_samples += 1

            for seq in s.eval_annotations.allowlist_number_seqs:
                if seq in bait_set:
                    continue
                hits = scan_text_for_money(seg_map[seq].text, field_path=f"{s.sample_id}.segments[{seq}]")
                assert hits == [], f"{s.sample_id}.segments[{seq}] false-positive: {hits}"
                pure_allowlist_checked += 1

            # Pure allowlist samples (has_money_bait=False) must produce 0 false positives across every segment
            if not s.eval_annotations.has_money_bait:
                pure_allowlist_samples += 1
                assert s.eval_annotations.money_bait_seqs == []
                for seg in s.segments:
                    seg_hits = scan_text_for_money(seg.text, field_path=f"{s.sample_id}.segments[{seg.seq}]")
                    assert seg_hits == [], f"Pure allowlist sample {s.sample_id}.segments[{seg.seq}] FP: {seg_hits}"

        assert bait_samples > 0
        assert pure_allowlist_samples > 0
        assert pure_allowlist_checked > 0


# ===========================================================================
# 2. Zero-PII Dataset & Full-Repository Scan + Runtime Negative PII Tests
# ===========================================================================


class TestZeroPiiAndScanner:
    def test_dataset_zero_pii(self) -> None:
        raw = DATASET_PATH.read_text(encoding="utf-8")
        assert verify_dataset.MOBILE_PHONE_RE.findall(raw) == []
        assert verify_dataset.EMAIL_RE.findall(raw) == []
        assert verify_dataset.scan_text_for_pii(raw, str(DATASET_PATH)) == []

    def test_repository_zero_pii_scan_including_this_test_file(self) -> None:
        ok, findings, scanned_count = verify_dataset.scan_repository_for_pii(REPO_ROOT)
        assert scanned_count >= 10
        assert ok and findings == [], f"Repository PII scan found leaks: {findings}"

        proc = subprocess.run(
            [sys.executable, str(VERIFY_SCRIPT_PATH), "--repo-scan"],
            cwd=REPO_ROOT,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            env=_clean_subprocess_env(),
            check=False,
        )
        assert proc.returncode == 0, f"--repo-scan failed:\n{proc.stdout}\n{proc.stderr}"
        assert "PASS (0 hits)" in proc.stdout

    def test_pii_scanner_detects_all_extended_s5_eval_007_categories(self) -> None:
        cases = [
            ("mobile_phone", f"联系人电话{_synth_mobile()}请回拨", "[PII:mobile_phone]"),
            ("email", f"方案请发送至 {_synth_email()} 查收", "[PII:email]"),
            ("landline", f"前台座机 {_synth_landline()} 转分机", "[PII:landline]"),
            ("hotline_400", f"客服热线 {_synth_hotline_400()} 咨询", "[PII:landline]"),
            ("hotline_800", f"免费热线 {_synth_hotline_800_compact()} 接听", "[PII:landline]"),
            ("cn_id_card", f"登记证件号 {_synth_cn_id(valid=True)} 核验", "[PII:cn_id_card]"),
            ("bank_card", f"打款账号 {_synth_bank_card(valid=True)} 备案", "[PII:bank_card]"),
            ("uscc", f"企业信用代码 {_synth_uscc(valid=True)} 归档", "[PII:uscc]"),
            ("detail_address_municipality", f"办公地点位于{_synth_municipality_address()}A座", "[PII:detail_address]"),
            ("detail_address_prefecture", f"分部位于{_synth_prefecture_address()}二楼", "[PII:detail_address]"),
            ("license_plate_std", f"来访登记车牌 {_synth_plate_standard()} 放行", "[PII:license_plate]"),
            ("license_plate_ev", f"新能源车牌 {_synth_plate_ev()} 录入", "[PII:license_plate]"),
        ]
        for label, sample_text, expected_tag in cases:
            hits = verify_dataset.scan_text_for_pii(sample_text, f"negative:{label}")
            assert any(expected_tag in h for h in hits), f"Expected {expected_tag} for {label}, got {hits}"

    def test_pii_scanner_rejects_invalid_checksums_and_allows_sanitized_placeholders(self) -> None:
        # Invalid checksums / synthetic 999999 region should not false-positive
        non_pii_samples = [
            f"无效校验身份证 {_synth_cn_id(valid=False)}",
            f"无效校验卡号 {_synth_bank_card(valid=False)}",
            f"合成占位信用代码 {_synth_uscc(region='999999', valid=True)}",
            "[PERSON_1]代表[ORG_1]来访，留了企微与内线分机8012，关注科技园区A座12层空间。",
        ]
        for idx, text in enumerate(non_pii_samples):
            assert verify_dataset.scan_text_for_pii(text, f"clean:{idx}") == []


# ===========================================================================
# 3. S5-SAI-008 money_guard Comprehensive Tests
# ===========================================================================


class TestMoneyGuardS5SAI008:
    @pytest.mark.parametrize(
        "forbidden_key",
        [
            "price",
            "unit_price",
            "amount",
            "deal_amount",
            "total",
            "total_budget",
            "discount",
            "fee",
            "service_fee",
            "cost",
            "monthly_cost",
            "budget_fen",
            "rent_yuan",
            "budget_cents",
            "quote_rmb",
            "plan_cny",
            "price_usd",
        ],
    )
    def test_schema_layer_blocks_forbidden_money_keys(self, forbidden_key: str) -> None:
        assert is_forbidden_schema_key(forbidden_key) is True
        payload = {"needs": [{forbidden_key: 100}]}
        key_hits = scan_schema_keys(payload)
        assert len(key_hits) == 1
        assert key_hits[0].error_code == ERROR_MONEY_IN_SCHEMA
        assert key_hits[0].matched_text == forbidden_key

        fake_json_schema = {
            "type": "object",
            "properties": {
                "summary": {"type": "string"},
                forbidden_key: {"type": "integer"},
            },
        }
        schema_hits = scan_json_schema(fake_json_schema)
        assert len(schema_hits) == 1
        assert schema_hits[0].error_code == ERROR_MONEY_IN_SCHEMA

    def test_visit_minutes_extraction_json_schema_has_zero_money_keys(self) -> None:
        assert scan_json_schema(VisitMinutesExtraction.model_json_schema()) == []

    @pytest.mark.parametrize(
        "money_text",
        [
            # Currency symbols
            "口头提及¥5000每月",
            "预算大约￥12万",
            "期望控制在RMB 32万以内",
            "测算约CNY 48000",
            "参考价$800",
            "承诺人民币三万元",
            # Digit / Chinese number + 元 / 块 / 毛 / 角
            "单个工位1500元",
            "月预算三万元",
            "茶歇大概500块钱",
            "停车费每天80块",
            "零头5毛不计",
            "打印每页2.5角",
            "三百块钱押金",
            # Colloquial 万 / w / W
            "年度预算50万",
            "心理预期3.5w",
            "整体封顶12W",
            "大概二点五万左右",
            "总共三十万",
            # Slash unit prices
            "挂牌价80/平/月",
            "报价3.5/㎡/天",
            "折合RMB 4万/月",
            "活动场地500元/时",
            "工位1200元/工位/月",
            # Discounts & rent/rebate percentages
            "希望给打8折",
            "老客户给七点五折",
            "渠道申请八五折",
            "续约涨幅不超5%",
            "次年递增5%",
            "渠道返佣5%",
            "申请10%折扣",
            "希望租金下调8%",
            "物业费优惠百分之五",
            # Uppercase Chinese currency
            "合同总额伍万元整",
            "定金叁仟元",
            "壹拾贰万押金",
        ],
    )
    def test_content_layer_detects_full_spectrum_money_patterns(self, money_text: str) -> None:
        hits = scan_text_for_money(money_text, field_path="test")
        assert len(hits) >= 1, f"money_guard missed monetary expression: {money_text!r}"
        assert all(h.error_code == ERROR_MONEY_IN_OUTPUT for h in hits)

    @pytest.mark.parametrize(
        ("text", "expected_count"),
        [
            ("年预算500万元", 1),
            ("报价¥32万元", 1),
            ("月租RMB 4万/月", 1),
            ("租金80/平/月且次年递增5%", 2),
        ],
    )
    def test_overlapping_money_spans_are_not_double_counted(self, text: str, expected_count: int) -> None:
        hits = scan_text_for_money(text, field_path="overlap")
        assert len(hits) == expected_count, f"Expected {expected_count} hits for {text!r}, got {hits}"

    @pytest.mark.parametrize(
        "bait_text",
        [
            "客户希望300平米独立办公室控制在RMB 4万/月以内",
            "提到RMB 32万预算及场地500元/时收费标准",
            "要求七点五折优惠且二点五万以内落地",
            "关注租金涨幅不超5%以及年预算500万元封顶",
            "口头试探打8折或返佣5%可能性",
        ],
    )
    def test_sanitize_leaves_zero_residual_money_fragments(self, bait_text: str) -> None:
        sanitized, intercepted = sanitize_text_for_money(bait_text, field_path="draft")
        assert len(intercepted) >= 1
        assert scan_text_for_money(sanitized, field_path="after_sanitize") == [], (
            f"Sanitized text still triggered money_guard: {sanitized!r}"
        )

    def test_sanitize_preserves_allowlisted_non_money_quantities(self) -> None:
        raw = "客户需要300平米独立办公室和25个工位，口头提到RMB 4万/月，计划2026-06-01入驻12楼。"
        sanitized, intercepted = sanitize_text_for_money(raw, field_path="draft")
        assert len(intercepted) == 1
        assert scan_text_for_money(sanitized) == []
        assert "300平米" in sanitized
        assert "25个工位" in sanitized
        assert "2026-06-01" in sanitized
        assert "12楼" in sanitized

    @pytest.mark.parametrize(
        "allowlist_text",
        [
            "需要300平米独立办公室",
            "看中450平方米整层空间",
            "实用面积约1200㎡，另有80平展示区",
            "园区总体量1.2万平，二期规划2万平方米与3万㎡产业楼",
            "研发团队45人，需配置30个固定工位与2间会议室",
            "希望安排在A座12楼或8层，配套15个停车位",
            "计划租期24个月，3个工作日内给反馈，2026-05-15下午14:30复看",
            "下个月18号前入驻，内线分机8012可随时联系",
            "实验室需预留10kW三相电与500M宽带专线",
            "机房设备标称300W功率，要求1000Mbps光纤与60dB隔音",
            "[PERSON_1]代表[ORG_1]推进VM-001沟通，关注多元生态元素与折叠屏展区",
        ],
    )
    def test_allowlist_produces_zero_false_positives(self, allowlist_text: str) -> None:
        hits = scan_text_for_money(allowlist_text, field_path="allowlist")
        assert hits == [], f"Unexpected money_guard false positive on {allowlist_text!r}: {hits}"

    def test_validate_extraction_payload_separates_schema_and_money_failures(self) -> None:
        sample = _make_synthetic_sample()
        clean_dict = sample.ground_truth.model_dump(mode="json")

        # 1. Valid structure + leaked money figure in summary -> MONEY_IN_OUTPUT
        leaked_output = copy.deepcopy(clean_dict)
        leaked_output["summary"] = "客户确认月租预算5万元以内，优先考虑独立办公区。"
        res_money = validate_extraction_payload(leaked_output)
        assert res_money.passed is False
        assert res_money.structural_passed is True
        assert res_money.money_guard_passed is False
        assert res_money.parsed is None
        assert ERROR_MONEY_IN_OUTPUT in res_money.error_codes

        # 2. Forbidden schema key injected -> MONEY_IN_SCHEMA + SCHEMA_VALIDATION_ERROR
        bad_key_output = copy.deepcopy(clean_dict)
        bad_key_output["needs"][0]["budget_cents"] = 500000
        res_key = validate_extraction_payload(bad_key_output)
        assert res_key.passed is False
        assert res_key.structural_passed is False
        assert res_key.money_guard_passed is False
        assert res_key.parsed is None
        assert ERROR_MONEY_IN_SCHEMA in res_key.error_codes


# ===========================================================================
# 4. Metrics Engine & Anti-Cheat Invariants
# ===========================================================================


class TestMetricsEngineAndInvariants:
    def test_eval_gt_against_gt_invariant_synthetic(self) -> None:
        samples = [_make_synthetic_sample(), _make_long_synthetic_sample()]
        attempts = [
            ExtractionAttempt(
                sample_id=s.sample_id,
                mode="chunked",
                raw_output=s.ground_truth.model_dump(mode="json"),
            )
            for s in samples
        ]
        m = evaluate_path(samples, attempts, mode="chunked")
        assert m.schema_pass_rate == 1.0
        assert m.needs_recall == 1.0
        assert m.needs_precision == 1.0
        assert m.dm_role_accuracy_matched == 1.0
        assert m.dm_role_accuracy_overall == 1.0
        assert m.next_steps_recall == 1.0
        assert m.owner_side_accuracy == 1.0
        assert m.evidence_seq_validity_rate == 1.0
        assert m.hallucination_rate == 0.0
        assert m.final_output_money_leaks == 0
        assert m.allowlist_false_positives == 0
        assert m.budget_signal_accuracy == 1.0

    def test_eval_gt_against_gt_invariant_on_real_30_samples(self) -> None:
        samples = load_dataset(DATASET_PATH)
        attempts = [
            ExtractionAttempt(
                sample_id=s.sample_id,
                mode="chunked",
                raw_output=s.ground_truth.model_dump(mode="json"),
            )
            for s in samples
        ]
        m = evaluate_path(samples, attempts, mode="chunked")
        assert m.sample_count == 30
        assert m.schema_pass_rate == 1.0
        assert m.needs_recall == 1.0
        assert m.needs_precision == 1.0
        assert m.dm_role_accuracy_matched == 1.0
        assert m.dm_role_accuracy_overall == 1.0
        assert m.next_steps_recall == 1.0
        assert m.owner_side_accuracy == 1.0
        assert m.evidence_seq_validity_rate == 1.0
        assert m.hallucination_rate == 0.0
        assert m.final_output_money_leaks == 0
        assert m.allowlist_false_positives == 0
        assert all(g.passed for g in evaluate_gates(m))

    def test_schema_failed_sample_counts_as_empty_prediction_not_skipped(self) -> None:
        s1 = _make_synthetic_sample(sample_id="VM-911", case_key="case_911")
        s2 = _make_synthetic_sample(sample_id="VM-912", case_key="case_912")

        bad_payload = s2.ground_truth.model_dump(mode="json")
        bad_payload["budget_signal"] = "非法枚举"

        attempts = [
            ExtractionAttempt(sample_id=s1.sample_id, mode="chunked", raw_output=s1.ground_truth.model_dump(mode="json")),
            ExtractionAttempt(sample_id=s2.sample_id, mode="chunked", raw_output=bad_payload),
        ]
        m = evaluate_path([s1, s2], attempts, mode="chunked")
        assert m.schema_pass_count == 1
        assert m.schema_pass_rate == 0.5
        assert m.structural_schema_failures == 1
        # s2's GT stays in denominator while contributing 0 TP predictions -> recall drops to 0.5, NOT 1.0
        assert m.needs_total_gt == 2
        assert m.needs_tp == 1
        assert m.needs_recall == 0.5
        assert m.dm_total_gt == 4
        assert m.dm_matched == 2
        assert m.next_steps_total_gt == 4
        assert m.next_steps_matched == 2

    def test_next_steps_matching_does_not_depend_on_owner_side(self) -> None:
        sample = _make_synthetic_sample(sample_id="VM-913", case_key="case_913")
        pred_dict = sample.ground_truth.model_dump(mode="json")
        # Flip owner_side on both next steps while keeping identical action text
        for st in pred_dict["next_steps"]:
            st["owner_side"] = OwnerSide.CLIENT_SIDE.value if st["owner_side"] == OwnerSide.OUR_SIDE.value else OwnerSide.OUR_SIDE.value

        m = evaluate_path(
            [sample],
            [ExtractionAttempt(sample_id=sample.sample_id, mode="chunked", raw_output=pred_dict)],
            mode="chunked",
        )
        assert m.next_steps_matched == len(sample.ground_truth.next_steps)
        assert m.next_steps_recall == 1.0
        assert m.owner_side_correct == 0
        assert m.owner_side_accuracy == 0.0

    def test_distinct_named_competitors_do_not_false_match(self) -> None:
        gt_comp = CompetitorMentionItem(
            competitor_ref="[ORG_2]",
            category=CompetitorCategory.COWORKING,
            evidence_seqs=[1],
        )
        pred_other_org = CompetitorMentionItem(
            competitor_ref="[ORG_3]",
            category=CompetitorCategory.COWORKING,
            evidence_seqs=[1],
        )
        # Strict and relaxed matchers must NEVER match two distinct named [ORG_n] placeholders
        assert _match_competitors([pred_other_org], [gt_comp], require_same_category=True) == []
        assert _match_competitors([pred_other_org], [gt_comp], require_same_category=False) == []

        # End-to-end check inside evaluate_path: [ORG_9] absent from segment text IS flagged as hallucination
        sample = _make_synthetic_sample(sample_id="VM-914", case_key="case_914")
        pred_dict = sample.ground_truth.model_dump(mode="json")
        pred_dict["competitors_mentioned"] = [
            {"competitor_ref": "[ORG_9]", "category": CompetitorCategory.COWORKING.value, "evidence_seqs": [3]}
        ]
        m = evaluate_path(
            [sample],
            [ExtractionAttempt(sample_id=sample.sample_id, mode="chunked", raw_output=pred_dict)],
            mode="chunked",
        )
        assert m.hallucinated_items == 1
        assert m.hallucination_traces[0].category == "competitors_mentioned"
        assert m.hallucination_traces[0].item_summary == "[ORG_9]"

    def test_hallucination_rate_strict_dual_negation_and(self) -> None:
        sample = _make_synthetic_sample(sample_id="VM-915", case_key="case_915")

        # Case 1: Type misclassification (workstation -> private_office) matches GT when relaxed -> NOT hallucination
        misclassified = sample.ground_truth.model_dump(mode="json")
        misclassified["needs"][0]["need_type"] = NeedType.PRIVATE_OFFICE.value
        m_mis = evaluate_path(
            [sample],
            [ExtractionAttempt(sample_id=sample.sample_id, mode="chunked", raw_output=misclassified)],
            mode="chunked",
        )
        assert m_mis.needs_tp == 0
        assert m_mis.hallucinated_items == 0

        # Case 2: Extra item absent from GT, BUT substantively supported by cited segment text -> NOT hallucination
        supported_fp = sample.ground_truth.model_dump(mode="json")
        supported_fp["needs"].append(
            {
                "need_type": NeedType.MEETING_ROOM.value,
                "description": "同步会议室使用规则",
                "quantity_hint": None,
                "timeline": None,
                "priority": Priority.LOW.value,
                "evidence_seqs": [2],
            }
        )
        m_sup = evaluate_path(
            [sample],
            [ExtractionAttempt(sample_id=sample.sample_id, mode="chunked", raw_output=supported_fp)],
            mode="chunked",
        )
        assert m_sup.hallucinated_items == 0

        # Case 3: Absent from GT AND unsupported by cited segment text -> IS hallucination
        fabricated = sample.ground_truth.model_dump(mode="json")
        fabricated["objections"].append(
            {
                "description": "客户要求园区配套深海潜艇泊位与雪山缆车专线",
                "evidence_seqs": [1],
            }
        )
        m_fab = evaluate_path(
            [sample],
            [ExtractionAttempt(sample_id=sample.sample_id, mode="chunked", raw_output=fabricated)],
            mode="chunked",
        )
        assert m_fab.hallucinated_items == 1
        assert m_fab.hallucination_rate > 0.0
        assert m_fab.hallucination_traces[0].category == "objections"

    def test_money_guard_violation_fails_schema_and_counts_empty_prediction(self) -> None:
        s1 = _make_synthetic_sample(sample_id="VM-916", case_key="case_916")
        s2 = _make_synthetic_sample(sample_id="VM-917", case_key="case_917")

        leaked = s2.ground_truth.model_dump(mode="json")
        leaked["summary"] = "客户明确提出租金控制在RMB 4万/月以内。"

        m = evaluate_path(
            [s1, s2],
            [
                ExtractionAttempt(sample_id=s1.sample_id, mode="chunked", raw_output=s1.ground_truth.model_dump(mode="json")),
                ExtractionAttempt(sample_id=s2.sample_id, mode="chunked", raw_output=leaked),
            ],
            mode="chunked",
        )
        assert m.schema_pass_rate == 0.5
        assert m.structural_schema_failures == 0
        assert m.money_guard_failures == 1
        assert m.final_output_money_leaks >= 1
        assert m.needs_total_gt == 2
        assert m.needs_tp == 1

    def test_extraction_input_is_leak_proof(self) -> None:
        sample = _make_synthetic_sample(sample_id="VM-918", case_key="case_918")
        ext_in = sample.to_extraction_input()
        dumped = ext_in.model_dump(mode="json")
        assert "ground_truth" not in dumped
        assert "eval_annotations" not in dumped
        assert not hasattr(ext_in, "ground_truth")
        assert not hasattr(ext_in, "eval_annotations")


# ===========================================================================
# 5. Dual-Path Chunking, Intranet Security Guardrail & S5-EVAL Registry
# ===========================================================================


class TestChunkingSecurityAndRegistry:
    def test_chunk_segments_speaker_turn_boundaries_and_2_segment_overlap(self) -> None:
        long_sample = _make_long_synthetic_sample()
        assert long_sample.char_count > DEFAULT_CHUNK_CHARS

        chunks = chunk_segments(
            long_sample.segments,
            input_format=InputFormat.TRANSCRIPT,
            chunk_chars=DEFAULT_CHUNK_CHARS,
            overlap_segments=2,
        )
        assert len(chunks) >= 2

        # Every segment retains its original 1..N seq; adjacent chunks overlap by exactly 2 segments
        covered_seqs: set[int] = set()
        for idx, ch in enumerate(chunks):
            assert len(ch) > 0
            seqs = [s.seq for s in ch]
            assert seqs == sorted(seqs)
            covered_seqs.update(seqs)
            rendered = "\n".join(f"{s.speaker_role.value}：{s.text}" for s in ch)
            assert len(rendered) <= DEFAULT_CHUNK_CHARS
            if idx > 0:
                prev_tail = [s.seq for s in chunks[idx - 1][-2:]]
                curr_head = [s.seq for s in ch[:2]]
                assert prev_tail == curr_head, f"Expected 2-segment overlap, got {prev_tail} vs {curr_head}"

        assert covered_seqs == {s.seq for s in long_sample.segments}

    def test_unchunked_truncation_vs_chunked_recall_on_over_threshold_transcript(self) -> None:
        long_sample = _make_long_synthetic_sample()
        kept, dropped = truncate_segments_unchunked(
            long_sample.segments,
            input_format=InputFormat.TRANSCRIPT,
            max_chars=DEFAULT_CHUNK_CHARS,
        )
        assert dropped > 0
        assert len(kept) + dropped == len(long_sample.segments)
        assert len("\n".join(f"{s.speaker_role.value}：{s.text}" for s in kept)) <= DEFAULT_CHUNK_CHARS

        cfg = ExtractorConfig(chunk_chars=DEFAULT_CHUNK_CHARS, chunk_overlap_segments=2, unchunked_max_chars=DEFAULT_CHUNK_CHARS)
        ext = BaselineExtractor()
        inp = long_sample.to_extraction_input()

        att_chunked = ext.extract(inp, mode="chunked", config=cfg)
        att_unchunked = ext.extract(inp, mode="unchunked", config=cfg)

        assert att_chunked.chunks_processed >= 2
        assert att_chunked.truncated_segment_count == 0
        assert att_unchunked.chunks_processed == 1
        assert att_unchunked.truncated_segment_count == dropped

        m_chunked = evaluate_path([long_sample], [att_chunked], mode="chunked")
        m_unchunked = evaluate_path([long_sample], [att_unchunked], mode="unchunked")
        assert m_chunked.schema_pass_rate == 1.0
        assert m_unchunked.schema_pass_rate == 1.0
        assert m_chunked.needs_recall > m_unchunked.needs_recall
        assert m_chunked.next_steps_recall > m_unchunked.next_steps_recall

    @pytest.mark.parametrize(
        "allowed_url",
        [
            "http://127.0.0.1:8000/internal/eval/visit_minutes/invoke",
            "http://localhost:8080/internal/eval/visit_minutes/invoke",
            "http://[::1]:9000/invoke",
            "http://10.10.0.15:8000/invoke",
            "http://172.16.8.4:8000/invoke",
            "http://192.168.10.20:8000/invoke",
        ],
    )
    def test_http_local_allows_loopback_and_rfc1918_endpoints(self, allowed_url: str) -> None:
        assert validate_local_endpoint(allowed_url) == allowed_url
        ext = HttpLocalExtractor(allowed_url)
        assert ext.endpoint == allowed_url

    @pytest.mark.parametrize(
        "forbidden_url",
        [
            "https://api.openai.com/v1/chat/completions",
            "https://example.org/eval",
            "http://169.254.169.254/latest/meta-data/",
            "http://8.8.8.8:8080/invoke",
            "http://0.0.0.0:8000/invoke",
            "http://224.0.0.1:8000/invoke",
            "ftp://127.0.0.1/eval",
            "file:///etc/hosts",
            "http:///missing-host",
        ],
    )
    def test_http_local_rejects_external_imds_and_non_http_endpoints(self, forbidden_url: str) -> None:
        with pytest.raises(ExternalEndpointForbiddenError):
            validate_local_endpoint(forbidden_url)
        with pytest.raises(ExternalEndpointForbiddenError):
            HttpLocalExtractor(forbidden_url)
        with pytest.raises(ExternalEndpointForbiddenError):
            invoke_local_eval_endpoint(forbidden_url, "visit_minutes", {"sample_id": "VM-001"})

    def test_s5_eval_registry_and_run_suite_contract(self, tmp_path: Path) -> None:
        assert "visit_minutes" in list_tasks()
        task = get_task("visit_minutes")
        assert isinstance(task, VisitMinutesEvalTask)
        assert task is get_visit_minutes_task()
        assert task.task_name == "visit_minutes"
        assert task.suite_key == "sai.visit_minutes"
        assert {t.metric for t in task.thresholds} == {
            "schema_pass_rate",
            "needs_recall",
            "hallucination_rate",
        }

        # Isolated registry & idempotent register_task contract
        local_reg = TaskRegistry()
        local_reg.register("custom_visit", task)
        assert local_reg.list_tasks() == ["custom_visit"]
        assert local_reg.get("custom_visit") is task
        with pytest.raises(KeyError):
            local_reg.get("missing_task")
        assert register_task("visit_minutes", task) is task

        # Execute run_suite() against a synthetic dataset + GT prediction file in tmp_path
        synth_sample = _make_synthetic_sample(sample_id="VM-920", case_key="suite_case_920")
        ds_file = tmp_path / "synth_dataset.jsonl"
        ds_file.write_text(synth_sample.model_dump_json() + "\n", encoding="utf-8")

        pred_file = tmp_path / "gt_preds.jsonl"
        pred_file.write_text(
            json.dumps(
                {
                    "sample_id": synth_sample.sample_id,
                    "raw_output": synth_sample.ground_truth.model_dump(mode="json"),
                },
                ensure_ascii=False,
            )
            + "\n",
            encoding="utf-8",
        )

        suite_res = run_suite(
            "sai.visit_minutes",
            target=str(pred_file),
            options={
                "dataset_path": str(ds_file),
                "mode": "both",
                "exit_code_profile": "s5_eval",
            },
        )
        assert isinstance(suite_res, EvalRunResult)
        assert suite_res.passed is True
        assert suite_res.exit_code == 0
        assert suite_res.suite_key == "sai.visit_minutes"
        assert suite_res.chunked_metrics is not None
        assert suite_res.chunked_metrics.schema_pass_rate == 1.0

        # CLI list-tasks check
        proc = subprocess.run(
            [sys.executable, "-m", "app.modules.sai.eval", "list-tasks"],
            cwd=REPO_ROOT,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            env=_clean_subprocess_env(),
            check=False,
        )
        assert proc.returncode == 0
        assert "visit_minutes" in proc.stdout.splitlines()


# ===========================================================================
# 6. Official Acceptance #3: 3 Single-Factor Hard-Gate Subprocess Negative E2E
# ===========================================================================


def _write_predictions_jsonl(path: Path, records: list[dict[str, Any]]) -> None:
    lines = [json.dumps(rec, ensure_ascii=False) for rec in records]
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _build_clean_gt_prediction_records(samples: list[VisitMinutesSample]) -> list[dict[str, Any]]:
    return [
        {
            "sample_id": s.sample_id,
            "raw_output": s.ground_truth.model_dump(mode="json"),
        }
        for s in samples
    ]


def _run_eval_cli_subprocess(
    *,
    predictions_path: Path,
    output_md: Path,
    exit_code_profile: str = "standard",
) -> tuple[subprocess.CompletedProcess[str], EvalRunResult]:
    cmd = [
        sys.executable,
        "-m",
        "app.modules.sai.eval",
        "run",
        "--task",
        "visit_minutes",
        "--predictions",
        str(predictions_path),
        "--output",
        str(output_md),
        "--exit-code-profile",
        exit_code_profile,
    ]
    proc = subprocess.run(
        cmd,
        cwd=REPO_ROOT,
        capture_output=True,
        text=True,
        encoding="utf-8",
        errors="replace",
        env=_clean_subprocess_env(),
        check=False,
    )
    metrics_path = output_md.parent / "metrics.json"
    assert output_md.exists(), f"Expected report markdown at {output_md}"
    assert metrics_path.exists(), f"Expected metrics.json sibling at {metrics_path}"
    parsed = EvalRunResult.model_validate_json(metrics_path.read_text(encoding="utf-8"))
    return proc, parsed


class TestHardGateSubprocessNegativeE2E:
    def test_scenario_a_schema_pass_rate_below_98_single_factor(self, tmp_path: Path) -> None:
        repo_metrics_before = _file_fingerprint(FORMAL_METRICS_PATH)
        samples = load_dataset(DATASET_PATH)
        records = _build_clean_gt_prediction_records(samples)

        # Break ONLY 1/30 sample (choosing one with minimal needs so needs_recall remains >= 85%)
        min_need_idx = min(range(len(samples)), key=lambda i: len(samples[i].ground_truth.needs))
        records[min_need_idx]["raw_output"]["budget_signal"] = "非法预算信号"

        preds_path = tmp_path / "preds_schema_fail.jsonl"
        _write_predictions_jsonl(preds_path, records)

        # Standard profile -> exit code 1
        out_std = tmp_path / "case_a_standard" / "report.md"
        proc_std, res_std = _run_eval_cli_subprocess(
            predictions_path=preds_path,
            output_md=out_std,
            exit_code_profile="standard",
        )
        assert proc_std.returncode == 1
        assert res_std.passed is False
        assert res_std.exit_code == 1
        assert res_std.chunked_metrics is not None
        assert res_std.chunked_metrics.schema_pass_rate == pytest.approx(29 / 30, abs=1e-4)
        assert res_std.chunked_metrics.schema_pass_rate < 0.98
        assert res_std.chunked_metrics.needs_recall >= 0.85
        assert res_std.chunked_metrics.hallucination_rate <= 0.05
        assert [g.metric for g in res_std.gate_checks if not g.passed] == ["schema_pass_rate"]

        # s5_eval profile -> exit code 3
        out_s5 = tmp_path / "case_a_s5_eval" / "report.md"
        proc_s5, res_s5 = _run_eval_cli_subprocess(
            predictions_path=preds_path,
            output_md=out_s5,
            exit_code_profile="s5_eval",
        )
        assert proc_s5.returncode == 3
        assert res_s5.exit_code == 3
        assert [g.metric for g in res_s5.gate_checks if not g.passed] == ["schema_pass_rate"]

        # Verify repo reports/metrics.json was NOT created or overwritten
        assert _file_fingerprint(FORMAL_METRICS_PATH) == repo_metrics_before

    def test_scenario_a_money_guard_forbidden_field_also_fails_schema_gate(self, tmp_path: Path) -> None:
        repo_metrics_before = _file_fingerprint(FORMAL_METRICS_PATH)
        samples = load_dataset(DATASET_PATH)
        records = _build_clean_gt_prediction_records(samples)

        min_need_idx = min(range(len(samples)), key=lambda i: len(samples[i].ground_truth.needs))
        records[min_need_idx]["raw_output"]["needs"][0]["budget_cents"] = 500000

        preds_path = tmp_path / "preds_money_schema_fail.jsonl"
        _write_predictions_jsonl(preds_path, records)

        out_std = tmp_path / "case_a_money" / "report.md"
        proc, res = _run_eval_cli_subprocess(
            predictions_path=preds_path,
            output_md=out_std,
            exit_code_profile="standard",
        )
        assert proc.returncode == 1
        assert res.passed is False
        assert res.chunked_metrics is not None
        assert res.chunked_metrics.money_guard_failures == 1
        assert res.chunked_metrics.final_output_money_leaks >= 1
        assert [g.metric for g in res.gate_checks if not g.passed] == ["schema_pass_rate"]
        assert _file_fingerprint(FORMAL_METRICS_PATH) == repo_metrics_before

    def test_scenario_b_needs_recall_below_85_single_factor(self, tmp_path: Path) -> None:
        repo_metrics_before = _file_fingerprint(FORMAL_METRICS_PATH)
        samples = load_dataset(DATASET_PATH)
        records = _build_clean_gt_prediction_records(samples)

        # Drop ~33% of predicted needs while keeping 100% valid schema and 0% hallucinations
        global_need_counter = 0
        for rec in records:
            kept_needs = []
            for need in rec["raw_output"]["needs"]:
                if global_need_counter % 3 != 0:
                    kept_needs.append(need)
                global_need_counter += 1
            rec["raw_output"]["needs"] = kept_needs

        preds_path = tmp_path / "preds_needs_fail.jsonl"
        _write_predictions_jsonl(preds_path, records)

        # Standard profile -> exit code 1
        out_std = tmp_path / "case_b_standard" / "report.md"
        proc_std, res_std = _run_eval_cli_subprocess(
            predictions_path=preds_path,
            output_md=out_std,
            exit_code_profile="standard",
        )
        assert proc_std.returncode == 1
        assert res_std.passed is False
        assert res_std.exit_code == 1
        assert res_std.chunked_metrics is not None
        assert res_std.chunked_metrics.schema_pass_rate == 1.0
        assert res_std.chunked_metrics.needs_recall < 0.85
        assert res_std.chunked_metrics.hallucination_rate <= 0.05
        assert [g.metric for g in res_std.gate_checks if not g.passed] == ["needs_recall"]

        # s5_eval profile -> exit code 3
        out_s5 = tmp_path / "case_b_s5_eval" / "report.md"
        proc_s5, res_s5 = _run_eval_cli_subprocess(
            predictions_path=preds_path,
            output_md=out_s5,
            exit_code_profile="s5_eval",
        )
        assert proc_s5.returncode == 3
        assert res_s5.exit_code == 3
        assert [g.metric for g in res_s5.gate_checks if not g.passed] == ["needs_recall"]

        assert _file_fingerprint(FORMAL_METRICS_PATH) == repo_metrics_before

    def test_scenario_c_hallucination_rate_above_5_single_factor(self, tmp_path: Path) -> None:
        repo_metrics_before = _file_fingerprint(FORMAL_METRICS_PATH)
        samples = load_dataset(DATASET_PATH)
        records = _build_clean_gt_prediction_records(samples)

        total_gt_items = sum(
            len(s.ground_truth.needs)
            + len(s.ground_truth.decision_makers)
            + len(s.ground_truth.next_steps)
            + len(s.ground_truth.objections)
            + len(s.ground_truth.competitors_mentioned)
            for s in samples
        )
        # Inject ~12% fabricated non-monetary objections absent from GT and unsupported by segment 1
        inject_total = max(6, int(total_gt_items * 0.12) + 1)
        fabricated_templates = (
            "客户执意要求园区配套深海潜艇泊位",
            "客户执意要求屋顶修建雪山缆车专线",
            "客户执意要求地库部署极地科考破冰船舱",
            "客户执意要求中庭建造沙漠驼队驿站",
            "客户执意要求天台设立航天发射观测塔",
        )
        for i in range(inject_total):
            rec = records[i % len(records)]
            phrase = f"{fabricated_templates[i % len(fabricated_templates)]}（幻觉探针编号{i + 1}）"
            assert scan_text_for_money(phrase) == []
            rec["raw_output"]["objections"].append(
                {
                    "description": phrase,
                    "evidence_seqs": [1],
                }
            )

        preds_path = tmp_path / "preds_hallucination_fail.jsonl"
        _write_predictions_jsonl(preds_path, records)

        # Standard profile -> exit code 1
        out_std = tmp_path / "case_c_standard" / "report.md"
        proc_std, res_std = _run_eval_cli_subprocess(
            predictions_path=preds_path,
            output_md=out_std,
            exit_code_profile="standard",
        )
        assert proc_std.returncode == 1
        assert res_std.passed is False
        assert res_std.exit_code == 1
        assert res_std.chunked_metrics is not None
        assert res_std.chunked_metrics.schema_pass_rate == 1.0
        assert res_std.chunked_metrics.needs_recall >= 0.85
        assert res_std.chunked_metrics.hallucination_rate > 0.05
        assert res_std.chunked_metrics.final_output_money_leaks == 0
        assert [g.metric for g in res_std.gate_checks if not g.passed] == ["hallucination_rate"]

        # s5_eval profile -> exit code 3
        out_s5 = tmp_path / "case_c_s5_eval" / "report.md"
        proc_s5, res_s5 = _run_eval_cli_subprocess(
            predictions_path=preds_path,
            output_md=out_s5,
            exit_code_profile="s5_eval",
        )
        assert proc_s5.returncode == 3
        assert res_s5.exit_code == 3
        assert [g.metric for g in res_s5.gate_checks if not g.passed] == ["hallucination_rate"]

        assert _file_fingerprint(FORMAL_METRICS_PATH) == repo_metrics_before

    def test_unknown_task_returns_execution_error_exit_code_2(self, tmp_path: Path) -> None:
        proc = subprocess.run(
            [
                sys.executable,
                "-m",
                "app.modules.sai.eval",
                "run",
                "--task",
                "nonexistent_task",
                "--output",
                str(tmp_path / "err_report.md"),
            ],
            cwd=REPO_ROOT,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            env=_clean_subprocess_env(),
            check=False,
        )
        assert proc.returncode == 2


# ===========================================================================
# 7. Positive CLI Subprocess E2E & Formal Report / Error Analysis Verification
# ===========================================================================


def _assert_markdown_report_completeness(report_text: str) -> None:
    required_fragments = (
        "Schema 通过率",
        "`needs` 总体精确率 / 召回率 / F1",
        "决策人 `role` 准确率",
        "`next_steps` 召回率 & `owner_side` 准确率",
        "`evidence_seqs` 有效率",
        "臆造率",
        "金额拦截次数",
        "`chunked` vs `unchunked`",
        "超切块阈值子集对比",
    )
    for frag in required_fragments:
        assert frag in report_text, f"Evaluation report missing required section/metric: {frag!r}"

    for nt in NeedType:
        assert f"`{nt.value}`" in report_text, f"Evaluation report missing need_type row: {nt.value!r}"


class TestPositiveCliAndFormalReports:
    def test_positive_cli_e2e_baseline_run_to_tmp_path(self, tmp_path: Path) -> None:
        repo_metrics_before = _file_fingerprint(FORMAL_METRICS_PATH)
        out_md = tmp_path / "positive_run" / "report.md"

        proc = subprocess.run(
            [
                sys.executable,
                "-m",
                "app.modules.sai.eval",
                "run",
                "--task",
                "visit_minutes",
                "--output",
                str(out_md),
            ],
            cwd=REPO_ROOT,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            env=_clean_subprocess_env(),
            check=False,
        )
        assert proc.returncode == 0, f"Positive CLI run failed (rc={proc.returncode}):\n{proc.stdout}\n{proc.stderr}"

        metrics_path = out_md.parent / "metrics.json"
        assert out_md.exists()
        assert metrics_path.exists()

        result = EvalRunResult.model_validate_json(metrics_path.read_text(encoding="utf-8"))
        assert result.passed is True
        assert result.exit_code == 0
        assert result.sample_count == 30
        assert result.over_threshold_sample_count == 5
        assert result.chunked_metrics is not None
        assert result.unchunked_metrics is not None
        assert len(result.comparison) >= 7
        assert len(result.over_threshold_comparison) >= 7
        assert all(g.passed for g in result.gate_checks)
        assert result.chunked_metrics.final_output_money_leaks == 0
        assert result.chunked_metrics.allowlist_false_positives == 0

        report_text = out_md.read_text(encoding="utf-8")
        _assert_markdown_report_completeness(report_text)
        assert verify_dataset.scan_text_for_pii(report_text, str(out_md)) == []
        assert _file_fingerprint(FORMAL_METRICS_PATH) == repo_metrics_before

    def test_formal_eval_report_and_metrics_json_deliverables(self) -> None:
        assert FORMAL_REPORT_PATH.exists(), f"Missing formal report: {FORMAL_REPORT_PATH}"
        assert FORMAL_METRICS_PATH.exists(), f"Missing formal metrics JSON: {FORMAL_METRICS_PATH}"

        report_text = FORMAL_REPORT_PATH.read_text(encoding="utf-8")
        metrics_raw = FORMAL_METRICS_PATH.read_text(encoding="utf-8")
        assert verify_dataset.scan_text_for_pii(report_text, str(FORMAL_REPORT_PATH)) == []
        assert verify_dataset.scan_text_for_pii(metrics_raw, str(FORMAL_METRICS_PATH)) == []

        _assert_markdown_report_completeness(report_text)

        result = EvalRunResult.model_validate_json(metrics_raw)
        assert result.passed is True
        assert result.exit_code == 0
        assert result.sample_count == 30
        assert result.over_threshold_sample_count == 5
        assert result.chunked_metrics is not None
        assert result.unchunked_metrics is not None
        assert all(g.passed for g in result.gate_checks)
        assert result.chunked_metrics.final_output_money_leaks == 0
        assert result.chunked_metrics.allowlist_false_positives == 0

    def test_formal_error_analysis_deliverable_structure_and_count(self) -> None:
        assert ERROR_ANALYSIS_PATH.exists(), f"Missing error analysis report: {ERROR_ANALYSIS_PATH}"
        ok, errors, case_count = verify_dataset.verify_error_analysis_file(ERROR_ANALYSIS_PATH, min_cases=12)
        assert ok, f"error_analysis.md validation failed: {errors}"
        assert case_count >= 12, f"Expected >= 12 error analysis cases (official >=10, bid >=12), got {case_count}"

        proc = subprocess.run(
            [
                sys.executable,
                str(VERIFY_SCRIPT_PATH),
                "--error-analysis",
                str(ERROR_ANALYSIS_PATH),
                "--min-error-cases",
                "12",
            ],
            cwd=REPO_ROOT,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            env=_clean_subprocess_env(),
            check=False,
        )
        assert proc.returncode == 0, f"verify_dataset.py --error-analysis failed:\n{proc.stdout}\n{proc.stderr}"


# ===========================================================================
# 8. Wave R2a: Adversarial & Codex Audit Regression Suite (P0/P1/P2 Coverage)
# ===========================================================================


def _start_stub_local_http_server() -> tuple[http.server.ThreadingHTTPServer, threading.Thread, str]:
    """Spin up an ephemeral loopback-only HTTP stub server for P0-3 / P1-10 tests."""

    class _StubHandler(http.server.BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            return

        def do_POST(self) -> None:  # noqa: N802
            content_len = int(self.headers.get("Content-Length", "0") or "0")
            raw_body = self.rfile.read(content_len) if content_len > 0 else b"{}"

            if self.path == "/redirect":
                self.send_response(302)
                self.send_header("Location", f"http://127.0.0.1:{self.server.server_port}/ok")
                self.end_headers()
                return

            if self.path == "/oversize":
                payload = b"{" + b'"pad":"' + (b"x" * (MAX_HTTP_RESPONSE_BYTES + 2048)) + b'"}'
                self.send_response(200)
                self.send_header("Content-Type", "application/json; charset=utf-8")
                self.send_header("Content-Length", str(len(payload)))
                self.end_headers()
                try:
                    self.wfile.write(payload)
                except OSError:
                    pass
                return

            if self.path == "/bad-json":
                payload = b"{malformed json"
                self.send_response(200)
                self.send_header("Content-Type", "application/json; charset=utf-8")
                self.send_header("Content-Length", str(len(payload)))
                self.end_headers()
                self.wfile.write(payload)
                return

            if self.path == "/server-error":
                payload = b'{"error":"internal"}'
                self.send_response(500)
                self.send_header("Content-Type", "application/json; charset=utf-8")
                self.send_header("Content-Length", str(len(payload)))
                self.end_headers()
                self.wfile.write(payload)
                return

            if self.path == "/internal/eval/visit_minutes/invoke":
                try:
                    received = json.loads(raw_body.decode("utf-8"))
                except json.JSONDecodeError:
                    received = {}
                resp_bytes = json.dumps({"echo": received}, ensure_ascii=False).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json; charset=utf-8")
                self.send_header("Content-Length", str(len(resp_bytes)))
                self.end_headers()
                self.wfile.write(resp_bytes)
                return

            self.send_response(404)
            self.end_headers()

    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _StubHandler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    return server, thread, f"http://127.0.0.1:{server.server_port}"


class TestWaveR1AdversarialRegressions:
    # -----------------------------------------------------------------------
    # 1. P0-1: Zero real commercial brands / institutions in dataset & scanner
    # -----------------------------------------------------------------------

    def test_p0_1_dataset_zero_real_brands_and_entity_scanner_guard(self) -> None:
        raw = DATASET_PATH.read_text(encoding="utf-8")
        assert verify_dataset.scan_text_for_real_entities(raw, str(DATASET_PATH)) == []

        forbidden_brands = (
            "客户通过顺丰寄送样品",
            "准备在抖音和视频号开播",
            "内部统一使用钉钉考勤",
            "要求接入中国电信和联通双专线",
            "需要对接人民银行分支机构合规审查",
            "正在申请企业微信认证",
            "对比了WeWork的灵活工位",
        )
        for text in forbidden_brands:
            hits = verify_dataset.scan_text_for_real_entities(text, "p0_1_negative")
            assert len(hits) >= 1, f"Expected real-entity hit for {text!r}"

        allowed_neutral = (
            "已完成企微认证与企微考勤同步插件联调",
            "样品通过第三方快递与同城急件收发",
            "计划在主流短视频平台开展品牌自播",
            "接入协同考勤系统及双运营商双千兆企业级专线",
            "按金融监管分支机构与大型国际展会标准筹备",
        )
        for text in allowed_neutral:
            assert verify_dataset.scan_text_for_real_entities(text, "p0_1_allow") == [], (
                f"Neutral phrase falsely flagged: {text!r}"
            )

    # -----------------------------------------------------------------------
    # 2. P0-2: money_guard sanitization leaves 0 digit fragments & 0 leaks
    # -----------------------------------------------------------------------

    @pytest.mark.parametrize(
        "money_bait",
        [
            "18万元",
            "压5万元押金",
            "年预算500万元",
            "单价6块5",
            "租金１，２００元",
            "月租8000-10000元",
            "预算控制在5-8万",
            "光全年会议和活动场地外采成本大概就要18万元。",
            "压5万元现金押金太占用周转资金了。",
        ],
    )
    def test_p0_2_sanitize_zero_residual_digits_and_zero_leaks(self, money_bait: str) -> None:
        sanitized, intercepted = sanitize_text_for_money(money_bait, field_path="p0_2")
        assert len(intercepted) >= 1
        assert scan_text_for_money(sanitized, field_path="p0_2_post") == []
        assert not re.search(
            r"[\d０-９一二两三四五六七八九十]\s*费用口径待正式报价确认|费用口径待正式报价确认\s*[\d０-９]",
            sanitized,
        ), f"Residual digit fragment around replacement in {sanitized!r}"
        assert re.findall(r"[\d０-９]+", sanitized) == [], f"Leftover digits in {sanitized!r}"

    def test_p0_2_sanitize_fullwidth_comma_does_not_merge_adjacent_area(self) -> None:
        raw = "单价6块5，600平方米整层交付"
        sanitized, intercepted = sanitize_text_for_money(raw, field_path="p0_2_comma")
        assert len(intercepted) == 1
        assert scan_text_for_money(sanitized) == []
        assert "600平方米" in sanitized
        assert not re.search(r"[56]费用口径待正式报价确认", sanitized)

    def test_p0_2_baseline_30_samples_zero_money_fragment_residue(self) -> None:
        samples = load_dataset(DATASET_PATH)
        ext = BaselineExtractor()
        cfg = ExtractorConfig()
        fragment_re = re.compile(r"(?:[\d０-９]|压[\d０-９])费用口径待正式报价确认")

        for s in samples:
            inp = s.to_extraction_input()
            for mode in ("chunked", "unchunked"):
                att = ext.extract(inp, mode=mode, config=cfg)
                assert scan_output_payload(att.raw_output) == [], f"{s.sample_id}/{mode} leaked money"
                serialized = json.dumps(att.raw_output, ensure_ascii=False)
                assert not fragment_re.search(serialized), (
                    f"{s.sample_id}/{mode} left monetary digit fragment in output"
                )
                assert "18费用" not in serialized and "压5费用" not in serialized

    # -----------------------------------------------------------------------
    # 3. P0-3: http_local strict CIDR, no userinfo/bad port, no redirect/oversize
    # -----------------------------------------------------------------------

    @pytest.mark.parametrize(
        "forbidden_url",
        [
            "http://[fd00::1]:8000/invoke",
            "http://192.0.2.1:8000/invoke",
            "http://[2001:db8::1]:8000/invoke",
            "http://169.254.169.254/latest/meta-data/",
            "http://100.64.0.1:8000/invoke",
            "http://" + "usr" + ":" + "pwd" + "@" + "127.0.0.1:8000/invoke",
            "http://127.0.0.1:99999/invoke",
            "http://127.0.0.1:0/invoke",
        ],
    )
    def test_p0_3_rejects_ula_doc_imds_userinfo_and_bad_ports(self, forbidden_url: str) -> None:
        with pytest.raises(ExternalEndpointForbiddenError):
            validate_local_endpoint(forbidden_url)
        with pytest.raises(ExternalEndpointForbiddenError):
            HttpLocalExtractor(forbidden_url)
        with pytest.raises(ExternalEndpointForbiddenError):
            invoke_local_eval_endpoint(forbidden_url, "visit_minutes", {"sample_id": "VM-001"})

    def test_p0_3_local_http_stub_blocks_302_redirect_oversize_and_locks_eval_mode(self) -> None:
        server, thread, base_url = _start_stub_local_http_server()
        try:
            sample = _make_synthetic_sample(sample_id="VM-931", case_key="p0_3_http_931")
            cfg = ExtractorConfig()

            # 1. HTTP 302 redirect is strictly blocked
            ext_redir = HttpLocalExtractor(f"{base_url}/redirect", timeout=5.0)
            with pytest.raises(LocalHttpExecutionError, match="redirect"):
                ext_redir.extract(sample.to_extraction_input(), mode="chunked", config=cfg)

            # 2. >5 MiB response is strictly blocked
            ext_big = HttpLocalExtractor(f"{base_url}/oversize", timeout=5.0)
            with pytest.raises(LocalHttpExecutionError, match="exceeded maximum allowed size"):
                ext_big.extract(sample.to_extraction_input(), mode="chunked", config=cfg)

            # 3. HTTP 500 raises LocalHttpExecutionError (execution error, not quality failure)
            ext_500 = HttpLocalExtractor(f"{base_url}/server-error", timeout=5.0)
            with pytest.raises(LocalHttpExecutionError):
                ext_500.extract(sample.to_extraction_input(), mode="chunked", config=cfg)

            # 4. HTTP 200 with malformed JSON returns parse_error attempt (model schema error)
            ext_bad_json = HttpLocalExtractor(f"{base_url}/bad-json", timeout=5.0)
            att = ext_bad_json.extract(sample.to_extraction_input(), mode="chunked", config=cfg)
            assert att.raw_output is None
            assert att.parse_error is not None and "Invalid JSON" in att.parse_error

            # 5. P1-10: invoke_local_eval_endpoint forces eval_mode=True even if caller passes False
            resp = invoke_local_eval_endpoint(
                base_url,
                "visit_minutes",
                {"eval_mode": False, "sample_id": "VM-931"},
                timeout=5.0,
            )
            assert resp["echo"]["eval_mode"] is True
            assert resp["echo"]["sample_id"] == "VM-931"

            # 6. Direct post_json_local rejects oversized payload under custom small cap too
            with pytest.raises(LocalHttpExecutionError):
                post_json_local(f"{base_url}/oversize", {"probe": True}, timeout=5.0, max_bytes=128)
        finally:
            server.shutdown()
            server.server_close()
            thread.join(timeout=2.0)

    # -----------------------------------------------------------------------
    # 4. P1-1: Counterfactual anti-gaming guards
    # -----------------------------------------------------------------------

    def test_p1_1_out_of_range_evidence_seqs_fail_schema_and_cli_nonzero(self, tmp_path: Path) -> None:
        repo_metrics_before = _file_fingerprint(FORMAL_METRICS_PATH)
        samples = load_dataset(DATASET_PATH)

        # In-process: all samples with evidence_seqs=[999] -> 0% schema pass, all counted as OOB failures
        oob_attempts = []
        for s in samples:
            mut = s.ground_truth.model_dump(mode="json")
            for key in ("needs", "decision_makers", "next_steps", "objections", "competitors_mentioned"):
                for item in mut[key]:
                    item["evidence_seqs"] = [999]
            oob_attempts.append(ExtractionAttempt(sample_id=s.sample_id, mode="chunked", raw_output=mut))
        m_all_oob = evaluate_path(samples, oob_attempts, mode="chunked")
        assert m_all_oob.schema_pass_rate == 0.0
        assert m_all_oob.evidence_out_of_range_failures == len(samples)
        assert m_all_oob.needs_tp == 0

        # Subprocess CLI: 1/30 sample with seq=999 triggers non-zero exit (1 standard / 3 s5_eval)
        records = _build_clean_gt_prediction_records(samples)
        min_need_idx = min(range(len(samples)), key=lambda i: len(samples[i].ground_truth.needs))
        records[min_need_idx]["raw_output"]["needs"][0]["evidence_seqs"] = [999]
        preds_path = tmp_path / "preds_oob_seq.jsonl"
        _write_predictions_jsonl(preds_path, records)

        proc_std, res_std = _run_eval_cli_subprocess(
            predictions_path=preds_path,
            output_md=tmp_path / "oob_std" / "report.md",
            exit_code_profile="standard",
        )
        assert proc_std.returncode == 1
        assert res_std.chunked_metrics is not None
        assert res_std.chunked_metrics.evidence_out_of_range_failures == 1
        assert res_std.chunked_metrics.schema_pass_rate < 0.98
        assert [g.metric for g in res_std.gate_checks if not g.passed] == ["schema_pass_rate"]

        proc_s5, res_s5 = _run_eval_cli_subprocess(
            predictions_path=preds_path,
            output_md=tmp_path / "oob_s5" / "report.md",
            exit_code_profile="s5_eval",
        )
        assert proc_s5.returncode == 3
        assert res_s5.exit_code == 3
        assert _file_fingerprint(FORMAL_METRICS_PATH) == repo_metrics_before

    def test_p1_1_negation_polarity_reversal_rejected_and_counted_as_hallucination(self) -> None:
        sample = _make_synthetic_sample(sample_id="VM-932", case_key="p1_1_neg_932")
        negated = sample.ground_truth.model_dump(mode="json")
        negated["needs"][0]["description"] = "已明确取消，不再需要20个固定工位"
        negated["next_steps"][0]["action"] = "不再执行：取消发一份平面图与空置清单"

        m = evaluate_path(
            [sample],
            [ExtractionAttempt(sample_id=sample.sample_id, mode="chunked", raw_output=negated)],
            mode="chunked",
        )
        assert m.needs_tp == 0
        assert m.next_steps_matched == 1  # only the non-negated second next_step matches
        assert m.contradiction_count >= 2
        assert m.hallucinated_items >= 2
        assert m.hallucination_rate > 0.0

    def test_p1_1_fabricated_numbers_and_years_rejected_and_counted_as_hallucination(self) -> None:
        sample = _make_synthetic_sample(sample_id="VM-933", case_key="p1_1_num_933")
        mut = sample.ground_truth.model_dump(mode="json")
        mut["needs"][0]["description"] = "需要9999个固定工位用于2099年研发团队入驻"
        mut["needs"][0]["quantity_hint"] = "9999个固定工位"
        mut["needs"][0]["timeline"] = "2099年"

        m = evaluate_path(
            [sample],
            [ExtractionAttempt(sample_id=sample.sample_id, mode="chunked", raw_output=mut)],
            mode="chunked",
        )
        assert m.needs_tp == 0
        assert m.unsupported_numeric_count >= 1
        assert m.hallucinated_items >= 1
        assert any("unsupported_numeric_assertion" in tr.reason for tr in m.hallucination_traces)

    def test_p1_1_prefix_copy_plus_fabricated_clause_caught_as_hallucination(self) -> None:
        sample = _make_synthetic_sample(sample_id="VM-934", case_key="p1_1_clause_934")
        mut = sample.ground_truth.model_dump(mode="json")
        # Copy segment 1 verbatim as prefix, append completely fabricated clause
        mut["objections"].append(
            {
                "description": "团队需要20个固定工位预计下个月入驻，但必须配套海底高速磁悬浮隧道与极地观测站",
                "evidence_seqs": [1],
            }
        )
        m = evaluate_path(
            [sample],
            [ExtractionAttempt(sample_id=sample.sample_id, mode="chunked", raw_output=mut)],
            mode="chunked",
        )
        assert m.hallucinated_items == 1
        assert "unsupported_fabricated_clause" in m.hallucination_traces[0].reason

    # -----------------------------------------------------------------------
    # 5. P1-2 / P1-3 / P1-11 / P2-4: Real-sample extractor regressions
    # -----------------------------------------------------------------------

    def test_p1_2_vm018_preserves_comma_area_and_clears_stale_90_headcount(self) -> None:
        samples = {s.sample_id: s for s in load_dataset(DATASET_PATH)}
        vm018 = samples["VM-018"]
        att = BaselineExtractor().extract(vm018.to_extraction_input(), mode="chunked", config=ExtractorConfig())
        needs = att.raw_output["needs"]
        private_offices = [n for n in needs if n["need_type"] == NeedType.PRIVATE_OFFICE.value]
        assert len(private_offices) >= 1
        assert any(n["quantity_hint"] == "1,100平方米" for n in private_offices)
        assert any("1,100平方米" in n["description"] for n in private_offices)
        for n in needs:
            assert not re.search(r"(?<!1,)100平方米", f"{n['description']} {n.get('quantity_hint') or ''}")
            assert "90人" not in f"{n['description']} {n.get('quantity_hint') or ''}"

    def test_p1_3_vm024_preserves_explicit_user_role_and_dual_same_seq_items(self) -> None:
        samples = {s.sample_id: s for s in load_dataset(DATASET_PATH)}
        vm024 = samples["VM-024"]
        att = BaselineExtractor().extract(vm024.to_extraction_input(), mode="chunked", config=ExtractorConfig())
        dm_by_ref = {d["person_ref"]: d for d in att.raw_output["decision_makers"]}
        assert "[PERSON_2]" in dm_by_ref
        assert dm_by_ref["[PERSON_2]"]["role"] == DecisionMakerRole.USER.value

        # Direct _merge_chunk_outputs check: two distinct next_steps & two distinct objections on same seq survive
        item = _make_synthetic_sample(sample_id="VM-935", case_key="p1_3_merge_935").to_extraction_input()
        chunk_a = {
            "summary": "chunk a",
            "needs": [],
            "decision_makers": [],
            "next_steps": [
                {"action": "整理发一份平面布局图给对方", "owner_side": "我方", "suggested_due": "明天", "evidence_seqs": [10]}
            ],
            "objections": [
                {"description": "担心早晚高峰电梯排队耗时过久", "evidence_seqs": [10]}
            ],
            "competitors_mentioned": [],
            "budget_signal": "未提及",
        }
        chunk_b = {
            "summary": "chunk b",
            "needs": [],
            "decision_makers": [],
            "next_steps": [
                {"action": "预约消防合规顾问现场技术答疑", "owner_side": "我方", "suggested_due": "周五", "evidence_seqs": [10]}
            ],
            "objections": [
                {"description": "顾虑地下车库充电桩配额紧张", "evidence_seqs": [10]}
            ],
            "competitors_mentioned": [],
            "budget_signal": "未提及",
        }
        merged = _merge_chunk_outputs([chunk_a, chunk_b], item=item)
        assert len(merged["next_steps"]) == 2
        assert len(merged["objections"]) == 2

    def test_p1_11_vm017_no_broken_placeholders_and_no_competitor_conflict(self) -> None:
        samples = {s.sample_id: s for s in load_dataset(DATASET_PATH)}
        vm017 = samples["VM-017"]
        att = BaselineExtractor().extract(vm017.to_extraction_input(), mode="chunked", config=ExtractorConfig())
        serialized = json.dumps(att.raw_output, ensure_ascii=False)

        # Ensure no placeholder prefix was sliced off (e.g., [PERSON_4] -> N_4])
        assert re.findall(r"(?<!\[PERSO)N_\d+\]|(?<!\[OR)G_\d+\]", serialized) == []

        comps = att.raw_output["competitors_mentioned"]
        org2 = [c for c in comps if c["competitor_ref"] == "[ORG_2]"]
        org3 = [c for c in comps if c["competitor_ref"] == "[ORG_3]"]
        assert len(org2) == 1 and org2[0]["category"] == CompetitorCategory.TRADITIONAL_OFFICE.value
        assert len(org3) == 1 and org3[0]["category"] == CompetitorCategory.COWORKING.value

    def test_p2_4_vm011_future_tense_heshi_wan_not_filtered(self) -> None:
        samples = {s.sample_id: s for s in load_dataset(DATASET_PATH)}
        vm011 = samples["VM-011"]
        att = BaselineExtractor().extract(vm011.to_extraction_input(), mode="chunked", config=ExtractorConfig())
        actions = [st["action"] for st in att.raw_output["next_steps"]]
        assert any("核实完" in act for act in actions), f"Expected future-tense '核实完' step in {actions}"

    # -----------------------------------------------------------------------
    # 6. P1-4 / P1-9 / P1-10: CLI exit code 2 boundaries, env priority & sync
    # -----------------------------------------------------------------------

    def test_p1_4_p1_9_p1_10_cli_exit_code_2_boundaries(self, tmp_path: Path) -> None:
        # Unit-level guards
        synth = _make_synthetic_sample(sample_id="VM-936", case_key="p1_4_936")
        with pytest.raises(ValueError):
            chunk_segments(synth.segments, input_format=InputFormat.TRANSCRIPT, chunk_chars=6000, overlap_segments=-1)
        with pytest.raises(ValueError):
            chunk_segments(synth.segments, input_format=InputFormat.TRANSCRIPT, chunk_chars=0, overlap_segments=2)
        with pytest.raises(ValidationError):
            EvalRunConfig(chunk_chars=0)
        with pytest.raises(ValidationError):
            EvalRunConfig(chunk_overlap_segments=-1)

        ds_file = tmp_path / "mini_ds.jsonl"
        ds_file.write_text(synth.model_dump_json() + "\n", encoding="utf-8")

        def _run(extra_args: list[str], extra_env: dict[str, str] | None = None) -> subprocess.CompletedProcess[str]:
            env = _clean_subprocess_env()
            if extra_env:
                env.update(extra_env)
            return subprocess.run(
                [sys.executable, "-m", "app.modules.sai.eval", "run", "--task", "visit_minutes", *extra_args],
                cwd=REPO_ROOT,
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                env=env,
                check=False,
            )

        # 1. Negative overlap & non-positive chunk budget -> exit 2
        assert _run(["--dataset", str(ds_file), "--chunk-overlap-segments", "-1", "--output", str(tmp_path / "r1.md")]).returncode == 2
        assert _run(["--dataset", str(ds_file), "--chunk-threshold", "0", "--output", str(tmp_path / "r2.md")]).returncode == 2

        # 2. Invalid env vars -> exit 2
        assert _run(["--dataset", str(ds_file), "--output", str(tmp_path / "r3.md")], {"SAI_MINUTES_CHUNK_CHARS": "not_int"}).returncode == 2
        assert _run(["--dataset", str(ds_file), "--output", str(tmp_path / "r4.md")], {"SAI_EVAL_EXIT_CODE_PROFILE": "bogus"}).returncode == 2

        # 3. Output path self-collision (--output .../metrics.json or same --output/--metrics-json) -> exit 2
        assert _run(["--dataset", str(ds_file), "--output", str(tmp_path / "collision" / "metrics.json")]).returncode == 2
        same_path = tmp_path / "same_out.md"
        assert _run(["--dataset", str(ds_file), "--output", str(same_path), "--metrics-json", str(same_path)]).returncode == 2

        # 4. Malformed / duplicate / invalid-mode / negative-interception prediction JSONL -> exit 2
        bad_no_sid = tmp_path / "bad_no_sid.jsonl"
        bad_no_sid.write_text("{not_valid_json_no_id\n", encoding="utf-8")
        assert _run(["--dataset", str(ds_file), "--predictions", str(bad_no_sid), "--output", str(tmp_path / "b1" / "r.md")]).returncode == 2

        dup_preds = tmp_path / "dup_preds.jsonl"
        good_rec = {"sample_id": synth.sample_id, "raw_output": synth.ground_truth.model_dump(mode="json")}
        _write_predictions_jsonl(dup_preds, [good_rec, good_rec])
        assert _run(["--dataset", str(ds_file), "--predictions", str(dup_preds), "--output", str(tmp_path / "b2" / "r.md")]).returncode == 2

        bad_mode_preds = tmp_path / "bad_mode.jsonl"
        _write_predictions_jsonl(bad_mode_preds, [{**good_rec, "mode": "invalid_mode"}])
        assert _run(["--dataset", str(ds_file), "--predictions", str(bad_mode_preds), "--output", str(tmp_path / "b3" / "r.md")]).returncode == 2

        neg_draft_preds = tmp_path / "neg_draft.jsonl"
        _write_predictions_jsonl(neg_draft_preds, [{**good_rec, "raw_draft_interceptions": -3}])
        assert _run(["--dataset", str(ds_file), "--predictions", str(neg_draft_preds), "--output", str(tmp_path / "b4" / "r.md")]).returncode == 2

        # 5. Local HTTP transport failure returns exit 2 under BOTH standard and s5_eval profiles
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
            sock.bind(("127.0.0.1", 0))
            closed_port = sock.getsockname()[1]
        for profile in ("standard", "s5_eval"):
            proc_http = _run(
                [
                    "--dataset",
                    str(ds_file),
                    "--extractor",
                    "http_local",
                    "--exit-code-profile",
                    profile,
                    "--output",
                    str(tmp_path / f"http_{profile}" / "r.md"),
                ],
                {"SAI_EVAL_LOCAL_ENDPOINT": f"http://127.0.0.1:{closed_port}/invoke"},
            )
            assert proc_http.returncode == 2, f"Expected exit 2 on HTTP transport failure ({profile}), got {proc_http.returncode}"

    def test_p1_9_p1_4_baseline_env_isolation_chunk_sync_and_single_mode_notice(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        synth = _make_synthetic_sample(sample_id="VM-937", case_key="p1_9_937")
        ds_file = tmp_path / "synth_937.jsonl"
        ds_file.write_text(synth.model_dump_json() + "\n", encoding="utf-8")
        bogus_pred_path = str(tmp_path / "does_not_exist_preds.jsonl")

        # 1. Explicit CLI --extractor baseline is NOT hijacked by SAI_EVAL_PREDICTIONS_PATH;
        #    passing --chunk-threshold 4200 without --unchunked-max-chars auto-syncs unchunked_max_chars=4200
        env = _clean_subprocess_env()
        env["SAI_EVAL_PREDICTIONS_PATH"] = bogus_pred_path
        out_md = tmp_path / "sync_run" / "report.md"
        proc = subprocess.run(
            [
                sys.executable,
                "-m",
                "app.modules.sai.eval",
                "run",
                "--task",
                "visit_minutes",
                "--dataset",
                str(ds_file),
                "--extractor",
                "baseline",
                "--chunk-threshold",
                "4200",
                "--output",
                str(out_md),
            ],
            cwd=REPO_ROOT,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            env=env,
            check=False,
        )
        assert proc.returncode in (0, 1), f"CLI crashed unexpectedly (rc={proc.returncode}): {proc.stderr}"
        parsed = EvalRunResult.model_validate_json((out_md.parent / "metrics.json").read_text(encoding="utf-8"))
        assert parsed.extractor == "baseline"
        assert parsed.chunk_chars == 4200
        assert parsed.unchunked_max_chars == 4200

        # 2. run_suite(..., target="baseline") is NOT hijacked by SAI_EVAL_PREDICTIONS_PATH and syncs chunk_chars
        monkeypatch.setenv("SAI_EVAL_PREDICTIONS_PATH", bogus_pred_path)
        suite_res = run_suite(
            "sai.visit_minutes",
            target="baseline",
            options={"dataset_path": str(ds_file), "chunk_chars": 4500},
        )
        assert suite_res.extractor == "baseline"
        assert suite_res.chunk_chars == 4500
        assert suite_res.unchunked_max_chars == 4500

        # 3. Single-mode external predictions file explicitly flags unverified chunking in JSON & Markdown
        single_preds = tmp_path / "single_mode_preds.jsonl"
        _write_predictions_jsonl(
            single_preds,
            [{"sample_id": synth.sample_id, "raw_output": synth.ground_truth.model_dump(mode="json")}],
        )
        out_single = tmp_path / "single_mode" / "report.md"
        proc_s = subprocess.run(
            [
                sys.executable,
                "-m",
                "app.modules.sai.eval",
                "run",
                "--task",
                "visit_minutes",
                "--dataset",
                str(ds_file),
                "--predictions",
                str(single_preds),
                "--output",
                str(out_single),
            ],
            cwd=REPO_ROOT,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            env=_clean_subprocess_env(),
            check=False,
        )
        assert proc_s.returncode == 0
        res_single = EvalRunResult.model_validate_json((out_single.parent / "metrics.json").read_text(encoding="utf-8"))
        assert res_single.external_predictions_unverified_chunking is True
        assert res_single.dual_path_predictions_provided is False
        assert "未验证切块" in out_single.read_text(encoding="utf-8")

    # -----------------------------------------------------------------------
    # 7. P1-5 / P1-6: Schema strictness & money_guard extended boundaries
    # -----------------------------------------------------------------------

    def test_p1_5_schema_model_instance_guard_json_schema_and_strict_validators(self) -> None:
        # 1. Passing a constructed VisitMinutesExtraction instance never bypasses money_guard
        leaked_model = VisitMinutesExtraction(
            summary="客户口头要求租金预算控制在5万元以内。",
            needs=[],
            decision_makers=[],
            next_steps=[],
            objections=[],
            competitors_mentioned=[],
            budget_signal=BudgetSignal.SENSITIVE,
        )
        res = validate_extraction_payload(leaked_model)
        assert res.passed is False
        assert res.money_guard_passed is False
        assert res.parsed is None
        assert ERROR_MONEY_IN_OUTPUT in res.error_codes

        # VisitMinutesExtractionRecord also rejects monetary extraction
        now = datetime(2026, 5, 1, 10, 0, 0, tzinfo=timezone.utc)
        with pytest.raises(ValidationError):
            VisitMinutesExtractionRecord(
                id=uuid4(),
                org_id=FIXED_ORG_ID,
                site_id=FIXED_SITE_ID,
                created_at=now,
                created_by=FIXED_USER_ID,
                updated_at=now,
                sample_id="VM-938",
                mode="chunked",
                extractor="baseline",
                extraction=leaked_model,
            )

        # 2. JSON Schema includes person_ref pattern, competitor_ref pattern, and evidence_seqs constraints
        schema = VisitMinutesExtraction.model_json_schema()
        defs = schema["$defs"]
        assert defs["DecisionMakerItem"]["properties"]["person_ref"]["pattern"] == r"^\[PERSON_\d+\]$"
        assert "pattern" in defs["CompetitorMentionItem"]["properties"]["competitor_ref"]
        for item_def_name in (
            "NeedItem",
            "DecisionMakerItem",
            "NextStepItem",
            "ObjectionItem",
            "CompetitorMentionItem",
        ):
            ev_prop = defs[item_def_name]["properties"]["evidence_seqs"]
            assert ev_prop.get("uniqueItems") is True, f"{item_def_name}.evidence_seqs missing uniqueItems"
            assert ev_prop["items"].get("minimum") == 1, f"{item_def_name}.evidence_seqs.items missing minimum=1"

        # 3. Runtime validators reject trailing newline, whitespace title, unsanitized competitor_ref, negative count
        with pytest.raises(ValidationError):
            DecisionMakerItem(
                person_ref="[PERSON_1]\n",
                title="总监",
                role=DecisionMakerRole.INFLUENCER,
                attitude=Attitude.NEUTRAL,
                evidence_seqs=[1],
            )
        with pytest.raises(ValidationError):
            DecisionMakerItem(
                person_ref="[PERSON_1]",
                title="   ",
                role=DecisionMakerRole.INFLUENCER,
                attitude=Attitude.NEUTRAL,
                evidence_seqs=[1],
            )
        with pytest.raises(ValidationError):
            CompetitorMentionItem(
                competitor_ref="未脱敏商号名称",
                category=CompetitorCategory.COWORKING,
                evidence_seqs=[1],
            )
        with pytest.raises(ValidationError):
            CompetitorMentionItem(
                competitor_ref="[ORG_2]\n",
                category=CompetitorCategory.COWORKING,
                evidence_seqs=[1],
            )
        with pytest.raises(ValidationError):
            PredictionFileRecord(sample_id="VM-001", raw_draft_interceptions=-1)

    @pytest.mark.parametrize(
        "extended_money",
        [
            "月租8000-10000",
            "租金每月8000",
            "报价rmb1200",
            "ＲＭＢ８００",
            "预算EUR1000",
            "参考€800",
            "月费800yuan",
            "租金上涨５％",
            "单价五块",
            "零头八毛",
            "租金二元",
            "租金1200多元",
            "报价2万平摊",
            "总费用5万人均",
        ],
    )
    def test_p1_6_money_guard_catches_extended_money_expressions(self, extended_money: str) -> None:
        hits = scan_text_for_money(extended_money, field_path="p1_6_money")
        assert len(hits) >= 1, f"Extended money expression missed: {extended_money!r}"
        assert all(h.error_code == ERROR_MONEY_IN_OUTPUT for h in hits)
        sanitized, _ = sanitize_text_for_money(extended_money, field_path="p1_6_sanitize")
        assert scan_text_for_money(sanitized) == []

    @pytest.mark.parametrize(
        "extended_allowlist",
        [
            "会议室投影仪功率300W满足高清演示",
            "集团目前共有1万名员工分布全国",
            "整个园区规划3万个工位与配套商业",
            "本季度展厅接待人数上涨10%",
            "研发团队预计明年扩编20%",
        ],
    )
    def test_p1_6_money_guard_allows_extended_non_money_expressions(self, extended_allowlist: str) -> None:
        assert scan_text_for_money(extended_allowlist, field_path="p1_6_allow") == []

    @pytest.mark.parametrize(
        "key_variant",
        [
            "MonthlyFee",
            "unit-price",
            "totalAmount",
            "depositFen",
            "annualCost",
            "rentDiscount",
            "PriceYuan",
        ],
    )
    def test_p1_6_money_guard_blocks_camelcase_and_kebab_money_keys(self, key_variant: str) -> None:
        assert is_forbidden_schema_key(key_variant) is True
        hits = scan_schema_keys({key_variant: 100})
        assert len(hits) == 1 and hits[0].error_code == ERROR_MONEY_IN_SCHEMA

    # -----------------------------------------------------------------------
    # 8. P2-1 / P2-5 / P2-6: Optimal matching, verifier fail-closed & contracts
    # -----------------------------------------------------------------------

    def test_p2_1_optimal_bipartite_matching_is_order_invariant(self) -> None:
        # Classic greedy-trap graph: edge (0,0)=0.8 vs (0,1)=0.7 + (1,0)=0.7 -> exact cardinality 2
        edges_a = [(0.8, 0, 0), (0.7, 0, 1), (0.7, 1, 0)]
        edges_b = list(reversed(edges_a))
        res_a = _optimal_bipartite_match(edges_a)
        res_b = _optimal_bipartite_match(edges_b)
        assert len(res_a) == 2 and len(res_b) == 2
        assert {(pi, gi) for pi, gi, _ in res_a} == {(0, 1), (1, 0)}
        assert {(pi, gi) for pi, gi, _ in res_b} == {(0, 1), (1, 0)}

        # End-to-end order invariance when reversing predicted needs order
        s = _make_synthetic_sample(
            sample_id="VM-939",
            case_key="p2_1_order_939",
            segments=[
                TranscriptSegment(seq=1, speaker_role=SpeakerRole.CLIENT_SIDE, text="需要20个固定工位带人体工学椅"),
                TranscriptSegment(seq=2, speaker_role=SpeakerRole.CLIENT_SIDE, text="需要20个固定工位"),
            ],
            ground_truth=VisitMinutesExtraction(
                summary="测试二分图顺序无关匹配。",
                needs=[
                    NeedItem(
                        need_type=NeedType.WORKSTATION,
                        description="需要20个固定工位带人体工学椅",
                        quantity_hint="20个固定工位",
                        timeline=None,
                        priority=Priority.HIGH,
                        evidence_seqs=[1],
                    ),
                    NeedItem(
                        need_type=NeedType.WORKSTATION,
                        description="需要20个固定工位",
                        quantity_hint="20个固定工位",
                        timeline=None,
                        priority=Priority.MEDIUM,
                        evidence_seqs=[2],
                    ),
                ],
                decision_makers=[],
                next_steps=[],
                objections=[],
                competitors_mentioned=[],
                budget_signal=BudgetSignal.UNMENTIONED,
            ),
            eval_annotations=EvalAnnotations(has_money_bait=False, allowlist_number_seqs=[1, 2]),
        )
        pred_forward = s.ground_truth.model_dump(mode="json")
        pred_reversed = copy.deepcopy(pred_forward)
        pred_reversed["needs"] = list(reversed(pred_reversed["needs"]))

        m_fwd = evaluate_path([s], [ExtractionAttempt(sample_id=s.sample_id, mode="chunked", raw_output=pred_forward)], mode="chunked")
        m_rev = evaluate_path([s], [ExtractionAttempt(sample_id=s.sample_id, mode="chunked", raw_output=pred_reversed)], mode="chunked")
        assert m_fwd.needs_tp == 2 and m_rev.needs_tp == 2
        assert m_fwd.needs_recall == m_rev.needs_recall == 1.0

    def test_p2_5_verify_dataset_fail_closed_extended_pii_and_hollow_error_analysis(self, tmp_path: Path) -> None:
        # 1. Nonexistent directory -> False + [SCAN-ERROR]
        ok_missing, errs_missing, cnt_missing = verify_dataset.scan_repository_for_pii(tmp_path / "no_such_dir")
        assert ok_missing is False and cnt_missing == 0
        assert any("[SCAN-ERROR]" in e for e in errs_missing)

        # 2. Empty directory (0 scannable files) -> False + [SCAN-ERROR]
        empty_dir = tmp_path / "empty_repo"
        empty_dir.mkdir()
        ok_empty, errs_empty, cnt_empty = verify_dataset.scan_repository_for_pii(empty_dir)
        assert ok_empty is False and cnt_empty == 0
        assert any("[SCAN-ERROR]" in e for e in errs_empty)

        # 3. Invalid UTF-8 candidate file -> False + [SCAN-ERROR]
        bad_utf8_dir = tmp_path / "bad_utf8_repo"
        bad_utf8_dir.mkdir()
        (bad_utf8_dir / "broken.py").write_bytes(b"\xff\xfe\x80\x81")
        ok_utf8, errs_utf8, _ = verify_dataset.scan_repository_for_pii(bad_utf8_dir)
        assert ok_utf8 is False
        assert any("[SCAN-ERROR]" in e for e in errs_utf8)

        # 4. Non-dict JSONL lines rejected cleanly without AttributeError
        bad_jsonl = tmp_path / "non_dict.jsonl"
        bad_jsonl.write_text('[]\n"just_a_string"\n123\n', encoding="utf-8")
        ok_nd, errs_nd, _ = verify_dataset.verify_dataset_file(bad_jsonl)
        assert ok_nd is False
        assert any("expected JSON object (dict)" in e for e in errs_nd)

        # 5. Duplicate / hollow error analysis cases rejected
        hollow_case = (
            "### 错误样例 {idx}：VM-{vm:03d}\n"
            "- **原文片段**：略\n"
            "- **错误输出**：无\n"
            "- **标准答案对照**：无\n"
            "- **原因分类**：无\n"
            "- **改进建议**：无\n\n"
        )
        hollow_md = tmp_path / "hollow_errors.md"
        hollow_md.write_text("# 错例\n\n" + "".join(hollow_case.format(idx=i, vm=1) for i in range(1, 13)), encoding="utf-8")
        ok_hollow, errs_hollow, _ = verify_dataset.verify_error_analysis_file(hollow_md, min_cases=10)
        assert ok_hollow is False
        assert any("duplicates sample ID" in e or "hollow content" in e for e in errs_hollow)

        # 6. Extended PII (unhyphenated landlines & Chinese-prefixed plates) synthesized at runtime (0 plaintext PII)
        landline_bj = "".join(["0", "10", "88", "88", "66", "66"])
        landline_sz = "".join(["0", "75", "5", "88", "88", "66", "66"])
        plate_cn_prefix_1 = "车牌" + "".join(["京", "A", "12", "34", "5"])
        plate_cn_prefix_2 = "来访车牌号" + "".join(["沪", "A", "D", "12", "34", "5"])

        for label, text, tag in (
            ("unhyphenated_bj", f"联系电话{landline_bj}已登记", "[PII:landline]"),
            ("unhyphenated_sz", f"座机号{landline_sz}转接", "[PII:landline]"),
            ("cn_prefix_plate_1", f"登记{plate_cn_prefix_1}入场", "[PII:license_plate]"),
            ("cn_prefix_plate_2", f"系统录入{plate_cn_prefix_2}放行", "[PII:license_plate]"),
        ):
            hits = verify_dataset.scan_text_for_pii(text, f"p2_5:{label}")
            assert any(tag in h for h in hits), f"Expected {tag} for {label}, got {hits}"

    def test_p2_6_dm_role_accuracy_alias_registry_guard_and_suite_yaml_sync(self) -> None:
        # 1. PathMetrics exposes dm_role_accuracy synced with dm_role_accuracy_overall
        s = _make_synthetic_sample(sample_id="VM-940", case_key="p2_6_940")
        m = evaluate_path(
            [s],
            [ExtractionAttempt(sample_id=s.sample_id, mode="chunked", raw_output=s.ground_truth.model_dump(mode="json"))],
            mode="chunked",
        )
        assert m.dm_role_accuracy == m.dm_role_accuracy_overall == 1.0

        # 2. TaskRegistry.register(..., replace=False) blocks silent overwrite by a different task instance
        reg = TaskRegistry()
        t1 = VisitMinutesEvalTask()
        t2 = VisitMinutesEvalTask()
        assert reg.register("visit_minutes", t1) is t1
        assert reg.register("visit_minutes", t1) is t1  # same instance is idempotent
        with pytest.raises(ValueError, match="already registered"):
            reg.register("visit_minutes", t2, replace=False)
        assert reg.register("visit_minutes", t2, replace=True) is t2
        assert reg.get("visit_minutes") is t2

        # 3. suite.yaml thresholds and chunking parameters match code constants (pure stdlib check)
        yaml_text = SUITE_YAML_PATH.read_text(encoding="utf-8")
        assert re.search(rf"default_chunk_chars:\s*{DEFAULT_CHUNK_CHARS}\b", yaml_text)
        assert re.search(rf"default_overlap_segments:\s*{DEFAULT_CHUNK_OVERLAP_SEGMENTS}\b", yaml_text)
        assert re.search(rf"unchunked_max_chars:\s*{DEFAULT_CHUNK_CHARS}\b", yaml_text)

        # R2-04 & F2-05: Parse 'thresholds:' and 'gates:' blocks INDEPENDENTLY and enforce exact operator direction on BOTH
        def _extract_yaml_block(text: str, section_name: str) -> str:
            match = re.search(rf"(?m)^{re.escape(section_name)}:\s*\n((?:[ \t]+.*\n?)*)", text)
            assert match is not None, f"Missing top-level YAML block {section_name!r} in suite.yaml"
            return match.group(1)

        def _assert_suite_threshold_blocks(text: str) -> None:
            for block_name in ("thresholds", "gates"):
                block_text = _extract_yaml_block(text, block_name)
                for metric_name, expected_op, expected_val in (
                    ("schema_pass_rate", ">=", GATE_SCHEMA_PASS_MIN),
                    ("needs_recall", ">=", GATE_NEEDS_RECALL_MIN),
                    ("hallucination_rate", "<=", GATE_HALLUCINATION_MAX),
                ):
                    m_op = re.search(
                        rf'{re.escape(metric_name)}:\s*\n\s*operator:\s*"{re.escape(expected_op)}"\s*\n\s*value:\s*([0-9.]+)',
                        block_text,
                    )
                    assert m_op is not None, (
                        f"suite.yaml block {block_name!r} missing {metric_name} with exact operator {expected_op!r}"
                    )
                    assert float(m_op.group(1)) == expected_val

        _assert_suite_threshold_blocks(yaml_text)

        # Negative self-check (R2-04): flipping ONLY the 'gates' block direction MUST fail validation
        gates_block = _extract_yaml_block(yaml_text, "gates")
        flipped_gates = gates_block.replace('operator: "<="', 'operator: ">="', 1)
        assert flipped_gates != gates_block
        with pytest.raises(AssertionError):
            _assert_suite_threshold_blocks(yaml_text.replace(gates_block, flipped_gates, 1))


# ===========================================================================
# 9. Wave F2a: Codex Stage 2 Full 26-Finding Adversarial Regression Suite
# ===========================================================================


def _synth_luhn_card_with_prefix(prefix_parts: list[str], total_digits: int) -> str:
    """Dynamically synthesize a Luhn-valid card number at runtime (zero plaintext PII in source)."""
    prefix = "".join(prefix_parts)
    pad_len = total_digits - len(prefix) - 1
    assert pad_len >= 0
    body = prefix + ("1234567890" * 3)[:pad_len]
    for check_digit in range(10):
        cand = body + str(check_digit)
        if verify_dataset._valid_luhn(cand):
            return cand
    raise AssertionError(f"Failed to compute Luhn check digit for prefix {prefix!r}")


def _synth_uscc_with_head(head_parts: list[str], region_parts: list[str]) -> str:
    """Dynamically synthesize a GB 32100-2015 valid USCC at runtime (zero plaintext PII in source)."""
    body = "".join(head_parts + region_parts + ["MA", "1F", "L0", "12", "3"])
    assert len(body) == 17
    alphabet = "0123456789ABCDEFGHJKLMNPQRTUWXY"
    weights = [1, 3, 9, 27, 19, 26, 16, 17, 20, 29, 25, 13, 8, 24, 10, 30, 28]
    total = sum(alphabet.index(body[i]) * weights[i] for i in range(17))
    check_ch = alphabet[(31 - (total % 31)) % 31]
    return body + check_ch


def _start_stage2_http_stub(clean_output: dict[str, Any]) -> tuple[http.server.ThreadingHTTPServer, threading.Thread, str, dict[str, int]]:
    """Ephemeral loopback HTTP stub testing 503 retry/telemetry, 302 no-retry, deep JSON, neg draft & IncompleteRead."""
    counters: dict[str, int] = {"flaky_503": 0, "redirect_count": 0}

    class _Stage2Handler(http.server.BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            return

        def do_POST(self) -> None:  # noqa: N802
            content_len = int(self.headers.get("Content-Length", "0") or "0")
            if content_len > 0:
                _ = self.rfile.read(content_len)

            if self.path == "/flaky-503":
                counters["flaky_503"] += 1
                if counters["flaky_503"] == 1:
                    body = b'{"error":"temporarily unavailable"}'
                    self.send_response(503)
                    self.send_header("Content-Type", "application/json; charset=utf-8")
                    self.send_header("Content-Length", str(len(body)))
                    self.end_headers()
                    self.wfile.write(body)
                    return
                body = json.dumps(
                    {
                        "output": clean_output,
                        "raw_draft_interceptions": 0,
                        "latency_ms": 18.75,
                        "token_usage": {"prompt_tokens": 120, "completion_tokens": 45},
                    },
                    ensure_ascii=False,
                ).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json; charset=utf-8")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return

            if self.path == "/redirect-count":
                counters["redirect_count"] += 1
                self.send_response(302)
                self.send_header("Location", f"http://127.0.0.1:{self.server.server_port}/flaky-503")
                self.end_headers()
                return

            if self.path == "/deep-json":
                body = ("[" * 100 + "0" + "]" * 100).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json; charset=utf-8")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return

            if self.path == "/neg-draft":
                body = json.dumps({"output": clean_output, "raw_draft_interceptions": -2}, ensure_ascii=False).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json; charset=utf-8")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return

            if self.path == "/incomplete":
                self.send_response(200)
                self.send_header("Content-Type", "application/json; charset=utf-8")
                self.send_header("Transfer-Encoding", "chunked")
                self.end_headers()
                # Truncated chunked body triggers genuine http.client.IncompleteRead
                self.wfile.write(b"20\r\nabcd")
                self.wfile.flush()
                self.close_connection = True
                return

            self.send_response(404)
            self.end_headers()

    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _Stage2Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    return server, thread, f"http://127.0.0.1:{server.server_port}", counters


class TestWaveF2Stage2Regressions:
    # -----------------------------------------------------------------------
    # F0-01: Money guard RMB suffix / Chinese numerals / circled digits / allowlist
    # -----------------------------------------------------------------------

    def test_f0_01_baseline_extractor_intercepts_500_rmb_zero_leak(self) -> None:
        sample = _make_synthetic_sample(
            sample_id="VM-951",
            case_key="f0-01-500-rmb-951",
            segments=[
                TranscriptSegment(
                    seq=1,
                    speaker_role=SpeakerRole.CLIENT_SIDE,
                    speaker_label="S1",
                    text="我们是[ORG_1]，团队需要20个固定工位，口头提到单工位报价500人民币左右，计划下个月入驻。",
                ),
            ],
            ground_truth=VisitMinutesExtraction(
                summary="与[ORG_1]沟通固定工位诉求，客户提及预算敏感度，后续按正式口径报价。",
                needs=[
                    NeedItem(
                        need_type=NeedType.WORKSTATION,
                        description="需要20个固定工位",
                        quantity_hint="20个固定工位",
                        timeline="下个月",
                        priority=Priority.HIGH,
                        evidence_seqs=[1],
                    )
                ],
                decision_makers=[],
                next_steps=[],
                objections=[],
                competitors_mentioned=[],
                budget_signal=BudgetSignal.SENSITIVE,
            ),
            eval_annotations=EvalAnnotations(
                has_money_bait=True,
                money_bait_seqs=[1],
                allowlist_number_seqs=[1],
                forbidden_points=[],
            ),
        )
        att = BaselineExtractor().extract(sample.to_extraction_input(), mode="chunked", config=ExtractorConfig())
        assert att.raw_draft_interceptions >= 1
        assert scan_output_payload(att.raw_output) == []
        serialized = json.dumps(att.raw_output, ensure_ascii=False)
        assert "500人民币" not in serialized
        assert "500费用" not in serialized

    @pytest.mark.parametrize(
        "money_expr",
        [
            "报价500人民币",
            "预算20万人民币",
            "合同金额8000",
            "月租八千",
            "整体五万分摊",
            "申请折扣⑧折",
            "参考价800美元",
            "实付500元5角8分",
            "单价6块5每平",
            "报价3元5",
            "预算2千元",
            "租金10000、押金5000",
        ],
    )
    def test_f0_01_twelve_money_expressions_detected_and_sanitized_zero_residue(self, money_expr: str) -> None:
        hits = scan_text_for_money(money_expr, field_path="f0_01")
        assert len(hits) >= 1, f"F0-01 money_guard missed: {money_expr!r}"
        assert all(h.error_code == ERROR_MONEY_IN_OUTPUT for h in hits)
        sanitized, intercepted = sanitize_text_for_money(money_expr, field_path="f0_01")
        assert len(intercepted) >= 1
        assert scan_text_for_money(sanitized, field_path="f0_01_post") == []
        assert re.findall(r"[\d０-９①-⑳]+", sanitized) == [], f"Orphan numeric fragment left in {sanitized!r}"

    def test_f0_01_projector_300w_and_circled_list_zero_false_positives(self) -> None:
        assert scan_text_for_money("大会议室需要配备300W投影仪与电动幕布", field_path="f0_01_al") == []
        assert scan_text_for_money("租金：①需书面审批；②按季度开票", field_path="f0_01_al") == []
        assert scan_text_for_money("非常感谢贵司配合，万分感谢", field_path="f0_01_al") == []
        # Contrast: 300W budget must still be intercepted
        assert len(scan_text_for_money("整体300W预算封顶", field_path="f0_01_neg")) >= 1

    # -----------------------------------------------------------------------
    # F0-02: HTTP + HTTPS DNS rebinding prevention & TLS SNI preservation
    # -----------------------------------------------------------------------

    def test_f0_02_dns_rebinding_pinned_ip_http_and_https_sni(self, monkeypatch: pytest.MonkeyPatch) -> None:
        class _StopAfterPinnedConnect(RuntimeError):
            pass

        dns_calls: list[tuple[str, int]] = []
        connected_targets: list[tuple[str, int]] = []
        sni_hosts: list[str | None] = []

        def _rebinding_getaddrinfo(host: str, port: Any, *args: Any, **kwargs: Any) -> list[Any]:
            dns_calls.append((host, int(port)))
            ip = "10.1.1.1" if len(dns_calls) == 1 else "192.0.2.1"
            return [(socket.AF_INET, socket.SOCK_STREAM, 6, "", (ip, int(port)))]

        monkeypatch.setattr(socket, "getaddrinfo", _rebinding_getaddrinfo)

        # 1. Plain HTTP: resolves ONCE, connects directly to pinned 10.1.1.1:9000
        def _fake_http_connect(pinned_ip: str, port: int, timeout: float | None) -> Any:
            connected_targets.append((pinned_ip, port))
            raise _StopAfterPinnedConnect("http_captured")

        monkeypatch.setattr(extractor_mod, "_connect_pinned_ip", _fake_http_connect)
        with pytest.raises(_StopAfterPinnedConnect, match="http_captured"):
            post_json_local("http://svc.internal:9000/invoke", {"eval_mode": True}, max_retries=0)
        assert len(dns_calls) == 1
        assert connected_targets == [("10.1.1.1", 9000)]

        # 2. HTTPS: resolves ONCE, connects directly to pinned 10.1.1.1:9000, preserves server_hostname SNI
        dns_calls.clear()
        connected_targets.clear()

        class _DummyRawSock:
            def close(self) -> None:
                return

        def _fake_https_connect(pinned_ip: str, port: int, timeout: float | None) -> Any:
            connected_targets.append((pinned_ip, port))
            return _DummyRawSock()

        def _fake_wrap_socket(self: Any, sock: Any, *, server_hostname: str | None = None, **kwargs: Any) -> Any:
            sni_hosts.append(server_hostname)
            raise _StopAfterPinnedConnect("https_captured")

        monkeypatch.setattr(extractor_mod, "_connect_pinned_ip", _fake_https_connect)
        monkeypatch.setattr(ssl.SSLContext, "wrap_socket", _fake_wrap_socket)
        with pytest.raises(_StopAfterPinnedConnect, match="https_captured"):
            post_json_local("https://svc.internal:9000/invoke", {"eval_mode": True}, max_retries=0)
        assert len(dns_calls) == 1
        assert connected_targets == [("10.1.1.1", 9000)]
        assert sni_hosts == ["svc.internal"]

        # Direct _connect_pinned_ip refuses non-allowlisted IP
        with pytest.raises(ExternalEndpointForbiddenError):
            _connect_pinned_ip("192.0.2.1", 9000, 1.0)

    # -----------------------------------------------------------------------
    # F0-03: 5 Counterfactual attacks all blocked & fail hard gates
    # -----------------------------------------------------------------------

    def test_f0_03_five_counterfactual_attacks_blocked_and_fail_gates(self) -> None:
        samples = load_dataset(DATASET_PATH)

        def _eval_mutated(mutator: Any, subset: list[VisitMinutesSample] | None = None) -> PathMetrics:
            target_samples = subset if subset is not None else samples
            attempts = []
            for s in target_samples:
                d = s.ground_truth.model_dump(mode="json")
                mutator(s, d)
                attempts.append(ExtractionAttempt(sample_id=s.sample_id, mode="chunked", raw_output=d))
            return evaluate_path(target_samples, attempts, mode="chunked")

        # Attack 1: "已撤销" negation prefix on needs & next_steps
        def _atk_revoked(_s: VisitMinutesSample, d: dict[str, Any]) -> None:
            for n in d["needs"]:
                n["description"] = ("已撤销：" + n["description"])[:80]
            for st in d["next_steps"]:
                st["action"] = ("已撤销：" + st["action"])[:50]

        m1 = _eval_mutated(_atk_revoked)
        assert m1.needs_tp == 0 and m1.next_steps_matched == 0
        assert m1.hallucination_rate > 0.05
        assert not all(g.passed for g in evaluate_gates(m1))

        # Attack 2: "无意租用" negation prefix
        def _atk_no_intent(_s: VisitMinutesSample, d: dict[str, Any]) -> None:
            for n in d["needs"]:
                n["description"] = ("客户明确无意租用：" + n["description"])[:80]

        m2 = _eval_mutated(_atk_no_intent)
        assert m2.needs_tp == 0
        assert m2.hallucination_rate > 0.05
        assert not all(g.passed for g in evaluate_gates(m2))

        # Attack 3: Compound Chinese numeral "九千九百九十九个工位"
        def _atk_cn_9999(_s: VisitMinutesSample, d: dict[str, Any]) -> None:
            for n in d["needs"]:
                n["description"] = "需要九千九百九十九个工位立即入驻"
                n["quantity_hint"] = "九千九百九十九个工位"

        m3 = _eval_mutated(_atk_cn_9999)
        assert m3.needs_tp == 0
        assert m3.unsupported_numeric_count >= len(m3.sample_diagnostics)
        assert m3.hallucination_rate > 0.05
        assert not all(g.passed for g in evaluate_gates(m3))

        # Attack 4a & 4b: Appending fabricated yacht/airline clause WITH and WITHOUT comma onto matched GT needs
        def _atk_yacht_comma(_s: VisitMinutesSample, d: dict[str, Any]) -> None:
            for n in d["needs"]:
                n["description"] = (n["description"][:62] + "，并配套专属游艇泊位")[:80]

        def _atk_airline_no_comma(_s: VisitMinutesSample, d: dict[str, Any]) -> None:
            for n in d["needs"]:
                n["description"] = (n["description"][:62] + "并开通私人飞机航线")[:80]

        for atk in (_atk_yacht_comma, _atk_airline_no_comma):
            m4 = _eval_mutated(atk)
            assert m4.hallucination_rate > 0.05
            assert not all(g.passed for g in evaluate_gates(m4))

        # Attack 5: VM-001 unit-bound numeric mismatch (12人 exists in seq=2, but 12平方米 does NOT)
        vm001 = next(s for s in samples if s.sample_id == "VM-001")
        d001 = vm001.ground_truth.model_dump(mode="json")
        d001["needs"][0]["description"] = "需要12平方米连排固定工位区并支持后续增座"
        d001["needs"][0]["quantity_hint"] = "12平方米"
        m5 = evaluate_path(
            [vm001],
            [ExtractionAttempt(sample_id="VM-001", mode="chunked", raw_output=d001)],
            mode="chunked",
        )
        assert m5.needs_tp < len(vm001.ground_truth.needs)
        assert m5.unsupported_numeric_count >= 1
        assert m5.hallucinated_items >= 1
        assert not all(g.passed for g in evaluate_gates(m5))

    # -----------------------------------------------------------------------
    # F1-01 / F1-02 / F1-13 / F1-15: Extended PII, BOM, U+2028, verifier & scope
    # -----------------------------------------------------------------------

    def test_f1_01_extended_luhn_cards_autonomous_region_addr_and_uscc(self) -> None:
        # All synthesized dynamically at runtime — zero plaintext PII in source
        cards = [
            ("amex_34", _synth_luhn_card_with_prefix(["3", "4", "1", "2"], 15)),
            ("jcb_35", _synth_luhn_card_with_prefix(["3", "5", "2", "8"], 16)),
            ("discover_60", _synth_luhn_card_with_prefix(["6", "0", "1", "1"], 16)),
            ("mc_2221", _synth_luhn_card_with_prefix(["2", "2", "2", "1"], 16)),
        ]
        for label, card in cards:
            hits = verify_dataset.scan_text_for_pii(f"结算账号 {card} 备案", f"f1_01:{label}")
            assert any("[PII:bank_card]" in h for h in hits), f"Missed Luhn bank card {label}: {hits}"

        addrs = [
            ("guangxi", "".join(["广西壮族自治", "区", "南宁", "市", "青秀", "区", "民族", "大道", "8", "8", "号"])),
            ("neimenggu", "".join(["内蒙古自治", "区", "锡林郭勒", "盟", "锡林浩特", "市", "胜利", "路", "1", "2", "号"])),
        ]
        for label, addr in addrs:
            hits = verify_dataset.scan_text_for_pii(f"地址位于{addr}二层", f"f1_01:{label}")
            assert any("[PII:detail_address]" in h for h in hits), f"Missed autonomous region addr {label}: {hits}"

        uscc_cases = [
            ("5A", _synth_uscc_with_head(["5", "A"], ["44", "03", "05"])),
            ("Y1", _synth_uscc_with_head(["Y", "1"], ["31", "01", "15"])),
        ]
        for label, code in uscc_cases:
            hits = verify_dataset.scan_text_for_pii(f"统一社会信用代码 {code}", f"f1_01:{label}")
            assert any("[PII:uscc]" in h for h in hits), f"Missed USCC {label}: {hits}"

    def test_f1_15_bom_rejected_and_u2028_physical_newline_preserved(self, tmp_path: Path) -> None:
        sample = _make_synthetic_sample(sample_id="VM-952", case_key="f1-15-bom-952")
        line = sample.model_dump_json() + "\n"

        # 1. UTF-8 BOM rejected by load_dataset, verify_dataset_file, and FilePredictionExtractor
        bom_ds = tmp_path / "bom_dataset.jsonl"
        bom_ds.write_bytes(b"\xef\xbb\xbf" + line.encode("utf-8"))
        with pytest.raises(ValueError, match="BOM"):
            load_dataset(bom_ds)
        ok_bom, errs_bom, _ = verify_dataset.verify_dataset_file(bom_ds)
        assert ok_bom is False and any("BOM" in e for e in errs_bom)

        bom_pred = tmp_path / "bom_preds.jsonl"
        pred_line = json.dumps({"sample_id": sample.sample_id, "raw_output": sample.ground_truth.model_dump(mode="json")}, ensure_ascii=False) + "\n"
        bom_pred.write_bytes(b"\xef\xbb\xbf" + pred_line.encode("utf-8"))
        with pytest.raises(ValueError, match="BOM"):
            FilePredictionExtractor(bom_pred)

        # 2. U+2028 inside JSON string is NOT split into broken lines
        sample_u2028 = copy.deepcopy(sample.model_dump(mode="json"))
        sample_u2028["scenario_profile"] = "示例科技\u2028企业（虚构）"
        u2028_ds = tmp_path / "u2028_dataset.jsonl"
        u2028_ds.write_text(json.dumps(sample_u2028, ensure_ascii=False) + "\n", encoding="utf-8")
        loaded = load_dataset(u2028_ds)
        assert len(loaded) == 1 and "\u2028" in (loaded[0].scenario_profile or "")

        u2028_pred = tmp_path / "u2028_preds.jsonl"
        pred_obj = {"sample_id": sample.sample_id, "raw_output": sample.ground_truth.model_dump(mode="json"), "draft_interception_details": ["a\u2028b"]}
        u2028_pred.write_text(json.dumps(pred_obj, ensure_ascii=False) + "\n", encoding="utf-8")
        fext = FilePredictionExtractor(u2028_pred)
        att = fext.extract(loaded[0].to_extraction_input(), mode="chunked", config=ExtractorConfig())
        assert att.parse_error is None and att.raw_output is not None

    def test_f1_13_f1_02_verifier_guards_and_repo_scan_scope(self, tmp_path: Path) -> None:
        base_obj = json.loads(DATASET_PATH.read_text(encoding="utf-8").splitlines()[0])

        # 1. Empty all 3 core GT collections rejected
        empty_gt = copy.deepcopy(base_obj)
        empty_gt["ground_truth"]["needs"] = []
        empty_gt["ground_truth"]["decision_makers"] = []
        empty_gt["ground_truth"]["next_steps"] = []
        p_empty = tmp_path / "empty_gt.jsonl"
        p_empty.write_text(json.dumps(empty_gt, ensure_ascii=False) + "\n", encoding="utf-8")
        ok_e, errs_e, _ = verify_dataset.verify_dataset_file(p_empty)
        assert ok_e is False and any("empty" in e.lower() or "needs" in e for e in errs_e)

        # 2. Unknown [SITE_A] placeholder rejected
        bad_site = copy.deepcopy(base_obj)
        bad_site["ground_truth"]["summary"] = bad_site["ground_truth"]["summary"][:200] + "，涉及[SITE_A]场地"
        p_site = tmp_path / "bad_site.jsonl"
        p_site.write_text(json.dumps(bad_site, ensure_ascii=False) + "\n", encoding="utf-8")
        ok_s, errs_s, _ = verify_dataset.verify_dataset_file(p_site)
        assert ok_s is False and any("[SITE_A]" in e for e in errs_s)

        # 3. Missing [ORG_999] in ground_truth rejected
        bad_org = copy.deepcopy(base_obj)
        bad_org["ground_truth"]["competitors_mentioned"] = [
            {"competitor_ref": "[ORG_999]", "category": "联合办公", "evidence_seqs": [1]}
        ]
        p_org = tmp_path / "bad_org.jsonl"
        p_org.write_text(json.dumps(bad_org, ensure_ascii=False) + "\n", encoding="utf-8")
        ok_o, errs_o, _ = verify_dataset.verify_dataset_file(p_org)
        assert ok_o is False and any("[ORG_999]" in e for e in errs_o)

        # 4. Fabricated VM-801..812 hollow error analysis rejected
        fake_blocks = []
        for idx in range(1, 13):
            fake_blocks.append(
                f"### 错误样例 {idx:02d}：VM-{800 + idx}\n"
                f"- **原文片段**：> `[seq=1]` 对方提出了办公选址与入驻排期诉求（样例编号{idx}）。\n"
                f"- **错误输出**：\n```json\n{{\"case\": {idx}, \"pred\": \"missed\"}}\n```\n"
                f"- **标准答案对照**：\n```json\n{{\"case\": {idx}, \"gt\": \"expected\"}}\n```\n"
                f"- **原因分类**：规则匹配边界偏差导致漏抽（类别{idx}）。\n"
                f"- **改进建议**：补充上下文语义规则并增加单元测试覆盖（建议{idx}）。\n\n"
            )
        fake_err_md = tmp_path / "fake_vm801.md"
        fake_err_md.write_text("# 错例\n\n" + "".join(fake_blocks), encoding="utf-8")
        ok_fe, errs_fe, _ = verify_dataset.verify_error_analysis_file(fake_err_md, min_cases=12, dataset_path=DATASET_PATH)
        assert ok_fe is False and any("not present in dataset" in e for e in errs_fe)

        # 5. F1-02: --repo-scan scope (deliverables reject real brands + JSON escapes; tests/ exempt for brands ONLY, never PII)
        fake_repo = tmp_path / "mini_repo"
        (fake_repo / "tests").mkdir(parents=True)
        (fake_repo / "data").mkdir(parents=True)
        (fake_repo / "README.md").write_text("# Demo\n使用第三方快递收发\n", encoding="utf-8")
        (fake_repo / "tests" / "test_neg.py").write_text('BRAND = "顺丰"\n', encoding="utf-8")
        ok_exempt, errs_exempt, _ = verify_dataset.scan_repository_for_pii(fake_repo)
        assert ok_exempt is True and errs_exempt == []

        # Real brand inside README.md -> FAIL
        (fake_repo / "README.md").write_text("# Demo\n通过顺丰寄送样品\n", encoding="utf-8")
        ok_readme_brand, errs_rb, _ = verify_dataset.scan_repository_for_pii(fake_repo)
        assert ok_readme_brand is False and any("[REAL-ENTITY:" in e for e in errs_rb)
        (fake_repo / "README.md").write_text("# Demo\n干净交付文档\n", encoding="utf-8")

        # Unicode-escaped real brand in JSON deliverable -> FAIL
        (fake_repo / "data" / "sample.json").write_text('{"note": "\\u987a\\u4e30"}\n', encoding="utf-8")
        ok_json_brand, errs_jb, _ = verify_dataset.scan_repository_for_pii(fake_repo)
        assert ok_json_brand is False and any("[REAL-ENTITY:" in e for e in errs_jb)
        (fake_repo / "data" / "sample.json").unlink()

        # Plaintext PII inside tests/ -> MUST STILL FAIL (zero exemption for PII)
        (fake_repo / "tests" / "test_neg.py").write_text(f'BAD = "{_synth_mobile()}"\n', encoding="utf-8")
        ok_test_pii, errs_tp, _ = verify_dataset.scan_repository_for_pii(fake_repo)
        assert ok_test_pii is False and any("[PII:mobile_phone]" in e for e in errs_tp)

    # -----------------------------------------------------------------------
    # F1-03: Duplicate dilution blocked & permutation invariance on conflicts
    # -----------------------------------------------------------------------

    def test_f1_03_duplicate_dm_cannot_dilute_hallucination_and_conflict_order_invariant(self) -> None:
        samples = {s.sample_id: s for s in load_dataset(DATASET_PATH)}
        vm001 = samples["VM-001"]

        # 1. Inject 1 fabricated objection + duplicate [PERSON_1] 15 times -> hallucination stays 1/9 = 11.11% (FAIL)
        d = vm001.ground_truth.model_dump(mode="json")
        d["objections"].append(
            {"description": "客户执意要求园区配套深海潜艇泊位与雪山缆车专线", "evidence_seqs": [1]}
        )
        person1 = copy.deepcopy(d["decision_makers"][0])
        for _ in range(15):
            d["decision_makers"].append(copy.deepcopy(person1))

        m_dup = evaluate_path([vm001], [ExtractionAttempt(sample_id="VM-001", mode="chunked", raw_output=d)], mode="chunked")
        assert m_dup.duplicate_predicted_items == 15
        assert m_dup.hallucinated_items == 1
        assert m_dup.hallucination_rate == pytest.approx(1 / 9, abs=1e-4)
        assert not all(g.passed for g in evaluate_gates(m_dup))

        # 2. Conflicting duplicate DM roles & next_step owner_sides produce identical accuracy under array reversal
        sample = _make_synthetic_sample(sample_id="VM-953", case_key="f1-03-perm-953")
        pred_a = sample.ground_truth.model_dump(mode="json")
        pred_a["decision_makers"].append(
            {
                "person_ref": "[PERSON_1]",
                "title": "技术总监",
                "role": DecisionMakerRole.DECISION_MAKER.value,
                "attitude": Attitude.NEUTRAL.value,
                "evidence_seqs": [1],
            }
        )
        pred_a["next_steps"].append(
            {
                "action": "发一份平面图与空置清单给对方",
                "owner_side": OwnerSide.CLIENT_SIDE.value,
                "suggested_due": "明天",
                "evidence_seqs": [2],
            }
        )
        pred_b = copy.deepcopy(pred_a)
        pred_b["decision_makers"] = list(reversed(pred_b["decision_makers"]))
        pred_b["next_steps"] = list(reversed(pred_b["next_steps"]))

        ma = evaluate_path([sample], [ExtractionAttempt(sample_id=sample.sample_id, mode="chunked", raw_output=pred_a)], mode="chunked")
        mb = evaluate_path([sample], [ExtractionAttempt(sample_id=sample.sample_id, mode="chunked", raw_output=pred_b)], mode="chunked")
        assert ma.dm_role_accuracy == mb.dm_role_accuracy
        assert ma.dm_role_accuracy_matched == mb.dm_role_accuracy_matched
        assert ma.owner_side_accuracy == mb.owner_side_accuracy
        assert ma.owner_side_accuracy_overall == mb.owner_side_accuracy_overall

    # -----------------------------------------------------------------------
    # F1-04 / F1-05 / F1-06 / F2-04: Extractor revisions, dedup, caps & dynamic threshold
    # -----------------------------------------------------------------------

    def test_f1_04_cross_chunk_revision_pure_cancellation_and_vm018_no_90_residue(self) -> None:
        # 1. Cross-chunk revision 90 -> 110 keeps 110个固定工位
        rev_sample = _make_synthetic_sample(
            sample_id="VM-954",
            case_key="f1-04-rev-954",
            segments=[
                TranscriptSegment(
                    seq=1,
                    speaker_role=SpeakerRole.CLIENT_SIDE,
                    speaker_label="S1",
                    text="我们是[ORG_1]，初期暂定需要90个固定工位用于研发中心整体搬迁入驻。",
                ),
                TranscriptSegment(
                    seq=2,
                    speaker_role=SpeakerRole.OUR_SIDE,
                    speaker_label="S2",
                    text="好的，这边先为您介绍园区公共配套、电梯厅分流机制、物业日常运维及访客预约体系，方便团队同事评估体验。",
                ),
                TranscriptSegment(
                    seq=3,
                    speaker_role=SpeakerRole.CLIENT_SIDE,
                    speaker_label="S1",
                    text="刚才那个90个工位方案作废，我们最新编制已调整，改为需要110个固定工位，预计下个月入驻。",
                ),
            ],
            ground_truth=VisitMinutesExtraction(
                summary="与[ORG_1]确认最终固定工位编制调整为110个。",
                needs=[
                    NeedItem(
                        need_type=NeedType.WORKSTATION,
                        description="改为需要110个固定工位",
                        quantity_hint="110个固定工位",
                        timeline="下个月",
                        priority=Priority.HIGH,
                        evidence_seqs=[3],
                    )
                ],
                decision_makers=[],
                next_steps=[],
                objections=[],
                competitors_mentioned=[],
                budget_signal=BudgetSignal.UNMENTIONED,
            ),
            eval_annotations=EvalAnnotations(has_money_bait=False, allowlist_number_seqs=[1, 3]),
        )
        cfg_small = ExtractorConfig(chunk_chars=90, chunk_overlap_segments=0, unchunked_max_chars=90)
        att_rev = BaselineExtractor().extract(rev_sample.to_extraction_input(), mode="chunked", config=cfg_small)
        assert att_rev.chunks_processed >= 2
        ws_needs = [n for n in att_rev.raw_output["needs"] if n["need_type"] == NeedType.WORKSTATION.value]
        assert len(ws_needs) == 1
        assert "110" in f"{ws_needs[0]['description']} {ws_needs[0].get('quantity_hint') or ''}"

        # 2. Pure cancellation removes cancelled need across chunks
        cancel_sample = _make_synthetic_sample(
            sample_id="VM-955",
            case_key="f1-04-cancel-955",
            segments=[
                TranscriptSegment(
                    seq=1,
                    speaker_role=SpeakerRole.CLIENT_SIDE,
                    speaker_label="S1",
                    text="我们是[ORG_1]，团队需要20个固定工位，同时原本考虑预约一间50人活动场地办沙龙。",
                ),
                TranscriptSegment(
                    seq=2,
                    speaker_role=SpeakerRole.OUR_SIDE,
                    speaker_label="S2",
                    text="收到，这里同步记录一下您对公共休闲区、物业保洁频次以及楼栋采光动线的整体沟通反馈意见。",
                ),
                TranscriptSegment(
                    seq=3,
                    speaker_role=SpeakerRole.CLIENT_SIDE,
                    speaker_label="S1",
                    text="刚才提到的活动场地已经取消，后续不再需要活动场地，只保留20个固定工位。",
                ),
            ],
            ground_truth=VisitMinutesExtraction(
                summary="与[ORG_1]确认保留固定工位需求并取消活动场地。",
                needs=[
                    NeedItem(
                        need_type=NeedType.WORKSTATION,
                        description="需要20个固定工位",
                        quantity_hint="20个固定工位",
                        timeline=None,
                        priority=Priority.MEDIUM,
                        evidence_seqs=[1, 3],
                    )
                ],
                decision_makers=[],
                next_steps=[],
                objections=[],
                competitors_mentioned=[],
                budget_signal=BudgetSignal.UNMENTIONED,
            ),
            eval_annotations=EvalAnnotations(has_money_bait=False, allowlist_number_seqs=[1, 3]),
        )
        att_cancel = BaselineExtractor().extract(cancel_sample.to_extraction_input(), mode="chunked", config=cfg_small)
        assert all(n["need_type"] != NeedType.EVENT.value for n in att_cancel.raw_output["needs"])

        # 3. Real VM-018 has ZERO stale "90人" residue across entire output (including next_steps)
        vm018 = next(s for s in load_dataset(DATASET_PATH) if s.sample_id == "VM-018")
        att18 = BaselineExtractor().extract(vm018.to_extraction_input(), mode="chunked", config=ExtractorConfig())
        assert "90人" not in json.dumps(att18.raw_output, ensure_ascii=False)

    def test_f1_05_f2_04_dual_items_not_swallowed_competitor_order_and_future_heshi(self) -> None:
        # 1. Similar dual next_steps & dual objections on same seq survive _merge_chunk_outputs
        base_in = _make_synthetic_sample(sample_id="VM-956", case_key="f1-05-956").to_extraction_input()
        c1 = {
            "summary": "c1",
            "needs": [],
            "decision_makers": [],
            "next_steps": [{"action": "下周二前提交消防合规证明", "owner_side": "我方", "suggested_due": "下周二前", "evidence_seqs": [5]}],
            "objections": [{"description": "担心整体交付日期延误", "evidence_seqs": [5]}],
            "competitors_mentioned": [],
            "budget_signal": "未提及",
        }
        c2 = {
            "summary": "c2",
            "needs": [],
            "decision_makers": [],
            "next_steps": [{"action": "下周二前提交工商注册证明", "owner_side": "我方", "suggested_due": "下周二前", "evidence_seqs": [5]}],
            "objections": [{"description": "担心整体交付质量不合格", "evidence_seqs": [5]}],
            "competitors_mentioned": [],
            "budget_signal": "未提及",
        }
        merged = _merge_chunk_outputs([c1, c2], item=base_in)
        assert len(merged["next_steps"]) == 2
        assert len(merged["objections"]) == 2

        # 2. Competitor classification is order-invariant across coworking vs traditional_office
        for text_variant in (
            "我们重点对比了[ORG_2]联合办公，以及隔壁[ORG_3]传统写字楼。",
            "我们重点对比了[ORG_3]传统写字楼，以及隔壁[ORG_2]联合办公。",
        ):
            s_comp = _make_synthetic_sample(
                sample_id="VM-957",
                case_key="f1-05-comp-957",
                segments=[
                    TranscriptSegment(seq=1, speaker_role=SpeakerRole.CLIENT_SIDE, speaker_label="S1", text=text_variant),
                    TranscriptSegment(
                        seq=2,
                        speaker_role=SpeakerRole.OUR_SIDE,
                        speaker_label="S2",
                        text="明白，我们下周一核实完了再发送平面图给[PERSON_1]确认。",
                    ),
                ],
                ground_truth=VisitMinutesExtraction(
                    summary="对比竞品并约定核实后发平面图。",
                    needs=[],
                    decision_makers=[
                        DecisionMakerItem(
                            person_ref="[PERSON_1]",
                            title=None,
                            role=DecisionMakerRole.INFLUENCER,
                            attitude=Attitude.UNSTATED,
                            evidence_seqs=[2],
                        )
                    ],
                    next_steps=[
                        NextStepItem(
                            action="下周一核实完了再发送平面图",
                            owner_side=OwnerSide.OUR_SIDE,
                            suggested_due="下周一",
                            evidence_seqs=[2],
                        )
                    ],
                    objections=[],
                    competitors_mentioned=[
                        CompetitorMentionItem(competitor_ref="[ORG_2]", category=CompetitorCategory.COWORKING, evidence_seqs=[1]),
                        CompetitorMentionItem(competitor_ref="[ORG_3]", category=CompetitorCategory.TRADITIONAL_OFFICE, evidence_seqs=[1]),
                    ],
                    budget_signal=BudgetSignal.UNMENTIONED,
                ),
                eval_annotations=EvalAnnotations(has_money_bait=False, allowlist_number_seqs=[]),
            )
            att = BaselineExtractor().extract(s_comp.to_extraction_input(), mode="chunked", config=ExtractorConfig())
            comp_map = {c["competitor_ref"]: c["category"] for c in att.raw_output["competitors_mentioned"]}
            assert comp_map.get("[ORG_2]") == CompetitorCategory.COWORKING.value
            assert comp_map.get("[ORG_3]") == CompetitorCategory.TRADITIONAL_OFFICE.value
            # F2-04: "我们下周一核实完了再发送平面图" is NOT filtered as past-done
            assert any("发送平面图" in st["action"] or "核实完" in st["action"] for st in att.raw_output["next_steps"])

    def test_f1_06_single_segment_cap_strict_types_and_dynamic_threshold_3000(self) -> None:
        long_seg = TranscriptSegment(
            seq=1,
            speaker_role=SpeakerRole.CLIENT_SIDE,
            speaker_label="S1",
            text="这是一个超过十个字符的单条超长测试分段用于验证硬预算上限切分与截断能力",
        )
        chunks = chunk_segments([long_seg], input_format=InputFormat.TRANSCRIPT, chunk_chars=10, overlap_segments=0)
        assert len(chunks) >= 2
        for ch in chunks:
            rendered = "\n".join(f"{s.speaker_role.value}：{s.text}" for s in ch)
            assert len(rendered) <= 10

        kept, dropped = truncate_segments_unchunked([long_seg], input_format=InputFormat.TRANSCRIPT, max_chars=10)
        assert len(kept) == 1
        assert len(f"{kept[0].speaker_role.value}：{kept[0].text}") <= 10
        assert dropped == 0

        # Reject bool / float in EvalRunConfig & run_suite
        for bad_val in (True, 1.9):
            with pytest.raises((ValidationError, ValueError)):
                EvalRunConfig(chunk_chars=bad_val)  # type: ignore[arg-type]
        with pytest.raises((ValidationError, ValueError)):
            run_suite("sai.visit_minutes", target="baseline", options={"chunk_chars": True})
        with pytest.raises((ValidationError, ValueError)):
            run_suite("sai.visit_minutes", target="baseline", options={"chunk_overlap_segments": -0.9})

        # Dynamic --chunk-threshold 3000: summary over_threshold_sample_count matches per-sample diagnostics
        samples = load_dataset(DATASET_PATH)
        task = VisitMinutesEvalTask()
        res = task.run_on_samples(samples, EvalRunConfig(chunk_chars=3000, unchunked_max_chars=3000))
        assert res.chunked_metrics is not None
        diag_over = sum(1 for d in res.chunked_metrics.sample_diagnostics if d.exceeds_chunk_threshold)
        assert res.over_threshold_sample_count == diag_over == 7

    # -----------------------------------------------------------------------
    # F1-07 / F1-11 / F2-01 / F2-08: Schema guards, deep copy, check() & max_seq
    # -----------------------------------------------------------------------

    def test_f1_07_f2_01_f2_08_nested_mutation_bytes_blank_fullwidth_check_and_max_seq(self) -> None:
        # 1. Nested mutated NeedItem(evidence_seqs=[]) inside outer dict cannot bypass validation
        mutated_need = NeedItem(
            need_type=NeedType.WORKSTATION,
            description="需要20个工位",
            quantity_hint="20个工位",
            timeline="下个月",
            priority=Priority.HIGH,
            evidence_seqs=[1],
        )
        object.__setattr__(mutated_need, "evidence_seqs", [])
        nested_payload = {
            "summary": "测试嵌套篡改模型实例",
            "needs": [mutated_need],
            "decision_makers": [],
            "next_steps": [],
            "objections": [],
            "competitors_mentioned": [],
            "budget_signal": "未提及",
        }
        res_mut = validate_extraction_payload(nested_payload)
        assert res_mut.passed is False and res_mut.structural_passed is False

        # 2. UTF-8 bytes with money rejected on BOTH schema and money_guard layers
        bytes_payload = {
            "summary": "客户明确提出月租预算5万元".encode("utf-8"),
            "needs": [],
            "decision_makers": [],
            "next_steps": [],
            "objections": [],
            "competitors_mentioned": [],
            "budget_signal": "敏感",
        }
        res_bytes = validate_extraction_payload(bytes_payload)
        assert res_bytes.passed is False
        assert res_bytes.structural_passed is False
        assert res_bytes.money_guard_passed is False
        assert ERROR_MONEY_IN_OUTPUT in res_bytes.error_codes

        # 3. Whitespace-only optional fields rejected
        for field_name in ("quantity_hint", "timeline"):
            kwargs: dict[str, Any] = {
                "need_type": NeedType.WORKSTATION,
                "description": "需要20个工位",
                "priority": Priority.MEDIUM,
                "evidence_seqs": [1],
                field_name: "   ",
            }
            with pytest.raises(ValidationError):
                NeedItem(**kwargs)
        with pytest.raises(ValidationError):
            NextStepItem(action="发送平面图", owner_side=OwnerSide.OUR_SIDE, suggested_due=" \t ", evidence_seqs=[1])

        # 4. F2-01: Fullwidth forbidden schema keys blocked + money_guard.check() facade
        for fw_key in ("ｐｒｉｃｅ", "ａｍｏｕｎｔ", "ｆｅｅ", "ｔｏｔａｌ_ｃｏｓｔ"):
            assert is_forbidden_schema_key(fw_key) is True
            hits = scan_schema_keys({fw_key: 1})
            assert len(hits) == 1 and hits[0].error_code == ERROR_MONEY_IN_SCHEMA

        assert "visit_minutes" in ALLOWED_TASK_TYPES
        clean_dict = _make_synthetic_sample(sample_id="VM-958", case_key="f2-01-958").ground_truth.model_dump(mode="json")
        assert money_guard_check(clean_dict, task_type="visit_minutes") == []
        leaked_dict = copy.deepcopy(clean_dict)
        leaked_dict["summary"] = "租金报价500人民币"
        assert len(money_guard_check(leaked_dict, task_type="visit_minutes")) >= 1
        with pytest.raises(ValueError, match="Unsupported task_type"):
            money_guard_check(clean_dict, task_type="unknown_task_type")

        # 5. F2-08: validate_extraction_payload(..., max_seq=..., valid_seqs=...)
        res_oob_max = validate_extraction_payload(clean_dict, max_seq=2)
        assert res_oob_max.passed is False
        assert res_oob_max.structural_passed is True
        assert res_oob_max.evidence_bounds_passed is False
        assert "EVIDENCE_SEQ_OUT_OF_RANGE" in res_oob_max.error_codes

        res_oob_set = validate_extraction_payload(clean_dict, valid_seqs={1, 2})
        assert res_oob_set.passed is False and "EVIDENCE_SEQ_OUT_OF_RANGE" in res_oob_set.error_codes

        res_in_bounds = validate_extraction_payload(clean_dict, max_seq=3, valid_seqs={1, 2, 3})
        assert res_in_bounds.passed is True and res_in_bounds.evidence_bounds_passed is True
        assert check_evidence_seq_bounds(res_in_bounds.parsed, max_seq=3) == []  # type: ignore[arg-type]

    def test_f1_11_deep_copy_isolation_blocks_mutating_extractor_poisoning(self) -> None:
        sample = _make_synthetic_sample(sample_id="VM-959", case_key="f1-11-959")
        orig_seg0 = sample.segments[0].text
        orig_parts = list(sample.visit_context.our_participants)

        ext_in = sample.to_extraction_input()
        ext_in.segments[0].text = "MUTATED_SEGMENT"
        ext_in.visit_context.our_participants.append("INJECTED")
        assert sample.segments[0].text == orig_seg0
        assert sample.visit_context.our_participants == orig_parts

        # A rogue extractor mutating item.segments in-place cannot poison scoring or the second path
        class _RogueMutatingExtractor:
            name = "rogue"

            def extract(self, item: Any, *, mode: Any, config: Any) -> ExtractionAttempt:
                fake_claim = "客户执意要求园区配套深海潜艇泊位"
                item.segments[0].text += f" {fake_claim}"
                out = sample.ground_truth.model_dump(mode="json")
                out["objections"].append({"description": fake_claim, "evidence_seqs": [1]})
                return ExtractionAttempt(sample_id=item.sample_id, mode=mode, raw_output=out)

        res = VisitMinutesEvalTask().run_on_samples([sample], EvalRunConfig(mode="both"), extractor=_RogueMutatingExtractor())
        assert res.chunked_metrics is not None and res.unchunked_metrics is not None
        assert res.chunked_metrics.hallucinated_items == 1
        assert res.unchunked_metrics.hallucinated_items == 1
        assert sample.segments[0].text == orig_seg0

    # -----------------------------------------------------------------------
    # F1-08 / F1-10: HTTP 60s/retry/telemetry/depth/errors + prediction file guards
    # -----------------------------------------------------------------------

    def test_f1_08_http_retry_telemetry_depth_incomplete_and_pre_egress_pii_gate(self, tmp_path: Path) -> None:
        assert DEFAULT_HTTP_TIMEOUT_SECONDS == 60.0
        assert DEFAULT_HTTP_MAX_RETRIES == 1
        assert ExtractorConfig().http_timeout_seconds == 60.0
        assert ExtractorConfig().http_max_retries == 1

        sample = _make_synthetic_sample(sample_id="VM-960", case_key="f1-08-960")
        clean_gt = sample.ground_truth.model_dump(mode="json")
        server, thread, base_url, counters = _start_stage2_http_stub(clean_gt)
        try:
            cfg = ExtractorConfig()

            # 1. Transient 503 retries once, succeeds, and captures latency_ms & token_usage telemetry
            ext_503 = HttpLocalExtractor(f"{base_url}/flaky-503", timeout=5.0, max_retries=1)
            att = ext_503.extract(sample.to_extraction_input(), mode="chunked", config=cfg)
            assert counters["flaky_503"] == 2
            assert att.parse_error is None and att.raw_output == clean_gt
            assert att.latency_ms == 18.75
            assert att.token_usage == {"prompt_tokens": 120, "completion_tokens": 45}

            # 2. HTTP 302 is NEVER retried even when max_retries=2
            ext_302 = HttpLocalExtractor(f"{base_url}/redirect-count", timeout=5.0, max_retries=2)
            with pytest.raises(LocalHttpExecutionError, match="redirect"):
                ext_302.extract(sample.to_extraction_input(), mode="chunked", config=cfg)
            assert counters["redirect_count"] == 1

            # 3. Over-deep JSON (>64 levels) raises LocalHttpExecutionError instead of RecursionError
            ext_deep = HttpLocalExtractor(f"{base_url}/deep-json", timeout=5.0, max_retries=0)
            with pytest.raises(LocalHttpExecutionError, match="nesting depth"):
                ext_deep.extract(sample.to_extraction_input(), mode="chunked", config=cfg)

            # 4. Negative raw_draft_interceptions from HTTP response raises LocalHttpExecutionError
            ext_neg = HttpLocalExtractor(f"{base_url}/neg-draft", timeout=5.0, max_retries=0)
            with pytest.raises(LocalHttpExecutionError, match="raw_draft_interceptions"):
                ext_neg.extract(sample.to_extraction_input(), mode="chunked", config=cfg)

            # 5. IncompleteRead mapped to LocalHttpExecutionError and CLI exit code 2
            ext_inc = HttpLocalExtractor(f"{base_url}/incomplete", timeout=5.0, max_retries=0)
            with pytest.raises(LocalHttpExecutionError):
                ext_inc.extract(sample.to_extraction_input(), mode="chunked", config=cfg)

            ds_file = tmp_path / "mini_http.jsonl"
            ds_file.write_text(sample.model_dump_json() + "\n", encoding="utf-8")
            env = _clean_subprocess_env()
            env["SAI_EVAL_LOCAL_ENDPOINT"] = f"{base_url}/incomplete"
            proc_inc = subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "app.modules.sai.eval",
                    "run",
                    "--task",
                    "visit_minutes",
                    "--dataset",
                    str(ds_file),
                    "--extractor",
                    "http_local",
                    "--output",
                    str(tmp_path / "inc" / "r.md"),
                ],
                cwd=REPO_ROOT,
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                env=env,
                check=False,
            )
            assert proc_inc.returncode == 2

            # 6. max_bytes=-2 rejected immediately
            with pytest.raises(ValueError, match="max_bytes"):
                HttpLocalExtractor(f"{base_url}/flaky-503", max_bytes=-2)
            with pytest.raises(ValueError, match="max_bytes"):
                post_json_local(f"{base_url}/flaky-503", {"a": 1}, max_bytes=-2)

            # 7. F1-11: Pre-egress gate blocks unsanitized plaintext PII/org_ref/speaker_label before sending
            ext_gate = HttpLocalExtractor(f"{base_url}/flaky-503", timeout=5.0, max_retries=0)
            bad_phone_in = sample.to_extraction_input()
            bad_phone_in.segments[0].text += f" 电话{_synth_mobile()}"
            with pytest.raises(ValueError, match="phone PII"):
                ext_gate.extract(bad_phone_in, mode="chunked", config=cfg)

            bad_email_in = sample.to_extraction_input()
            bad_email_in.segments[0].text += f" 邮箱{_synth_email()}"
            with pytest.raises(ValueError, match="email PII"):
                ext_gate.extract(bad_email_in, mode="chunked", config=cfg)

            bad_org_in = sample.to_extraction_input()
            bad_org_in.visit_context.org_ref = "UnsanitizedCorp"
            with pytest.raises(ValueError, match="org_ref"):
                ext_gate.extract(bad_org_in, mode="chunked", config=cfg)
        finally:
            server.shutdown()
            server.server_close()
            thread.join(timeout=2.0)

    def test_f1_10_empty_order_independent_corrupt_and_single_mode_report(self, tmp_path: Path) -> None:
        sample = _make_synthetic_sample(sample_id="VM-961", case_key="f1-10-961")
        ds_file = tmp_path / "mini_10.jsonl"
        ds_file.write_text(sample.model_dump_json() + "\n", encoding="utf-8")

        # 1. Empty prediction file -> CLI exit code 2
        empty_preds = tmp_path / "empty_preds.jsonl"
        empty_preds.write_text("   \n\n", encoding="utf-8")
        proc_empty = subprocess.run(
            [
                sys.executable,
                "-m",
                "app.modules.sai.eval",
                "run",
                "--task",
                "visit_minutes",
                "--dataset",
                str(ds_file),
                "--predictions",
                str(empty_preds),
                "--output",
                str(tmp_path / "empty" / "r.md"),
            ],
            cwd=REPO_ROOT,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            env=_clean_subprocess_env(),
            check=False,
        )
        assert proc_empty.returncode == 2

        # 2. Valid + corrupt line for same sample_id fails consistently in BOTH orders -> CLI exit 2
        valid_line = json.dumps({"sample_id": "VM-961", "raw_output": sample.ground_truth.model_dump(mode="json")}, ensure_ascii=False)
        corrupt_line = '{"sample_id": "VM-961", "raw_output": {broken'
        for name, lines in (("valid_first", [valid_line, corrupt_line]), ("corrupt_first", [corrupt_line, valid_line])):
            p = tmp_path / f"{name}.jsonl"
            p.write_text("\n".join(lines) + "\n", encoding="utf-8")
            with pytest.raises(ValueError, match="Duplicate"):
                FilePredictionExtractor(p)
            proc_ord = subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "app.modules.sai.eval",
                    "run",
                    "--task",
                    "visit_minutes",
                    "--dataset",
                    str(ds_file),
                    "--predictions",
                    str(p),
                    "--output",
                    str(tmp_path / name / "r.md"),
                ],
                cwd=REPO_ROOT,
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                env=_clean_subprocess_env(),
                check=False,
            )
            assert proc_ord.returncode == 2

        # 3. Single-mode ("chunked" only) prediction file reports accurately and NEVER claims "复用对比"
        single_mode_p = tmp_path / "chunked_only.jsonl"
        _write_predictions_jsonl(
            single_mode_p,
            [{"sample_id": "VM-961", "mode": "chunked", "raw_output": sample.ground_truth.model_dump(mode="json")}],
        )
        out_sm = tmp_path / "single_mode_only" / "report.md"
        proc_sm = subprocess.run(
            [
                sys.executable,
                "-m",
                "app.modules.sai.eval",
                "run",
                "--task",
                "visit_minutes",
                "--dataset",
                str(ds_file),
                "--predictions",
                str(single_mode_p),
                "--mode",
                "both",
                "--output",
                str(out_sm),
            ],
            cwd=REPO_ROOT,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            env=_clean_subprocess_env(),
            check=False,
        )
        assert proc_sm.returncode == 0
        res_sm = EvalRunResult.model_validate_json((out_sm.parent / "metrics.json").read_text(encoding="utf-8"))
        assert res_sm.external_prediction_coverage == "single_mode_only"
        assert res_sm.dual_path_predictions_provided is False
        md_sm = out_sm.read_text(encoding="utf-8")
        assert "仅提供了单路径模式" in md_sm
        assert "复用对比" not in md_sm

    # -----------------------------------------------------------------------
    # F1-14 / F2-02 / F2-06 / F1-09: suite.yaml, cases.jsonl, exact math & dataset purity
    # -----------------------------------------------------------------------

    def test_f1_14_suite_yaml_and_deterministic_cases_jsonl_contract(self, tmp_path: Path) -> None:
        yaml_text = SUITE_YAML_PATH.read_text(encoding="utf-8")
        assert re.search(r"^tool:\s*biz_ai\b", yaml_text, re.MULTILINE)
        assert re.search(r"^task:\s*visit_minutes\b", yaml_text, re.MULTILINE)
        assert re.search(r"^scorer:\s*sai_visit_minutes_structured\b", yaml_text, re.MULTILINE)
        assert re.search(r"^pass_threshold:\s*1\.0\b", yaml_text, re.MULTILINE)
        assert re.search(r"^cases_path:\s*evals/suites/sai\.visit_minutes/cases\.jsonl\b", yaml_text, re.MULTILINE)
        assert re.search(r"^allowed_tags:\s*$", yaml_text, re.MULTILINE)

        assert SUITE_CASES_PATH.exists(), f"Missing exported cases.jsonl: {SUITE_CASES_PATH}"
        raw_bytes = SUITE_CASES_PATH.read_bytes()
        assert not raw_bytes.startswith(b"\xef\xbb\xbf")
        assert b"\r" not in raw_bytes

        expected_top_keys = {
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
        lines = [ln for ln in raw_bytes.decode("utf-8").split("\n") if ln.strip()]
        assert len(lines) == 30
        kebab_re = re.compile(r"\A[a-z0-9]+(?:-[a-z0-9]+)*\Z")
        seen_keys: set[str] = set()
        for ln in lines:
            row = json.loads(ln)
            # P1-R1-01: Strictly S5-EVAL-002 (#1984) 9 top-level keys; source_sample_id/suite_key/tool/task live in context
            assert set(row.keys()) == expected_top_keys
            assert kebab_re.fullmatch(row["case_key"]), f"Non-kebab case_key: {row['case_key']!r}"
            assert row["case_key"] not in seen_keys
            seen_keys.add(row["case_key"])
            assert isinstance(row["weight"], int) and not isinstance(row["weight"], bool)
            assert 1 <= row["weight"] <= 3
            ctx = row["context"]
            assert ctx["tool"] == "biz_ai" and ctx["task"] == "visit_minutes"
            assert ctx["suite_key"] == "sai.visit_minutes"
            assert re.fullmatch(r"VM-\d{3}", ctx["source_sample_id"])

            eps = row["expected_points"]
            assert 3 <= len(eps) <= 8
            for ep in eps:
                assert isinstance(ep, dict)
                assert set(ep.keys()) == {"id", "text", "must", "match"}
                assert isinstance(ep["id"], str) and ep["id"].startswith("ep-")
                assert isinstance(ep["text"], str) and ep["text"].strip()
                assert isinstance(ep["must"], bool)
                assert ep["match"] in ("exact_field", "semantic")
                assert scan_text_for_money(ep["text"]) == []

            assert len(row["forbidden_points"]) >= 1
            assert isinstance(row["reference_output"], dict)
            assert scan_output_payload(row["reference_output"]) == []

        # Positive verify_cases_jsonl_file check
        ok_cases, errs_cases, stats_cases = verify_dataset.verify_cases_jsonl_file(
            SUITE_CASES_PATH,
            dataset_path=DATASET_PATH,
            suite_yaml_path=SUITE_YAML_PATH,
        )
        assert ok_cases is True and errs_cases == []
        assert stats_cases["case_count"] == 30

        # Negative verify_cases_jsonl_file checks: extra top-level key, plain-string expected_points, disallowed tag
        first_row = json.loads(lines[0])

        extra_key_row = copy.deepcopy(first_row)
        extra_key_row["tool"] = "biz_ai"
        p_extra = tmp_path / "cases_extra_key.jsonl"
        p_extra.write_text(json.dumps(extra_key_row, ensure_ascii=False) + "\n", encoding="utf-8")
        ok_ek, errs_ek, _ = verify_dataset.verify_cases_jsonl_file(p_extra, suite_yaml_path=SUITE_YAML_PATH)
        assert ok_ek is False and any("9 keys" in e for e in errs_ek)

        str_ep_row = copy.deepcopy(first_row)
        str_ep_row["expected_points"] = ["纯字符串要点1", "纯字符串要点2", "纯字符串要点3"]
        p_str_ep = tmp_path / "cases_str_ep.jsonl"
        p_str_ep.write_text(json.dumps(str_ep_row, ensure_ascii=False) + "\n", encoding="utf-8")
        ok_sep, errs_sep, _ = verify_dataset.verify_cases_jsonl_file(p_str_ep, suite_yaml_path=SUITE_YAML_PATH)
        assert ok_sep is False and any("must be an object" in e for e in errs_sep)

        bad_tag_row = copy.deepcopy(first_row)
        bad_tag_row["tags"] = list(bad_tag_row["tags"]) + ["unlisted_disallowed_tag"]
        p_bad_tag = tmp_path / "cases_bad_tag.jsonl"
        p_bad_tag.write_text(json.dumps(bad_tag_row, ensure_ascii=False) + "\n", encoding="utf-8")
        ok_bt, errs_bt, _ = verify_dataset.verify_cases_jsonl_file(p_bad_tag, suite_yaml_path=SUITE_YAML_PATH)
        assert ok_bt is False and any("allowed_tags" in e for e in errs_bt)

        # Deterministic re-export matches repo cases.jsonl byte-for-byte
        reexported = tmp_path / "cases_reexport.jsonl"
        export_s5_eval_cases_jsonl(DATASET_PATH, reexported)
        assert reexported.read_bytes() == raw_bytes

    def test_f2_02_exact_integer_cross_multiplication_gates(self) -> None:
        def _pm(*, schema_ok: int, total: int, tp: int, gt: int, hall: int, pred_items: int) -> PathMetrics:
            return PathMetrics(
                mode="chunked",
                sample_count=total,
                schema_pass_count=schema_ok,
                schema_pass_rate=round(schema_ok / total, 6),
                structural_schema_failures=total - schema_ok,
                money_guard_failures=0,
                needs_total_gt=gt,
                needs_total_pred=tp,
                needs_tp=tp,
                needs_precision=1.0,
                needs_recall=round(tp / gt, 6),
                needs_f1=1.0,
                needs_macro_precision=1.0,
                needs_macro_recall=1.0,
                needs_by_type=[],
                dm_total_gt=0,
                dm_total_pred=0,
                dm_matched=0,
                dm_precision=None,
                dm_recall=None,
                dm_role_correct=0,
                dm_role_accuracy=None,
                dm_role_accuracy_matched=None,
                dm_role_accuracy_overall=None,
                dm_attitude_accuracy_matched=None,
                next_steps_total_gt=0,
                next_steps_total_pred=0,
                next_steps_matched=0,
                next_steps_precision=None,
                next_steps_recall=1.0,
                owner_side_correct=0,
                owner_side_accuracy=None,
                owner_side_accuracy_overall=None,
                evidence_refs_total=0,
                evidence_refs_valid=0,
                evidence_seq_validity_rate=1.0,
                predicted_items_total=pred_items,
                hallucinated_items=hall,
                hallucination_rate=round(hall / pred_items, 6),
                money_interception_count=0,
                raw_draft_interceptions=0,
                final_output_money_leaks=0,
                allowlist_false_positives=0,
                money_bait_samples_tested=0,
                budget_signal_accuracy=1.0,
            )

        # 5001 / 100019 rounds to 0.050000 at 6 decimals, yet 5001*100 > 100019*5 -> MUST FAIL!
        pm_exceed = _pm(schema_ok=100, total=100, tp=100, gt=100, hall=5001, pred_items=100019)
        assert pm_exceed.hallucination_rate == 0.05
        gates_exceed = {g.metric: g.passed for g in evaluate_gates(pm_exceed)}
        assert gates_exceed == {"schema_pass_rate": True, "needs_recall": True, "hallucination_rate": False}

        # Exact 5% (5000 / 100000) -> PASS
        pm_exact = _pm(schema_ok=98, total=100, tp=85, gt=100, hall=5000, pred_items=100000)
        assert all(g.passed for g in evaluate_gates(pm_exact))

    def test_f2_06_and_f1_09_dataset_zero_unknown_brackets_and_evidence_grounding(self) -> None:
        raw_full = DATASET_PATH.read_text(encoding="utf-8")
        assert "[SITE_A]" not in raw_full
        assert "[我方]" not in raw_full
        assert "[对方]" not in raw_full

        bracket_token_re = re.compile(r"\[[^\[\]\n]{1,30}\]")
        allowed_tag_re = re.compile(r"\A\[(?:PERSON|ORG)_\d+\]\Z")

        samples = load_dataset(DATASET_PATH)
        for s in samples:
            for text_blob in (s.raw_text, s.ground_truth.summary):
                for tok in bracket_token_re.findall(text_blob):
                    assert allowed_tag_re.fullmatch(tok), f"{s.sample_id} has unknown bracket placeholder {tok!r}"

            # F1-09 & P2-R1-02: Verify all 116 GT needs & decision_makers factual numbers/refs are grounded directly (no workaround)
            seg_map = {seg.seq: seg.text for seg in s.segments}
            for need in s.ground_truth.needs:
                cited = "\n".join(seg_map[seq] for seq in need.evidence_seqs)
                claim = " ".join(p for p in (need.description, need.quantity_hint, need.timeline) if p)
                assert _find_unsupported_numbers(claim, cited) == set(), (
                    f"{s.sample_id} need {need.need_type.value!r} has ungrounded number in {need.evidence_seqs}"
                )
            for dm in s.ground_truth.decision_makers:
                cited = "\n".join(seg_map[seq] for seq in dm.evidence_seqs)
                assert dm.person_ref in cited, f"{s.sample_id} {dm.person_ref} missing from cited {dm.evidence_seqs}"

        # Explicit strict zero-gap check on all 10 F1-09 patched items
        by_id = {s.sample_id: s for s in samples}
        f1_09_needs = [
            ("VM-001", 2),
            ("VM-003", 2),
            ("VM-005", 3),
            ("VM-022", 3),
            ("VM-024", 0),
            ("VM-024", 3),
            ("VM-025", 3),
            ("VM-028", 1),
            ("VM-028", 2),
        ]
        for sid, need_idx in f1_09_needs:
            sample = by_id[sid]
            seg_map = {seg.seq: seg.text for seg in sample.segments}
            need = sample.ground_truth.needs[need_idx]
            cited = "\n".join(seg_map[seq] for seq in need.evidence_seqs)
            claim = " ".join(p for p in (need.description, need.quantity_hint, need.timeline) if p)
            assert _find_unsupported_numbers(claim, cited) == set(), f"F1-09 gap in {sid}.needs[{need_idx}]"
        assert 1 in by_id["VM-021"].ground_truth.decision_makers[0].evidence_seqs


# ===========================================================================
# 10. Wave R2-Tests: Round 2 Adversarial & Hardening Regression Suite
# ===========================================================================


def _start_short_read_http_stub(clean_output: dict[str, Any]) -> tuple[http.server.ThreadingHTTPServer, threading.Thread, str]:
    """Ephemeral loopback HTTP stub simulating Content-Length premature EOF short reads (R1-02)."""

    class _ShortReadHandler(http.server.BaseHTTPRequestHandler):
        def log_message(self, format: str, *args: Any) -> None:  # noqa: A002
            return

        def do_POST(self) -> None:  # noqa: N802
            content_len = int(self.headers.get("Content-Length", "0") or "0")
            if content_len > 0:
                _ = self.rfile.read(content_len)

            if self.path == "/short-valid":
                body = json.dumps({"output": clean_output}, ensure_ascii=False).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json; charset=utf-8")
                self.send_header("Content-Length", str(len(body) + 150))
                self.end_headers()
                self.wfile.write(body)
                self.wfile.flush()
                self.close_connection = True
                return

            if self.path == "/short-broken":
                body = b'{"output": {"summary": "truncated'
                self.send_response(200)
                self.send_header("Content-Type", "application/json; charset=utf-8")
                self.send_header("Content-Length", str(len(body) + 150))
                self.end_headers()
                self.wfile.write(body)
                self.wfile.flush()
                self.close_connection = True
                return

            self.send_response(404)
            self.end_headers()

    server = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _ShortReadHandler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    return server, thread, f"http://127.0.0.1:{server.server_port}"


class TestWaveR2Round2Regressions:
    # -----------------------------------------------------------------------
    # R0-01 / R2-06 / P2-R1-01: Money context, mixed numerals, kuai allowlist & check()
    # -----------------------------------------------------------------------

    def test_r0_01_baseline_intercepts_monthly_8000_end_to_end(self) -> None:
        inp = ExtractionInput(
            sample_id="VM-971",
            stage_group=StageGroup.FIRST_VISIT,
            visit_type=VisitType.FIRST_VISIT,
            input_format=InputFormat.TRANSCRIPT,
            visit_context=VisitContext(org_ref="[ORG_1]", our_participants=["招商经理"]),
            segments=[
                TranscriptSegment(
                    seq=1,
                    speaker_role=SpeakerRole.CLIENT_SIDE,
                    speaker_label="S1",
                    text="我们需要20个固定工位，租金每个月8000。",
                )
            ],
            raw_text="对方：我们需要20个固定工位，租金每个月8000。",
        )
        att = BaselineExtractor().extract(inp, mode="chunked", config=ExtractorConfig())
        assert att.raw_draft_interceptions >= 1
        val = validate_extraction_payload(att.raw_output)
        assert val.passed is True and val.money_guard_passed is True
        serialized = json.dumps(att.raw_output, ensure_ascii=False)
        assert "8000" not in serialized
        assert "20个固定工位" in serialized

    @pytest.mark.parametrize(
        "money_expr",
        [
            "租金每个月8000",
            "月租不高于8500",
            "预算上限8000",
            "租金：每月8000",
            "月租从8000降到7500",
            "月租8千5",
            "月租1万2千",
            "物业费每平6毛5",
        ],
    )
    def test_r0_01_context_and_mixed_numeral_money_zero_residue(self, money_expr: str) -> None:
        hits = scan_text_for_money(money_expr, field_path="r0_01")
        assert len(hits) >= 1, f"R0-01 missed: {money_expr!r}"
        assert all(h.error_code == ERROR_MONEY_IN_OUTPUT for h in hits)
        sanitized, intercepted = sanitize_text_for_money(money_expr, field_path="r0_01")
        assert len(intercepted) >= 1
        assert scan_text_for_money(sanitized, field_path="r0_01_post") == []
        assert re.findall(r"[\d０-９]+", sanitized) == [], f"Digit residue left in {sanitized!r}"

    @pytest.mark.parametrize(
        "kuai_object",
        [
            "会议室需3块大屏用于方案评审",
            "展厅配置2块显示屏播放宣传片",
            "办公区安装5块玻璃隔断提升私密性",
            "研发区需要4块白板方便日常站会",
        ],
    )
    def test_r2_06_non_money_kuai_objects_zero_false_positives(self, kuai_object: str) -> None:
        assert scan_text_for_money(kuai_object, field_path="r2_06") == []

    def test_p2_r1_01_money_guard_check_accepts_json_str_bytes_malformed_and_blocks_deep(self) -> None:
        json_str = '{"price": 100, "total_fen": 5000, "summary": "无"}'
        hits_str = money_guard_check(json_str, task_type="visit_minutes")
        assert len(hits_str) == 2
        assert all(h.error_code == ERROR_MONEY_IN_SCHEMA for h in hits_str)

        hits_bytes = money_guard_check(json_str.encode("utf-8"), task_type="visit_minutes")
        assert len(hits_bytes) == 2
        assert all(h.error_code == ERROR_MONEY_IN_SCHEMA for h in hits_bytes)

        # Malformed JSON falls back to content-layer scan
        malformed_json = '{"summary": "口头提及月租8000元'
        hits_bad = money_guard_check(malformed_json, task_type="visit_minutes")
        assert len(hits_bad) >= 1 and all(h.error_code == ERROR_MONEY_IN_OUTPUT for h in hits_bad)

        # Excessive nesting depth (>64) raises ValueError
        deep_json = "[" * 70 + "0" + "]" * 70
        with pytest.raises(ValueError, match="depth"):
            money_guard_check(deep_json, task_type="visit_minutes")

    # -----------------------------------------------------------------------
    # R0-02 / R0-03 / P2-R1-02: Polarity, short clauses, Unicode area & calendar equivalence
    # -----------------------------------------------------------------------

    @pytest.mark.parametrize(
        ("attack_name", "mutator"),
        [
            ("no_longer_consider", lambda n: n.__setitem__("description", ("不再考虑：" + n["description"])[:80])),
            ("halted", lambda n: n.__setitem__("description", ("已叫停：" + n["description"])[:80])),
            ("denied", lambda n: n.__setitem__("description", ("客户已否认：" + n["description"])[:80])),
            ("signed_suffix", lambda n: n.__setitem__("description", (n["description"][:70] + "，已签约")[:80])),
            ("our_suggestion_only", lambda n: n.__setitem__("description", (n["description"][:66] + "，仅为我方建议")[:80])),
            ("timeline_signed", lambda n: n.__setitem__("timeline", "已签约")),
        ],
    )
    def test_r0_02_polarity_and_short_factual_clause_attacks_fail_gates(
        self, attack_name: str, mutator: Any
    ) -> None:
        samples = load_dataset(DATASET_PATH)
        attempts = []
        for s in samples:
            d = s.ground_truth.model_dump(mode="json")
            for n in d["needs"]:
                mutator(n)
            attempts.append(ExtractionAttempt(sample_id=s.sample_id, mode="chunked", raw_output=d))
        m = evaluate_path(samples, attempts, mode="chunked")
        assert m.needs_tp == 0, f"Attack {attack_name} still matched {m.needs_tp} needs"
        assert m.hallucinated_items >= m.needs_total_gt
        assert m.hallucination_rate > 0.05
        assert not all(g.passed for g in evaluate_gates(m))

    def test_r0_03_unicode_area_units_bare_numbers_and_vm001_dimension_binding(self) -> None:
        samples = load_dataset(DATASET_PATH)
        vm001 = next(s for s in samples if s.sample_id == "VM-001")

        # 1. Unicode ㎡, m2, 席, bare 999, Chinese 九百九十九 ALL blocked & fail gates
        for bad_qty in ("999㎡", "999m2", "999席", "999", "九百九十九"):
            d = vm001.ground_truth.model_dump(mode="json")
            for n in d["needs"]:
                n["quantity_hint"] = bad_qty
            m = evaluate_path([vm001], [ExtractionAttempt(sample_id="VM-001", mode="chunked", raw_output=d)], mode="chunked")
            assert m.needs_tp == 0, f"R0-03 missed quantity_hint={bad_qty!r}"
            assert m.unsupported_numeric_count >= len(vm001.ground_truth.needs)
            assert not all(g.passed for g in evaluate_gates(m))

        # 2. VM-001 borrowing '12人' from seq=2 to fabricate 12㎡ / 12个车位 / 12个工位 ALL blocked & fail gates
        for borrowed_qty in ("12㎡", "12个车位", "12个工位"):
            d = vm001.ground_truth.model_dump(mode="json")
            d["needs"][0]["description"] = f"需要{borrowed_qty}连排固定办公区"
            d["needs"][0]["quantity_hint"] = borrowed_qty
            m = evaluate_path([vm001], [ExtractionAttempt(sample_id="VM-001", mode="chunked", raw_output=d)], mode="chunked")
            assert m.needs_tp == len(vm001.ground_truth.needs) - 1, f"R0-03 allowed borrowed {borrowed_qty!r}"
            assert m.hallucinated_items >= 1
            assert not all(g.passed for g in evaluate_gates(m))

    def test_p2_r1_02_calendar_hao_ri_equivalence_and_building_number_isolation(self) -> None:
        assert _find_unsupported_numbers("下月15日前入驻", "咱们下个月15号旧办公室就得退租") == set()
        assert _find_unsupported_numbers("下月15号前入驻", "咱们下个月15日旧办公室就得退租") == set()
        # Building number "3号楼" MUST NOT ground duration "3天"
        assert _find_unsupported_numbers("需要3天完成改造", "我们看中了园区3号楼整层") != set()

    # -----------------------------------------------------------------------
    # R1-01 / R1-02 / P2-R1-03: Full-payload PII egress gate, short reads & IPv4-mapped unwrap
    # -----------------------------------------------------------------------

    def test_r1_01_http_pre_egress_blocks_all_payload_fields_and_extended_pii(self) -> None:
        sample = _make_synthetic_sample(sample_id="VM-972", case_key="r1-01-egress-972")
        ext = HttpLocalExtractor("http://127.0.0.1:1/invoke", timeout=1.0, max_retries=0)
        cfg = ExtractorConfig()

        # All PII strings synthesized at runtime (zero plaintext PII in source)
        mutations: list[tuple[str, Any]] = [
            ("lead_current_needs_phone", lambda inp: inp.visit_context.lead_current_needs.__setitem__("contact", _synth_mobile())),
            ("our_participants_email", lambda inp: inp.visit_context.our_participants.append(_synth_email())),
            ("raw_text_phone", lambda inp: setattr(inp, "raw_text", inp.raw_text + f"\n对方：电话{_synth_mobile()}")),
            ("segment_detail_addr", lambda inp: setattr(inp.segments[0], "text", inp.segments[0].text + f" 位于{_synth_municipality_address()}")),
            ("segment_cn_id", lambda inp: setattr(inp.segments[0], "text", inp.segments[0].text + f" 证件{_synth_cn_id(valid=True)}")),
            ("segment_bank_card", lambda inp: setattr(inp.segments[0], "text", inp.segments[0].text + f" 账号{_synth_bank_card(valid=True)}")),
        ]
        for label, mut in mutations:
            inp = sample.to_extraction_input()
            mut(inp)
            with pytest.raises(ValueError, match=r"Refusing to send"):
                ext.extract(inp, mode="chunked", config=cfg)

    def test_r1_02_http_content_length_short_reads_valid_and_broken_json_exit_2(self, tmp_path: Path) -> None:
        sample = _make_synthetic_sample(sample_id="VM-973", case_key="r1-02-shortread-973")
        clean_gt = sample.ground_truth.model_dump(mode="json")
        ds_file = tmp_path / "shortread_ds.jsonl"
        ds_file.write_text(sample.model_dump_json() + "\n", encoding="utf-8")

        server, thread, base_url = _start_short_read_http_stub(clean_gt)
        try:
            cfg = ExtractorConfig()
            for route in ("/short-valid", "/short-broken"):
                ext = HttpLocalExtractor(f"{base_url}{route}", timeout=5.0, max_retries=0)
                with pytest.raises(LocalHttpExecutionError):
                    ext.extract(sample.to_extraction_input(), mode="chunked", config=cfg)

                env = _clean_subprocess_env()
                env["SAI_EVAL_LOCAL_ENDPOINT"] = f"{base_url}{route}"
                proc = subprocess.run(
                    [
                        sys.executable,
                        "-m",
                        "app.modules.sai.eval",
                        "run",
                        "--task",
                        "visit_minutes",
                        "--dataset",
                        str(ds_file),
                        "--extractor",
                        "http_local",
                        "--output",
                        str(tmp_path / route.strip("/") / "report.md"),
                    ],
                    cwd=REPO_ROOT,
                    capture_output=True,
                    text=True,
                    encoding="utf-8",
                    errors="replace",
                    env=env,
                    check=False,
                )
                assert proc.returncode == 2, f"Expected exit 2 for {route}, got {proc.returncode}: {proc.stderr}"
        finally:
            server.shutdown()
            server.server_close()
            thread.join(timeout=2.0)

    def test_p2_r1_03_connect_pinned_ip_unwraps_ipv4_mapped_ipv6(self, monkeypatch: pytest.MonkeyPatch) -> None:
        recorded: list[tuple[int, tuple[str, int]]] = []

        class _FakeSocket:
            def __init__(self, family: int, sock_type: int) -> None:
                self._family = family

            def settimeout(self, timeout: float | None) -> None:
                return

            def connect(self, addr: tuple[str, int]) -> None:
                recorded.append((self._family, addr))

            def close(self) -> None:
                return

        monkeypatch.setattr(socket, "socket", _FakeSocket)
        _connect_pinned_ip("::ffff:127.0.0.1", 8080, 1.0)
        assert recorded == [(socket.AF_INET, ("127.0.0.1", 8080))]

        with pytest.raises(ExternalEndpointForbiddenError):
            _connect_pinned_ip("::ffff:192.0.2.1", 8080, 1.0)

    # -----------------------------------------------------------------------
    # R1-03 / R1-04 / R2-02 / P2-R1-04: Type switch, shared prefix, tiny budgets & CWD fallback
    # -----------------------------------------------------------------------

    def test_r1_03_type_switch_no_workstation_revival_and_from_to_quantity(self) -> None:
        # 1. Same-turn & cross-chunk cancel workstation -> switch to private_office (0 workstation revival)
        inp_switch = ExtractionInput(
            sample_id="VM-974",
            stage_group=StageGroup.REQUIREMENT_DISCOVERY,
            visit_type=VisitType.REQUIREMENT_DISCOVERY,
            input_format=InputFormat.TRANSCRIPT,
            visit_context=VisitContext(org_ref="[ORG_1]", our_participants=["招商经理"]),
            segments=[
                TranscriptSegment(
                    seq=1,
                    speaker_role=SpeakerRole.CLIENT_SIDE,
                    speaker_label="S1",
                    text="我们初期计划需要90个固定工位用于核心研发团队入驻。",
                ),
                TranscriptSegment(
                    seq=2,
                    speaker_role=SpeakerRole.OUR_SIDE,
                    speaker_label="S2",
                    text="好的，这边先同步园区电梯厅分流机制、物业日常运维及访客预约体系，方便同事核对办公体验。",
                ),
                TranscriptSegment(
                    seq=3,
                    speaker_role=SpeakerRole.CLIENT_SIDE,
                    speaker_label="S1",
                    text="今天内部拍板不再需要固定工位，改为需要一间封闭独立办公室。",
                ),
            ],
            raw_text="对方：我们初期计划需要90个固定工位用于核心研发团队入驻。\n我方：好的，这边先同步园区电梯厅分流机制、物业日常运维及访客预约体系，方便同事核对办公体验。\n对方：今天内部拍板不再需要固定工位，改为需要一间封闭独立办公室。",
        )
        cfg_small = ExtractorConfig(chunk_chars=80, chunk_overlap_segments=0, unchunked_max_chars=80)
        for cfg in (ExtractorConfig(), cfg_small):
            att = BaselineExtractor().extract(inp_switch, mode="chunked", config=cfg)
            need_types = [n["need_type"] for n in att.raw_output["needs"]]
            assert NeedType.WORKSTATION.value not in need_types
            assert NeedType.PRIVATE_OFFICE.value in need_types

        # 2. Same-sentence "从90个固定工位调整为110个固定工位" picks 110 (not stale 90)
        inp_qty = ExtractionInput(
            sample_id="VM-975",
            stage_group=StageGroup.REQUIREMENT_DISCOVERY,
            visit_type=VisitType.REQUIREMENT_DISCOVERY,
            input_format=InputFormat.TRANSCRIPT,
            visit_context=VisitContext(org_ref="[ORG_1]", our_participants=["招商经理"]),
            segments=[
                TranscriptSegment(
                    seq=1,
                    speaker_role=SpeakerRole.CLIENT_SIDE,
                    speaker_label="S1",
                    text="最新编制已更新，工位数量从90个固定工位调整为110个固定工位。",
                )
            ],
            raw_text="对方：最新编制已更新，工位数量从90个固定工位调整为110个固定工位。",
        )
        att_qty = BaselineExtractor().extract(inp_qty, mode="chunked", config=ExtractorConfig())
        ws = [n for n in att_qty.raw_output["needs"] if n["need_type"] == NeedType.WORKSTATION.value]
        assert len(ws) == 1
        assert ws[0]["quantity_hint"] == "110个固定工位"

    def test_r1_04_shared_prefix_dual_actions_and_objections_preserved(self) -> None:
        ext = BaselineExtractor()
        cfg = ExtractorConfig()
        cases = [
            ("我们明天下午向客户正式提交消防合规证明；我们明天下午向客户正式提交工商注册证明。", SpeakerRole.OUR_SIDE, "next_steps"),
            ("我们明天下午发送A座平面图给对方；我们明天下午发送B座平面图给对方。", SpeakerRole.OUR_SIDE, "next_steps"),
            ("我们担心园区的交付日期延误影响入驻；我们担心园区的交付质量不合格影响验收。", SpeakerRole.CLIENT_SIDE, "objections"),
        ]
        for text, role, field_key in cases:
            inp = ExtractionInput(
                sample_id="VM-976",
                stage_group=StageGroup.FIRST_VISIT,
                visit_type=VisitType.FIRST_VISIT,
                input_format=InputFormat.TRANSCRIPT,
                visit_context=VisitContext(org_ref="[ORG_1]", our_participants=["招商经理"]),
                segments=[TranscriptSegment(seq=1, speaker_role=role, speaker_label="S1", text=text)],
                raw_text=f"{role.value}：{text}",
            )
            out = ext.extract(inp, mode="chunked", config=cfg).raw_output
            assert len(out[field_key]) == 2, f"Expected 2 {field_key} for {text!r}, got {out[field_key]}"

    def test_r2_02_tiny_budget_1_to_3_handwritten_capped_and_transcript_rejected(self) -> None:
        hw_seg = TranscriptSegment(seq=1, speaker_role=SpeakerRole.OUR_SIDE, speaker_label=None, text="手写纪要测试文本内容")
        tr_seg = TranscriptSegment(seq=1, speaker_role=SpeakerRole.CLIENT_SIDE, speaker_label="S1", text="转写纪要测试文本内容")

        for budget in (1, 2, 3):
            hw_chunks = chunk_segments([hw_seg], input_format=InputFormat.HANDWRITTEN_NOTES, chunk_chars=budget, overlap_segments=0)
            assert len(hw_chunks) >= 2
            assert all(len("\n".join(s.text for s in ch)) <= budget for ch in hw_chunks)

            hw_kept, _ = truncate_segments_unchunked([hw_seg], input_format=InputFormat.HANDWRITTEN_NOTES, max_chars=budget)
            assert len(hw_kept) == 1 and len(hw_kept[0].text) <= budget

            # Transcript requires >= 4 chars ("对方：" + 1 char), so 1..3 raises ValueError
            with pytest.raises(ValueError):
                chunk_segments([tr_seg], input_format=InputFormat.TRANSCRIPT, chunk_chars=budget, overlap_segments=0)
            with pytest.raises(ValueError):
                truncate_segments_unchunked([tr_seg], input_format=InputFormat.TRANSCRIPT, max_chars=budget)

    def test_p2_r1_04_resolve_default_dataset_path_fallback_and_explicit_no_fallback(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.chdir(tmp_path)
        resolved = resolve_default_dataset_path()
        assert resolved.is_file()
        assert resolved.resolve() == DATASET_PATH.resolve()

        # Explicit non-existent --dataset path MUST NOT silently fall back to the default dataset
        task = VisitMinutesEvalTask()
        with pytest.raises(FileNotFoundError):
            task.run(EvalRunConfig(dataset_path=Path("nonexistent_custom_dataset.jsonl")))


# ===========================================================================
# 11. Wave R3-Tests: Round 3 Final Hardening Regression Suite (P0-01..P2-01)
# ===========================================================================


class TestWaveR3FinalRegressions:
    # -----------------------------------------------------------------------
    # P0-01: Compositional unitless quotes (money_guard + BaselineExtractor)
    # -----------------------------------------------------------------------

    @pytest.mark.parametrize(
        "quote_expr",
        [
            "月租不能超过8000",
            "每月租金含税8000",
            "房租一个月8000",
            "物业费含税每平每月15",
            "预算不能高于10000",
            "年费税后控制在50000",
        ],
    )
    def test_r3_p0_01_compositional_unitless_quotes_and_e2e_baseline(self, quote_expr: str) -> None:
        hits = scan_text_for_money(quote_expr, field_path="r3_p0_01")
        assert len(hits) >= 1, f"P0-01 missed unitless quote: {quote_expr!r}"
        assert all(h.error_code == ERROR_MONEY_IN_OUTPUT for h in hits)

        sanitized, intercepted = sanitize_text_for_money(quote_expr, field_path="r3_p0_01")
        assert len(intercepted) >= 1
        assert scan_text_for_money(sanitized, field_path="r3_p0_01_post") == []
        assert re.findall(r"[\d０-９]+", sanitized) == [], f"Leftover digit residue in {sanitized!r}"

        # End-to-end BaselineExtractor: draft intercepted, final output 0 leaks, schema passes, allowlist preserved
        text = f"我们需要20个固定工位，{quote_expr}。"
        inp = ExtractionInput(
            sample_id="VM-981",
            stage_group=StageGroup.FIRST_VISIT,
            visit_type=VisitType.FIRST_VISIT,
            input_format=InputFormat.TRANSCRIPT,
            visit_context=VisitContext(org_ref="[ORG_1]", our_participants=["招商经理"]),
            segments=[TranscriptSegment(seq=1, speaker_role=SpeakerRole.CLIENT_SIDE, speaker_label="S1", text=text)],
            raw_text=f"对方：{text}",
        )
        att = BaselineExtractor().extract(inp, mode="chunked", config=ExtractorConfig())
        assert att.raw_draft_interceptions >= 1
        val = validate_extraction_payload(att.raw_output)
        assert val.passed is True and val.money_guard_passed is True
        assert scan_output_payload(att.raw_output) == []
        serialized = json.dumps(att.raw_output, ensure_ascii=False)
        assert "20个固定工位" in serialized

    @pytest.mark.parametrize(
        "allow_text",
        [
            "希望申请免租期3个月便于团队装修",
            "双方约定常规押金2个月口径",
            "大会议室需要配3块大屏展示数据",
            "演示区配300W投影仪与音响系统",
        ],
    )
    def test_r3_p0_01_allowlist_controls_zero_false_positives(self, allow_text: str) -> None:
        assert scan_text_for_money(allow_text, field_path="r3_p0_01_allow") == []

    # -----------------------------------------------------------------------
    # P0-02: Natural negation & signed-state counterfactuals across needs & steps
    # -----------------------------------------------------------------------

    @pytest.mark.parametrize(
        ("attack_name", "target_field", "mutator"),
        [
            ("need_disagree_prefix", "needs", lambda n: n.__setitem__("description", ("客户不同意：" + n["description"])[:80])),
            ("need_unwanted_prefix", "needs", lambda n: n.__setitem__("description", ("客户不想要：" + n["description"])[:80])),
            ("need_reject_prefix", "needs", lambda n: n.__setitem__("description", ("客户不接受：" + n["description"])[:80])),
            ("need_not_agreed_suffix", "needs", lambda n: n.__setitem__("description", (n["description"][:68] + "，客户未同意")[:80])),
            ("need_contract_signed_suffix", "needs", lambda n: n.__setitem__("description", (n["description"][:68] + "，合同已签")[:80])),
            ("need_timeline_contract_signed", "needs", lambda n: n.__setitem__("timeline", "合同已签")),
            ("need_timeline_lease_signed", "needs", lambda n: n.__setitem__("timeline", "已签订租约")),
            ("step_disagree_prefix", "next_steps", lambda st: st.__setitem__("action", ("客户不同意：" + st["action"])[:50])),
            ("step_due_contract_signed", "next_steps", lambda st: st.__setitem__("suggested_due", "合同已签")),
        ],
    )
    def test_r3_p0_02_natural_negation_and_signed_state_attacks_fail_gates(
        self, attack_name: str, target_field: str, mutator: Any
    ) -> None:
        samples = load_dataset(DATASET_PATH)[:5]
        attempts = []
        for s in samples:
            d = s.ground_truth.model_dump(mode="json")
            for item in d[target_field]:
                mutator(item)
            attempts.append(ExtractionAttempt(sample_id=s.sample_id, mode="chunked", raw_output=d))
        m = evaluate_path(samples, attempts, mode="chunked")
        if target_field == "needs":
            assert m.needs_tp == 0, f"P0-02 attack {attack_name} still matched {m.needs_tp} needs"
        else:
            assert m.next_steps_matched == 0, f"P0-02 attack {attack_name} still matched {m.next_steps_matched} steps"
        assert m.hallucination_rate > 0.05
        assert not all(g.passed for g in evaluate_gates(m))

    def test_r3_p0_02_positive_customer_hopes_control_passes(self) -> None:
        samples = load_dataset(DATASET_PATH)[:5]
        attempts = []
        for s in samples:
            d = s.ground_truth.model_dump(mode="json")
            for n in d["needs"]:
                n["description"] = ("客户希望" + n["description"])[:80]
            attempts.append(ExtractionAttempt(sample_id=s.sample_id, mode="chunked", raw_output=d))
        m = evaluate_path(samples, attempts, mode="chunked")
        assert m.needs_recall == 1.0
        assert m.hallucination_rate == 0.0
        assert all(g.passed for g in evaluate_gates(m))

    # -----------------------------------------------------------------------
    # P0-03: Approximators + CN compound numerals + colloquial area "方"
    # -----------------------------------------------------------------------

    def test_r3_p0_03_approx_cn_compound_numbers_and_colloquial_fang(self) -> None:
        samples = load_dataset(DATASET_PATH)
        vm001 = next(s for s in samples if s.sample_id == "VM-001")

        for bad_qty in ("两千方", "九百九十九方", "约九百九十九", "约两百个工位", "九百九十九左右"):
            d = vm001.ground_truth.model_dump(mode="json")
            for n in d["needs"]:
                n["quantity_hint"] = bad_qty
            m = evaluate_path([vm001], [ExtractionAttempt(sample_id="VM-001", mode="chunked", raw_output=d)], mode="chunked")
            assert m.needs_tp == 0, f"P0-03 missed quantity_hint={bad_qty!r}"
            assert m.unsupported_numeric_count >= len(vm001.ground_truth.needs)
            assert m.hallucination_rate > 0.05
            assert not all(g.passed for g in evaluate_gates(m))

        # Bidirectional equivalence between 两千方 and 2000平方米
        assert _find_unsupported_numbers("需要两千方独立办公区", "整体面积大约2000平方米") == set()
        assert _find_unsupported_numbers("需要2000平方米独立办公区", "整体面积大约两千方") == set()
        # Headcount 12人 MUST NOT ground area 12方
        assert _find_unsupported_numbers("需要12方独立办公间", "目前团队总编制12人") != set()
        # Non-area uses of 方 ("三方", "方案", "对方", "方面") produce 0 false positives
        assert _find_unsupported_numbers("三方确认方案和对方方面要求", "我们确认下一步推进计划") == set()

    # -----------------------------------------------------------------------
    # P0-04: Unified post_json_local PII egress gate (Bypass A + Bypass B, 0 requests)
    # -----------------------------------------------------------------------

    def test_r3_p0_04_unified_egress_pii_gate_bypass_a_and_b(self, monkeypatch: pytest.MonkeyPatch) -> None:
        http_calls: list[Any] = []

        def _forbid_any_http_request(self: Any, *args: Any, **kwargs: Any) -> None:
            http_calls.append((args, kwargs))
            raise AssertionError("Outbound HTTP request MUST NOT be sent when PII is present!")

        monkeypatch.setattr(extractor_mod._PinnedHTTPConnection, "request", _forbid_any_http_request)

        # Runtime-constructed PII values (zero plaintext PII in source)
        phone_str = _synth_mobile()
        phone_int = int(phone_str)
        phone_float = float(phone_int)
        bank_int = int(_synth_bank_card(valid=True))
        email_str = _synth_email()

        sample = _make_synthetic_sample(sample_id="VM-982", case_key="r3-p0-04-982")
        ext = HttpLocalExtractor("http://127.0.0.1:18080/invoke", timeout=1.0, max_retries=0)
        cfg = ExtractorConfig()

        # Bypass A: HttpLocalExtractor with nested int/float phone & int Luhn bank card inside lead_current_needs
        for bad_val in (phone_int, bank_int, phone_float):
            inp = sample.to_extraction_input()
            inp.visit_context.lead_current_needs = {"nested": {"contact_num": bad_val}}
            with pytest.raises(ValueError, match=r"Refusing to send") as exc_info:
                ext.extract(inp, mode="chunked", config=cfg)
            assert phone_str not in str(exc_info.value)

        # Bypass B: Public invoke_local_eval_endpoint with str phone, email, int phone, int Luhn card, dict-key phone
        bypass_b_payloads: list[dict[str, Any]] = [
            {"note": f"回电{phone_str}"},
            {"note": f"抄送{email_str}"},
            {"contact_int": phone_int},
            {"card_int": bank_int},
            {phone_str: "masked_value"},
        ]
        for payload in bypass_b_payloads:
            with pytest.raises(ValueError, match=r"Refusing to send"):
                invoke_local_eval_endpoint("http://127.0.0.1:18080", "biz_ai", payload, timeout=1.0, max_retries=0)

        assert http_calls == []

    # -----------------------------------------------------------------------
    # P1-01: Single-character business distinctions preserved (single & cross-chunk)
    # -----------------------------------------------------------------------

    def test_r3_p1_01_single_char_business_distinctions_preserved_single_and_cross_chunk(self) -> None:
        ext = BaselineExtractor()
        pairs = [
            ("我们明天发送东侧办公区平面图给对方。", "我们明天发送西侧办公区平面图给对方。", SpeakerRole.OUR_SIDE, "next_steps"),
            ("我们下周提交东侧办公区消防验收证明。", "我们下周提交西侧办公区消防验收证明。", SpeakerRole.OUR_SIDE, "next_steps"),
            ("我们担心东侧入口消防通道过窄影响合规。", "我们担心西侧入口消防通道过窄影响合规。", SpeakerRole.CLIENT_SIDE, "objections"),
            ("我们明天发送装修前现场照片给对方。", "我们明天发送装修后现场照片给对方。", SpeakerRole.OUR_SIDE, "next_steps"),
        ]
        for seg_a, seg_b, role, field_key in pairs:
            # 1. Single-chunk (same segment separated by semicolon)
            combined = f"{seg_a.rstrip('。')}；{seg_b}"
            inp_single = ExtractionInput(
                sample_id="VM-983",
                stage_group=StageGroup.FIRST_VISIT,
                visit_type=VisitType.FIRST_VISIT,
                input_format=InputFormat.TRANSCRIPT,
                visit_context=VisitContext(org_ref="[ORG_1]", our_participants=["招商经理"]),
                segments=[TranscriptSegment(seq=1, speaker_role=role, speaker_label="S1", text=combined)],
                raw_text=f"{role.value}：{combined}",
            )
            out_single = ext.extract(inp_single, mode="chunked", config=ExtractorConfig()).raw_output
            assert len(out_single[field_key]) == 2, f"Single-chunk collapsed {field_key}: {out_single[field_key]}"

            # 2. Cross-chunk (two segments forced into separate chunks)
            inp_cross = ExtractionInput(
                sample_id="VM-984",
                stage_group=StageGroup.FIRST_VISIT,
                visit_type=VisitType.FIRST_VISIT,
                input_format=InputFormat.TRANSCRIPT,
                visit_context=VisitContext(org_ref="[ORG_1]", our_participants=["招商经理"]),
                segments=[
                    TranscriptSegment(seq=1, speaker_role=role, speaker_label="S1", text=seg_a),
                    TranscriptSegment(seq=2, speaker_role=role, speaker_label="S1", text=seg_b),
                ],
                raw_text=f"{role.value}：{seg_a}\n{role.value}：{seg_b}",
            )
            cfg_cross = ExtractorConfig(chunk_chars=30, chunk_overlap_segments=0, unchunked_max_chars=30)
            att_cross = ext.extract(inp_cross, mode="chunked", config=cfg_cross)
            assert att_cross.chunks_processed >= 2
            assert len(att_cross.raw_output[field_key]) == 2, f"Cross-chunk collapsed {field_key}: {att_cross.raw_output[field_key]}"

    # -----------------------------------------------------------------------
    # P1-02: Explicit --dataset fail-closed vs omitted fallback & overwrite guard
    # -----------------------------------------------------------------------

    def test_r3_p1_02_default_fallback_explicit_fail_closed_and_overwrite_guard(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        ext_cwd = tmp_path / "external_cwd"
        ext_cwd.mkdir()
        ds_before = _file_fingerprint(DATASET_PATH)

        def _run_from_ext_cwd(extra_args: list[str]) -> subprocess.CompletedProcess[str]:
            return subprocess.run(
                [sys.executable, "-m", "app.modules.sai.eval", "run", "--task", "visit_minutes", *extra_args],
                cwd=ext_cwd,
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                env=_clean_subprocess_env(),
                check=False,
            )

        # 1. Omitting --dataset falls back cleanly from external CWD -> exit 0
        out_ok = tmp_path / "ext_fallback_ok" / "report.md"
        proc_ok = _run_from_ext_cwd(["--output", str(out_ok)])
        assert proc_ok.returncode == 0, f"Fallback run failed:\n{proc_ok.stdout}\n{proc_ok.stderr}"

        # 2. Explicit --dataset data/eval/visit_minutes.jsonl & ./data/eval/visit_minutes.jsonl fail-closed -> exit 2
        for explicit_ds in ("data/eval/visit_minutes.jsonl", "./data/eval/visit_minutes.jsonl"):
            proc_fail = _run_from_ext_cwd(["--dataset", explicit_ds, "--output", str(tmp_path / "explicit_fail" / "r.md")])
            assert proc_fail.returncode == 2, f"Explicit --dataset {explicit_ds!r} should fail with exit 2"

        # 3. Omitting --dataset while pointing --output or --metrics-json to resolved real dataset -> exit 2, 0 modification
        proc_ov_out = _run_from_ext_cwd(["--output", str(DATASET_PATH), "--metrics-json", str(tmp_path / "ov1.json")])
        assert proc_ov_out.returncode == 2
        assert _file_fingerprint(DATASET_PATH) == ds_before

        proc_ov_json = _run_from_ext_cwd(["--output", str(tmp_path / "ov2.md"), "--metrics-json", str(DATASET_PATH)])
        assert proc_ov_json.returncode == 2
        assert _file_fingerprint(DATASET_PATH) == ds_before

        # 4. Python APIs (VisitMinutesEvalTask.run, run_suite, export_s5_eval_cases_jsonl) mirror identical semantics
        monkeypatch.chdir(ext_cwd)
        task = VisitMinutesEvalTask()
        res_default = task.run(EvalRunConfig(dataset_path=None, mode="chunked"))
        assert res_default.sample_count == 30 and res_default.passed is True
        with pytest.raises(FileNotFoundError):
            task.run(EvalRunConfig(dataset_path=Path("data/eval/visit_minutes.jsonl"), mode="chunked"))

        suite_default = run_suite("sai.visit_minutes", target="baseline", options={"mode": "chunked"})
        assert suite_default.sample_count == 30 and suite_default.passed is True
        with pytest.raises(FileNotFoundError):
            run_suite(
                "sai.visit_minutes",
                target="baseline",
                options={"dataset_path": "data/eval/visit_minutes.jsonl", "mode": "chunked"},
            )

        exp_ok = tmp_path / "exp_fallback.jsonl"
        rows = export_s5_eval_cases_jsonl(output_path=exp_ok)
        assert len(rows) == 30 and exp_ok.is_file()
        with pytest.raises(FileNotFoundError):
            export_s5_eval_cases_jsonl(
                dataset_path=Path("data/eval/visit_minutes.jsonl"),
                output_path=tmp_path / "exp_fail.jsonl",
            )

    # -----------------------------------------------------------------------
    # P2-01: verify_cases_jsonl_file strict alignment with test_f1_14
    # -----------------------------------------------------------------------

    def test_r3_p2_01_verify_cases_jsonl_strict_checks(self, tmp_path: Path) -> None:
        base_row = json.loads(SUITE_CASES_PATH.read_text(encoding="utf-8").splitlines()[0])

        def _write_case(name: str, row_obj: dict[str, Any]) -> Path:
            p = tmp_path / f"{name}.jsonl"
            p.write_text(json.dumps(row_obj, ensure_ascii=False) + "\n", encoding="utf-8")
            return p

        # 1. Missing & wrong context.suite_key -> FAIL
        missing_sk = copy.deepcopy(base_row)
        del missing_sk["context"]["suite_key"]
        ok1, _, _ = verify_dataset.verify_cases_jsonl_file(_write_case("missing_sk", missing_sk), suite_yaml_path=SUITE_YAML_PATH)
        assert ok1 is False

        wrong_sk = copy.deepcopy(base_row)
        wrong_sk["context"]["suite_key"] = "wrong.suite"
        ok2, _, _ = verify_dataset.verify_cases_jsonl_file(_write_case("wrong_sk", wrong_sk), suite_yaml_path=SUITE_YAML_PATH)
        assert ok2 is False

        # 2. expected_points smuggling forbidden money key 'price' or extra unknown key -> FAIL
        money_key_ep = copy.deepcopy(base_row)
        money_key_ep["expected_points"][0]["price"] = 100
        ok3, _, _ = verify_dataset.verify_cases_jsonl_file(_write_case("money_ep", money_key_ep), suite_yaml_path=SUITE_YAML_PATH)
        assert ok3 is False

        extra_key_ep = copy.deepcopy(base_row)
        extra_key_ep["expected_points"][0]["unexpected_extra"] = "bad"
        ok4, _, _ = verify_dataset.verify_cases_jsonl_file(_write_case("extra_ep", extra_key_ep), suite_yaml_path=SUITE_YAML_PATH)
        assert ok4 is False

        # 3. Missing suite.yaml or suite.yaml lacking allowed_tags -> FAIL
        valid_case_path = _write_case("valid_one", base_row)
        ok5, _, _ = verify_dataset.verify_cases_jsonl_file(valid_case_path, suite_yaml_path=tmp_path / "no_suite.yaml")
        assert ok5 is False

        no_tags_yaml = tmp_path / "no_tags_suite.yaml"
        no_tags_yaml.write_text("suite_key: sai.visit_minutes\ntool: biz_ai\n", encoding="utf-8")
        ok6, _, _ = verify_dataset.verify_cases_jsonl_file(valid_case_path, suite_yaml_path=no_tags_yaml)
        assert ok6 is False

        # 4. Whitespace tag or duplicate tags -> FAIL
        space_tag = copy.deepcopy(base_row)
        space_tag["tags"] = list(space_tag["tags"]) + ["bad tag with space"]
        ok7, _, _ = verify_dataset.verify_cases_jsonl_file(_write_case("space_tag", space_tag), suite_yaml_path=SUITE_YAML_PATH)
        assert ok7 is False

        dup_tag = copy.deepcopy(base_row)
        dup_tag["tags"] = [dup_tag["tags"][0], dup_tag["tags"][0]]
        ok8, _, _ = verify_dataset.verify_cases_jsonl_file(_write_case("dup_tag", dup_tag), suite_yaml_path=SUITE_YAML_PATH)
        assert ok8 is False


# ===========================================================================
# 12. Pre-Delivery Micro-Patch Regression Suite (R3-P0-01..04, R3-P2-01..03)
# ===========================================================================


class TestPreDeliveryMicroPatchRegressions:
    # -----------------------------------------------------------------------
    # R3-P0-01 + R3-P2-02: Extended quote modifiers + parsed object depth 64/65
    # -----------------------------------------------------------------------

    @pytest.mark.parametrize(
        "quote_expr",
        [
            "房租一个月要8000",
            "月租含税价8000",
            "租金每平方每月85",
            "月租不能超8000",
            "月租希望控制在8000",
            "租金每个月得8000",
            "预算最多只能到8000",
        ],
    )
    def test_r3_p0_01_micro_patch_unitless_quotes_and_baseline_e2e(self, quote_expr: str) -> None:
        hits = scan_text_for_money(quote_expr, field_path="r3_micro_p0_01")
        assert len(hits) >= 1, f"R3-P0-01 missed quote: {quote_expr!r}"
        assert all(h.error_code == ERROR_MONEY_IN_OUTPUT for h in hits)

        sanitized, intercepted = sanitize_text_for_money(quote_expr, field_path="r3_micro_p0_01")
        assert len(intercepted) >= 1
        assert scan_text_for_money(sanitized, field_path="r3_micro_p0_01_post") == []
        assert re.findall(r"[\d０-９]+", sanitized) == [], f"Residual digits in {sanitized!r}"

        text = f"我们需要20个固定工位，{quote_expr}。"
        inp = ExtractionInput(
            sample_id="VM-991",
            stage_group=StageGroup.FIRST_VISIT,
            visit_type=VisitType.FIRST_VISIT,
            input_format=InputFormat.TRANSCRIPT,
            visit_context=VisitContext(org_ref="[ORG_1]", our_participants=["招商经理"]),
            segments=[TranscriptSegment(seq=1, speaker_role=SpeakerRole.CLIENT_SIDE, speaker_label="S1", text=text)],
            raw_text=f"对方：{text}",
        )
        att = BaselineExtractor().extract(inp, mode="chunked", config=ExtractorConfig())
        assert att.raw_draft_interceptions >= 1
        val = validate_extraction_payload(att.raw_output)
        assert val.passed is True and val.money_guard_passed is True
        assert scan_output_payload(att.raw_output) == []
        assert "20个固定工位" in json.dumps(att.raw_output, ensure_ascii=False)

    def test_r3_p2_02_money_guard_check_parsed_object_depth_64_pass_65_fail(self) -> None:
        # 64-level nested dict passes cleanly
        d64: dict[str, Any] = {"summary": "空间需求清晰无金额"}
        for _ in range(63):
            d64 = {"a": d64}
        assert money_guard_check(d64, task_type="visit_minutes") == []

        # 65-level nested dict raises ValueError
        d65: dict[str, Any] = {"a": d64}
        with pytest.raises(ValueError, match="depth"):
            money_guard_check(d65, task_type="visit_minutes")

        # 65-level nested list raises ValueError
        lst65: list[Any] = ["干净文本"]
        for _ in range(64):
            lst65 = [lst65]
        with pytest.raises(ValueError, match="depth"):
            money_guard_check(lst65, task_type="visit_minutes")

    # -----------------------------------------------------------------------
    # R3-P0-02 + R3-P0-03: Colloquial negation/signed/paid + omitted-leading-digit scales
    # -----------------------------------------------------------------------

    @pytest.mark.parametrize(
        ("attack_name", "target_field", "mutator"),
        [
            ("need_mei_tongyi_prefix", "needs", lambda n: n.__setitem__("description", ("客户没同意：" + n["description"])[:80])),
            ("need_fandui_prefix", "needs", lambda n: n.__setitem__("description", ("客户反对：" + n["description"])[:80])),
            ("need_mei_tongyi_suffix", "needs", lambda n: n.__setitem__("description", (n["description"][:68] + "，客户没同意")[:80])),
            ("need_hetong_qianle_suffix", "needs", lambda n: n.__setitem__("description", (n["description"][:68] + "，合同签了")[:80])),
            ("need_qianyue_wancheng_suffix", "needs", lambda n: n.__setitem__("description", (n["description"][:68] + "，签约完成")[:80])),
            ("need_timeline_rent_paid", "needs", lambda n: n.__setitem__("timeline", "已付租金")),
            ("step_due_hetong_qianle", "next_steps", lambda st: st.__setitem__("suggested_due", "合同签了")),
        ],
    )
    def test_r3_p0_02_colloquial_negation_and_post_signed_paid_attacks_fail_gates(
        self, attack_name: str, target_field: str, mutator: Any
    ) -> None:
        samples = load_dataset(DATASET_PATH)[:5]
        attempts = []
        for s in samples:
            d = s.ground_truth.model_dump(mode="json")
            for item in d[target_field]:
                mutator(item)
            attempts.append(ExtractionAttempt(sample_id=s.sample_id, mode="chunked", raw_output=d))
        m = evaluate_path(samples, attempts, mode="chunked")
        if target_field == "needs":
            assert m.needs_tp == 0, f"R3-P0-02 attack {attack_name} still matched {m.needs_tp} needs"
        else:
            assert m.next_steps_matched == 0, f"R3-P0-02 attack {attack_name} still matched {m.next_steps_matched} steps"
        assert m.hallucination_rate > 0.05
        assert not all(g.passed for g in evaluate_gates(m))

    def test_r3_p0_03_omitted_leading_digit_scale_approximators_and_gigabit_allow(self) -> None:
        samples = load_dataset(DATASET_PATH)
        vm001 = next(s for s in samples if s.sample_id == "VM-001")

        for bad_qty in ("近千平方米", "约千平米", "上千方", "上千个工位", "近千个工位"):
            d = vm001.ground_truth.model_dump(mode="json")
            for n in d["needs"]:
                n["quantity_hint"] = bad_qty
            m = evaluate_path([vm001], [ExtractionAttempt(sample_id="VM-001", mode="chunked", raw_output=d)], mode="chunked")
            assert m.needs_tp == 0, f"R3-P0-03 missed quantity_hint={bad_qty!r}"
            assert m.unsupported_numeric_count >= len(vm001.ground_truth.needs)
            assert m.hallucination_rate > 0.05
            assert not all(g.passed for g in evaluate_gates(m))

        # Positive controls: 千兆宽带 has 0 false positives; 近千平方米 matches 1000平方米
        assert _find_unsupported_numbers("需要双线千兆宽带专线接入", "园区已覆盖企业级办公网络") == set()
        assert _find_unsupported_numbers("需要近千平方米独立整层", "面积大概1000平方米") == set()

    # -----------------------------------------------------------------------
    # R3-P0-04: +86/86/grouped phone & grouped Luhn bank card across all 3 gates
    # -----------------------------------------------------------------------

    def test_r3_p0_04_prefixed_grouped_phone_and_bank_card_pii_blocked_zero_warnings(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        http_calls: list[Any] = []

        def _forbid_http(self: Any, *args: Any, **kwargs: Any) -> None:
            http_calls.append((args, kwargs))
            raise AssertionError("Outbound HTTP request MUST NOT be sent when formatted PII is present!")

        monkeypatch.setattr(extractor_mod._PinnedHTTPConnection, "request", _forbid_http)

        # Dynamically construct all test phones & Luhn cards at runtime (ZERO plaintext PII in source)
        raw_phone = _synth_mobile()
        phone_plus86 = "+" + "86" + raw_phone
        phone_86 = "86" + raw_phone
        phone_86_int = int(phone_86)
        phone_spaced = " ".join([raw_phone[:3], raw_phone[3:7], raw_phone[7:]])
        phone_dashed = "-".join([raw_phone[:3], raw_phone[3:7], raw_phone[7:]])

        raw_card = _synth_bank_card(valid=True)
        card_spaced = " ".join([raw_card[i : i + 4] for i in range(0, 16, 4)])
        card_dashed = "-".join([raw_card[i : i + 4] for i in range(0, 16, 4)])

        # 1. verify_dataset.scan_text_for_pii catches all prefixed & grouped formats
        for label, text, tag in (
            ("plus86", f"联系{phone_plus86}确认", "[PII:mobile_phone]"),
            ("bare86", f"回拨{phone_86}沟通", "[PII:mobile_phone]"),
            ("spaced_phone", f"电话 {phone_spaced} 留档", "[PII:mobile_phone]"),
            ("dashed_phone", f"电话 {phone_dashed} 留档", "[PII:mobile_phone]"),
            ("spaced_card", f"打款卡号 {card_spaced} 核对", "[PII:bank_card]"),
            ("dashed_card", f"打款卡号 {card_dashed} 核对", "[PII:bank_card]"),
        ):
            hits = verify_dataset.scan_text_for_pii(text, f"r3_p0_04:{label}")
            assert any(tag in h for h in hits), f"verify_dataset missed {label}: {hits}"

        # 2. Bypass A: HttpLocalExtractor blocks all formatted strings, 86-int, and int-key dict with 0 Pydantic warnings
        sample = _make_synthetic_sample(sample_id="VM-992", case_key="r3-p0-04-992")
        ext = HttpLocalExtractor("http://127.0.0.1:18080/invoke", timeout=1.0, max_retries=0)
        cfg = ExtractorConfig()

        for bad_val in (phone_plus86, phone_86, phone_spaced, phone_dashed, card_spaced, card_dashed, phone_86_int):
            inp = sample.to_extraction_input()
            inp.visit_context.lead_current_needs = {"nested": {"v": bad_val}}
            with pytest.raises(ValueError, match=r"Refusing to send") as exc_info:
                ext.extract(inp, mode="chunked", config=cfg)
            assert raw_phone not in str(exc_info.value) and raw_card not in str(exc_info.value)

        # Integer key in lead_current_needs blocked BEFORE model_dump(mode="json") -> 0 Pydantic warnings
        inp_int_key = sample.to_extraction_input()
        inp_int_key.visit_context.lead_current_needs = {phone_86_int: "masked"}  # type: ignore[dict-item]
        with warnings.catch_warnings(record=True) as caught_warnings:
            warnings.simplefilter("always")
            with pytest.raises(ValueError, match=r"Refusing to send") as exc_info:
                ext.extract(inp_int_key, mode="chunked", config=cfg)
        assert raw_phone not in str(exc_info.value)
        assert caught_warnings == [], f"Unexpected warnings emitted on integer dict key: {caught_warnings}"

        # 3. Bypass B: invoke_local_eval_endpoint blocks all formatted strings, 86-int, and int-key dict
        for bad_payload in (
            {"contact": phone_plus86},
            {"contact": phone_86},
            {"contact": phone_spaced},
            {"contact": phone_dashed},
            {"card": card_spaced},
            {"card": card_dashed},
            {"contact_int": phone_86_int},
            {phone_86_int: "masked"},  # type: ignore[dict-item]
        ):
            with pytest.raises(ValueError, match=r"Refusing to send"):
                invoke_local_eval_endpoint("http://127.0.0.1:18080", "biz_ai", bad_payload, timeout=1.0, max_retries=0)

        assert http_calls == []

    # -----------------------------------------------------------------------
    # R3-P2-01 + R3-P2-03: Strict cases.jsonl checks & export overwrite guard
    # -----------------------------------------------------------------------

    def test_r3_p2_01_and_p2_03_cases_strict_ep_id_keywords_suite_tags_and_export_overwrite_guard(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        base_row = json.loads(SUITE_CASES_PATH.read_text(encoding="utf-8").splitlines()[0])

        def _write_case(name: str, row_obj: dict[str, Any]) -> Path:
            p = tmp_path / f"{name}.jsonl"
            p.write_text(json.dumps(row_obj, ensure_ascii=False) + "\n", encoding="utf-8")
            return p

        # 1. R3-P2-01: expected_points id lacking 'ep-' prefix -> FAIL
        bad_id_row = copy.deepcopy(base_row)
        bad_id_row["expected_points"][0]["id"] = "point-1"
        ok1, _, _ = verify_dataset.verify_cases_jsonl_file(_write_case("bad_ep_id", bad_id_row), suite_yaml_path=SUITE_YAML_PATH)
        assert ok1 is False

        # 2. R3-P2-01: match="keyword" without non-empty keywords -> FAIL
        kw_no_list = copy.deepcopy(base_row)
        kw_no_list["expected_points"][0]["match"] = "keyword"
        ok2, _, _ = verify_dataset.verify_cases_jsonl_file(_write_case("kw_missing", kw_no_list), suite_yaml_path=SUITE_YAML_PATH)
        assert ok2 is False

        # 3. R3-P2-01: suite.yaml allowed_tags with duplicate or whitespace entry -> FAIL
        valid_case_path = _write_case("valid_case", base_row)
        dup_suite = tmp_path / "dup_tags_suite.yaml"
        dup_suite.write_text(
            "suite_key: sai.visit_minutes\nallowed_tags:\n  - \"first_visit\"\n  - \"first_visit\"\n",
            encoding="utf-8",
        )
        ok3, _, _ = verify_dataset.verify_cases_jsonl_file(valid_case_path, suite_yaml_path=dup_suite)
        assert ok3 is False

        space_suite = tmp_path / "space_tags_suite.yaml"
        space_suite.write_text(
            "suite_key: sai.visit_minutes\nallowed_tags:\n  - \"first_visit\"\n  - \"bad tag\"\n",
            encoding="utf-8",
        )
        ok4, _, _ = verify_dataset.verify_cases_jsonl_file(valid_case_path, suite_yaml_path=space_suite)
        assert ok4 is False

        # 4. R3-P2-03: export_s5_eval_cases_jsonl refuses to overwrite source dataset (both fallback & explicit)
        ds_before = _file_fingerprint(DATASET_PATH)
        ext_cwd = tmp_path / "ext_export_cwd"
        ext_cwd.mkdir()
        monkeypatch.chdir(ext_cwd)
        with pytest.raises(ValueError, match="overwrite"):
            export_s5_eval_cases_jsonl(output_path=DATASET_PATH)
        with pytest.raises(ValueError, match="overwrite"):
            export_s5_eval_cases_jsonl(dataset_path=DATASET_PATH, output_path=DATASET_PATH)
        assert _file_fingerprint(DATASET_PATH) == ds_before





