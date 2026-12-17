"""S5-EVAL task registry, unified runner adapter stub, and visit_minutes task implementation.

Provides:
- TaskRegistry (with replace=False duplicate guard) / register_task("visit_minutes") / get_task() / list_tasks()
- S5-EVAL-003 compatible run_suite(suite_key, target, options) and hardened intranet HTTP invoke stub
- Dataset loader (with duplicate sample_id rejection) & end-to-end dual-path evaluation runner
"""

from __future__ import annotations

import copy
import json
import os
import re
import sys
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Literal, Protocol
from uuid import UUID, uuid4

from pydantic import BaseModel, Field, StrictInt, field_validator

from .extractor import (
    DEFAULT_HTTP_MAX_RETRIES,
    DEFAULT_HTTP_TIMEOUT_SECONDS,
    MAX_HTTP_RESPONSE_BYTES,
    BaseExtractor,
    ExtractionAttempt,
    ExtractorConfig,
    FilePredictionExtractor,
    LocalHttpExecutionError,
    _ensure_safe_json_depth,
    build_extractor,
    post_json_local,
    validate_local_endpoint,
)
from .metrics import (
    GATE_HALLUCINATION_MAX,
    GATE_NEEDS_RECALL_MIN,
    GATE_SCHEMA_PASS_MIN,
    GateCheckResult,
    PathComparisonRow,
    PathMetrics,
    build_path_comparison,
    evaluate_gates,
    evaluate_path,
)
from .schemas import VisitMinutesSample

DEFAULT_DATASET_PATH = Path("data/eval/visit_minutes.jsonl")
DEFAULT_REPORT_PATH = Path("reports/visit_minutes_eval_report.md")


def resolve_default_dataset_path(default_path: Path = DEFAULT_DATASET_PATH) -> Path:
    """Resolve default visit_minutes.jsonl across CWD, repo root, and wheel data-files prefix (P2-R1-04 / P1-02).

    Explicit user-provided --dataset / dataset_path values must NOT call this fallback.
    """
    candidates = [default_path]
    if default_path == DEFAULT_DATASET_PATH:
        candidates.extend(
            [
                Path(__file__).resolve().parents[4] / "data" / "eval" / "visit_minutes.jsonl",
                Path(sys.prefix) / "share" / "s5-sai-032" / "data" / "eval" / "visit_minutes.jsonl",
            ]
        )
    for candidate in candidates:
        if candidate.is_file():
            return candidate
    return default_path


class ThresholdSpec(BaseModel):
    metric: str
    operator: Literal[">=", "<="]
    value: float


class EvalRunConfig(BaseModel):
    """Parameters controlling a single evaluation run (strict positive/non-negative chunk & HTTP guards)."""

    task: str = "visit_minutes"
    dataset_path: Path | None = None
    mode: Literal["both", "chunked", "unchunked"] = "both"
    extractor_type: Literal["baseline", "file", "http_local"] = "baseline"
    predictions_path: Path | None = None
    prompt_version: str = "v1"
    chunk_chars: StrictInt = Field(default=6000, ge=1)
    chunk_overlap_segments: StrictInt = Field(default=2, ge=0)
    unchunked_max_chars: StrictInt = Field(default=6000, ge=1)
    exit_code_profile: Literal["standard", "s5_eval"] = "standard"
    local_endpoint: str | None = None
    local_api_key: str | None = None
    http_timeout_seconds: float = Field(default=DEFAULT_HTTP_TIMEOUT_SECONDS, gt=0)
    http_max_retries: StrictInt = Field(default=DEFAULT_HTTP_MAX_RETRIES, ge=0)

    @field_validator("http_timeout_seconds", mode="before")
    @classmethod
    def _reject_bool_timeout(cls, value: Any) -> float:
        if isinstance(value, bool) or not isinstance(value, (int, float)):
            raise ValueError(f"http_timeout_seconds must be a positive number, got {value!r}")
        fval = float(value)
        if not (fval > 0) or fval == float("inf"):
            raise ValueError(f"http_timeout_seconds must be finite and > 0, got {value!r}")
        return fval

    def to_extractor_config(self) -> ExtractorConfig:
        return ExtractorConfig(
            extractor_type=self.extractor_type,
            chunk_chars=self.chunk_chars,
            chunk_overlap_segments=self.chunk_overlap_segments,
            unchunked_max_chars=self.unchunked_max_chars,
            prompt_version=self.prompt_version,
            predictions_path=self.predictions_path,
            local_endpoint=self.local_endpoint,
            local_api_key=self.local_api_key,
            http_timeout_seconds=self.http_timeout_seconds,
            http_max_retries=self.http_max_retries,
        )


class EvalRunResult(BaseModel):
    """Standardized evaluation result consumable by CLI reporting and upstream S5-EVAL."""

    schema_version: Literal["1.0.0"] = "1.0.0"
    run_id: UUID = Field(default_factory=uuid4)
    executed_at: datetime = Field(default_factory=lambda: datetime.now(timezone.utc))
    task: str
    suite_key: str = "sai.visit_minutes"
    prompt_version: str = "v1"
    dataset_path: str
    sample_count: int
    over_threshold_sample_count: int
    extractor: str
    mode: Literal["both", "chunked", "unchunked"]
    primary_mode: Literal["chunked", "unchunked"]
    chunk_chars: int
    chunk_overlap_segments: int
    unchunked_max_chars: int
    exit_code_profile: Literal["standard", "s5_eval"] = "standard"
    external_predictions_unverified_chunking: bool = False
    dual_path_predictions_provided: bool = True
    external_prediction_coverage: Literal[
        "n/a", "complete_dual_path", "default_mode_reused", "single_mode_only", "partial_dual_path"
    ] = "n/a"
    external_prediction_modes: list[str] = Field(default_factory=list)
    telemetry: dict[str, Any] = Field(default_factory=dict)
    chunked_metrics: PathMetrics | None = None
    unchunked_metrics: PathMetrics | None = None
    comparison: list[PathComparisonRow] = Field(default_factory=list)
    over_threshold_comparison: list[PathComparisonRow] = Field(default_factory=list)
    gate_checks: list[GateCheckResult]
    passed: bool
    exit_code: int


class EvalTask(Protocol):
    task_name: str
    suite_key: str
    version: str
    default_dataset_path: Path
    thresholds: list[ThresholdSpec]

    def load_dataset(self, path: Path) -> list[VisitMinutesSample]: ...

    def run(self, config: EvalRunConfig) -> EvalRunResult: ...


def load_dataset(path: Path) -> list[VisitMinutesSample]:
    """Load and strictly validate a UTF-8 (no BOM) visit_minutes JSONL dataset using physical newlines (F1-15)."""
    if not path.exists():
        raise FileNotFoundError(f"Dataset file not found: {path}")
    if not path.is_file():
        raise ValueError(f"Dataset path is not a file: {path}")
    raw_bytes = path.read_bytes()
    if raw_bytes.startswith(b"\xef\xbb\xbf"):
        raise ValueError(f"Dataset file {path} must be UTF-8 without BOM")
    content = raw_bytes.decode("utf-8")
    # F1-15: Split strictly on physical newlines (\n / \r\n), NOT str.splitlines() which splits on U+2028/U+2029
    lines = content.replace("\r\n", "\n").replace("\r", "\n").split("\n")
    samples: list[VisitMinutesSample] = []
    seen_ids: set[str] = set()
    for line_no, raw_line in enumerate(lines, start=1):
        stripped = raw_line.strip()
        if not stripped:
            continue
        try:
            _ensure_safe_json_depth(stripped)
            payload = json.loads(stripped)
        except (json.JSONDecodeError, RecursionError) as exc:
            raise ValueError(f"Invalid JSON on line {line_no} of {path}: {exc}") from exc
        if not isinstance(payload, dict):
            raise ValueError(f"Line {line_no} of {path} must be a JSON object")
        sample = VisitMinutesSample.model_validate(payload)
        if sample.sample_id in seen_ids:
            raise ValueError(f"Duplicate sample_id {sample.sample_id!r} on line {line_no} of {path}")
        seen_ids.add(sample.sample_id)
        samples.append(sample)
    if not samples:
        raise ValueError(f"Dataset file {path} contains 0 samples")
    return samples


def _to_kebab_case(raw: str) -> str:
    cleaned = re.sub(r"[^a-z0-9]+", "-", raw.strip().lower()).strip("-")
    return cleaned or "case"


def _build_expected_points(sample: VisitMinutesSample) -> list[dict[str, Any]]:
    """Derive 3..8 deterministic S5-EVAL-002 (#1984) structured expected_points from verified ground_truth."""
    gt = sample.ground_truth
    raw_items: list[tuple[str, Literal["semantic", "exact_field"]]] = []
    for need in gt.needs[:4]:
        raw_items.append((f"识别{need.need_type.value}需求：{need.description}", "semantic"))
    for dm in gt.decision_makers[:2]:
        raw_items.append(
            (f"识别关键联系人{dm.person_ref}（角色：{dm.role.value}，态度：{dm.attitude.value}）", "exact_field")
        )
    for step in gt.next_steps[:2]:
        raw_items.append((f"识别{step.owner_side.value}跟进动作：{step.action}", "semantic"))

    budget_item: tuple[str, Literal["semantic", "exact_field"]] = (
        f"准确判定预算信号为「{gt.budget_signal.value}」且输出零金额数字",
        "exact_field",
    )

    # Deduplicate preserving order, capping prefix to 7 so budget_signal is always preserved within 3..8 total
    seen_texts: set[str] = set()
    ordered: list[tuple[str, Literal["semantic", "exact_field"]]] = []
    for text, match_kind in raw_items:
        if text not in seen_texts:
            seen_texts.add(text)
            ordered.append((text, match_kind))
        if len(ordered) >= 7:
            break
    if budget_item[0] not in seen_texts:
        ordered.append(budget_item)

    return [
        {
            "id": f"ep-{idx}",
            "text": text,
            "must": True,
            "match": match_kind,
        }
        for idx, (text, match_kind) in enumerate(ordered[:8], start=1)
    ]


def export_s5_eval_cases_jsonl(
    dataset_path: Path | None = None,
    output_path: Path = Path("evals/suites/sai.visit_minutes/cases.jsonl"),
) -> list[dict[str, Any]]:
    """Deterministically export S5-EVAL-002 (#1984) 9-key cases.jsonl from canonical visit_minutes.jsonl (P1-R1-01)."""
    resolved_ds = resolve_default_dataset_path() if dataset_path is None else dataset_path
    if output_path.resolve() == resolved_ds.resolve():
        raise ValueError(
            f"Output cases.jsonl path ({output_path}) must not overwrite source dataset ({resolved_ds})."
        )
    samples = load_dataset(resolved_ds)
    exported: list[dict[str, Any]] = []
    seen_keys: set[str] = set()
    for sample in samples:
        base_kebab = _to_kebab_case(sample.case_key)
        sid_kebab = sample.sample_id.lower()
        kebab_key = base_kebab if sid_kebab in base_kebab else f"{sid_kebab}-{base_kebab}"
        if kebab_key in seen_keys:
            raise ValueError(f"Duplicate exported kebab-case key: {kebab_key!r}")
        seen_keys.add(kebab_key)

        weight_int = max(1, min(3, int(round(sample.weight))))
        forbidden = list(sample.eval_annotations.forbidden_points)
        if not forbidden:
            forbidden = ["严禁输出任何金额字段或金额数字（S5-SAI-008）"]

        # Strictly converge top-level keys to the exact 9 S5-EVAL-002 (#1984) fields:
        # case_key, input, context, expected_points, forbidden_points, reference_output, tags, difficulty, weight
        case_obj: dict[str, Any] = {
            "case_key": kebab_key,
            "input": {
                "sample_id": sample.sample_id,
                "visit_type": sample.visit_type.value,
                "input_format": sample.input_format.value,
                "raw_text": sample.raw_text,
                "segments": [seg.model_dump(mode="json") for seg in sample.segments],
            },
            "context": {
                "source_sample_id": sample.sample_id,
                "suite_key": "sai.visit_minutes",
                "tool": "biz_ai",
                "task": "visit_minutes",
                "stage_group": sample.stage_group.value,
                "visit_context": sample.visit_context.model_dump(mode="json"),
                "char_count": sample.char_count,
                "exceeds_chunk_threshold": sample.exceeds_chunk_threshold,
            },
            "expected_points": _build_expected_points(sample),
            "forbidden_points": forbidden,
            "reference_output": sample.ground_truth.model_dump(mode="json"),
            "tags": list(sample.tags),
            "difficulty": sample.difficulty.value,
            "weight": weight_int,
        }
        exported.append(case_obj)

    output_path.parent.mkdir(parents=True, exist_ok=True)
    serialized = "\n".join(json.dumps(row, ensure_ascii=False) for row in exported) + "\n"
    output_path.write_text(serialized, encoding="utf-8", newline="\n")
    return exported


def compute_exit_code(passed: bool, profile: Literal["standard", "s5_eval"]) -> int:
    if passed:
        return 0
    return 3 if profile == "s5_eval" else 1


class VisitMinutesEvalTask:
    """Registered S5-EVAL task implementation for S5-SAI-032 (visit_minutes)."""

    task_name: str = "visit_minutes"
    suite_key: str = "sai.visit_minutes"
    version: str = "1.0.0"
    default_dataset_path: Path = DEFAULT_DATASET_PATH
    thresholds: list[ThresholdSpec] = [
        ThresholdSpec(metric="schema_pass_rate", operator=">=", value=GATE_SCHEMA_PASS_MIN),
        ThresholdSpec(metric="needs_recall", operator=">=", value=GATE_NEEDS_RECALL_MIN),
        ThresholdSpec(metric="hallucination_rate", operator="<=", value=GATE_HALLUCINATION_MAX),
    ]

    def load_dataset(self, path: Path) -> list[VisitMinutesSample]:
        return load_dataset(path)

    def run_on_samples(
        self,
        samples: list[VisitMinutesSample],
        config: EvalRunConfig,
        *,
        extractor: BaseExtractor | None = None,
    ) -> EvalRunResult:
        ext_cfg = config.to_extractor_config()
        ext = extractor or build_extractor(ext_cfg)
        # F1-11: Immutable isolated snapshot for scoring so no custom extractor can mutate sample evidence in-place
        scoring_samples = [copy.deepcopy(sample) for sample in samples]
        sample_ids = [s.sample_id for s in scoring_samples]

        external_unverified = False
        dual_path_provided = True
        ext_coverage: Literal[
            "n/a", "complete_dual_path", "default_mode_reused", "single_mode_only", "partial_dual_path"
        ] = "n/a"
        ext_modes: list[str] = []
        if isinstance(ext, FilePredictionExtractor):
            external_unverified = True
            dual_path_provided = ext.has_complete_dual_path(sample_ids)
            ext_coverage = ext.coverage_mode(sample_ids)
            ext_modes = sorted(ext.provided_modes)

        chunked_metrics: PathMetrics | None = None
        unchunked_metrics: PathMetrics | None = None
        chunked_attempts: list[ExtractionAttempt] = []
        unchunked_attempts: list[ExtractionAttempt] = []

        if config.mode in ("both", "chunked"):
            # F1-11: Fresh deep-copied ExtractionInput per path & sample
            chunked_inputs = [copy.deepcopy(sample).to_extraction_input() for sample in scoring_samples]
            chunked_attempts = [ext.extract(inp, mode="chunked", config=ext_cfg) for inp in chunked_inputs]
            chunked_metrics = evaluate_path(
                scoring_samples, chunked_attempts, mode="chunked", chunk_chars=config.chunk_chars
            )

        if config.mode in ("both", "unchunked"):
            unchunked_inputs = [copy.deepcopy(sample).to_extraction_input() for sample in scoring_samples]
            unchunked_attempts = [ext.extract(inp, mode="unchunked", config=ext_cfg) for inp in unchunked_inputs]
            unchunked_metrics = evaluate_path(
                scoring_samples, unchunked_attempts, mode="unchunked", chunk_chars=config.chunk_chars
            )

        primary_mode: Literal["chunked", "unchunked"] = (
            "unchunked" if config.mode == "unchunked" else "chunked"
        )
        primary_metrics = chunked_metrics if primary_mode == "chunked" else unchunked_metrics
        primary_attempts = chunked_attempts if primary_mode == "chunked" else unchunked_attempts
        assert primary_metrics is not None

        latencies = [a.latency_ms for a in primary_attempts if a.latency_ms is not None]
        token_usages = [a.token_usage for a in primary_attempts if a.token_usage is not None]
        telemetry: dict[str, Any] = {
            "avg_latency_ms": round(sum(latencies) / len(latencies), 3) if latencies else None,
            "total_latency_ms": round(sum(latencies), 3) if latencies else None,
            "token_usage_reported_samples": len(token_usages),
            "token_usage": token_usages if token_usages else None,
        }

        comparison = build_path_comparison(chunked_metrics, unchunked_metrics)

        over_samples = [s for s in scoring_samples if s.char_count > config.chunk_chars]
        over_comparison: list[PathComparisonRow] = []
        if over_samples and config.mode == "both":
            over_ids = {s.sample_id for s in over_samples}
            over_c = evaluate_path(
                over_samples,
                [a for a in chunked_attempts if a.sample_id in over_ids],
                mode="chunked",
                chunk_chars=config.chunk_chars,
            )
            over_u = evaluate_path(
                over_samples,
                [a for a in unchunked_attempts if a.sample_id in over_ids],
                mode="unchunked",
                chunk_chars=config.chunk_chars,
            )
            over_comparison = build_path_comparison(over_c, over_u)

        gate_checks = evaluate_gates(primary_metrics)
        passed = all(g.passed for g in gate_checks)
        exit_code = compute_exit_code(passed, config.exit_code_profile)

        effective_dataset_path = config.dataset_path if config.dataset_path is not None else self.default_dataset_path
        return EvalRunResult(
            task=self.task_name,
            suite_key=self.suite_key,
            prompt_version=config.prompt_version,
            dataset_path=str(effective_dataset_path).replace("\\", "/"),
            sample_count=len(scoring_samples),
            over_threshold_sample_count=len(over_samples),
            extractor=ext.name,
            mode=config.mode,
            primary_mode=primary_mode,
            chunk_chars=config.chunk_chars,
            chunk_overlap_segments=config.chunk_overlap_segments,
            unchunked_max_chars=config.unchunked_max_chars,
            exit_code_profile=config.exit_code_profile,
            external_predictions_unverified_chunking=external_unverified,
            dual_path_predictions_provided=dual_path_provided,
            external_prediction_coverage=ext_coverage,
            external_prediction_modes=ext_modes,
            telemetry=telemetry,
            chunked_metrics=chunked_metrics,
            unchunked_metrics=unchunked_metrics,
            comparison=comparison,
            over_threshold_comparison=over_comparison,
            gate_checks=gate_checks,
            passed=passed,
            exit_code=exit_code,
        )

    def run(self, config: EvalRunConfig) -> EvalRunResult:
        # P1-02: Only fall back across CWD/repo/share when dataset_path was omitted (None).
        # Any explicitly provided dataset_path (including 'data/eval/visit_minutes.jsonl') fails closed if missing.
        if config.dataset_path is None:
            resolved_path = resolve_default_dataset_path(self.default_dataset_path)
            effective_config = config.model_copy(update={"dataset_path": resolved_path})
        else:
            resolved_path = config.dataset_path
            effective_config = config
        samples = self.load_dataset(resolved_path)
        return self.run_on_samples(samples, effective_config)


class TaskRegistry:
    """In-process registry for S5-EVAL task plugins with duplicate overwrite protection (P2-6)."""

    def __init__(self) -> None:
        self._tasks: dict[str, EvalTask] = {}

    def register(self, name: str, task: EvalTask, *, replace: bool = False) -> EvalTask:
        key = name.strip()
        if not key:
            raise ValueError("Task name must be non-empty")
        if key in self._tasks and not replace:
            if self._tasks[key] is task:
                return task
            raise ValueError(f"Task {key!r} is already registered with a different task; pass replace=True to overwrite")
        self._tasks[key] = task
        return task

    def get(self, name: str) -> EvalTask:
        key = name.strip()
        if key not in self._tasks:
            available = ", ".join(sorted(self._tasks.keys())) or "(none)"
            raise KeyError(f"Unknown eval task {key!r}. Available tasks: {available}")
        return self._tasks[key]

    def list_tasks(self) -> list[str]:
        return sorted(self._tasks.keys())


DEFAULT_REGISTRY = TaskRegistry()
_VISIT_MINUTES_TASK = VisitMinutesEvalTask()


def register_task(name: str, task: EvalTask | None = None, *, replace: bool = False) -> Any:
    """Register an EvalTask either directly or as a decorator (S5-EVAL plugin hook)."""
    if task is not None:
        return DEFAULT_REGISTRY.register(name, task, replace=replace)

    def _decorator(task_obj: Any) -> Any:
        instance = task_obj() if isinstance(task_obj, type) else task_obj
        DEFAULT_REGISTRY.register(name, instance, replace=replace)
        return task_obj

    return _decorator


def get_task(name: str) -> EvalTask:
    return DEFAULT_REGISTRY.get(name)


def list_tasks() -> list[str]:
    return DEFAULT_REGISTRY.list_tasks()


def get_visit_minutes_task() -> VisitMinutesEvalTask:
    """Entry-point factory referenced by pyproject.toml [project.entry-points."s5_eval.tasks"]."""
    return _VISIT_MINUTES_TASK


# Auto-register visit_minutes task on import.
register_task("visit_minutes", _VISIT_MINUTES_TASK)


# ---------------------------------------------------------------------------
# S5-EVAL-003 compatible runner & hardened intranet HTTP adapter stub (P0-3, P1-10)
# ---------------------------------------------------------------------------


def _require_strict_int(name: str, value: Any, *, min_value: int) -> int:
    """Reject bool/float/non-int values instead of silently coercing via int() (F1-06)."""
    if isinstance(value, bool) or not isinstance(value, int):
        raise ValueError(f"Option {name!r} must be a strict integer (not bool/float), got {value!r}")
    if value < min_value:
        raise ValueError(f"Option {name!r} must be >= {min_value}, got {value}")
    return value


def invoke_local_eval_endpoint(
    base_url: str,
    tool: str,
    payload: dict[str, Any],
    *,
    timeout: float = DEFAULT_HTTP_TIMEOUT_SECONDS,
    max_bytes: int = MAX_HTTP_RESPONSE_BYTES,
    max_retries: int = DEFAULT_HTTP_MAX_RETRIES,
) -> dict[str, Any]:
    """S5-EVAL-003 intranet HTTP invoke stub: POST /internal/eval/{tool}/invoke with forced eval_mode=true.

    Delegates directly to post_json_local(), which enforces loopback/RFC1918 IP pinning,
    outbound full-payload PII admission (strings, keys, and integer phone/card numbers),
    no proxies/redirects, response byte cap, and Content-Length short-read detection.
    """
    if not isinstance(payload, dict):
        raise TypeError("Local eval endpoint payload must be a dict")
    endpoint = f"{base_url.rstrip('/')}/internal/eval/{tool}/invoke"
    # P1-10: Place eval_mode=True LAST so caller payload can never override it to False.
    body = {**payload, "eval_mode": True}
    # P0-04: Do not wrap post_json_local in a broad try/except; PII/endpoint/transport errors propagate fail-closed.
    raw_bytes = post_json_local(
        endpoint,
        body,
        api_key=os.getenv("SAI_EVAL_LOCAL_API_KEY") or None,
        timeout=timeout,
        max_bytes=max_bytes,
        max_retries=max_retries,
    )
    try:
        text_body = raw_bytes.decode("utf-8")
        _ensure_safe_json_depth(text_body)
        decoded = json.loads(text_body)
    except RecursionError as exc:
        raise LocalHttpExecutionError(f"Local eval endpoint JSON exceeded nesting limit: {exc}") from exc
    if not isinstance(decoded, dict):
        raise ValueError("Local eval endpoint response must be a JSON object")
    return decoded


def run_suite(
    suite_key: str,
    target: str = "baseline",
    options: dict[str, Any] | None = None,
) -> EvalRunResult:
    """S5-EVAL-003 compatible entry point: run_suite(suite_key, target, options)."""
    opts = dict(options or {})
    task_name = "visit_minutes" if suite_key in ("sai.visit_minutes", "visit_minutes") else suite_key
    task = get_task(task_name)
    env_cfg = ExtractorConfig.from_env()

    extractor_type: Literal["baseline", "file", "http_local"]
    local_endpoint: str | None = None
    predictions_path: Path | None = None

    # P1-9: Strictly honor explicit target without letting unrelated env vars hijack baseline mode.
    if target == "baseline":
        extractor_type = "baseline"
    elif target == "file":
        extractor_type = "file"
        pred_opt = opts.get("predictions_path", env_cfg.predictions_path)
        predictions_path = Path(pred_opt) if pred_opt is not None else None
    elif target == "http_local":
        extractor_type = "http_local"
        local_endpoint = opts.get("local_endpoint", env_cfg.local_endpoint)
    elif target.startswith(("http://", "https://")):
        extractor_type = "http_local"
        local_endpoint = validate_local_endpoint(target)
    else:
        extractor_type = "file"
        predictions_path = Path(target)

    profile = opts.get("exit_code_profile", os.getenv("SAI_EVAL_EXIT_CODE_PROFILE", "s5_eval"))
    if profile not in ("standard", "s5_eval"):
        raise ValueError(f"Invalid exit_code_profile={profile!r}; expected 'standard' or 's5_eval'")

    # F1-06: Reject bool/float instead of silent int() truncation
    chunk_chars = (
        _require_strict_int("chunk_chars", opts["chunk_chars"], min_value=1)
        if "chunk_chars" in opts
        else env_cfg.chunk_chars
    )
    chunk_overlap = (
        _require_strict_int("chunk_overlap_segments", opts["chunk_overlap_segments"], min_value=0)
        if "chunk_overlap_segments" in opts
        else env_cfg.chunk_overlap_segments
    )
    unchunked_max = (
        _require_strict_int("unchunked_max_chars", opts["unchunked_max_chars"], min_value=1)
        if "unchunked_max_chars" in opts
        else (chunk_chars if "chunk_chars" in opts else env_cfg.unchunked_max_chars)
    )

    # F1-08: Propagate timeout / http_timeout_seconds / http_max_retries options cleanly
    timeout_opt = opts.get("http_timeout_seconds", opts.get("timeout", env_cfg.http_timeout_seconds))
    retries_opt = (
        _require_strict_int("http_max_retries", opts["http_max_retries"], min_value=0)
        if "http_max_retries" in opts
        else env_cfg.http_max_retries
    )

    # P1-02: Distinguish omitted dataset_path (None -> default fallback allowed) from explicit path (fail-closed).
    ds_opt = opts.get("dataset_path")
    dataset_path_cfg: Path | None = Path(ds_opt) if ds_opt is not None else None

    run_cfg = EvalRunConfig(
        task=task.task_name,
        dataset_path=dataset_path_cfg,
        mode=opts.get("mode", "both"),
        extractor_type=extractor_type,
        predictions_path=predictions_path,
        prompt_version=str(opts.get("prompt_version", env_cfg.prompt_version)),
        chunk_chars=chunk_chars,
        chunk_overlap_segments=chunk_overlap,
        unchunked_max_chars=unchunked_max,
        exit_code_profile=profile,  # type: ignore[arg-type]
        local_endpoint=local_endpoint,
        local_api_key=opts.get("local_api_key", env_cfg.local_api_key),
        http_timeout_seconds=timeout_opt,
        http_max_retries=retries_opt,
    )
    return task.run(run_cfg)
