"""CLI entry point and Markdown/JSON report renderer for S5-SAI-032.

Supports:
    python -m app.modules.sai.eval run --task visit_minutes
    python -m app.modules.sai.eval list-tasks

Exit codes:
    0 -- all hard gates passed
    1 -- hard gate failed (standard profile)
    3 -- hard gate failed (s5_eval profile)
    2 -- execution / configuration / CLI / IO / HTTP transport error
"""

from __future__ import annotations

import argparse
import http.client
import os
import sys
from pathlib import Path
from typing import Sequence

from pydantic import ValidationError

from .extractor import (
    ExternalEndpointForbiddenError,
    ExtractorConfig,
    LocalHttpExecutionError,
)
from .metrics import PathComparisonRow, PathMetrics
from .registry import (
    DEFAULT_DATASET_PATH,
    DEFAULT_REPORT_PATH,
    EvalRunConfig,
    EvalRunResult,
    get_task,
    list_tasks,
    resolve_default_dataset_path,
)


def _fmt_pct(value: float | None) -> str:
    if value is None:
        return "N/A"
    return f"{value * 100:.2f}%"


def _fmt_delta(metric: str, value: float | int | None) -> str:
    if value is None:
        return "N/A"
    if isinstance(value, int) or metric in ("money_interception_count", "final_output_money_leaks"):
        return f"{int(value):+d}"
    return f"{float(value) * 100:+.2f} pp"


def _fmt_cmp_val(metric: str, value: float | int | None) -> str:
    if value is None:
        return "N/A"
    if isinstance(value, int) or metric in ("money_interception_count", "final_output_money_leaks"):
        return str(int(value))
    return _fmt_pct(float(value))


def _render_comparison_table(rows: list[PathComparisonRow]) -> list[str]:
    metric_labels = {
        "schema_pass_rate": "1. Schema 通过率",
        "needs_recall": "2a. needs 总体召回率 (Micro)",
        "needs_precision": "2b. needs 总体精确率 (Micro)",
        "dm_role_accuracy_matched": "3a. 决策人 role 准确率 (Matched)",
        "dm_role_accuracy_overall": "3b. 决策人 role 端到端准确率 (Overall)",
        "next_steps_recall": "4a. next_steps 召回率",
        "owner_side_accuracy": "4b. owner_side 准确率 (Matched)",
        "evidence_seq_validity_rate": "5. evidence_seqs 有效率",
        "hallucination_rate": "6. 臆造率",
        "money_interception_count": "7a. 金额拦截次数 (总计)",
        "final_output_money_leaks": "7b. 终稿金额违规残留数",
    }
    lines = [
        "| 指标 | `chunked` (切块路径) | `unchunked` (不切块路径) | 差值 (`chunked - unchunked`) |",
        "| :--- | :---: | :---: | :---: |",
    ]
    for row in rows:
        label = metric_labels.get(row.metric, row.metric)
        lines.append(
            f"| {label} | {_fmt_cmp_val(row.metric, row.chunked)} | "
            f"{_fmt_cmp_val(row.metric, row.unchunked)} | {_fmt_delta(row.metric, row.delta_chunked_minus_unchunked)} |"
        )
    return lines


def _render_primary_metrics_section(primary: PathMetrics) -> list[str]:
    lines = [
        f"## 2. 全部 7 项核心指标明细（主路径：`{primary.mode}`）",
        "",
        "| # | 核心指标 | 实测值 | 分子 / 分母或细分口径 |",
        "| :-: | :--- | :---: | :--- |",
        (
            f"| 1 | Schema 通过率 | **{_fmt_pct(primary.schema_pass_rate)}** | "
            f"{primary.schema_pass_count} / {primary.sample_count}（结构错误 {primary.structural_schema_failures}，money_guard 失败 {primary.money_guard_failures}，证据越界失败 {primary.evidence_out_of_range_failures}） |"
        ),
        (
            f"| 2 | `needs` 总体精确率 / 召回率 / F1 (Micro) | "
            f"P={_fmt_pct(primary.needs_precision)} / **R={_fmt_pct(primary.needs_recall)}** / F1={_fmt_pct(primary.needs_f1)} | "
            f"TP={primary.needs_tp}，GT={primary.needs_total_gt}，Pred={primary.needs_total_pred}（Macro P={_fmt_pct(primary.needs_macro_precision)} / R={_fmt_pct(primary.needs_macro_recall)}） |"
        ),
        (
            f"| 3 | 决策人 `role` 准确率 | "
            f"Matched **{_fmt_pct(primary.dm_role_accuracy_matched)}** / Overall {_fmt_pct(primary.dm_role_accuracy_overall)} | "
            f"角色正确 {primary.dm_role_correct}，人物匹配 {primary.dm_matched} / GT {primary.dm_total_gt}（P={_fmt_pct(primary.dm_precision)}，R={_fmt_pct(primary.dm_recall)}，态度匹配率={_fmt_pct(primary.dm_attitude_accuracy_matched)}） |"
        ),
        (
            f"| 4 | `next_steps` 召回率 & `owner_side` 准确率 | "
            f"R=**{_fmt_pct(primary.next_steps_recall)}** / `owner_side`=**{_fmt_pct(primary.owner_side_accuracy)}** | "
            f"动作匹配 {primary.next_steps_matched} / GT {primary.next_steps_total_gt}（P={_fmt_pct(primary.next_steps_precision)}），责任方正确 {primary.owner_side_correct}（Overall={_fmt_pct(primary.owner_side_accuracy_overall)}） |"
        ),
        (
            f"| 5 | `evidence_seqs` 有效率 | **{_fmt_pct(primary.evidence_seq_validity_rate)}** | "
            f"{primary.evidence_refs_valid} / {primary.evidence_refs_total}（已匹配项按标注 `gt.evidence_seqs` 比对，未匹配项按分段文本支撑度校验） |"
        ),
        (
            f"| 6 | 臆造率 | **{_fmt_pct(primary.hallucination_rate)}** | "
            f"{primary.hallucinated_items} / {primary.predicted_items_total}（严格双重否定：标准答案无 AND 引用分段不支持；极性矛盾 {primary.contradiction_count}，无支撑数值 {primary.unsupported_numeric_count}） |"
        ),
        (
            f"| 7 | 金额拦截次数（`S5-SAI-008 money_guard`） | **{primary.money_interception_count}** | "
            f"草稿实时拦截 `{primary.raw_draft_interceptions}` + 终稿复检违规残留 `{primary.final_output_money_leaks}`；Allowlist 误报 `{primary.allowlist_false_positives}`；金额诱饵样本数 `{primary.money_bait_samples_tested}` |"
        ),
        (
            f"| - | 诊断：`budget_signal` 准确率 | {_fmt_pct(primary.budget_signal_accuracy)} | "
            f"仅允许枚举 `明确 / 敏感 / 未提及`，禁止输出金额数字 |"
        ),
        "",
        f"## 3. `needs` 按 8 类 `need_type` 精确率与召回率细分表（`{primary.mode}`）",
        "",
        "| `need_type` | Support (GT) | Predicted | TP | FP | FN | Precision | Recall | F1 |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for row in primary.needs_by_type:
        lines.append(
            f"| `{row.need_type}` | {row.support} | {row.predicted} | {row.tp} | {row.fp} | {row.fn} | "
            f"{_fmt_pct(row.precision)} | {_fmt_pct(row.recall)} | {_fmt_pct(row.f1)} |"
        )
    lines.append(
        f"| **Micro Total** | **{primary.needs_total_gt}** | **{primary.needs_total_pred}** | **{primary.needs_tp}** | "
        f"**{primary.needs_total_pred - primary.needs_tp}** | **{primary.needs_total_gt - primary.needs_tp}** | "
        f"**{_fmt_pct(primary.needs_precision)}** | **{_fmt_pct(primary.needs_recall)}** | **{_fmt_pct(primary.needs_f1)}** |"
    )
    return lines


def render_markdown_report(result: EvalRunResult) -> str:
    """Render complete S5-SAI-032 Markdown evaluation report."""
    primary = result.chunked_metrics if result.primary_mode == "chunked" else result.unchunked_metrics
    assert primary is not None

    status_badge = "PASS（全部达标）" if result.passed else "FAIL（存在门槛未达标）"
    lines: list[str] = [
        "# S5-SAI-032 拜访纪要抽取质量离线评测报告",
        "",
        "## 0. 运行元数据",
        "",
        f"- **Run ID**: `{result.run_id}`",
        f"- **执行时间 (UTC)**: `{result.executed_at.strftime('%Y-%m-%dT%H:%M:%SZ')}`",
        f"- **任务 / 套件**: `{result.task}` / `{result.suite_key}`（Prompt 版本：`{result.prompt_version}`）",
        f"- **评测集路径**: `{result.dataset_path}`（总样本 `{result.sample_count}` 份，超过切块阈值 `{result.chunk_chars}` 字样本 `{result.over_threshold_sample_count}` 份）",
        f"- **抽取器 / 路径模式**: `{result.extractor}` / `{result.mode}`（主门禁路径：`{result.primary_mode}`）",
        f"- **切块参数（`S5-SAI-027`）**: `SAI_MINUTES_CHUNK_CHARS={result.chunk_chars}`，`SAI_MINUTES_CHUNK_OVERLAP_SEGMENTS={result.chunk_overlap_segments}`，`SAI_EVAL_UNCHUNKED_MAX_CHARS={result.unchunked_max_chars}`",
        f"- **总门禁结论**: **{status_badge}**（`exit_code={result.exit_code}`，`profile={result.exit_code_profile}`）",
        "",
        "## 1. 硬门槛门禁检查（任一项未达标即返回非零退出码）",
        "",
        "| 门禁指标 | 门槛要求 | 主路径实测值 | 结论 |",
        "| :--- | :---: | :---: | :---: |",
    ]
    for gate in result.gate_checks:
        verdict = "PASS" if gate.passed else "FAIL"
        lines.append(
            f"| `{gate.metric}` | `{gate.operator} {_fmt_pct(gate.threshold)}` | `{_fmt_pct(gate.actual)}` | **{verdict}** |"
        )
    lines.append("")

    lines.extend(_render_primary_metrics_section(primary))
    lines.append("")

    if result.comparison:
        if result.external_predictions_unverified_chunking:
            cov = result.external_prediction_coverage
            modes_str = ", ".join(f"`{m}`" for m in result.external_prediction_modes) or "未指定 `mode`"
            if cov == "complete_dual_path":
                note_line = (
                    "> 说明：本次双路径预测由外部文件（`extractor=file`）为全部被评样本按 `chunked` / `unchunked` 分别提供，"
                    "本地评测器按统一指标与门禁口径打分，未复验外部系统内部切块过程。"
                )
            elif cov == "single_mode_only":
                note_line = (
                    f"> 注意：本次评测输入来自外部静态预测文件（`extractor=file`），且文件中**仅提供了单路径模式 {modes_str} 记录**，"
                    "另一路径预测完全缺失（无法构成完整双路径对照），本地评测器**未验证切块或单窗截断过程**。"
                )
            elif cov == "partial_dual_path":
                note_line = (
                    f"> 注意：本次评测输入来自外部静态预测文件（`extractor=file`），但仅部分样本提供了独立双路径记录（已声明模式：{modes_str}），"
                    "其余样本缺失或回退默认记录，本地评测器**未验证切块或单窗截断过程**；下表不代表全量真实切块收益。"
                )
            else:
                note_line = (
                    "> 注意：本次评测输入来自外部静态预测文件（`extractor=file`），且文件中未提供分路径 `mode`（`chunked`/`unchunked`）记录，"
                    "本地评测器**未验证切块或单窗截断过程**；下表仅反映外部单路径预测文件的复用对比，不代表真实切块收益。"
                )
        elif result.chunk_chars == result.unchunked_max_chars:
            note_line = (
                f"> 说明：两条路径采用统一上下文预算上限（`chunked` 切块阈值 `{result.chunk_chars:,}` 字符、`unchunked` 单窗上限 `{result.unchunked_max_chars:,}` 字符）。"
                f"对 `<= {result.chunk_chars:,}` 字符样本，双路径输入完全一致；"
                f"对 `{result.over_threshold_sample_count}` 份超长转写，`chunked` 按说话人轮次切块并重叠 `{result.chunk_overlap_segments}` 个分段后归并去重，"
                f"`unchunked` 按单窗预算保留前 `{result.unchunked_max_chars:,}` 字符完整分段。"
            )
        else:
            note_line = (
                f"> 说明：两条路径采用自定义非对称预算参数（`chunked` 切块阈值 `{result.chunk_chars:,}` 字符、重叠 `{result.chunk_overlap_segments}` 个分段；"
                f"`unchunked` 单窗截断上限 `{result.unchunked_max_chars:,}` 字符）。"
            )

        lines.extend(
            [
                f"## 4. `chunked` vs `unchunked` 双路径完整指标对比表（全量 {result.sample_count} 份样本）",
                "",
                note_line,
                "",
            ]
        )
        lines.extend(_render_comparison_table(result.comparison))
        lines.append("")

        if result.over_threshold_comparison:
            lines.extend(
                [
                    f"### 4.1 超切块阈值子集对比（`char_count > {result.chunk_chars}`，共 `{result.over_threshold_sample_count}` 份超长转写）",
                    "",
                ]
            )
            lines.extend(_render_comparison_table(result.over_threshold_comparison))
            lines.append("")

    missed_needs_cnt = sum(len(d.missed_needs) for d in primary.sample_diagnostics)
    fp_needs_cnt = sum(len(d.fp_needs) for d in primary.sample_diagnostics)
    dm_mismatch_cnt = sum(len(d.dm_role_mismatches) for d in primary.sample_diagnostics)
    missed_dm_cnt = sum(len(d.missed_dms) for d in primary.sample_diagnostics)
    missed_steps_cnt = sum(len(d.missed_next_steps) for d in primary.sample_diagnostics)
    owner_mismatch_cnt = sum(len(d.owner_side_mismatches) for d in primary.sample_diagnostics)
    unchunked_truncated = (
        sum(d.truncated_segment_count for d in result.unchunked_metrics.sample_diagnostics)
        if result.unchunked_metrics
        else 0
    )

    lines.extend(
        [
            "## 5. 错误与拦截诊断摘要（用于错例复盘）",
            "",
            f"- 主路径（`{primary.mode}`）漏抽需求数：`{missed_needs_cnt}`；误抽/误分类需求数：`{fp_needs_cnt}`",
            f"- 主路径决策人漏抽数：`{missed_dm_cnt}`；决策人 `role` 误判数：`{dm_mismatch_cnt}`",
            f"- 主路径 `next_steps` 漏抽数：`{missed_steps_cnt}`；`owner_side` 误判数：`{owner_mismatch_cnt}`",
            f"- 主路径臆造条目数：`{primary.hallucinated_items}`（极性矛盾 `{primary.contradiction_count}`，无支撑数值 `{primary.unsupported_numeric_count}`）；`money_guard` 草稿拦截数：`{primary.raw_draft_interceptions}`；终稿金额泄漏数：`{primary.final_output_money_leaks}`",
            f"- `unchunked` 路径因超 `{result.unchunked_max_chars:,}` 字符预算截断的分段总数：`{unchunked_truncated}`",
            "",
        ]
    )
    return "\n".join(lines)


def _configure_stdio_utf8() -> None:
    for stream in (sys.stdout, sys.stderr):
        reconfigure = getattr(stream, "reconfigure", None)
        if callable(reconfigure):
            try:
                reconfigure(encoding="utf-8", errors="replace")
            except OSError:
                pass


def build_parser(env_cfg: ExtractorConfig | None = None) -> argparse.ArgumentParser:
    cfg = env_cfg or ExtractorConfig.from_env()
    default_profile = os.getenv("SAI_EVAL_EXIT_CODE_PROFILE", "standard").strip().lower()
    if default_profile not in ("standard", "s5_eval"):
        raise ValueError(
            f"Invalid SAI_EVAL_EXIT_CODE_PROFILE={default_profile!r}; expected 'standard' or 's5_eval'"
        )

    parser = argparse.ArgumentParser(
        prog="python -m app.modules.sai.eval",
        description="S5-SAI-032 visit_minutes offline evaluation harness (S5-EVAL compatible).",
    )
    subparsers = parser.add_subparsers(dest="command", required=True)

    subparsers.add_parser("list-tasks", help="List all registered evaluation tasks.")

    run_parser = subparsers.add_parser("run", help="Execute an offline evaluation task.")
    run_parser.add_argument("--task", required=True, help="Registered task name (e.g. visit_minutes).")
    run_parser.add_argument(
        "--prompt-version",
        default=cfg.prompt_version,
        help="Prompt version identifier recorded in report metadata (default: v1).",
    )
    run_parser.add_argument(
        "--dataset",
        type=Path,
        default=None,
        help=(
            f"Path to evaluation JSONL dataset (default: auto-resolve {DEFAULT_DATASET_PATH}; "
            "explicit paths fail closed if missing)."
        ),
    )
    run_parser.add_argument(
        "--output",
        type=Path,
        default=DEFAULT_REPORT_PATH,
        help=f"Path to Markdown evaluation report (default: {DEFAULT_REPORT_PATH}).",
    )
    run_parser.add_argument(
        "--metrics-json",
        type=Path,
        default=None,
        help="Path to machine-readable JSON metrics (default: metrics.json in the same directory as --output).",
    )
    run_parser.add_argument(
        "--extractor",
        choices=("baseline", "file", "http_local"),
        default=None,
        help="Extractor adapter to run (default: env SAI_EVAL_EXTRACTOR or baseline).",
    )
    run_parser.add_argument(
        "--predictions",
        type=Path,
        default=None,
        help="Path to local prediction JSONL file (automatically switches extractor to file mode).",
    )
    run_parser.add_argument(
        "--mode",
        choices=("both", "chunked", "unchunked"),
        default="both",
        help="Evaluation execution mode (default: both).",
    )
    run_parser.add_argument(
        "--chunk-threshold",
        type=int,
        default=None,
        help=f"Chunking character threshold (default: env SAI_MINUTES_CHUNK_CHARS or {cfg.chunk_chars}).",
    )
    run_parser.add_argument(
        "--chunk-overlap-segments",
        type=int,
        default=cfg.chunk_overlap_segments,
        help=f"Overlapping segments between adjacent chunks (default: {cfg.chunk_overlap_segments}).",
    )
    run_parser.add_argument(
        "--unchunked-max-chars",
        type=int,
        default=None,
        help="Single-window character budget for unchunked path (defaults to --chunk-threshold when unset).",
    )
    run_parser.add_argument(
        "--exit-code-profile",
        choices=("standard", "s5_eval"),
        default=default_profile,
        help="Exit code profile when gates fail: standard=1, s5_eval=3 (default: standard).",
    )
    return parser


def _validate_output_paths(
    output_md: Path,
    metrics_json_path: Path,
    dataset_path: Path | None,
    predictions_path: Path | None,
) -> None:
    """Prevent accidental self-overwrite between Markdown report, metrics JSON, and resolved input files (P1-10 / P1-02)."""
    md_resolved = output_md.resolve()
    json_resolved = metrics_json_path.resolve()
    if md_resolved == json_resolved:
        raise ValueError(
            f"--output ({output_md}) and --metrics-json ({metrics_json_path}) resolve to the same path; "
            "specify distinct file paths."
        )
    effective_dataset = resolve_default_dataset_path() if dataset_path is None else dataset_path
    ds_resolved = effective_dataset.resolve()
    if md_resolved == ds_resolved or json_resolved == ds_resolved:
        raise ValueError("Output report/metrics path must not overwrite the --dataset input file.")
    if predictions_path is not None:
        pred_resolved = predictions_path.resolve()
        if md_resolved == pred_resolved or json_resolved == pred_resolved:
            raise ValueError("Output report/metrics path must not overwrite the --predictions input file.")


def main(argv: Sequence[str] | None = None) -> int:
    _configure_stdio_utf8()

    # Unified execution-error boundary: any env/config/CLI/IO/HTTP failure maps strictly to exit code 2 (P1-10).
    try:
        env_cfg = ExtractorConfig.from_env()
        parser = build_parser(env_cfg)
    except (ValueError, TypeError) as exc:
        print(f"[ERROR] Invalid environment/configuration: {exc}", file=sys.stderr)
        return 2

    try:
        args = parser.parse_args(argv)
    except SystemExit as exc:
        return int(exc.code) if isinstance(exc.code, int) else 2

    if args.command == "list-tasks":
        for name in list_tasks():
            print(name)
        return 0

    try:
        task = get_task(args.task)

        # P1-9: Explicit --extractor baseline is NEVER hijacked by SAI_EVAL_PREDICTIONS_PATH.
        if args.predictions is not None:
            extractor_type = "file"
            predictions_path: Path | None = args.predictions
        elif args.extractor is not None:
            extractor_type = args.extractor
            predictions_path = env_cfg.predictions_path if extractor_type == "file" else None
        else:
            extractor_type = env_cfg.extractor_type
            predictions_path = env_cfg.predictions_path if extractor_type == "file" else None

        # P1-4: --unchunked-max-chars automatically follows --chunk-threshold when not explicitly provided.
        chunk_chars = args.chunk_threshold if args.chunk_threshold is not None else env_cfg.chunk_chars
        if args.unchunked_max_chars is not None:
            unchunked_max_chars = args.unchunked_max_chars
        elif args.chunk_threshold is not None:
            unchunked_max_chars = args.chunk_threshold
        else:
            unchunked_max_chars = env_cfg.unchunked_max_chars

        # P1-02: Determine final dataset path BEFORE overwrite validation & execution.
        # Only omitted --dataset (None) may fall back across CWD/repo/share; explicit paths fail closed if missing.
        effective_dataset_path: Path = (
            resolve_default_dataset_path(task.default_dataset_path)
            if args.dataset is None
            else args.dataset
        )

        output_md: Path = args.output
        metrics_json_path: Path = (
            args.metrics_json if args.metrics_json is not None else (output_md.parent / "metrics.json")
        )
        _validate_output_paths(output_md, metrics_json_path, effective_dataset_path, predictions_path)

        run_config = EvalRunConfig(
            task=task.task_name,
            dataset_path=effective_dataset_path,
            mode=args.mode,
            extractor_type=extractor_type,  # type: ignore[arg-type]
            predictions_path=predictions_path,
            prompt_version=args.prompt_version,
            chunk_chars=chunk_chars,
            chunk_overlap_segments=args.chunk_overlap_segments,
            unchunked_max_chars=unchunked_max_chars,
            exit_code_profile=args.exit_code_profile,
            local_endpoint=env_cfg.local_endpoint,
            local_api_key=env_cfg.local_api_key,
            http_timeout_seconds=env_cfg.http_timeout_seconds,
            http_max_retries=env_cfg.http_max_retries,
        )
        result = task.run(run_config)

        output_md.parent.mkdir(parents=True, exist_ok=True)
        metrics_json_path.parent.mkdir(parents=True, exist_ok=True)
        markdown = render_markdown_report(result)
        output_md.write_text(markdown, encoding="utf-8", newline="\n")
        metrics_json_path.write_text(result.model_dump_json(indent=2) + "\n", encoding="utf-8", newline="\n")
    except (
        FileNotFoundError,
        KeyError,
        ValueError,
        TypeError,
        OSError,
        RecursionError,
        http.client.HTTPException,
        ValidationError,
        ExternalEndpointForbiddenError,
        LocalHttpExecutionError,
    ) as exc:
        print(f"[ERROR] Evaluation execution failed: {exc}", file=sys.stderr)
        return 2

    primary = result.chunked_metrics if result.primary_mode == "chunked" else result.unchunked_metrics
    assert primary is not None
    print(
        f"[S5-SAI-032] task={result.task} samples={result.sample_count} extractor={result.extractor} "
        f"primary={result.primary_mode} passed={result.passed} exit_code={result.exit_code}"
    )
    for gate in result.gate_checks:
        tag = "PASS" if gate.passed else "FAIL"
        print(
            f"  [{tag}] {gate.metric}: {_fmt_pct(gate.actual)} (threshold {gate.operator} {_fmt_pct(gate.threshold)})"
        )
    print(f"  Report : {output_md}")
    print(f"  Metrics: {metrics_json_path}")

    if not result.passed:
        failed_names = ", ".join(g.metric for g in result.gate_checks if not g.passed)
        print(
            f"[GATE FAILED] Thresholds not met ({failed_names}); exiting with code {result.exit_code}.",
            file=sys.stderr,
        )
    return result.exit_code


if __name__ == "__main__":
    raise SystemExit(main())
