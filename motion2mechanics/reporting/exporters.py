"""Structured JSON, CSV, and Markdown reporting utilities."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from motion2mechanics.provenance.types import SessionQAReport


def render_qa_markdown(report: SessionQAReport) -> str:
    """Render a human-readable Markdown QA report with explicit provenance."""
    lines = [
        f"# QA report: {report.run_id}",
        "",
        "> Research software output only. Not a certified medical or diagnostic device.",
        "",
        f"- Track: `{report.track.value}`",
        f"- Subject: `{report.subject_id}`",
        f"- Trial: `{report.trial_id}`",
        f"- Overall severity: `{report.overall_severity.value}`",
        f"- Composite risk score: `{report.composite_risk_score:.3f}`",
        "",
        "## Provenance summary",
        "",
    ]
    for signal, prov in report.provenance_summary.items():
        lines.append(f"- `{signal}`: `{prov}`")

    lines.extend(["", "## Stage checks", ""])
    for stage in report.stages:
        lines.append(f"### Stage `{stage.stage}` (`{stage.severity.value}`, risk `{stage.risk_score:.3f}`)")
        for k, v in stage.metrics.items():
            lines.append(f"- `{k}`: `{v:.4f}`")
        if stage.warnings:
            for w in stage.warnings:
                lines.append(f"- Warning: {w}")
        else:
            lines.append("- Warnings: none")
        lines.append("")
    return "\n".join(lines)


def write_run_report_from_dir(run_dir: Path) -> Path:
    """Load qa_report.json and manifest.json from a run directory and emit report.md."""
    qa_json = Path(run_dir) / "qa_report.json"
    if not qa_json.is_file():
        raise FileNotFoundError(f"qa_report.json not found in {run_dir}")
    data: dict[str, Any] = json.loads(qa_json.read_text(encoding="utf-8"))

    lines = [
        f"# Motion2Mechanics run report: {data['run_id']}",
        "",
        f"> {data.get('disclaimer', 'Research software output only.')}",
        "",
        f"- Track: `{data['track']}`",
        f"- Subject: `{data['subject_id']}`",
        f"- Trial: `{data['trial_id']}`",
        f"- Overall severity: `{data['overall_severity']}`",
        f"- Composite risk score: `{data['composite_risk_score']:.3f}`",
        "",
        "## Provenance",
        "",
    ]
    for k, v in data.get("provenance_summary", {}).items():
        lines.append(f"- `{k}`: `{v}`")
    lines.extend(["", "## Stage metrics and warnings", ""])
    for stage in data.get("stages", []):
        lines.append(f"### {stage['stage']} ({stage['severity']}, risk={stage['risk_score']:.3f})")
        for mk, mv in stage.get("metrics", {}).items():
            lines.append(f"- `{mk}`: `{mv:.4f}`")
        for w in stage.get("warnings", []):
            lines.append(f"- Warning: {w}")
        lines.append("")

    out_md = Path(run_dir) / "report.md"
    out_md.write_text("\n".join(lines), encoding="utf-8")
    return out_md
