"""CLI smoke tests for motion2mechanics."""

import json
from pathlib import Path

from motion2mechanics import cli


def test_cli_doctor(capsys) -> None:
    rc = cli.main(["doctor"])
    assert rc == 0
    payload = json.loads(capsys.readouterr().out)
    assert payload["conda_present"] is False
    assert "4.6" in payload["opensim_python"]


def test_cli_report_from_run_dir(tmp_path: Path, capsys) -> None:
    run_dir = tmp_path / "demo_run"
    run_dir.mkdir()
    (run_dir / "qa_report.json").write_text(
        json.dumps(
            {
                "run_id": "demo_run",
                "track": "track_a_video_to_kinematics",
                "subject_id": "s1",
                "trial_id": "walk",
                "overall_severity": "pass",
                "composite_risk_score": 0.05,
                "provenance_summary": {"joint_angles": "opensim_ik"},
                "stages": [],
            }
        ),
        encoding="utf-8",
    )
    rc = cli.main(["report", "--run-id", "demo_run", "--runs-dir", str(tmp_path)])
    assert rc == 0
    assert (run_dir / "report.md").is_file()
