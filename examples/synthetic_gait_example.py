"""Redistributable synthetic gait example running OpenSim 4.6 IK and QC without external datasets."""

from __future__ import annotations

import pathlib
import tempfile

import numpy as np

from motion2mechanics.ingest.opensim_formats import write_trc
from motion2mechanics.opensim.api_adapter import inspect_model, run_inverse_kinematics
from motion2mechanics.provenance import ProvenanceTag, WorkflowTrack
from motion2mechanics.quality import aggregate_qa_report, assess_kinematics_stage
from motion2mechanics.reporting import render_qa_markdown


def run_synthetic_example() -> None:
    osim_model = pathlib.Path(r"C:\OpenSim 4.6\sdk\Python\opensim\tests\gait10dof18musc_subject01.osim")
    if not osim_model.is_file():
        raise FileNotFoundError(f"Expected OpenSim bundled test model at {osim_model}")

    summary = inspect_model(osim_model)
    print(f"Loaded bundled OpenSim model {summary.name} ({summary.num_bodies} bodies, {summary.num_markers} markers)")

    n_frames = 60
    dt = 1.0 / 60.0
    time_s = np.arange(n_frames, dtype=np.float64) * dt
    import opensim as osim

    model = osim.Model(str(osim_model))
    state = model.initSystem()
    markers = tuple(model.getMarkerSet().get(i).getName() for i in range(min(10, model.getMarkerSet().getSize())))
    base_pts = np.array(
        [
            [
                model.getMarkerSet().get(m).getLocationInGround(state).get(0),
                model.getMarkerSet().get(m).getLocationInGround(state).get(1),
                model.getMarkerSet().get(m).getLocationInGround(state).get(2),
            ]
            for m in markers
        ],
        dtype=np.float64,
    )
    rng = np.random.default_rng(7)
    traj = np.broadcast_to(base_pts[None, :, :], (n_frames, len(markers), 3)).copy()
    traj[:, :, 0] += 0.25 * time_s[:, None]
    traj += rng.normal(0.0, 0.002, size=traj.shape)

    with tempfile.TemporaryDirectory(prefix="m2m_synth_", ignore_cleanup_errors=True) as tmp:
        tmp_dir = pathlib.Path(tmp)
        trc_path = write_trc(tmp_dir / "synthetic.trc", time_s, traj, markers, 60.0)
        ik_res = run_inverse_kinematics(osim_model, trc_path, tmp_dir / "synthetic_ik.mot")
        synth_segments = (("R.ASIS", "R.Thigh.Upper"), ("L.ASIS", "L.Thigh.Upper"))
        kin_qc = assess_kinematics_stage(
            traj, markers, ik_res.motion_table, ik_res.marker_error_rms_m, segments=synth_segments
        )
        qa = aggregate_qa_report(
            run_id="synthetic_example",
            track=WorkflowTrack.VIDEO_TO_KINEMATICS,
            subject_id="synthetic",
            trial_id="gait_demo",
            stages=[kin_qc],
            provenance_summary={"synthetic_markers": ProvenanceTag.SIMULATED_MODEL_DERIVED.value},
        )
        print(render_qa_markdown(qa))


if __name__ == "__main__":
    run_synthetic_example()
