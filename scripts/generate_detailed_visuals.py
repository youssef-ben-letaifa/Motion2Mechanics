"""Regenerate detailed 2D/3D static figures (fig4-fig8) and interactive 3D HTML views."""

from __future__ import annotations

from pathlib import Path

from motion2mechanics.camera.projection import CameraModel
from motion2mechanics.ingest.addb_b3d import AddBSubjectReader
from motion2mechanics.ingest.opencap_session import load_opencap_session
from motion2mechanics.ingest.opensim_formats import read_trc
from motion2mechanics.visualization import (
    build_track_a_3d_figure,
    build_track_b_3d_figure,
    generate_track_a_detailed_figures,
    generate_track_b_detailed_figures,
    save_interactive_3d_html,
)


def main() -> None:
    eval_dir = Path("artifacts/eval")
    figures_dir = Path("artifacts/figures")
    session_dir = Path("data/opencap_test_data/Data/sync_2-cameras")
    b3d_path = Path("addb_dataset_publication/train/No_Arm/vanderZee2022_Formatted_No_Arm/p8/p8.b3d")

    out_paths: list[Path] = []
    out_paths.extend(generate_track_a_detailed_figures(eval_dir, session_dir, figures_dir))
    out_paths.extend(generate_track_b_detailed_figures(eval_dir, b3d_path, figures_dir))

    # Interactive 3D HTML figures
    session = load_opencap_session(session_dir, trial_name="walk")
    cams = {c: CameraModel.from_opencap_dict(c, p) for c, p in session.camera_params.items()}
    trc = read_trc(eval_dir / "track_a_runs" / "baseline" / "walk_reconstructed.trc")
    fig_3d_a = build_track_a_3d_figure(trc, cameras=cams, checkerboard_placement=session.checkerboard_placement)
    out_paths.append(save_interactive_3d_html(fig_3d_a, figures_dir / "track_a_3d_interactive.html"))

    reader = AddBSubjectReader(b3d_path)
    trial_clean = reader.read_trial(trial_index=133, max_frames=360)
    fig_3d_b = build_track_b_3d_figure(trial_clean)
    out_paths.append(save_interactive_3d_html(fig_3d_b, figures_dir / "track_b_3d_interactive.html"))

    for p in out_paths:
        print(f"Generated {p} ({p.stat().st_size} bytes)")


if __name__ == "__main__":
    main()
