"""Scientific evaluation benchmarks for Track A and Track B."""

from motion2mechanics.evaluation.track_a_benchmark import (
    PerturbationSpec,
    default_track_a_suite,
    run_track_a_ablation_and_lopo,
    run_track_a_evaluation,
)
from motion2mechanics.evaluation.track_b_benchmark import (
    audit_b3d_header_table,
    run_track_b_evaluation,
    select_p8_representative_trials,
)

__all__ = [
    "PerturbationSpec",
    "audit_b3d_header_table",
    "default_track_a_suite",
    "run_track_a_ablation_and_lopo",
    "run_track_a_evaluation",
    "run_track_b_evaluation",
    "select_p8_representative_trials",
]
