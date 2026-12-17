"""Data ingestion and format parsers."""

from motion2mechanics.ingest.addb_b3d import (
    AddBSubjectReader,
    AddBTrialData,
    SubjectMetadata,
    TrialSummary,
    export_addb_trial_opensim,
)
from motion2mechanics.ingest.opencap_session import (
    OpenCapSession,
    load_opencap_session,
    load_reference_outputs,
)
from motion2mechanics.ingest.opensim_formats import (
    MotionTable,
    TRCData,
    coordinate_angles_to_degrees,
    coordinate_angles_to_radians,
    read_mot_or_sto,
    read_trc,
    write_mot,
    write_trc,
)

__all__ = [
    "AddBSubjectReader",
    "AddBTrialData",
    "MotionTable",
    "OpenCapSession",
    "SubjectMetadata",
    "TRCData",
    "TrialSummary",
    "coordinate_angles_to_degrees",
    "coordinate_angles_to_radians",
    "export_addb_trial_opensim",
    "load_opencap_session",
    "load_reference_outputs",
    "read_mot_or_sto",
    "read_trc",
    "write_mot",
    "write_trc",
]
