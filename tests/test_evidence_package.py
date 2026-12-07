"""Checks that the evidence package is internally consistent."""

import ast
from pathlib import Path

import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
STATUS_VOCAB = ("verified", "exploratory", "inconclusive", "quarantined")


def test_builder_parses():
    ast.parse((ROOT / "final_evidence_builder.py").read_text(), filename="final_evidence_builder.py")


def test_builder_reads_the_data_root_from_the_environment():
    text = (ROOT / "final_evidence_builder.py").read_text()
    assert "SQUAT_ROOT" in text
    assert "/home/" not in text, "the builder must not hardcode an absolute home path"


def test_dataset_counts_match_the_report():
    counts = pd.read_csv(ROOT / "dataset_verified_counts.csv")
    assert list(counts["exercise"]) == ["Squat", "Extension", "Gait"]
    assert counts["windows"].sum() == 4831, "the report states 4,831 prepared windows"
    for column in ("Correct", "Error-1", "Error-2"):
        assert counts[column].sum() > 0
    assert (counts["trials"] > 0).all()


def test_label_mapping_covers_every_class_once_per_exercise():
    mapping = pd.read_csv(ROOT / "official_label_mapping.csv")
    assert mapping["raw_label"].is_unique
    assert len(mapping) == 9
    assert set(mapping["binary_label"]) == {"Correct", "Wrong"}
    per_exercise = mapping.groupby("exercise")["paper_alias"].apply(set)
    for exercise, aliases in per_exercise.items():
        assert aliases == {"Correct", "Error-1", "Error-2"}, exercise


def test_status_table_uses_the_documented_vocabulary():
    status = pd.read_csv(ROOT / "artifact_status.csv")
    for column in ("area", "status", "artifact"):
        assert column in status.columns
    assert status["area"].is_unique
    lowered = status["status"].str.lower()
    assert lowered.str.startswith(STATUS_VOCAB).all(), lowered.tolist()
    # The sensor-reduction sweep must stay quarantined.
    sensor = status[lowered.str.startswith("quarantined")]
    assert any("sensor" in area.lower() for area in sensor["area"])


def test_sensor_reduction_search_makes_no_final_claim():
    search = pd.read_csv(ROOT / "sensor_reduction_search.csv")
    assert not search.empty
    assert (search["best_configuration"].astype(str).str.lower() == "no claim").all()
    allowed = {"not_found", "quarantined", "unavailable", "not_final", "not_final_not_reportable"}
    assert set(search["status"].astype(str).str.lower()) <= allowed
