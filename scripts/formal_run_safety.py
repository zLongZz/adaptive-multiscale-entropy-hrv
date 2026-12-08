                                                                             

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import shutil
from typing import Any, Iterable

import numpy as np

from config.formal_run_profile import FORMAL_RUN_PROFILE, FormalRunProfile
from modules.layer1_data_loader.hea_parser import parse_hea_info


RESUME_SIGNATURE_FIELDS = (
    "pipeline_version",
    "eligibility_policy_id",
    "formal_profile_id",
    "formal_code_lock_id",
    "formal_code_lock_manifest_sha256",
    "code_sha256",
    "metadata_sha256",
    "data_root",
    "n_selected",
    "selected_ids_sha256",
)


def create_fresh_output_directory(path, *, resume=False):
    """Reserve a new attempt atomically; old results must never be appended."""
    if resume:
        raise ValueError("Resume is disabled in this formal build; rerun the batch in a new directory")
    destination = Path(path)
    destination.mkdir(parents=True, exist_ok=False)
    return destination


def sha256_bytes(payload: bytes) -> str:
    return hashlib.sha256(payload).hexdigest()


def selected_ids_bytes(ids: Iterable[Any]) -> bytes:
    values = [str(ecg_id) for ecg_id in ids]
    return json.dumps(values, indent=2, ensure_ascii=False).encode("utf-8")


def selected_ids_sha256(ids: Iterable[Any]) -> str:
    return sha256_bytes(selected_ids_bytes(ids))


def atomic_write_json(path: Path, payload: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp_path = path.with_name(path.name + ".tmp")
    with temp_path.open("w", encoding="utf-8") as handle:
        json.dump(payload, handle, indent=2, ensure_ascii=False, default=str)
        handle.flush()
        os.fsync(handle.fileno())
    os.replace(temp_path, path)


def write_batch_state(batch_dir: Path, status: str, **details: Any) -> dict:
    state_path = batch_dir / "batch_state.json"
    previous = {}
    if state_path.is_file():
        try:
            previous = json.loads(state_path.read_text(encoding="utf-8"))
        except (json.JSONDecodeError, OSError, TypeError):
            previous = {}
    history = list(previous.get("history", []))
    if previous.get("status"):
        history.append({key: value for key, value in previous.items() if key != "history"})
    state = {"status": status, **details, "history": history}
    atomic_write_json(state_path, state)
    return state


def assert_resume_compatible(previous: dict, current: dict) -> None:
    pass                                                                 
    mismatches = {}
    for field in RESUME_SIGNATURE_FIELDS:
        if previous.get(field) != current.get(field):
            mismatches[field] = {
                "previous": previous.get(field),
                "current": current.get(field),
            }

    previous_config = previous.get("config", {})
    current_config = current.get("config", {})
    for field in FORMAL_RUN_PROFILE.locked_config:
        if _json_normalize(previous_config.get(field)) != _json_normalize(
            current_config.get(field)
        ):
            mismatches[f"config.{field}"] = {
                "previous": previous_config.get(field),
                "current": current_config.get(field),
            }
    for field in ("formal_mode", "strict_input"):
        if _json_normalize(previous_config.get(field)) != _json_normalize(
            current_config.get(field)
        ):
            mismatches[f"config.{field}"] = {
                "previous": previous_config.get(field),
                "current": current_config.get(field),
            }

    if mismatches:
        details = "; ".join(
            f"{field}: previous={values['previous']!r}, current={values['current']!r}"
            for field, values in mismatches.items()
        )
        raise RuntimeError(f"Resume manifest mismatch: {details}")


def run_preflight(
    *,
    loader,
    data_root: str,
    metadata_sha256: str | None,
    output_path: Path,
    lead_name: str,
    profile: FormalRunProfile | None = None,
) -> dict:
    pass                                                                 
    metadata = loader.locator.metadata
    profile = profile or FORMAL_RUN_PROFILE
    root = Path(data_root).resolve()
    ids = [str(value) for value in metadata.index]

    nyha_column = getattr(loader.locator, "_nyha_col", None)
    patient_column = getattr(loader.locator, "_patient_uid_col", None)
    nyha_counts = (
        {str(key): int(value) for key, value in metadata[nyha_column].value_counts().items()}
        if nyha_column in metadata.columns
        else {}
    )
    center_counts = (
        {str(key): int(value) for key, value in metadata["center_name"].value_counts().items()}
        if "center_name" in metadata.columns
        else {}
    )
    patient_count = (
        int(metadata[patient_column].nunique(dropna=True))
        if patient_column in metadata.columns
        else None
    )

    counters = {
        "csv_present": 0,
        "csv_nonempty": 0,
        "hea_present": 0,
        "hea_nonempty": 0,
        "hea_datetime_valid": 0,
        "hea_sampling_rate_valid": 0,
        "hea_duration_valid": 0,
        "hea_lead_present": 0,
        "duration_below_18h": 0,
        "duration_below_20h": 0,
        "duration_above_24h": 0,
    }
    invalid_examples: dict[str, list[str]] = {
        "csv_missing_or_empty": [],
        "hea_missing_or_empty": [],
        "hea_datetime_invalid": [],
        "hea_sampling_rate_invalid": [],
        "hea_duration_invalid": [],
        "primary_lead_missing": [],
    }

    for ecg_id in ids:
        csv_path = root / f"{ecg_id}.csv"
        hea_path = root / f"{ecg_id}.hea"
        if csv_path.is_file():
            counters["csv_present"] += 1
            if csv_path.stat().st_size > 0:
                counters["csv_nonempty"] += 1
            else:
                _add_example(invalid_examples["csv_missing_or_empty"], ecg_id)
        else:
            _add_example(invalid_examples["csv_missing_or_empty"], ecg_id)

        if not hea_path.is_file():
            _add_example(invalid_examples["hea_missing_or_empty"], ecg_id)
            continue
        counters["hea_present"] += 1
        if hea_path.stat().st_size <= 0:
            _add_example(invalid_examples["hea_missing_or_empty"], ecg_id)
            continue
        counters["hea_nonempty"] += 1
        info = parse_hea_info(str(hea_path))
        if info.get("datetime") is not None:
            counters["hea_datetime_valid"] += 1
        else:
            _add_example(invalid_examples["hea_datetime_invalid"], ecg_id)
        sampling_rate = info.get("sampling_rate")
        if sampling_rate is not None and np.isfinite(sampling_rate) and sampling_rate > 0:
            counters["hea_sampling_rate_valid"] += 1
        else:
            _add_example(invalid_examples["hea_sampling_rate_invalid"], ecg_id)
        duration = info.get("duration_seconds")
        if duration is not None and np.isfinite(duration) and duration > 0:
            counters["hea_duration_valid"] += 1
            counters["duration_below_18h"] += int(duration < 18 * 3600)
            counters["duration_below_20h"] += int(duration < 20 * 3600)
            counters["duration_above_24h"] += int(duration > 24 * 3600)
        else:
            _add_example(invalid_examples["hea_duration_invalid"], ecg_id)
        if lead_name in info.get("lead_names", []):
            counters["hea_lead_present"] += 1
        else:
            _add_example(invalid_examples["primary_lead_missing"], ecg_id)

    disk_path = _nearest_existing_path(output_path)
    disk_usage = shutil.disk_usage(disk_path)
    free_disk_gib = disk_usage.free / (1024 ** 3)
    n_records = len(ids)
    checks = {
        "metadata_sha256_locked": metadata_sha256 == profile.expected_metadata_sha256,
        "record_count_locked": n_records == profile.expected_record_count,
        "record_ids_unique": len(set(ids)) == n_records,
        "patient_count_locked": patient_count == profile.expected_patient_count,
        "nyha_distribution_locked": nyha_counts == profile.expected_nyha_counts,
        "center_distribution_locked": center_counts == profile.expected_center_counts,
        "csv_complete_nonempty": counters["csv_nonempty"] == n_records,
        "hea_complete_nonempty": counters["hea_nonempty"] == n_records,
        "hea_datetime_complete": counters["hea_datetime_valid"] == n_records,
        "hea_sampling_rate_complete": counters["hea_sampling_rate_valid"] == n_records,
        "hea_duration_complete": counters["hea_duration_valid"] == n_records,
        "primary_lead_complete": counters["hea_lead_present"] == n_records,
        "free_disk_sufficient": free_disk_gib >= profile.minimum_free_disk_gib,
    }
    report = {
        "status": "pass" if all(checks.values()) else "fail",
        "formal_profile_id": profile.profile_id,
        "checks": checks,
        "metadata": {
            "sha256": metadata_sha256,
            "record_count": n_records,
            "patient_count": patient_count,
            "nyha_counts": nyha_counts,
            "center_counts": center_counts,
        },
        "raw_input": {
            "data_root": str(root),
            **counters,
            "invalid_examples": invalid_examples,
        },
        "storage": {
            "checked_path": str(disk_path),
            "free_disk_gib": free_disk_gib,
            "minimum_free_disk_gib": profile.minimum_free_disk_gib,
        },
        "notes": [
            "Duration counts are descriptive only; they do not alter the locked 20h primary or 18h sensitivity definitions.",
            f"Preflight checks all {profile.expected_record_count} registry records even when a validation ID subset is selected for execution.",
        ],
    }
    atomic_write_json(output_path, report)
    return report


def _nearest_existing_path(path: Path) -> Path:
    candidate = path.resolve()
    while not candidate.exists() and candidate != candidate.parent:
        candidate = candidate.parent
    return candidate


def _add_example(values: list[str], ecg_id: str, limit: int = 20) -> None:
    if len(values) < limit:
        values.append(ecg_id)


def _json_normalize(value: Any) -> Any:
    if isinstance(value, tuple):
        return [_json_normalize(item) for item in value]
    if isinstance(value, list):
        return [_json_normalize(item) for item in value]
    if isinstance(value, dict):
        return {key: _json_normalize(item) for key, item in value.items()}
    return value
