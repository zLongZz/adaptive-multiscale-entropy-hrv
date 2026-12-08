"""Public V3.1 entry point using the unchanged, frozen Layer 1–7 core."""
import argparse
import hashlib
import json
from datetime import datetime
from pathlib import Path

from config.formal_code_lock import assert_formal_code_lock
from config.formal_run_profile import FORMAL_RUN_PROFILE
from scripts.formal_run_safety import atomic_write_json, write_batch_state
from scripts.pipeline_runner import PIPELINE_VERSION, create_loader, run_layer07
from scripts.validate_formal_run import validate_formal_run


def main(argv=None):
    parser = argparse.ArgumentParser(description="Extract V3.1 sinus entropy features from ECG CSV/HEA")
    parser.add_argument("--data-root", type=Path, required=True)
    parser.add_argument("--metadata-excel", type=Path, required=True)
    parser.add_argument("--output-root", type=Path, required=True)
    parser.add_argument("--record-id")
    parser.add_argument("--n-processes", type=int, default=1)
    parser.add_argument("--whole-window-evidence-csv", type=Path,
                        help="Optional independent rhythm assessments keyed by recording and window")
    args = parser.parse_args(argv)
    data_root = args.data_root.expanduser().resolve()
    metadata_excel = args.metadata_excel.expanduser().resolve()
    output_root = args.output_root.expanduser().resolve()
    package_root = Path(__file__).resolve().parent
    if not data_root.is_dir():
        parser.error(f"Data directory does not exist: {data_root}")
    if not metadata_excel.is_file():
        parser.error(f"Metadata workbook does not exist: {metadata_excel}")
    if args.n_processes < 1:
        parser.error("--n-processes must be positive")
    if (output_root in (data_root, package_root)
            or data_root in output_root.parents or package_root in output_root.parents):
        parser.error("Output directory must be outside the data and package directories")
    evidence = args.whole_window_evidence_csv
    if evidence is not None and not evidence.is_file():
        parser.error(f"Evidence file does not exist: {evidence}")
    code_lock = assert_formal_code_lock(package_root)
    loader, _ = create_loader(str(data_root), str(metadata_excel))
    available = loader.locator.metadata.index.astype(str)
    if args.record_id and args.record_id not in available:
        parser.error(f"Record ID is absent from metadata: {args.record_id}")
    ids = [args.record_id] if args.record_id else list(available)
    if not ids or len(ids) != len(set(ids)):
        parser.error("Metadata must contain a nonempty, unique set of recording IDs")
    # Keep processing fixed without the original study's registry/count gate.
    processing = dict(FORMAL_RUN_PROFILE.locked_config)
    batch = output_root / f"entropy_v3_1_{datetime.now().strftime('%Y%m%d_%H%M%S_%f')}"
    batch.mkdir(parents=True, exist_ok=False)
    atomic_write_json(batch / "selected_ecg_ids.json", ids)
    atomic_write_json(batch / "run_manifest.json", {
        "public_version": "3.1.0", "pipeline_version": PIPELINE_VERSION,
        "created_at": datetime.now().isoformat(), "formal_code_lock": code_lock,
        "metadata_sha256": hashlib.sha256(metadata_excel.read_bytes()).hexdigest(),
        "selected_records": len(ids), "processing_parameters": processing,
        "whole_window_evidence_sha256": hashlib.sha256(evidence.read_bytes()).hexdigest() if evidence else None,
        "original_cohort_preflight": False,
    })
    write_batch_state(batch, "running")
    try:
        result = run_layer07(loader, ids, str(batch / "stage1_layer07"),
                             batch_description="entropy_v3_1_public",
                             n_processes=args.n_processes, feature_mode="full",
                             whole_window_evidence_csv=str(evidence) if evidence else None,
                             strict_input=True, **processing)
        atomic_write_json(batch / "entropy_extraction_summary.json", result)
        acceptance = validate_formal_run(batch, raise_on_failure=True)
        write_batch_state(batch, "completed", acceptance=acceptance["status"])
    except Exception as exc:
        write_batch_state(batch, "failed", error=f"{type(exc).__name__}: {exc}")
        raise
    print(json.dumps({"output": str(batch), "acceptance": acceptance["status"],
                      "n_success": result.get("n_success"), "n_fail": result.get("n_fail"),
                      "n_windows": result.get("n_windows")}, ensure_ascii=False))
    return batch


if __name__ == "__main__":
    main()
