# Adaptive Multiscale Entropy for Heart Rate Variability — V3.0

This package extracts RR intervals from long-term ECG recordings, identifies candidate sinus windows, and calculates multiscale entropy and DFA features. V3.0 retains suitable sinus segments within recordings that also contain AF-like windows, so mixed-rhythm recordings can still contribute to research.

The 62 production files, including two window-review models, are byte-identical to the accepted **2026-12-05 V3.0 build**. Their hashes and parameters are in `FORMAL_CODE_LOCK.json`; the production source-tree SHA-256 is `aca3ea81139099a260b55a8d638414d3089929549155780a81bec274df8c1692`. `SOURCE_MANIFEST.json` records public-package provenance. See [CHANGELOG.md](CHANGELOG.md) for changes and validation scope.

## Processing

1. Read the first at most 24 hours of lead II, detect R peaks, and form 900-second windows at 450-second intervals.
2. Apply frozen RR rhythm and quality rules. Previously uncertain windows also receive auxiliary minute-level and whole-window review using the supplied trained models. Original and reviewed labels are stored separately.
3. Admit original sinus windows to the primary entropy track after RR quality and native-peak coverage checks. Any head, tail, or internal interval **greater than or equal to 30 seconds without a detected R peak** excludes the window from this track. It does not relabel the rhythm or exclude the patient's other windows.
4. Calculate RCMSE at RR scales 1–20 and DFA. At each scale, the tolerance is recalculated from the coarse-grained RR series. The entropy formula and parameters are unchanged from V2.0.
5. Aggregate eligible sinus segments. Record-level primary analysis requires record duration ≥20 hours, ≥20 eligible sinus windows, and window centres spanning ≥12 distinct clock hours. AF-like windows remain in a separate exploratory track.

The entropy calculation and primary rhythm rules are deterministic. Auxiliary window review uses trained models; this is **not an entirely rule-only pipeline**. A previously uncertain window reclassified as sinus by those models does not automatically enter the primary sinus entropy track. Group labels and study outcomes do not enter window review inference or entropy calculation.

## Inputs

- A numeric 12-lead `<record_id>.csv` and matching `<record_id>.hea` for each recording. CSV column order must be `I, II, III, aVR, aVL, aVF, V1, V2, V3, V4, V5, V6`.
- The HEA header supplies sampling rate, recording start time, lead information and sample count. The accepted study build was checked on 200 Hz input.
- An XLSX workbook with unique `record_id` (`Record ID` or `记录ID` also accepted) and `NYHA_std` (`nyha_std` also accepted). Supported group labels are `NYHA_0`, `NYHA_I`, `NYHA_II`, `NYHA_III`, `NYHA_IV`; these annotate outputs.

Data are supplied by the user. No original ECG, patient-level clinical data or research output tables are distributed here.

## Installation and use

```bash
conda env create -f environment.yml
conda activate entropy_v3_public
python -B run_entropy.py \
  --data-root /path/to/ecg_csv_hea \
  --metadata-excel /path/to/metadata.xlsx \
  --output-root /path/to/output \
  --n-processes 1
```

Add `--record-id RECORD_ID` for one recording. Outputs must be outside the input and package directories. The launcher creates a new batch directory, verifies the frozen code, runs the core, and validates outputs. Failed attempts are marked explicitly. Restart an interrupted batch in a new directory; old continuation/resume is disabled.

The public launcher uses frozen processing parameters without requiring the original registry hash or cohort size. The original `config/formal_run_profile.py` and formal entry point are retained unchanged for provenance; their original-cohort preflight is intended only for that study. Use `run_entropy.py` for other compatible datasets. Other lead arrangements, operating systems or dependency versions have not been established as equivalent by this release.

For an already quality-controlled RR sequence in seconds:

```python
from modules.layer6_features.rcmse_numba import compute_rcmse_fast
features = compute_rcmse_fast(rr_seconds)
```

This direct function does not apply ECG extraction, rhythm checks or the native-peak coverage gate.

## Outputs and interpretation

Each batch contains a manifest, completion state and `formal_run_acceptance.json`. Results under `stage1_layer07/` include:

| File or field | Meaning |
|---|---|
| `windows/window_audit.csv` | All nominal windows, original/reviewed rhythm, coverage, exclusions and sinus eligibility |
| `windows/window_features.csv` | Successful entropy windows in explicitly named sinus or AF-like exploratory tracks |
| `subjects/subject_features.csv` | Recording-level summaries; select the required track and eligibility flag |
| `subjects/record_eligibility.csv` | Track-specific record admission decisions |
| `logs/record_processing_status.csv` | Processing outcomes and exceptions |
| `peak_coverage_pass` | Native-peak temporal coverage passed; not a clinical rhythm label |
| `sinus_entropy_usable` / `sinus_run_id` | Eligible primary sinus windows and uninterrupted runs |

Scales count RR intervals, not seconds. Windows overlap by 50%; do not multiply their count by 15 minutes to estimate unique usable time. AF-like exploratory outputs must not be pooled into primary sinus entropy analysis. Insufficient or invalid windows remain excluded or have missing features.

Local acceptance covered existing-cache regression, targeted original-waveform replay and output integrity. **The new full-cohort formal calculation had not started when this version was published.** This is a research workflow, not a clinical diagnosis system or a new clinical-accuracy validation.

## Verification and history

```bash
python -B -m unittest discover -s tests
```

Use frozen dependencies and retain the Git commit and input manifest. V2.0 remains available at [its original commit](https://github.com/zLongZz/adaptive-multiscale-entropy-hrv/tree/25cac0653385593df62f5953c38e752239ff1d04). Historical study results remain tied to that version until explicitly recomputed; publishing V3.0 does not replace previously reported V2.0 results.

## License and references

Copyright (c) 2026 Kai Zheng (School of Biomedical Engineering, Sun Yat-sen University). Code, documentation and supplied project model artifacts are distributed under the [MIT License](LICENSE). Third-party dependencies and study data retain their own terms. Methodological and software references are in [REFERENCES.md](REFERENCES.md).
