# Changelog

## V3.1.0 — 2026-12-08

Build `entropy_v3_1_review_admission_20261208`.

- Route previously uncertain windows using minute-level agreement or an independent assessment of the whole window. A conflicting or unreadable independent assessment withholds the window. Keep primary sinus and exploratory AF-like outputs separate.
- Expose optional whole-window assessments through the public launcher. Window audits record the review disposition, evidence ID, feature QC and final admission.
- The accepted study build passed 95 core tests and original-cohort preflight for 2,010 Holter recordings from 1,821 participants. End-to-end comparisons against the tested candidate covered a two-record default run (380 nominal windows) and a two-record evidence-input run (374). Both matched on feature-window admission, track assignments and all 27 numeric entropy/DFA feature columns compared.
- Full-cohort V3.1 feature extraction and independent human validation of newly admitted windows were pending at build acceptance. The separate experimental R-peak repair pilot is outside this build.

## V3.0.0 — 2026-12-05

Frozen build: `entropy_v3_0_formal_minimal_20261205`.

### Changed from V2.0

- Admit suitable sinus segments within recordings that also contain AF-like windows. Record-level primary eligibility uses available sinus windows and clock-hour coverage; AF-like windows alone do not reject the whole recording.
- Add auxiliary two-timescale review for previously uncertain windows using frozen minute and whole-window models. Preserve original labels and keep model-reclassified sinus windows outside the primary sinus entropy track.
- Preserve explicit primary sinus, AF-like exploratory, mixed/other and uncertain output meanings, nominal-window accounting and uninterrupted sinus-run identifiers.

### Final pre-experiment maintenance

- Exclude a primary sinus entropy window when its native detected-peak head, tail or internal gap is at least 30 seconds. Keep its rhythm label and other eligible windows from the recording.
- Require fresh output directories, reject old resume paths and duplicate input records, and keep failed attempts separate.
- Validate reviewed-label semantics, record/window accounting, output keys, coverage admission and execution exceptions.
- Accept legitimate empty output batches without confusing empty-index type differences with data loss.

This final maintenance step did not further change the R-peak detector, rhythm thresholds, model weights, RR cleaning/interpolation, entropy/DFA formulae or record-admission thresholds. Its only new numerical admission threshold is the 30-second native-peak coverage guard.

### Validation available at publication

- 90 distinct core regression/acceptance tests passed after a fixture update and the empty-output acceptance fix.
- Existing-cache regression covered 2,011 recordings and 371,660 nominal windows; coverage decisions matched an independent implementation without disagreement.
- All seven previously identified incomplete sinus windows were excluded; 14 neighbouring controls retained rhythm and features within floating-point tolerance.
- Two original-waveform records were replayed through the complete pipeline: 365 nominal windows, identical native peaks and original labels, and only the expected incomplete sinus window removed. The final validator passed all 36 checks.
- Study input preflight passed 13 checks. Cache-based primary-analysis counts changed from 255,321 to 255,315 windows; included recording/patient counts remained 1,660/1,498.

These are maintenance and reproducibility checks, not new independent clinical-accuracy estimates. The full-cohort V3.0 formal calculation had **not** been run at publication; cache counts must not be presented as a completed new formal experiment.

### Public packaging

- Copy all 62 production files, including two model artifacts, byte-for-byte from the frozen accepted build; retain its code lock and source-tree hash.
- Provide a launcher for user-supplied compatible data without the original registry checksum/count gate, preserving frozen processing parameters and output acceptance.
- Update environment instructions, provenance hashes and documentation. Publish code/model artifacts without patient-level inputs or outputs.

## V2.0 — historical public baseline

Original source-package history is retained at commit `25cac0653385593df62f5953c38e752239ff1d04`. V2.0 corrected SampEn handling and unified CXI ratio denominator protection. Existing manuscript calculations remain associated with V2.0 unless explicitly recomputed with a later version.
