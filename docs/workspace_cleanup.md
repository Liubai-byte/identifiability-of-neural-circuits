# Workspace cleanup and reproducibility record

Date: 2026-11-30

## Scope completed

- Preserved the existing merge in progress on `integration/multilingual-yaml`; no merge commit, local commit, or push was made.
- Kept the core method implementations and current reusable runners. Kept the five focused tests under `tests/`; none were removed because they cover current data contracts, overlap metrics, integrated-gradients multilingual behavior, and multilingual evaluation.
- Moved one-off Chinese experiment scripts into `results/legacy_experiments/pre_yaml_cleanup/scripts/zh/` for reference, retaining the shared helper and currently used head patch and method C scripts under `scripts/zh/`.
- Moved the personal bilingual experiment note to `docs/archive/`.
- Removed Method C smoke-run outputs and Method B's `heldout` test split. Kept the Method C full runs and full comparison/figure outputs, plus older experiment files in the legacy archive.
- Removed stale `configs/accuracy.yaml` (its referenced runner is absent), `.DS_Store`, `.!!!*` temporary files, Python cache directories, and `.ipynb_checkpoints`. The checkpoint copies were checked against their originals before removal.

## Method B EN–ZH results

The Method B bilingual MLP-layer-by-token-position results are archived at `artifacts/crosslingual/method_b/`. The source was the local branch `origin/experiment/cross-language-consistency`. The archive keeps the `pilot` and `followup` EN/ZH discovery runs and their input, baseline, score, and run-metadata files. The separate `method-b-activation-patching` branch contains method code/documentation but not these bilingual result files.

The `heldout` split was classified as test output and removed from the active artifacts as requested. A pre-cleanup snapshot is available in the backup archive below.

Subsequent update: the user requested restoration of Method B's `heldout` results. The seven archived files were restored from that backup and are again available under `artifacts/crosslingual/method_b/heldout/`. The refreshed Method B branch also supplied a separate ZH-EN-name MLP summary; the current evaluation is linked from `docs/multilingual_evaluation_plan.md`.

## Unified multilingual input and evaluation

The six EN, ZH, and ZH-EN-name task/role inputs are stored in `src/identifiability/data/crosslingual/ab_v1/` and referenced by `configs/evaluate_existing_multilingual.yaml`. The existing-results evaluation was run after the move. Its metrics and role distributions matched the pre-move evaluation, and the migrated data files matched their source copies byte-for-byte.

Evaluation output: `results/crosslingual_evaluation/20261201T0054Z/`.

## Verification and recovery

- Focused standard-library unittest run: 6 tests passed (`test_existing_multilingual_evaluation.py`).
- Full pytest was not run because `pytest` is not installed in the existing `.venv`; no dependencies were installed.
- Pre-cleanup recovery snapshot, including a workspace tarball, Git state and artifact manifest: `results/cleanup_backups/20261130T121758Z/`.
- The pre-cleanup single-language baseline evaluation is retained at `results/cleanup_backups/20261130T121758Z/baseline_single/`.
- Final scan found no `.!!!*`, `.DS_Store`, `__pycache__`, `.ipynb_checkpoints`, or `.pytest_cache` paths outside excluded environment/model directories. There were no remaining test- or heldout-named paths under `results/` outside the recovery backup.

## Git state note

The merge remains unresolved (`MERGE_HEAD` is present). Some paths originally staged by the merge now appear as `AD` because their worktree copies were moved into the legacy archive; this is expected from the cleanup but should be reviewed when resolving the merge. No commit was created, and no remote branch was changed.
