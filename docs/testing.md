# Testing and the permanent audit

Refract's statistics must agree with Prism and with independent references. They must also stay
correct as the code changes. The permanent audit grew out of the fourth external audit, which
found 31 problems across 49 reproductions. It has eight layers, all in the repository:
`tests/audit/` holds the tests and `tools/audit/` the runner and the data generators. Every
input is synthetic and every expected value is reviewed and committed.

## Commands

| Command | What it runs | When |
|---|---|---|
| `python -m tools.audit` | quick: ruff, the 49 original reproductions and R01–R16, the earlier external checks (194) and controls (276), deterministic references, layers 1, 2, 3 (20 examples), 4-light, 5, 6-light, 7 and 8-light, then the mandatory-case manifest check | every change, push and PR (about 1 minute) |
| `python -m tools.audit --full` | everything: the whole project suite (`tests/`), all 98 exported-script reruns, layer-4 stress (4,000 shifted matrices, mixed models, seed 812), 200 randomized examples per test and layer-8 stress | nightly, on dispatch, before every package build |
| `python -m tools.audit --local-prism` | adds the private Prism reference checks (below) | only on the licensed development machine |
| `pytest tests/audit` | the same tests without the manifest check | while developing |

Install the test dependencies with `pip install -e ".[test]" -c tools/audit/constraints.txt`.
CI uses the same constraints file. The `test` extra (and `dev`, which includes it because a plain
`pytest` also collects `tests/audit`) is never installed into the application bundle.
`tests/audit/test_enforcement.py` checks this, and it also checks that `refract/` never imports
a test-only package.

Runner options: `--results DIR`, `--seed N` (or `REFRACT_AUDIT_SEED`), `--examples N` and
`--corpus PATH`. The runner always runs pytest with `QT_QPA_PLATFORM=offscreen` and a throwaway
settings file (`tests/audit/conftest.py` sets the same defaults for a plain `pytest`).

**Exit status.**
- 0: green.
- 1: any of the following:
  - a test failure or error
  - a lint error
  - a mandatory case that is missing (not collected, or deselected), skipped, xfailed, xpassed or duplicated
  - a collection error
  - a skip or xfail anywhere under `tests/audit`
- 2: a missing dependency or test file. The runner says which.

**Results.** These go to `build/audit/<mode>-<time>/`, which is git-ignored:
- `summary.json`: machine readable. It records the commit, dirty flag, branch, the Python, numpy,
  scipy, PySide6, pytest and hypothesis versions, the seed, test counts per layer, failures with
  their finding id and a reproduce command, counterexamples and manifest problems.
- `summary.md`: a short Markdown version of the same.
- `junit.xml`, `pytest.log`, `report.json`, `ruff.log`.
- `counterexamples/`: one JSON file per failing randomized case.

## The eight layers

1. **Entry coverage** (`test_layer1_coverage.py`).
   - The expected set comes from the live catalog (`refract.stats.catalog`).
   - Every entry needs exactly one row in the explicit workflow matrix (`support.MATRIX`, 49 rows
     today). Without one, a new catalog entry fails.
   - Duplicate keys fail.
   - `tests/audit/coverage.csv` records which entries have an independent reference and how many
     boundary and golden rows each one has. Regenerate it with
     `python -m tools.audit.coverage --write`.
2. **Independent numerical checks**:
   - `test_prior_controls.py` (SciPy, statsmodels and hand references with recorded tails,
     CI levels and tolerances)
   - `test_ref_*.py`
   - `test_layer2_references.py`
   - **Recorded references.** The `REFERENCES` table lists the entry, the reference, the method,
     the tail, the CI level, the correction family and the tolerance for each check. A check
     whose test does not exist fails.
   - **Tiny P values.** These are compared with `support.assert_p_close`, which rejects 0, NaN
     and values outside [0, 1] before applying the relative tolerance.
3. **Randomized** (`test_layer3_random.py`):
   - fixed seeds
   - the deterministic Hypothesis examples
   - shuffled pairing, censoring and edit histories
   - **Seed.** Set by `REFRACT_AUDIT_SEED`. The default 20261215 is fixed; the nightly CI run
     uses the run number.
   - **Example count.** Set by `REFRACT_AUDIT_EXAMPLES`: 20 for quick, 200 for full.
   - **On failure.** The seed and the minimised synthetic counterexample are printed in the
     report section "refract audit counterexample". They are also written to
     `<results>/counterexamples/`.
4. **Invariants** (`test_layer4_invariants.py`):
   - the integer shift check (quick)
   - the 4,000 finer shifts (500 matrices × 8 methods at 1e14)
   - the first 40 mixed designs
   - the seed-812 reproduction
   - row and group permutations
   - exact unit changes (×1024)
   - subject baselines

   Estimates, statuses and decisions are asserted, not only thresholds.
5. **Boundary** (`test_layer5_boundary.py`). There are 676 combinations, one per (analysis,
   case). Each has an expected outcome class in the reviewed file
   `tests/audit/boundary_expectations.csv`:
   - outcome classes: valid, unavailable (a defined unavailable field or an explicit non-valid
     status), rejected (a domain refusal), or a triaged defect (crash, nonfinite, p_range, empty)
   - the status code and the masked warning texts

   Any difference from the file fails. So does a defect without a triage note.
6. **Workflows** (`test_layer6_workflows.py`):
   - for all 49 entries: dialog, report, edit, export, save, reopen, undo and redo
   - for all 49: exclusion versus blank
   - the exported analysis and graph scripts rerun in a clean interpreter (3 entries in quick,
     all in full)
   - the lifecycle controls (`test_ref_lifecycle.py`)
   - independent assertions for the H01/H02 (cell edit, undo, redo, reopen), H24 (adjusted P
     equal to alpha), H26 (survival family) and H29 (within-row family and graph stars) styles
7. **Version regression** (`test_layer7_regression.py`):
   - the 49 case identities of `tests/audit/cases.csv`
   - the three formerly passing cases (H08, H10, H11)
   - no skip or xfail in `test_findings.py`
   - the golden snapshot `tests/audit/golden.json`: every catalog entry on its matrix case,
     with one variant per dialog choice

   The golden comparison reports added and removed fields, status, decision and warning
   changes, and numbers that drift beyond 1e-6 relative.

8. **Performance and resources** (`test_layer8_performance.py`)

   Quick checks cover PERF-01 through PERF-08. They count column reads, inspect deferred
   redraws and cache eviction, check sparse undo and redo, and verify that Qt processes
   events while a worker reads or writes. Media tests require shared immutable payloads,
   streamed atomic replacement and exact attachment bytes. A failed write must leave the
   original and its undo state intact. The tests use temporary projects and isolated settings.

   The full run also saves and reopens a million cells, renders 64 panels of 1,000 points
   each within a generous 15-second CI budget, and checks graph identifier allocation.
   Structural limits on reads, retained widgets and copies apply across platforms. The
   manifest makes missing or skipped checks fail the audit.

The follow-up review at `2aea9d2` added R01–R16. Each reproduction runs in quick and full mode.
The manifest records its finding ID under `review-2aea9d2`. Layer 7 verifies the register.
Layer 1 checks fixed selection counts throughout the catalog. Layer 2 checks regression, histogram
and confidence interval results against SciPy or hand calculations. Layer 3 generates half-bin ties.
Layer 4 shifts responses and outlier samples. Layer 5 checks thresholds, degenerate fits and undefined
cluster metrics. Layer 6 exercises file conversion, input selection, graph edits, exclusions, wide
tables and CLI comparisons through the application.

The 49 reproductions of the fourth audit are in `test_findings.py`, under their original names.
`cases.csv` maps each finding id to its permanent test. They are ordinary tests: they are never
skipped or xfailed, and they fail until their fix lands. Where the original accepted any
`ValueError`, the tests now use `support.assert_handled`. It accepts only two things:
- an explicit non-valid status or an unavailable field
- a domain refusal: a `ValueError` that is not a `LinAlgError` and does not carry a generic
  arithmetic message

It rejects NaN or inf inside VALID output, and it rejects empty results.

Two conventions are fixed by these tests:
- **H24.** A comparison is significant when its (adjusted) P is *below* alpha. P equal to
  alpha is not significant, so the raw-P flag and the adjusted-P flag must agree.
- **H26.** A survival pair that cannot be estimated is unavailable: no P, not significant, not
  counted. The Holm-Šídák family is the estimable pairs only.

## The manifest

`tests/audit/MANIFEST.csv` maps every original case to the node id that now carries its
assertion. Original cases include:
- the project's 787 tests
- the 519 external tests and the 49 reproductions
- every row of the audit's CSV scripts: matrix, exclusion, boundary, stress, exports and
  shift_check

Each row has a scope:
- `quick`
- `full`
- `local`: needs the private corpus or Prism documents found on the machine, so it may be
  skipped in public runs and in CI; a case parametrized over local files is not even collected
  there. Run with `REFRACT_LOCAL_DATA_ROOTS=` (empty) and without `corpus/` to see what a machine
  without local data does
- `local-prism`: the `--local-prism` step

This public copy of the manifest leaves out the project tests of scope `local`: their ids name
private files, and public runs cannot collect them.

The runner compares pytest's collection and outcomes with the manifest. When you add or rename
tests, run `python -m tools.audit.manifest --update`. It refreshes the "new" and "project" rows
and never drops a mapped row: a mapped id that disappeared is an error to resolve by hand.
Review the diff like code.

## Promoting a counterexample

When a randomized or nightly run fails:
1. Download the results artifact and open `counterexamples/<test>.json`. It holds the seed and the
   minimised synthetic input.
2. Reproduce it locally with `REFRACT_AUDIT_SEED=<seed> python -m tools.audit --full`. You can also
   run the single test with pytest, using the command in `summary.md`.
3. Add a fixed test with that input to the matching layer file. Use explicit values and the
   independent expected result, and name the finding or issue in its docstring.
4. Run `python -m tools.audit.manifest --update` and commit the test with the fix.

## Regenerating expectations and recording intentional changes

The boundary expectations, the golden snapshot and the coverage record are data files that a
script generates and a person reviews:

    python -m tools.audit.boundary_expectations --write   # tests/audit/boundary_expectations.csv
    python -m tools.audit.golden --write                  # tests/audit/golden.json
    python -m tools.audit.coverage --write                # tests/audit/coverage.csv

Without `--write` each one compares and prints the differences. After a deliberate behaviour
change:
1. Add a row to `tests/audit/intentional_changes.csv` for each expected difference. The
   columns are `entry,variant,path,kind,old,new,evidence`. Entry, variant and path are fnmatch
   patterns. Kind is one of added, removed, status, decision, warning, numeric, text or `*`.
   Evidence is required and names the commit, finding or decision.
2. Run the comparison. Only the listed differences may remain.
3. Regenerate with `--write`, review `git diff`, empty the matched intentional rows and commit
   everything together.

Update the `TRIAGE` notes in `tools/audit/boundary_expectations.py` whenever a defect is fixed or
a new one is found.

## CI

`.github/workflows/ci.yml`:
- **Push and pull request:** `python -m tools.audit` on Ubuntu, with offscreen Qt and the X/GL
  libraries PySide6 needs. The results folder is uploaded as an artifact.
- **Nightly schedule and manual dispatch:** `--full` with `REFRACT_AUDIT_SEED` set to the run
  number, or to the dispatch input. The results are kept for 30 days when the run fails.

`.github/workflows/package.yml`: every build job (macOS, Windows, Linux) `needs` a `check` job
that runs `python -m tools.audit --full` on the same revision. No package is built when the
check fails.

## Local Prism mode and privacy

The Prism documents under `corpus/` are unpublished research data. They are git-ignored, never
committed, never uploaded and never available in CI. Bundled GraphPad samples are never copied.
`--local-prism` runs `tools/audit_parity.py` on the local Prism-made probe sets
(`corpus/auto/audit1`, sets a..g and any newer ones), with explicit assertions:
- no difference outside `audit_parity.KNOWN`
- documents Prism did not save are listed and must be expected
- stored decisions and warnings agree except for `KNOWN_FLAGS`
- Cox and Hosmer-Lemeshow totals agree

The parity scripts read the checkout's own `corpus/`, so `--corpus` must name that folder. In a git worktree, link the private corpus into the worktree locally and never add the link to git. Set folders that `audit_parity.py` does not define yet (h, i, ... at the audit) are reported in `local_prism.log`, and the flags check covers them too. The mode refuses to run when `CI` or `GITHUB_ACTIONS` is set. When the corpus is absent it fails
with a clear message. Its output stays in the local results folder and prints counts and
probe names only, never values from research files. The project tests that need the corpus
have scope `local` in the manifest: public runs may skip them, and local runs with the corpus
must run them.
