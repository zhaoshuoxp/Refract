"""Optional local Prism reference checks (python -m tools.audit --local-prism).

Runs only on the licensed development machine that holds the private corpus (corpus/, git-ignored:
Prism-made probe documents and the owner's research files). Never in CI: the step refuses to run
when CI or GITHUB_ACTIONS is set, and fails clearly when the corpus is absent. Its output stays in
the local results directory; never upload or commit it.

Checks, each with explicit assertions:

* parity - tools/audit_parity.py --reuse on corpus/auto/audit1 for every set present (a..g at the
  audit, more when added): every analysis must agree with Prism except the cases audit_parity.KNOWN
  lists (with KNOWN_FIELDS for single fields); documents Prism did not save must be in
  EXPECTED_MISSING; sets a..g must still compare at least BASELINE_ANALYSES analyses and all sets
  together ALL_ANALYSES.
* flags - stored decisions (isSignificant, isDiscovery) and warning lists of the same documents
  against a recomputation; differences only in the fields KNOWN_FLAGS names for that analysis.
* models - Cox warnings and Hosmer-Lemeshow statuses of every stored multiple logistic / Cox
  analysis in the corpus agree (totals only; no path or value is printed).
"""

from __future__ import annotations

import os
import re
import subprocess
import sys
import zipfile
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
BASELINE_SETS = "abcdefg"
BASELINE_ANALYSES = 219  # compared analyses in sets a..g at the audit (211 clean, 8 known)
ALL_ANALYSES = 386  # compared analyses in sets a..k after the fourth review (369 clean, 17 known)
EXPECTED_MISSING = {("a", "mw_60_2000"): "Prism takes minutes for this exact Mann-Whitney P; never saved"}
# Accepted differences in stored decisions (isSignificant, isDiscovery) and warning lists:
# (set, case, analysis) -> (reason, path fragments). Only paths containing a fragment are accepted, so a
# further difference in the same analysis is still reported.
KNOWN_FLAGS = {
    ("b", "mw_100_1000", "mw"): ("exact Mann-Whitney P at large n not reproduced (audit_parity.KNOWN)",
                                 ("/pValueExact/isSignificant",)),
    ("b", "rmc_356x4", "bc_row"): ("Prism rewrites disabled post tests to NO_TESTS when saving (E-audit4)",
                                   ("/status/warning",)),
    ("b", "rmr_356x4", "br_col"): ("Prism rewrites disabled post tests to NO_TESTS when saving (E-audit4)",
                                   ("/status/warning",)),
    ("d", "nl_molar", "nl"): ("molar Bmax: Prism UNSTABLE, Refract a finite SE (audit_parity.KNOWN)",
                              ("/status/warning",)),
    ("e", "sum_col_blank_sd", "t"): ("blank SD: Prism uses the largest double (audit_parity.KNOWN)",
                                     ("/unpairedTTest/pValue/isSignificant", "/varianceTest/pValue/isSignificant")),
    ("h", "nt_const_sub", "nt"): (("constant subcolumns: Prism's REML stops at 1.35e-15, Refract reports the "
                                  "boundary limit (audit_parity.KNOWN)"), ("/nestingTest/pValue/isSignificant",)),
    ("h", "ow_levene_flat", "tukey"): (("Brown-Forsythe on absolute deviations without spread: Prism F = 1, "
                                       "Refract undefined (H16, audit_parity.KNOWN_FIELDS)"),
                                       ("/brownForsytheTest/pValue/isSignificant",)),
    ("h", "pv_equal", "bh_q5"): (("q equal to Q: Prism flags no discovery but counts one, threshold 0.025; Refract "
                                 "q <= Q throughout, the Benjamini-Hochberg rule (H24, E-audit6)"),
                                 ("/rows/row0/pValue/isSignificant", "/rows/row0/qValue/isDiscovery")),
    ("i", "ks_alpha20", "ks"): (("K-S at alpha 0.2: Prism decides from a P bound > 0.1, Refract from the "
                                "Lilliefors table (H30, E-audit6)"), ("/kolmogorovSmirnovTest/pValue/isSignificant",)),
    ("i", "ks_alpha20", "all"): (("K-S at alpha 0.2: Prism decides from a P bound > 0.1, Refract from the "
                                 "Lilliefors table (H30, E-audit6)"), ("/kolmogorovSmirnovTest/pValue/isSignificant",)),
    ("i", "paired_big_64", "PAIRED_T_TEST"): (("shifted data: Prism's own result changes with the shift, Refract's "
                                              "does not (H12, audit_parity.KNOWN)"), ("/pairedTTest/pValue/isSignificant",)),
    ("i", "paired_big_64", "WILCOXON_TEST"): (("shifted data: Prism's own result changes with the shift, Refract's "
                                              "does not (H12, audit_parity.KNOWN)"),
                                              ("/wilcoxonTest/pValue", "/spearmanTest/pValue")),
    ("i", "paired_ladder", "base0"): (("differences equal as entered but not in their last bit: Prism tests them "
                                      "(P 4e-31), Refract SD_ZERO (H10, audit_parity.KNOWN_FIELDS)"),
                                      ("/pairedTTest/pValue/isSignificant",)),
    ("i", "shift14", "pearson"): (("data shifted by 1e14: Prism's result changes with the shift (H12, "
                                  "audit_parity.KNOWN)"), ("/pValue/isSignificant",)),
    ("i", "shift14", "normality"): (("data shifted by 1e14: Prism's result changes with the shift (H12, "
                                    "audit_parity.KNOWN)"), ("Test/pValue/isSignificant",)),
    ("i", "spearman_big_64", "NONPARAMETRIC"): (("shifted data: Prism ties distinct values (H11/H12, "
                                                "audit_parity.KNOWN)"), ("/spearmanTestModel/",)),
    ("j", "sv_two_early", "sv"): (("two curves without events: Prism chi-square 0, P 1; Refract unavailable, "
                                  "not significant (H26, audit_parity.KNOWN)"),
                                  ("/logrankMantelCoxTest/pValue/isSignificant",
                                   "/gehanBreslowWilcoxonTest/pValue/isSignificant")),
    ("k", "interp_equal_x", "interp"): (("all X equal: Refract adds UNSTABLE_PARAMETERS for the undetermined "
                                        "direction (audit_parity.KNOWN_FIELDS)"), ("/status/warning",)),
    ("k", "nl_4pl_three_x", "4pl"): (("4PL on three X: undetermined parameters, warnings differ "
                                     "(audit_parity.KNOWN_FIELDS)"), ("/status/warning",)),
    ("k", "nl_equal_x", "4pl"): ("all X equal: Refract adds UNSTABLE_PARAMETERS (audit_parity.KNOWN_FIELDS)",
                                 ("/status/warning",)),
}
LINE = re.compile(r"^([a-z])/([^/]+)/(.+): (\d+) fields, (\d+) differ(  \(known\))?$")
MISSING = re.compile(r"^([a-z])/([^/:]+): no document from Prism$")


class Unavailable(RuntimeError):
    pass


def refuse_in_ci() -> None:
    if os.environ.get("CI") or os.environ.get("GITHUB_ACTIONS"):
        raise Unavailable("--local-prism uses private local data and never runs in CI")


def audit_dir(corpus: Path) -> Path:
    d = corpus / "auto" / "audit1"
    if not d.is_dir():
        raise Unavailable(f"local Prism reference documents not found: {d} (pass --corpus PATH on the licensed machine)")
    return d


def check_corpus(corpus: Path) -> None:
    """Raise Unavailable unless this checkout can run the step: the Prism-made documents must exist and
    be this checkout's own corpus/ - tools/audit_parity.py and the parity modules it imports read
    <checkout>/corpus directly (seeds, inputs), so a corpus elsewhere would test the wrong files. In a
    worktree, link the private corpus there locally (never add the link to git)."""
    refuse_in_ci()
    audit_dir(corpus)
    own = ROOT / "corpus"
    if not own.exists() or own.resolve() != corpus.resolve():
        raise Unavailable(f"tools/audit_parity.py reads {own}, but the corpus given is {corpus}; run from the checkout "
                          "that holds corpus/ (or link it there locally, never committed)")


def defined_sets() -> str:
    """The set letters tools/audit_parity.py defines (its SETS dict), read from the source so this module
    does not import the parity script."""
    src = (ROOT / "tools" / "audit_parity.py").read_text(encoding="utf-8")
    m = re.search(r"^SETS = \{(.*)\}$", src, re.MULTILINE)
    return "".join(re.findall(r'"([a-z])":', m.group(1))) if m else BASELINE_SETS


def sets_present(base: Path) -> tuple[str, list[str]]:
    """The audit_parity sets that have Prism-saved documents (every set it defines: a..g at the audit,
    h..k since the fourth review), and other set folders present that audit_parity.py does not know yet
    (reported, so a new set is not silently ignored)."""
    names = sorted(d.name for d in base.iterdir() if d.is_dir() and (d / "prism").is_dir())
    known = defined_sets()
    return "".join(n for n in names if n in known), [n for n in names if n not in known]


def parity(corpus: Path, log) -> list[str]:
    base = audit_dir(corpus)
    sets, others = sets_present(base)
    missing_sets = [s for s in BASELINE_SETS if s not in sets]
    problems = [f"parity: baseline set {s} missing from {base}" for s in missing_sets]
    if others:
        log.write(f"parity: set folders without an audit_parity.py definition (add one to compare them): {others}\n")
    res = subprocess.run(
        [sys.executable, "-I", str(ROOT / "tools" / "audit_parity.py"), str(base), "--sets", sets, "--reuse"],
        cwd=ROOT, capture_output=True, text=True, check=False,
    )
    log.write(res.stdout + res.stderr)
    if res.returncode:
        return problems + [f"parity: audit_parity.py exited {res.returncode}: {res.stderr.strip()[-300:]}"]
    compared = clean = known = 0
    baseline_compared = 0
    for line in res.stdout.splitlines():
        if m := MISSING.match(line):
            if (m[1], m[2]) not in EXPECTED_MISSING:
                problems.append(f"parity: newly missing Prism document {m[1]}/{m[2]}")
            continue
        m = LINE.match(line)
        if not m:
            continue
        compared += 1
        baseline_compared += m[1] in BASELINE_SETS
        if int(m[5]) == 0:
            clean += 1
        elif m[6]:
            known += 1
        else:
            problems.append(f"parity: new difference {m[1]}/{m[2]}/{m[3]}: {m[5]} of {m[4]} fields")
    if compared < ALL_ANALYSES:
        problems.append(f"parity: only {compared} analyses compared in all sets (at least {ALL_ANALYSES})")
    if baseline_compared < BASELINE_ANALYSES:
        problems.append(f"parity: only {baseline_compared} analyses compared in sets a..g (baseline {BASELINE_ANALYSES})")
    log.write(f"\nparity summary: sets {sets}, {compared} analyses, {clean} clean, {known} known differences\n")
    return problems


def _decisions(obj, path=""):
    from refract.stats import inputs

    out = {}
    if isinstance(obj, dict):
        for key, val in obj.items():
            if key == "id" or str(key).startswith("_"):
                continue
            if isinstance(val, dict) and isinstance(val.get("id"), dict) and "value" in val:
                key, val = inputs._sig(val["id"]), val["value"]
            p = f"{path}/{key}"
            if key in {"isSignificant", "isDiscovery"} or (key == "warning" and isinstance(val, list)):
                out[p] = val
            else:
                out.update(_decisions(val, p))
    return out


def flags(corpus: Path, log) -> list[str]:
    from refract.formats import open_document
    from refract.stats import inputs

    base = audit_dir(corpus)
    problems, count, fields, seen = [], 0, 0, set()
    for path in sorted(base.glob("[a-z]/prism/*/resaved.prism")):
        proj = open_document(str(path))
        for a in proj.analyses:
            count += 1
            key = (path.parts[-4], path.parts[-2], a.title)
            stored = _decisions(a.results.get("content", {}))
            try:
                ours = _decisions(inputs.recompute(proj, a))
            except Exception as ex:  # noqa: BLE001 - a crash on a Prism-made probe is a finding, not an abort
                problems.append(f"flags: recomputing {'/'.join(key)} raised {type(ex).__name__}: {str(ex)[:120]}")
                continue
            fields += len(stored)
            diff = [(p, v, ours.get(p)) for p, v in stored.items() if v != ours.get(p)]
            if diff:
                seen.add(key)
                allowed = KNOWN_FLAGS.get(key, ("", ()))[1]
                new = [d for d in diff if not any(f in d[0] for f in allowed)]
                if new:
                    problems.append(f"flags: new decision/warning difference {'/'.join(key)}: {new[:3]}")
    log.write(f"flags: {count} analyses, {fields} stored decision fields, {len(seen)} with differences\n")
    for key in sorted(set(KNOWN_FLAGS) - seen):
        log.write(f"flags: known difference now agrees (update KNOWN_FLAGS): {'/'.join(key)}\n")
    return problems


def _statuses(obj):
    values = []
    if isinstance(obj, dict):
        for key, value in obj.items():
            if key == "hlTest":
                values.append(value.get("status"))
            else:
                values.extend(_statuses(value))
    return values


def models(corpus: Path, log) -> list[str]:
    from refract.formats import open_document
    from refract.stats import inputs

    counts: Counter = Counter()
    for path in corpus.rglob("*.prism"):
        if "inputs" in path.parts or path.name.endswith("input.prism") or not zipfile.is_zipfile(path):
            continue
        try:
            with zipfile.ZipFile(path) as z:
                if not any(n.startswith("analyses/") and n.endswith("/sheet.json")
                           and any(s in z.read(n) for s in (b"MULTIPLE_LOGISTIC_REGRESSION", b"MULTIPLE_COX_REGRESSION"))
                           for n in z.namelist()):
                    continue
            p = open_document(str(path))
            for a in p.analyses:
                stored = a.results.get("content")
                if not stored or a.analysis_class not in ("MULTIPLE_COX_REGRESSION", "MULTIPLE_LOGISTIC_REGRESSION"):
                    continue
                if a.analysis_class == "MULTIPLE_COX_REGRESSION":
                    counts["Cox stored"] += 1
                    fresh = inputs.recompute(p, a)
                    counts["Cox warning match"] += int(sorted(stored["status"]["warning"]) == sorted(fresh["status"]["warning"]))
                elif _statuses(stored):
                    n = len(_statuses(stored))
                    counts["HL stored"] += n
                    fresh = inputs.recompute(p, a)
                    counts["HL status match"] += int(_statuses(stored) == _statuses(fresh)) * n
        except Exception as ex:  # noqa: BLE001 - counted by type; private paths are never printed
            counts[f"error {type(ex).__name__}"] += 1
    log.write(f"models: {dict(counts)}\n")
    problems = []
    if counts["Cox stored"] != counts["Cox warning match"]:
        problems.append(f"models: Cox warnings match {counts['Cox warning match']} of {counts['Cox stored']}")
    if counts["HL stored"] != counts["HL status match"]:
        problems.append(f"models: Hosmer-Lemeshow statuses match {counts['HL status match']} of {counts['HL stored']}")
    errors = {k: v for k, v in counts.items() if k.startswith("error")}
    if errors:
        problems.append(f"models: documents that could not be checked: {errors}")
    if counts["Cox stored"] == 0 and counts["HL stored"] == 0:
        problems.append("models: no stored Cox or logistic analysis found")
    return problems


def run_all(corpus: Path, log) -> dict:
    """{check: [problems]}; raises Unavailable when the step cannot run here."""
    check_corpus(corpus)
    os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
    return {"parity": parity(corpus, log), "flags": flags(corpus, log), "models": models(corpus, log)}
