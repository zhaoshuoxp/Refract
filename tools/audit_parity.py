"""Prism's answers to the questions an audit of the statistics left open
(Prism = oracle, tools/stats_oracle.py): three sets of generated documents.

  a  exact or approximate rank tests at large n; repeated measures with groups
     of unequal size; an empty row and an empty data set; FDR after multiple
     t tests with the dialog's default Q
  b  the limits of the exact Wilcoxon and Mann-Whitney P; unequal-group
     repeated-measures designs with their post tests
  c  zeros in the Wilcoxon tests; what Prism reports for data no test can be
     computed from (no variation, one value, two XY pairs, an all-zero row)
  d, e, f  the later audits (see each set's docstring)

Usage: .venv/bin/python -I tools/audit_parity.py <out_dir> [--sets abc] [--reuse] [--timeout 45]

Writes <out_dir>/<set>/prism/<case>/resaved.prism (read by
tests/test_audit_stats.py when <out_dir> is corpus/auto/audit1) and prints,
per analysis, how many numeric fields, status strings and warning lists of
Prism's results Refract reproduces.
"""

from __future__ import annotations

import argparse
import copy
import math
import os
import random
import re
import sys
import warnings

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."))

import twoway_parity as T
from stats_oracle import Case, run

from refract.formats import open_document
from refract.formats.bundle_builder import DataSet, TableSpec
from refract.stats import catalog
from refract.stats import inputs as INP

# Not reproduced, by design (see refract/stats/two_sample.py): the exact Mann-Whitney P of samples
# with ties when the larger sample is so large that the calculation takes Prism itself minutes.
KNOWN = {("b", "mw_100_1000"), ("a", "mw_60_2000"),
         # X in mol/L: Prism calls Bmax UNSTABLE (SE undefined); Refract reports its finite SE (Kd agrees)
         ("d", "nl_molar"),
         # parallel analysis simulates random data sets: Prism's random numbers are not Refract's
         ("d", "pca_pa_0"), ("d", "pca_pa_1"), ("d", "pca_pa_2"),
         # Mean/SD/N with a blank SD (N > 1): Prism takes the SD as the largest double (SE 5.7e307) and
         # reports t = 0, P = 1 next to a variance test with P = 0; Refract has no data for that group
         ("e", "sum_col_blank_sd"),
         # X = 1e13 + 0..19 against a descending Y: Prism's Spearman r is -0.8628 (it ties some distinct X
         # values, a rounding artefact); Refract ranks the values as entered, r = -1 (E-audit5)
         ("g", "spearman_big_x")}
# Accepted differences in single fields: (set, case) -> path fragments
KNOWN_FIELDS = {
    # the status strings only (every number agrees): a Mann-Whitney test of two constant groups is
    # EQUAL_VALUES, the variance test of one value against three UNKNOWN
    ("c", "t_const"): ("mannWhitneyTest/status",),
    ("c", "t_single"): ("varianceTest/status",),
    # Refract has no compact letter display for a two-way comparison of every cell
    ("e", "tw_norep_cells"): ("compactLetterDisplay",),
    # Dunnett's interval at df = 3: Prism's critical value is 3.86664, the exact one 3.86651 (its P values
    # agree with Refract's to 13 digits, so only Prism's inversion of the distribution is off)
    ("f", "rm_const_diff"): ("dunnett|meansDifferenceCI",),
    # Y = [0, 1, 2, 0, 1, 2] + 1e13: Prism calls the fit PERFECT_FIT (no SE, no test) next to its own R2 of
    # 0.2286 and Sy.x of 0.878, a perfect-fit test relative to the baseline; Refract fits it (E-audit5)
    ("g", "lin_big_y"): ("model/status", "Slope/significanceTest/status"),
    # the number of steps Prism's optimiser took (4 for the line, 9 for the 4PL): an implementation
    # detail of its fitting loop that Refract does not reproduce (every estimate agrees)
    ("g", "nl_empty_line"): ("iterationCount",),
    ("g", "nl_empty_log_4p"): ("iterationCount",),
}


def set_a() -> list[Case]:
    cases: list[Case] = []
    rnd = random.Random(11)
    def norm(n, mu=10, sd=2): return [round(rnd.gauss(mu, sd), 4) for _ in range(n)]
    def tt(design): return catalog.build(catalog.by_key("t_test"), {"design": design})
    for name, n1, n2 in (("mw_100_100", 100, 100), ("mw_100_400", 100, 400), ("mw_101_101", 101, 101), ("mw_60_2000", 60, 2000)):
        cases.append(Case(name, [TableSpec("G", "column", "y_single", [DataSet("A", [norm(n1)]), DataSet("B", [norm(n2, 10.4)])])],
                          [("T_TESTS_AND_NONPARAMETRIC", tt("MANN_WHITNEY_TEST"), 0, "mw")]))
    for name, n in (("wx_200", 200), ("wx_1100", 1100), ("wx_1600", 1600)):
        a = norm(n); b = [round(x + rnd.gauss(0.1, 1), 4) for x in a]
        cases.append(Case(name, [TableSpec("G", "column", "y_single", [DataSet("A", [a]), DataSet("B", [b])])],
                          [("T_TESTS_AND_NONPARAMETRIC", tt("WILCOXON_TEST"), 0, "wx")]))
    # two-way RM, unequal subjects per data set (3 vs 6), 4 rows
    rows = ["T1", "T2", "T3", "T4"]
    def subj(c, present): 
        s = rnd.gauss(0, 1.5)
        return [round(10 + r + 2 * c + s + rnd.gauss(0, 1), 3) if present else None for r in range(4)]
    A = [subj(0, k < 3) for k in range(6)]; Bs = [subj(1, True) for k in range(6)]
    tw = catalog.by_key("two_way")
    an = []
    for d in ("REPEATED_MEASURES_BY_ROWS", "REPEATED_MEASURES_BY_COLS", "ORDINARY_ANOVA"):
        an.append(("TWO_WAY_ANOVA", catalog.build(tw, {"design": d}), 0, d))
    cases.append(Case("rm_uneq", [TableSpec("G", "grouped", "y_replicates", [DataSet("A", A), DataSet("B", Bs)], row_titles=rows, replicates=6)], an))
    # two-way with an empty row and an empty data set in the middle
    def cell(c, r): return round(10 + 2 * r + 3 * c + rnd.gauss(0, 1), 3)
    sets = []
    for c, title in enumerate(["A", "Empty", "B", "C"]):
        sets.append(DataSet(title, [[None if (title == "Empty" or r == 1) else cell(c, r) for r in range(4)] for _ in range(3)]))
    cases.append(Case("tw_empty", [TableSpec("G", "grouped", "y_replicates", sets, row_titles=["R1", "EmptyRow", "R2", "R3"], replicates=3)],
                      [("TWO_WAY_ANOVA", catalog.build(tw, {"design": "ORDINARY_ANOVA"}), 0, "tw")]))
    # one-way with an empty data set in the middle: Tukey and FDR
    ow = catalog.by_key("one_way")
    cols = [DataSet("A", [norm(6, 10, 1)]), DataSet("Empty", [[None] * 6]), DataSet("B", [norm(6, 12, 1)]), DataSet("C", [norm(6, 15, 1)])]
    fdr = catalog.build(ow, {})
    mcp = fdr["postTests"]["pairwiseTests"]["multipleComparisons"]; mcp["type"] = "FDR"
    cases.append(Case("ow_empty", [TableSpec("G", "column", "y_single", cols)],
                      [("ONE_WAY_ANOVA", catalog.build(ow, {}), 0, "tukey"), ("ONE_WAY_ANOVA", fdr, 0, "fdr")]))
    # multiple t tests, FDR with the catalog's default Q
    shift = [0, 0, 6, 0, 7, 0]
    mt = [DataSet("A", [[round(rnd.gauss(10, 1), 3) for r in range(6)] for _ in range(4)]),
          DataSet("B", [[round(rnd.gauss(10 + shift[r], 1), 3) for r in range(6)] for _ in range(4)])]
    cases.append(Case("mt_fdr", [TableSpec("G", "grouped", "y_replicates", mt, row_titles=[f"R{i}" for i in range(6)], replicates=4)],
                      [("MULTIPLE_TWO_SAMPLE_TESTS", catalog.build(catalog.by_key("multiple_t"), {"correction": "FDR"}), 0, "mt")]))
    return cases


def set_b() -> list[Case]:
    cases: list[Case] = []
    rnd = random.Random(23)
    def norm(n, mu=10, sd=2): return [round(rnd.gauss(mu, sd), 4) for _ in range(n)]
    def tt(design): return catalog.build(catalog.by_key("t_test"), {"design": design})
    for n in (201, 300, 500, 800, 1000):
        a = norm(n); b = [round(x + rnd.gauss(0.1, 1), 4) for x in a]
        cases.append(Case(f"wx_{n}", [TableSpec("G", "column", "y_single", [DataSet("A", [a]), DataSet("B", [b])])],
                          [("T_TESTS_AND_NONPARAMETRIC", tt("WILCOXON_TEST"), 0, "wx")]))
    for name, n1, n2, ties in (("mw_100_150", 100, 150, False), ("mw_50_500", 50, 500, False), ("mw_100_101", 100, 101, False),
                               ("mw_80_300_ties", 80, 300, True), ("mw_100_1000", 100, 1000, False)):
        a, b = norm(n1), norm(n2, 10.4)
        if ties: a, b = [round(x) for x in a], [round(x) for x in b]
        cases.append(Case(name, [TableSpec("G", "column", "y_single", [DataSet("A", [a]), DataSet("B", [b])])],
                          [("T_TESTS_AND_NONPARAMETRIC", tt("MANN_WHITNEY_TEST"), 0, "mw")]))
    # RM by rows, unequal subjects per data set: (3, 5, 6) x 4 rows and (2, 4) x 3 rows
    def rm_rows(sizes, nr, reps):
        sets = []
        for c, n in enumerate(sizes):
            subs = []
            for s in range(reps):
                e = rnd.gauss(0, 1.5)
                subs.append([round(10 + r + 2 * c + 0.4 * r * c + e + rnd.gauss(0, 1), 3) if s < n else None for r in range(nr)])
            sets.append(DataSet(chr(65 + c), subs))
        return TableSpec("G", "grouped", "y_replicates", sets, row_titles=[f"T{r + 1}" for r in range(nr)], replicates=reps)
    # RM by cols, unequal subjects per row: subject = (row, subcolumn) across the data sets
    def rm_cols(sizes, nc, reps):
        data = [[[None] * len(sizes) for _ in range(reps)] for _ in range(nc)]  # [col][sub][row]
        for r, n in enumerate(sizes):
            for s in range(n):
                e = rnd.gauss(0, 1.5)
                for c in range(nc):
                    data[c][s][r] = round(10 + c + 2 * r + 0.4 * r * c + e + rnd.gauss(0, 1), 3)
        return TableSpec("G", "grouped", "y_replicates", [DataSet(chr(65 + c), data[c]) for c in range(nc)],
                         row_titles=[f"G{r + 1}" for r in range(len(sizes))], replicates=reps)
    def analyses(names):
        out = []
        for cfg in T.CONFIGS:
            if cfg[0] in names:
                name, design, md, pw, mct, test, ov = cfg
                out.append(("TWO_WAY_ANOVA", T.params(design, md, pw, mct, test, ov), 0, name))
        return out
    BRN = ("br_row", "br_col", "br_cell", "br_s_rwc", "br_s_cwr")
    BCN = ("bc_col", "bc_row", "bc_cell", "bc_col_sph", "bc_s_cwr", "bc_s_rwc")
    cases.append(Case("rmr_356x4", [rm_rows((3, 5, 6), 4, 6)], analyses(BRN)))
    cases.append(Case("rmr_24x3", [rm_rows((2, 4), 3, 4)], analyses(BRN)))
    cases.append(Case("rmr_45x2", [rm_rows((4, 5), 2, 5)], analyses(BRN)))
    cases.append(Case("rmc_356x4", [rm_cols((3, 5, 6), 4, 6)], analyses(BCN)))
    cases.append(Case("rmc_24x3", [rm_cols((2, 4), 3, 4)], analyses(BCN)))
    return cases


def set_c() -> list[Case]:
    cases: list[Case] = []
    rnd = random.Random(31)
    def norm(n, mu=10, sd=2): return [round(rnd.gauss(mu, sd), 4) for _ in range(n)]
    def tt(design): return catalog.build(catalog.by_key("t_test"), {"design": design})
    def col(*sets): return TableSpec("G", "column", "y_single", [DataSet(chr(65 + i), [s]) for i, s in enumerate(sets)])
    def os_(design, mu=10.0): return catalog.build(catalog.by_key("one_sample"), {"design": design, "mu": mu})
    a = norm(205); b = [x if i < 6 else round(x + rnd.gauss(0.1, 1), 4) for i, x in enumerate(a)]
    cases.append(Case("wxz_205_6zeros", [col(a, b)], [("T_TESTS_AND_NONPARAMETRIC", tt("WILCOXON_TEST"), 0, "wx")]))
    a = norm(202); b = [x if i < 6 else round(x + rnd.gauss(0.1, 1), 4) for i, x in enumerate(a)]
    cases.append(Case("wxz_202_6zeros", [col(a, b)], [("T_TESTS_AND_NONPARAMETRIC", tt("WILCOXON_TEST"), 0, "wx")]))
    for n in (200, 201, 400):
        cases.append(Case(f"os_{n}", [col(norm(n, 10.1))], [("ONE_SAMPLE_TESTS", os_("WILCOXON_SIGNED_RANK_TEST"), 0, "os")]))
    x = norm(204, 10.1); x[:5] = [10.0] * 5
    cases.append(Case("os_204_5zeros", [col(x)], [("ONE_SAMPLE_TESTS", os_("WILCOXON_SIGNED_RANK_TEST"), 0, "os")]))
    # degenerate inputs
    cases.append(Case("t_const", [col([1.0, 1.0, 1.0], [2.0, 2.0, 2.0])],
                      [("T_TESTS_AND_NONPARAMETRIC", tt(d), 0, d) for d in ("UNPAIRED_T_TEST", "WELCH_T_TEST", "PAIRED_T_TEST", "MANN_WHITNEY_TEST")]))
    cases.append(Case("t_single", [col([5.0], [1.0, 2.0, 3.0])],
                      [("T_TESTS_AND_NONPARAMETRIC", tt(d), 0, d) for d in ("UNPAIRED_T_TEST", "WELCH_T_TEST", "MANN_WHITNEY_TEST")]))
    cases.append(Case("t_paired_equal_d", [col([1.0, 2.0, 3.0], [2.0, 3.0, 4.0])],
                      [("T_TESTS_AND_NONPARAMETRIC", tt(d), 0, d) for d in ("PAIRED_T_TEST", "RATIO_PAIRED_T_TEST", "WILCOXON_TEST")]))
    # two-way, one value per cell, interaction asked
    tw = catalog.by_key("two_way")
    sets = [DataSet(chr(65 + c), [[round(10 + 2 * r + 3 * c + rnd.gauss(0, 1), 3) for r in range(3)]]) for c in range(3)]
    cases.append(Case("tw_norep", [TableSpec("G", "grouped", "y_replicates", sets, row_titles=["R1", "R2", "R3"], replicates=1)],
                      [("TWO_WAY_ANOVA", catalog.build(tw, {"design": "ORDINARY_ANOVA"}), 0, "tw")]))
    # linear regression and correlation with few points
    lin = catalog.build(catalog.by_key("linear"), {})
    for name, xs, ys in (("xy_2pts", [1.0, 2.0], [3.0, 5.0]), ("xy_line", [1.0, 2.0, 3.0, 4.0], [2.0, 4.0, 6.0, 8.0]), ("xy_3pts", [1.0, 2.0, 3.0], [1.0, 3.0, 2.0])):
        an = [("SIMPLE_LINEAR_REGRESSION", lin, 0, "lin")]
        for d in ("PARAMETRIC", "NONPARAMETRIC"):
            an.append(("CORRELATION", catalog.build(catalog.by_key("correlation"), {"design": d}), 0, "corr_" + d))
        cases.append(Case(name, [TableSpec("XY", "xy", "y_single", [DataSet("Y", [ys])], x_title="X", x_values=xs)], an))
    # contingency with a zero row / zero column
    ct = catalog.by_key("contingency")
    for name, rows in (("ct_zero_row", [[0, 0], [3, 4]]), ("ct_zero_col", [[3, 0], [4, 0]])):
        sets = [DataSet(f"O{c + 1}", [[float(r[c]) for r in rows]]) for c in range(2)]
        cases.append(Case(name, [TableSpec("CT", "contingency", "y_single", sets, row_titles=["G1", "G2"])],
                          [("CONTINGENCY_TABLE", catalog.build(ct, {"method": m}), 0, m) for m in ("FISHER_EXACT_TEST", "CHI_SQUARE_TEST")]))
    return cases


def _mv(cols: list[list], titles: list[str]):
    """A Multiple-variables table: its bundle spec and the model table catalog.build reads."""
    from refract.model.document import DataSet as MDS
    from refract.model.document import DataTable

    n = max(len(c) for c in cols)
    spec = TableSpec("MV", "multivariable", "y_single", [DataSet(t, [c]) for t, c in zip(titles, cols, strict=True)])
    text = [["" if v is None else (v if isinstance(v, str) else repr(float(v))) for v in c] + [""] * (n - len(c))
            for c in cols]
    model = DataTable("MV", "multivariable", "y_single", [MDS(t, [c], uid=f"u{i}") for i, (t, c) in
                                                           enumerate(zip(titles, text, strict=True))], n, sheet_uid="s0")
    return spec, model


def set_d() -> list[Case]:
    """Second audit (2026-12-15): what Prism does with an empty data set in survival, an empty cell
    in three-way ANOVA, blank replicate columns, X in mol/L in a nonlinear fit, Breslow ties in Cox
    regression, Dunnett after a multifactor ANOVA of groups of unequal size, and which simulated
    eigenvalue parallel analysis compares with."""
    cases: list[Case] = []
    rnd = random.Random(53)
    mv = _mv

    # survival: the middle data set has no subjects
    x = [float(v) for v in (3, 5, 6, 8, 9, 12, 4, 7, 10, 11, 14, 15)]
    g1 = [1, 1, 0, 1, 1, 0] + [None] * 6
    g3 = [None] * 6 + [1, 0, 1, 1, 0, 1]
    sv = catalog.build(catalog.by_key("survival"), {})
    cases.append(Case("surv_empty_mid", [TableSpec("S", "survival", "y_single",
                                                   [DataSet("G1", [g1]), DataSet("G2", [[None] * 12]), DataSet("G3", [g3])],
                                                   x_title="Days", x_values=x)], [("SURVIVAL", sv, 0, "sv")]))
    # three-way: cell (row 2, data set D) empty; and a second replicate column left blank
    tw3 = catalog.build(catalog.by_key("three_way"), {})
    vals = [[[round(rnd.gauss(10 + r + 2 * j, 1), 3) for r in range(3)] for _ in range(2)] for j in range(4)]
    empty = [[list(sub) for sub in ds] for ds in vals]
    empty[3][0][1] = empty[3][1][1] = None
    blank = [[list(ds[0]), [None] * 3] for ds in vals]
    for name, data in (("tw3_empty_cell", empty), ("tw3_blank_rep", blank)):
        sets = [DataSet(chr(65 + j), data[j]) for j in range(4)]
        cases.append(Case(name, [TableSpec("G", "grouped", "y_replicates", sets, row_titles=["R1", "R2", "R3"], replicates=2)],
                          [("THREE_WAY_ANOVA", tw3, 0, "tw3")]))
    # one-site binding with X in mol/L (Kd ~ 5e-8 next to Bmax ~ 100)
    xs = [v * 1e-9 for v in (1, 3, 10, 30, 100, 300, 1000)]
    ys = [round(100 * v / (5e-8 + v) + rnd.gauss(0, 3), 3) for v in xs]
    nl = catalog.build(catalog.by_key("nonlinear"), {"equation": "binding"})
    cases.append(Case("nl_molar", [TableSpec("XY", "xy", "y_single", [DataSet("Y", [ys])], x_title="X", x_values=xs)],
                      [("NONLINEAR_REGRESSION", nl, 0, "nl")]))
    # Cox regression with tied times, Breslow
    n = 40
    cov = [round(rnd.gauss(0, 1), 3) for _ in range(n)]
    times = [float(math.ceil(rnd.expovariate(math.exp(0.5 * c)) * 2) / 2) for c in cov]
    events = ["Died" if rnd.random() < 0.75 else "Censored" for _ in range(n)]
    spec, model = mv([times, events, cov], ["Time", "Event", "X"])
    cx = catalog.build(catalog.by_key("cox"), {"time": 0, "event": 1}, model)
    cxb = copy.deepcopy(cx)
    cxb["model"]["tiesMethod"] = "BRESLOW"
    cases.append(Case("cox_ties", [spec], [("MULTIPLE_COX_REGRESSION", cx, 0, "efron"),
                                           ("MULTIPLE_COX_REGRESSION", cxb, 0, "breslow")]))
    # multifactor ANOVA, one factor, groups of 3/12/5/20, Dunnett against the first
    ys, fs = [], []
    for i, size in enumerate((3, 12, 5, 20)):
        for _ in range(size):
            ys.append(round(rnd.gauss(0.8 * i, 1), 4))
            fs.append(f"g{i}")
    spec, model = mv([ys, fs], ["Y", "F"])
    nw = catalog.build(catalog.by_key("nway"), {"y": 0}, model)
    nw["postTests"] = {"type": "PAIRWISE_TESTS", "pairwiseTests": {"design": "CONTROL_VS_ALL", "ctrlVsAll": {
        "controlID": {"var": {"factorList": [{"var": {"idx": 1}, "value": "g0"}]}},
        "multipleComparisons": {"type": "STATISTICAL", "statistical": {"test": "DUNNET", "options": {"significanceLevel": 0.05}}}}}}
    cases.append(Case("nway_dunnett_uneq", [spec], [("MULTI_FACTOR_ANOVA", nw, 0, "nway")]))
    # PCA, parallel analysis, on three random tables
    for t in range(3):
        cols = [[round(rnd.gauss(0, 1), 4) for _ in range(25)] for _ in range(5)]
        for r in range(25):  # some correlation between the first two variables
            cols[1][r] = round(cols[1][r] + 0.6 * cols[0][r], 4)
        spec, model = mv(cols, [f"V{j + 1}" for j in range(5)])
        cases.append(Case(f"pca_pa_{t}", [spec], [("PCA", catalog.build(catalog.by_key("pca"), {"method": "PARALLEL_ANALYSIS"},
                                                                         model), 0, "pca")]))
    return cases


def set_e() -> list[Case]:
    """Third audit (2026-12-15): rows without variation in multiple t tests, a zero expected count,
    the Anderson-Darling P of a two-point distribution, Kaplan-Meier medians at exactly 50 %, a
    constant column in a one-sample t test, P values outside [0, 1], the post tests of a two-way
    ANOVA without replicates; and, for the record, summary-data t tests and complete-row
    correlation of X with each Y."""
    from refract.model import templates

    cases: list[Case] = []
    rnd = random.Random(71)

    def col(*sets, fmt="y_single"):
        return TableSpec("C", "column", fmt, [DataSet(chr(65 + i), s if fmt != "y_single" else [s])
                                               for i, s in enumerate(sets)])

    def grouped(a_rows, b_rows):
        reps = len(a_rows[0])
        def subs(rows): return [[r[k] for r in rows] for k in range(reps)]
        return TableSpec("G", "grouped", "y_replicates", [DataSet("A", subs(a_rows)), DataSet("B", subs(b_rows))],
                         row_titles=[f"R{i}" for i in range(len(a_rows))], replicates=reps)

    def mt(test, mc="FDR", fdr="BENJAMINI_KRIEGER_YEKUTIELI"):
        c = catalog.build(catalog.by_key("multiple_t"), {"correction": mc})
        c["test"] = test
        c["multipleComparisons"]["fdr"]["test"] = fdr
        return c

    # multiple t tests: the auditor's two rows (one identical, one strong effect), then rows
    # without variation of every kind next to ordinary rows
    cases.append(Case("mt_audit", [grouped([(1, 1, 1), (1, 2, 3)], [(1, 1, 1), (100, 101, 104)])],
                      [("MULTIPLE_TWO_SAMPLE_TESTS", mt("MULTIPLE_PAIRED_TWO_SAMPLE_TESTS"), 0, "paired"),
                       ("MULTIPLE_TWO_SAMPLE_TESTS", mt("MULTIPLE_UNPAIRED_TWO_SAMPLE_EQUAL_SD_TESTS"), 0, "unpaired")]))
    a = [(1, 1, 1), (1, 2, 3), (2, 2, 2), (1, 2, 3), (3, 5, 4), (1, 2, 4), (10, 12, 11)]
    b = [(1, 1, 1), (100, 101, 104), (5, 5, 5), (2, 3, 4), (6, 9, 7), (2, 4, 8), (11, 12, 15)]
    an = []
    for test in ("MULTIPLE_UNPAIRED_TWO_SAMPLE_EQUAL_SD_TESTS", "MULTIPLE_UNPAIRED_TWO_SAMPLE_UNEQUAL_SD_TESTS",
                 "MULTIPLE_PAIRED_TWO_SAMPLE_TESTS", "MULTIPLE_RATIO_PAIRED_TWO_SAMPLE_TESTS"):
        an.append(("MULTIPLE_TWO_SAMPLE_TESTS", mt(test), 0, test.split("_", 1)[1][:24] + "_bky"))
    for fdr in ("BENJAMINI_HOCHBERG",):
        an.append(("MULTIPLE_TWO_SAMPLE_TESTS", mt("MULTIPLE_PAIRED_TWO_SAMPLE_TESTS", fdr=fdr), 0, "paired_bh"))
    an.append(("MULTIPLE_TWO_SAMPLE_TESTS", mt("MULTIPLE_PAIRED_TWO_SAMPLE_TESTS", "STATISTICAL"), 0, "paired_holm"))
    an.append(("MULTIPLE_TWO_SAMPLE_TESTS", mt("MULTIPLE_UNPAIRED_TWO_SAMPLE_EQUAL_SD_TESTS", "STATISTICAL"), 0,
               "unpaired_holm"))
    cases.append(Case("mt_sd0", [grouped(a, b)], an))

    # observed vs expected with a zero expected count
    def oe(obs, exp):
        c = catalog.build(catalog.by_key("observed_expected"), {"as": "COUNTS"})
        tot = sum(obs)
        c["calc"]["outcomes"] = [{"rowIdx": r + 1, "rowTitle": f"K{r + 1}", "observedCount": float(o),
                                  "expectedCount": float(e), "observedPercentage": 100 * o / tot,
                                  "expectedPercentage": 100 * e / tot} for r, (o, e) in enumerate(zip(obs, exp, strict=True))]
        return c
    for name, obs, exp in (("oe_pos_zero", [1, 99], [0, 100]), ("oe_zero_zero", [0, 60, 40], [0, 50, 50]),
                           ("oe_pos_zero3", [1, 59, 40], [0, 50, 50])):
        cases.append(Case(name, [TableSpec("C", "column", "y_single", [DataSet("O", [[float(v) for v in obs]])],
                                           row_titles=[f"K{r + 1}" for r in range(len(obs))])],
                          [("CHI2", oe(obs, exp), 0, "chi2")]))

    # Anderson-Darling only: two-point distributions and a skewed sample
    ad = catalog.build(catalog.by_key("normality"), {"dAgostinoPearson": False, "shaproWilks": False,
                                                     "kolmogorovSmirnov": False})
    for n in (2000, 3000):
        cases.append(Case(f"ad_01_{n}", [col([0.0, 1.0] * (n // 2))], [("NORMALITY_TESTS", ad, 0, "ad")]))
    skew = [round(rnd.expovariate(1) ** 3, 4) for _ in range(400)]
    two = [0.0] * 30 + [1.0] * 30
    cases.append(Case("ad_mid", [col(skew, two, [round(rnd.expovariate(1), 4) for _ in range(300)])],
                      [("NORMALITY_TESTS", ad, 0, "ad")]))
    # where Prism's P reaches 0: balanced 0/1 columns (A2 ~ 0.18 n), and one far outlier
    # (normal CDF of its z rounds to 1: A2 is not finite)
    curve = [[0.0, 1.0] * (n // 2) for n in (8, 12, 16, 20, 24, 30, 40, 50, 80, 120, 200, 400, 800, 860, 1000)]
    curve.append([round(rnd.gauss(0, 1), 4) for _ in range(99)] + [1e6])
    cases.append(Case("ad_curve", [col(*curve)], [("NORMALITY_TESTS", ad, 0, "ad")]))

    # Kaplan-Meier medians: N uncensored events at 1..N; S = 0.5 followed only by censored times
    sv = catalog.build(catalog.by_key("survival"), {})
    for n in (24, 28, 30, 40, 48, 50, 100):
        cases.append(Case(f"sv_{n}", [TableSpec("S", "survival", "y_single", [DataSet("G", [[1] * n])],
                                                x_title="Days", x_values=[float(v) for v in range(1, n + 1)])],
                          [("SURVIVAL", sv, 0, "sv")]))
    cases.append(Case("sv_tail_cens", [TableSpec("S", "survival", "y_single", [DataSet("G", [[1, 1, 0, 0]])],
                                                 x_title="Days", x_values=[1.0, 2.0, 3.0, 4.0])],
                      [("SURVIVAL", sv, 0, "sv")]))

    # one-sample t test of a constant column next to an ordinary one
    def os_(mu): return catalog.build(catalog.by_key("one_sample"), {"design": "ONE_SAMPLE_T_TEST", "mu": mu})
    cases.append(Case("os_const", [col([5.0, 5.0, 5.0], [1.2, 2.3, 3.1, 4.0])],
                      [("ONE_SAMPLE_TESTS", os_(0.0), 0, "mu0"), ("ONE_SAMPLE_TESTS", os_(5.0), 0, "mu5")]))

    # a stack of P values with values outside [0, 1]
    pv = []
    for m in ("BENJAMINI_HOCHBERG", "BONFERRONI_DUNN"):
        c = catalog.build(catalog.by_key("p_values"), {"method": m, "q": 5.0})
        pv.append(("MULTIPLE_COMPARISONS", c, 0, m))
    cases.append(Case("pv_out", [col([-0.1, 0.6, 1.1, 0.01, 0.02])], pv))

    # two-way ANOVA, one value per cell, interaction asked, every cell compared
    tw = catalog.build(catalog.by_key("two_way"), {"design": "ORDINARY_ANOVA", "interaction": True,
                                                   "compare": "COMPARE_CELLS", "test": "HOLM_SIDAK"})
    cases.append(Case("tw_norep_cells", [TableSpec("G", "grouped", "y_single", [DataSet("A", [[1.0, 2.0, 3.0, 4.0]]),
                                                                              DataSet("B", [[3.0, 4.0, 6.0, 5.0]])],
                                                   row_titles=["R1", "R2", "R3", "R4"])],
                      [("TWO_WAY_ANOVA", tw, 0, "tw")]))

    # for the record: t tests of Mean/SD/N tables
    tt = catalog.build(catalog.by_key("t_test"), {})
    sample = templates.make("grouped", "Summary", data_format="y_sd_n", sample=True)
    def num(s): return float(s) if s not in ("", None) else None
    sets = [DataSet(d.title, [[num(v) for v in sc] for sc in d.subcolumns]) for d in sample.datasets]
    rows = list(sample.row_titles.subcolumns[0])
    cases.append(Case("sum_grouped_sample", [TableSpec("G", "grouped", "y_sd_n", sets, row_titles=rows)],
                      [("T_TESTS_AND_NONPARAMETRIC", tt, 0, "t")]))
    changed = copy.deepcopy(sets)
    changed[0].subcolumns[0][1:] = [1000.0, 2000.0]
    cases.append(Case("sum_grouped_changed", [TableSpec("G", "grouped", "y_sd_n", changed, row_titles=rows)],
                      [("T_TESTS_AND_NONPARAMETRIC", tt, 0, "t")]))
    cases.append(Case("sum_col_blank_sd", [col([[10.0], [None], [10.0]], [[11.0], [1.0], [10.0]], fmt="y_sd_n")],
                      [("T_TESTS_AND_NONPARAMETRIC", tt, 0, "t")]))

    # for the record: X with each Y, only complete rows, two- and one-tailed
    corr = []
    for name, vals in (("two", {}), ("complete", {"complete": True}), ("complete_one", {"complete": True, "one_tailed": True}),
                       ("one", {"one_tailed": True})):
        corr.append(("CORRELATION", catalog.build(catalog.by_key("correlation"), vals), 0, name))
    cases.append(Case("corr_xy_complete", [TableSpec("XY", "xy", "y_single",
                                                     [DataSet("Y1", [[1.0, 2.0, 3.0, 6.0, 5.0, 4.0]]),
                                                      DataSet("Y2", [[None, 4.0, 5.0, 2.0, 1.0, 3.0]])],
                                                     x_title="X", x_values=[1.0, 2.0, 3.0, 4.0, 5.0, 6.0])], corr))
    return cases


def set_f() -> list[Case]:
    """Fourth audit (2026-12-15, second external review): identical decimals (0.1 x 3), a
    repeated-measures one-way ANOVA with a single common subject or constant differences, the AUC
    and smoothing of a Mean/SD/N XY table, a Mean/SD/N column table below a blank row, a negative
    observed count, a zero survival median, the conditions of three warnings (Fisher better than
    chi-square, log-rank needs two curves), the SE of an area, counts that are not counts; and,
    for the record: the X50 interval of a logistic fit, Cox regression with a third event code,
    AICc with no residual degrees of freedom, an
    excluded X value in linear regression and a transform. (Multivariable paired t tests are not
    computed by the trial Prism: E-extract.)"""
    from refract.model.document import DataSet as MDS
    from refract.model.document import DataTable

    cases: list[Case] = []

    def col(*sets, fmt="y_single"):
        return TableSpec("C", "column", fmt, [DataSet(chr(65 + i), s if fmt != "y_single" else [s])
                                               for i, s in enumerate(sets)])

    def grouped(a_rows, b_rows):
        reps = len(a_rows[0])
        def subs(rows): return [[r[k] for r in rows] for k in range(reps)]
        return TableSpec("G", "grouped", "y_replicates", [DataSet("A", subs(a_rows)), DataSet("B", subs(b_rows))],
                         row_titles=[f"R{i}" for i in range(len(a_rows))], replicates=reps)

    def tt(design): return catalog.build(catalog.by_key("t_test"), {"design": design})

    # F01: identical decimals
    os_ = catalog.build(catalog.by_key("one_sample"), {"design": "ONE_SAMPLE_T_TEST", "mu": 0.0})
    cases.append(Case("dec_one_sample", [col([0.1] * 3, [1.2, 2.3, 3.1, 4.0])], [("ONE_SAMPLE_TESTS", os_, 0, "mu0")]))
    cases.append(Case("dec_t", [col([0.1] * 3, [0.2] * 3)],
                      [("T_TESTS_AND_NONPARAMETRIC", tt(d), 0, d) for d in ("UNPAIRED_T_TEST", "WELCH_T_TEST", "PAIRED_T_TEST")]))
    mt = catalog.build(catalog.by_key("multiple_t"), {"correction": "FDR"})
    cases.append(Case("dec_mt", [grouped([(0.1,) * 3], [(0.2,) * 3]),
                                 grouped([(0.1,) * 3, (1.0, 2.0, 3.0)], [(0.2,) * 3, (2.0, 4.0, 5.0)])],
                      [("MULTIPLE_TWO_SAMPLE_TESTS", mt, 0, "one_row"), ("MULTIPLE_TWO_SAMPLE_TESTS", mt, 1, "two_rows")]))

    # F02: repeated-measures one-way, Holm-Sidak
    def rm(test, mc="STATISTICAL", compare="ALL_VS_ALL"):
        c = catalog.build(catalog.by_key("one_way"), {"design": "REPEATED_MEASURES_ANOVA", "test": test, "compare": compare})
        c["postTests"]["pairwiseTests"]["multipleComparisons"]["type"] = mc
        return c
    ow = rm("HOLM_SIDAK")
    more = [("ONE_WAY_ANOVA", rm("TUKEY"), 0, "tukey"), ("ONE_WAY_ANOVA", rm("BONFERRONI_SIDAK"), 0, "sidak"),
            ("ONE_WAY_ANOVA", rm("DUNNET", compare="CONTROL_VS_ALL"), 0, "dunnett"),
            ("ONE_WAY_ANOVA", rm("TUKEY", "FDR"), 0, "fdr"), ("ONE_WAY_ANOVA", rm("TUKEY", "NO_CORRECTION"), 0, "lsd")]
    cases.append(Case("rm_one_common", [col([1.0, None, None, 2.0, 3.0, 4.0], [10.0, 11.0, 12.0, None, None, None],
                                            [20.0, 22.0, 21.0, 19.0, 17.0, 16.0])], [("ONE_WAY_ANOVA", ow, 0, "rm"), *more]))
    cases.append(Case("rm_const_diff", [col([1.0, 2.0, 3.0, 4.0], [2.0, 3.0, 4.0, 5.0], [3.0, 6.0, 5.0, 1.0])],
                      [("ONE_WAY_ANOVA", ow, 0, "rm"), *more]))
    # a mixed model whose subject variance is estimated at zero, every pair testable
    cases.append(Case("rm_mixed_g0", [col([None, 14.4, 10.1, 8.8, 10.3, 9.0], [11.2, 11.3, 16.1, 12.0, 12.4, 13.3],
                                          [18.0, 13.6, 12.8, 18.9, 11.1, 13.3])], [("ONE_WAY_ANOVA", ow, 0, "rm")]))

    # F03: AUC and smoothing of a Mean/SD/N XY table
    xy = TableSpec("XY", "xy", "y_sd_n", [DataSet("A", [[1.0, 3.0, 1.0], [1.0] * 3, [10.0] * 3])],
                   x_title="X", x_values=[0.0, 1.0, 2.0])
    cases.append(Case("auc_sdn", [xy], [("AREA_UNDER_CURVE", catalog.build(catalog.by_key("auc"), {}), 0, "auc"),
                                        ("SMOOTH_CURVE", catalog.build(catalog.by_key("smooth"), {"what": "INTEGRAL", "smooth": False}),
                                         0, "integral")]))
    # the SE of the area: unequal SD / SEM and N, unequal X steps; replicates
    auc = catalog.build(catalog.by_key("auc"), {})
    for name, fmt in (("auc_sdn_var", "y_sd_n"), ("auc_sen_var", "y_se_n")):
        cases.append(Case(name, [TableSpec("XY", "xy", fmt, [DataSet("A", [[1.0, 3.0, 2.0, 0.5], [1.0, 2.0, 0.5, 1.5],
                                                                           [10.0, 5.0, 20.0, 4.0]])],
                                           x_title="X", x_values=[0.0, 1.0, 3.0, 4.0])], [("AREA_UNDER_CURVE", auc, 0, "auc")]))
    cases.append(Case("auc_reps", [TableSpec("XY", "xy", "y_replicates", [DataSet("A", [[1.0, 3.0, 1.0], [2.0, 5.0, 1.0],
                                                                                       [3.0, 4.0, 2.0]])],
                                             x_title="X", x_values=[0.0, 1.0, 2.0], replicates=3)],
                      [("AREA_UNDER_CURVE", auc, 0, "auc")]))

    # F16: Mean/SD/N column table, blank first row
    cases.append(Case("sdn_blank_first", [col([[None, 10.0], [None, 2.0], [None, 5.0]],
                                              [[None, 13.0], [None, 3.0], [None, 6.0]], fmt="y_sd_n")],
                      [("T_TESTS_AND_NONPARAMETRIC", tt("UNPAIRED_T_TEST"), 0, "t")]))

    # F11: a negative observed count
    m = DataTable("C", "column", "y_single", [MDS("O", [["-1", "10"]], uid="u0")], 2, sheet_uid="s0")
    for name, obs in (("oe_negative", [-1.0, 10.0]), ("oe_fraction", [1.5, 10.0]), ("oe_all_zero", [0.0, 0.0])):
        m = DataTable("C", "column", "y_single", [MDS("O", [[repr(v) for v in obs]], uid="u0")], 2, sheet_uid="s0")
        oe = catalog.build(catalog.by_key("observed_expected"), {"expected": "50,50"}, m, [0])
        cases.append(Case(name, [TableSpec("C", "column", "y_single", [DataSet("O", [obs])], row_titles=["K1", "K2"])],
                          [("CHI2", oe, 0, "chi2")]))

    # F19: a zero median; and when the log-rank warning appears
    sv = catalog.build(catalog.by_key("survival"), {})
    def surv(name, sets, x):
        cases.append(Case(name, [TableSpec("S", "survival", "y_single", [DataSet(f"G{i + 1}", [s]) for i, s in enumerate(sets)],
                                           x_title="Days", x_values=[float(v) for v in x])], [("SURVIVAL", sv, 0, "sv")]))
    surv("sv_zero_median", [[1, 1, 1, None, None, None], [None, None, None, 1, 1, 1]], [0, 0, 2, 1, 2, 3])
    surv("sv_one_and_empty", [[1, 1, 0, 1], [None] * 4], [1, 2, 3, 4])
    surv("sv_one_censored_only", [[1, 1, 0, 1, None, None], [None] * 4 + [0, 0]], [1, 2, 3, 4, 5, 6])
    surv("sv_negative_time", [[1, 1, 1, 1, None, None], [None, None, 1, 0, 1, 1]], [-1, 1, 2, 3, 2, 4])
    surv("sv_negative_blank", [[None, 1, 1, 1, None, None], [None, None, 1, 0, 1, 1]], [-1, 1, 2, 3, 2, 4])

    # Fisher better than chi-square: expected counts around 5, a 2 x 3 table
    ct = catalog.by_key("contingency")
    for name, rows in (("ct_big", [[20, 30], [25, 25]]), ("ct_exp45", [[3, 7], [6, 4]]), ("ct_exp52", [[8, 2], [5, 10]]),
                       ("ct_exp6", [[9, 3], [3, 9]]), ("ct_2x3_small", [[2, 3, 4], [4, 1, 3]]),
                       ("ct_2x3_big", [[20, 30, 40], [40, 10, 30]])):
        sets = [DataSet(f"O{c + 1}", [[float(r[c]) for r in rows]]) for c in range(len(rows[0]))]
        cases.append(Case(name, [TableSpec("CT", "contingency", "y_single", sets, row_titles=["G1", "G2"])],
                          [("CONTINGENCY_TABLE", catalog.build(ct, {"method": "CHI_SQUARE_TEST"}), 0, "chi2")]))

    # for the record (F08): the X50 interval of a simple logistic fit
    y = [1, 1, 0, 0, 0, 1, 1, 0, 1, 1, 0, 0]
    cases.append(Case("logistic_x50", [TableSpec("XY", "xy", "y_single", [DataSet("Y", [[float(v) for v in y]])],
                                                 x_title="X", x_values=[float(i // 2) for i in range(12)])],
                      [("SIMPLE_LOGISTIC_REGRESSION", catalog.build(catalog.by_key("logistic"), {}), 0, "logistic")]))
    # (F09) Cox regression with event codes 0, 1 and 2, in two row orders
    data = [list(range(1, 13)), [1, 0, 0, 1, 0, 0, 1, 1, 0, 1, 1, 2], [0, 1] * 6]
    for name, order in (("cox_codes", list(range(12))), ("cox_codes_swap", [1, 0, *range(2, 12)])):
        spec, model = _mv([[float(c[i]) for i in order] for c in data], ["Time", "Event", "X"])
        cases.append(Case(name, [spec], [("MULTIPLE_COX_REGRESSION", catalog.build(catalog.by_key("cox"), {"time": 0, "event": 1},
                                                                                     model), 0, "cox")]))
    # (F17, F04: multivariable paired t tests are not computed by the trial Prism, E-extract)
    # (F18) AICc with n <= k + 1
    for name, key, ys in (("mvlin_n4", "mv_linear", [2, 5, 1, 2]), ("mvlog_n3", "mv_logistic", [0, 1, 0])):
        spec, model = _mv([[float(v) for v in ys], [float(i) for i in range(len(ys))]], ["Y", "X"])
        cls = catalog.by_key(key).analysis_class
        cases.append(Case(name, [spec], [(cls, catalog.build(catalog.by_key(key), {"y": 0}, model), 0, key)]))
    # (F06) X = 100 excluded: linear regression and Y*X
    cases.append(Case("x_excluded", [TableSpec("XY", "xy", "y_single", [DataSet("Y", [[2.0, 3.0, 4.0]])],
                                               x_title="X", x_values=[1.0, 100.0, 3.0])],
                      [("SIMPLE_LINEAR_REGRESSION", catalog.build(catalog.by_key("linear"), {}), 0, "lin"),
                       ("TRNSFORM", catalog.build(catalog.by_key("transform"), {"y": "Y*X"}), 0, "yx")],
                      excluded=[(0, -1, 0, 1)]))
    return cases


def set_g() -> list[Case]:
    """Fifth audit (2026-12-15, third external review): identical columns in a repeated-measures
    one-way ANOVA (every paired difference 0), data on a large baseline (t test, Spearman, linear
    regression), groups without spread in an ordinary one-way ANOVA, a zero slope, Holm-Sidak of a
    tiny P value, one category in observed vs expected, a negative SD or a fractional N, a
    correlation matrix without complete rows or of Mean/SD/N data; and, for the record: the AUC of a
    descending X, an empty Y column next to a curve (AUC, nonlinear fit), the X50 interval of an
    unbalanced logistic fit, separation in logistic regression."""
    from refract.model.document import DataSet as MDS
    from refract.model.document import DataTable

    cases: list[Case] = []
    big = 10.0 ** 13

    def col(*sets, fmt="y_single", rows=None):
        return TableSpec("C", "column", fmt, [DataSet(chr(65 + i), s if fmt != "y_single" else [s])
                                               for i, s in enumerate(sets)], row_titles=rows)

    def xy(x, *ys, fmt="y_single"):
        return TableSpec("XY", "xy", fmt, [DataSet(chr(65 + i) if fmt == "y_single" else "A", y if fmt != "y_single" else [y])
                                           for i, y in enumerate(ys)], x_title="X", x_values=[float(v) for v in x])

    def tt(design): return catalog.build(catalog.by_key("t_test"), {"design": design})

    # G01: A = B, every paired difference 0
    def rm(test):
        return catalog.build(catalog.by_key("one_way"), {"design": "REPEATED_MEASURES_ANOVA", "test": test})
    cases.append(Case("rm_identical", [col([1.0, 2.0, 3.0, 4.0], [1.0, 2.0, 3.0, 4.0], [3.0, 6.0, 5.0, 1.0])],
                      [("ONE_WAY_ANOVA", rm(t), 0, t.lower()) for t in ("HOLM_SIDAK", "TUKEY", "FDR", "FISHER_LSD")]))
    cases.append(Case("rm_identical_more", [col([1.0, 2.0, 3.0, 4.0], [1.0, 2.0, 3.0, 4.0], [3.0, 6.0, 5.0, 1.0])],
                      [("ONE_WAY_ANOVA", rm("BONFERRONI_SIDAK"), 0, "sidak"),
                       ("ONE_WAY_ANOVA", catalog.build(catalog.by_key("one_way"), {
                           "design": "REPEATED_MEASURES_ANOVA", "test": "DUNNET", "compare": "CONTROL_VS_ALL"}), 0, "dunnett")]))
    # G02: an unpaired t test on a large baseline
    a, b = [-5.0, 0.0, 5.0], [4.0, 10.0, 16.0]
    for name, off in (("t_shift0", 0.0), ("t_shift13", big)):
        cases.append(Case(name, [col([v + off for v in a], [v + off for v in b])],
                          [("T_TESTS_AND_NONPARAMETRIC", tt(d), 0, d) for d in ("UNPAIRED_T_TEST", "WELCH_T_TEST")]))
    # G13: Spearman, X on a large baseline; G14: linear regression, Y on a large baseline
    cases.append(Case("spearman_big_x", [xy([big + i for i in range(20)], [float(19 - i) for i in range(20)])],
                      [("CORRELATION", catalog.build(catalog.by_key("correlation"), {"design": d}), 0, d)
                       for d in ("NONPARAMETRIC", "PARAMETRIC")]))
    lin = catalog.build(catalog.by_key("linear"), {})
    cases.append(Case("lin_big_y", [xy(range(1, 7), [big + v for v in (0, 1, 2, 0, 1, 2)])],
                      [("SIMPLE_LINEAR_REGRESSION", lin, 0, "lin")]))
    # G22: ordinary one-way, groups without spread
    for name, k in (("ow_const_int", 1.0), ("ow_const_dec", 0.1)):
        cases.append(Case(name, [col([k] * 3, [2 * k] * 3, [3 * k] * 3)],
                          [("ONE_WAY_ANOVA", catalog.build(catalog.by_key("one_way"), {}), 0, "ow")]))
    # G23: slope exactly 0
    cases.append(Case("lin_zero_slope", [xy(range(5), [1.0, 2.0, 3.0, 2.0, 1.0])],
                      [("SIMPLE_LINEAR_REGRESSION", lin, 0, "lin")]))
    # G19: Holm-Sidak of 1e-20
    cases.append(Case("pv_tiny", [col([1e-20, 0.5])],
                      [("MULTIPLE_COMPARISONS", catalog.build(catalog.by_key("p_values"), {"method": m}), 0, m)
                       for m in ("HOLM_SIDAK", "BONFERRONI_SIDAK")]))
    # G20: one category
    m = DataTable("C", "column", "y_single", [MDS("O", [["100"]], uid="u0")], 1, sheet_uid="s0")
    cases.append(Case("oe_one", [col([100.0], rows=["K1"])],
                      [("CHI2", catalog.build(catalog.by_key("observed_expected"), {"expected": "100"}, m, [0]), 0, "chi2")]))
    # G21: Mean/SD/N with a negative SD, a fractional N
    for name, sd, n in (("sdn_neg_sd", -1.0, 10.0), ("sdn_frac_n", 1.0, 2.5)):
        cases.append(Case(name, [col([[1.0], [sd], [n]], [[4.0], [1.0], [10.0]], fmt="y_sd_n")],
                          [("T_TESTS_AND_NONPARAMETRIC", tt(d), 0, d) for d in ("UNPAIRED_T_TEST", "WELCH_T_TEST")]))
    for name, n in (("sdn_n_2p4", 2.4), ("sdn_n_1p5", 1.5), ("sdn_n_0p4", 0.4)):
        cases.append(Case(name, [col([[1.0], [1.0], [n]], [[4.0], [1.0], [10.0]], fmt="y_sd_n")],
                          [("T_TESTS_AND_NONPARAMETRIC", tt("UNPAIRED_T_TEST"), 0, "t")]))
    # G18: Q outside (0, 100) % (catalog.build refuses it: set in the parameters directly)
    def bh(q):
        c = catalog.build(catalog.by_key("p_values"), {"method": "BENJAMINI_HOCHBERG", "q": 5.0})
        c["multipleComparisons"]["fdr"]["options"]["discoveryLevel"] = q
        return c
    cases.append(Case("pv_q", [col([0.4, 0.8, 0.01])],
                      [("MULTIPLE_COMPARISONS", bh(q), 0, f"q{q:g}") for q in (150.0, 100.0, 0.0, -5.0, 99.0)]))
    # G16: no complete row
    cm = catalog.by_key("corr_matrix")
    cases.append(Case("cm_no_rows", [col([None, 2.0, 3.0, 4.0], [1.0, None, None, None], [1.0, 3.0, 2.0, 5.0])],
                      [("CORRELATION", catalog.build(cm, {"complete": True}, None, [0, 1, 2]), 0, "complete"),
                       ("CORRELATION", catalog.build(cm, {}, None, [0, 1, 2]), 0, "pairwise")]))
    for name, b in (("cm_one_row", [1.0, None, None, None]), ("cm_two_rows", [None, 1.0, 5.0, None])):
        cases.append(Case(name, [col([1.0, 2.0, 3.0, 4.0], b, [1.0, 3.0, 2.0, 5.0])],
                          [("CORRELATION", catalog.build(cm, {"complete": True}, None, [0, 1, 2]), 0, "complete")]))
    # G15: grouped Mean/SD/N, identical means, different N
    sets = [DataSet("A", [[1.0, 2.0, 3.0, 4.0], [1.0] * 4, [100.0, 5.0, 5.0, 5.0]]),
            DataSet("B", [[1.0, 2.0, 3.0, 4.0], [1.0] * 4, [5.0, 5.0, 5.0, 100.0]]),
            DataSet("C", [[2.0, 1.0, 4.0, 3.0], [2.0] * 4, [10.0] * 4])]
    cases.append(Case("cm_sdn", [TableSpec("G", "grouped", "y_sd_n", sets, row_titles=["R1", "R2", "R3", "R4"])],
                      [("CORRELATION", catalog.build(cm, {}, None, [0, 1, 2]), 0, "pearson"),
                       ("CORRELATION", catalog.build(cm, {"design": "NONPARAMETRIC"}, None, [0, 1, 2]), 0, "spearman")]))

    # for the record (G03): AUC of a Mean/SD/N table with X descending, and ascending
    auc = catalog.build(catalog.by_key("auc"), {})
    for name, x in (("auc_sdn_desc", [2, 1, 0]), ("auc_sdn_asc", [0, 1, 2])):
        cases.append(Case(name, [xy(x, [[1.0, 3.0, 1.0], [1.0] * 3, [10.0] * 3], fmt="y_sd_n")],
                          [("AREA_UNDER_CURVE", auc, 0, "auc")]))
    # (G17) AUC with an empty Y column
    cases.append(Case("auc_empty_y", [xy(range(3), [1.0, 3.0, 1.0], [None] * 3)], [("AREA_UNDER_CURVE", auc, 0, "auc")]))
    # (G25) logistic, events only at X = 1 and 2
    lg = catalog.build(catalog.by_key("logistic"), {})
    cases.append(Case("logistic_unbal", [xy(range(10), [0.0, 1.0, 1.0] + [0.0] * 7)],
                      [("SIMPLE_LOGISTIC_REGRESSION", lg, 0, "logistic")]))
    # (G26) quasi-complete separation (simple), complete separation (multiple)
    cases.append(Case("logistic_quasi", [xy([0, 1, 2, 2, 3, 4], [0.0, 0.0, 0.0, 1.0, 1.0, 1.0])],
                      [("SIMPLE_LOGISTIC_REGRESSION", lg, 0, "logistic")]))
    spec, model = _mv([[0.0, 0.0, 0.0, 1.0, 1.0, 1.0], [float(i) for i in range(6)]], ["Y", "X"])
    cases.append(Case("mvlog_sep", [spec], [("MULTIPLE_LOGISTIC_REGRESSION",
                                             catalog.build(catalog.by_key("mv_logistic"), {"y": 0}, model), 0, "mvlog")]))
    # (G27) nonlinear fit with an empty Y column
    y = [1.0, 1.3, 2.0, 3.0, 5.0, 6.0, 6.5, 7.0]
    nl = catalog.by_key("nonlinear")
    for eq in ("line", "log_4p"):
        cases.append(Case(f"nl_empty_{eq}", [xy(range(8), y, [None] * 8)],
                          [("NONLINEAR_REGRESSION", catalog.build(nl, {"equation": eq}, None, [0, 1]), 0, "both"),
                           ("NONLINEAR_REGRESSION", catalog.build(nl, {"equation": eq}, None, [0]), 0, "first")]))
    return cases


SETS = {"a": set_a, "b": set_b, "c": set_c, "d": set_d, "e": set_e, "f": set_f, "g": set_g}


def statuses(d, path: str = "") -> dict[str, str]:
    """The status strings of a results tree ("status", "error" keys), keyed by path as INP.leaves."""
    out: dict[str, str] = {}
    if isinstance(d, dict):
        for k, v in d.items():
            if (k == "id" and path) or str(k).startswith("_"):
                continue
            if isinstance(v, dict) and "value" in v and isinstance(v.get("id"), dict):
                sig = INP._sig(v["id"])
                if not sig:  # an entry with an empty identity (a fit's parameter per data set): no level,
                    out.update(statuses(v["value"], path))  # as in INP.leaves
                    continue
                k, v = sig, v["value"]
            p = f"{path}/{k}" if path else str(k)
            if k in ("status", "error") and isinstance(v, str):
                out[p] = v
            else:
                out.update(statuses(v, p))
    return out


def _diff(p, stored, ours):
    return type("D", (), {"path": p, "stored": stored, "ours": ours, "agrees": False})()


def _known(fragment: str, title: str, path: str) -> bool:
    """A KNOWN_FIELDS entry: a path fragment, or "analysis title|path fragment"."""
    if "|" in fragment:
        t, fragment = fragment.split("|", 1)
        if t != title:
            return False
    return fragment in path


def differences(path: str, known: tuple[str, ...] = ()) -> list[tuple[str, int, list]]:
    """Per analysis of a document Prism saved: (title, fields compared, fields that differ). The
    fields are the numbers Prism stored, the status strings (the analysis's and each test's) and
    the analysis's list of warnings;
    known: path fragments of accepted differences (KNOWN_FIELDS)."""
    proj = open_document(path)
    out = []
    for a in proj.analyses:
        stored = a.results.get("content", a.results)
        try:
            ours = INP.recompute(proj, a)
        except Exception as e:  # noqa: BLE001 - reported as a difference
            out.append((a.title, 0, [_diff("(Refract)", "a result", f"{type(e).__name__}: {e}")]))
            continue
        diffs = [d for d in INP.compare(stored, ours) if "descriptiveStatistics" not in d.path]
        mine = statuses(ours)
        st = [(p, s, mine.get(p)) for p, s in statuses(stored).items() if "descriptiveStatistics" not in p]
        bad = [d for d in diffs if not d.agrees and d.stored is not None] + [_diff(p, s, o) for p, s, o in st if s != o]
        theirs, mine_w = (sorted((r.get("status") or {}).get("warning") or []) if isinstance(r.get("status"), dict)
                          else [] for r in (stored, ours))
        if (a.parameters.get("content") or {}).get("postTests", {}).get("type") == "NO_TESTS":
            # Prism rewrites the post tests it disables to NO_TESTS when it saves (E-audit4): the saved
            # parameters no longer ask for them, so POSTTEST_DISABLED cannot be recomputed from them
            theirs = [w for w in theirs if w != "POSTTEST_DISABLED"]
        if theirs != mine_w:
            bad.append(_diff("status/warning", theirs, mine_w))
        bad = [d for d in bad if not any(_known(k, a.title, d.path) for k in known)]
        out.append((a.title, len(diffs) + len(st) + 1, bad))
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("out")
    ap.add_argument("--sets", default="abc")
    ap.add_argument("--reuse", action="store_true", help="compare the documents Prism saved earlier")
    ap.add_argument("--timeout", type=float, default=45)
    a = ap.parse_args()
    warnings.simplefilter("ignore")
    for key in a.sets:
        cases = SETS[key]()
        d = os.path.join(a.out, key)
        if not a.reuse:
            run(cases, d, timeout=a.timeout)
        for c in cases:
            path = os.path.join(d, "prism", c.name, "resaved.prism")
            if not os.path.exists(path):
                print(f"{key}/{c.name}: no document from Prism")
                continue
            for title, n, bad in differences(path, KNOWN_FIELDS.get((key, c.name), ())):
                note = "  (known)" if (key, c.name) in KNOWN and bad else ""
                print(f"{key}/{c.name}/{title}: {n} fields, {len(bad)} differ{note}")
                for b in bad[:4]:
                    print(f"     {re.sub(chr(92) + 'd+', '#', b.path)}: Prism {b.stored}, Refract {b.ours}")


if __name__ == "__main__":
    main()
