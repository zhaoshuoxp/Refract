"""Prism's answers to the questions an audit of the statistics left open
(Prism = oracle, tools/stats_oracle.py): three sets of generated documents.

  a  exact or approximate rank tests at large n; repeated measures with groups
     of unequal size; an empty row and an empty data set; FDR after multiple
     t tests with the dialog's default Q
  b  the limits of the exact Wilcoxon and Mann-Whitney P; unequal-group
     repeated-measures designs with their post tests
  c  zeros in the Wilcoxon tests; what Prism reports for data no test can be
     computed from (no variation, one value, two XY pairs, an all-zero row)

Usage: .venv/bin/python -I tools/audit_parity.py <out_dir> [--sets abc] [--reuse] [--timeout 45]

Writes <out_dir>/<set>/prism/<case>/resaved.prism (read by
tests/test_audit_stats.py when <out_dir> is corpus/auto/audit1) and prints,
per analysis, how many numeric fields of Prism's results Refract reproduces.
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
         # E-audit3, for the record: Prism t-tests the row means of a multi-row Mean/SD/N table (with the
         # warning MEAN_VALUES_ANALYZED), and a blank SD gives t = 0, P = 1, SE +inf; Refract does neither
         ("e", "sum_grouped_sample"), ("e", "sum_grouped_changed"), ("e", "sum_col_blank_sd")}
# Accepted differences in single fields: (set, case) -> path fragments
KNOWN_FIELDS = {
    # the status strings only (every number agrees): a Mann-Whitney test of two constant groups is
    # EQUAL_VALUES, the variance test of one value against three UNKNOWN, a perfect line PERFECT_LINE
    ("c", "t_const"): ("mannWhitneyTest/status",),
    ("c", "t_single"): ("varianceTest/status",),
    ("c", "xy_line"): ("pearsonTestModel/col-1/col0/status",),
    # Refract has no compact letter display for a two-way comparison of every cell
    ("e", "tw_norep_cells"): ("compactLetterDisplay",),
    # X with each Y: Prism halves P for one tail (E-audit3); Refract reports the two-tailed P
    ("e", "corr_xy_complete"): ("pearsonTestModel/col-1/col0/pValue", "pearsonTestModel/col-1/col1/pValue"),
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


def set_d() -> list[Case]:
    """Second audit (2026-12-15): what Prism does with an empty data set in survival, an empty cell
    in three-way ANOVA, blank replicate columns, X in mol/L in a nonlinear fit, Breslow ties in Cox
    regression, Dunnett after a multifactor ANOVA of groups of unequal size, and which simulated
    eigenvalue parallel analysis compares with."""
    from refract.model.document import DataSet as MDS
    from refract.model.document import DataTable

    cases: list[Case] = []
    rnd = random.Random(53)

    def mv(cols: list[list], titles: list[str]) -> tuple[TableSpec, DataTable]:
        n = max(len(c) for c in cols)
        spec = TableSpec("MV", "multivariable", "y_single", [DataSet(t, [c]) for t, c in zip(titles, cols, strict=True)])
        text = [["" if v is None else (v if isinstance(v, str) else repr(float(v))) for v in c] + [""] * (n - len(c))
                for c in cols]
        model = DataTable("MV", "multivariable", "y_single", [MDS(t, [c], uid=f"u{i}") for i, (t, c) in
                                                               enumerate(zip(titles, text, strict=True))], n, sheet_uid="s0")
        return spec, model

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


SETS = {"a": set_a, "b": set_b, "c": set_c, "d": set_d, "e": set_e}


def statuses(d, path: str = "") -> dict[str, str]:
    """The status strings of a results tree ("status", "error" keys), keyed by path as INP.leaves."""
    out: dict[str, str] = {}
    if isinstance(d, dict):
        for k, v in d.items():
            if (k == "id" and path) or str(k).startswith("_"):
                continue
            if isinstance(v, dict) and "value" in v and isinstance(v.get("id"), dict):
                k, v = INP._sig(v["id"]) or k, v["value"]
            p = f"{path}/{k}" if path else str(k)
            if k in ("status", "error") and isinstance(v, str):
                out[p] = v
            else:
                out.update(statuses(v, p))
    return out


def _diff(p, stored, ours):
    return type("D", (), {"path": p, "stored": stored, "ours": ours, "agrees": False})()


def differences(path: str, known: tuple[str, ...] = ()) -> list[tuple[str, int, list]]:
    """Per analysis of a document Prism saved: (title, fields compared, fields that differ). The
    fields are the numbers Prism stored and the status strings (the analysis's and each test's);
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
        bad = [d for d in bad if not any(k in d.path for k in known)]
        out.append((a.title, len(diffs) + len(st), bad))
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
