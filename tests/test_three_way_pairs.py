"""The two comparisons of a three-way ANOVA whose pairs are given: cells that differ in one factor, and the rows
within each data set."""

import math
import os

import pytest

from refract.model.document import DataSet, DataTable
from refract.stats import catalog as C
from refract.stats import inputs as INP
from refract.stats.three_way_compare import GIVEN

ONE_FACTOR, ROWS = GIVEN


def _table(rows=2):
    base = [[0.0, 10.0, 20.0, 31.0], [3.0, 13.5, 24.0, 30.0], [5.0, 9.0, 21.0, 33.0]][:rows]
    sets = [DataSet(f"S{j}", [[str(r[j] + e) for r in base] for e in (-0.5, 0.7)]) for j in range(4)]
    return DataTable("T", "grouped", "y_replicates", sets, rows, replicates=2)


def _run(t, **options):
    c = C.by_key("three_way")
    content = C.build(c, {**C.initial(c, t), **options}, t)
    return INP.run("THREE_WAY_ANOVA", content, t, None), content


def _pairs(mc):
    def cell(i):
        return i["row"]["idx"], i["col"]["idx"]

    return {(cell(a["id"]), cell(b["id"])): b["value"] for a in mc["tests"].values() for b in a["value"].values()}


@pytest.mark.parametrize(("compare", "n"), [(ONE_FACTOR, 12), (ROWS, 4)])
def test_the_pairs(compare, n):
    out, content = _run(_table(), compare=compare, test="BONFERRONI_DUNN")
    assert content["postTests"]["pairwiseTests"]["pairwiseDesign"]["type"] == "UNKNOWN"  # as Prism writes it
    found = _pairs(out["ordinaryAnovaModel"]["multipleComparisons"])
    assert len(found) == n
    for (r1, c1), (r2, c2) in found:
        assert (r1 != r2) + (c1 // 2 != c2 // 2) + (c1 % 2 != c2 % 2) == 1 and (compare == ONE_FACTOR or c1 == c2)
    every = _pairs(_run(_table(), compare="COMPARE_CELLS", test="FISHER_LSD")[0]["ordinaryAnovaModel"]["multipleComparisons"])
    for k, t in found.items():  # the same tests, corrected for this many
        assert t["pValueAdjusted"]["value"] == pytest.approx(min(1.0, n * every[k]["pValueIndividual"]["value"]), rel=1e-9)


def test_their_choice_is_read_back_and_needs_two_rows():
    c = C.by_key("three_way")
    _, content = _run(_table(), compare=ROWS)
    assert C.options_of(c, content)["compare"] == ROWS
    assert "TUKEY" not in C.post_tests("THREE_WAY_ANOVA", "ORDINARY_ANOVA", ROWS)
    with pytest.raises(ValueError, match="two rows"):
        _run(_table(3), compare=ROWS)


@pytest.mark.parametrize("name", ["two_a", "two_b"])
def test_as_prism_computes_them(name):
    path = f"corpus/auto/three_way/{name}.prism"
    if not os.path.exists(path):
        pytest.skip("local sample")
    from refract.render import qt
    from refract.ui.document import Document

    qt.ensure_app()
    d = Document.open(path)
    done = 0
    for a in d.project.analyses:
        if a.analysis_class != "THREE_WAY_ANOVA":
            continue
        ours, theirs = (_pairs(r["ordinaryAnovaModel"]["multipleComparisons"]) for r in (d.results(a), a.results["content"]))
        assert ours.keys() == theirs.keys() and len(ours) in (4, 12)
        for k, t in theirs.items():
            for key in ("meansDifference", "meansDifferenceSE", "statistic", "df"):
                assert math.isclose(ours[k][key], t[key], rel_tol=1e-9), (k, key)
            assert math.isclose(ours[k]["pValueAdjusted"]["value"], t["pValueAdjusted"]["value"], rel_tol=1e-7)
            assert math.isclose(ours[k]["meansDifferenceCI"]["lower"], t["meansDifferenceCI"]["lower"], rel_tol=1e-7)
        done += 1
    assert done
