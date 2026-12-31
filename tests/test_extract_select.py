"""Extract and rearrange to XY and contingency tables, and the row conditions of Select and transform."""

import pytest

from refract.model.document import DataSet, DataTable
from refract.stats import catalog
from refract.stats import inputs as INP
from refract.stats import transforms as TR

COLS = {"Y": ["5.5", "5.5", "3", "", "9"], "X": ["2", "2", "1", "1", "3"], "Sex": ["M", "M", "F", "F", ""], "Dose": ["10", "2", "2", "10", "2"]}


def _table(cols=None):
    sets = [DataSet(n, [v], uid=n) for n, v in (cols or COLS).items()]
    return DataTable("MV", "multivariable", "y_single", sets, 5, sheet_uid="s0")


def _run(key, **values):
    choice, t = catalog.by_key(key), _table()
    content = catalog.build(choice, {**catalog.initial(choice), **values}, t, [0, 1, 2, 3])
    out = INP.run(choice.analysis_class, content, t)
    back = catalog.options_of(choice, content)
    return out, back


def _columns(out):
    t = out["_tables"]["Result"]
    return t["columns"], [list(c) for c in zip(*t["rows"], strict=True)], t["row_titles"]


def test_xy_keeps_values_that_repeat():
    out, back = _run("extract", fmt="XY", y=0, x=1, by_group=True, cols=2)
    assert (back["fmt"], back["y"], back["x"], back["by_group"], back["cols"]) == ("XY", 0, 1, True, 2)
    names, cols, _ = _columns(out)
    assert cols[0] == [1.0, 2.0]  # X = 3 has no group
    m = [v for n, c in zip(names, cols, strict=True) if n.startswith("M") for v in c if v is not None]
    f = [v for n, c in zip(names, cols, strict=True) if n.startswith("F") for v in c if v is not None]
    assert m == [5.5, 5.5] and f == [3.0]  # Prism's own table would keep one 5.5
    assert out["status"]["warning"] == ["OVERLAPPING_VALUES"]


def test_xy_without_groups_and_with_text():
    out, back = _run("extract", fmt="XY", y=0, x=1)
    assert back["by_group"] is False and _columns(out)[1][0] == [1.0, 2.0, 3.0]
    with pytest.raises(ValueError, match="must be numbers"):
        _run("extract", fmt="XY", y=0, x=2)


def test_contingency_counts_and_orders_numbers():
    out, back = _run("extract", fmt="CONTINGENCY", rows=3, cols=2)
    assert (back["rows"], back["cols"]) == (3, 2)
    names, cols, rows = _columns(out)
    assert names == ["M", "F"] and rows == ["2", "10"] and cols == [[1.0, 1.0], [1.0, 1.0]]


@pytest.mark.parametrize("where, kept", [
    ("A > 4", [5.5, 5.5, 9.0]), ("A >= 9", [9.0]), ("A < 5.5", [3.0]), ("A <= 5.5", [5.5, 5.5, 3.0]), ("A = 5.5", [5.5, 5.5]),
    ("A <> 5.5", [3.0, 9.0]), ("A > D", [5.5, 3.0, 9.0]), ("A < D", [5.5]), ("a>4; D = 2", [5.5, 9.0]), ("A*2 > D+5; B<3", [5.5]),
])
def test_row_conditions(where, kept):
    out, back = _run("select", defs="A", where=where)
    assert _columns(out)[1] == [kept]
    assert back["defs"] == "A"  # the entries only a condition tests are not new variables
    again, _ = _run("select", defs="A", where=back["where"])
    assert again == out


def test_only_prisms_known_comparisons_are_written():
    choice = catalog.by_key("select")
    c = catalog.build(choice, {**catalog.initial(choice), "where": "A<1; A<=B; A=2; A<>B; A>B; A>=3"}, _table(), [0])
    assert {f["logic"] for f in c["rowFilters"]["variableValue"]} == {">", ">="} and c["rowFilters"]["variableVariable"] == []
    assert all(not e["enabled"] for e in c["transforms"][4:])


@pytest.mark.parametrize("bad", ["A", "A >", "A > B > C", "Q > 2", "A ~ 2", "A > (2"])
def test_a_condition_that_cannot_be_read_is_refused(bad):
    with pytest.raises(ValueError, match="rows to keep"):
        _run("select", where=bad)


def test_definitions_may_hold_commas():
    assert TR.split_definitions('A, if(B>1, "x, y", 0), log(C)') == ["A", ' if(B>1, "x, y", 0)', " log(C)"]
    out, back = _run("select", defs="if(A>4, 1, 0)")
    assert _columns(out)[1][0][:3] == [1.0, 1.0, 0.0] and back["defs"] == "if(A>4, 1, 0)"


def test_a_definition_may_give_texts():
    """IF(...) of texts makes a categorical variable, as in Prism's own sample; a text in a sum has no value."""
    t = {"sets": [{"title": "Age", "subs": [[41.0, 58.0, None]]}], "x": None, "rows": None}

    def run(definition):
        return TR.select_transform({"transforms": [{"title": "T", "definition": definition, "enabled": True}]}, t)

    assert run('IF(A>50, "older", "younger")')["sets"][0]["subs"][0][:2] == ["younger", "older"]
    with pytest.raises(ValueError, match="text"):
        run('IF(A>50, "older", "younger") * 2')
