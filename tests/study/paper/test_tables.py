from study.paper.tables import esc, longtable, mono, num, p_value, tabular


def test_latex_special_characters_are_escaped_in_measure_names():
    assert mono("TD_P_PTree") == r"\texttt{TD\_P\_PTree}"
    assert esc("50% & #1") == r"50\% \& \#1"


def test_numbers_are_formatted_and_missing_values_become_dashes():
    assert num(0.67449) == "0.674" and num(None) == "--" and num(float("nan")) == "--"
    assert p_value(0.0004) == "<0.001" and p_value(0.0496) == "0.050"


def test_tables_are_booktabs_tabulars_with_one_line_per_row():
    table = tabular(["a", "b"], [["1", "2"], ["3", "4"]], "lr")
    assert table.count(r"\\") == 3 and r"\toprule" in table and r"\bottomrule" in table
    assert r"\endhead" in longtable(["a"], [["1"]], "l")
