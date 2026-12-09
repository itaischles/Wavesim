"""The SPICE-subset netlist parser behind chained simulations.

Locks in what :mod:`wavesim_solver.netlist` reads (R/L/C, wires as shared
node names, comments, continuations, includes, SPICE values), and that
everything else is kept as an unsupported line or a problem, with its file and
line, rather than silently dropped.
"""
import pytest

from wavesim_solver.netlist import (
    components, dangling_nodes, parse_netlist, parse_netlist_file, parse_value)


@pytest.mark.parametrize("token, value", [
    ("50", 50.0), ("4.7k", 4700.0), ("1meg", 1e6), ("1MEG", 1e6),
    ("2m", 2e-3), ("10pF", 10e-12), ("3n", 3e-9), ("1.5u", 1.5e-6),
    ("1kohm", 1e3), ("1e-12", 1e-12), (".5", 0.5), ("2mil", 50.8e-6),
    ("1g", 1e9), ("1t", 1e12), ("1f", 1e-15),
])
def test_values(token, value):
    assert parse_value(token) == pytest.approx(value, rel=1e-12)


def test_value_must_start_with_a_number():
    with pytest.raises(ValueError):
        parse_value("k10")


def test_deck_title_comments_and_continuation():
    net = parse_netlist(
        "R1 not an element, the title\n"
        "* a comment\n"
        "\n"
        "Rload A b 50 ; inline comment\n"
        "L1 b c\n"
        "+ 10n $ trailing\n"
        "C1 c 0 1p\n"
        ".end\n"
        "R9 x y 1\n")
    assert net.title == "R1 not an element, the title"
    assert [(e.kind, e.name, e.nodes, e.value) for e in net.elements] == [
        ("R", "rload", ("a", "b"), 50.0),
        ("L", "l1", ("b", "c"), 10e-9),
        ("C", "c1", ("c", "0"), 1e-12),
    ]
    assert net.elements[1].line == 5
    assert not net.unsupported and not net.problems
    assert net.nodes() == ["0", "a", "b", "c"]


def test_unsupported_lines_are_kept_with_their_place():
    net = parse_netlist("t\nV1 a 0 1\nD1 a b dmod\n.tran 1n 10n\nR1 a b 1\n",
                        source="deck.cir")
    assert [(u.kind, u.line) for u in net.unsupported] == [
        ("V", 2), ("D", 3), (".tran", 4)]
    assert net.unsupported[0].source == "deck.cir"
    assert len(net.elements) == 1


@pytest.mark.parametrize("line, fragment", [
    ("R1 a b", "two nodes and a value"),
    ("R1 a b 1k tc=1", "extra parameters"),
    ("C1 a b x", "not a value"),
    ("R1 a b 0", "positive value"),
    ("L1 a b -1n", "positive value"),
])
def test_problems(line, fragment):
    net = parse_netlist("t\n" + line + "\n")
    assert len(net.problems) == 1
    assert fragment in net.problems[0].message
    assert net.problems[0].line == 2
    assert not net.elements


def test_duplicate_names_are_a_problem():
    net = parse_netlist("t\nR1 a b 1\nr1 c d 2\n")
    assert "duplicate" in net.problems[0].message
    assert len(net.elements) == 1


def test_include_is_relative_to_the_including_file(tmp_path):
    (tmp_path / "sub").mkdir()
    (tmp_path / "sub" / "parts.cir").write_text(
        "C2 b 0 1p\n.include more.cir\n")
    (tmp_path / "sub" / "more.cir").write_text("L3 b c 1n\n")
    top = tmp_path / "top.cir"
    top.write_text("title\nR1 a b 1\n.include 'sub/parts.cir'\nR4 c 0 2\n")
    net = parse_netlist_file(str(top))
    assert [e.name for e in net.elements] == ["r1", "c2", "l3", "r4"]
    assert net.elements[1].source.endswith("parts.cir")
    assert len(net.includes) == 2


def test_missing_include_is_a_problem(tmp_path):
    top = tmp_path / "top.cir"
    top.write_text("title\n.include nowhere.cir\n")
    net = parse_netlist_file(str(top))
    assert "cannot read" in net.problems[0].message


def test_components_and_dangling_nodes():
    net = parse_netlist("t\nR1 a b 1\nR2 c d 1\n")
    ports = [("a", "0"), ("x", "y")]
    assert components(net, ports) == [["0", "a", "b"], ["c", "d"], ["x", "y"]]
    assert dangling_nodes(net, ports) == ["0", "b", "c", "d", "x", "y"]
    assert dangling_nodes(net, [("b", "c"), ("a", "d")]) == []
