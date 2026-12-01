import pytest

from wavesim_agent_mcp import params as P

GOOD = """# PARAMS \u2014 coax

## Model
CYLINDER_DIAMETER = 3 [mm]                     # feed pin diameter
INNER_R           = CYLINDER_DIAMETER/2 [mm]   # expression of other params
AREA_RATIO        = INNER_R*INNER_R/(CYLINDER_DIAMETER*CYLINDER_DIAMETER) [-]  # ratio
## Materials
EPS_SUBSTRATE = 4.4 [-]           # FR4 relative permittivity
SUB_NAME      = "FR4" [-]         # quoted strings allowed
SIGMA_CU      = 5.8e7 [S/m]       # copper
## Excitation
F_CENTER = 2.4 [GHz]              # carrier
PERIOD   = 1/F_CENTER [s]         # one period
TILT     = 0.5 [rad]              # angle
## Simulation
MAX_NUM_CELLS = 1e6 [-]           # hard cap on grid size
## Sweep
CYLINDER_DIAMETER = [2, 3, 4.5] [mm]
"""


def codes(issues, severity="error"):
    return [i.code for i in issues if i.severity == severity]


def check(text):
    return P.validate(P.parse_params(text))


def test_good_document_resolves():
    doc = P.parse_params(GOOD)
    assert P.validate(doc) == []
    r = P.resolve(doc)
    assert r["CYLINDER_DIAMETER"].value_si == pytest.approx(3e-3)
    assert r["CYLINDER_DIAMETER"].storage_value == pytest.approx(3.0)
    assert r["INNER_R"].storage_value == pytest.approx(1.5)
    assert r["INNER_R"].expr == "CYLINDER_DIAMETER/2"
    assert r["AREA_RATIO"].value_si == pytest.approx(0.25)
    assert r["F_CENTER"].storage_value == pytest.approx(2.4e9)
    assert r["PERIOD"].value_si == pytest.approx(1 / 2.4e9)
    assert r["PERIOD"].dimension == "time"
    assert r["TILT"].storage_value == pytest.approx(28.6478897565)
    assert r["SUB_NAME"].is_string and r["SUB_NAME"].value_si == "FR4"
    assert r["MAX_NUM_CELLS"].value_si == 1e6
    assert list(r) == [e.name for e in doc.entries]


def test_unit_case_sensitivity():
    issues = check("## Excitation\nF = 2 [Mhz]  # f\n")
    assert codes(issues) == ["unit_unknown"]
    msg = str(issues[0])
    assert msg.startswith("line 2: unit 'Mhz' is not allowed")
    assert "case-sensitive" in msg and "'MHz'" in msg and "'mHz'" in msg
    r = P.resolve(P.parse_params("## Excitation\nF = 2 [mHz]  # f\nG = 2 [MHz]  # g\n"))
    assert r["F"].value_si == pytest.approx(2e-3)
    assert r["G"].value_si == pytest.approx(2e6)


def test_numbers_and_unary_minus():
    r = P.resolve(P.parse_params(
        "## Model\nA = -1.5E-3 [m]  # a\nB = -(A*2) + -A [m]  # b\nC = 1e6 [-]  # c\n"
        "D = 2*3 [mm]  # constant expr in declared unit\n"))
    assert r["A"].storage_value == pytest.approx(-1.5)
    assert r["B"].value_si == pytest.approx(4.5e-3)
    assert r["C"].value_si == 1e6
    assert r["D"].storage_value == pytest.approx(6.0)


def test_operator_precedence_and_parens():
    r = P.resolve(P.parse_params(
        "## Model\nA = 2 [-]  # a\nB = 1 + A*3 [-]  # b\nC = (1 + A)*3 [-]  # c\n"
        "D = A/A/2 [-]  # left assoc\n"))
    assert r["B"].value_si == 7
    assert r["C"].value_si == 9
    assert r["D"].value_si == 0.5


def test_dimension_mismatch_length_plus_frequency():
    issues = check("## Model\nL = 3 [mm]  # l\nF = 1 [GHz]  # f\nX = L + F [mm]  # bad\n")
    assert codes(issues) == ["dimension"]
    assert issues[0].line == 4
    assert "length" in issues[0].message and "frequency" in issues[0].message


def test_dimension_of_result_must_match_unit():
    issues = check("## Model\nL = 3 [mm]  # l\nX = L*L [mm]  # area as length\n"
                   "Y = L/L [mm]  # ratio as length\nZ = L*2 [-]  # length as number\n")
    assert codes(issues) == ["dimension", "dimension", "dimension"]
    assert "m^2" in issues[0].message
    ok = check("## Model\nL = 3 [mm]  # l\nF = 1 [GHz]  # f\nW = L*F [mm]  # no\n")
    assert codes(ok) == ["dimension"]


def test_number_plus_named_length_is_error():
    issues = check("## Model\nL = 3 [mm]  # l\nX = L + 1 [mm]  # needs length\n")
    assert codes(issues) == ["dimension"]


def test_cross_dimension_products():
    r = P.resolve(P.parse_params(
        "## Model\nR = 50 [ohm]  # r\nC = 1 [pF]  # c\nTAU = R*C [ns]  # rc\n"
        "V0 = 1 [V]  # v\nI0 = V0/R [mA]  # i\n"))
    assert r["TAU"].value_si == pytest.approx(50e-12)
    assert r["I0"].value_si == pytest.approx(0.02)


def test_cycles_detected_once():
    issues = check("## Model\nA = B*2 [mm]  # a\nB = C [mm]  # b\nC = A/2 [mm]  # c\n"
                   "D = A [mm]  # depends on cycle\nS = S [mm]  # self\n")
    assert codes(issues) == ["cycle", "cycle"]
    assert "A -> B -> C -> A" in issues[0].message
    assert "S -> S" in issues[1].message


def test_unknown_name_with_suggestion():
    issues = check("## Model\nWIDTH = 3 [mm]  # w\nHALF = WIDHT/2 [mm]  # h\n")
    assert codes(issues) == ["unknown_name"]
    assert "WIDHT" in issues[0].message and "did you mean WIDTH" in issues[0].message


def test_string_in_expression_and_string_unit():
    issues = check('## Materials\nN = "FR4" [mm]  # n\nX = N*2 [-]  # x\n')
    assert set(codes(issues)) == {"string_unit", "string_in_expr"}


def test_unit_suffix_names_rejected():
    for name in ("WIDTH_MM", "F_GHZ", "F0_HZ", "DELAY_NS", "ANGLE_DEG", "R_OHM", "L_M"):
        issues = check("## Model\n{} = 1 [-]  # x\n".format(name))
        assert codes(issues) == ["unit_suffix"], name


def test_unit_suffix_allows_legit_names():
    assert codes(check("## Model\nPORT_A = 1 [-]  # ok\nMAX_NUM_CELLS = 1 [-]  # ok\n"
                       "EPS_SUBSTRATE = 4 [-]  # ok\n")) == []


def test_missing_parts_and_bad_lines():
    text = ("# PARAMS \u2014 x\n"
            "A = 1 [mm]  # before group\n"
            "## Model\n"
            "B = 1  # no unit\n"
            "C = 1 []  # empty unit\n"
            "D = 1 [mm]\n"
            "E = [mm]  # no value\n"
            "# a comment\n"
            "## Geometry\n"
            "lower_case = 1 [mm]  # x\n"
            "F = 3 mm [mm]  # unit inside\n"
            "G = sin(F) [mm]  # call\n"
            "H = 2^3 [-]  # pow\n"
            "I = 1 [mm] trailing\n"
            "J = [1, 2] [mm]  # list outside sweep\n"
            'K = "unterminated [-]  # x\n')
    issues = check(text)
    by_line = {i.line: i for i in issues if i.severity == "error"}
    assert by_line[2].code == "no_group"
    assert by_line[4].code == "syntax" and "missing unit" in by_line[4].message
    assert by_line[5].code == "unit_missing"
    assert by_line[6].code == "description"
    assert "missing value" in by_line[7].message
    assert by_line[8].code == "comment"
    assert by_line[9].code == "unknown_group"
    assert by_line[10].code == "name"
    assert "unit 'mm' inside the value" in by_line[11].message
    assert "function calls" in by_line[12].message
    assert "powers" in by_line[13].message
    assert "unexpected text" in by_line[14].message
    assert "only allowed in the ## Sweep" in by_line[15].message
    assert "unterminated" in by_line[16].message


def test_duplicates_and_group_errors():
    issues = check("## Model\nA = 1 [mm]  # a\n## Materials\nA = 2 [mm]  # again\n"
                   "## Model\nB = 1 [mm]  # b\n## model\n")
    cs = codes(issues)
    assert "duplicate" in cs and "duplicate_group" in cs and "unknown_group" in cs
    dup = next(i for i in issues if i.code == "duplicate")
    assert dup.line == 4 and "line 2" in dup.message
    ug = next(i for i in issues if i.code == "unknown_group")
    assert "did you mean 'Model'" in ug.message


def test_missing_title_is_warning():
    issues = check("## Model\nA = 1 [mm]  # a\n")
    assert codes(issues) == [] and codes(issues, "warning") == ["title"]


def test_sweep_validation():
    base = "## Model\nA = 1 [mm]  # a\nB = A*2 [mm]  # b\nS = \"x\" [-]  # s\n## Sweep\n"
    assert codes(check(base + "A = [1, 2] [cm]\n")) == []
    assert codes(check(base + "Z = [1, 2] [mm]\n")) == ["sweep_unknown"]
    assert codes(check(base + "A = [1, 2] [GHz]\n")) == ["sweep_dimension"]
    assert codes(check(base + "A = [] [mm]\n")) == ["sweep_empty"]
    assert codes(check(base + "S = [1] [-]\n")) == ["sweep_string"]
    assert codes(check(base + "A = [1, B] [mm]\n")) == ["syntax"]
    assert codes(check(base + "A = 3 [mm]\n")) == ["syntax"]
    assert codes(check(base + "A = [1] [mm]\nA = [2] [mm]\n")) == ["sweep_duplicate"]
    assert codes(check(base + "B = [1, 2] [mm]\n"), "warning") == ["sweep_expr", "title"]


def test_sweep_points():
    doc = P.parse_params(GOOD)
    name, values = P.sweep_points(doc)
    assert name == "CYLINDER_DIAMETER"
    assert [v.label for v in values] == ["2mm", "3mm", "4.5mm"]
    assert [v.storage_value for v in values] == pytest.approx([2.0, 3.0, 4.5])
    assert values[0].value_si == pytest.approx(2e-3)
    with pytest.raises(P.ParamsError):
        P.sweep_points(doc, "F_CENTER")
    with pytest.raises(P.ParamsError):
        P.sweep_points(P.parse_params("## Model\nA = 1 [mm]  # a\n"))


def test_resolve_raises_with_issues():
    with pytest.raises(P.ParamsError) as ei:
        P.resolve(P.parse_params("## Model\nA = B [mm]  # a\n"))
    assert ei.value.issues[0].code == "unknown_name"
    assert "line 2" in str(ei.value)


def test_render_aligns_and_is_stable():
    messy = ("# PARAMS - coax\n\n\n## Model\nA = 1 [mm] #  first\nLONG_NAME   =   A  *  2 [mm]"
             "   # second\n## Sweep\nA = [1,2 ,3] [mm]\n")
    out = P.render(P.parse_params(messy))
    assert out.splitlines()[0] == "# PARAMS \u2014 coax"
    assert "A         = 1 [mm]      # first" in out
    assert "LONG_NAME = A * 2 [mm]  # second" in out
    assert "A = [1, 2, 3] [mm]" in out
    assert P.render(P.parse_params(out)) == out
    good = P.render(P.parse_params(GOOD))
    assert P.render(P.parse_params(good)) == good
    assert P.resolve(P.parse_params(good)).keys() == P.resolve(P.parse_params(GOOD)).keys()


def test_render_refuses_syntax_errors():
    with pytest.raises(P.ParamsError):
        P.render(P.parse_params("## Model\nA = 1\n"))


def test_set_value_rewrites_only_that_line():
    new = P.set_value(GOOD, "F_CENTER", 5.8, "GHz")
    old_lines, new_lines = GOOD.splitlines(), new.splitlines()
    diff = [i for i, (a, b) in enumerate(zip(old_lines, new_lines)) if a != b]
    assert len(old_lines) == len(new_lines) and len(diff) == 1
    assert new_lines[diff[0]].startswith("F_CENTER = 5.8 [GHz]")
    assert new_lines[diff[0]].endswith("# carrier")
    # comment column preserved
    assert new_lines[diff[0]].index("#") == old_lines[diff[0]].index("#")
    assert P.resolve(P.parse_params(new))["F_CENTER"].value_si == pytest.approx(5.8e9)


def test_set_value_keeps_unit_expression_and_string():
    t = P.set_value(GOOD, "INNER_R", "CYLINDER_DIAMETER / 4")
    r = P.resolve(P.parse_params(t))
    assert r["INNER_R"].storage_value == pytest.approx(0.75)
    assert r["INNER_R"].unit == "mm"
    t = P.set_value(t, "SUB_NAME", "Rogers 4003")
    assert P.resolve(P.parse_params(t))["SUB_NAME"].value_si == "Rogers 4003"
    t = P.set_value(t, "SUB_NAME", '"PTFE"')
    assert P.resolve(P.parse_params(t))["SUB_NAME"].value_si == "PTFE"
    t = P.set_value(t, "CYLINDER_DIAMETER", 0.004, "m")
    assert P.resolve(P.parse_params(t))["CYLINDER_DIAMETER"].storage_value == pytest.approx(4.0)
    # round trip: setting back the original values restores the original text
    back = P.set_value(P.set_value(GOOD, "F_CENTER", 1, "Hz"), "F_CENTER", "2.4", "GHz")
    assert back == GOOD


def test_set_value_errors():
    with pytest.raises(P.ParamsError):
        P.set_value(GOOD, "NOPE", 1, "mm")
    with pytest.raises(P.ParamsError):
        P.set_value(GOOD, "F_CENTER", 1, "Ghz")
    with pytest.raises(P.ParamsError):
        P.set_value(GOOD, "F_CENTER", "2 +")
    with pytest.raises(P.ParamsError):
        P.set_value(GOOD, "F_CENTER", True)


def test_set_value_adds_new_params_and_sweeps():
    t = P.template("demo")
    t = P.set_value(t, "PIN_LENGTH", 12, "mm", group="Model", description="pin length")
    t = P.set_value(t, "PIN_R", "PIN_LENGTH/10", "mm", group="Model", description="radius")
    t = P.set_value(t, "PIN_LENGTH", [10, 12, 14])
    doc = P.parse_params(t)
    assert [i for i in P.validate(doc) if i.severity == "error"] == []
    assert P.resolve(doc)["PIN_R"].storage_value == pytest.approx(1.2)
    assert P.sweep_points(doc)[0] == "PIN_LENGTH"
    model = doc.group("Model")
    assert [e.name for e in model.entries] == ["PIN_LENGTH", "PIN_R"]
    t2 = P.set_value(t, "PIN_LENGTH", [1, 2], "cm")
    assert [v.storage_value for v in P.sweep_points(P.parse_params(t2))[1]] == pytest.approx(
        [10, 20])
    with pytest.raises(P.ParamsError):
        P.set_value(t, "NEW_ONE", 1, "mm", group="Model")      # no description


def test_set_value_creates_group_before_sweep():
    t = "# PARAMS \u2014 x\n\n## Model\nA = 1 [mm]  # a\n\n## Sweep\nA = [1, 2] [mm]\n"
    t = P.set_value(t, "F0", 1, "GHz", group="Excitation", description="f")
    doc = P.parse_params(t)
    assert [g.name for g in doc.groups] == ["Model", "Excitation", "Sweep"]
    assert not doc.syntax_issues


def test_template_is_valid():
    t = P.template("my_proj")
    doc = P.parse_params(t)
    assert P.validate(doc) == []
    assert [g.name for g in doc.groups] == list(P.GROUPS)
    assert P.resolve(doc)["MAX_NUM_CELLS"].value_si == 1e6
    assert doc.title_slug == "my_proj"
    assert P.render(doc) == t


def test_no_eval_in_module():
    import inspect
    src = inspect.getsource(P)
    assert "eval(" not in src.replace("_evaluate(", "") and "exec(" not in src
