from wavesim_agent_mcp import specs as S


def codes(issues, severity="error"):
    return [i.code for i in issues if i.severity == severity]


def test_template_is_valid():
    t = S.template("coax")
    assert t.startswith("# SPECS \u2014 coax\n")
    assert S.validate_specs(t, "coax") == []


def test_hyphen_title_and_content_ok():
    t = S.template("coax").replace("\u2014", "-").replace("## Goal\n", "## Goal\nBuild it.\n"
                                                         "### Detail\n```\n## Not a heading\n```\n")
    assert S.validate_specs(t, "coax") == []


def test_slug_mismatch():
    assert codes(S.validate_specs(S.template("other"), "coax")) == ["slug_mismatch"]


def test_missing_and_duplicated():
    t = S.template("coax").replace("## Ports\n", "").replace("## Goal\n", "## Goal\n\n## Goal\n")
    cs = codes(S.validate_specs(t, "coax"))
    assert sorted(cs) == ["duplicate", "missing"]


def test_misordered():
    t = S.template("coax")
    t = t.replace("## Goal\n", "## Tmp\n").replace("## Change Log", "## Goal")
    t = t.replace("## Tmp\n", "## Change Log\n")
    issues = S.validate_specs(t, "coax")
    order = [i for i in issues if i.code == "order"]
    assert len(order) == 2
    assert order[0].message.startswith("section '## Change Log' is out of order: it must come "
                                       "after '## Open Questions'")
    assert order[1].message.startswith("section '## Goal' is out of order: it must come "
                                       "before '## Geometry'")


def test_missing_title_and_unknown_section():
    t = S.template("coax").split("\n", 1)[1] + "## Extras\n"
    issues = S.validate_specs(t, "coax")
    assert codes(issues) == ["title"]
    assert codes(issues, "warning") == ["unknown_section"]


def test_spelling_variant_warns():
    t = S.template("coax").replace("## Sources & Waveforms", "## Sources and waveforms")
    issues = S.validate_specs(t, "coax")
    assert codes(issues) == [] and codes(issues, "warning") == ["section_spelling"]
