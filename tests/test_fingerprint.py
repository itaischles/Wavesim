from wavesim_agent_mcp import fingerprint as F
from wavesim_agent_mcp import params as P

TEXT = "# PARAMS \u2014 x\n\n## Model\nD = 3 [mm]  # d\nR = D/2 [mm]  # r\nN = \"FR4\" [-]  # n\n"
MODEL = {"model_hash": "a" * 64, "setup_hash": "b" * 64}
VERS = {"harness": "0.1.0", "workbench": "1.0", "api": 1}


def fp(text=TEXT, model=MODEL, vers=VERS, excluded=()):
    return F.make_fingerprint(P.resolve(P.parse_params(text)), model, vers, excluded)


def test_shape_and_stability():
    a = fp()
    assert a["version"] == 1
    assert a["params"] == {"D": 3.0, "N": "FR4", "R": 1.5}
    assert a["model_hash"] == "a" * 64 and a["excluded_params"] == []
    assert fp() == a
    assert F.is_stale(a, fp()) == (False, [])


def test_float_tolerance():
    a = F.make_fingerprint({"X": 0.1 + 0.2}, MODEL, VERS)
    b = F.make_fingerprint({"X": 0.3}, MODEL, VERS)
    assert not F.is_stale(a, b)[0]
    c = F.make_fingerprint({"X": 0.3 * (1 + 1e-9)}, MODEL, VERS)
    assert F.is_stale(a, c)[0]


def test_staleness_reasons():
    base = fp()
    stale, reasons = F.is_stale(base, fp(TEXT.replace("3 [mm]", "4 [mm]")))
    assert stale and any("D" in r for r in reasons) and any("R" in r for r in reasons)
    assert F.is_stale(base, fp(model={**MODEL, "model_hash": "c"}))[0]
    assert F.is_stale(base, fp(model={**MODEL, "setup_hash": "c"}))[0]
    assert F.is_stale(base, fp(vers={**VERS, "workbench": "1.1"}))[0]
    added = TEXT + "E = 1 [-]  # e\n"
    assert "param E added" in F.is_stale(base, fp(added))[1]


def test_excluded_params_of_run_ignored():
    run = fp(excluded=["D", "R"])
    assert not F.is_stale(run, fp(TEXT.replace("3 [mm]", "5 [mm]")))[0]
    # exclusion is taken from the run's fingerprint, not the current one
    assert F.is_stale(fp(), fp(TEXT.replace("3 [mm]", "5 [mm]"), excluded=["D", "R"]))[0]


def test_save_load(tmp_path):
    a = fp()
    path = F.save_fingerprint(tmp_path / "r" / "fingerprint.json", a)
    assert F.load_fingerprint(path) == a
    assert F.load_fingerprint(tmp_path / "missing.json") is None
    (tmp_path / "bad.json").write_text("{nope")
    assert F.load_fingerprint(tmp_path / "bad.json") is None
