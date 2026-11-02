import datetime as dt
import json

import pytest

from wavesim_agent_mcp import archive as A
from wavesim_agent_mcp import fingerprint as F
from wavesim_agent_mcp.paths import PathError

NOW = dt.datetime(2026, 11, 2, 10, 40)
VERS = {"harness": "0.1.0", "workbench": "1", "api": 1}


def cur_fp(d=3.0, model="m1"):
    return F.make_fingerprint({"D": d, "F": 2.4e9}, {"model_hash": model, "setup_hash": "s"},
                              VERS)


def make_run(project, name, fp=None, state="finished", summary=None, outputs=True):
    path = project.new_run_dir(name, NOW)
    (path / "run_state.json").write_text(json.dumps({
        "run_id": project.run_id(path), "kind": "run", "state": state, "pid": 1,
        "created_at": "2026-11-02T10:40:00+02:00", "steps": 300, "mode": "fdtd"}))
    (path / "summary.json").write_text(json.dumps(summary or {
        "ok": True, "steps": 300, "wall_time_s": 12.5}))
    if fp is not None:
        F.save_fingerprint(path / "fingerprint.json", fp)
    if outputs:
        out = project.outputs_dir_for(project.run_id(path))
        (out / "sparams").mkdir(parents=True)
        (out / "summary.md").write_text("# s")
        (out / "sparams" / "s11.s1p").write_text("x")
    return path


def make_sweep(project, base_fp, states=("finished", "finished")):
    s = project.new_sweep_dir("D", NOW)
    (s / "sweep.json").write_text(json.dumps({"param": "D", "base_fingerprint": base_fp}))
    for i, st in enumerate(states):
        p = project.sweep_point_dir(s, "D", "{}mm".format(i + 2))
        (p / "run_state.json").write_text(json.dumps({"state": st, "kind": "sweep_point",
                                                      "steps": 100, "mode": "fdtd"}))
        (p / "summary.json").write_text(json.dumps({"ok": True, "steps": 100,
                                                    "wall_time_s": 1.0}))
        F.save_fingerprint(p / "fingerprint.json", cur_fp(i + 2.0))
    (project.outputs_dir / s.name / "D=2mm").mkdir(parents=True)
    return s


def test_scan_runs(project):
    make_run(project, "a", cur_fp())
    make_sweep(project, F.make_fingerprint({"D": 3.0, "F": 2.4e9},
                                           {"model_hash": "m1", "setup_hash": "s"}, VERS, ["D"]))
    (project.runs_archive_dir / "old").mkdir(parents=True)
    runs = A.scan_runs(project)
    assert [r.kind for r in runs] == ["run", "sweep"]
    run, sweep = runs
    assert run.run_id == "runs/20261102-1040_a" and run.state == "finished"
    assert run.steps == 300 and run.wall_time_s == 12.5 and run.mode == "fdtd"
    assert sweep.run_id == "sweeps/20261102-1040_d" and len(sweep.points) == 2
    assert sweep.points[0].run_id == "sweeps/20261102-1040_d/D=2mm"
    assert sweep.fingerprint["excluded_params"] == ["D"]
    assert sweep.wall_time_s == 2.0 and sweep.state == "finished"


def test_archive_stale_runs_and_outputs(project):
    fresh = make_run(project, "fresh", cur_fp())
    stale = make_run(project, "stale", cur_fp(d=4.0))
    nofp = make_run(project, "nofp", None)
    archived = A.archive_stale(project, cur_fp())
    assert archived == ["runs/20261102-1040_stale"]
    assert fresh.is_dir() and nofp.is_dir() and not stale.exists()
    assert (project.runs_archive_dir / stale.name / "summary.json").is_file()
    assert (project.outputs_archive_dir / stale.name / "summary.md").is_file()
    assert not (project.outputs_dir / stale.name).exists()
    index = project.index_path.read_text(encoding="utf-8")
    assert "fresh" in index and "nofp" in index and "stale" not in index


def test_never_archive_active_run(project):
    running = make_run(project, "running", cur_fp(model="old"), state="running")
    # caller says the process is alive
    assert A.archive_stale(project, cur_fp(), lambda p: p == running) == []
    assert running.is_dir()
    # default checker trusts run_state.json (conservative)
    assert A.archive_stale(project, cur_fp()) == []
    # process dead -> archived
    assert A.archive_stale(project, cur_fp(), lambda p: False) == ["runs/" + running.name]


def test_archive_collision_suffix(project):
    r = make_run(project, "x", cur_fp(d=9))
    (project.runs_archive_dir / r.name).mkdir(parents=True)
    A.archive_stale(project, cur_fp())
    assert (project.runs_archive_dir / (r.name + "-2") / "summary.json").is_file()
    assert (project.outputs_archive_dir / (r.name + "-2") / "summary.md").is_file()


def test_sweep_archiving_uses_base_fingerprint(project):
    base = F.make_fingerprint({"D": 3.0, "F": 2.4e9}, {"model_hash": "m1", "setup_hash": "s"},
                              VERS, ["D"])
    s = make_sweep(project, base)
    # swept param differs from the base value but is excluded -> not stale
    assert A.archive_stale(project, cur_fp(d=7.0)) == []
    # active point blocks archiving
    s2_state = s / "D=3mm" / "run_state.json"
    s2_state.write_text(json.dumps({"state": "running"}))
    assert A.archive_stale(project, cur_fp(model="m2")) == []
    s2_state.write_text(json.dumps({"state": "finished"}))
    assert A.archive_stale(project, cur_fp(model="m2")) == ["sweeps/" + s.name]
    assert (project.sweeps_archive_dir / s.name / "D=2mm" / "fingerprint.json").is_file()
    assert (project.outputs_archive_dir / s.name / "D=2mm").is_dir()


def test_archive_run_manual(project):
    r = make_run(project, "keep", cur_fp())
    new_id = A.archive_run(project, "runs/" + r.name)
    assert new_id == "runs/_archive/" + r.name
    assert not r.exists()
    with pytest.raises(PathError):
        A.archive_run(project, new_id)
    act = make_run(project, "act", cur_fp(), state="running")
    with pytest.raises(PathError):
        A.archive_run(project, "runs/" + act.name)
    s = make_sweep(project, cur_fp())
    with pytest.raises(PathError):
        A.archive_run(project, "sweeps/{}/D=2mm".format(s.name))
    assert A.archive_run(project, "sweeps/" + s.name) == "sweeps/_archive/" + s.name


def test_index_content(project):
    make_run(project, "coax short", cur_fp())
    make_run(project, "failed", None, state="failed",
             summary={"ok": False, "error": "ValueError: x"}, outputs=False)
    s = make_sweep(project, cur_fp())
    (s / "summary.md").write_text("x")
    text = A.regenerate_index(project).read_text(encoding="utf-8")
    lines = text.splitlines()
    assert lines[0] == "# Runs \u2014 demo"
    assert "| Run | Date | Mode | Steps | Duration | State | Outputs |" in lines
    row = next(l for l in lines if "coax_short" in l)
    assert "2026-11-02 10:40" in row and "| fdtd |" in row and "| 300 |" in row
    assert "12.5 s" in row and "finished" in row
    assert "[summary](<20261102-1040_coax_short/summary.md>)" in row
    assert "[s11.s1p](<20261102-1040_coax_short/sparams/s11.s1p>)" in row
    frow = next(l for l in lines if "_failed" in l)
    assert "failed" in frow and "summary](" not in frow
    assert any("(sweep, 2 points)" in l and "../sweeps/" in l for l in lines)
    assert any("\u21b3 `sweeps/20261102-1040_d/D=2mm`" in l for l in lines)


def test_index_empty(project):
    assert "_No runs yet._" in A.regenerate_index(project).read_text(encoding="utf-8")
