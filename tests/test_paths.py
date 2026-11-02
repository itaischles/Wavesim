import datetime as dt
import os

import pytest

from wavesim_agent_mcp.paths import PathError, Project, list_projects, slugify, unique_name

NOW = dt.datetime(2026, 11, 2, 10, 40)


def test_slugify():
    assert slugify("Coax Short") == "coax_short"
    assert slugify("  My.Project  v2 ") == "my_project_v2"
    assert slugify("A--B__C") == "a-b_c"
    assert slugify("Ünïcode & stuff!") == "n_code_stuff"
    assert slugify("_x_") == "x"
    for bad in ("", "   ", "!!!", "..."):
        with pytest.raises(PathError):
            slugify(bad)


def test_unique_name(tmp_path):
    assert unique_name(tmp_path, "a") == "a"
    (tmp_path / "a").mkdir()
    assert unique_name(tmp_path, "a") == "a-2"
    (tmp_path / "a-2").mkdir()
    assert unique_name(tmp_path, "a") == "a-3"


def test_layout(project):
    assert project.slug == "demo"
    assert project.model_path == project.root / "model" / "demo.FCStd"
    for d in (project.model_dir, project.previews_dir, project.runs_dir, project.sweeps_dir,
              project.outputs_dir, project.log_dir):
        assert d.is_dir()
    assert project.index_path == project.root / "outputs" / "INDEX.md"
    assert project.actions_log_path == project.root / "log" / "actions.jsonl"
    assert Project.from_slug(project.root.parent, "Demo") == project


def test_previews_sequence(project):
    p1 = project.next_preview_path("Iso View")
    assert p1.name == "01_iso_view.png"
    p1.write_bytes(b"x")
    (project.previews_dir / "07_top.png").write_bytes(b"x")
    assert project.next_preview_path("front").name == "08_front.png"


def test_run_dirs_and_ids(project):
    r1 = project.new_run_dir("Coax Short", NOW)
    r2 = project.new_run_dir("coax short", NOW)
    assert r1.name == "20261102-1040_coax_short" and r2.name == "20261102-1040_coax_short-2"
    rid = project.run_id(r1)
    assert rid == "runs/20261102-1040_coax_short"
    assert project.run_dir(rid) == r1
    assert project.run_dir("20261102-1040_coax_short") == r1
    assert project.run_dir("runs\\20261102-1040_coax_short") == r1
    assert project.outputs_dir_for(rid) == project.outputs_dir / r1.name
    assert project.archive_dir_for(rid) == project.runs_archive_dir / r1.name
    # an outputs folder left over also blocks the name
    (project.outputs_dir / "20261102-1040_other").mkdir()
    assert project.new_run_dir("other", NOW).name == "20261102-1040_other-2"


def test_sweep_dirs(project):
    s = project.new_sweep_dir("CYL_D", NOW)
    assert s.name == "20261102-1040_cyl_d"
    p = project.sweep_point_dir(s, "CYL_D", "3mm")
    assert p.name == "CYL_D=3mm" and p.is_dir()
    rid = project.run_id(p)
    assert rid == "sweeps/20261102-1040_cyl_d/CYL_D=3mm"
    assert project.run_dir(rid) == p
    assert project.outputs_dir_for(rid) == project.outputs_dir / s.name / "CYL_D=3mm"
    assert project.archive_dir_for(project.run_id(s)) == project.sweeps_archive_dir / s.name
    with pytest.raises(PathError):
        project.archive_dir_for(rid)
    assert project.sweep_point_dir(s, "X", "1/2").name == "X=1_2"
    with pytest.raises(PathError):
        project.sweep_point_dir(s, "X", "..")
    with pytest.raises(PathError):
        project.sweep_point_dir(project.runs_dir, "X", "1")


@pytest.mark.parametrize("bad", ["../x", "runs/../../x", "C:/Windows", "outputs/x",
                                 "runs/a/b", "sweeps/a/b/c", "", "runs/..", "/etc"])
def test_run_dir_rejects(project, bad):
    with pytest.raises(PathError):
        project.run_dir(bad)


def test_safe_resolve(project, tmp_path):
    (project.root / "PARAMS.md").write_text("x")
    assert project.safe_resolve("PARAMS.md", must_exist=True) == project.params_path
    assert project.safe_resolve(str(project.params_path)) == project.params_path
    for bad in ("..", "../demo2/x", "runs/../../x", str(tmp_path), "C:foo", "\\x"):
        with pytest.raises(PathError):
            project.safe_resolve(bad)
    with pytest.raises(PathError):
        project.safe_resolve("missing.txt", must_exist=True)
    with pytest.raises(PathError):
        project.safe_resolve("runs", allow_dirs=False)


def test_safe_resolve_symlink_escape(project, tmp_path):
    outside = tmp_path / "outside"
    outside.mkdir()
    link = project.root / "link"
    try:
        os.symlink(outside, link, target_is_directory=True)
    except (OSError, NotImplementedError):
        if os.name != "nt":
            pytest.skip("symlinks not permitted")
        import subprocess
        subprocess.run(["cmd", "/c", "mklink", "/J", str(link), str(outside)], check=False,
                       capture_output=True)
        if not link.exists():
            pytest.skip("neither symlinks nor junctions permitted")
    with pytest.raises(PathError):
        project.safe_resolve("link/file.txt")


def test_list_projects(tmp_path):
    root = tmp_path / "projects"
    a = Project(root / "alpha").ensure_layout()
    a.specs_path.write_text("x")
    (root / "not_a_project").mkdir(parents=True)
    (root / "_hidden").mkdir()
    out = list_projects(root)
    assert [p["slug"] for p in out] == ["alpha"]
    assert out[0]["has_specs"] and not out[0]["has_params"]
    assert list_projects(tmp_path / "missing") == []
