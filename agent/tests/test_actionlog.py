import json
import threading

import pytest

from wavesim_agent_mcp import actionlog as AL


def read(path):
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


def test_global_log_and_format(isolated_home):
    rec = AL.log_action("get_config", {"a": 1}, True, {"x": 2}, None, 12.345)
    path = isolated_home / "log" / "actions.jsonl"
    assert AL.global_log_path() == path
    [line] = read(path)
    assert line == rec
    assert set(line) == {"ts", "tool", "args", "ok", "result", "error", "duration_ms", "project"}
    assert line["tool"] == "get_config" and line["ok"] is True and line["project"] is None
    assert line["result"] == '{"x": 2}' and line["duration_ms"] == 12.3
    assert "T" in line["ts"] and ("+" in line["ts"][19:] or "-" in line["ts"][19:])


def test_truncation(project):
    big = "x" * 5000
    rec = AL.log_action("write_params", {"content": big, "nested": [big], "short": "ok"}, True,
                        "y" * 2000, None, 1, project)
    assert rec["args"]["content"].startswith("x" * 200)
    assert "[truncated, 5000 chars]" in rec["args"]["content"]
    assert len(rec["args"]["content"]) < 260
    assert rec["args"]["nested"][0] == rec["args"]["content"]
    assert rec["args"]["short"] == "ok"
    assert len(rec["result"]) <= 500
    assert rec["project"] == "demo"
    assert read(project.actions_log_path)[0]["project"] == "demo"


def test_logged_context_manager(project):
    with AL.logged("tool_ok", {"k": 1}, lambda: project) as call:
        call.result = {"done": True}
    with pytest.raises(ValueError):
        with AL.logged("tool_fail", {}, project):
            raise ValueError("boom")
    lines = read(project.actions_log_path)
    assert [l["tool"] for l in lines] == ["tool_ok", "tool_fail"]
    assert lines[0]["ok"] and lines[0]["result"] == '{"done": true}'
    assert not lines[1]["ok"] and lines[1]["error"] == "ValueError: boom"
    assert lines[1]["duration_ms"] >= 0


def test_resolver_failure_falls_back_to_global(isolated_home):
    def broken():
        raise RuntimeError("no project")

    with AL.logged("t", {}, broken):
        pass
    assert read(isolated_home / "log" / "actions.jsonl")[0]["project"] is None


def test_decorator(project):
    @AL.log_calls(project_resolver=project)
    def add(a, b=0):
        return a + b

    assert add(1, b=2) == 3
    [line] = read(project.actions_log_path)
    assert line["tool"] == "add" and line["args"] == {"b": 2, "_args": [1]} and line["result"] == "3"


def test_concurrent_appends(project):
    def worker(n):
        for i in range(50):
            AL.log_action("t", {"n": n, "i": i, "pad": "z" * 300}, True, None, None, 0, project)

    threads = [threading.Thread(target=worker, args=(n,)) for n in range(8)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    lines = read(project.actions_log_path)
    assert len(lines) == 400
    assert len({(l["args"]["n"], l["args"]["i"]) for l in lines}) == 400
