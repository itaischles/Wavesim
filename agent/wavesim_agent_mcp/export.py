"""Results export (runs ``exporter.py`` in the Wavesim Python) and output reading."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from pathlib import Path

from .context import AgentContext, ToolError

EXPORT_TIMEOUT_S = 1800
TEXT_SUFFIXES = {".csv", ".md", ".json", ".txt", ".log"}
IMAGE_SUFFIXES = {".png": "image/png", ".gif": "image/gif", ".jpg": "image/jpeg",
                  ".jpeg": "image/jpeg"}
MAX_TEXT_CHARS = 60_000
MAX_IMAGE_BYTES = 8 * 1024 * 1024


def is_text(path: Path) -> bool:
    suffix = path.suffix.lower()
    return suffix in TEXT_SUFFIXES or (suffix.startswith(".s") and suffix.endswith("p")
                                       and suffix[2:-1].isdigit())


def run_exporter(ctx: AgentContext, run_dir: Path, out_dir: Path, z0: float | None = None,
                 mp4: bool = False) -> dict:
    """Run exporter.py on *run_dir* into *out_dir*; returns the manifest summary."""
    project = ctx.require_project()
    out_dir.mkdir(parents=True, exist_ok=True)
    cmd = [ctx.require("wavesim_python"), str(ctx.exporter_path()), str(run_dir),
           str(out_dir), "--project-slug", project.slug]
    if z0 is not None:
        cmd += ["--z0", str(float(z0))]
    if mp4:
        cmd.append("--mp4")
    env = dict(os.environ)
    if ctx.config().get("solver_path"):
        env["WAVESIM_SOLVER_PATH"] = ctx.config()["solver_path"]
    flags = getattr(subprocess, "CREATE_NO_WINDOW", 0) if sys.platform == "win32" else 0
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, timeout=EXPORT_TIMEOUT_S,
                              env=env, creationflags=flags)
    except subprocess.TimeoutExpired:
        raise ToolError("The exporter did not finish within {} s.".format(EXPORT_TIMEOUT_S))
    if proc.returncode != 0:
        tail = (proc.stderr or proc.stdout).strip().splitlines()[-15:]
        raise ToolError("Export failed (exit {}):\n{}".format(proc.returncode,
                                                               "\n".join(tail)))
    manifest = {}
    try:
        manifest = json.loads((out_dir / "manifest.json").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        pass
    return {"outputs_dir": project.run_id(out_dir), "manifest": _brief_manifest(
        project, out_dir, manifest), "log_tail": proc.stdout.strip().splitlines()[-3:]}


def _brief_manifest(project, out_dir: Path, manifest: dict) -> dict:
    files = manifest.get("files") if isinstance(manifest, dict) else None
    if files is None and isinstance(manifest, list):
        files = manifest
    out = {"files": [], "errors": manifest.get("errors", []) if isinstance(manifest, dict)
           else []}
    for item in files or []:
        if isinstance(item, dict):
            rel = item.get("path", "")
            out["files"].append({"path": (out_dir / rel).relative_to(project.root).as_posix()
                                 if rel and not os.path.isabs(rel) else rel,
                                 "kind": item.get("kind"),
                                 "description": item.get("description")})
    if not out["files"]:
        out["files"] = list_files(project, out_dir)
    return out


def list_files(project, folder: Path) -> list[dict]:
    files = []
    for path in sorted(folder.rglob("*")):
        if path.is_file():
            files.append({"path": path.relative_to(project.root).as_posix(),
                          "size": path.stat().st_size})
    return files


def read_text(path: Path, offset: int = 0, max_chars: int = MAX_TEXT_CHARS) -> dict:
    text = path.read_text(encoding="utf-8", errors="replace")
    chunk = text[offset:offset + max_chars]
    return {"text": chunk, "offset": offset, "returned_chars": len(chunk),
            "total_chars": len(text), "truncated": offset + len(chunk) < len(text)}
