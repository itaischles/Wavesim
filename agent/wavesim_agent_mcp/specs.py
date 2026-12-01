"""SPECS.md structure check and template.

SPECS.md is free-form Markdown, but the agent and the user rely on a fixed
set of sections in a fixed order so a reader always finds e.g. the required
outputs in the same place. Only headings are checked, never content.
"""

from __future__ import annotations

import re

from .params import Issue

SECTIONS = (
    "Goal",
    "Geometry",
    "Materials",
    "Sources & Waveforms",
    "Ports",
    "Monitors & Probes",
    "Boundaries & Domain",
    "Mesh & Accuracy",
    "Run Control",
    "Required Outputs",
    "Open Questions",
    "Change Log",
)

_TITLE_RE = re.compile(r"^#\s+SPECS\s*(?:\u2014|\u2013|-{1,2})\s*(\S+)\s*$")
_H1_RE = re.compile(r"^#\s+\S")
_H2_RE = re.compile(r"^##\s+(.*?)\s*#*\s*$")


def _norm(title: str) -> str:
    return re.sub(r"\s+", " ", title.replace(" and ", " & ")).strip().lower()


_KNOWN = {_norm(s): s for s in SECTIONS}


def validate_specs(text: str, slug: str | None = None) -> list[Issue]:
    """Missing/misordered/duplicated sections and title problems of SPECS.md."""
    issues: list[Issue] = []
    title_seen = False
    found: list[tuple[str, int]] = []
    first_line: dict[str, int] = {}
    in_fence = False
    for lineno, raw in enumerate(text.splitlines(), 1):
        s = raw.strip()
        if s.startswith("```") or s.startswith("~~~"):
            in_fence = not in_fence
            continue
        if in_fence:
            continue
        m2 = _H2_RE.match(s)
        if m2 and not s.startswith("###"):
            name = m2.group(1)
            canon = _KNOWN.get(_norm(name))
            if canon is None:
                issues.append(Issue("warning", lineno, "unknown section '## {}'; the required "
                                    "sections are: {}".format(name, ", ".join(SECTIONS)),
                                    "unknown_section"))
                continue
            if canon != name:
                issues.append(Issue("warning", lineno, "section '## {}' should be written "
                                    "'## {}'".format(name, canon), "section_spelling"))
            if canon in first_line:
                issues.append(Issue("error", lineno, "section '## {}' appears twice (first on "
                                    "line {})".format(canon, first_line[canon]), "duplicate"))
                continue
            first_line[canon] = lineno
            found.append((canon, lineno))
            continue
        if _H1_RE.match(s) and not s.startswith("##"):
            m = _TITLE_RE.match(s)
            if title_seen:
                issues.append(Issue("error", lineno, "only one '# ' title is allowed", "title"))
            elif not m:
                issues.append(Issue("error", lineno, "title must be '# SPECS \u2014 <project_slug>'",
                                    "title"))
                title_seen = True
            else:
                title_seen = True
                if found:
                    issues.append(Issue("error", lineno, "the title must come before all "
                                        "sections", "title"))
                if slug is not None and m.group(1) != slug:
                    issues.append(Issue("error", lineno, "title slug {!r} does not match the "
                                        "project slug {!r}".format(m.group(1), slug),
                                        "slug_mismatch"))
    if not title_seen:
        issues.append(Issue("error", 1, "missing title '# SPECS \u2014 {}'".format(
            slug or "<project_slug>"), "title"))

    for name in SECTIONS:
        if name not in first_line:
            issues.append(Issue("error", None, "missing section '## {}'".format(name), "missing"))

    # Sections outside the longest correctly ordered subsequence are the moved ones.
    idx = [SECTIONS.index(name) for name, _ in found]
    best: list[list[int]] = []
    for i, v in enumerate(idx):
        prev = [best[j] for j in range(i) if idx[j] < v]
        best.append(max(prev, key=len, default=[]) + [i])
    keep = set(max(best, key=len, default=[]))
    for i, (name, lineno) in enumerate(found):
        if i in keep:
            continue
        before = next((found[j][0] for j in sorted(keep) if idx[j] > idx[i]), None)
        where = "before '## {}'".format(before) if before else "after '## {}'".format(
            found[max(keep)][0]) if keep else ""
        issues.append(Issue("error", lineno, "section '## {}' is out of order: it must come "
                            "{} (required order: {})".format(name, where, ", ".join(SECTIONS)),
                            "order"))
    issues.sort(key=lambda i: (i.line or 10**9))
    return issues


def template(slug: str) -> str:
    """Empty SPECS.md with every required section."""
    out = ["# SPECS \u2014 {}".format(slug), ""]
    for name in SECTIONS:
        out += ["## {}".format(name), "", ""]
    return "\n".join(out).rstrip() + "\n"
