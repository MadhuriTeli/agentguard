"""Keep the documentation honest: links resolve and every mentioned command exists."""

from __future__ import annotations

import re
from pathlib import Path

import pytest

from agentguard.cli import app

ROOT = Path(__file__).resolve().parents[1]
DOCS = sorted([*(ROOT / "docs").glob("*.md"), ROOT / "README.md"])
LINK = re.compile(r"\]\(([^)#\s]+\.md)(?:#([^)]+))?\)")
HEADING = re.compile(r"^#{1,6}\s+(.*?)\s*$", re.MULTILINE)


def _slug(heading: str) -> str:
    text = re.sub(r"[`*_]", "", heading.lower())
    text = re.sub(r"[^\w\- ]", "", text)
    return text.strip().replace(" ", "-")


def _commands() -> set[str]:
    names: set[str] = set()
    for cmd in app.registered_commands:
        names.add(cmd.name or cmd.callback.__name__.replace("_", "-"))
    for group in app.registered_groups:
        names.add(group.name)
    return names


@pytest.mark.parametrize("doc", DOCS, ids=lambda p: p.name)
def test_internal_links_and_anchors_resolve(doc: Path):
    for target, anchor in LINK.findall(doc.read_text()):
        path = (doc.parent / target).resolve()
        assert path.exists(), f"{doc.name}: broken link to {target}"
        if anchor:
            slugs = {_slug(h) for h in HEADING.findall(path.read_text())}
            assert anchor in slugs, f"{doc.name}: {target} has no heading for #{anchor}"


@pytest.mark.parametrize("doc", DOCS, ids=lambda p: p.name)
def test_every_documented_command_exists(doc: Path):
    known = _commands()
    # Only look inside code spans/blocks, where commands are actually written.
    code = "\n".join(re.findall(r"```.*?```|`[^`\n]+`", doc.read_text(), flags=re.S))
    for match in re.finditer(r"(?<![\w./-])agentguard ([a-z][a-z-]*)", code):
        word = match.group(1)
        assert word in known, f"{doc.name}: unknown command 'agentguard {word}'"


def test_docs_index_links_every_page():
    index = (ROOT / "docs" / "README.md").read_text()
    for page in (ROOT / "docs").glob("*.md"):
        if page.name != "README.md":
            assert page.name in index, f"docs/README.md does not link {page.name}"
