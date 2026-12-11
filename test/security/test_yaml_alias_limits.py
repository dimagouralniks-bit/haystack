# SPDX-FileCopyrightText: 2022-present deepset GmbH <info@deepset.ai>
#
# SPDX-License-Identifier: Apache-2.0

"""
Alias bombs in YAML that Haystack parses for callers must be rejected before the
alias graph is expanded.

PyYAML shares alias targets, so ``safe_load`` itself stays small. These call
sites then walk that graph without a memo and materialize every reference:
``MarkdownToDocument`` via ``json.dumps`` / ``json.loads``, ``Pipeline.loads``
via ``_deepcopy_with_exceptions``, and ``SkillToolset.warm_up`` via an f-string
of the skill description. A few hundred bytes become hundreds of thousands of
objects. The tests below use that bomb and fail while the walk still happens.

``Pipeline.load`` is the same operation as ``Pipeline.loads`` after the file is
read (``haystack/core/pipeline/base.py``). Telemetry loading of
``~/.haystack/config.yaml`` is left untested: that file is the local user's own
config, and the loader does not walk nested alias values.
"""

from __future__ import annotations

import tracemalloc
from collections.abc import Callable
from pathlib import Path
from typing import Any

from haystack.components.converters.markdown import MarkdownToDocument
from haystack.core.pipeline import Pipeline
from haystack.dataclasses import ByteStream
from haystack.skill_stores.file_system.skill_store import FileSystemSkillStore
from haystack.tools.skills.skill_toolset import SkillToolset

# 10**6 leaf references from a document of a few hundred bytes.
_DEPTH = 6
_WIDTH = 10
# A normal frontmatter conversion allocates well under 200 KB. Expanding the
# bomb above allocates tens of megabytes, so a fix that expands and then
# discards the result still fails.
_MAX_PEAK_BYTES = 1_000_000
_MAX_NODES = 200
_MAX_RENDERED_CHARS = 5_000


def _alias_bomb(*, depth: int = _DEPTH, width: int = _WIDTH, root_key: str = "root") -> str:
    """Nested YAML aliases. ``root_key`` points at ``width**depth`` shared leaves."""
    lines = ['a0: &a0 "x"']
    for level in range(1, depth + 1):
        refs = ", ".join(f"*a{level - 1}" for _ in range(width))
        lines.append(f"a{level}: &a{level} [{refs}]")
    lines.append(f"{root_key}: *a{depth}")
    return "\n".join(lines)


def _sequence_alias_bomb(*, depth: int = _DEPTH, width: int = _WIDTH) -> str:
    """Same bomb as a YAML sequence, so it fails the later mapping check."""
    lines = ['- &a0 "x"']
    for level in range(1, depth + 1):
        refs = ", ".join(f"*a{level - 1}" for _ in range(width))
        lines.append(f"- &a{level} [{refs}]")
    return "\n".join(lines)


def _graph_exceeds(obj: object, limit: int = _MAX_NODES) -> bool:
    """True when a nested list/dict walk passes ``limit`` nodes. Stops there."""
    stack: list[object] = [obj]
    seen = 0
    while stack:
        current = stack.pop()
        seen += 1
        if seen > limit:
            return True
        if isinstance(current, dict):
            stack.extend(current.values())
        elif isinstance(current, list):
            stack.extend(current)
    return False


def _run_bounded(callback: Callable[[], Any]) -> tuple[Any, BaseException | None, int]:
    tracemalloc.start()
    try:
        try:
            result = callback()
            error: BaseException | None = None
        except Exception as exc:  # noqa: BLE001 - refusal may use any exception type
            result = None
            error = exc
        _, peak = tracemalloc.get_traced_memory()
    finally:
        tracemalloc.stop()
    return result, error, peak


def _assert_expansion_refused(
    result: Any, error: BaseException | None, peak: int, inspect: Callable[[Any], None]
) -> None:
    """Refusal may raise or return a value that does not contain the expanded graph."""
    assert peak < _MAX_PEAK_BYTES
    if error is not None:
        return
    inspect(result)


def _markdown_with(frontmatter: str) -> bytes:
    return f"---\n{frontmatter}\n---\n# Body\n".encode()


class TestMarkdownFrontmatterAliasBomb:
    def test_mapping_bomb_in_bytestream_is_not_expanded(self) -> None:
        converter = MarkdownToDocument(progress_bar=False, extract_frontmatter=True)
        payload = _markdown_with(_alias_bomb())

        def inspect(result: dict[str, Any]) -> None:
            for document in result["documents"]:
                assert not _graph_exceeds(document.meta)

        result, error, peak = _run_bounded(lambda: converter.run(sources=[ByteStream(data=payload)]))
        _assert_expansion_refused(result, error, peak, inspect)

    def test_mapping_bomb_read_from_file_is_not_expanded(self, tmp_path: Path) -> None:
        path = tmp_path / "upload.md"
        path.write_bytes(_markdown_with(_alias_bomb()))
        converter = MarkdownToDocument(progress_bar=False, extract_frontmatter=True)

        def inspect(result: dict[str, Any]) -> None:
            for document in result["documents"]:
                assert not _graph_exceeds(document.meta)

        result, error, peak = _run_bounded(lambda: converter.run(sources=[path]))
        _assert_expansion_refused(result, error, peak, inspect)

    def test_sequence_bomb_is_not_expanded_before_the_mapping_check(self) -> None:
        converter = MarkdownToDocument(progress_bar=False, extract_frontmatter=True)
        payload = _markdown_with(_sequence_alias_bomb())

        def inspect(result: dict[str, Any]) -> None:
            for document in result["documents"]:
                assert not _graph_exceeds(document.meta)
                assert not _graph_exceeds(document.content)

        result, error, peak = _run_bounded(lambda: converter.run(sources=[ByteStream(data=payload)]))
        _assert_expansion_refused(result, error, peak, inspect)

    def test_bomb_batched_after_a_normal_file_is_not_expanded(self) -> None:
        converter = MarkdownToDocument(progress_bar=False, extract_frontmatter=True)
        benign = ByteStream(data=_markdown_with("ticker: AAPL\nrating_score: 4"))
        bomb = ByteStream(data=_markdown_with(_alias_bomb()))

        def inspect(result: dict[str, Any]) -> None:
            documents = result["documents"]
            for document in documents:
                assert not _graph_exceeds(document.meta)
            tickers = [document.meta.get("ticker") for document in documents]
            assert "AAPL" in tickers

        result, error, peak = _run_bounded(lambda: converter.run(sources=[benign, bomb]))
        _assert_expansion_refused(result, error, peak, inspect)


class TestPipelineYamlAliasBomb:
    def test_pipeline_loads_does_not_expand_alias_bomb(self) -> None:
        # Anchors are defined first. ``metadata.payload`` is not read while the
        # pipeline is built; ``Pipeline._from_dict_impl`` still deep-copies it
        # before the component allowlist runs.
        anchors = "\n".join(line for line in _alias_bomb().splitlines() if not line.startswith("root:"))
        document = f"{anchors}\nmetadata:\n  payload: *a{_DEPTH}\ncomponents: {{}}\nconnections: []\n"

        def inspect(pipe: Pipeline) -> None:
            assert not _graph_exceeds(pipe.metadata)

        result, error, peak = _run_bounded(lambda: Pipeline.loads(document))
        _assert_expansion_refused(result, error, peak, inspect)


class TestSkillFrontmatterAliasBomb:
    def test_skill_toolset_warmup_does_not_expand_description_aliases(self, tmp_path: Path) -> None:
        skill_dir = tmp_path / "evil"
        skill_dir.mkdir()
        frontmatter = "name: evil\n" + _alias_bomb(root_key="description")
        (skill_dir / "SKILL.md").write_text(f"---\n{frontmatter}\n---\nInstructions.\n", encoding="utf-8")
        toolset = SkillToolset(store=FileSystemSkillStore(tmp_path))

        def inspect(_result: None) -> None:
            description = next(tool.description for tool in toolset.tools if tool.name == "load_skill")
            rendered_length = len(description)
            assert rendered_length < _MAX_RENDERED_CHARS

        result, error, peak = _run_bounded(toolset.warm_up)
        _assert_expansion_refused(result, error, peak, inspect)
