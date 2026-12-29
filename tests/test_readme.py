"""The README quickstart must run as written."""

from __future__ import annotations

import re
from pathlib import Path

import pytest

import fifty_rag

README = Path(__file__).parent.parent / "README.md"
BLOCKS = re.findall(r"```python\n(.*?)```", README.read_text(encoding="utf-8"), re.DOTALL)


def test_quickstart_runs(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    (tmp_path / "docs").mkdir()
    (tmp_path / "docs" / "other.txt").write_text("Office opens at nine.")
    (tmp_path / "docs" / "refunds.md").write_text("# Refunds\n\nThe refund window is 30 days.")
    monkeypatch.chdir(tmp_path)
    exec(compile(BLOCKS[0], "README.md", "exec"), {})
    first, *_ = capsys.readouterr().out.splitlines()
    assert "refunds.md" in first
    assert "('Refunds',)" in first


def test_every_example_is_valid_python_and_imports_exist() -> None:
    for block in BLOCKS:
        compile(block, "README.md", "exec")
        for names in re.findall(r"from fifty_rag import (.+)", block):
            assert all(hasattr(fifty_rag, name.strip()) for name in names.split(","))


def test_all_exports_exist() -> None:
    assert all(hasattr(fifty_rag, name) for name in fifty_rag.__all__)
