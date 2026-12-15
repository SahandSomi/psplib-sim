from __future__ import annotations

from pathlib import Path

import pytest

import psplib_sim as ps
from conftest import apply_marks, needs
from psplib_sim.cli import main

TOY = Path(ps.__file__).parent / "toy"


def test_info(capsys):
    assert main(["info"]) == 0
    out = capsys.readouterr().out
    assert "psplib-sim" in out and "data folder" in out


def test_info_on_a_file(capsys):
    assert main(["info", str(TOY / "toy_mm.mm")]) == 0
    assert "toy_mm" in capsys.readouterr().out


def test_benchmark_on_files(capsys, tmp_path):
    csv = tmp_path / "out.csv"
    rc = main(
        [
            "benchmark",
            "--set",
            str(TOY / "toy_sm.sm"),
            "--set",
            str(TOY / "*.mm"),
            "--passes",
            "3",
            "--csv",
            str(csv),
        ]
    )
    assert rc == 0
    assert "gap_lb%" in capsys.readouterr().out
    assert len(csv.read_text().strip().splitlines()) == 1 + 1 + 2


def test_benchmark_needs_a_set():
    assert main(["benchmark"]) == 2


def test_version(capsys):
    with pytest.raises(SystemExit):
        main(["--version"])
    assert ps.__version__ in capsys.readouterr().out


@apply_marks(*needs("sm:j30"))
def test_info_on_a_set(capsys):
    assert main(["info", "sm:j30"]) == 0
    assert "480 instances" in capsys.readouterr().out
