from __future__ import annotations

import re
from pathlib import Path

import numpy as np
import pytest

import psplib_sim as ps
from conftest import MM_SAMPLE, SM_SAMPLE, apply_marks, has_set, needs
from psplib_sim import datasets as D


def _header_counts(text: str) -> dict:
    """Read counts straight from a PSPLIB file, independently of the parser."""

    def field(pat: str) -> int:
        return int(re.search(pat, text).group(1))

    out = {
        "jobs": field(r"jobs \(incl\. supersource/sink \)\s*:\s*(\d+)"),
        "R": field(r"- renewable\s*:\s*(\d+)"),
        "N": field(r"- nonrenewable\s*:\s*(\d+)"),
        "D": field(r"- doubly constrained\s*:\s*(\d+)"),
        "mpm": field(r"PROJECT INFORMATION:\s*\n.*\n\s*(?:\d+\s+){5}(\d+)"),
    }
    sec = text.split("PRECEDENCE RELATIONS:")[1].split("****")[0].strip().splitlines()[1:]
    modes, succ = [], []
    for line in sec:
        tok = [int(x) for x in line.split()]
        modes.append(tok[1])
        succ.append(sorted(x - 1 for x in tok[3 : 3 + tok[2]]))
    out["modes"] = modes
    out["succ"] = succ
    return out


def _check_file(path: Path) -> None:
    text = path.read_text()
    h = _header_counts(text)
    inst = ps.parse_psplib(path)
    assert inst.n_jobs == h["jobs"]
    assert inst.n_renewable == h["R"] + h["D"]
    assert inst.n_nonrenewable == h["N"] + h["D"]
    assert inst.n_modes_per_job.tolist() == h["modes"]
    assert [sorted(inst.successors(j).tolist()) for j in range(inst.n_jobs)] == h["succ"]
    assert inst.meta["mpm_time"] == h["mpm"]
    assert np.all(inst.duration >= 0)
    assert inst.problem == path.suffix.lstrip(".")


def test_toy_files_parse(toy_sm, toy_mm):
    for name in ("toy_sm", "toy_mm", "toy_mm_infeasible"):
        path = next(Path(ps.__file__).parent.joinpath("toy").glob(f"{name}.*"))
        _check_file(path)
    assert toy_sm.problem == "sm" and toy_sm.n_nonrenewable == 0
    assert toy_mm.problem == "mm" and toy_mm.n_modes == 17
    assert toy_mm.mode_index(3, 2) == toy_mm.modes_of(3).start + 1
    assert list(toy_mm.resource_names) == ["R1", "R2", "N1", "N2"]


def test_arrays_are_read_only(toy_mm):
    with pytest.raises(ValueError):
        toy_mm.duration[0] = 5


def test_crlf_and_extra_blank_lines(toy_mm):
    path = Path(ps.__file__).parent / "toy" / "toy_mm.mm"
    text = path.read_text().replace("\n", "\r\n\r\n")
    inst = ps.parse_psplib_text(text, name="crlf")
    assert inst.n_modes == toy_mm.n_modes
    assert np.array_equal(inst.n_demand, toy_mm.n_demand)


def test_doubly_constrained_resource_becomes_two():
    path = Path(ps.__file__).parent / "toy" / "toy_sm.sm"
    text = path.read_text()
    # turn the second renewable resource into a doubly constrained one
    text = re.sub(r"- renewable(\s*):\s*2", r"- renewable\1:  1", text)
    text = re.sub(r"- doubly constrained(\s*):\s*0", r"- doubly constrained\1:  1", text)
    inst = ps.parse_psplib_text(text, name="dc")
    assert inst.n_renewable == 2 and inst.n_nonrenewable == 1
    # the D resource's capacity is used for both parts
    assert inst.n_cap[0] == inst.r_cap[1]


def test_bad_file_raises():
    with pytest.raises(ps.PSPLIBFormatError):
        ps.parse_psplib_text("not a psplib file", name="bad")


def test_from_data_roundtrip(chain):
    assert chain.n_jobs == 6 and chain.n_modes == 6
    assert chain.successors(2).tolist() == [3, 4]
    assert chain.predecessors(3).tolist() == [1, 2]
    with pytest.raises(ps.InstanceError):
        ps.Instance.from_data(modes=[[(1, [1], [])]], successors=[[0]], r_cap=[1])  # cycle


def test_solution_file_parse(tmp_path):
    p = tmp_path / "j30opt.sm"
    p.write_text(
        "Some header text\n"
        "Par  Inst  Makespan  CPU-Time[sec]\n"
        "-------------------------------------\n"
        "  1   1      43       0.1\n"
        "  1   2      47       0.3\n"
        " 48  10   16384\n"
    )
    rows = ps.parse_solutions(p)
    assert [(r.parameter, r.instance, r.value) for r in rows] == [
        (1, 1, 43),
        (1, 2, 47),
        (48, 10, 16384),
    ]


@apply_marks(pytest.mark.slow, *needs("sm:j30"))
@pytest.mark.parametrize("spec", SM_SAMPLE + MM_SAMPLE)
def test_every_file_of_a_set_parses(spec):
    if not has_set(spec):
        pytest.skip(f"{spec} not downloaded")
    for path in D.instance_files(spec):
        _check_file(path)


@apply_marks(*needs("sm:j30"))
def test_sample_of_every_downloaded_set_parses():
    for mode, names in (("sm", D.SM_SETS), ("mm", D.MM_SETS)):
        for name in names:
            spec = f"{mode}:{name}"
            if has_set(spec):
                files = D.instance_files(spec)
                for path in files[:: max(1, len(files) // 5)]:
                    _check_file(path)
