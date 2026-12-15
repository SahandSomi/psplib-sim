from __future__ import annotations

import io
import json
import zipfile
from pathlib import Path

import pytest

import psplib_sim as ps
from psplib_sim import datasets as D


def test_parse_set_spec():
    assert D.parse_set_spec("sm:j30") == ("sm", "j30")
    assert D.parse_set_spec("J30.MM") == ("mm", "j30")
    assert D.parse_set_spec("j30/sm") == ("sm", "j30")
    assert D.parse_set_spec("j120") == ("sm", "j120")
    assert D.parse_set_spec("c15") == ("mm", "c15")
    with pytest.raises(ValueError, match="exists as"):
        D.parse_set_spec("j30")
    with pytest.raises(ValueError):
        D.parse_set_spec("sm:c15")
    with pytest.raises(ValueError):
        D.parse_set_spec("nope")


def test_data_dir_override(monkeypatch, tmp_path):
    monkeypatch.setenv("PSPLIB_SIM_DATA", str(tmp_path))
    assert D.data_dir() == tmp_path
    assert D.data_dir(tmp_path / "x") == tmp_path / "x"
    monkeypatch.delenv("PSPLIB_SIM_DATA")
    assert D.data_dir().name == "psplib_sim"


def _zip(members: dict[str, bytes]) -> bytes:
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        for name, data in members.items():
            zf.writestr(name, data)
    return buf.getvalue()


def test_download_without_network(monkeypatch, tmp_path):
    toy = (Path(ps.__file__).parent / "toy" / "toy_sm.sm").read_bytes()
    calls = []

    def fake_fetch(url, timeout, retries):
        calls.append(url)
        if "download_dataset" in url:
            return _zip(
                {
                    "j30.sm/j301_1.sm": toy,
                    "j30.sm/j301_2.sm": toy,
                    "../../evil.sm": b"x",
                    "readme.txt": b"skip me",
                }
            )
        kind = url.rsplit("type=", 1)[1]
        value = {"opt": 9, "hrs": 9}[kind]
        return f"header\n---------\n 1  1  {value}  0.1\n 1  2  16384\n".encode()

    monkeypatch.setattr(D, "_fetch", fake_fetch)
    folders = ps.download("sm:j30", root=tmp_path, verbose=False)
    assert folders == [tmp_path / "sm" / "j30"]
    files = sorted(p.name for p in folders[0].iterdir())
    assert files == ["evil.sm", "j301_1.sm", "j301_2.sm"]  # flattened: nothing escapes
    assert not (tmp_path.parent / "evil.sm").exists()
    assert (tmp_path / "solutions" / "j30opt.sm").exists()
    manifest = json.loads((tmp_path / "manifest.json").read_text())
    assert len(manifest["raw/sm/j30.zip"]["sha256"]) == 64
    n = len(calls)
    ps.download("sm:j30", root=tmp_path, verbose=False)
    assert len(calls) == n  # everything is already present
    bounds = D.load_bounds("sm:j30", tmp_path)
    assert bounds["j301_1"].optimum == 9 and bounds["j301_1"].best_known == 9
    assert bounds["j301_2"].infeasible
    pool = ps.InstancePool("sm:j30", root=tmp_path)
    assert pool[0].meta["optimal"] == 9 and pool[0].meta["parameter"] == 1


def test_download_rejects_non_zip(monkeypatch, tmp_path):
    monkeypatch.setattr(D, "_fetch", lambda url, timeout, retries: b"<html>moved</html>")
    with pytest.raises(RuntimeError, match="zip"):
        ps.download("mm:c15", root=tmp_path, verbose=False)


def test_missing_set_message(tmp_path):
    with pytest.raises(FileNotFoundError, match="psplib-sim download"):
        ps.InstancePool("sm:j60", root=tmp_path)
