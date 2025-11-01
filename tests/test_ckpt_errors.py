import os
import pathlib
import time

import pytest

from drshym.ckpt import resolve_ckpt


def test_resolve_ckpt_no_match_raises(tmp_path: pathlib.Path):
    with pytest.raises(FileNotFoundError):
        resolve_ckpt(str(tmp_path / "nope_*.pth"))


def test_resolve_ckpt_prefers_newest_by_mtime(tmp_path: pathlib.Path):
    a = tmp_path / "old.pth"
    a.write_bytes(b"x")
    time.sleep(0.01)
    b = tmp_path / "new.pth"
    b.write_bytes(b"x")
    # touch mtimes explicitly in case FS resolution is coarse
    os.utime(a, (time.time() - 10, time.time() - 10))
    os.utime(b, None)
    resolved = resolve_ckpt(str(tmp_path / "*.pth"))
    assert resolved.endswith("new.pth")
