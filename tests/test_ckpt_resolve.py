import pathlib

from drshym.ckpt import resolve_ckpt


def test_resolve_ckpt_single_and_glob(tmp_path: pathlib.Path):
    a = tmp_path / "m_a.pth"
    a.write_bytes(b"x")
    b = tmp_path / "m_b.pth"
    b.write_bytes(b"x")
    # exact path returns itself
    assert resolve_ckpt(str(a)) == str(a)
    # glob returns one of them (impl-dependent)
    resolved = resolve_ckpt(str(tmp_path / "m_*.pth"))
    assert resolved in (str(a), str(b))
