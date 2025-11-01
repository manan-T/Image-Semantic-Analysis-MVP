import pathlib

from drshym.ckpt import resolve_ckpt


def test_resolve_ckpt_glob_and_single_file(tmp_path: pathlib.Path):
    ckpt1 = tmp_path / "model_a.pth"
    ckpt2 = tmp_path / "model_b.pth"
    ckpt1.write_bytes(b"fake")
    ckpt2.write_bytes(b"fake")
    # exact path
    assert resolve_ckpt(str(ckpt1)) == str(ckpt1)
    # glob picks latest alphabetically/time depending on your impl; ensure non-empty
    resolved = resolve_ckpt(str(tmp_path / "model_*.pth"))
    assert resolved in (str(ckpt1), str(ckpt2))
