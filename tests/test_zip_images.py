"""Images can be read from a zip member without extracting (large samples)."""

import io
import zipfile

import numpy as np
from PIL import Image

import g07.constants as C
from g07.data import osv5m


def test_read_image_from_zip_equals_plain_file(tmp_path, monkeypatch):
    monkeypatch.setattr(C, "OSV5M", tmp_path)
    buffer = io.BytesIO()
    Image.fromarray(np.random.default_rng(0).integers(0, 255, (32, 48, 3), dtype=np.uint8)).save(
        buffer, format="PNG"
    )
    (tmp_path / "images" / "train").mkdir(parents=True)
    (tmp_path / "plain.png").write_bytes(buffer.getvalue())
    with zipfile.ZipFile(tmp_path / "images" / "train" / "00.zip", "w") as zf:
        zf.writestr("00/1.png", buffer.getvalue())

    plain = np.asarray(osv5m.read_image("plain.png"))
    from_zip = np.asarray(osv5m.read_image("images/train/00.zip::00/1.png"))
    assert plain.shape == (32, 48, 3)
    assert np.array_equal(plain, from_zip)
