"""Download-on-first-use for the ONNX models used by learned feature backends."""

from __future__ import annotations

import hashlib
import urllib.request
from dataclasses import dataclass
from pathlib import Path

MODELS_DIR = Path(__file__).resolve().parent.parent / "models"


@dataclass(frozen=True)
class ModelSpec:
    filename: str
    url: str
    sha1: str


# Same file and checksum as OpenCV's own test-data registry (opencv_extra download_models.py).
XFEAT = ModelSpec(
    "xfeat.onnx",
    "https://raw.githubusercontent.com/YangGuanyuhan/lightglue_opencv_project/main/model/xfeat.onnx",
    "0d8bdfff4e123e5e0c04b9fe3b52e46555b8ba2c",
)


def ensure(spec: ModelSpec) -> Path:
    path = MODELS_DIR / spec.filename
    if not path.is_file():
        MODELS_DIR.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".part")
        urllib.request.urlretrieve(spec.url, tmp)
        digest = hashlib.sha1(tmp.read_bytes()).hexdigest()
        if digest != spec.sha1:
            tmp.unlink()
            raise RuntimeError(f"{spec.filename}: checksum {digest} != expected {spec.sha1}")
        tmp.rename(path)
    return path
