import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
for entry in (ROOT, ROOT / "api", ROOT / "scripts"):
    if str(entry) not in sys.path:
        sys.path.insert(0, str(entry))

DATA_DIR = ROOT / "data" / "sample_policies"
MANIFEST_PATH = DATA_DIR / "manifest.yaml"


@pytest.fixture(scope="session")
def data_dir() -> Path:
    return DATA_DIR


@pytest.fixture(scope="session")
def manifest_path() -> Path:
    return MANIFEST_PATH


@pytest.fixture(scope="session")
def all_manifest_docs(manifest_path):
    from services.manifest import load_manifest

    return load_manifest(manifest_path)
