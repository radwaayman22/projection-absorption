"""Execute every notebook in offline mode (tiny random models, no download)."""

import os
from pathlib import Path

import pytest

nbformat = pytest.importorskip("nbformat")
nbclient = pytest.importorskip("nbclient")

NB_DIR = Path(__file__).resolve().parents[1] / "notebooks"


@pytest.mark.skipif(os.environ.get("PROJABS_SKIP_NOTEBOOKS") == "1", reason="notebook execution disabled")
@pytest.mark.parametrize("name", sorted(p.name for p in NB_DIR.glob("*.ipynb")))
def test_notebook_runs_offline(name, monkeypatch, tmp_path):
    monkeypatch.setenv("PROJABS_OFFLINE", "1")
    monkeypatch.setenv("HF_HUB_OFFLINE", "1")
    nb = nbformat.read(NB_DIR / name, as_version=4)
    client = nbclient.NotebookClient(nb, timeout=1200, kernel_name="python3",
                                     resources={"metadata": {"path": str(NB_DIR)}})
    client.execute()
