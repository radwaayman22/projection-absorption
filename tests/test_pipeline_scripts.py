import copy
import os
import subprocess
import sys
from pathlib import Path

import pytest
import torch

from projabs.pipeline import parse, prepare

SCRIPTS = Path(__file__).resolve().parents[1] / "scripts"


def test_parse():
    v = parse("compact+prune30+int8")
    assert (v.form, v.prune, v.quant) == ("compact", 0.3, "int8")
    assert parse("int4").quant == "nf4"
    with pytest.raises(ValueError):
        parse("compact+fp8")


@pytest.mark.parametrize("rank", [0, 3])
def test_prepare_honours_rank(tiny, rank):
    m = copy.deepcopy(tiny("bert-base-uncased", head="seq-cls", num_labels=2))
    ctx, info = prepare(m, "compact", rank=rank)
    assert info["rank"] == rank
    assert all(b.rank == rank for b in info["_blocks"].values())
    with ctx():
        m(input_ids=torch.randint(5, 500, (1, 6)))


@pytest.mark.parametrize("variant", ["compact+int8", "compact+nf4", "compact+prune30+int8"])
def test_rank_zero_with_compression(tiny, variant):
    m = copy.deepcopy(tiny("bert-base-uncased", head="seq-cls", num_labels=2))
    ctx, info = prepare(m, variant, rank=0)
    with ctx():
        m(input_ids=torch.randint(5, 500, (1, 6)))
    assert info["stored_bytes"] > 0


def test_prepare_combined_storage(tiny):
    m = copy.deepcopy(tiny("gpt2", head="causal-lm"))
    _, dense = prepare(copy.deepcopy(m), "dense")
    _, comb = prepare(m, "compact+prune30+int8", rank=4)
    assert comb["nonzero_params"] < comb["total_params"] < dense["total_params"]
    assert comb["stored_bytes"] < dense["stored_bytes"]


@pytest.mark.parametrize("script", sorted(p.name for p in SCRIPTS.glob("*.py")))
def test_script_help(script):
    r = subprocess.run([sys.executable, str(SCRIPTS / script), "--help"], capture_output=True, text=True,
                       timeout=120)
    assert r.returncode == 0, r.stderr


@pytest.mark.skipif(os.environ.get("PROJABS_SKIP_SMOKE") == "1", reason="smoke run disabled")
def test_full_smoke_pipeline():
    r = subprocess.run([sys.executable, str(SCRIPTS / "run_all.py"), "smoke"], capture_output=True, text=True,
                       timeout=1800)
    assert r.returncode == 0, r.stdout[-4000:] + r.stderr[-4000:]
    assert "smoke test passed" in r.stdout
