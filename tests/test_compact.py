import pytest
import torch

from projabs.compact import CompactAttention, fit_side
from projabs.extract import AttnWeights, find_attention_sites
from projabs.patch import InputRecorder


def _weights(H=6, G=6, d=48, dh=8, seed=0, bias=True):
    g = torch.Generator().manual_seed(seed)
    r = lambda *s: torch.randn(*s, generator=g) / s[-2] ** 0.5  # noqa: E731
    b = (lambda *s: torch.randn(*s, generator=g) * 0.1) if bias else (lambda *s: None)  # noqa: E731
    return AttnWeights(r(H, d, dh), r(G, d, dh), r(G, d, dh), r(H, dh, d), b(H, dh), b(G, dh), b(G, dh), b(d))


@pytest.mark.parametrize("side", ["q", "o"])
def test_error_identity_and_monotone_energy(side):
    w = _weights()
    prev = -1.0
    for r in [0, 2, 8, 24, 48]:
        f = fit_side(w, side, r)
        # closed-form head error equals the directly computed one
        g = w.group_index()
        for h in range(w.H):
            M = (w.Wq[h] @ w.Wk[g[h]].T) if side == "q" else (w.Wv[g[h]] @ w.Wo[h])
            Mhat = f.mean + f.basis @ f.coef[h] @ f.basis.T
            assert abs(float(((M - Mhat) ** 2).sum()) - float(f.head_error[h])) < 1e-3 * (1 + float(f.head_error[h]))
        assert f.captured_energy() >= prev - 1e-9
        prev = f.captured_energy()
    assert abs(prev - 1.0) < 1e-9 and float(f.head_error.max()) < 1e-6


def test_right_subspace_tail_is_exact_for_one_sided_projection():
    # sum_h ||R_h - R_h P||^2 equals the tail of the stacked spectrum; the two-sided error can exceed it
    w = _weights(seed=1)
    f = fit_side(w, "q", 4, dtype=torch.float64)
    g = w.group_index()
    P = f.basis @ f.basis.T
    one_sided = 0.0
    for h in range(w.H):
        R = (w.Wq[h] @ w.Wk[g[h]].T).double() - f.mean
        one_sided += float(((R - R @ P) ** 2).sum())
    assert abs(one_sided - f.tail()) < 1e-6 * max(1.0, f.tail())
    assert float(f.head_error.sum()) >= one_sided - 1e-9


def test_proposition_3_2_decomposition():
    # sum_h ||M_h - Mhat_h||^2 = eps^2 + delta^2 with eps^2 the singular-value tail
    w = _weights(seed=3)
    for side in ("q", "o"):
        f = fit_side(w, side, 3, dtype=torch.float64)
        P = f.basis @ f.basis.T
        I = torch.eye(P.shape[0], dtype=torch.float64)
        g = w.group_index()
        delta2 = 0.0
        for h in range(w.H):
            M = (w.Wq[h] @ w.Wk[g[h]].T) if side == "q" else (w.Wv[g[h]] @ w.Wo[h])
            R = M.double() - f.mean
            delta2 += float((((I - P) @ R @ P) ** 2).sum())
        rep = f.bound_report()
        assert rep["tail_identity_holds"] and rep["total_at_least_tail"]
        assert abs(rep["eps2_tail"] + delta2 - rep["total_error"]) < 1e-8 * max(1.0, rep["total_error"])
        assert abs(rep["delta2_left"] - delta2) < 1e-8 * max(1.0, rep["total_error"])


@pytest.mark.parametrize("G", [6, 2])
def test_decode_step_matches_full_forward(G):
    w = _weights(G=G)
    c = CompactAttention.fit(w, 4, 8 ** -0.5).double()
    X = torch.randn(2, 9, 48, dtype=torch.float64)
    T = X.shape[1]
    mask = torch.zeros(1, 1, T, T, dtype=torch.float64).masked_fill(
        torch.ones(T, T, dtype=torch.bool).triu(1), torch.finfo(torch.float64).min)
    full = c(X, mask)
    cache = c.init_cache(X[:, :-1])
    step = c.decode_step(X[:, -1:], cache)
    assert torch.allclose(step[:, 0], full[:, -1], atol=1e-9)


def test_compact_param_count_matches_formula():
    w = _weights()
    c = CompactAttention.fit(w, 4, 1.0)
    d, H, r = 48, 6, 4
    assert c.num_params() == 2 * d * d + 2 * d * r + 2 * H * r * r + H * d + d


def test_compact_on_real_activations(tiny):
    m = tiny("bert-base-uncased")
    s = find_attention_sites(m)[0]
    ids = torch.randint(5, 500, (2, 10))
    with InputRecorder(m) as rec, torch.no_grad():
        m(input_ids=ids)
    X = rec.records[0]["X"]
    errs = []
    for r in [0, 8, s.hidden_size]:
        c = CompactAttention.fit(s.weights(), r, s.scale)
        errs.append(float((c(X) - rec.records[0]["Y"]).abs().max()))
    assert errs[-1] < 1e-4 and errs[0] >= errs[-1]
