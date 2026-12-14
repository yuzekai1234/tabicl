"""Regression checks for classification memory and support retrieval (run on the server)."""

import pytest
import torch

from tabicl._model._selective import (
    RowMemory,
    cosine_neighbors,
    predict_rows,
    read_context,
    read_with_landmarks,
    stratified_indices,
)
from tabicl._model.learning import ICLearning
from tabicl._model._pages import Pages, batched_pages, read_pages
from tabicl._model._panels import panel_logits
from tabicl._model._prefix import prefix_logits
from tabicl._model._transport import transport_logits
from tabicl._model._reader import ResidualReader
from tabicl._model._guide import GlobalGuide
from tabicl._model._selective_cache import SelectiveCache
from tabicl._model._active import choose_active, cyclic_indices
from tabicl._model._routing import routing_pair
from tabicl._model.inference_config import InferenceConfig
from tabicl._model.tabicl import TabICL


@pytest.fixture
def case():
    """Return a small untrained head and one fixed table."""
    torch.manual_seed(203)
    predictor = ICLearning(
        max_classes=5, out_dim=5, d_model=16, num_blocks=2, nhead=2,
        dim_feedforward=32, zero_init=False, ssmax=True,
    ).eval()
    keys, query = torch.randn(21, 16), torch.randn(7, 16)
    y = torch.tensor([0] * 14 + [1] * 6 + [2])
    support = predictor.prepare_repr_cache(keys[None].clone(), y[None])[0]
    return predictor, RowMemory(keys, support, query, y, 3)


@pytest.mark.parametrize("k", [1, 2, 3, 7, 11, 19, 21])
def test_stratified_budget(case, k):
    """The sampling budget is exact, with coverage whenever possible."""
    _, m = case
    ids = stratified_indices(m.labels, k, 10)
    assert len(ids) == len(ids.unique()) == k
    if k >= m.n_classes:
        assert len(m.labels[ids].unique()) == m.n_classes
    assert torch.equal(ids, stratified_indices(m.labels, k, 10))


def test_full_matches_label_injection_once(case):
    """Class shuffling and selection must never cause a second label addition."""
    p, m = case
    dense = p._icl_predictions(torch.cat((m.keys, m.query))[None], m.labels[None])[0, len(m.keys):, :3]
    for method in ("full", "shared", "cosine", "baked"):
        torch.testing.assert_close(predict_rows(p, m, method, len(m.keys), 1), dense)


def test_cyclic_exposure_counts_and_class_equivariance():
    labels = torch.tensor([2] * 4 + [1] * 16 + [0] * 29)
    permuted = torch.tensor([2, 0, 1])[labels]
    ids = [cyclic_indices(labels, 12, 4, v) for v in range(11)]
    for v, ix in enumerate(ids):
        assert len(ix) == len(ix.unique()) == 12
        assert len(labels[ix].unique()) == 3
        assert torch.equal(ix, cyclic_indices(permuted, 12, 4, v))
    counts = torch.bincount(torch.cat(ids), minlength=len(labels))
    for c in labels.unique():
        exposure = counts[labels == c]
        assert exposure.max() - exposure.min() <= 1


def test_cyclic_disjoint_batches_when_every_class_has_capacity():
    y = torch.arange(96) % 3
    contexts = torch.cat([cyclic_indices(y, 24, 567, i) for i in range(4)])
    assert torch.equal(contexts.sort().values, torch.arange(len(y)))


def test_global_maps_are_support_only_and_permutation_invariant():
    torch.manual_seed(62)
    features = torch.randn(2, 3, 23, 8)
    labels = torch.randn(2, 3, 23, 8)
    ids = torch.arange(7).expand(2, -1)
    ref = GlobalGuide.fit(features, labels, ids)
    order = torch.randperm(23)
    shuffled = GlobalGuide.fit(features[:, :, order], labels[:, :, order], order.argsort()[ids])
    torch.testing.assert_close(ref.complete, shuffled.complete)
    torch.testing.assert_close(ref.missing, shuffled.missing)
    full = GlobalGuide.fit(features, labels, order.expand(2, -1))
    torch.testing.assert_close(full.missing, torch.zeros_like(full.missing))


@pytest.mark.parametrize("scope", ["both", "query"])
def test_global_guide_gradients_and_cached_equivalence(case, scope):
    p, m = case
    reader = ResidualReader(16, (0, 1), 2, 8, scope=scope, guidance=True).eval()
    for layer in [*reader.route.values(), *reader.output.values(), *reader.guide_route.values()]:
        torch.nn.init.normal_(layer.weight, std=0.12)
    ids = stratified_indices(m.labels, 8, 5)[None]
    args = (p, m.support[None].detach(), m.keys[None], m.query[None], ids)
    out = reader(*args)
    unconditioned = reader(*args, use_guide=False)
    assert not torch.allclose(out, unconditioned)
    cache = reader.prefill(p, args[1], args[2], ids)
    actual = reader.read_cache(p, args[3][:, :1], cache)
    torch.testing.assert_close(actual, out[:, :1], atol=2e-5, rtol=2e-5)
    out.sum().backward()
    for v in reader.parameters():
        assert v.grad is not None and v.grad.isfinite().all()
    assert reader.label_projection.weight.grad.abs().sum() > 0


def test_local_is_inductive_and_preserves_all_classes(case):
    """Independent queries may lack a class in their neighbors, but output width stays fixed."""
    p, m = case
    ids = cosine_neighbors(m.keys, m.query, 2)
    expected = torch.cat([
        read_context(p, m.support[ix][None], q[None, None], 3)[0] for ix, q in zip(ids, m.query)
    ])
    before = m.support.clone()
    for batch_tokens in (3, 10, 1024):
        actual = predict_rows(p, m, "cosine", 2, 0, batch_tokens)
        assert actual.shape == (len(m.query), 3)
        torch.testing.assert_close(actual, expected)
    torch.testing.assert_close(m.support, before)


def test_anchors_and_query_side_keys(case):
    """Anchors count toward K even when a query would already retrieve them."""
    p, m = case
    m.query_keys = m.keys.flip(0)
    anchors = stratified_indices(m.labels, 3, 7)
    ids = cosine_neighbors(m.query_keys, m.query, 12, anchors)
    for group in ids:
        assert len(group.unique()) == 12
        assert torch.isin(anchors, group).all()
    expected = read_context(p, m.support[ids], m.query[:, None], m.n_classes)
    torch.testing.assert_close(predict_rows(p, m, "dual_mixed", 12, 7), expected[:, 0])


def test_dense_landmarks_reproduce_full(case):
    """All rows as landmarks give exactly the full ICL information flow."""
    p, m = case
    full = predict_rows(p, m, "full", 21, 0)
    torch.testing.assert_close(read_with_landmarks(p, m, torch.arange(21)), full)


@pytest.mark.parametrize("method", ["landmarks", "rotate", "attn", "attn_mixed"])
def test_retrieval_batch_invariance(case, method):
    """The same query gets the same logits when other queries are absent."""
    p, m = case
    output = predict_rows(p, m, method, 6, 0)
    one = RowMemory(m.keys, m.support, m.query[:1], m.labels, m.n_classes)
    torch.testing.assert_close(output[:1], predict_rows(p, one, method, 6, 0))


@pytest.mark.parametrize("k,anchors", [(1, 0), (5, 2), (6, 1), (7, 0), (19, 3), (21, 0)])
def test_shared_pages(case, k, anchors):
    """Every row is reachable, and padding/grouping leave the output unchanged."""
    p, m = case
    pages = Pages.build(m.keys, m.labels, k, 7, anchors)
    assert len(pages.rows.unique()) == len(m.keys)
    assert all(len(row.unique()) == k for row in pages.rows)
    assert (pages.rows[pages.owner] == pages.candidates[:, None]).any(-1).all()
    route = pages.route(m.keys, m.query)
    assert route[0] == pages.route(m.keys, m.query[:1])[0]
    direct = read_context(p, m.support[pages.rows[route]], m.query[:, None], m.n_classes)[:, 0]
    for batch in (1, 35, 1024):
        torch.testing.assert_close(read_pages(p, m, pages, route, batch), direct)


@pytest.mark.parametrize("mode", ["panel", "shuffle", "local_panel", "hybrid_panel"])
def test_panels_match_dense_at_full_budget(case, mode):
    """Panel flattening may permute keys, but each query sees exactly one copy of every row."""
    p, m = case
    actual = panel_logits(p, m.support[None], m.query[None], 21, 9, mode, m.keys[None])
    torch.testing.assert_close(actual[0, :, :3], predict_rows(p, m, "full", 21, 9))


def test_panels_preserve_all_query_keys(case):
    """Compare with an explicit reference including a short final panel and gradient flow."""
    p, m = case
    support = torch.stack((m.support, m.support.flip(0))).detach().requires_grad_()
    query = torch.stack((m.query, m.query.flip(0)))
    k = 8
    actual = panel_logits(p, support, query, k, 5, "panel")
    perm = torch.randperm(21, generator=torch.Generator().manual_seed(5))
    h = support[:, perm]
    first, last = p.tf_icl.blocks
    q = first(query, k=h, v=h)
    parts = [first(h[:, :8]), first(h[:, 8:16]), first(torch.cat((h[:, 16:], h[:, :3]), 1))[:, :5]]
    h = torch.cat(parts, dim=1)
    q = last(q, k=h, v=h)
    expected = p.decoder(p.ln(q) if p.norm_first else q)
    torch.testing.assert_close(actual, expected)
    actual.sum().backward()
    assert torch.isfinite(support.grad).all() and (support.grad.abs().sum(-1) > 0).all()


def test_prefix_controls(case):
    """The depth endpoints are the same subset and dense models; depth one is exact at the cut."""
    p, m = case
    ids = stratified_indices(m.labels, 9, 44)[None]
    args = p, m.support[None], m.query[None], ids
    torch.testing.assert_close(prefix_logits(*args, 0)[0, :, :3], predict_rows(p, m, "shared", 9, 44))
    torch.testing.assert_close(prefix_logits(*args, 2)[0, :, :3], predict_rows(p, m, "full", 9, 44))
    first, second = p.tf_icl.blocks
    h = first(torch.cat((m.support, m.query))[None], train_size=21)
    x = second(torch.cat((h[:, ids[0]], h[:, 21:]), dim=1), train_size=9)[:, 9:]
    torch.testing.assert_close(prefix_logits(*args, 1), p.decoder(p.ln(x) if p.norm_first else x))


@pytest.mark.parametrize("mode", ["static", "class", "near", "same"])
def test_transport_limits(case, mode):
    """Reading every active row is exact; no query can affect another query."""
    p, m = case
    args = p, m.support[None], m.query[None], m.keys[None], m.labels[None]
    ids = torch.randperm(len(m.keys))[None]
    expected = predict_rows(p, m, "full", 1, 0)
    torch.testing.assert_close(transport_logits(*args, ids, mode, 0)[0, :, :3], expected)
    ids = ids[:, :7]
    partial = transport_logits(*args, ids, mode, 1)
    single = transport_logits(*args[:2], m.query[None, :1], *args[3:], ids, mode, 1)
    torch.testing.assert_close(single, partial[:, :1])
    assert torch.isfinite(partial).all()


@pytest.mark.parametrize("method", ["blend", "blend_global", "blend_wide"])
def test_mixture_independence(case, method):
    """A change to query order, companions or padding must not affect its prediction."""
    p, m = case
    batched = predict_rows(p, m, method, 5, 27)
    for index in (0, 3, 6):
        one = RowMemory(m.keys, m.support, m.query[index:index + 1], m.labels, m.n_classes)
        actual = predict_rows(p, one, method, 5, 27, 2)
        torch.testing.assert_close(actual[0], batched[index])


@pytest.mark.parametrize("mode", ["pages", "pages_mixed", "blend"])
def test_batched_page_training(case, mode):
    """Compare training logits with two independent inferences, including gradients and small batches."""
    p, m = case
    keys = torch.stack((m.keys, m.keys.flip(0)))
    y = torch.stack((m.labels, m.labels.flip(0)))
    support = torch.stack((m.support, m.support.flip(0))).detach().requires_grad_()
    query = torch.stack((m.query, -m.query))
    out = batched_pages(p, support, keys, query, y, 6, 71, mode != "pages", mode == "blend", batch_tokens=11)
    for i in range(2):
        one = RowMemory(keys[i], support[i], query[i], y[i], 5)
        torch.testing.assert_close(out[i], predict_rows(p, one, mode, 6, 71 + i))
    out.sum().backward()
    assert torch.isfinite(support.grad).all() and (support.grad.abs().sum((1, 2)) > 0).all()


def test_residual_reader_limits(case):
    """A zero-initialized reader is the baseline, and a full active set cancels exactly."""
    p, m = case
    reader = ResidualReader(16, (0, 1), 2, 8)
    ids = stratified_indices(m.labels, 6, 31)
    args = p, m.support[None], m.keys[None], m.query[None]
    pred = reader(*args, ids[None])
    torch.testing.assert_close(pred[0, :, :3], predict_rows(p, m, "shared", 6, 31))
    pred.sum().backward()
    assert reader.output["0"].weight.grad.abs().sum() > 0
    for proj in reader.output.values():
        torch.nn.init.normal_(proj.weight, std=0.1)
    exact = reader(*args, torch.randperm(21)[None])
    torch.testing.assert_close(exact[0, :, :3], predict_rows(p, m, "full", 21, 31))
    one = reader(*args[:3], m.query[None, :1], ids[None])
    torch.testing.assert_close(one, reader(*args, ids[None])[:, :1])
    reader.zero_grad()
    reader(*args[:1], m.support[None].detach(), *args[2:], ids[None]).sum().backward()
    assert all(v.grad is not None and v.grad.isfinite().all() for v in reader.parameters())


@pytest.mark.parametrize("dynamic", [True, False])
@pytest.mark.parametrize("scope", ["both", "query", "support"])
@pytest.mark.parametrize("subtract", [True, False])
def test_reader_cache(case, subtract, scope, dynamic):
    """Every layer stores K states and a shared memory stores all N exactly once."""
    p, m = case
    reader = ResidualReader(16, (0, 1), 2, 8, scope=scope, dynamic=dynamic).eval()
    for proj in [*reader.output.values(), *reader.route.values()]:
        torch.nn.init.normal_(proj.weight, std=0.07)
    ids = stratified_indices(m.labels, 8, 5)[None]
    cache = reader.prefill(p, m.support[None], m.keys[None], ids, subtract)
    assert all(layer.key.size(-2) == 8 for layer in cache.deep)
    assert cache.memory.full.key.size(-2) == 21
    expected = reader(p, m.support[None], m.keys[None], m.query[None], ids, subtract)
    if not dynamic:
        assert all(not v.requires_grad for v in reader.route.parameters())
        for layer in reader.route.values():
            torch.nn.init.normal_(layer.weight)
        assert not ResidualReader(**reader.config).dynamic
    predicted = torch.cat([reader.read_cache(p, q[None], cache) for q in m.query.split(3)], dim=1)
    torch.testing.assert_close(predicted, expected)


@pytest.mark.parametrize("scope,length", [("both", 15), ("query", 7), ("support", 8)])
def test_reader_scope_reduces_actual_reads_and_retains_gradients(case, scope, length):
    p, m = case
    reader = ResidualReader(16, (0, 1), 2, 8, scope=scope)
    for layer in reader.output.values():
        torch.nn.init.normal_(layer.weight, std=0.07)
    reconstructed = ResidualReader(**reader.config)
    assert reconstructed.scope == scope
    ids = stratified_indices(m.labels, 8, 5)[None]
    sizes = []
    hook = reader.route["0"].register_forward_pre_hook(lambda mod, args: sizes.append(args[0].size(1)))
    out = reader(p, m.support[None], m.keys[None], m.query[None], ids)
    hook.remove()
    assert sizes == [length]
    out.sum().backward()
    assert all(v.grad is not None and v.grad.isfinite().all() for v in reader.parameters())


@torch.no_grad()
def test_end_to_end_selective_cache():
    """Column caching, class ordering and label injection match a cold single-view call."""
    torch.manual_seed(814)
    model = TabICL(
        max_classes=3, embed_dim=16, col_num_blocks=2, col_nhead=2, col_num_inds=8,
        row_num_blocks=2, row_nhead=2, row_num_cls=2, icl_num_blocks=2, icl_nhead=2,
    ).eval()
    reader = ResidualReader(32, (0, 1), 2, 8).eval()
    for proj in [*reader.output.values(), *reader.route.values()]:
        torch.nn.init.normal_(proj.weight, std=0.03)
    config = InferenceConfig()
    config.update_from_dict({name: dict(device=torch.device("cpu"), use_amp=False, use_fa3=False, offload=False)
                             for name in ("COL_CONFIG", "ROW_CONFIG", "ICL_CONFIG")})
    x, y = torch.randn(31, 7), (torch.arange(23) % 3).float()
    m = RowMemory.encode(model, x, y, config, 3)
    cold = predict_rows(model.icl_predictor, m, "reader_delta", 9, 5, reader=reader)
    cache = SelectiveCache.prefill(model, reader, x[:23], y, config, 9, 5)
    assert cache.storage_bytes > 0 and not model.has_cache
    warm = torch.cat([cache.logits(model, reader, q, config) for q in x[23:].split(3)])
    torch.testing.assert_close(warm, cold, atol=2e-5, rtol=2e-5)


@pytest.mark.parametrize("mode", ["cells", "coverage", "conflict"])
@pytest.mark.parametrize("k", [1, 3, 7, 12, 21])
def test_active_rows(case, k, mode):
    """Selection is seeded and exact even for ties, singleton classes and odd budgets."""
    _, m = case
    for keys in (m.keys, torch.ones_like(m.keys)):
        ids = choose_active(keys, m.labels, k, 13, mode)
        assert len(ids) == len(torch.unique(ids)) == k
        assert torch.equal(ids, choose_active(keys, m.labels, k, 13, mode))
        if k >= m.n_classes:
            assert len(m.labels[ids].unique()) == m.n_classes
        if mode == "cells":
            ref = stratified_indices(m.labels, k, 13)
            assert torch.equal(torch.bincount(m.labels[ids]), torch.bincount(m.labels[ref]))


def test_hybrid_reader(case):
    """Both branches receive gradients and both vanish at full coverage."""
    p, m = case
    reader = ResidualReader(16, (0, 1), 2, 8, hybrid=True).eval()
    args = p, m.support[None], m.keys[None], m.query[None]
    ids = torch.randperm(len(m.keys))[None]
    reader(*args, ids[:, :5]).sum().backward()
    for modules in (reader.absolute, reader.output):
        for proj in modules.values():
            assert proj.weight.grad.abs().sum() > 0
            torch.nn.init.normal_(proj.weight, std=0.07)
    torch.testing.assert_close(reader(*args, ids)[0, :, :3], predict_rows(p, m, "full", 1, 0))
    cache = reader.prefill(p, args[1], args[2], ids[:, :5])
    torch.testing.assert_close(reader(*args, ids[:, :5]), reader.read_cache(p, args[3], cache))


@pytest.mark.parametrize("mode", ["raw", "cal", "center"])
def test_routing_uses_only_support_statistics(case, mode):
    """Adding a query, even one with extreme values, cannot alter support routing geometry."""
    p, m = case
    m.raw = torch.randn(28, 4)
    m.probe_ids = torch.arange(10)
    m.probe_keys = m.keys[:10] + 0.2
    keys, query = routing_pair(m, mode)
    logits = predict_rows(p, m, mode + "_blend", 7, 11)
    m.query = torch.cat((m.query, torch.ones_like(m.query[:1]) * 100))
    m.raw = torch.cat((m.raw, torch.ones_like(m.raw[:1]) * 100))
    updated, more = routing_pair(m, mode)
    torch.testing.assert_close(updated, keys)
    torch.testing.assert_close(more[:-1], query)
    torch.testing.assert_close(predict_rows(p, m, mode + "_blend", 7, 11)[:-1], logits)


@pytest.mark.parametrize("d", [1, 11, 64, 129])
def test_geometry_reader(case, d):
    """Only support features determine the kernel, with a bounded-width sketch for wide tables."""
    p, m = case
    reader = ResidualReader(16, (0, 1), 2, 8, geometry=True).eval()
    for layer in reader.output.values():
        torch.nn.init.normal_(layer.weight, std=0.1)
    ids = torch.randperm(21)[None, :7]
    raw = torch.randn(1, 28, d)
    raw[:, :, 0] = 1
    args = p, m.support[None], m.keys[None], m.query[None]
    result = reader(*args, ids, raw=raw)
    cache = reader.prefill(p, m.support[None], m.keys[None], ids, raw=raw[:, :21])
    logits = reader.read_cache(p, m.query[None, :3], cache, raw=raw[:, 21:24])
    torch.testing.assert_close(result[:, :3], logits)
    assert cache.memory.full.key.size(-1) <= 8 + 64
    raw[:, 24:] = 1e6
    torch.testing.assert_close(reader(*args, ids, raw=raw)[:, :3], logits)
    reader(*args, ids, raw=raw).sum().backward()
    assert all(v.grad is not None and v.grad.isfinite().all() for v in reader.parameters())
