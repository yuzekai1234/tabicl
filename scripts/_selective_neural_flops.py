"""Shape ledger for one native, uncached classification view.

Use via study_selective_flops.py. Count one multiply-accumulate as two
FLOPs. Count linear maps, score products and attention mixing. No estimate
of kernel tile rounding, special functions, memory traffic or wall time.
"""

from __future__ import annotations

from collections import Counter
from contextlib import contextmanager, ExitStack
from dataclasses import asdict, dataclass
import math
from typing import Iterator
from unittest.mock import patch

from torch import Tensor, nn
from torch.nn import functional as F

from tabicl._model import attention
from tabicl._model.tabicl import TabICL


# ---- All dimensions come from the checkpoint, including the score scaling networks
PARTS = ("q", "kv", "out", "qk", "av", "ffn", "scale")
STAGES = ("col", "row", "icl")
LINEAR = ("col_stem", "col_label", "icl_label", "decoder")
NAMES = tuple(f"{part}_{op}" for part in STAGES for op in PARTS) + LINEAR
CELL_LIMIT = 1 << 19


def _work(module: nn.Module | None) -> int:
    """Per-token FLOPs for the linear layers of a sequential map."""
    if module is None:
        return 0
    return sum(2 * layer.in_features * layer.out_features
               for layer in module.modules() if isinstance(layer, nn.Linear))


@dataclass(frozen=True)
class AttentionSpec:
    """One two-projection attention block plus the actual feedforward and scale networks."""

    width: int
    heads: int
    hidden: int
    query_map: int
    length_map: int

    @classmethod
    def from_block(cls, block: nn.Module) -> AttentionSpec:
        """Read sizes directly from one block."""
        mha = block.attn
        d = mha.embed_dim
        if (mha.in_proj_weight.shape != (3 * d, d) or mha.out_proj.weight.shape != (d, d)
                or block.linear1.in_features != d or block.linear2.out_features != d
                or block.linear1.out_features != block.linear2.in_features):
            raise ValueError("Unexpected projections")
        scale = mha.ssmax_layer
        query = _work(getattr(scale, "query_mlp", None)) * mha.num_heads
        base = _work(getattr(scale, "base_mlp", None)) + _work(getattr(scale, "mlp", None))
        if base + _work(getattr(scale, "query_mlp", None)) != _work(scale):
            raise ValueError("Unrecognized score transformation")
        return cls(d, mha.num_heads, block.linear1.out_features, query, base)

    def costs(self, batches: int, target: int, source: int, calls: int) -> dict[str, int]:
        """Count Q, packed K/V, output, two attention products, FFN and length scaling."""
        if min(batches, target, source, calls) < 1 or calls > batches:
            raise ValueError("Expected positive lengths and at most one call per batch element")
        d, t, s = self.width, batches * target, batches * source
        return dict(q=2 * t * d * d, kv=4 * s * d * d, out=2 * t * d * d,
                    qk=2 * t * source * d, av=2 * t * source * d, ffn=4 * t * d * self.hidden,
                    scale=t * self.query_map + calls * self.length_map)


@dataclass(frozen=True)
class NeuralSpec:
    """Native classification modules in the order used by tiled_rows and read_context."""

    grouping: str
    group_size: int
    cls: int
    stem: int
    col_label: int
    icl_label: int
    decoder: int
    col: tuple[tuple[int, AttentionSpec, AttentionSpec], ...]
    row: tuple[AttentionSpec, ...]
    icl: tuple[AttentionSpec, ...]

    @classmethod
    def read(cls, model: TabICL) -> NeuralSpec:
        """Inspect actual weights, including the two directions of induced attention."""
        col, row, icl = model.col_embedder, model.row_interactor, model.icl_predictor
        if model.training or col.affine or not col.target_aware or not model.max_classes:
            raise ValueError("Need target-aware, non-affine classification in eval mode")
        a = AttentionSpec.from_block
        policy = "same" if col.feature_group is True else col.feature_group or "raw"
        if policy not in ("same", "raw", "valid"):
            raise ValueError("Unknown grouping")
        return cls(policy, col.in_linear.in_features, row.num_cls, _work(col.in_linear), _work(col.y_encoder),
                   _work(icl.y_encoder), _work(icl.decoder),
                   tuple((b.ind_vectors.size(-2), a(b.multihead_attn1), a(b.multihead_attn2))
                         for b in col.tf_col.blocks),
                   tuple(a(b) for b in row.tf_row.blocks), tuple(a(b) for b in icl.tf_icl.blocks))

    def metadata(self) -> dict:
        """Return only architecture metadata, with no model tensors or private inputs."""
        return asdict(self)

    def groups(self, features: int, added: int = 0) -> int:
        """Use the post-preprocessing width, then add any explicit extra groups."""
        if features <= 0 or added < 0:
            raise ValueError("Invalid input width")
        return (math.ceil(features / self.group_size) if self.grouping == "valid" else features) + added

    def count(
        self, k: int, q: int, features: int, added: int = 0, cell_limit: int = CELL_LIMIT,
    ) -> dict[str, int]:
        """Count every actual map, including outputs computed before slicing off support rows."""
        if min(k, q, cell_limit) < 1:
            raise ValueError("Expected nonempty support and query")
        t, g = k + q, self.groups(features, added)
        r = g + self.cls
        nc = math.ceil(g / max(1, cell_limit // t))
        nr = math.ceil(t / max(1, cell_limit // r))
        work = Counter({k: 0 for k in NAMES})
        work.update(col_stem=t * g * self.stem, col_label=k * self.col_label,
                    icl_label=k * self.icl_label, decoder=t * self.decoder)

        def add(stage: str, layer: AttentionSpec, batch: int, target: int, source: int, calls: int) -> None:
            for op, value in layer.costs(batch, target, source, calls).items():
                work[stage + "_" + op] += value

        for m, first, second in self.col:
            add("col", first, g, m, k, nc)
            add("col", second, g, t, m, nc)
        for i, layer in enumerate(self.row):
            add("row", layer, t, self.cls if i == len(self.row) - 1 else r, r, nr)
        for layer in self.icl:
            add("icl", layer, 1, t, k, 1)
        return dict(work)


# ---- Independent validation. Observe what PyTorch actually receives.
def _linear_modules(model: TabICL) -> dict[int, str]:
    """Map any subview of a packed matrix to the owning checkpoint parameter."""
    storage = {}

    def register(t: Tensor, tag: str) -> None:
        addr = t.untyped_storage().data_ptr()
        if storage.setdefault(addr, tag) != tag:
            raise ValueError("Parameter storage shared between roles")

    def attach(obj: nn.Module | None, tag: str) -> None:
        if obj is not None:
            for sub in obj.modules():
                if isinstance(sub, nn.Linear):
                    register(sub.weight, tag)

    def block(b: nn.Module, stage: str) -> None:
        register(b.attn.in_proj_weight, stage + "_in")
        attach(b.attn.out_proj, stage + "_out")
        attach(b.linear1, stage + "_ffn")
        attach(b.linear2, stage + "_ffn")
        attach(b.attn.ssmax_layer, stage + "_scale")

    col, row, icl = model.col_embedder, model.row_interactor, model.icl_predictor
    attach(col.in_linear, "col_stem")
    attach(col.y_encoder, "col_label")
    attach(icl.y_encoder, "icl_label")
    attach(icl.decoder, "decoder")
    for b in col.tf_col.blocks:
        block(b.multihead_attn1, "col")
        block(b.multihead_attn2, "col")
    for b in row.tf_row.blocks:
        block(b, "row")
    for b in icl.tf_icl.blocks:
        block(b, "icl")
    return storage


class ShapeTrace:
    """Check a shape formula against F.linear and flattened SDPA arguments.

    This scoped instrument is for single-process measurements. It does not
    retain activations and is disabled after its context manager exits.
    """

    def __init__(self, model: TabICL):
        self.model = model
        self.weights = _linear_modules(model)
        self.actual = Counter()
        self.shapes = Counter()
        self.stage = ""

    @contextmanager
    def capture(self) -> Iterator[ShapeTrace]:
        """Record all linear inputs and both products of each attention call."""
        linear, sdpa = F.linear, attention.sdpa_with_flattened_batch

        def counted(input: Tensor, weight: Tensor, bias: Tensor | None = None) -> Tensor:
            tag = self.weights.get(weight.untyped_storage().data_ptr())
            if tag is not None:
                if weight.ndim != 2 or input.size(-1) != weight.size(1):
                    raise ValueError("Inconsistent linear shapes")
                self.actual[tag] += 2 * input.numel() * weight.size(0)
                self.shapes[(tag, *input.shape, weight.size(0))] += 1
            return linear(input, weight, bias)

        def product(q: Tensor, k: Tensor, v: Tensor, *args, **kwargs) -> Tensor:
            if self.stage not in STAGES or k.shape != v.shape or q.shape[:-2] != k.shape[:-2]:
                raise ValueError("Unrecognized attention")
            self.actual[self.stage + "_qk"] += 2 * q.numel() * k.size(-2)
            self.actual[self.stage + "_av"] += 2 * v.numel() * q.size(-2)
            self.shapes[(self.stage + "_attn", *q.shape, k.size(-2))] += 1
            return sdpa(q, k, v, *args, **kwargs)

        def mark(stage: str):
            def hook(module, args) -> None:
                self.stage = stage
            return hook

        with ExitStack() as stack:
            stack.enter_context(patch.object(F, "linear", counted))
            # The older bounded-SDPA launcher caches an independent reference
            # to functional.linear for the attention output projection.
            if attention.F is not F:
                stack.enter_context(patch.object(attention.F, "linear", staticmethod(counted)))
            stack.enter_context(patch.object(attention, "sdpa_with_flattened_batch", product))
            col = self.model.col_embedder.tf_col.blocks
            groups = (("col", [m for b in col for m in (b.multihead_attn1, b.multihead_attn2)]),
                      ("row", self.model.row_interactor.tf_row.blocks), ("icl", self.model.icl_predictor.tf_icl.blocks))
            for stage, blocks in groups:
                for b in blocks:
                    stack.callback(b.register_forward_pre_hook(mark(stage)).remove)
            yield self

    def verify(self, expected: dict[str, int]) -> None:
        """Match packed in-projections, scaling MLPs and attention separately in each stage."""
        check = dict(expected)
        for stage in STAGES:
            check[stage + "_in"] = check.pop(stage + "_q") + check.pop(stage + "_kv")
        gap = {key: self.actual[key] - check.get(key, 0) for key in set(check) | set(self.actual)}
        if any(gap.values()):
            raise ValueError("Shape mismatch " + str({k: v for k, v in gap.items() if v}))
