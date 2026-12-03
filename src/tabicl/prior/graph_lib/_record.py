"""
Extraction of a structural record of the causal graph that generated a graph_scm dataset.

The record is built right after a dataset has been generated, from the DAG and the already fitted
``RandomGraphFunction``. It only reads attributes of fitted components and never samples, so recording a graph
does not change the RNG stream and therefore does not change the prior distribution.

The record is meant to be the raw material for graph encodings (node / edge features, projected ADMG,
self-supervised targets). It keeps every discrete structural choice and every scalar hyperparameter that is
stored on the fitted objects, plus per-input-dimension usage information of each function, but no large tensors
(weight matrices, leaf values, centers). Encodings are derived offline, so changing the encoding scheme does not
require regenerating the prior.

Not captured because the generator does not store them on any object: the per-call ``node_importance`` and
``gaussian_noise_sigma`` values, the random feature-importance weights of a node, the base point type of root
nodes, the random matrix types and whether a GP uses a product kernel. Their meta-distribution parameters are
still available through ``sampler_globals``.
"""

from __future__ import annotations

import dataclasses
import functools
from typing import Any, Dict, List, Optional

import numpy as np
import torch

from tabicl.prior.graph_lib._activation import (
    RandomActivation,
    RandomTorchActivation,
    RandomPowerReluActivation,
    RandomPowerActivation,
    RandomNegPowerActivation,
    RandomIntPowerActivation,
    RandomRescale,
    KumaraswamyWarping,
)
from tabicl.prior.graph_lib._base import FeatureSpec, GlobalSampler, RandomTensorSequential
from tabicl.prior.graph_lib._config import PriorConfig
from tabicl.prior.graph_lib._converter import (
    Converter,
    NumericalConverter,
    CategoricalConverter,
    CategoricalNeighborDiscretizer,
    CategoricalSoftmaxDiscretizer,
)
from tabicl.prior.graph_lib._function import (
    RandomFunction,
    RandomMLPFunction,
    RandomTreeFunction,
    RandomDiscretizationFunction,
    RandomGPFunction,
    RandomLinearFunction,
    RandomQuadraticFunction,
    RandomEMAssignmentFunction,
    RandomProductFunction,
)
from tabicl.prior.graph_lib._graph_function import RandomGraphFunction
from tabicl.prior.graph_lib._multi_function import RandomConcatMultiFunction, RandomAggregationMultiFunction

# Bump whenever the layout of the record changes, so that offline encoders can check what they read.
GRAPH_RECORD_SCHEMA_VERSION = 1

_FUNCTION_TYPE_NAMES = {
    RandomMLPFunction: "mlp",
    RandomTreeFunction: "tree",
    RandomDiscretizationFunction: "disc",
    RandomLinearFunction: "lin",
    RandomQuadraticFunction: "quad",
    RandomGPFunction: "gp",
    RandomEMAssignmentFunction: "em",
    RandomProductFunction: "prod",
}


# ---- helpers


def _to_numpy(x: Any) -> Any:
    """Converts tensors and numpy scalars to numpy arrays / python scalars, recursing into containers."""
    if isinstance(x, torch.Tensor):
        x = x.detach().cpu().numpy()
        return x.item() if x.ndim == 0 else x
    if isinstance(x, np.generic):
        return x.item()
    if isinstance(x, dict):
        return {k: _to_numpy(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [_to_numpy(v) for v in x]
    return x


def _row_norms(matrix: torch.Tensor) -> np.ndarray:
    """L2 norm of each row of an (in_features, k) matrix, i.e. the sensitivity to each input dimension."""
    return matrix.detach().float().norm(dim=1).cpu().numpy()


def _callable_name(fn: Any) -> str:
    if isinstance(fn, functools.partial):
        return _callable_name(fn.func)
    return getattr(fn, "__name__", type(fn).__name__)


# ---- activations


def describe_activation(act: RandomActivation) -> Dict[str, Any]:
    """Describes a fitted ``RandomActivation`` (standardize -> rescale -> base activation -> standardize).

    Parameters
    ----------
    act : RandomActivation
        Activation as used in MLP functions or the "act" numerical converter.

    Returns
    -------
    dict
        ``{"fitted": False}`` if the activation was never called, otherwise the base activation type
        (``torch`` with the function name, ``power_relu`` / ``power`` / ``neg_power`` / ``int_power`` with the
        exponent) and the rescaling factor.
    """
    if not act.fitted:
        return {"fitted": False}
    desc: Dict[str, Any] = {"fitted": True}
    seq = getattr(act, "act_", None)
    base = seq
    if isinstance(seq, RandomTensorSequential):
        for tfm in seq.tfms:
            if isinstance(tfm, RandomRescale) and tfm.fitted:
                desc["rescale"] = float(tfm.scale_)
        base = seq.tfms[2]
    desc.update(_describe_base_activation(base))
    return desc


def _describe_base_activation(base: Any) -> Dict[str, Any]:
    if isinstance(base, RandomTorchActivation):
        return {"type": "torch", "name": _callable_name(base.act_) if base.fitted else None}
    exponent = float(base.exponent_) if getattr(base, "fitted", False) else None
    if isinstance(base, RandomPowerReluActivation):
        return {"type": "power_relu", "exponent": exponent}
    if isinstance(base, RandomPowerActivation):
        return {"type": "power", "exponent": exponent}
    if isinstance(base, RandomNegPowerActivation):
        return {"type": "neg_power", "exponent": exponent}
    if isinstance(base, RandomIntPowerActivation):
        return {"type": "int_power", "exponent": exponent}
    return {"type": type(base).__name__}


# ---- functions


def describe_function(fn: RandomFunction) -> Dict[str, Any]:
    """Recursively describes a fitted random function.

    ``RandomFunction`` / ``CheapRandomFunction`` are dispatchers that hold the concrete function in ``fct_``; they
    are unwrapped so that every described node is a concrete function type.

    Parameters
    ----------
    fn : RandomFunction
        Function to describe.

    Returns
    -------
    dict
        ``type`` (one of mlp/tree/disc/lin/quad/gp/em/prod), ``in_features``, ``out_features``, type-specific
        scalar hyperparameters, ``children`` (for prod, and the post function of nothing else), and two
        per-input-dimension arrays of length ``in_features``:

        - ``input_usage``: raw usage strength (tree: number of splits; quad: 0/1 selection; lin/mlp: row norm of
          the first weight matrix; gp: row norm of the frequency matrix; disc/em: 1, since all dimensions enter a
          distance). ``None`` for prod, use the children.
        - ``input_used``: boolean mask of dimensions that can influence the output.
    """
    # unwrap dispatchers (their concrete function lives in fct_)
    while type(fn) not in _FUNCTION_TYPE_NAMES and hasattr(fn, "fct_"):
        fn = fn.fct_

    in_features, out_features = fn.in_features, fn.out_features
    desc: Dict[str, Any] = {
        "type": _FUNCTION_TYPE_NAMES.get(type(fn), type(fn).__name__),
        "in_features": in_features,
        "out_features": out_features,
        "fitted": fn.fitted,
    }
    if not fn.fitted:
        return desc

    usage: Optional[np.ndarray] = None
    if isinstance(fn, RandomMLPFunction):
        desc["layer_sizes"] = [lin.in_features for lin in fn.linears_] + [fn.linears_[-1].out_features]
        desc["start_act"] = bool(fn.start_act_)
        desc["end_act"] = bool(fn.end_act_)
        desc["acts"] = [describe_activation(a) for a in fn.acts_]
        usage = _row_norms(fn.linears_[0].matrix_)
    elif isinstance(fn, RandomTreeFunction):
        desc["n_trees"] = int(fn.n_trees_)
        desc["depth"] = int(fn.depth_)
        usage = np.bincount(fn.split_dims_.cpu().numpy(), minlength=in_features).astype(np.float32)
    elif isinstance(fn, RandomDiscretizationFunction):
        desc["n_centers"] = int(fn.n_centers)
        desc["p"] = float(fn.p_)
        usage = np.ones(in_features, dtype=np.float32)
    elif isinstance(fn, RandomGPFunction):
        desc["n_frequencies"] = int(fn.n_frequencies)
        usage = _row_norms(fn.freqs_)
    elif isinstance(fn, RandomLinearFunction):
        usage = _row_norms(fn.matrix_)
    elif isinstance(fn, RandomQuadraticFunction):
        idxs = fn.idxs_.cpu().numpy()
        desc["selected_inputs"] = idxs
        usage = np.zeros(in_features, dtype=np.float32)
        usage[idxs] = 1.0
    elif isinstance(fn, RandomEMAssignmentFunction):
        desc["n_components"] = int(fn.x_ind_.shape[0])
        desc["p"] = float(fn.p_)
        desc["q"] = float(fn.q_)
        usage = np.ones(in_features, dtype=np.float32)
    elif isinstance(fn, RandomProductFunction):
        desc["children"] = [describe_function(f) for f in fn.fcts_]

    if usage is not None:
        desc["input_usage"] = usage.astype(np.float32)
        desc["input_used"] = usage > 0
    elif "children" in desc:
        desc["input_usage"] = None
        masks = [c["input_used"] for c in desc["children"] if c.get("input_used") is not None]
        desc["input_used"] = np.logical_or.reduce(masks) if masks else np.ones(in_features, dtype=bool)
    return desc


# ---- converters


def describe_converter(conv: Converter) -> Dict[str, Any]:
    """Describes a numerical or categorical converter that extracts a dataset column from a node matrix.

    Note that with ``use_corrected_num_converters=False`` (the paper default), the warping of numerical converters
    is applied to the value propagated to child nodes, not to the observed column.
    """
    desc: Dict[str, Any] = {"n_features": int(conv.get_n_features()), "fitted": conv.fitted}
    if isinstance(conv, NumericalConverter):
        desc["kind"] = "num"
        desc["mode"] = getattr(conv, "mode_", None)
        tfm = getattr(conv, "tfm_", None)
        if desc["mode"] == "kumar" and isinstance(tfm, KumaraswamyWarping) and tfm.fitted:
            desc["kumar_a"] = float(tfm.a_)
            desc["kumar_b"] = float(tfm.b_)
        elif desc["mode"] == "act" and isinstance(tfm, RandomActivation):
            desc["act"] = describe_activation(tfm)
    elif isinstance(conv, CategoricalConverter):
        desc["kind"] = "cat"
        desc["mode"] = conv.mode
        desc["n_values"] = int(conv.n_values)
        disc = conv.disc
        if isinstance(disc, CategoricalSoftmaxDiscretizer):
            desc["disc"] = {"type": "softmax", "factor": float(disc.factor_) if disc.fitted else None}
        elif isinstance(disc, CategoricalNeighborDiscretizer):
            desc["disc"] = {"type": "neighbor", "p": float(disc.p_) if disc.fitted else None}
        if conv.post_func is not None:
            desc["post_func"] = describe_function(conv.post_func)
    else:
        desc["kind"] = type(conv).__name__
    return desc


# ---- nodes and graph


def _describe_node(graph_func: RandomGraphFunction, node_idx: int, parents: List[int]) -> Dict[str, Any]:
    node = graph_func.nodes_[node_idx]
    desc: Dict[str, Any] = {
        "parents": list(parents),
        "computed": bool(graph_func.should_compute_[node_idx]),
        "fitted": node.fitted,
    }
    if not node.fitted:
        # pruned node: it has no observed descendant, so it was never evaluated
        return desc

    desc["width"] = int(node.n_features_)

    converters = []
    start = 0
    for name, conv in node.converters_.items():
        end = start + conv.get_n_features()
        converters.append({"feature": name, "slice": [start, end], **describe_converter(conv)})
        start = end
    desc["converters"] = converters

    if len(parents) == 0:
        desc["merge"] = None  # root node: values come from random points, no parent function
        return desc

    parent_widths = [int(graph_func.nodes_[p].n_features_) for p in parents]
    offsets = np.concatenate([[0], np.cumsum(parent_widths)]).tolist()
    multi = node.random_func_.func_
    if isinstance(multi, RandomConcatMultiFunction):
        desc["merge"] = {
            "type": "concat",
            "op": None,
            # each parent occupies [start, end) of the concatenated input of the single function
            "parent_slices": [[offsets[k], offsets[k + 1]] for k in range(len(parents))],
            "functions": [describe_function(multi.func_)],
        }
    elif isinstance(multi, RandomAggregationMultiFunction):
        desc["merge"] = {
            "type": "agg",
            "op": multi.op_type_,
            # one function per parent, each sees the full parent matrix
            "parent_slices": [[0, w] for w in parent_widths],
            "functions": [describe_function(f) for f in multi.funcs_],
        }
    else:
        desc["merge"] = {"type": type(multi).__name__}
    return desc


def build_graph_record(
    dag: List[List[int]],
    node_feature_specs: List[Dict[str, FeatureSpec]],
    graph_func: RandomGraphFunction,
    sampler: GlobalSampler,
    config: PriorConfig,
) -> Dict[str, Any]:
    """Builds the structural record of one generated graph_scm dataset.

    The column mapping (concatenation order, permutation, deleted constant columns) is not known here and is
    filled in by ``GraphSCM`` and ``GraphPrior.generate_dataset``.

    Parameters
    ----------
    dag : list of list of int
        Parents of each node (parents always have a smaller index).

    node_feature_specs : list of dict
        For each node, the features (name -> FeatureSpec) extracted from it.

    graph_func : RandomGraphFunction
        The fitted graph function that generated the dataset.

    sampler : GlobalSampler
        Sampler of the dataset; its ``globals`` hold the meta-distribution parameters of this dataset.

    config : PriorConfig
        Prior configuration.

    Returns
    -------
    dict
        Record with keys ``schema_version``, ``config``, ``sampler_globals``, ``n_nodes``, ``nodes`` and
        ``features`` (name -> group, cat_size, node).
    """
    features = {}
    for node_idx, specs in enumerate(node_feature_specs):
        for name, spec in specs.items():
            features[name] = {"group": spec.group, "cat_size": int(spec.cat_size), "node": node_idx}

    return _to_numpy(
        {
            "schema_version": GRAPH_RECORD_SCHEMA_VERSION,
            "config": dataclasses.asdict(config),
            # with use_corrected_cat_meta_sampling=False the categorical "__meta_weights" entries are resampled on
            # every call, so only the last sampled weights are stored and they do not describe the whole dataset
            "sampler_globals": dict(sampler.globals),
            "n_nodes": len(dag),
            "nodes": [_describe_node(graph_func, i, dag[i]) for i in range(len(dag))],
            "features": features,
        }
    )
