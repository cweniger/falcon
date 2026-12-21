"""DeployedGraph's optional constraint on the joint distribution of the latent nodes (no Ray cluster).

The sample actors are replaced by in-process fakes and ``ray.get`` / ``ray.put`` by the identity, so the
real sampling paths of DeployedGraph run: the prior draw of the initial samples, posterior sampling and the
re-simulation of the accepted latent draws.
"""

import sys

import numpy as np
import pytest

from falcon.core import deployed_graph
from falcon.core.deployed_graph import DeployedGraph
from falcon.core.graph import Graph


class Ordered:
    """Keep the draws with z1 <= z2."""

    nodes = ["z1", "z2"]

    def __call__(self, values):
        return values["z1"][:, 0] <= values["z2"][:, 0]


class FakeSampler:
    """Stand-in for a node's SamplePool: per-sample dicts of plain arrays instead of ObjectRefs."""

    def __init__(self, name, rng, simulate=None):
        self.name, self.rng, self.simulate = name, rng, simulate
        self.calls = []  # (method, number of rows)

    def call(self, method, num_samples, condition_refs):
        self.calls.append((method, num_samples))
        if self.simulate is None:  # latent node: uniform on [0, 1] for prior and posterior alike
            values = self.rng.uniform(size=(num_samples, 1))
        else:
            values = self.simulate(condition_refs)
        return [{f"{self.name}.value": v, f"{self.name}.log_prob": 0.0} for v in values]

    def rows(self, method):
        return sum(n for m, n in self.calls if m == method)


def _graph():
    return (
        Graph()
        .add_node("z1", simulator="p.Prior", estimator="e.Est", evidence=["x"])
        .add_node("z2", simulator="p.Prior", estimator="e.Est", evidence=["x"])
        .add_node("x", simulator="m.Sim", parents=["z1", "z2"], observed=True)
    )


@pytest.fixture
def no_ray(monkeypatch):
    """Run DeployedGraph without Ray: no actors, and refs are the values themselves."""
    monkeypatch.setattr(DeployedGraph, "deploy_nodes", lambda self: None)
    monkeypatch.setattr(deployed_graph.ray, "get", lambda refs: refs)
    monkeypatch.setattr(deployed_graph.ray, "put", lambda value: value)


def _deploy(constraint, graph=None, import_dirs=None, seed=0):
    dg = DeployedGraph(graph or _graph(), import_dirs=import_dirs, constraint=constraint)
    rng = np.random.default_rng(seed)
    dg.samplers = {
        "z1": FakeSampler("z1", rng),
        "z2": FakeSampler("z2", rng),
        # x records its parents, so each sample shows which latent draw it was simulated from
        "x": FakeSampler("x", rng, simulate=lambda c: np.stack(
            [np.concatenate([a, b]) for a, b in zip(c["z1"], c["z2"])])),
    }
    return dg


def _latents(samples):
    z1 = np.array([s["z1.value"][0] for s in samples])
    z2 = np.array([s["z2.value"][0] for s in samples])
    return z1, z2


def test_prior_samples_are_restricted_before_simulation(no_ray):
    dg = _deploy(Ordered())
    n = 4000
    samples = dg._prior_samples(n)

    assert len(samples) == n
    z1, z2 = _latents(samples)
    assert np.all(z1 <= z2)
    # Every sample keeps the latent draw it was simulated from ...
    x = np.stack([s["x.value"] for s in samples])
    np.testing.assert_array_equal(x, np.stack([z1, z2], axis=1))
    # ... and only accepted draws were simulated: rejection happens before x.
    assert dg.samplers["x"].rows("sample") == n
    assert dg.samplers["z1"].rows("sample") > n
    # Uniform prior restricted to z1 <= z2: E[z1] = 1/3, E[z2] = 2/3, acceptance 1/2.
    assert abs(z1.mean() - 1 / 3) < 0.03
    assert abs(z2.mean() - 2 / 3) < 0.03
    assert 0.4 < dg._constraint_rate < 0.6


def test_posterior_samples_are_restricted(no_ray):
    dg = _deploy(Ordered())
    samples = dg.sample_posterior(500, conditions={"x": np.zeros((1, 2))})

    assert len(samples) == 500
    z1, z2 = _latents(samples)
    assert np.all(z1 <= z2)
    assert dg.samplers["z1"].rows("sample_posterior") > 500


def test_without_constraint_nothing_is_dropped(no_ray):
    dg = _deploy(None)
    assert dg._constraint is None

    samples = dg._prior_samples(1000)
    assert len(samples) == 1000
    z1, z2 = _latents(samples)
    assert np.any(z1 > z2)
    assert dg.samplers["z1"].rows("sample") == dg.samplers["x"].rows("sample") == 1000

    samples = dg.sample_posterior(200, conditions={"x": np.zeros((1, 2))})
    assert len(samples) == 200
    assert dg.samplers["z1"].rows("sample_posterior") == 200


def test_constraint_from_a_target_spec(no_ray, tmp_path, monkeypatch):
    monkeypatch.setattr(sys, "path", list(sys.path))  # _build_constraint adds the import dirs
    monkeypatch.delitem(sys.modules, "falcon_test_constraints", raising=False)
    (tmp_path / "falcon_test_constraints.py").write_text(
        "class Below:\n"
        "    def __init__(self, nodes, limit):\n"
        "        self.nodes, self.limit = nodes, limit\n"
        "    def __call__(self, values):\n"
        "        return values['z1'][:, 0] < self.limit\n"
    )
    spec = {"_target_": "falcon_test_constraints.Below", "nodes": ["z1"], "limit": 0.25}
    dg = _deploy(spec, import_dirs=[str(tmp_path)])

    assert type(dg._constraint).__name__ == "Below"
    z1, _ = _latents(dg._prior_samples(300))
    assert np.all(z1 < 0.25)


class _NoNodes:
    def __call__(self, values):
        return np.ones(len(next(iter(values.values()))), dtype=bool)


def _named(nodes):
    fn = Ordered()
    fn.nodes = nodes
    return fn


@pytest.mark.parametrize("constraint,match", [
    ({"nodes": ["z1", "z2"]}, "_target_"),
    (_NoNodes(), "nodes"),
    (_named(["z1", "q"]), "not an estimator node"),
    (_named(["z1", "x"]), "not an estimator node"),
])
def test_invalid_constraints(no_ray, constraint, match):
    with pytest.raises(ValueError, match=match):
        _deploy(constraint)


def test_constraint_on_a_node_with_parents_is_rejected(no_ray):
    graph = (
        Graph()
        .add_node("z1", simulator="p.Prior", estimator="e.Est", evidence=["x"])
        .add_node("z2", simulator="p.Sim", estimator="e.Est", parents=["z1"], evidence=["x"])
        .add_node("x", simulator="m.Sim", parents=["z2"], observed=True)
    )
    with pytest.raises(ValueError, match="has parents"):
        _deploy(Ordered(), graph=graph)


def test_mask_of_the_wrong_length_is_an_error(no_ray):
    class Short(Ordered):
        def __call__(self, values):
            return np.ones(3, dtype=bool)

    dg = _deploy(Short())
    with pytest.raises(ValueError, match="flags for"):
        dg._prior_samples(10)


def test_constraint_that_accepts_nothing_raises(no_ray):
    class Never(Ordered):
        def __call__(self, values):
            return np.zeros(len(values["z1"]), dtype=bool)

    dg = _deploy(Never())
    with pytest.raises(RuntimeError, match="no prior samples accepted"):
        dg._prior_samples(10)
