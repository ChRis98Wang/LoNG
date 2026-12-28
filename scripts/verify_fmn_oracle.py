"""Compare the T1 odometer with Forget-Me-Not b67573a on CPU in FP32.

Run from the LoNG repository root with the project's PyTorch installed.
Use a separate CPU environment if your training environment pins another JAX.

    git clone https://github.com/amazon-far/forget-me-not.git ../forget-me-not
    git -C ../forget-me-not checkout b67573a
    python -m pip install 'jax[cpu]==0.6.2'
    python -m scripts.verify_fmn_oracle --upstream ../forget-me-not

The upstream encoder, GRU, custom VJP, LT integration and loss run on shared
synthetic weights. T1 sensor ordering and the static reference are adapters.
This tests numerical agreement, not the simulator, optimizer or real sensors.
"""

from __future__ import annotations

import argparse
import ast
import hashlib
import json
import math
import os
import sys
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

# Relative to forget_me_not/algorithms. Also accept the six renamed files
# from a flat offline snapshot. Pin contents before executing upstream code.
SOURCES = {
    "jax": (
        "ppo/jax_memory_backbones/odometer.py",
        "52c666bc21238224add1f4698f5bbb63447769dad8b9c9a8bebe864b6e2f10a8",
    ),
    "loss": (
        "ppo/odometer.py",
        "87f33485e3789a57f09cd46fa0ebbb06120b2ca1c7330eea0c39e6e54be78b68",
    ),
    "torch_odometer": (
        "modules/memory_backbones/odometer.py",
        "92bbfb5ea51a64f006b2eaff40ab7112198fa1a4d15bdfce4891e66d6e87d539",
    ),
    "jax_network": (
        "ppo/jax_network.py",
        "e28338d10bfe775780e7658c174da5c21581faee7fb2eadf09849f496444a21f",
    ),
    "jax_memory": (
        "ppo/jax_memory.py",
        "49c303c20ec96400ac662d7b33eab0127a042d4f230bb97bfcd67284615de7d4",
    ),
    "ppo": (
        "ppo/jax_ppo.py",
        "efca1a6482066097c9a8900022eba7a30765a76e4e17c4c80a2ac1e93c1a7658",
    ),
}
TICKS, LANES = 64, 5
ATOL, RTOL = 2e-6, 1e-4


def read_sources(root: Path) -> dict[str, ast.Module]:
    flat = (root / "torch_odometer.py").is_file()
    if not flat:
        candidates = [
            root,
            root / "forget_me_not/algorithms",
            root / "src/forget_me_not/algorithms",
        ]
        base = next(
            (p for p in candidates if (p / "ppo/jax_network.py").is_file()), None
        )
        if base is None:
            paths = list(root.rglob("forget_me_not/algorithms/ppo/jax_network.py"))
            if len(paths) != 1:
                raise ValueError(f"Expected one Forget-Me-Not checkout at {root}")
            base = paths[0].parents[1]
    trees = {}
    for key, (relative, digest) in SOURCES.items():
        path = root / f"{key}.py" if flat else base / relative
        source = path.read_text(encoding="utf-8")
        if hashlib.sha256(source.encode()).hexdigest() != digest:
            raise ValueError(
                f"{path} differs from b67573a. Check the upstream revision."
            )
        trees[key] = ast.parse(source, filename=str(path))
    return trees


def load(trees, name, symbols=None, methods=None):
    """Load selected original definitions without importing the full training stack."""
    nodes = []
    for node in trees[name].body:
        if (
            symbols is None
            or isinstance(node, ast.Assign)
            and getattr(node.targets[0], "id", None) in symbols
        ):
            nodes.append(node)
        elif isinstance(node, (ast.FunctionDef, ast.ClassDef)) and node.name in symbols:
            if methods and isinstance(node, ast.ClassDef):
                node.body = [
                    m for m in node.body if getattr(m, "name", None) in methods
                ]
            nodes.append(node)
    module = SimpleNamespace(jnp=jnp, jax=jax, math=math, __name__=name)
    tree = ast.Module(body=nodes, type_ignores=[])
    # All six input digests were checked before reaching this point.
    exec(compile(tree, SOURCES[name][0], "exec"), vars(module))  # noqa: S102
    return module


def upstream(trees, modules):
    """Keep the original numerical functions, supplying just their import dependencies."""
    constants = load(
        trees, "torch_odometer", {"MIRROR_STEP_SIGNS", "LT_POSE_SUM_COLUMNS"}
    )
    memory = load(
        trees,
        "jax_memory",
        {"linear", "JaxMemoryBackbone"},
        {"__init__", "reset_state"},
    )
    loss = load(
        trees,
        "loss",
        {
            "se2_compose",
            "se2_inverse",
            "wrap_near",
            "lt_pose_move",
            "lt_pose_estimate",
            "lt_relative_pose",
            "lt_own_steps",
            "lt_segment_anchored_estimate",
            "lt_pose_losses",
            "TARGET_KEY",
        },
    )
    loss.LT_POSE_SUM_COLUMNS = constants.LT_POSE_SUM_COLUMNS
    modules.update(
        {
            "forget_me_not.algorithms.modules.memory_backbones.odometer": constants,
            "forget_me_not.algorithms.ppo.jax_memory": memory,
            "forget_me_not.algorithms.ppo": SimpleNamespace(
                speed_switches=SimpleNamespace(on=lambda _: False), odometer=loss
            ),
        }
    )
    core = load(trees, "jax")
    network = load(
        trees,
        "jax_network",
        {"JaxNetwork"},
        {
            "parameters",
            "linear",
            "normalize",
            "sequence",
            "encode",
            "mirror_observations",
            "_odometer_input",
        },
    ).JaxNetwork()
    side_terms = load(
        trees, "ppo", {"JaxPPO"}, {"_side_odometer_terms"}
    ).JaxPPO._side_odometer_terms
    # stones/fgn.yaml with the side odometer configured for a fixed reference.
    options = SimpleNamespace(bf16=False, gru_unroll=1)
    module = SimpleNamespace(
        module_config_dict={},
        state_dim=516,
        memory_dim=15,
        odometer_hidden_dim=256,
        odometer_width=9,
        odometer_increment_scale=0.01,
        odometer_start=[0] * 9,
        odometer_integrate="lt_pose",
        odometer_state_width=3,
        odometer_increment_width=6,
        odometer_step_bounds=(0.1, 0.1, 0.4) * 2,
        odometer_mirror=True,
    )
    odometer = core.JaxOdometerCore(module, options)
    if not odometer._own_backward_pose() or odometer.split_scan_ready():
        raise RuntimeError("Expected FMN's custom GRU backward pass")
    trainer = SimpleNamespace(
        actor=SimpleNamespace(side_odometer_layout=lambda: (0, 515)),
        side_odometer={
            "integrate": "lt_pose",
            "increment_scale": 0.01,
            "sum_coef": 10.0,
            "increment_coef": 1.0,
        },
    )
    network.options = options
    network.sequences = {
        "odo_encoder": [
            ("odo_encoder.0", "Linear", None),
            ("odo_encoder.1", "LayerNorm", 1e-6),
            ("odo_encoder.2", "ELU", None),
        ]
    }
    network.unencoded_indices = tuple(range(47))
    network.encoders = [("depth", [], None)]
    network.encoder_output_dims = {"depth": 64}
    network.odometer_camera_encoders = ("depth",)
    network.odometer_feature_mask = jnp.array([1.0] * 47 + [0.0] * 64)
    network.odometer_input_indices = None
    # Independent T1 mapping. Swap the left/right leg blocks and both clock pairs.
    joints = (3, 4, 5, 0, 1, 2, 9, 10, 11, 6, 7, 8)
    perm = (
        list(range(6))
        + [i + offset for offset in (6, 18, 30) for i in joints]
        + [43, 42, 45, 44, 46]
    )
    sign = [-1, 1, -1, 1, -1, 1] + [-1, 1, 1] * 12 + [1] * 5
    network.odometer_mirror = (jnp.array(perm), jnp.array(sign))
    return SimpleNamespace(
        network=network,
        odometer=odometer,
        trainer=trainer,
        loss=loss,
        terms=side_terms,
        reflection=constants.MIRROR_STEP_SIGNS,
    )


def fixture(ref):
    rng = np.random.default_rng(42)
    x = rng.normal(size=(TICKS, LANES, 47)).astype("f")
    x[:, :, 46] = -1.0
    perm, signs = ref.network.odometer_mirror
    x[:, 4] = x[:, 0, np.asarray(perm)] * np.asarray(signs)
    # JAX clears after the done step. LoNG clears before the next observation.
    dones = np.zeros((TICKS, LANES), bool)
    dones[[0, 1, 17, 41], 1] = True
    dones[[8, 30, 31, 45], 2] = True
    dones[[16, 37], 3] = True
    reset = np.vstack([[True, False, True, False, True], dones[:-1]])
    h0 = rng.normal(0, 0.24, (LANES, 516)).astype("f")
    h0[:, -1] = 1.0
    h0[reset[0]] = 0.0
    # Two carried lanes start from a noisy integrated pose. Give the loss the
    # true anchors instead. One of these lanes crosses the yaw wrap.
    target = np.zeros((TICKS, LANES, 6), "f")
    target[0, 1, :3] = (0.45, 0.2, 3.13)
    target[0, 3, :3] = (1.5, -0.23, -0.44)
    for i in range(1, TICKS):
        target[i, :, :3] = target[i - 1, :, :3]
        target[i, :, :3] += rng.normal(size=(LANES, 3)) * (0.005, 0.003, 0.02)
        yaw = target[i, :, 2]
        target[i, :, 2] = np.arctan2(np.sin(yaw), np.cos(yaw))
        target[i, reset[i]] = 0.0
    # Nonzero depth features must be masked by the upstream implementation.
    noise = rng.normal(size=(TICKS * LANES, 64)).astype("f")
    return SimpleNamespace(
        x=x,
        reset=reset,
        h0=h0,
        target=jnp.asarray(target),
        dones=jnp.asarray(dones),
        noise=noise,
    )


def oracle(ref, data, model):
    obs = jnp.asarray(data.x.reshape(-1, 47))
    features = jnp.concatenate((obs, jnp.asarray(data.noise)), axis=-1)
    h0 = jnp.asarray(data.h0)

    def reference(params):
        encoded = ref.network._odometer_input(params, features, None, obs).reshape(
            TICKS, LANES, -1
        )
        memory, last = ref.odometer.sequence(
            params,
            encoded,
            data.dones,
            h0,
            reference=jnp.zeros((TICKS, LANES, 3), dtype=jnp.float32),
        )
        inc, est = memory[..., :6], memory[..., 6:]
        anchored = ref.loss.lt_segment_anchored_estimate(
            inc, est, data.target, data.dones, h0[:, -1] > 0.5
        )
        value, (_, total, delta) = ref.terms(
            ref.trainer,
            0.0,
            (),
            inc,
            est,
            {ref.loss.TARGET_KEY: data.target},
            data.dones,
            h0,
        )
        return value, (inc, est, last, anchored, total, delta)

    return jax.value_and_grad(reference, has_aux=True)(ref.network.parameters(model))


def as9(pose):
    x, y, yaw = pose.unbind(-1)
    c, s = yaw.cos(), yaw.sin()
    zero = torch.zeros_like(x)
    return torch.stack((x, y, zero, c, -s, s, c, zero, zero), -1)


def verify(ref):
    from long_t1.fmn_odom import FmnOdomGRU, fmn_loss, lt_pose_move

    torch.manual_seed(42)
    torch.set_num_threads(1)
    model = FmnOdomGRU()
    # Use a nontrivial readout and exercise the candidate bias inside the reset gate.
    with torch.no_grad():
        model.odo_gru_candidate_bias.normal_(0, 0.04)
        model.odo_head.weight.mul_(32)
        model.odo_head.bias.normal_(0, 0.1)
    data = fixture(ref)
    (value, (ji, je, jh, ja, js, jd)), grads = oracle(ref, data, model)
    truth = torch.tensor(np.asarray(ref.loss.lt_relative_pose(data.target)))
    own = torch.tensor(np.asarray(ref.loss.lt_own_steps(data.target)[..., :3]))
    labels = torch.cat((torch.zeros(1, LANES, 3), own))
    h = torch.from_numpy(data.h0)
    initial = torch.cat((h[:, :512], h[:, -1:]), -1)[None]
    features = torch.from_numpy(data.x).requires_grad_()
    reset = torch.from_numpy(data.reset)
    inc, hidden = model(features, initial, reset)
    objective, parts = fmn_loss(inc, labels, reset, anchor=truth)
    objective.backward()
    if features.grad is not None:
        raise AssertionError("Odometer gradients reached actor features")

    comparisons = {}

    def compare(name, expected, actual):
        a, b = np.asarray(expected), actual.detach().numpy()
        np.testing.assert_allclose(
            a, b, atol=ATOL, rtol=RTOL, err_msg=name, equal_nan=False
        )
        error = np.abs(a - b)
        comparisons[name] = {
            "max_abs": float(error.max()),
            "l2_relative": float(np.linalg.norm(error) / max(np.linalg.norm(a), 1e-12)),
        }

    with torch.no_grad():
        pose, anchor, live = h[:, 512:515], truth[0], initial
        raw, anchored, online = [], [], []
        for i in range(TICKS):
            restart = reset[i, :, None]
            step, live = model.step(features[i], live.masked_fill(restart, 0))
            online.append(step)
            pose = lt_pose_move(pose.masked_fill(restart, 0), step)
            if i:
                anchor = lt_pose_move(anchor.masked_fill(restart, 0), step)
            raw.append(as9(pose))
            anchored.append(as9(anchor))
    compare("increment", ji, inc)
    compare("online", ji, torch.stack(online))
    compare("hidden", jh, torch.cat((hidden[0, :, :512], pose, hidden[0, :, -1:]), -1))
    compare("raw_pose", je, torch.stack(raw))
    compare("anchored", ja, torch.stack(anchored))
    compare("loss", value, objective)
    compare("pose_loss", js, parts["odo_sum"])
    compare("inc_loss", jd, parts["odo_inc"])
    compare("mirror", ji[:, 4], inc[:, 0] * torch.tensor(ref.reflection))
    if set(grads) != set(dict(model.named_parameters())):
        raise AssertionError("Parameter keys differ")
    for name, param in model.named_parameters():
        compare("grad_" + name, grads[name], param.grad)
    return {
        "status": "PASS",
        "upstream": "b67573a",
        "jax": jax.__version__,
        "torch": torch.__version__,
        "shape": list(data.x.shape),
        "loss": float(value),
        "atol": ATOL,
        "rtol": RTOL,
        "parameters": sum(p.numel() for p in model.parameters()),
        "comparisons": comparisons,
    }


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "--upstream",
        required=True,
        type=Path,
        help="Author checkout at b67573a or the six pinned files in a flat snapshot.",
    )
    args = parser.parse_args()
    try:
        trees = read_sources(args.upstream.expanduser().resolve())
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    # Keep --help independent of optional packages and never initialize a GPU.
    os.environ["JAX_PLATFORMS"] = "cpu"
    os.environ["HOLOSOMA_ODO_REPLAY_OWN_BACKWARD"] = "1"
    global jax, jnp, np, torch
    try:
        import jax
        import jax.numpy as jnp
        import numpy as np
        import torch
    except ImportError as exc:
        parser.error(f"{exc}. Install the project and 'jax[cpu]==0.6.2' first.")
    if not __package__:
        sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
    with patch.dict(sys.modules) as modules:
        report = verify(upstream(trees, modules))
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
