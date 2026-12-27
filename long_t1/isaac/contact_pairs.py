"""Opt-in, sparse Newton partner IDs for T1 contact diagnostics.

A sensor x obstacle force matrix would scale with every lane in the static
curriculum. Instead, visit Newton's active contacts in a post-step hook,
before Isaac Lab copies that same step into its force history. This module
does not change contact filters, physics, rewards or policy observations.
"""

import numpy as np
import warp as wp


@wp.kernel(enable_backward=False)
def _advance(history: wp.array2d(dtype=wp.int32)):
    row = wp.tid()
    for h in range(history.shape[0] - 1, 0, -1):
        history[h, row] = history[h - 1, row]
    history[0, row] = -1


@wp.func
def _unique(row: int, shape: int, history: wp.array2d(dtype=wp.int32)):
    # Multiple contact points on one shape remain unambiguous.
    prev = wp.atomic_cas(history, 0, row, -1, shape)
    if prev >= 0 and prev != shape:
        wp.atomic_exch(history, 0, row, -2)


@wp.func
def _store(
    body: int,
    source: int,
    partner: int,
    rows: wp.array(dtype=wp.int32),
    floors: wp.array(dtype=wp.int32),
    history: wp.array2d(dtype=wp.int32),
):
    if body >= 0:
        row = rows[body]
        if row >= 0 and partner != floors[row]:
            _unique(row, partner, history)
            # A rear knee link includes both a shank and an axle housing.
            _unique(row + floors.shape[0], source, history)


@wp.kernel(enable_backward=False)
def _partners(
    count: wp.array(dtype=wp.int32),
    shape0: wp.array(dtype=wp.int32),
    shape1: wp.array(dtype=wp.int32),
    normal: wp.array(dtype=wp.vec3),
    force: wp.array(dtype=wp.spatial_vector),
    bodies: wp.array(dtype=wp.int32),
    rows: wp.array(dtype=wp.int32),
    floors: wp.array(dtype=wp.int32),
    history: wp.array2d(dtype=wp.int32),
):
    i = wp.tid()
    if i >= count[0]:
        return
    a, b = shape0[i], shape1[i]
    if a < 0 or b < 0:
        return
    # Ignore inactive manifold points and purely tangential contributions.
    if wp.dot(wp.spatial_top(force[i]), normal[i]) == 0.0:
        return
    _store(bodies[a], a, b, rows, floors, history)
    _store(bodies[b], b, a, rows, floors, history)


class _PairTrace:
    def __init__(self, s):
        sensor = s._contact_sensor
        view = sensor.contact_view
        n, m = s.num_envs, len(sensor.sensor_names)
        h = s.env.cfg.decimation
        if sensor.cfg.history_length != h or sensor.cfg.update_period != 0 or (
            h > 1 and s.env._physics_handles_decimation
        ):
            raise RuntimeError("Pair tracing requires one contact sample per physics step")
        manager = s.env.sim.backend_manager
        backend = manager.backend
        model = backend.model
        contacts = backend.contacts
        obs = backend.contact_observables
        if contacts is None or obs is None or obs.contact_f is None or obs.contacts is not contacts:
            raise RuntimeError("Newton CONTACT_F observables are unavailable or misaligned")
        if view.sensing_type != "body" or view.counterpart_type != "shape":
            raise RuntimeError("Pair tracing requires body sensors and a floor shape filter")
        self._labels = model.shape_label
        floors = np.asarray(view.counterpart_indices, dtype=np.int32)
        indices = np.asarray(view.sensing_indices, dtype=np.int32)
        if floors.shape != (n * m, 1) or indices.shape != (n * m,):
            raise RuntimeError("Expected one floor counterpart per T1 sensor")
        for row, (body, floor) in enumerate(zip(indices, floors[:, 0], strict=True)):
            prefix = f"/World/envs/env_{row // m}/"
            if not self._labels[floor].startswith(prefix + "Floor/") or (
                model.body_label[body] != prefix + "Robot/" + sensor.sensor_names[row % m]
            ):
                raise RuntimeError("T1 body or floor labels disagree with contact sensor order")
        device = backend.device
        rows = np.full(model.body_count, -1, dtype=np.int32)
        rows[indices] = np.arange(n * m, dtype=np.int32)
        storage = wp.full((h, 2 * n * m), -1, dtype=wp.int32, device=device)
        self._ids, self._sources = wp.to_torch(storage).view(h, 2, n, m).transpose(0, 2).unbind(1)
        inputs = [
            contacts.rigid_contact_count,
            contacts.rigid_contact_shape0,
            contacts.rigid_contact_shape1,
            contacts.rigid_contact_normal,
            obs.contact_f,
            model.shape_body,
            wp.array(rows, dtype=wp.int32, device=device),
            wp.array(floors[:, 0], dtype=wp.int32, device=device),
            storage,
        ]
        capacity = contacts.rigid_contact_max

        def sample():
            # Fixed launch sizes, no host reads or clock increments inside CUDA capture.
            wp.launch(_advance, dim=2 * n * m, inputs=[storage], device=device)
            wp.launch(_partners, dim=capacity, inputs=inputs, device=device)

        self._manager = manager
        self._sample = sample
        manager.register_post_step_callback(sample)

    def history(self):
        """Live [environment, newest-first physics sample, sensor] shape IDs.

        -1 means no resolved non-floor partner and -2 means multiple contributors.
        All slots are overwritten each full control tick, including after a reset.
        """
        return self._ids

    def toy_owners(self):
        """Index by Newton shape ID. Never admit contacts belonging to another clone."""
        import re

        import torch

        toy = re.compile(r"^/World/envs/env_(\d+)/Obstacle_\d+_\d+/")
        owners = [int(m[1]) if (m := toy.match(path)) else -1 for path in self._labels]
        return torch.tensor(owners, dtype=torch.int32, device=self._ids.device)

    def source_history(self):
        """Robot shape at the same substep as history(), excluding floor contacts."""
        return self._sources

    def describe(self, shape_id, env_id):
        """Return the unique partner's full Newton prim path in the requested clone."""
        if not 0 <= shape_id < len(self._labels):
            return None
        path = self._labels[shape_id]
        return path if path.startswith(f"/World/envs/env_{env_id}/") else None

    def close(self):
        self._manager.unregister_post_step_callback(self._sample)


def build_pair_trace(s):
    """Install once before stepping. Hooks are scoped to the active Newton model."""
    return _PairTrace(s)
