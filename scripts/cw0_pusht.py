"""The authors' own PushT world (Stable-WorldModel, MIT), loaded without its heavy package, plus contact friction.

Contact friction is the pymunk product of the two shapes' friction. The released task does not ship its generator, so
`replay_check` proves that this set-up reproduces the released Development clips (positions and pictures).
"""

from __future__ import annotations

import importlib
import os
import sys
import types
from io import BytesIO
from pathlib import Path

import numpy as np
import pymunk
from PIL import Image
from pymunk.space_debug_draw_options import SpaceDebugColor

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
os.environ.setdefault("PYGAME_HIDE_SUPPORT_PROMPT", "1")
SWM = Path(__file__).resolve().parents[1] / "runs/contextworld/swm/stable_worldmodel"


def _env_module():
    for name, path in (
        ("stable_worldmodel", SWM),
        ("stable_worldmodel.envs", SWM / "envs"),
        ("stable_worldmodel.envs.pusht", SWM / "envs/pusht"),
    ):
        if name not in sys.modules:
            m = types.ModuleType(name)
            m.__path__ = [str(path)]
            sys.modules[name] = m
    return importlib.import_module("stable_worldmodel.envs.pusht.env")


SHAPES = ("L", "T", "Z", "square", "I", "small_tee", "+")


class World:
    """One PushT world with a chosen block shape. State = agent xy, agent v, block xy, block v, angle, spin."""

    reverse_parts = False  # drawing order of the block's own parts

    def __init__(self, shape: str = "T", with_target: bool = True):
        self.env = _env_module().PushT(with_target=with_target)
        self.env.variation_space.reset()  # default colours, sizes and goal; env.reset() needs the full package
        self.set_shape(shape)

    def set_shape(self, shape: str) -> None:
        v = self.env.variation_space["block"]["shape"]
        v.set_value(np.int64(self.env.shapes.index(shape)))
        self.env._setup()
        self.shape = shape

    def set_friction(self, mu: float) -> None:
        for s in self.env.agent.shapes:
            s.friction = float(mu)
        for s in self.env.block.shapes:
            s.friction = 1.0

    def install(self, agent, block, angle, agent_v=(0.0, 0.0)) -> None:
        """Fresh space each time, so no contact memory is carried over from an earlier clip."""
        mu = [s.friction for s in self.env.agent.shapes][0]
        self.env._setup()
        self.set_friction(mu)
        e = self.env
        e.agent.position, e.agent.velocity = tuple(map(float, agent)), tuple(map(float, agent_v))
        e.block.angle = float(angle)
        e.block.position = tuple(map(float, block))
        e.block.velocity, e.block.angular_velocity = (0.0, 0.0), 0.0
        e.space.step(e.dt)  # the authors' _set_state does one settling step; without it replays drift by 0.5 px

    def state(self) -> np.ndarray:
        e = self.env
        a, b = e.agent, e.block
        return np.array([*a.position, *a.velocity, *b.position, *b.velocity, b.angle, b.angular_velocity])

    def step(self, action) -> int:
        """One raw control step, the same loop as the authors' env.step. Returns the number of contact points."""
        e = self.env
        e.n_contact_points = 0
        body, space, dt, kp, kv = e.agent, e.space, float(e.dt), float(e.k_p), float(e.k_v)
        x, y = body.position
        gx, gy = x + float(action[0]) * e.action_scale, y + float(action[1]) * e.action_scale
        for _ in range(int(1 / (e.dt * e.control_hz))):  # plain floats: same sums as the authors' arrays, less overhead
            (x, y), (u, v) = body.position, body.velocity
            body.velocity = (u + (kp * (gx - x) + kv * (0 - u)) * dt, v + (kp * (gy - y) + kv * (0 - v)) * dt)
            space.step(dt)
        return e.n_contact_points

    def render(self, goal) -> np.ndarray:
        """The authors' drawing code, with a fixed order: walls, block, pusher on top (as in the released pictures).

        pymunk's own order depends on its internal tree, which a fresh space does not share with the released run.
        """
        e = self.env
        e.goal_pose = np.asarray(goal, float)
        space, order = e.space, [*e.space.static_body.shapes, *self._block_order(), *e.agent.shapes]

        class Ordered:
            @staticmethod
            def debug_draw(options):
                for shape in order:
                    fill, body = SpaceDebugColor(*shape.color), shape.body
                    if isinstance(shape, pymunk.Circle):
                        options.draw_circle(body.local_to_world(shape.offset), body.angle, shape.radius, fill, fill)
                    elif isinstance(shape, pymunk.Segment):
                        options.draw_fat_segment(shape.a, shape.b, shape.radius, fill, fill)
                    else:
                        corners = [body.local_to_world(v) for v in shape.get_vertices()]
                        options.draw_polygon(corners, shape.radius, fill, fill)

        e.space = Ordered
        try:
            return e.render().copy()
        finally:
            e.space = space

    def draw(self, agent, block, angle, goal) -> np.ndarray:
        """Picture of a given state. The angle must be set before the position: setting it turns the block about its
        centre of mass, which would move an already placed block."""
        e = self.env
        e.agent.position = tuple(map(float, agent))
        e.block.angle = float(angle)
        e.block.position = tuple(map(float, block))
        return self.render(goal)

    def _block_order(self) -> list:
        return sorted(self.env.block.shapes, key=lambda s: sorted(s.get_vertices()), reverse=self.reverse_parts)


def as_released(picture: np.ndarray) -> np.ndarray:
    """The released pictures are JPEG, quality 95."""
    return np.asarray(Image.open(BytesIO(jpeg(picture))).convert("RGB"))


def jpeg(picture: np.ndarray) -> bytes:
    f = BytesIO()
    Image.fromarray(picture).save(f, "JPEG", quality=95)
    return f.getvalue()
