import sys
from pathlib import Path

import numpy as np
import pytest

SRC = Path(__file__).resolve().parents[1] / 'src'
sys.path[:0] = [str(SRC / 'vlabench'), str(SRC / 'xvla')]


def test_heights_cover_every_primitive():
    import geometry as G

    assert set(G.GRASP_HEIGHT) == set(G.NEUTRAL)
    assert set(G.PLACE_PRIMITIVES) < set(G.NEUTRAL)


def test_point_projects_back_to_itself():
    import geometry as G

    K = np.array([[500.0, 0, 240], [0, 500.0, 240], [0, 0, 1]])
    E = np.eye(4)
    E[:3, :3] = np.diag([1.0, -1.0, -1.0])
    E[:3, 3] = [0.1, -0.2, 2.0]
    uv = np.array([0.4, 0.7])
    world = G.backproject01(uv, K, E, 0.8)
    assert np.isclose(world[2], 0.8)
    assert np.allclose(G.project01(world, K, E), uv)


def test_state_is_in_robot_frame():
    pytest.importorskip('scipy')
    import pi05_transforms as T

    state = T.state_from_ee([0.0, -0.4, 0.78, 1.0, 0.0, 0.0, 0.0, 0.04])
    assert np.allclose(state, [0, 0, 0, 0, 0, 0, 0.04])
