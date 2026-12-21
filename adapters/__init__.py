"""
Unified Adapter Factory for `mock`, `isaaclab`, and `real` Backends.
"""

from __future__ import annotations

from typing import Any, Dict, Optional, Tuple

from adapters.base import CameraAdapter, CameraFrame, RobotAdapter, RobotState
from adapters.isaaclab_adapter import IsaacLabCameraAdapter, IsaacLabRobotAdapter
from adapters.mock_adapter import MockCameraAdapter, MockRobotAdapter
from adapters.real_adapter import (
    REQUIRED_CONFIRMATION_TOKEN,
    RealCameraAdapter,
    RealRobotAdapter,
)
import config
from mock_isaac_env import MockIsaacEnv


def create_mock_backend(
    cfg: Optional[Dict[str, Any]] = None,
    rng_seed: Optional[int] = None,
    add_noise: bool = False,
    lighting_mode: str = "normal",
    render_ee_occlusion: Optional[bool] = None,
) -> Tuple[MockIsaacEnv, MockCameraAdapter, MockRobotAdapter]:
    """Instantiate a shared `MockIsaacEnv` along with its camera and robot adapters."""
    c = cfg if cfg is not None else config.CFG
    seed = int(rng_seed if rng_seed is not None else c["system"].get("seed", 42))
    env = MockIsaacEnv(
        rng_seed=seed,
        cfg=c,
        use_dls_ik=True,
        render_ee_occlusion=render_ee_occlusion,
    )
    cam = MockCameraAdapter(env=env, cfg=c, add_noise=add_noise, lighting_mode=lighting_mode)
    arm = MockRobotAdapter(env=env, cfg=c)
    return env, cam, arm


__all__ = [
    "CameraAdapter",
    "CameraFrame",
    "RobotAdapter",
    "RobotState",
    "MockCameraAdapter",
    "MockRobotAdapter",
    "IsaacLabCameraAdapter",
    "IsaacLabRobotAdapter",
    "RealCameraAdapter",
    "RealRobotAdapter",
    "REQUIRED_CONFIRMATION_TOKEN",
    "create_mock_backend",
]
