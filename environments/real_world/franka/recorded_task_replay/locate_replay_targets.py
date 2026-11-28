# Copyright 2026 The RPent Authors.
# SPDX-License-Identifier: Apache-2.0

"""为视觉定位提供 Molmo 到视觉 Agent 的有界回退路径。"""

from typing import Any, Callable
import numpy as np
from environments.real_world.franka.recorded_task_replay.recorded_states_and_poses import GroundingError, localize


def localize_with_fallback(
    toolkit: Any, robot: str, anchor: dict, molmo: Any, *, arm: str | None, agent: Any = None, note: Callable[[str], None] = lambda _: None
) -> np.ndarray:
    """先尝试 Molmo，必要时刷新观测后尝试点选代理。"""
    localization_attempts = []
    query = dict(anchor)
    try:
        for provider, selector in (("molmo", molmo), ("agent", agent)):
            if selector is None:
                raise GroundingError("no fallback selector configured")
            toolkit.raise_if_cancelled()
            try:
                point = localize(toolkit.state, robot, query, selector, arm=arm)
            except GroundingError as exc:
                localization_attempts.append({"provider": provider, "status": "failed", "reason": str(exc)})
                if provider == "agent" or agent is None:
                    raise
                note("Molmo localization failed; refreshing observation for the grounding agent.")
                query["phrase"] = (
                    anchor["phrase"]
                    + ". A previous selection failed: "
                    + str(exc)[:1000]
                    + ". Select a different visible material point on the SAME named part."
                )
                toolkit.raise_if_cancelled()
                toolkit.refresh_flash_state()
            else:
                localization_attempts.append({"provider": provider, "status": "valid", "point_xyz": point.tolist()})
                return point
    finally:
        toolkit.state.save("flash_grounding.json", {"anchor": anchor, "attempts": localization_attempts})
    raise GroundingError("no point selector produced a valid target")
