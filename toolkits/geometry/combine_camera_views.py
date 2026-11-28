# Copyright 2026 The RPent Authors.
# SPDX-License-Identifier: Apache-2.0

"""当单一视角证据不足时，用标定好的其他视角补充几何观测。"""

from __future__ import annotations
import time
import numpy as np
from scipy.spatial import cKDTree
from harnessvla.tools import ToolResult
from toolkits.camera_observation_types import GeometryObservation


def needs_more_geometry(result):
    return result.get("status") in {"partial", "need_observation", "warning"}


def has_accepted_value(field):
    return field.get("value") is not None and field.get("fit_accepted") is True


def surfaces_overlap(a, b):
    """检查独立确认的实测表面在公共坐标系中是否重叠。"""
    if a is None or b is None or not len(a) or not len(b):
        return False
    span = min(np.linalg.norm(np.ptp(a, axis=0)), np.linalg.norm(np.ptp(b, axis=0)))
    tol = np.clip(0.045 * span, 0.0025, 0.012)
    nearest = cKDTree(a).query(b)[0]
    reverse = cKDTree(b).query(a)[0]
    return min(np.count_nonzero(nearest < tol), np.count_nonzero(reverse < tol)) >= 5 and max(np.mean(nearest < tol), np.mean(reverse < tol)) >= 0.09


def definite_twins(data):
    reasons = [data.get("reason")] + [v.get("reason") for v in data.get("identity_evidence", {}).values()]
    return bool(
        set(reasons)
        & {
            "multiple_matching_colored_boxes",
            "multiple_matching_packages",
            "another_compatible_open_container",
            "another_occluded_colored_instance",
            "another_occluded_compatible_instance",
            "another_visually_compatible_instance",
        }
    )


def project_hint(points, observation):
    """查找投影到当前相机后也有实测支持的来源表面。"""
    pose = observation.camera_to_world
    optical = (points - pose[:3, 3]) @ pose[:3, :3]
    front = np.isfinite(optical).all(axis=1) & (optical[:, 2] > 0)
    points, optical = points[front], optical[front]
    pixels = optical @ observation.intrinsics.T
    uv = pixels[:, :2] / pixels[:, 2, None]
    h, w = observation.valid_mask.shape
    inside = ((uv >= 0) & (uv < [w, h])).all(axis=1)
    if not inside.any():
        return None, "source_region_outside_view"
    xy = np.minimum(np.rint(uv[inside]).astype(int), [w - 1, h - 1])
    return_code = xy[:, ::-1]
    index = tuple(return_code.T)
    # 深度差不超过 1 厘米，排除被遮挡的投影。
    gaps = np.linalg.norm(observation.world_xyz[index] - points[inside], axis=1)
    visible = observation.valid_mask[index] & (gaps <= 0.01)
    if not visible.any():
        return None, "source_region_not_visible_at_measured_depth"
    return_code = return_code[visible]
    center = np.median(return_code, axis=0)
    pixel = return_code[np.argmin(np.linalg.norm(return_code - center, axis=1))]
    return pixel.tolist(), None


def merge_fields(primary, candidate):
    fields = primary.get("geometry", {})
    merged = False
    for name, other in candidate.get("geometry", {}).items():
        current = fields.get(name)
        if (
            current is not None
            and other.get("value") is not None
            and (current.get("value") is None or (has_accepted_value(other) and not has_accepted_value(current)))
        ):
            fields[name] = {**other, "source_camera": other.get("source_camera", candidate["camera"])}
            merged = True
    if merged:
        warnings = [{"quantity": k, "reason": w} for k, f in fields.items() for w in f.get("warnings", ())]
        missing = any(f.get("value") is None for f in fields.values())
        primary.update(
            found=True,
            warnings=warnings,
            evidence_status="inferred",
            status="partial" if missing else "warning" if warnings or not all(map(has_accepted_value, fields.values())) else "usable",
        )
        if not missing:
            primary.pop("reason", None)
            primary.pop("missing_geometry", None)
    return merged


def observe_with_alternatives(provider, measure, query, camera, step, measurement, fields, cancel):
    """固定记录步骤后，跨相机核对指定目标实例。"""
    start = time.perf_counter()
    cancel()
    try:
        primary = provider.get_observation(camera=camera, step=step)
        if not isinstance(primary, GeometryObservation) or primary.camera != camera or (step >= 0 and primary.step != step):
            raise ValueError("Provider returned a different camera or step.")
    except (ValueError, LookupError, OSError, RuntimeError) as exception:
        return ToolResult(
            data={
                "agent": "GeometryTool",
                "status": "error",
                "code": "observation_unavailable",
                "camera": camera,
                "step": step,
                "world_xyz": None,
                "error": str(exception),
            }
        )
    evidence = {}
    initial = measure(query, camera, primary.step, measurement, fields, cancel, observation=primary, evidence=evidence)
    best = initial
    first = initial.data
    if first.get("status") == "error":
        return initial
    calls = dict(first.get("calls", {}))
    attempts = [{"camera": camera, "step": primary.step, "status": first["status"]}]
    if first.get("reason"):
        attempts[0]["reason"] = first["reason"]
    skipped = []
    used = []
    poses = [primary.camera_to_world]
    ambiguous = definite_twins(first)
    source_points = evidence.get("points")
    # 身份冲突时仅用实测锚点约束其他视角。
    if source_points is None and ambiguous and "anchor_xyz" in evidence:
        source_points = np.asarray([evidence["anchor_xyz"]])
    extra = getattr(provider, "additional_observations", None)
    if needs_more_geometry(first) and callable(extra):
        for observation in available_views(extra, primary, skipped):
            cancel()
            if not isinstance(observation, GeometryObservation):
                skipped.append({"reason": "invalid_observation"})
                continue
            reason = view_rejection_reason(observation, primary, poses)
            if reason:
                skipped.append({"camera": observation.camera, "reason": reason})
                continue
            poses.append(observation.camera_to_world)
            hint = None
            if source_points is not None:
                hint, reason = project_hint(source_points, observation)
            if ambiguous and hint is None and "points" not in evidence:
                # 无有效投影时，其他位置的相似物体不能消除歧义。
                skipped.append({"camera": observation.camera, "reason": reason or "source_hint_has_no_valid_3d"})
                continue
            other = {}
            if "points" in evidence:
                other["source_points"] = evidence["points"]
            result = measure(
                query,
                observation.camera,
                primary.step,
                measurement,
                fields,
                cancel,
                observation=observation,
                evidence=other,
                direction_camera=primary.camera_to_world,
                projected_rc=hint,
            )
            candidate = result.data
            attempt = record_view_attempt(observation, candidate, attempts, calls)
            if candidate["status"] == "error":
                attempt["reason"] = candidate.get("code", "view_measurement_failed")
                continue
            # 类别一致不能证明两个视角指向同一实例。
            if definite_twins(candidate):
                ambiguous = True
                attempt["reason"] = "same_description_refers_to_multiple_instances"
                if not candidate.get("found"):
                    best, evidence, used = result, {}, []
                continue
            if not candidate.get("found"):
                continue
            if ambiguous:
                # 投影位置还需独立的关系证据。
                if hint is None or not any(e.get("accepted") and e.get("relation_verified") for e in candidate.get("identity_evidence", {}).values()):
                    attempt["reason"] = "same_description_refers_to_multiple_instances"
                    continue
            if (best.data.get("found") or "points" in evidence) and not surfaces_overlap(evidence.get("points"), other.get("points")):
                attempt["reason"] = "same_target_not_confirmed_across_views"
                continue
            ambiguous = False
            if not best.data.get("found"):
                best, evidence = result, other
                used = [observation.camera]
                if other.get("points") is not None:
                    source_points = other["points"]
            elif merge_fields(best.data, candidate):
                used.append(observation.camera)
            if not needs_more_geometry(best.data):
                break
    return finish_multiview_result(best, ambiguous, camera, attempts, skipped, used, fields, calls, start)


def available_views(extra, primary, skipped):
    """辅助传感器不可用时保留主视图的已有证据。"""
    try:
        yield from extra(primary)
    except (OSError, LookupError, ValueError, RuntimeError) as exception:
        skipped.append({"reason": "additional_observation_unavailable", "detail": str(exception)})


def view_rejection_reason(observation, primary, poses):
    """排除步骤、标定或光学位置不符合要求的视角。"""
    if observation.step != primary.step:
        return "different_pinned_step"
    if observation.camera_to_world is None or observation.intrinsics is None or observation.world_frame_id != primary.world_frame_id:
        return "incompatible_calibration_or_world_frame"
    same_pose = any(pose is not None and np.allclose(observation.camera_to_world, pose, rtol=0, atol=1e-5) for pose in poses)
    if observation.camera == primary.camera or same_pose:
        return "same_optical_view"
    return None


def record_view_attempt(observation, candidate, attempts, calls):
    """记录视角测量结果并累计模型调用次数。"""
    attempt = {"camera": observation.camera, "step": observation.step, "status": candidate["status"]}
    if candidate.get("reason"):
        attempt["reason"] = candidate["reason"]
    attempts.append(attempt)
    for name, count in candidate.get("calls", {}).items():
        calls[name] = calls.get(name, 0) + count
    return attempt


def finish_multiview_result(best, ambiguous, camera, attempts, skipped, used, fields, calls, start):
    """汇总跨视角证据，撤销身份冲突的结果。"""
    if ambiguous and best.data.get("found"):
        # 身份冲突使此前接受的几何量失效。
        prior = best.data
        best = ToolResult(data={k: prior[k] for k in ("agent", "query", "camera", "step", "measurement", "world_frame_id", "units", "model") if k in prior})
        best.data.update(
            status="need_observation", found=False, world_xyz=None, evidence_status="unknown", reason="same_description_refers_to_multiple_instances"
        )
        used = []
    data = best.data
    data["view_evidence"] = {"first_camera": camera, "first_status": attempts[0]["status"], "attempts": attempts, "skipped": skipped, "used_additional": used}
    if needs_more_geometry(data):
        quantities = data.get("geometry", {})
        missing = [k for k in (fields or quantities) if quantities.get(k, {}).get("value") is None]
        if missing:
            data["missing_geometry"] = missing
        if data["status"] == "need_observation":
            data["status"] = "insufficient_evidence"
            data.setdefault("reason", "requested_geometry_not_observable")
    data["calls"] = calls
    data["elapsed_ms"] = round((time.perf_counter() - start) * 1000, 2)
    return best
