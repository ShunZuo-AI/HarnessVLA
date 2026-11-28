# Copyright 2026 The RPent Authors.
# SPDX-License-Identifier: Apache-2.0

"""结合图像定位点与确认过的物体掩码测量整体特征。"""

import numpy as np
from toolkits.geometry import target_identity
from toolkits.geometry.fit_point_cloud_shapes import observed_silhouette
from toolkits.geometry.measured_rectangle import observed_face, rectangle_value
from toolkits.geometry.package_identity import package_description, select_package
from toolkits.geometry.rgbd_parts import cuboid_vertices, measure, object_points

FEATURES = {
    "inner_rim_center": "3d_center_in_observed_inner_upper_opening_edge_plane",
    "plate_center": "circular_support_surface_center_at_fitted_support_plane_height",
    "lid_center": "sealed_circular_lid_center_in_fitted_lid_plane",
    "rectangle_center": "center_of_complete_observed_main_rectangular_top_face",
    "body_segment_center": "axis_midpoint_of_observed_main_cylindrical_barrel_excluding_neck_and_mouth",
    "inner_rim_radius": "inner_opening_radius_at_the_observed_lip_ridge",
    "rim_extrema": "inner_lip_extrema_left_right_near_far_in_the_projected_camera_basis",
    "top_corners": "top_face_corners_far_left_far_right_near_left_near_right",
    "cuboid_corners": "upright_cuboid_top_then_bottom_corners_on_an_observed_contacting_plane",
    "top_size": "long_and_short_edge_lengths_of_the_rectangular_top_face",
    "object_height": "visible_vertical_extent_along_the_provider_up_direction",
    "height_above_support": "highest_observed_object_surface_above_a_nearby_horizontal_support_plane",
    "supported_height": "upper_surface_height_above_an_observed_contacting_support_plane",
}


def cuboid_from_top_and_support(top, support, up_direction):
    """从顶面角点与支撑面推算底面角点，保留两项测量的不确定性。"""
    level = support["quality"].get("support_height_m")
    vertices = cuboid_vertices(top["value"], up_direction, level, support["value"])
    warnings = list(dict.fromkeys([*top["warnings"], *support["warnings"], "vertical_sides_to_observed_support_assumed"])) if vertices is not None else []
    return {
        **top,
        "value": vertices,
        "definition": FEATURES["cuboid_corners"],
        "warnings": warnings,
        "quality": {"support_height_m": level, "top": top["quality"], "contact": support["quality"]},
        "evidence_status": "inferred" if vertices is not None else "unknown",
        "fit_accepted": False,
        "reason": None if vertices is not None else "upright_top_and_contacting_support_required",
    }


class ObjectMeasurement:
    """组织单次物体定位、身份确认和几何测量。"""

    def __init__(self, observation, data, grounder, segmenter, cancel, *, evidence=None, direction_camera=None, projected_rc=None):
        self.observation = observation
        self.measurements = data
        self.grounder = grounder
        self.segmenter = segmenter
        self.cancel = cancel
        self.evidence = evidence
        self.direction_camera = direction_camera
        self.projected_rc = projected_rc

    def run(self):
        """定位目标、建立候选区域，再测量表面或指定几何量。"""
        self.locate_target()
        self.collect_candidate_regions()
        if not self.requested_features:
            return self.measure_surface()
        return self.measure_features()

    def locate_target(self):
        """解析测量需求并定位原始图像中的目标点。"""
        self.output_features = self.measurements.get("required_geometry", [])
        self.requested_features = list(self.output_features)
        if "cuboid_corners" in self.requested_features:
            self.requested_features = list(dict.fromkeys([k for k in self.requested_features if k != "cuboid_corners"] + ["top_corners", "supported_height"]))
        self.image = self.observation.png_bytes()
        self.image_height, self.image_width = self.observation.rgb.shape[:2]
        self.target_pixel = self.projected_rc
        if self.target_pixel is None:
            selected = self.grounder.ground(self.image, self.measurements["query"])
            self.measurements["calls"]["grounding"] += 1
            if selected.found and selected.point_xy is not None:
                self.col, self.row = selected.point_xy
                if selected.image_size != (self.image_width, self.image_height) or not (0 <= self.row < self.image_height and 0 <= self.col < self.image_width):
                    raise ValueError("grounding raster identity or pixel bounds mismatch")
                self.target_pixel = [min(self.image_height - 1, round(self.row)), min(self.image_width - 1, round(self.col))]
        if self.target_pixel is not None:
            self.row, self.col = self.target_pixel
            self.measurements["pixel_rc"] = list(self.target_pixel)
            if self.evidence is not None and self.observation.valid_mask[tuple(self.target_pixel)]:
                # Only use the proposal to check the same surface in a synchronized view.
                self.evidence["anchor_xyz"] = self.observation.world_xyz[tuple(self.target_pixel)]

    def collect_candidate_regions(self):
        """按包装、颜色和深度线索收集候选表面。"""
        self.point_cloud = None
        self.candidates = {}
        self.regions = {}
        self.faces = {}
        self.decisions = {}
        self.selection_reason = "target_not_identified"
        self.subject = target_identity.target_subject(self.measurements["query"])
        self.relational = self.subject != self.measurements["query"]
        # Color/label shortcuts do not verify the relation to the landmarks.
        self.hue = None if self.relational else target_identity.box_color(self.subject)
        self.box_search = self.hue is not None
        self.package = None if self.relational else package_description(self.subject)
        if self.package is not None:
            proposal, self.selection_reason = select_package(
                self.observation, self.measurements["query"], self.package, self.target_pixel, self.grounder, self.measurements, self.cancel
            )
            if proposal is not None:
                (self.regions["package"], self.candidates["package"], self.faces["package"], self.decisions["package"]) = proposal
        elif self.box_search:
            from toolkits.geometry.chromatic_region import unique_colored_box

            mask, self.selection_reason = unique_colored_box(self.observation, self.hue, cube="cube" in self.measurements["query"].lower().split())
            if mask is not None:
                self.regions["color_depth"] = mask
                self.candidates["color_depth"] = object_points(
                    self.observation.world_xyz, self.observation.valid_mask, mask, self.observation.camera_to_world[:3, 2]
                )
                self.measurements["color_depth_evidence"] = {"color": self.hue, "search_scope": self.selection_reason}
        elif self.target_pixel is not None:
            self.selection_reason = "no_consistent_object_mask"
            camera = self.observation.camera_to_world
            from toolkits.geometry.depth_foreground import anchored_plane, described_lightness, foreground

            appearance = described_lightness(self.subject)

            mask, depth_info = foreground(
                self.observation.world_xyz,
                self.observation.valid_mask,
                self.observation.up_direction,
                camera,
                [self.row, self.col],
                rgb=self.observation.rgb,
                lightness=appearance,
            )
            self.measurements["depth_selection"] = depth_info
            if any(
                k in ("top_size", "top_corners", "rectangle_center", "lid_center", "plate_center", "supported_height", "height_above_support")
                for k in self.requested_features
            ):
                plane = anchored_plane(self.observation.world_xyz, self.observation.valid_mask, self.observation.up_direction, camera, [self.row, self.col])
                if plane is not None:
                    self.regions["anchor_plane"] = plane
                    self.candidates["anchor_plane"] = self.observation.world_xyz[plane]
                    self.measurements["plane_touches_frame"] = bool(plane[0].any() or plane[-1].any() or plane[:, 0].any() or plane[:, -1].any())
            if mask is not None:
                self.regions["depth"] = mask
                self.candidates["depth"] = object_points(self.observation.world_xyz, self.observation.valid_mask, mask, camera[:3, 2])
        if (
            not self.box_search
            and self.package is None
            and self.target_pixel is not None
            and self.measurements.get("pixel_rc") is not None
            and any(k in ("rectangle_center", "top_corners", "top_size") for k in self.requested_features)
        ):
            from toolkits.geometry.chromatic_region import colored_region, described_hue

            camera = self.observation.camera_to_world
            self.hue = described_hue(self.subject)
            if camera is not None and self.hue is not None:
                optical = (self.observation.world_xyz - camera[:3, 3]) @ camera[:3, 2]
                chromatic = colored_region(
                    self.observation.rgb,
                    optical,
                    self.observation.valid_mask,
                    self.measurements["pixel_rc"],
                    self.hue,
                    world=self.observation.world_xyz,
                    up=self.observation.up_direction,
                )
                if chromatic is not None:
                    mask, core, color_evidence = chromatic
                    self.regions["color_depth"] = mask
                    self.candidates["color_depth"] = object_points(self.observation.world_xyz, self.observation.valid_mask, mask, camera[:3, 2])
                    self.measurements["color_depth_evidence"] = {**color_evidence, "interior_pixel_rc": core}
                # A nearby uncolored surface cannot substitute for the requested object.
                self.candidates = {k: v for k, v in self.candidates.items() if k == "color_depth"}
                self.regions = {k: v for k, v in self.regions.items() if k in self.candidates}
                if not self.candidates:
                    self.selection_reason = "described_color_has_no_unambiguous_depth_contour"

        # Associate a projected surface with the same material before verifying its identity.
        if self.projected_rc is not None:
            for source, mask in list(self.regions.items()):
                if not mask[tuple(self.projected_rc)]:
                    self.regions.pop(source)
                    self.candidates.pop(source, None)
                    self.decisions.pop(source, None)
                    self.selection_reason = "visual_hint_disagrees_with_region"

    def confirm_region(self, source):
        """缓存候选区域的目标身份核对结果。"""
        if source not in self.decisions:
            self.cancel()
            matched = False
            if self.relational and self.evidence is not None and "source_points" in self.evidence:
                from toolkits.geometry.combine_camera_views import surfaces_overlap

                points = self.observation.world_xyz[self.regions[source] & self.observation.valid_mask]
                matched = surfaces_overlap(self.evidence["source_points"], points[:: max(1, len(points) // 2500)])
            decision = target_identity.verify_region(
                self.observation,
                self.regions[source],
                self.subject if matched else self.measurements["query"],
                self.grounder,
                self.measurements,
                None if source == "color_depth" else self.target_pixel,
                compare_peers=not (self.box_search or matched),
                matched_instance=matched,
                require_material_point=matched or (source == "color_depth" and self.selection_reason == "occluded_box_only_visible_material"),
            )
            if matched and decision["accepted"]:
                decision["matched_source_material"] = True
            self.decisions[source] = decision
        return self.decisions[source]["accepted"]

    def record_region(self, region):
        """保存已确认区域的实测点及观测来源。"""
        if self.evidence is not None:
            coords = self.observation.world_xyz[region & self.observation.valid_mask]
            if len(coords):
                self.evidence["points"] = coords[:: max(1, len(coords) // 2500)]
                self.evidence["observation"] = self.observation

    def measure_surface(self):
        """选择已确认表面，返回单点或可见区域测量。"""
        for source in ("package", "color_depth", "depth", "anchor_plane", "sam_fallback"):
            if source == "sam_fallback" and self.segmenter is not None and not self.box_search and self.package is None:
                # A second mask can fix a poor depth component, not an ambiguous identity.
                if any(
                    d["reason"]
                    not in {
                        "local_model_did_not_confirm_target",
                        "insufficient_resolved_target_pixels",
                        "visible_target_too_narrow",
                        "open_container_cavity_not_observed",
                    }
                    for d in self.decisions.values()
                ):
                    break
                self.cancel()
                prompt = {"point": self.target_pixel} if self.target_pixel is not None else {"text_prompt": self.measurements["query"]}
                found = self.segmenter.segment(self.image, **prompt)
                self.measurements["calls"]["segment"] += 1
                if found.found:
                    mask = np.asarray(found.mask)
                    if mask.dtype != np.bool_ or mask.shape != (self.image_height, self.image_width):
                        raise ValueError("Object mask does not match RGB.")
                    if self.target_pixel is not None and mask[tuple(self.target_pixel)] and self.observation.valid_mask[tuple(self.target_pixel)]:
                        self.regions[source] = mask
                    elif self.target_pixel is None and self.projected_rc is None and (mask & self.observation.valid_mask).any():
                        # Verify foreground material from an independent text proposal.
                        self.regions[source] = mask
                if source in self.regions and (self.observation.up_direction is None or self.observation.camera_to_world is None):
                    self.regions.pop(source)
                if source in self.regions:
                    if self.measurements.get("depth_selection", {}).get("support_height_m") is None:
                        from toolkits.geometry.depth_foreground import foreground

                        anchor = target_identity.material_pixel(self.regions[source], self.target_pixel)
                        _, info = foreground(
                            self.observation.world_xyz, self.observation.valid_mask, self.observation.up_direction, self.observation.camera_to_world, anchor
                        )
                        self.measurements["depth_selection"] = info
                    # Whole-scene peer checks need a measurable support.
                    if self.measurements.get("depth_selection", {}).get("support_height_m") is None:
                        self.regions.pop(source)
            if source not in self.regions or not self.confirm_region(source):
                continue
            region = self.regions[source] & self.observation.valid_mask
            pixel = self.decisions[source].get("material_pixel_rc") or target_identity.material_pixel(region, self.target_pixel)
            points = self.observation.world_xyz[region]
            surface = self.observation.world_xyz[tuple(pixel)].tolist()
            self.measurements.update(
                status="usable",
                found=True,
                pixel_rc=pixel,
                surface_point_xyz=surface,
                world_xyz=surface,
                evidence_status="measured",
                identity_evidence=self.decisions,
            )
            self.measurements["calls"]["back_project"] += 1
            if self.measurements["measurement"] == "visible_region":
                self.measurements.update(
                    world_xyz=np.median(points, axis=0).tolist(), visible_bounds_xyz=[points.min(axis=0).tolist(), points.max(axis=0).tolist()]
                )
            self.record_region(region)
            return region
        self.measurements["identity_evidence"] = self.decisions
        target_identity.need_observation(self.measurements, next((d["reason"] for d in self.decisions.values()), self.selection_reason))
        return None

    def measure_feature(self, name):
        """依次尝试候选表面，返回指定几何量及质量证据。"""
        self.cancel()
        value = None
        quality = {}
        warnings = []
        cam = self.observation.camera_to_world
        order = ("depth",) if name not in ("rectangle_center", "top_size", "top_corners", "height_above_support") else ("depth", "anchor_plane")
        if name in ("rectangle_center", "top_size", "top_corners") and self.measurements.get("plane_touches_frame"):
            order = ("anchor_plane", *order)
        if "package" in self.candidates:
            order = ("package", *order)
        if "color_depth" in self.candidates:
            order = ("color_depth", *order)
        for source in order:
            if source not in self.candidates:
                continue
            if source == "color_depth" and self.selection_reason == "occluded_box_only_visible_material" and name != "object_height":
                quality = {"reason": "complete_box_face_not_observed"}
                continue
            self.point_cloud = self.candidates[source]
            if len(self.point_cloud) < 25:
                continue
            measured_rectangle = name in ("rectangle_center", "top_size", "top_corners")
            if measured_rectangle:
                if source not in self.faces:
                    self.faces[source] = observed_face(self.observation, self.regions[source], self.point_cloud)
                face = self.faces[source]
                if face is None or not face["supported"].all():
                    quality = {"reason": "rectangle_edges_not_observed"}
                    continue
                if face["clipped"] and (not face["wall_extended"] or name != "rectangle_center"):
                    quality = {"reason": "full_face_limits_outside_view"}
                    continue
            if name in ("supported_height", "height_above_support"):
                from toolkits.geometry.depth_foreground import nearby_support_height

                z0 = self.measurements.get("depth_selection", {}).get("support_height_m")
                if self.observation.up_direction is None:
                    quality = {"reason": "support_plane_not_observed"}
                    continue
                low, high = np.quantile(self.point_cloud @ self.observation.up_direction, [0.002, 0.998])
                if z0 is None or high - z0 < 0.006:
                    z0 = nearby_support_height(
                        self.observation.world_xyz, self.observation.valid_mask, self.regions[source], self.observation.up_direction, high
                    )
                if z0 is None:
                    quality = {"reason": "support_plane_not_observed"}
                    continue
                if (name == "supported_height" and abs(low - z0) > 0.007) or high <= z0:
                    quality = {"reason": "contact_with_support_not_observed"}
                    continue
                value = float(high - z0)
                quality = {"support_height_m": z0, "observed_contact_gap_m": float(low - z0)}
                if name == "supported_height":
                    quality["warnings"] = ["resting_on_observed_support_assumed"]
            elif measured_rectangle:
                basis = self.direction_camera if self.direction_camera is not None else cam
                value = rectangle_value(face, name, basis)
                quality = {
                    "physical_edges": face["supported"].tolist(),
                    "support_pixels": face["n_support"],
                    "sample_pitch_m": face["pitch"],
                    "wall_extended": face["wall_extended"],
                }
                if face["clipped"]:
                    warnings.append("clipped_roof_center_uses_observed_side_wall")
                if value is None:
                    quality["reason"] = "camera_relative_corner_order_unresolved"
            elif name == "plate_center":
                rim = observed_silhouette(self.regions[source], self.observation.valid_mask)
                value, quality = measure(self.point_cloud, self.observation.up_direction, name, boundary_points=self.observation.world_xyz[rim])
            else:
                basis = self.direction_camera if self.direction_camera is not None else cam
                value, quality = measure(
                    self.point_cloud, self.observation.up_direction, name, None if basis is None else basis[:3, 0], None if basis is None else -basis[:3, 2]
                )
            if value is None:
                continue
            # Single horizontal supports get mistaken for rims when a point selects a tabletop.
            if name in ("inner_rim_center", "inner_rim_radius", "rim_extrema") and self.observation.up_direction is not None:
                vertical = np.ptp(np.quantile(self.point_cloud @ self.observation.up_direction, [0.01, 0.99]))
                if vertical < 0.003:
                    value = None
                    quality = {"reason": "flat_region_has_no_resolved_open_lip"}
                    continue
            quality["region_source"] = source
            if source == "color_depth":
                quality["color_depth_evidence"] = self.measurements["color_depth_evidence"]
                warnings.append("region_selected_by_described_color_and_depth")
            if not self.confirm_region(source):
                value = None
                quality = {"reason": self.decisions[source]["reason"]}
                continue
            if quality.get("coverage", 360) < 235:
                warnings.append("partial_circular_arc")
            if source == "anchor_plane" and self.measurements.get("plane_touches_frame"):
                warnings.append("object_mask_touches_image_border")
            if source == "depth" and self.measurements["depth_selection"]["anchor_distance_px"] > 3:
                warnings.append("grounded_pixel_adjacent_to_depth_component")
            if source == "depth" and self.measurements["depth_selection"].get("selected_by_relative_lightness"):
                warnings.append("neighbor_selected_by_described_lightness")
            if name == "object_height":
                warnings.append("visible_vertical_extent_only")
            warnings.extend(quality.get("warnings", []))
            self.measurements["segment_mode"] = source
            break
        return {
            "value": value,
            "definition": FEATURES[name],
            "unit": "m",
            "source_step": self.observation.step,
            "source_camera": self.observation.camera,
            "world_frame_id": self.observation.world_frame_id,
            "source_refs": dict(self.observation.source_refs),
            "evidence_status": "inferred" if value is not None else "unknown",
            "fit_accepted": value is not None and not warnings,
            "warnings": warnings,
            "quality": quality,
            "reason": None if value is not None else quality.get("reason", self.selection_reason),
        }

    def finish_features(self):
        """汇总几何量、缺失证据和最终目标区域。"""
        if "cuboid_corners" in self.output_features:
            self.feature_results["cuboid_corners"] = cuboid_from_top_and_support(
                self.feature_results["top_corners"], self.feature_results["supported_height"], self.observation.up_direction
            )
            self.feature_results = {name: self.feature_results[name] for name in self.output_features}
        count = sum(f["value"] is not None for f in self.feature_results.values())
        alerts = [{"quantity": k, "reason": self.image_width} for k, f in self.feature_results.items() for self.image_width in f["warnings"]]
        self.measurements.update(
            geometry=self.feature_results,
            warnings=alerts,
            found=bool(count),
            definition="object_mask_rgbd_geometry",
            evidence_status="inferred" if count else "unknown",
            status="need_observation" if not count else "partial" if count < len(self.feature_results) else "warning" if alerts else "usable",
        )
        if count < len(self.feature_results):
            self.measurements["missing_geometry"] = [k for k, f in self.feature_results.items() if f["value"] is None]
        self.measurements["identity_evidence"] = self.decisions
        if not count:
            if self.evidence is not None:
                for source in self.regions:
                    if self.confirm_region(source):
                        self.record_region(self.regions[source])
                        break
            self.selection_reason = next(
                (d["reason"] for d in self.decisions.values() if not d["accepted"]),
                next((f["reason"] for f in self.feature_results.values() if f["reason"]), self.selection_reason),
            )
            target_identity.need_observation(self.measurements, self.selection_reason)
        elif self.measurements.get("segment_mode") in self.regions:
            self.record_region(self.regions[self.measurements["segment_mode"]])
            self.measurements["pixel_rc"] = self.decisions[self.measurements["segment_mode"]].get("material_pixel_rc") or target_identity.material_pixel(
                self.regions[self.measurements["segment_mode"]] & self.observation.valid_mask, self.target_pixel
            )
            return self.regions[self.measurements["segment_mode"]]
        return None

    def measure_features(self):
        """逐项测量所需几何量，再汇总结果。"""
        self.feature_results = {name: self.measure_feature(name) for name in self.requested_features}
        return self.finish_features()


def run(observation, data, grounder, segmenter, cancel, *, evidence=None, direction_camera=None, projected_rc=None):
    """在固定观测中确认目标并测量所需几何量。"""
    measurement = ObjectMeasurement(
        observation, data, grounder, segmenter, cancel, evidence=evidence, direction_camera=direction_camera, projected_rc=projected_rc
    )
    return measurement.run()
