"""Match RGB-D measurements to a DXF outline and a target height, then pick and place the matching parts."""
import argparse
import csv
from math import cos, radians, sin, tan
from pathlib import Path

import cv2
import ezdxf
import mujoco
import numpy as np
from ezdxf import units
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parent
SCENE = ROOT.parent / "mujoco_menagerie" / "universal_robots_ur5e" / "scene.xml"
SIZE = 480
TABLE_Z = 0.12
DESTINATIONS = np.array([[0.43, 0.18], [0.59, 0.18]])
PART_COLOR = (0.86, 0.18, 0.12, 1)

DXF = ROOT / "plate.dxf"
WIDTH_MM, LENGTH_MM, HOLE_MM = 42, 60, 16
HEIGHT_MM = 24
HEIGHT_TOLERANCE_MM = 3
OUTLINE_TOLERANCE_MM = 4
ROI = (132, 266, 353, 422)
PARTS = (
    ("too_tall", (0.405, -0.165), 48, 16, -16, PART_COLOR, False),
    ("target_red", (0.53, -0.10), 24, 16, 27, PART_COLOR, True),
    ("target_green", (0.53, -0.213), 24, 16, -34, (0.10, 0.67, 0.29, 1), True),
    ("wrong_hole", (0.654, -0.076), 24, 26, 20, (0.13, 0.34, 0.89, 1), False),
    ("solid", (0.665, -0.182), 24, 0, -24, PART_COLOR, False),
)


def make_scene_spec():
    spec = mujoco.MjSpec.from_file(str(SCENE))
    world = spec.worldbody
    world.add_camera(name="overhead", pos=[0.53, 0, 0.95], quat=[1, 0, 0, 0], fovy=48)
    world.add_geom(
        name="table", type=mujoco.mjtGeom.mjGEOM_BOX, pos=[0.53, 0, TABLE_Z - 0.025],
        size=[0.30, 0.31, 0.025], rgba=[0.37, 0.39, 0.42, 1], contype=2, conaffinity=2,
    )
    for index, destination in enumerate(DESTINATIONS):
        world.add_geom(
            name=f"destination_{index}", type=mujoco.mjtGeom.mjGEOM_BOX,
            pos=[*destination, TABLE_Z + 0.0003], size=[0.048, 0.048, 0.0003],
            rgba=[0.85, 0.65, 0.20, 1], contype=0, conaffinity=0,
        )
    return spec


def image_to_world(model, data, uv, optical_depth):
    camera = model.camera("overhead").id
    focal = SIZE / (2 * tan(radians(model.cam_fovy[camera]) / 2))
    u, v = uv + 0.5
    ray_camera = np.array([(u - SIZE / 2) / focal, (SIZE / 2 - v) / focal, -1])
    ray_world = data.cam_xmat[camera].reshape(3, 3) @ ray_camera
    origin = data.cam_xpos[camera]
    return origin + ray_world * optical_depth


def joint_goal(model, current, target, joints, dofs, site):
    ik = mujoco.MjData(model)
    ik.qpos[:] = current.qpos
    jacobian = np.zeros((3, model.nv))
    for _ in range(180):
        mujoco.mj_forward(model, ik)
        error = target - ik.site_xpos[site]
        if np.linalg.norm(error) < 0.0005:
            return ik.qpos[joints].copy()
        mujoco.mj_jacSite(model, ik, jacobian, None, site)
        jac = jacobian[:, dofs]
        delta = jac.T @ np.linalg.solve(jac @ jac.T + 0.004 * np.eye(3), error)
        ik.qpos[joints] = np.clip(ik.qpos[joints] + delta, model.jnt_range[:6, 0], model.jnt_range[:6, 1])
    raise RuntimeError(f"IK did not converge for {target}")


def picture(renderer, data, camera):
    renderer.update_scene(data, camera=camera)
    return Image.fromarray(renderer.render())


def place_part(model, renderer, data, part_joint, half_height, target, result, *, destination, capture=None):
    part_q = int(part_joint.qposadr[0])
    part_v = int(part_joint.dofadr[0])
    site = model.site("attachment_site").id
    joints = model.jnt_qposadr[:6]
    dofs = model.jnt_dofadr[:6]
    orbit = mujoco.MjvCamera()
    orbit.lookat[:] = [0.32, 0.0, 0.23]
    orbit.distance = 1.4
    orbit.azimuth = 128
    orbit.elevation = -37
    frames = []
    carry_offset = None

    def step():
        mujoco.mj_step(model, data)
        if carry_offset is not None:
            mujoco.mj_forward(model, data)
            data.qpos[part_q:part_q + 3] = data.site_xpos[site] + carry_offset
            data.qvel[part_v:part_v + 6] = 0
            mujoco.mj_forward(model, data)

    def move(point):
        initial = data.ctrl.copy()
        goal = joint_goal(model, data, point, joints, dofs, site)
        for tick in range(950):
            t = min(1, (tick + 1) / 400)
            data.ctrl[:] = initial + t * t * (3 - 2 * t) * (goal - initial)
            step()
            if capture and tick % 42 == 0:
                mujoco.mj_forward(model, data)
                frames.append(picture(renderer, data, orbit))
        mujoco.mj_forward(model, data)
        return 1000 * np.linalg.norm(data.site_xpos[site] - point)

    pick = target.copy()
    pick[2] += 0.025
    lift = pick + [0, 0, 0.13]
    drop = np.array([*destination, pick[2] + 0.025])
    move(lift)
    result["approach_mm"] = float(move(pick))
    actual = data.qpos[part_q:part_q + 3].copy()
    offset = actual - data.site_xpos[site]
    vertical_gap = -offset[2] - half_height
    if (
        result["approach_mm"] > 20
        or np.linalg.norm(offset[:2]) > 0.018
        or abs(vertical_gap - 0.025) > 0.017
    ):
        return result, frames

    # Ideal suction: carry at fixed translation, then let MuJoCo settle the free body.
    carry_offset = offset
    move(lift)
    move(drop + [0, 0, 0.13])
    move(drop)
    carry_offset = None
    for _ in range(300):
        step()
    mujoco.mj_forward(model, data)
    final = data.qpos[part_q:part_q + 3].copy()
    result["drop_mm"] = float(1000 * np.linalg.norm(final[:2] - destination))
    result["placed"] = bool(result["drop_mm"] <= 25 and abs(final[2] - TABLE_Z - half_height) < 0.004)
    if capture:
        final_frame = picture(renderer, data, orbit)
        final_frame.save(capture / "placement.png")
        frames.extend([final_frame] * 10)
    return result, frames


def write_drawing(path):
    doc = ezdxf.new("R2010", units=units.MM)
    plane = doc.modelspace()
    x, y = LENGTH_MM / 2, WIDTH_MM / 2
    plane.add_lwpolyline([(-x, -y), (x, -y), (x, y), (-x, y)], close=True)
    plane.add_circle((0, 0), HOLE_MM / 2)
    doc.saveas(path)


def read_drawing(path):
    doc = ezdxf.readfile(path)
    if doc.units != units.MM:
        raise ValueError("Expected drawing units in millimetres.")
    outline, = doc.modelspace().query("LWPOLYLINE")
    hole, = doc.modelspace().query("CIRCLE")
    if not outline.closed or len(outline) != 4:
        raise ValueError("Expected a closed four-vertex rectangle.")
    points = np.asarray(outline.get_points("xy"), dtype=np.float32)
    dimensions = sorted(cv2.minAreaRect(points)[1])
    center = points.mean(axis=0)
    if np.linalg.norm(center - np.asarray(hole.dxf.center)[:2]) > 0.001:
        raise ValueError("Expected a centered circular hole.")
    return (*dimensions, 2 * hole.dxf.radius)


def ring_vertices_and_faces(hole_radius, half_height):
    # Put a vertex on each rectangle corner as well as around the circular hole.
    half_length, half_width = LENGTH_MM / 2000, WIDTH_MM / 2000
    corner_angle = np.arctan2(half_width, half_length)
    angles = np.sort(np.r_[np.linspace(0, 2 * np.pi, 64, endpoint=False),
                           corner_angle, np.pi - corner_angle,
                           np.pi + corner_angle, 2 * np.pi - corner_angle])
    dx, dy = np.cos(angles), np.sin(angles)
    extent = np.minimum(
        half_length / np.maximum(np.abs(dx), 1e-10),
        half_width / np.maximum(np.abs(dy), 1e-10),
    )
    outer = np.column_stack((dx * extent, dy * extent))
    inner = np.column_stack((dx * hole_radius, dy * hole_radius))
    count = len(angles)
    vertices = np.vstack([
        np.column_stack((loop, np.full(count, z)))
        for z in (-half_height, half_height)
        for loop in (outer, inner)
    ])
    faces = []
    for i in range(count):
        j = (i + 1) % count
        for a, b, c, d in (
            (j, i, i + count, j + count),
            (i + 2 * count, j + 2 * count, j + 3 * count, i + 3 * count),
            (i, j, j + 2 * count, i + 2 * count),
            (j + count, i + count, i + 3 * count, j + 3 * count),
        ):
            faces.extend(((a, b, c), (a, c, d)))
    return vertices.ravel(), np.asarray(faces).ravel()


def build_scene(parts):
    spec = make_scene_spec()
    for name, xy, height, hole, angle, color, _ in parts:
        half = height / 2000
        azimuth = radians(angle) / 2
        body = spec.worldbody.add_body(
            name=name, pos=[*xy, TABLE_Z + half], quat=[cos(azimuth), 0, 0, sin(azimuth)],
        )
        body.add_freejoint(name=name + "_free")
        body.add_geom(
            name=name + "_collision", type=mujoco.mjtGeom.mjGEOM_BOX,
            size=[LENGTH_MM / 2000, WIDTH_MM / 2000, half], mass=0.08,
            rgba=[0, 0, 0, 0] if hole else color, contype=2, conaffinity=2,
        )
        if hole:
            vertices, faces = ring_vertices_and_faces(hole / 2000, half)
            spec.add_mesh(name=name + "_ring", uservert=vertices, userface=faces)
            body.add_geom(name=name + "_visual", type=mujoco.mjtGeom.mjGEOM_MESH,
                          meshname=name + "_ring", rgba=color, mass=0,
                          contype=0, conaffinity=0)
    return spec.compile()


def contour_mm(model, data, contour, distance):
    return np.asarray([
        image_to_world(model, data, uv.astype(float), distance)[:2] * 1000
        for uv in contour[:, 0]
    ], dtype=np.float32)


def outline_iou(outer, holes, reference):
    width, length, diameter = reference
    rect = cv2.minAreaRect(outer)
    box = cv2.boxPoints(rect)
    edges = np.roll(box, -1, axis=0) - box
    axis = max(edges, key=np.linalg.norm)
    axis /= np.linalg.norm(axis)
    basis = np.column_stack((axis, (-axis[1], axis[0])))
    origin = np.array([100, 100])
    pixels_per_mm = 2

    expected = np.zeros((201, 201), dtype=np.uint8)
    half = np.rint(np.array([length, width]) * pixels_per_mm / 2).astype(int)
    cv2.rectangle(expected, tuple(origin - half), tuple(origin + half), 1, cv2.FILLED)
    cv2.circle(expected, tuple(origin), round(diameter * pixels_per_mm / 2), 0, cv2.FILLED)

    measured = np.zeros_like(expected)
    center = np.asarray(rect[0])
    for points, fill in [(outer, 1), *((hole, 0) for hole in holes)]:
        aligned = np.rint((points - center) @ basis * pixels_per_mm + origin).astype(np.int32)
        cv2.fillPoly(measured, [aligned], fill)
    return float(np.count_nonzero(measured & expected) / np.count_nonzero(measured | expected))


def inspect_parts(model, data, frame, depth, reference):
    x0, y0, x1, y1 = ROI
    camera = model.camera("overhead").id
    elevation = data.cam_xpos[camera, 2] - depth - TABLE_Z
    raised = np.zeros(depth.shape, dtype=np.uint8)
    raised[y0:y1, x0:x1] = (
        (elevation[y0:y1, x0:x1] > 0.010) & (elevation[y0:y1, x0:x1] < 0.075)
    )
    count, labels, areas, _ = cv2.connectedComponentsWithStats(raised)
    kernel = np.ones((3, 3), np.uint8)
    candidates = []
    for component in range(1, count):
        if not 400 <= areas[component, cv2.CC_STAT_AREA] <= 2600:
            continue
        region = labels == component
        height = float(np.percentile(elevation[region], 75))
        top = (region & (np.abs(elevation - height) < 0.003)).astype(np.uint8)
        sure_fg = cv2.erode(top, kernel) != 0
        if not np.any(sure_fg):
            continue
        labels_gc = np.full(depth.shape, cv2.GC_BGD, dtype=np.uint8)
        labels_gc[cv2.dilate(top, kernel) != 0] = cv2.GC_PR_BGD
        labels_gc[top != 0] = cv2.GC_PR_FGD
        labels_gc[sure_fg] = cv2.GC_FGD
        cv2.setRNGSeed(0)
        cv2.grabCut(frame, labels_gc, None, np.zeros((1, 65)), np.zeros((1, 65)),
                    2, cv2.GC_INIT_WITH_MASK)
        top &= np.isin(labels_gc, (cv2.GC_FGD, cv2.GC_PR_FGD)).astype(np.uint8)
        outlines, hierarchy = cv2.findContours(top, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
        if hierarchy is None:
            continue
        outer = max(range(len(outlines)), key=lambda i: cv2.contourArea(outlines[i]))
        holes = [i for i, link in enumerate(hierarchy[0]) if link[3] == outer and cv2.contourArea(outlines[i]) > 12]
        depth_top = float(np.median(depth[top != 0]))
        points = contour_mm(model, data, outlines[outer], depth_top)
        center, dimensions, _ = cv2.minAreaRect(points)
        width, length = sorted(dimensions)
        diameter = 0.0
        hole_offset = float("inf")
        if len(holes) == 1:
            hole_points = contour_mm(model, data, outlines[holes[0]], depth_top)
            hole_center, radius = cv2.minEnclosingCircle(hole_points)
            # OpenCV traces the foreground pixel centers around a hole.
            diameter = 2 * radius
            hole_offset = float(np.linalg.norm(np.asarray(center) - hole_center))
        holes_mm = [contour_mm(model, data, outlines[index], depth_top) for index in holes]
        similarity = outline_iou(points, holes_mm, reference)
        shape_ok = (
            len(holes) == 1 and hole_offset <= OUTLINE_TOLERANCE_MM and similarity >= 0.88
            and max(abs(measured - expected) for measured, expected in
                    zip((width, length, diameter), reference, strict=True)) <= OUTLINE_TOLERANCE_MM
        )
        height_mm = 1000 * height
        height_ok = abs(height_mm - HEIGHT_MM) <= HEIGHT_TOLERANCE_MM

        # Choose material near the center, rather than putting the suction point in the hole.
        v, u = np.nonzero(cv2.distanceTransform(top, cv2.DIST_L2, 5) >= 3)
        if not len(u):
            continue
        centroid = np.mean(outlines[outer][:, 0], axis=0)
        index = int(np.argmin((u - centroid[0]) ** 2 + (v - centroid[1]) ** 2))
        pixel = np.array([u[index], v[index]])
        grasp = image_to_world(model, data, pixel, depth_top)
        anchor = tuple(outlines[outer][:, 0].min(axis=0))
        candidates.append({
            "x_mm": center[0], "y_mm": center[1], "width_mm": width, "length_mm": length,
            "hole_mm": diameter, "height_mm": height_mm, "outline_iou": similarity, "shape_ok": shape_ok,
            "height_ok": height_ok, "grasp": grasp, "pixel": tuple(pixel), "anchor": anchor,
            "outlines": [outlines[i] for i in [outer, *holes]], "mask": top,
        })
    return sorted(candidates, key=lambda candidate: candidate["x_mm"])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--without-target", action="store_true", help="Verify that the arm leaves all decoys alone.")
    args = parser.parse_args()
    cv2.setNumThreads(1)
    output = ROOT / "outputs" / ("cad-no-target" if args.without_target else "cad")
    output.mkdir(parents=True, exist_ok=True)
    if not DXF.exists():
        write_drawing(DXF)
    reference = read_drawing(DXF)
    parts = [part for part in PARTS if not part[-1] or not args.without_target]
    model = build_scene(parts)
    data = mujoco.MjData(model)
    mujoco.mj_resetDataKeyframe(model, data, model.key("home").id)
    data.qpos[0] = data.ctrl[0] = 3.5
    mujoco.mj_forward(model, data)
    with mujoco.Renderer(model, height=SIZE, width=SIZE) as renderer:
        picture(renderer, data, "overhead")
        frame = np.array(picture(renderer, data, "overhead"))
        renderer.enable_depth_rendering()
        try:
            depth = renderer.render()
        finally:
            renderer.disable_depth_rendering()
        # Map the range near the table to grayscale for the visual export.
        table_depth = data.cam_xpos[model.camera("overhead").id, 2] - TABLE_Z
        depth_preview = np.clip((table_depth + 0.015 - depth) / 0.09, 0, 1)
        Image.fromarray(np.rint(depth_preview * 255).astype(np.uint8)).save(output / "depth.png")

        candidates = inspect_parts(model, data, frame, depth, reference)
        accepted = [c for c in candidates if c["shape_ok"] and c["height_ok"]]
        for candidate in candidates:
            candidate["accepted"] = candidate["shape_ok"] and candidate["height_ok"]
        if len(accepted) > len(DESTINATIONS):
            raise RuntimeError("More matches than placement slots.")
        masks = np.zeros(depth.shape, dtype=np.uint8)
        for candidate in candidates:
            masks |= candidate["mask"]
        Image.fromarray(masks * 255).save(output / "mask.png")
        overlay = frame.copy()
        for candidate in candidates:
            color = (80, 255, 145) if candidate["accepted"] else (255, 210, 70)
            cv2.drawContours(overlay, candidate["outlines"], -1, color, 1)
            if candidate["accepted"]:
                cv2.drawMarker(overlay, candidate["pixel"], color, markerSize=11)
        view = Image.fromarray(overlay)
        draw = ImageDraw.Draw(view)
        for candidate in candidates:
            px, py = candidate["anchor"]
            label = ("MATCH" if candidate["accepted"] else "REJECT") + f'  {candidate["height_mm"]:.0f} mm'
            draw.text((int(px) - 5, int(py) - 16), label, fill="white", stroke_width=2, stroke_fill="#172133")
        view.save(output / "selection.png")
        selected_names = []
        all_frames = []
        placements = []
        available = parts.copy()
        for candidate, destination in zip(accepted, DESTINATIONS):
            # This lookup only implements the simulator's idealized gripper.
            # The choice of candidate and the tool target come from camera data.
            nearest = min(available, key=lambda part: np.linalg.norm(
                data.body(part[0]).xpos[:2] - candidate["grasp"][:2]
            ))
            available.remove(nearest)
            name = nearest[0]
            result, frames = place_part(
                model, renderer, data, model.joint(name + "_free"),
                nearest[2] / 2000, candidate["grasp"], {"placed": False},
                capture=output, destination=destination,
            )
            selected_names.append(name)
            placements.append(result["placed"])
            all_frames.extend(frames)
            print(f"Placement {name}: {result}")
        if all_frames:
            gif_frames = [frame.resize((384, 384), Image.Resampling.LANCZOS) for frame in all_frames[::2]]
            gif_frames[0].save(output / "pick-and-place.gif", save_all=True,
                               append_images=gif_frames[1:], duration=168, loop=0)
    fields = ["x_mm", "y_mm", "width_mm", "length_mm", "hole_mm", "height_mm", "outline_iou", "shape_ok", "height_ok", "accepted"]
    with (output / "candidates.csv").open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(candidates)
    for candidate in candidates:
        print({field: candidate[field] for field in fields})
    print(f"Matches: {selected_names}; placements: {placements}")
    expected = {part[0] for part in parts if part[-1]}
    if len(candidates) != len(parts) or set(selected_names) != expected or not all(placements):
        raise SystemExit("The detected candidates or placements did not match the expected scene.")
    if any(np.linalg.norm(data.body(part[0]).xpos[:2] - part[1]) > 0.002
           for part in parts if not part[-1]):
        raise SystemExit("A rejected part moved.")


if __name__ == "__main__":
    main()
