"""One place that loads the Lumos R1 configuration: runtime JSON + commented calibration YAML.

Layout
------
``harness/config/lumos.local.json``  runtime / deployment ONLY (CAN, SDK vendor path, speeds,
                                     tolerances, lock path, ``calibration_dir``).
``harness/calibration/cameras.yaml`` camera calibration: RGB + depth intrinsics, depth scale,
                                     extrinsics ``T_base_camera`` / ``T_tool_camera``, sensor options.
``harness/calibration/robot.yaml``   robot calibration: tool/TCP offset, gripper, zero/home
                                     reference pose, kinematics reference, table height,
                                     workspace box, ``calibration_review`` gate.

``load_robot_config()`` reads the JSON, loads the calibration directory it points at, validates
the values and returns ONE flat dict with the keys ``LumosController`` / ``LumosCameras`` already
use (``cameras``, ``table_guard``, ``workspace``, ``calibration_review``, ``home_pose``, ...).
The calibration files are the single source of truth for every calibrated number; nothing in the
adapter hardcodes a camera pose, depth scale, home pose or tool offset any more.

A config with no ``calibration_dir`` and inline ``cameras``/``table_guard`` keys is still accepted
unchanged, so synthetic configs and older files keep working (used by the unit tests).

Run ``python -m rua_harness.real.lumos.config --robot-config harness/config/lumos.local.json``
(read-only, no hardware) to print the merged calibration summary, e.g. after editing the YAML.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
from pathlib import Path
from typing import Any

import yaml

#: Calibration directory used when ``calibration_dir`` is omitted from the runtime JSON.
DEFAULT_CALIBRATION_DIR = "harness/calibration"
CAMERA_NAMES = ("over_shoulder", "wrist")
CALIBRATION_FILES = ("cameras.yaml", "robot.yaml")
#: ``calibration_review.status`` values that allow motion (see session._calibration_gate).
MOTION_CALIBRATION_STATUSES = ("validated", "validated_rough")
#: Fallback TCP offset when a (legacy) config carries no ``expected_tool_xyz_m``.
DEFAULT_TOOL_XYZ_M = (0.17334, 0.0, 0.0)


class CalibrationError(ValueError):
    """A calibration/runtime config file is missing or a calibrated value is invalid."""


# ------------------------------------------------------------------------------------------------
# path helpers
# ------------------------------------------------------------------------------------------------
def repo_root() -> Path:
    """Repository root (the directory that contains ``harness/``, ``examples/``, ...)."""
    # harness/src/rua_harness/real/lumos/config.py -> parents[5] == repo root
    return Path(__file__).resolve().parents[5]


def resolve_calibration_dir(raw: Any, config_path: str | Path) -> Path:
    """Resolve ``calibration_dir``: absolute, repo-relative, else relative to the JSON file."""
    text = str(raw or DEFAULT_CALIBRATION_DIR)
    path = Path(text).expanduser()
    if path.is_absolute():
        return path.resolve()
    candidates = [repo_root() / path, Path(config_path).resolve().parent / path]
    for candidate in candidates:
        if candidate.is_dir():
            return candidate.resolve()
    return candidates[0].resolve()


# ------------------------------------------------------------------------------------------------
# small value validators (pure stdlib: config.py can run without numpy/torch)
# ------------------------------------------------------------------------------------------------
def _fail(where: str, message: str):
    raise CalibrationError(f"{where}: {message}")


def _mapping(value: Any, where: str, *, required: bool = True) -> dict:
    if value is None:
        if required:
            _fail(where, "missing mapping")
        return {}
    if not isinstance(value, dict):
        _fail(where, f"expected a mapping, got {type(value).__name__}")
    return value


def _number(value: Any, where: str, *, positive: bool = False, nonnegative: bool = False) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(float(value)):
        _fail(where, f"expected a finite number, got {value!r}")
    number = float(value)
    if positive and number <= 0.0:
        _fail(where, f"must be > 0, got {number}")
    if nonnegative and number < 0.0:
        _fail(where, f"must be >= 0, got {number}")
    return number


def _integer(value: Any, where: str, *, positive: bool = False, nonnegative: bool = False) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        _fail(where, f"expected an integer, got {value!r}")
    if positive and value <= 0:
        _fail(where, f"must be > 0, got {value}")
    if nonnegative and value < 0:
        _fail(where, f"must be >= 0, got {value}")
    return value


def _vector(value: Any, where: str, length: int) -> list[float]:
    if not isinstance(value, (list, tuple)) or len(value) != length:
        _fail(where, f"expected a list of {length} numbers, got {value!r}")
    return [_number(v, f"{where}[{i}]") for i, v in enumerate(value)]


def _matrix(value: Any, where: str, rows: int, cols: int) -> list[list[float]]:
    if not isinstance(value, (list, tuple)) or len(value) != rows:
        _fail(where, f"expected {rows} rows, got {value!r}")
    out = []
    for i, row in enumerate(value):
        if not isinstance(row, (list, tuple)) or len(row) != cols:
            _fail(f"{where}[{i}]", f"expected {cols} columns, got {row!r}")
        out.append([_number(v, f"{where}[{i}][{j}]") for j, v in enumerate(row)])
    return out


def _pose4(value: Any, where: str) -> list[list[float]]:
    """Validate a 4x4 rigid transform (orthonormal R, det=+1, last row [0,0,0,1])."""
    m = _matrix(value, where, 4, 4)
    for i in range(3):
        for j in range(3):
            dot = sum(m[i][k] * m[j][k] for k in range(3))
            want = 1.0 if i == j else 0.0
            if abs(dot - want) > 2e-3:
                _fail(where, f"rotation is not orthonormal (R[{i}] . R[{j}] = {dot:.5f}, expected {want}); "
                             "paste the 4x4 matrix exactly")
    det = (m[0][0] * (m[1][1] * m[2][2] - m[1][2] * m[2][1])
           - m[0][1] * (m[1][0] * m[2][2] - m[1][2] * m[2][0])
           + m[0][2] * (m[1][0] * m[2][1] - m[1][1] * m[2][0]))
    if abs(det - 1.0) > 2e-3:
        _fail(where, f"rotation determinant is {det:.5f}, expected +1 (a reflection is not a pose)")
    if any(abs(m[3][k] - (1.0 if k == 3 else 0.0)) > 1e-9 for k in range(4)):
        _fail(where, "last row must be [0, 0, 0, 1]")
    return m


def _camera_K(value: Any, where: str) -> list[list[float]]:
    k = _matrix(value, where, 3, 3)
    if k[0][0] <= 0 or k[1][1] <= 0:
        _fail(where, "fx and fy must be > 0")
    if abs(k[2][0]) > 1e-9 or abs(k[2][1]) > 1e-9 or abs(k[2][2] - 1.0) > 1e-9:
        _fail(where, "last row must be [0, 0, 1]")
    return k


# ------------------------------------------------------------------------------------------------
# cameras.yaml -> runtime camera dict
# ------------------------------------------------------------------------------------------------
def _load_cameras(raw: Any, path: Path) -> dict:
    doc = _mapping(raw, f"{path}:top-level")
    cams = _mapping(doc.get("cameras"), f"{path}:cameras")
    missing = [n for n in CAMERA_NAMES if n not in cams]
    extra = [n for n in cams if n not in CAMERA_NAMES]
    if missing or extra:
        _fail(f"{path}:cameras", f"expected exactly {list(CAMERA_NAMES)}; missing {missing}, unexpected {extra}")

    runtime: dict[str, dict] = {}
    for name in CAMERA_NAMES:
        where = f"{path}:cameras.{name}"
        c = _mapping(cams[name], where)
        role = str(c.get("role") or ("global" if name == "over_shoulder" else "wrist"))
        stream = _mapping(c.get("stream"), f"{where}.stream")
        capture = _vector(stream.get("capture_size"), f"{where}.stream.capture_size", 2)
        image = _vector(stream.get("image_size"), f"{where}.stream.image_size", 2)
        if any(v <= 0 or v != int(v) for v in capture + image):
            _fail(f"{where}.stream", "capture_size/image_size must be positive integers")
        capture = [int(v) for v in capture]
        image = [int(v) for v in image]
        intr = _mapping(c.get("intrinsics"), f"{where}.intrinsics")
        K = _camera_K(intr.get("K"), f"{where}.intrinsics.K")
        depth = _mapping(c.get("depth"), f"{where}.depth")
        scale = _number(depth.get("scale_m_per_unit"), f"{where}.depth.scale_m_per_unit", positive=True)
        if "unit_option_m" in depth or "correction_factor" in depth:
            unit = _number(depth.get("unit_option_m", scale), f"{where}.depth.unit_option_m", positive=True)
            factor = _number(depth.get("correction_factor", scale / unit), f"{where}.depth.correction_factor",
                             positive=True)
            if abs(unit * factor - scale) > 1e-3 * scale:
                _fail(f"{where}.depth", f"scale_m_per_unit={scale} != unit_option_m({unit}) * "
                                        f"correction_factor({factor}) = {unit * factor:.8f}; update both")
        ext = _mapping(c.get("extrinsics"), f"{where}.extrinsics")
        transform = _pose4(ext.get("matrix"), f"{where}.extrinsics.matrix")
        transform_name = str(ext.get("name") or "")
        if not transform_name:
            _fail(f"{where}.extrinsics.name", "missing transform name (T_base_camera / T_flange_camera)")
        options = _mapping(c.get("options", {}), f"{where}.options", required=False)
        for opt, val in options.items():
            if isinstance(val, bool) or not isinstance(val, (int, float, str)):
                _fail(f"{where}.options.{opt}", f"value must be a number, bool or string, got {val!r}")
        runtime[name] = {
            # -- keys read by LumosCameras / RealSenseSource --
            "type": str(c.get("type") or ""),
            "role": role,
            "serial": str(c.get("serial") or ""),
            "capture_size": capture,
            "fps": _integer(stream.get("fps", 30), f"{where}.stream.fps", positive=True),
            "image_size": image,
            "K": K,
            "use_live_K": bool(intr.get("use_live_K", True)),
            "transform_name": transform_name,
            "transform": transform,
            "rotate_180": bool(c.get("rotate_180", False)),
            "warmup_frames": _integer(c.get("warmup_frames", 8), f"{where}.warmup_frames", nonnegative=True),
            "options": options,
            "depth_scale": scale,
            # -- informational (kept for --check/logging/future rectification) --
            "depth_scale_note": str(depth.get("note", "")),
            "distortion_model": str(intr.get("distortion_model", "none")),
            "distortion_coeffs": [float(v) for v in (intr.get("distortion_coeffs") or [])],
            "transform_note": str(ext.get("note", "")),
            "calibration": c.get("calibration") or {},
        }
        if name == "over_shoulder" and transform_name != "T_base_camera":
            _fail(f"{where}.extrinsics.name", "the global camera must use T_base_camera")
        if name == "wrist" and transform_name != "T_flange_camera":
            _fail(f"{where}.extrinsics.name", "the wrist camera must use T_flange_camera")

    wrist_depth_source = doc.get("wrist_depth_source")
    if wrist_depth_source is not None and wrist_depth_source not in ("self", "external", "none"):
        _fail(f"{path}:wrist_depth_source", f"must be self/external/none, got {wrist_depth_source!r}")
    return {
        "cameras": runtime,
        "wrist_depth_source": wrist_depth_source,
        "meta": {
            "version": doc.get("version"),
            "updated": doc.get("updated"),
            "wrist_depth_source": wrist_depth_source,
            "cameras": {name: dict(runtime[name].get("calibration") or {}) for name in CAMERA_NAMES},
        },
    }


# ------------------------------------------------------------------------------------------------
# robot.yaml -> runtime robot/cell dict
# ------------------------------------------------------------------------------------------------
def _load_robot(raw: Any, path: Path, runtime_cfg: dict) -> dict:
    doc = _mapping(raw, f"{path}:top-level")
    tool = _mapping(doc.get("tool"), f"{path}:tool")
    tool_xyz = _vector(tool.get("xyz_m"), f"{path}:tool.xyz_m", 3)
    if "rpy_rad" in tool:
        _vector(tool["rpy_rad"], f"{path}:tool.rpy_rad", 3)

    gripper = _mapping(doc.get("gripper"), f"{path}:gripper")
    stroke = _number(gripper.get("stroke_m"), f"{path}:gripper.stroke_m", positive=True)

    home = _mapping(doc.get("home"), f"{path}:home")
    home_tcp = _pose4(home.get("tcp"), f"{path}:home.tcp")
    tol_m = _number(home.get("tolerance_m", 0.003), f"{path}:home.tolerance_m", positive=True)
    tol_deg = _number(home.get("tolerance_deg", 1.5), f"{path}:home.tolerance_deg", positive=True)
    home_joints = None
    if "joints_rad" in home:
        home_joints = _vector(home["joints_rad"], f"{path}:home.joints_rad", 6)

    zero = _mapping(doc.get("zero", {}), f"{path}:zero", required=False)
    if "joints_rad" in zero:
        _vector(zero["joints_rad"], f"{path}:zero.joints_rad", 6)

    kin = _mapping(doc.get("kinematics", {}), f"{path}:kinematics", required=False)
    if "motor_signs" in kin:
        _vector(kin["motor_signs"], f"{path}:kinematics.motor_signs", 6)
    if "joint_limits_rad" in kin:
        limits = kin["joint_limits_rad"]
        if not isinstance(limits, list) or len(limits) != 6:
            _fail(f"{path}:kinematics.joint_limits_rad", "expected 6 [lower, upper] pairs")
        for i, pair in enumerate(limits):
            lo, hi = _vector(pair, f"{path}:kinematics.joint_limits_rad[{i}]", 2)
            if lo >= hi:
                _fail(f"{path}:kinematics.joint_limits_rad[{i}]", f"lower {lo} must be < upper {hi}")

    cell = _mapping(doc.get("cell"), f"{path}:cell")
    table = _mapping(cell.get("table"), f"{path}:cell.table")
    table_z = _number(table.get("z_m"), f"{path}:cell.table.z_m")
    guard_raw = dict(_mapping(cell.get("table_guard"), f"{path}:cell.table_guard"))
    guard_raw["table_z_m"] = table_z
    if "geometry_note" not in guard_raw and "note" in guard_raw:
        guard_raw["geometry_note"] = guard_raw.pop("note")
    guard = {
        "enabled": bool(guard_raw.get("enabled", True)),
        "table_z_m": table_z,
        "clearance_m": _number(guard_raw.get("clearance_m", 0.0), f"{path}:cell.table_guard.clearance_m",
                               nonnegative=True),
        "tool_radius_m": _number(guard_raw.get("tool_radius_m", 0.0), f"{path}:cell.table_guard.tool_radius_m",
                                 nonnegative=True),
        "scope": str(guard_raw.get("scope", "tcp_point_only")),
        "geometry_verified": bool(guard_raw.get("geometry_verified", False)),
        "geometry_note": str(guard_raw.get("geometry_note", "")),
    }
    ws_raw = _mapping(cell.get("workspace"), f"{path}:cell.workspace")
    workspace = {"enabled": bool(ws_raw.get("enabled", True))}
    for axis in ("x", "y", "z"):
        lo = _number(ws_raw.get(f"{axis}_min"), f"{path}:cell.workspace.{axis}_min")
        hi = _number(ws_raw.get(f"{axis}_max"), f"{path}:cell.workspace.{axis}_max")
        if lo >= hi:
            _fail(f"{path}:cell.workspace", f"{axis}_min ({lo}) must be < {axis}_max ({hi})")
        workspace[f"{axis}_min"] = lo
        workspace[f"{axis}_max"] = hi
    if workspace["enabled"] and workspace["z_min"] < table_z:
        _fail(f"{path}:cell.workspace.z_min", f"{workspace['z_min']} is below the table z {table_z}")

    review = _mapping(doc.get("calibration_review"), f"{path}:calibration_review")
    status = str(review.get("status") or "").strip()
    if not status:
        _fail(f"{path}:calibration_review.status", "missing status (validated_rough / validated / pending_revalidation)")

    out = {
        "expected_tool_xyz_m": tool_xyz,
        "gripper_stroke_m": stroke,
        "home_pose": home_tcp,
        "home_joints_rad": home_joints,
        "home_tolerance_m": tol_m,
        "home_tolerance_deg": tol_deg,
        "table_guard": guard,
        "workspace": workspace,
        "calibration_review": {"status": status, "reason": str(review.get("reason", ""))},
    }
    # SDK kinematics path: vendor tree (runtime config) + robot.yaml relative path.
    vendor = str(runtime_cfg.get("sdk_vendor") or "").strip()
    rel = kin.get("sdk_kinematics_yaml")
    if vendor and rel:
        candidate = Path(vendor).expanduser() / str(rel)
        out["kinematics_yaml"] = str(candidate)
    meta = {
        "version": doc.get("version"),
        "updated": doc.get("updated"),
        "home_recorded_at": home.get("recorded_at"),
        "home_source": home.get("source"),
        "tool_xyz_m": tool_xyz,
        "zero_joints_rad": zero.get("joints_rad"),
        "gripper_stroke_m": stroke,
        "table_z_m": table_z,
    }
    return {"values": out, "meta": meta}


# ------------------------------------------------------------------------------------------------
# public loader
# ------------------------------------------------------------------------------------------------
def load_robot_config(path: str | Path) -> dict:
    """Read the runtime JSON and merge the calibration directory it references.

    * runtime JSON: CAN/vendor/lock/speeds/tolerances + ``calibration_dir``.
    * calibration dir: ``cameras.yaml`` and ``robot.yaml`` (comments allowed; YAML).
    * A legacy/inline config (no ``calibration_dir`` but with ``cameras``) is returned as-is.
    """
    config_path = Path(path).expanduser()
    try:
        raw = json.loads(config_path.read_text(encoding="utf-8"))
    except FileNotFoundError:
        raise CalibrationError(f"robot config not found: {config_path}") from None
    except json.JSONDecodeError as exc:
        raise CalibrationError(f"{config_path}: invalid JSON: {exc}") from None
    if not isinstance(raw, dict):
        raise CalibrationError(f"{config_path}: expected a JSON object")

    if "calibration_dir" not in raw and "cameras" in raw:
        return raw  # legacy / synthetic inline config (unit tests, old files) - unchanged

    cal_dir = resolve_calibration_dir(raw.get("calibration_dir"), config_path)
    if not cal_dir.is_dir():
        raise CalibrationError(
            f"calibration directory not found: {cal_dir} (set calibration_dir in {config_path} or create the "
            f"directory with {', '.join(CALIBRATION_FILES)})")
    cams_path = cal_dir / "cameras.yaml"
    robot_path = cal_dir / "robot.yaml"
    for p in (cams_path, robot_path):
        if not p.is_file():
            raise CalibrationError(f"missing calibration file: {p}")
    try:
        cams_doc = yaml.safe_load(cams_path.read_text(encoding="utf-8"))
    except yaml.YAMLError as exc:
        raise CalibrationError(f"{cams_path}: invalid YAML: {exc}") from None
    try:
        robot_doc = yaml.safe_load(robot_path.read_text(encoding="utf-8"))
    except yaml.YAMLError as exc:
        raise CalibrationError(f"{robot_path}: invalid YAML: {exc}") from None

    cams = _load_cameras(cams_doc, cams_path)
    robot = _load_robot(robot_doc, robot_path, raw)

    merged = dict(raw)
    merged["cameras"] = cams["cameras"]
    if cams["wrist_depth_source"] is not None:
        merged["wrist_depth_source"] = cams["wrist_depth_source"]
    merged.update(robot["values"])
    merged["calibration_dir"] = str(cal_dir)
    merged["calibration_meta"] = {
        "dir": str(cal_dir),
        "files": list(CALIBRATION_FILES),
        "cameras": cams["meta"],
        "robot": robot["meta"],
    }
    return merged


# ------------------------------------------------------------------------------------------------
# read-only summary / CLI (no hardware access)
# ------------------------------------------------------------------------------------------------
def calibration_summary(cfg: dict) -> dict:
    """Compact summary of the merged config for logs / --check / the CLI."""
    meta = cfg.get("calibration_meta") or {}
    cams = {}
    for name, cam in (cfg.get("cameras") or {}).items():
        cams[name] = {
            "type": cam.get("type"),
            "serial": cam.get("serial"),
            "capture_size": cam.get("capture_size"),
            "image_size": cam.get("image_size"),
            "K": cam.get("K"),
            "transform_name": cam.get("transform_name"),
            "transform_origin_m": [row[3] for row in (cam.get("transform") or [])[:3]],
            "depth_scale": cam.get("depth_scale"),
            "options": cam.get("options"),
            "warmup_frames": cam.get("warmup_frames"),
        }
    return {
        "dir": meta.get("dir", cfg.get("calibration_dir")),
        "cameras": meta.get("cameras", {}),
        "robot": meta.get("robot", {}),
        "wrist_depth_source": cfg.get("wrist_depth_source"),
        "tool_xyz_m": cfg.get("expected_tool_xyz_m"),
        "home_tcp_xyz_m": [row[3] for row in (cfg.get("home_pose") or [])[:3]],
        "home_tolerance_m": cfg.get("home_tolerance_m"),
        "table_z_m": (cfg.get("table_guard") or {}).get("table_z_m"),
        "minimum_tcp_z_m": ((cfg.get("table_guard") or {}).get("table_z_m", 0.0)
                            + (cfg.get("table_guard") or {}).get("clearance_m", 0.0)
                            + (cfg.get("table_guard") or {}).get("tool_radius_m", 0.0)),
        "workspace": cfg.get("workspace"),
        "calibration_review": cfg.get("calibration_review"),
        "camera_details": cams,
    }


def _main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description="Load the Lumos runtime config + harness/calibration/*.yaml and print the merged "
                    "calibration summary (read-only, no hardware).")
    ap.add_argument("--robot-config", default=str(repo_root() / "harness" / "config" / "lumos.local.json"),
                    help="runtime JSON config (default: harness/config/lumos.local.json)")
    ap.add_argument("--json", action="store_true", help="print the whole summary as JSON")
    args = ap.parse_args(argv)
    try:
        cfg = load_robot_config(args.robot_config)
    except CalibrationError as exc:
        print(f"[calibration] ERROR: {exc}", file=sys.stderr)
        return 2
    summary = calibration_summary(cfg)
    if args.json:
        print(json.dumps(summary, ensure_ascii=False, indent=2))
        return 0
    print(f"calibration dir : {summary['dir']}")
    print(f"cameras         : v{summary['cameras'].get('version')} ({summary['cameras'].get('updated')})")
    for name, cam in summary["camera_details"].items():
        print(f"  {name:13s}: {cam['type']} serial={cam['serial']} {cam['capture_size']}->{cam['image_size']} "
              f"K(fx,fy)=({cam['K'][0][0]:.3f},{cam['K'][1][1]:.3f}) depth_scale={cam['depth_scale']}")
        print(f"  {'':13s}  {cam['transform_name']} origin={cam['transform_origin_m']} "
              f"options={cam['options']} warmup={cam['warmup_frames']}")
    print(f"robot           : v{summary['robot'].get('version')} ({summary['robot'].get('updated')})")
    print(f"  tool.xyz_m    : {summary['tool_xyz_m']}  (checked against SDK robot_kinematics.yaml)")
    print(f"  home tcp      : {summary['home_tcp_xyz_m']} m  tol={summary['home_tolerance_m']} m "
          f"(recorded {summary['robot'].get('home_recorded_at')})")
    print(f"  table_z       : {summary['table_z_m']} m  -> minimum TCP z {summary['minimum_tcp_z_m']:.4f} m")
    ws = summary["workspace"] or {}
    print(f"  workspace     : x[{ws.get('x_min')},{ws.get('x_max')}] y[{ws.get('y_min')},{ws.get('y_max')}] "
          f"z[{ws.get('z_min')},{ws.get('z_max')}]")
    print(f"  review        : {summary['calibration_review'].get('status')}")
    print("OK (read-only; no hardware was touched)")
    return 0


if __name__ == "__main__":  # pragma: no cover - manual helper
    raise SystemExit(_main())
