"""Camera sources and RGB-D observations for the Lumos R1 rig.

* **over_shoulder** — fixed global Intel RealSense D435i (RGB + depth aligned to
  colour, colour intrinsics from the device, 640x480 -> 640x360).
* **wrist** — gripper-mounted Intel RealSense D405 (RGB + depth aligned to
  colour, 1280x720@30 -> 640x360).  With a RealSense wrist source its own
  aligned depth/colour/intrinsics are used (``wrist_depth_source: "self"``,
  the default for a RealSense/D405 wrist type), so the wrist view is a true
  RGB-D observation and can be back-projected (``to_world``/``measure`` on the
  wrist).

Legacy wrist modes are kept for compatibility:

* ``wrist_depth_source: "external"`` — the wrist source is RGB-only (typically a
  USB camera) and its ``DepthView`` carries the *global* camera's depth array.
  That depth is the global camera's picture, not aligned to wrist pixels or the
  wrist pose; wrist 3-D is refused by ``LumosHost``.
* ``wrist_depth_source: "none"`` — the wrist depth picture is filled with NaN.

Depth units
-----------
RealSense z16 depth is converted to metres with the source's effective
``depth_scale``.  For a RealSense source, an explicit per-camera config
``depth_scale`` wins; otherwise the depth sensor's ``depth_units`` option /
``get_depth_scale()`` are read (fallback 0.001 m).  The effective scale and
raw z16 statistics are recorded in the camera metadata/events.

Frames and units
----------------
* ``T_base_camera`` (global, config) and ``T_flange_camera`` (wrist, config) are
  **camera optical (OpenCV: x right, y down, z forward) -> base / tool** rigid
  transforms in metres.  The wrist camera is composed with live FK:
  ``base_T_camera_cv = base_T_tool @ T_flange_camera``, where ``base_T_tool`` is
  the SDK's reported pose (``tool.xyz`` includes the TCP offset, so the config
  value is relative to the *tool/TCP* frame; see ``controller.py``).
* Pixels: ``(x, y) = (column, row)`` from the top-left corner; resizing scales
  ``K`` with half-pixel centres exactly as the Franka adapter does.
* Every capture checks that the arm did not move between the pose read before
  and after the frame (``stationary_tolerance_m`` / ``_deg``); this is a
  stationary-pairing check, not hardware synchronisation.

Nothing is recorded to disk during normal runs; metadata is emitted as
``lumos_camera`` events and kept in ``LumosCameras.meta``.
"""
from __future__ import annotations

import math
import time

import numpy as np

from ...benches.pose import turn_deg
from ...errors import Refused
from ...vision.cameras import Camera
from ...vision.rgbd import DepthView
from .controller import rigid

GLOBAL = "over_shoulder"
WRIST = "wrist"
REALSENSE_KINDS = ("realsense", "d405", "d435i", "d435")
USB_KINDS = ("usb", "uvc", "opencv", "cv2")
DEFAULT_DEPTH_SCALE = 0.001
DEFAULT_ALIASES = {
    "over_shoulder": GLOBAL,
    "head": GLOBAL,
    "global": GLOBAL,
    "external": GLOBAL,
    "front": GLOBAL,
    "agentview": GLOBAL,
    "third_person": GLOBAL,
    "wrist": WRIST,
    "hand": WRIST,
}


def _k_matrix(value, name: str) -> np.ndarray:
    try:
        k = np.asarray(value, dtype=float)
    except (TypeError, ValueError):
        raise ValueError(f"{name} must be a 3x3 intrinsic matrix") from None
    if k.shape != (3, 3) or not np.isfinite(k).all() or k[0, 0] <= 0 or k[1, 1] <= 0:
        raise ValueError(f"{name} must be a finite 3x3 intrinsic matrix with positive fx and fy")
    return k.copy()


def _size(value, name: str) -> tuple[int, int]:
    try:
        w, h = (int(v) for v in value)
    except (TypeError, ValueError):
        raise ValueError(f"{name} must be [width, height]") from None
    if w < 8 or h < 8:
        raise ValueError(f"{name} must be at least 8x8 pixels, not {w}x{h}")
    return w, h


def _scale_k(k: np.ndarray, src: tuple[int, int], dst: tuple[int, int]) -> np.ndarray:
    """Scale intrinsics when an image is resized (half-pixel centres, like the Franka adapter)."""
    src_w, src_h = src
    dst_w, dst_h = dst
    sx, sy = dst_w / src_w, dst_h / src_h
    out = np.asarray(k, dtype=float).copy()
    out[0, 0] *= sx
    out[1, 1] *= sy
    out[0, 2] = (out[0, 2] + 0.5) * sx - 0.5
    out[1, 2] = (out[1, 2] + 0.5) * sy - 0.5
    return out


def _resize_rgb(rgb: np.ndarray, dst: tuple[int, int]) -> np.ndarray:
    from PIL import Image

    rgb = np.asarray(rgb)
    if rgb.dtype != np.uint8:
        rgb = np.clip(rgb, 0, 255).astype(np.uint8)
    dst_w, dst_h = dst
    if rgb.shape[1] == dst_w and rgb.shape[0] == dst_h:
        return np.ascontiguousarray(rgb)
    out = Image.fromarray(rgb, "RGB").resize((dst_w, dst_h), Image.Resampling.BILINEAR)
    return np.ascontiguousarray(np.asarray(out, dtype=np.uint8))


def _resize_depth(depth: np.ndarray, dst: tuple[int, int]) -> np.ndarray:
    from PIL import Image

    d = np.asarray(depth, dtype=np.float32)
    dst_w, dst_h = dst
    if d.shape[1] != dst_w or d.shape[0] != dst_h:
        out = Image.fromarray(d).resize((dst_w, dst_h), Image.Resampling.NEAREST)
        d = np.asarray(out, dtype=np.float32).copy()
    else:
        d = d.copy()
    d[~np.isfinite(d) | (d <= 0)] = np.nan
    return np.ascontiguousarray(d, dtype=np.float32)


def _flip_k(k: np.ndarray, width: int, height: int) -> np.ndarray:
    out = np.asarray(k, dtype=float).copy()
    out[0, 2] = (width - 1) - out[0, 2]
    out[1, 2] = (height - 1) - out[1, 2]
    return out


def _roll_pose_180(pose_cv: np.ndarray) -> np.ndarray:
    """Rotate a CV camera pose 180 degrees about its optical axis."""
    out = np.asarray(pose_cv, dtype=float).copy()
    out[:3, :2] *= -1.0
    return out


def _positive_number(value, name: str) -> float:
    try:
        out = float(value)
    except (TypeError, ValueError):
        raise ValueError(f"{name} must be a positive number") from None
    if not math.isfinite(out) or out <= 0:
        raise ValueError(f"{name} must be a positive number")
    return out


def _option_number(rs, key: str, value) -> float:
    """Convert a config option value to the float ``sensor.set_option`` takes."""
    if key == "visual_preset" and isinstance(value, str):
        word = value.strip().lower().replace(" ", "_").replace("-", "_")
        if not word.isdigit():
            for holder in ("rs400_visual_preset", "visual_preset"):
                enum = getattr(rs, holder, None)
                if enum is not None and hasattr(enum, word):
                    return float(getattr(enum, word))
            raise ValueError(f"unknown visual preset {value!r}")
    if isinstance(value, bool):
        return 1.0 if value else 0.0
    if isinstance(value, str):
        word = value.strip().lower()
        if word in ("true", "on", "yes", "enable", "enabled"):
            return 1.0
        if word in ("false", "off", "no", "disable", "disabled"):
            return 0.0
    return float(value)


def _sensor_map(rs, device) -> dict:
    """The device's colour/depth sensors keyed by role."""
    sensors: dict = {}
    for role, getter in (("color", "first_color_sensor"), ("depth", "first_depth_sensor")):
        try:
            fn = getattr(device, getter, None)
            sensor = fn() if callable(fn) else None
            if sensor is not None:
                sensors[role] = sensor
        except Exception:  # noqa: BLE001 - a model without that sensor role
            continue
    if not sensors:
        try:
            for sensor in device.query_sensors():
                try:
                    name = str(sensor.get_info(rs.camera_info.name)).lower()
                except Exception:  # noqa: BLE001
                    name = ""
                if "depth" in name:
                    sensors.setdefault("depth", sensor)
                elif "color" in name or "rgb" in name:
                    sensors.setdefault("color", sensor)
        except Exception:  # noqa: BLE001
            pass
    return sensors


def _apply_realsense_options(rs, device, options, *, camera: str = "camera") -> dict:
    """Apply ``{option_name: value}`` to the colour/depth sensors.

    Unknown option names and values a sensor does not support are recorded
    instead of raising, so a tuning entry for another camera model is ignored.
    """
    report = {"applied": [], "failed": [], "unsupported": []}
    if not options:
        return report
    if not isinstance(options, dict):
        raise ValueError(f"{camera}.options must be a mapping of RealSense option name -> value")
    sensors = _sensor_map(rs, device)
    for key, value in options.items():
        key = str(key).strip()
        option = getattr(getattr(rs, "option", None), key, None)
        if option is None:
            report["failed"].append({"option": key, "value": value, "why": "unknown option name"})
            continue
        try:
            number = _option_number(rs, key, value)
        except Exception as exc:  # noqa: BLE001 - bad value is logged, not fatal
            report["failed"].append({"option": key, "value": value, "why": f"bad value: {exc}"})
            continue
        attempted = False
        for role, sensor in sensors.items():
            try:
                supports = getattr(sensor, "supports", None)
                if callable(supports) and not bool(supports(option)):
                    continue
            except Exception:  # noqa: BLE001 - fall through to set_option
                pass
            attempted = True
            try:
                sensor.set_option(option, number)
                effective = None
                try:
                    effective = float(sensor.get_option(option))
                except Exception:  # noqa: BLE001 - value applied, readback optional
                    pass
                report["applied"].append({"option": key, "requested": value, "value": number,
                                          "effective": effective, "sensor": role})
            except Exception as exc:  # noqa: BLE001
                report["failed"].append({"option": key, "value": value, "sensor": role,
                                         "why": f"{type(exc).__name__}: {exc}"})
        if not attempted:
            report["unsupported"].append({"option": key, "value": value,
                                          "why": "not supported by this camera"})
    return report


# -- sources ---------------------------------------------------------------------------------------
class RealSenseSource:
    """Intel RealSense RGB-D camera (D435i global or D405 wrist) via ``pyrealsense2``.

    Streams colour bgr8 + depth z16 aligned to colour at ``capture_size``/``fps``.
    The effective ``depth_scale`` (metres per z16 unit) is an explicit config
    ``depth_scale`` if given, else the depth sensor's ``depth_units`` option /
    ``get_depth_scale()``, else 0.001 m.  Per-camera ``options`` (e.g.
    ``white_balance``, ``exposure``, ``enable_auto_exposure``, ``gain``,
    ``visual_preset``, ``laser_power``, ``emitter_enabled``,
    ``auto_exposure_priority``, ``depth_units``) are applied to the colour/depth
    sensors; unknown or unsupported options are logged and ignored.
    """

    def __init__(self, config, *, name=None, log=lambda event: None):
        self.config = dict(config or {})
        self.name = str(name or self.config.get("role") or self.config.get("name") or "camera")
        self.log = log
        try:
            import pyrealsense2 as rs  # type: ignore
        except Exception as exc:  # noqa: BLE001
            raise RuntimeError(
                "pyrealsense2 is not available; install the Intel RealSense SDK Python bindings in the harness "
                f"venv or set cameras.{self.name}.type to a supported source (original error: {exc})") from exc
        self.rs = rs
        self.capture_size = _size(self.config.get("capture_size", [640, 480]), f"{self.name}.capture_size")
        self.fps = int(self.config.get("fps", 30))
        self.timeout_ms = int(self.config.get("timeout_ms", 5000))
        serial = self.config.get("serial")
        self.requested_serial = None if serial in (None, "", 0, "0") else str(serial)
        width, height = self.capture_size
        pipeline = rs.pipeline()
        cfg = rs.config()
        if self.requested_serial:
            cfg.enable_device(self.requested_serial)
        cfg.enable_stream(rs.stream.color, width, height, rs.format.bgr8, self.fps)
        cfg.enable_stream(rs.stream.depth, width, height, rs.format.z16, self.fps)
        try:
            self.profile = pipeline.start(cfg)
        except Exception as exc:  # noqa: BLE001
            raise RuntimeError(
                f"RealSense {self.name} pipeline failed to start (serial={self.requested_serial or 'first device'}, "
                f"{width}x{height}@{self.fps}): {type(exc).__name__}: {exc}. Check the USB connection and udev "
                "permissions (the lumos user needs access to /dev/video* and the USB device).") from exc
        self.pipeline = pipeline
        self.options_report = {"applied": [], "failed": [], "unsupported": []}
        try:
            self.align = rs.align(rs.stream.color)
            device = self.profile.get_device()
            try:
                serial_actual = device.get_info(rs.camera_info.serial_number)
            except Exception:  # noqa: BLE001
                serial_actual = self.requested_serial or ""
            self.serial = str(serial_actual or "")
            color = self.profile.get_stream(rs.stream.color).as_video_stream_profile()
            intr = color.get_intrinsics()
            # pyrealsense2 names the principal point ppx/ppy (older builds: cx/cy)
            ppx = getattr(intr, "ppx", getattr(intr, "cx", None))
            ppy = getattr(intr, "ppy", getattr(intr, "cy", None))
            if ppx is None or ppy is None:
                raise RuntimeError("RealSense intrinsics expose neither ppx/ppy nor cx/cy")
            self.K = np.array([[float(intr.fx), 0.0, float(ppx)],
                               [0.0, float(intr.fy), float(ppy)],
                               [0.0, 0.0, 1.0]], dtype=float)
            self.raw_width, self.raw_height = int(intr.width), int(intr.height)

            # -- sensor options and depth scale -------------------------------------------------
            options = self.config.get("options")
            if options is not None and not isinstance(options, dict):
                raise ValueError(f"{self.name}.options must be a mapping of RealSense option name -> value")
            combined = dict(options or {})
            if self.config.get("depth_units") is not None:
                combined.setdefault("depth_units", self.config.get("depth_units"))
            if combined:
                self.options_report = _apply_realsense_options(rs, device, combined, camera=self.name)
                self.log({"kind": "lumos_realsense_options", "camera": self.name, "serial": self.serial,
                          **self.options_report})
            # Let auto-exposure/white-balance/emitter changes take effect before the first capture.
            # D405 RGB controls need a few frames after a manual change; the D435i stereo emitter needs
            # several frames to start producing depth on low-texture surfaces.  Config: warmup_frames.
            warmup = int(self.config.get("warmup_frames", 8))
            try:
                for _ in range(max(0, warmup)):
                    self.pipeline.wait_for_frames(timeout_ms=self.timeout_ms)
            except Exception as exc:  # noqa: BLE001 - warmup is best effort; the first capture will report
                self.log({"kind": "lumos_realsense_warmup_warning", "camera": self.name,
                          "error": f"{type(exc).__name__}: {exc}"})
            self.sensors = _sensor_map(rs, device)
            depth_sensor = self.sensors.get("depth")
            device_scale = None
            depth_units_option = None
            if depth_sensor is not None:
                try:
                    device_scale = float(depth_sensor.get_depth_scale())
                except Exception:  # noqa: BLE001
                    device_scale = None
                try:
                    unit_option = getattr(getattr(rs, "option", None), "depth_units", None)
                    if unit_option is not None:
                        depth_units_option = float(depth_sensor.get_option(unit_option))
                except Exception:  # noqa: BLE001
                    depth_units_option = None
            override = self.config.get("depth_scale")
            self.depth_scale_override = (
                None if override is None else _positive_number(override, f"{self.name}.depth_scale"))
            if self.depth_scale_override is not None:
                self.depth_scale = self.depth_scale_override
                self.depth_scale_source = "config"
            elif (depth_units_option is not None and math.isfinite(depth_units_option)
                  and depth_units_option > 0):
                self.depth_scale = depth_units_option
                self.depth_scale_source = "device_depth_units_option"
            elif device_scale is not None and math.isfinite(device_scale) and device_scale > 0:
                self.depth_scale = device_scale
                self.depth_scale_source = "device_get_depth_scale"
            else:
                self.depth_scale = DEFAULT_DEPTH_SCALE
                self.depth_scale_source = "default"
        except Exception:
            self.close()
            raise
        self.log({"kind": "lumos_realsense_started", "camera": self.name, "serial": self.serial,
                  "requested_serial": self.requested_serial, "K": self.K.tolist(),
                  "raw_size": [self.raw_width, self.raw_height], "fps": self.fps,
                  "depth_scale": self.depth_scale, "depth_scale_source": self.depth_scale_source,
                  "depth_scale_override": self.depth_scale_override,
                  "device_depth_scale_reported": device_scale,
                  "device_depth_units_option": depth_units_option,
                  "options": self.options_report})

    def capture(self) -> dict:
        frames = self.pipeline.wait_for_frames(timeout_ms=self.timeout_ms)
        frames = self.align.process(frames)
        color = frames.get_color_frame()
        depth = frames.get_depth_frame()
        if not color or not depth:
            raise RuntimeError("RealSense returned no aligned colour/depth frames")
        bgr = np.asanyarray(color.get_data())
        d = np.asanyarray(depth.get_data())
        h, w = int(color.get_height()), int(color.get_width())
        if bgr.ndim == 1:
            bgr = bgr.reshape(h, w, 3)
        if d.ndim == 1:
            d = d.reshape(h, w)
        if bgr.shape[:2] != (h, w) or d.shape != (h, w):
            raise RuntimeError(f"RealSense frame shapes disagree: colour {bgr.shape}, depth {d.shape}, {w}x{h}")
        rgb = np.ascontiguousarray(bgr[..., ::-1])
        valid_raw = d[d > 0]
        raw_stats = None
        if valid_raw.size:
            raw_stats = {"count": int(valid_raw.size), "min": int(valid_raw.min()),
                         "median": round(float(np.median(valid_raw)), 2), "max": int(valid_raw.max())}
        depth_m = d.astype(np.float32) * float(self.depth_scale)
        depth_m[d == 0] = np.nan
        return {"rgb": rgb, "depth": np.ascontiguousarray(depth_m, dtype=np.float32),
                "K": self.K.copy(), "serial": self.serial,
                "timestamp_ns": int(time.time_ns()), "raw_size": [w, h],
                "depth_scale": float(self.depth_scale), "depth_scale_source": self.depth_scale_source,
                "depth_raw_stats": raw_stats}

    def close(self) -> None:
        pipeline = getattr(self, "pipeline", None)
        self.pipeline = None
        if pipeline is not None:
            try:
                pipeline.stop()
            except Exception:  # noqa: BLE001 - best effort on shutdown
                pass


class UsbCameraSource:
    """USB (UVC) colour camera — the wrist camera — via ``cv2.VideoCapture``."""

    def __init__(self, config, *, log=lambda event: None):
        self.config = dict(config or {})
        self.log = log
        try:
            import cv2  # type: ignore
        except Exception as exc:  # noqa: BLE001
            raise RuntimeError(f"OpenCV (cv2) is not available for the wrist camera: {exc}") from exc
        self.cv2 = cv2
        device = self.config.get("device", 0)
        if isinstance(device, str) and device.strip().isdigit():
            device = int(device.strip())
        self.device = device
        self.capture_size = _size(self.config.get("capture_size", [640, 480]), "wrist.capture_size")
        self.fps = int(self.config.get("fps", 30))
        width, height = self.capture_size
        fourcc = self.config.get("fourcc", "MJPG")

        def _open_capture():
            # Prefer the V4L2 backend on Linux; fall back to the default backend.
            if hasattr(cv2, "CAP_V4L2"):
                cap = cv2.VideoCapture(device, cv2.CAP_V4L2)
                if cap.isOpened():
                    return cap
                cap.release()
            return cv2.VideoCapture(device)

        def _assert_format(cap):
            # UVC cameras need FOURCC MJPG + the size set explicitly, FOURCC first.
            if fourcc:
                cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*str(fourcc)[:4]))
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
            cap.set(cv2.CAP_PROP_FPS, self.fps)
            cap.set(cv2.CAP_PROP_BUFFERSIZE, 1)

        self.cap = _open_capture()
        if not self.cap.isOpened():
            raise RuntimeError(
                f"USB wrist camera at {device!r} did not open. Check /dev/video* (device index or path), that the "
                "device is not held by another process, and that the user is in the video group.")
        try:
            warmup = int(self.config.get("warmup_frames", 8))
            _assert_format(self.cap)
            frame = None
            for _ in range(max(1, warmup)):
                ok, frame = self.cap.read()
            if (not ok or frame is None) or (frame.shape[1], frame.shape[0]) != (width, height):
                # some UVC drivers reset the format on the first open; re-assert and retry once
                _assert_format(self.cap)
                for _ in range(max(1, warmup)):
                    ok, frame = self.cap.read()
            if not ok or frame is None:
                raise RuntimeError(f"USB wrist camera at {device!r} opened but returned no frame")
            self.raw_width, self.raw_height = int(frame.shape[1]), int(frame.shape[0])
        except Exception:
            self.close()
            raise
        self.log({"kind": "lumos_usb_camera_started", "device": str(device),
                  "requested_size": [width, height], "raw_size": [self.raw_width, self.raw_height],
                  "fourcc": fourcc, "fps": self.fps,
                  **({"note": "raw size differs from capture_size; frames are resized to image_size"}
                     if (self.raw_width, self.raw_height) != (width, height) else {})})

    def capture(self) -> dict:
        frame = None
        ok = False
        for _ in range(3):
            ok, frame = self.cap.read()
            if ok and frame is not None:
                break
        if not ok or frame is None:
            raise RuntimeError(f"USB wrist camera at {self.device!r} failed to return a frame")
        rgb = np.ascontiguousarray(frame[..., ::-1])
        return {"rgb": rgb, "timestamp_ns": int(time.time_ns()),
                "raw_size": [int(rgb.shape[1]), int(rgb.shape[0])], "device": str(self.device)}

    def close(self) -> None:
        cap = getattr(self, "cap", None)
        self.cap = None
        if cap is not None:
            try:
                cap.release()
            except Exception:  # noqa: BLE001 - best effort on shutdown
                pass


def _parse_cameras(config: dict) -> dict:
    """Normalise the camera config (dict keyed by name, or list with roles) to a dict."""
    raw = config.get("cameras")
    if isinstance(raw, dict):
        models = {str(k): dict(v or {}) for k, v in raw.items()}
    elif isinstance(raw, list):
        models = {}
        for entry in raw:
            entry = dict(entry or {})
            name = entry.pop("name", None)
            role = str(entry.get("role", "")).strip().lower()
            if name is None:
                name = {"external": GLOBAL, "global": GLOBAL, "over_shoulder": GLOBAL,
                        "wrist": WRIST, "hand": WRIST}.get(role)
            if name not in (GLOBAL, WRIST):
                raise ValueError(f"camera entry needs a name or role 'external'/'wrist', not {entry!r}")
            models[name] = entry
    else:
        raise ValueError("config.cameras must be a mapping {name: {...}} or a list of camera entries")
    missing = [n for n in (GLOBAL, WRIST) if n not in models]
    if missing:
        raise ValueError(f"config.cameras is missing {', '.join(missing)} (need exactly {GLOBAL} and {WRIST})")
    extra = [n for n in models if n not in (GLOBAL, WRIST)]
    if extra:
        raise ValueError(f"config.cameras has unknown cameras {', '.join(sorted(extra))}; only {GLOBAL} and {WRIST}")
    return models


class LumosCameras:
    """Captures both cameras, checks the arm is still, and builds calibrated ``DepthView``s."""

    cams: tuple[str, ...] = (GLOBAL, WRIST)
    external = GLOBAL

    def __init__(self, config, controller, *, log=lambda event: None, sources=None):
        self.config = dict(config or {})
        self.controller = controller
        self.log = log or (lambda event: None)
        self.models = _parse_cameras(self.config)
        self.host_names = (GLOBAL, WRIST)

        # -- aliases ----------------------------------------------------------------------------
        aliases = dict(DEFAULT_ALIASES)
        extra = self.config.get("camera_aliases") or {}
        if not isinstance(extra, dict):
            raise ValueError("camera_aliases must be a mapping of alias -> camera name")
        for key, value in extra.items():
            if value not in (GLOBAL, WRIST):
                raise ValueError(f"camera_aliases[{key!r}] must be {GLOBAL!r} or {WRIST!r}")
            aliases[str(key)] = value
        self.aliases = aliases

        # -- validated camera models ------------------------------------------------------------
        for name in (GLOBAL, WRIST):
            cfg = self.models[name]
            cfg["type"] = str(cfg.get("type", "realsense" if name == GLOBAL else "usb")).strip().lower()
            cfg["capture_size"] = _size(cfg.get("capture_size", [640, 480]), f"{name}.capture_size")
            cfg["image_size"] = _size(cfg.get("image_size", [640, 360]), f"{name}.image_size")
            cfg["K"] = _k_matrix(cfg.get("K"), f"{name}.K")
            cfg["transform"] = rigid(cfg.get("transform"), f"{name}.transform")
            cfg["rotate_180"] = bool(cfg.get("rotate_180", False))
            cfg["use_live_K"] = bool(cfg.get("use_live_K", True))
            if cfg["type"] not in REALSENSE_KINDS + USB_KINDS:
                raise ValueError(
                    f"{name}.type {cfg['type']!r} is not a supported camera source "
                    f"(RealSense: {', '.join(REALSENSE_KINDS)}; USB/UVC: {', '.join(USB_KINDS)})")
            if name == GLOBAL:
                if cfg["type"] not in REALSENSE_KINDS:
                    raise ValueError(
                        f"{GLOBAL} must be a RealSense RGB-D source (type in {', '.join(REALSENSE_KINDS)}), "
                        f"not {cfg['type']!r}")
                cfg.setdefault("serial", "")
            elif cfg["type"] in USB_KINDS:
                cfg.setdefault("device", 0)

        # wrist depth: "self" = the wrist camera's own aligned RGB-D depth (RealSense/D405);
        # "external" = legacy global-camera depth substitution; "none" = NaN depth.
        wrist_kind = self.models[WRIST]["type"]
        raw_source = self.config.get("wrist_depth_source")
        if raw_source is None or not str(raw_source).strip():
            source = "self" if wrist_kind in REALSENSE_KINDS else "external"
        else:
            source = str(raw_source).strip().lower()
        if source not in ("self", "external", "none"):
            raise ValueError(
                "wrist_depth_source must be 'self' (use the wrist camera's own RGB-D depth), 'external' "
                "(legacy: the global camera's depth picture) or 'none' (NaN depth)")
        if source == "self" and wrist_kind not in REALSENSE_KINDS:
            raise ValueError(
                f"wrist_depth_source='self' requires a RealSense/D405 wrist source, but cameras.wrist.type is "
                f"{wrist_kind!r}; set cameras.wrist.type to 'realsense'/'d405' or use 'external'/'none'")
        self.wrist_depth_source = source
        self.stationary_tol_m = float(self.config.get("stationary_tolerance_m", 0.001))
        self.stationary_tol_deg = float(self.config.get("stationary_tolerance_deg", 0.3))
        if not (self.stationary_tol_m >= 0 and self.stationary_tol_deg >= 0):
            raise ValueError("stationary tolerances must be nonnegative")
        # -- sources ----------------------------------------------------------------------------
        if sources is not None:
            if not isinstance(sources, dict):
                raise ValueError("sources must be a mapping {camera name: source with .capture()}")
            self.sources = {}
            for name in (GLOBAL, WRIST):
                src = sources.get(name)
                if src is None:
                    raise ValueError(f"sources is missing {name}")
                if not callable(getattr(src, "capture", None)):
                    raise ValueError(f"sources[{name!r}] must have a .capture() method")
                self.sources[name] = src
            self._injected_sources = True
        else:
            self.sources = {name: self._make_source(name, self.models[name]) for name in (GLOBAL, WRIST)}
            self._injected_sources = False
        self.cache: dict[str, DepthView] = {}
        self.meta: dict[str, dict] = {}
        self.step = 0

    def _make_source(self, name: str, cfg: dict):
        kind = str(cfg.get("type", "realsense" if name == GLOBAL else "usb")).strip().lower()
        if kind in REALSENSE_KINDS:
            return RealSenseSource(cfg, name=name, log=self.log)
        if kind in USB_KINDS:
            return UsbCameraSource(cfg, log=self.log)
        raise ValueError(f"unknown camera source type {kind!r} for {name} (use 'realsense'/'d405' or 'usb')")

    # -- names ----------------------------------------------------------------------------------
    def name(self, cam) -> str:
        if not isinstance(cam, str):
            raise Refused(f"camera must be one of {', '.join(self.host_names)}, not {cam!r}")
        resolved = self.aliases.get(cam, cam)
        if resolved not in self.host_names:
            raise Refused(f"camera must be one of {', '.join(self.host_names)}, not {cam!r}")
        return resolved

    # -- capture --------------------------------------------------------------------------------
    def refresh(self, names, *, step=None):
        """Capture the requested cameras now and cache their views (aliases allowed)."""
        wanted: list[str] = []
        for requested in names:
            resolved = self.name(requested)
            if resolved not in wanted:
                wanted.append(resolved)
        order = list(wanted)
        if WRIST in order and self.wrist_depth_source == "external" and GLOBAL not in order:
            order.insert(0, GLOBAL)  # legacy: the wrist picture carries the global depth
        # "self" needs no global capture: the wrist source supplies its own RGB-D frame.
        current_step = self.step if step is None else step
        for cam in order:
            self._capture(cam, current_step)
        return {cam: self.cache[cam] for cam in wanted}

    def _stationary(self, name: str, before: dict, after: dict) -> tuple[float, float]:
        delta_m = float(np.linalg.norm(np.asarray(before["tcp"])[:3, 3] - np.asarray(after["tcp"])[:3, 3]))
        delta_deg = float(turn_deg(np.asarray(before["tcp"])[:3, :3], np.asarray(after["tcp"])[:3, :3]))
        if delta_m > self.stationary_tol_m or delta_deg > self.stationary_tol_deg:
            raise RuntimeError(
                f"Arm moved during {name} camera capture ({1000 * delta_m:.1f} mm, {delta_deg:.2f} deg between "
                f"the pose reads before and after); no synchronized pose available - retry when the arm is still")
        return delta_m, delta_deg

    def _capture(self, name: str, step: int) -> None:
        cfg = self.models[name]
        # A real arm that is still settling (servo enable, gravity sag, a just-finished move) can
        # drift ~1-2 mm between the two pose reads.  Retry a few times rather than aborting the
        # episode on the first noisy frame; only fail when the arm is genuinely still moving.
        for attempt in range(3):
            before = self.controller.snapshot(idle=True)
            started = time.monotonic()
            packet = self.sources[name].capture()
            after = self.controller.snapshot(idle=True)
            try:
                delta_m, delta_deg = self._stationary(name, before, after)
                break
            except RuntimeError:
                if attempt == 2:
                    raise
                time.sleep(0.5)
        image_size = tuple(cfg["image_size"])
        capture_size = tuple(cfg["capture_size"])
        rotated = bool(cfg["rotate_180"])
        T_base_tool = np.asarray(after["tcp"], dtype=float)
        wrist_self = name == WRIST and self.wrist_depth_source == "self"
        k_config_diff_px = None
        k_config_matches_live = None
        depth_scale = None
        depth_scale_source = None
        depth_raw_stats = None
        if name == GLOBAL or wrist_self:
            rgb_raw = np.asarray(packet.get("rgb"))
            depth_raw = packet.get("depth")
            if rgb_raw.ndim != 3 or rgb_raw.shape[2] != 3:
                raise ValueError(f"{name}: camera returned RGB of shape {rgb_raw.shape}, expected (H, W, 3)")
            if depth_raw is None:
                if wrist_self:
                    raise ValueError(
                        f"{name}: wrist_depth_source is 'self' but the wrist source returned no depth picture; "
                        "it must provide packet['depth'] (use a RealSense/D405 wrist source or set "
                        "wrist_depth_source to 'external'/'none')")
                raise ValueError(f"{name}: the RealSense source returned no depth picture")
            depth_raw = np.asarray(depth_raw, dtype=np.float32)
            if depth_raw.shape != rgb_raw.shape[:2]:
                raise ValueError(f"{name}: depth shape {depth_raw.shape} does not match RGB {rgb_raw.shape[:2]}")
            raw_size = (int(rgb_raw.shape[1]), int(rgb_raw.shape[0]))
            live_k = packet.get("K")
            use_live = bool(cfg.get("use_live_K", True)) and live_k is not None
            if use_live:
                k_src = _k_matrix(live_k, f"{name} live K")
                k_src_size = raw_size
                intrinsics_source = "live_device"
                # compare the live K with the config K (which is written for capture_size)
                try:
                    k_cfg_raw = _scale_k(cfg["K"], capture_size, raw_size)
                    k_config_diff_px = round(float(np.max(np.abs(k_cfg_raw - k_src))), 4)
                    k_config_matches_live = bool(k_config_diff_px <= 2.0)
                except Exception:  # noqa: BLE001 - the comparison is informational
                    pass
            else:
                k_src = cfg["K"]
                k_src_size = capture_size
                intrinsics_source = "config"
            rgb = _resize_rgb(rgb_raw, image_size)
            depth = _resize_depth(depth_raw, image_size)
            k = _scale_k(k_src, k_src_size, image_size)
            if name == GLOBAL:
                pose_cv = np.asarray(cfg["transform"], dtype=float).copy()
                camera_pose_source = "config T_base_camera"
            else:
                pose_cv = T_base_tool @ np.asarray(cfg["transform"], dtype=float)
                camera_pose_source = "live FK base_T_tool @ config T_flange_camera"
            if rotated:
                rgb = np.ascontiguousarray(rgb[::-1, ::-1])
                depth = np.ascontiguousarray(depth[::-1, ::-1])
                k = _flip_k(k, image_size[0], image_size[1])
                pose_cv = _roll_pose_180(pose_cv)
            depth_source = "self"
            serial = str(packet.get("serial", cfg.get("serial", "")))
            frame_id = f"rs:{serial}:{int(packet.get('timestamp_ns', 0))}"
            depth_frame_id = frame_id
            depth_scale = packet.get("depth_scale")
            depth_scale_source = packet.get("depth_scale_source")
            depth_raw_stats = packet.get("depth_raw_stats")
        else:
            rgb_raw = np.asarray(packet.get("rgb"))
            if rgb_raw.ndim != 3 or rgb_raw.shape[2] != 3:
                raise ValueError(f"{name}: camera returned RGB of shape {rgb_raw.shape}, expected (H, W, 3)")
            raw_size = (int(rgb_raw.shape[1]), int(rgb_raw.shape[0]))
            k_src_size = capture_size
            k = _scale_k(cfg["K"], capture_size, image_size)
            intrinsics_source = "config"
            rgb = _resize_rgb(rgb_raw, image_size)
            if self.wrist_depth_source == "external":
                global_view = self.cache.get(GLOBAL)
                if global_view is None:
                    raise RuntimeError("wrist_depth_source is 'external' but no over_shoulder picture is cached")
                depth = np.array(global_view.depth, dtype=np.float32, copy=True)
                depth_source = GLOBAL
                depth_frame_id = global_view.frame_id
            else:
                depth = np.full((image_size[1], image_size[0]), np.nan, dtype=np.float32)
                depth_source = "none"
                depth_frame_id = ""
            pose_cv = T_base_tool @ np.asarray(cfg["transform"], dtype=float)
            if rotated:
                # Rotate the wrist RGB and its camera model.  The external (global) depth picture is NOT
                # this camera's picture, so it is not rotated with the wrist pixels.
                rgb = np.ascontiguousarray(rgb[::-1, ::-1])
                k = _flip_k(k, image_size[0], image_size[1])
                pose_cv = _roll_pose_180(pose_cv)
            camera_pose_source = "live FK base_T_tool @ config T_flange_camera"
            serial = str(packet.get("device", cfg.get("device", "")))
            frame_id = f"usb:{serial}:{int(packet.get('timestamp_ns', 0))}"

        rgb = np.ascontiguousarray(rgb, dtype=np.uint8)
        depth = np.ascontiguousarray(depth, dtype=np.float32)
        height, width = depth.shape
        if (width, height) != image_size:
            raise RuntimeError(f"{name}: observation is {width}x{height}, expected {image_size[0]}x{image_size[1]}")
        camera = Camera.from_cv(name, k, pose_cv, width, height)
        view = DepthView(name, rgb, depth, camera, np.zeros((height, width), dtype=bool),
                         step=int(step), frame_id=frame_id)
        valid = np.isfinite(depth) & (depth > 0)
        depth_stats = None
        if np.any(valid):
            vals = depth[valid]
            depth_stats = {"min_m": round(float(vals.min()), 4), "max_m": round(float(vals.max()), 4),
                           "median_m": round(float(np.median(vals)), 4)}
        meta = {
            "camera": name,
            "serial": serial,
            "frame_id": frame_id,
            "timestamp_ns": int(packet.get("timestamp_ns", 0)),
            "captured_monotonic": round(float(started), 6),
            "raw_size": list(raw_size),
            "capture_size": list(capture_size),
            "image_size": list(image_size),
            "K": k.tolist(),
            "K_source_size": list(k_src_size),
            "K_config": cfg["K"].tolist(),
            "intrinsics_source": intrinsics_source,
            "K_config_diff_px": k_config_diff_px,
            "K_config_matches_live": k_config_matches_live,
            "camera_pose_source": camera_pose_source,
            "T_base_camera_cv": pose_cv.tolist(),
            "T_base_tool": T_base_tool.tolist(),
            "T_tool_camera_cv": (cfg["transform"].tolist() if name == WRIST else None),
            "observation_rotation_degrees": 180 if rotated else 0,
            "depth_source": depth_source,
            "depth_source_frame_id": depth_frame_id,
            "depth_scale": depth_scale,
            "depth_scale_source": depth_scale_source,
            "depth_raw_stats": depth_raw_stats,
            "depth_valid_fraction": round(float(np.mean(valid)), 4),
            "depth_stats_m": depth_stats,
            "wrist_depth_source": self.wrist_depth_source if name == WRIST else None,
            "capture_pose_delta_m": float(delta_m),
            "capture_pose_turn_deg": round(float(delta_deg), 4),
            "synchronization": "Stationary before/after pose check; not hardware synchronized",
            "robot_mask_available": False,
            "frame": "robot_base",
            "optical_axes": "x right, y down, z forward",
            "translation_units": "meters",
            "limitation": ("No robot-pixel mask; geometry may include the robot. Depth is the camera's own "
                           "optical-axis depth in metres, invalid pixels NaN."),
        }
        if name == WRIST:
            if self.wrist_depth_source == "self":
                meta["limitation"] += (
                    " Wrist depth is the wrist camera's own depth picture aligned to its colour image and "
                    "back-projected through the live FK wrist pose.")
            elif self.wrist_depth_source == "external":
                meta["limitation"] += (
                    " Wrist depth is the global camera's depth picture (not aligned to wrist pixels or pose); "
                    "use over_shoulder for 3-D geometry.")
            else:
                meta["limitation"] += " Wrist depth is not available (filled with NaN)."
        self.cache[name] = view
        self.meta[name] = meta
        self.log({"kind": "lumos_camera", **meta})

    def cached(self, names, *, step=None):
        """Views for the named cameras, capturing any that are not cached (after a motion, all are dropped)."""
        wanted = []
        for requested in names:
            resolved = self.name(requested)
            if resolved not in wanted:
                wanted.append(resolved)
        missing = [cam for cam in wanted if cam not in self.cache]
        if missing:
            self.refresh(missing, step=step)
        return {cam: self.cache[cam] for cam in wanted}

    def invalidate(self) -> None:
        """Drop the cached pictures (call after any motion or gripper command)."""
        self.cache.clear()
        self.meta.clear()

    def close(self) -> None:
        for src in getattr(self, "sources", {}).values():
            try:
                closer = getattr(src, "close", None)
                if callable(closer):
                    closer()
            except Exception:  # noqa: BLE001 - best effort on shutdown
                pass
        self.cache.clear()
        self.meta.clear()

    def describe(self) -> dict:
        models = {}
        for name in self.host_names:
            cfg = self.models[name]
            src = self.sources.get(name)
            scale = getattr(src, "depth_scale", None)
            scale_source = getattr(src, "depth_scale_source", None)
            if scale is None:
                meta = self.meta.get(name) or {}
                scale = meta.get("depth_scale")
                scale_source = meta.get("depth_scale_source")
            models[name] = {
                "type": cfg.get("type", "realsense" if name == GLOBAL else "usb"),
                "serial": cfg.get("serial", cfg.get("device", "")),
                "capture_size": list(cfg["capture_size"]),
                "image_size": list(cfg["image_size"]),
                "rotate_180": cfg["rotate_180"],
                "use_live_K": bool(cfg.get("use_live_K", True)),
                "depth_scale": scale,
                "depth_scale_source": scale_source,
            }
        return {
            "cams": list(self.host_names),
            "aliases": dict(self.aliases),
            "wrist_depth_source": self.wrist_depth_source,
            "stationary_tolerance_m": self.stationary_tol_m,
            "stationary_tolerance_deg": self.stationary_tol_deg,
            "models": models,
        }
