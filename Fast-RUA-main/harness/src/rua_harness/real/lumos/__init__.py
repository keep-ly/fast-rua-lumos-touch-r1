"""Lumos R1 / StarTouch 6-DOF arm + D435i global RGB-D + D405 wrist RGB-D adapter.

The legacy RGB-only USB wrist camera with global-depth substitution is still
supported through ``wrist_depth_source: "external"`` / ``"none"``.

Calibration (camera RGB/depth intrinsics + extrinsics, depth scales, TCP/tool,
zero/home reference pose, gripper, table height, workspace) lives in
``harness/calibration/`` (``cameras.yaml`` + ``robot.yaml``) and is merged into
the runtime config by :func:`rua_harness.real.lumos.config.load_robot_config`.

Read-only by default.  See :mod:`rua_harness.real.lumos.session` for the CLI,
:mod:`rua_harness.real.lumos.host` for the RoboLab ``robot.*`` API and
:mod:`rua_harness.real.lumos.controller` for the StarTouch safety rails.
"""
