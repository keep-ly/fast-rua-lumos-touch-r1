"""Bounded passive evidence for official serial callback failures."""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import time
import traceback


def install(leader) -> None:
    if getattr(leader, "_official_error_evidence_installed", False):
        return
    handlers = getattr(leader, "response_handle_funcs", None)
    if not isinstance(handlers, dict):
        return

    project_root = Path(os.environ.get("LUMOS_X5_ROOT", Path(__file__).resolve().parents[2]))
    folder = project_root / "var" / "data_collection" / "serial_errors"
    path = folder / ("official_serial_errors_" + time.strftime("%Y%m%d_%H%M%S") + ".jsonl")

    for code, handler in list(handlers.items()):
        def observed(payload, code=code, handler=handler):
            try:
                return handler(payload)
            except Exception:
                evidence = {
                    "monotonic_ns": time.monotonic_ns(),
                    "code": code,
                    "payload_length": len(payload),
                    "payload_hex": payload.hex()[:1024],
                    "payload_sha256": hashlib.sha256(payload).hexdigest(),
                    "traceback": traceback.format_exc(),
                }
                try:
                    folder.mkdir(parents=True, exist_ok=True)
                    if not path.exists() or path.stat().st_size < 256 * 1024:
                        with path.open("a", encoding="utf-8") as stream:
                            stream.write(json.dumps(evidence, ensure_ascii=False) + "\n")
                    print("\nOfficial serial error evidence:", path, flush=True)
                except Exception:
                    pass
                raise

        leader.response_handle_funcs[code] = observed

    leader._official_error_evidence_installed = True
