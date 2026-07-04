from __future__ import annotations

import asyncio
import sys
import types

from src.bus import EventBus
from src.config import settings
from src.vision import Vision, _build_face_mesh


def test_build_face_mesh_reports_missing_legacy_solutions() -> None:
    mp = types.SimpleNamespace()

    try:
        _build_face_mesh(mp)
    except RuntimeError as e:
        assert "mediapipe.solutions.face_mesh" in str(e)
    else:
        raise AssertionError("_build_face_mesh should reject MediaPipe without FaceMesh")


def test_vision_returns_when_mediapipe_lacks_solutions(monkeypatch) -> None:
    monkeypatch.setattr(settings, "enable_vision", True)
    monkeypatch.setitem(sys.modules, "cv2", types.SimpleNamespace())
    monkeypatch.setitem(sys.modules, "mediapipe", types.SimpleNamespace())

    asyncio.run(Vision(EventBus()).run())