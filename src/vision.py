"""Optional webcam gaze/presence deltas (ENABLE_VISION=1).

MediaPipe FaceMesh @ ~10 Hz. Emits ONLY deltas: gaze_on_robot/gaze_off,
person_present/person_left. Never streams per-frame state (protects prefix cache).
"""
from __future__ import annotations

import asyncio

from .bus import EventBus
from .config import settings
from .events import GazeEvent, T
from .logging_setup import get_logger

log = get_logger("vision")


def _build_face_mesh(mp):
    solutions = getattr(mp, "solutions", None)
    face_mesh = getattr(solutions, "face_mesh", None)
    if face_mesh is None:
        raise RuntimeError(
            "mediapipe.solutions.face_mesh is unavailable in this MediaPipe build"
        )
    return face_mesh.FaceMesh(max_num_faces=1, refine_landmarks=True)


class Vision:
    def __init__(self, bus: EventBus) -> None:
        self.bus = bus

    async def run(self) -> None:
        if not settings.enable_vision:
            return
        try:
            import cv2
            import mediapipe as mp
        except Exception as e:
            log.warning("vision_unavailable", err=str(e))
            return

        try:
            mesh = _build_face_mesh(mp)
        except Exception as e:
            log.warning("vision_unavailable", err=str(e))
            return

        cap = cv2.VideoCapture(0)
        if not cap.isOpened():
            log.warning("vision_unavailable", err="webcam unavailable")
            mesh.close()
            cap.release()
            return
        present = False
        gazing = False
        try:
            while True:
                ok, frame = await asyncio.to_thread(cap.read)
                if not ok:
                    await asyncio.sleep(0.1)
                    continue
                res = await asyncio.to_thread(lambda: mesh.process(frame[:, :, ::-1]))
                faces = bool(res.multi_face_landmarks)
                if faces != present:
                    present = faces
                    await self.bus.publish(T.GAZE, GazeEvent(
                        "person_present" if present else "person_left"))
                now_gaze = faces and self._frontal(res.multi_face_landmarks[0])
                if now_gaze != gazing:
                    gazing = now_gaze
                    await self.bus.publish(T.GAZE, GazeEvent(
                        "gaze_on_robot" if gazing else "gaze_off"))
                await asyncio.sleep(0.1)  # ~10 Hz
        finally:
            mesh.close()
            cap.release()

    @staticmethod
    def _frontal(landmarks) -> bool:
        # ponytail: cheap frontal-face heuristic — nose x centered between eyes.
        # Swap for real head-pose (solvePnP) if gaze precision matters.
        lm = landmarks.landmark
        nose, le, re = lm[1].x, lm[33].x, lm[263].x
        eye_span = abs(re - le) + 1e-6
        return abs(nose - (le + re) / 2) / eye_span < 0.18
