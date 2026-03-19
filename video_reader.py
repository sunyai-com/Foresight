#!/usr/bin/env python3
"""
Cross-platform Video Reader

Provides a unified interface for reading videos that works on both
Linux (using decord) and macOS (using opencv-python as fallback).
"""

import numpy as np
from typing import Union

# Try to import decord first (preferred, faster)
_USE_DECORD = False
try:
    from decord import VideoReader as DecordVideoReader, cpu
    _USE_DECORD = True
except ImportError:
    pass

# Fallback to opencv
_USE_OPENCV = False
if not _USE_DECORD:
    try:
        import cv2
        _USE_OPENCV = True
    except ImportError:
        pass

if not _USE_DECORD and not _USE_OPENCV:
    raise ImportError(
        "Neither decord nor opencv-python is available. "
        "Please install one of them:\n"
        "  - Linux: uv add decord\n"
        "  - macOS/Windows: uv add opencv-python"
    )


class VideoReader:
    """
    Cross-platform video reader with a decord-compatible API.

    Uses decord when available (Linux), falls back to opencv-python otherwise.
    """

    def __init__(self, video_path: str, ctx=None, num_threads: int = 1):
        """
        Initialize video reader.

        Args:
            video_path: Path to the video file
            ctx: Context (only used by decord, ignored for opencv)
            num_threads: Number of threads (only used by decord)
        """
        self.video_path = video_path
        self._backend = "decord" if _USE_DECORD else "opencv"

        if _USE_DECORD:
            self._reader = DecordVideoReader(video_path, ctx=ctx or cpu(0), num_threads=num_threads)
            self._total_frames = len(self._reader)
            self._fps = float(self._reader.get_avg_fps())
        else:
            self._cap = cv2.VideoCapture(video_path)
            if not self._cap.isOpened():
                raise RuntimeError(f"Failed to open video: {video_path}")
            self._total_frames = int(self._cap.get(cv2.CAP_PROP_FRAME_COUNT))
            self._fps = float(self._cap.get(cv2.CAP_PROP_FPS))
            self._frame_cache = {}

    def __len__(self) -> int:
        """Return total number of frames."""
        return self._total_frames

    def __getitem__(self, idx: int) -> Union['OpenCVFrame', object]:
        """Get frame at index."""
        if idx < 0:
            idx = self._total_frames + idx
        if idx < 0 or idx >= self._total_frames:
            raise IndexError(f"Frame index {idx} out of range [0, {self._total_frames})")

        if _USE_DECORD:
            return self._reader[idx]
        else:
            return self._get_opencv_frame(idx)

    def _get_opencv_frame(self, idx: int) -> 'OpenCVFrame':
        """Get frame using opencv."""
        if idx in self._frame_cache:
            return self._frame_cache[idx]

        self._cap.set(cv2.CAP_PROP_POS_FRAMES, idx)
        ret, frame = self._cap.read()
        if not ret:
            raise RuntimeError(f"Failed to read frame {idx}")

        # Convert BGR to RGB (opencv uses BGR)
        frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
        opencv_frame = OpenCVFrame(frame_rgb)

        # Cache for potential reuse (limit cache size)
        if len(self._frame_cache) < 100:
            self._frame_cache[idx] = opencv_frame

        return opencv_frame

    def get_avg_fps(self) -> float:
        """Get average FPS of the video."""
        return self._fps

    def get_batch(self, indices: list) -> np.ndarray:
        """Get multiple frames at once."""
        if _USE_DECORD:
            return self._reader.get_batch(indices)
        else:
            frames = [self[idx].asnumpy() for idx in indices]
            return np.stack(frames)

    def __del__(self):
        """Cleanup resources."""
        if hasattr(self, '_cap') and self._cap is not None:
            self._cap.release()


class OpenCVFrame:
    """Wrapper for opencv frame to match decord Frame API."""

    def __init__(self, frame: np.ndarray):
        self._frame = frame

    def asnumpy(self) -> np.ndarray:
        """Return frame as numpy array (RGB format)."""
        return self._frame


def cpu(device_id: int = 0):
    """
    Create CPU context (compatibility function for decord API).

    Args:
        device_id: Device ID (ignored for opencv backend)

    Returns:
        Context object (or None for opencv backend)
    """
    if _USE_DECORD:
        from decord import cpu as decord_cpu
        return decord_cpu(device_id)
    return None


def get_backend() -> str:
    """Return the name of the video reading backend being used."""
    return "decord" if _USE_DECORD else "opencv"
