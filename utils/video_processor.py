"""Threaded video capture for webcam, IP/CCTV streams and video files.

``VideoProcessor`` reads frames in a background thread so the main processing
loop never blocks on slow I/O. It always exposes the *latest* frame via
:meth:`read`, dropping stale frames to keep latency low for live sources.
"""

from __future__ import annotations

import logging
import threading
import time
from typing import Optional, Tuple, Union

import cv2
import numpy as np

logger = logging.getLogger(__name__)


class VideoProcessor:
    """Background frame grabber around ``cv2.VideoCapture``.

    Args:
        source: One of:
            * an integer (or numeric string) for a webcam index, e.g. ``0``,
            * an RTSP/HTTP URL for a CCTV/IP camera,
            * a path to a video file.
        loop_file: When ``True``, video files restart from the beginning at EOF.
        target_size: Optional ``(width, height)`` to resize frames to.
    """

    def __init__(
        self,
        source: Union[int, str],
        loop_file: bool = True,
        target_size: Optional[Tuple[int, int]] = None,
    ) -> None:
        self.source = self._normalize_source(source)
        self.loop_file = loop_file
        self.target_size = target_size

        self._capture: Optional[cv2.VideoCapture] = None
        self._frame: Optional[np.ndarray] = None
        self._lock = threading.Lock()
        self._running = False
        self._thread: Optional[threading.Thread] = None
        self._is_file = isinstance(self.source, str) and not self.source.lower().startswith(
            ("rtsp://", "http://", "https://")
        )

    @staticmethod
    def _normalize_source(source: Union[int, str]) -> Union[int, str]:
        """Convert a numeric string webcam index to ``int``."""
        if isinstance(source, str) and source.isdigit():
            return int(source)
        return source

    def start(self) -> "VideoProcessor":
        """Open the source and start the background reader thread."""
        self._capture = cv2.VideoCapture(self.source)
        if not self._capture.isOpened():
            raise RuntimeError(f"Unable to open video source: {self.source!r}")
        self._running = True
        self._thread = threading.Thread(target=self._reader, daemon=True)
        self._thread.start()
        logger.info("VideoProcessor started for source %r.", self.source)
        return self

    def _reader(self) -> None:
        """Continuously read frames into the shared buffer."""
        assert self._capture is not None
        while self._running:
            ok, frame = self._capture.read()
            if not ok:
                if self._is_file and self.loop_file:
                    self._capture.set(cv2.CAP_PROP_POS_FRAMES, 0)
                    continue
                logger.info("End of stream for source %r.", self.source)
                self._running = False
                break
            if self.target_size is not None:
                frame = cv2.resize(frame, self.target_size)
            with self._lock:
                self._frame = frame
            # Small sleep avoids pegging the CPU on very fast files.
            if self._is_file:
                time.sleep(0.005)

    def read(self) -> Optional[np.ndarray]:
        """Return a copy of the most recent frame, or ``None`` if unavailable."""
        with self._lock:
            return None if self._frame is None else self._frame.copy()

    @property
    def is_running(self) -> bool:
        """Whether the reader thread is active."""
        return self._running

    def stop(self) -> None:
        """Stop the reader thread and release the capture device."""
        self._running = False
        if self._thread is not None:
            self._thread.join(timeout=1.0)
        if self._capture is not None:
            self._capture.release()
            self._capture = None
        logger.info("VideoProcessor stopped for source %r.", self.source)
