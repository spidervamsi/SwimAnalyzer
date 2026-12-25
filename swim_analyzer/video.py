"""Reading, downloading and writing video."""
from __future__ import annotations

import re
from pathlib import Path

import cv2
import imageio_ffmpeg

TARGET_FPS = 30


def is_url(source: str) -> bool:
    return bool(re.match(r"https?://", str(source)))


def fetch(source: str, folder: Path) -> Path:
    """Return a local path for `source`, downloading it first if it is a link."""
    if not is_url(source):
        path = Path(source).expanduser()
        if not path.exists():
            raise FileNotFoundError(f"No video at {path}")
        return path
    from yt_dlp import YoutubeDL
    from yt_dlp.utils import DownloadError

    folder.mkdir(parents=True, exist_ok=True)
    options = {
        # Video-only stream: no audio is needed, so nothing has to be merged.
        "format": "bv*[height<=1080][ext=mp4][vcodec^=avc1]/bv*[height<=1080][ext=mp4]/b[height<=1080]",
        "outtmpl": str(folder / "%(id)s.%(ext)s"),
        "noplaylist": True,
        "quiet": True,
    }
    try:
        with YoutubeDL(options) as ydl:
            info = ydl.extract_info(source, download=True)
            return Path(ydl.prepare_filename(info))
    except DownloadError as problem:
        raise ValueError(f"Could not download {source}. Try updating yt-dlp, or save the clip and pass the file. "
                         f"({problem})") from problem


def probe(path: Path) -> tuple[float, int, int, int]:
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise ValueError(f"Could not open {path} as a video")
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    ok, frame = cap.read()
    cap.release()
    if not ok:
        raise ValueError(f"{path} has no readable frames")
    return fps, count, frame.shape[1], frame.shape[0]


def frames(path: Path, start: float = 0, end: float | None = None, stride: int = 1):
    """Yield (frame_index, image) for every `stride`-th frame between start and end seconds."""
    cap = cv2.VideoCapture(str(path))
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    first = int(start * fps)
    last = float("inf") if end is None else end * fps
    index = 0
    try:
        # Decode sequentially: seeking lands on the wrong frame in many camera files.
        while index <= last and cap.grab():
            if index >= first and (index - first) % stride == 0:
                ok, image = cap.retrieve()
                if ok:
                    yield index, image
            index += 1
    finally:
        cap.release()


class Writer:
    """H.264 writer, so the result plays in browsers and on phones."""

    def __init__(self, path: Path, fps: float, width: int, height: int):
        self.size = (width // 2 * 2, height // 2 * 2)
        self._out = imageio_ffmpeg.write_frames(
            str(path), self.size, fps=fps, codec="libx264", pix_fmt_in="bgr24",
            macro_block_size=2, quality=7, ffmpeg_log_level="error",
        )
        self._out.send(None)

    def write(self, image):
        if (image.shape[1], image.shape[0]) != self.size:
            image = cv2.resize(image, self.size)
        self._out.send(image.tobytes())

    def close(self):
        self._out.close()
