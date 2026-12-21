"""Video I/O via ffmpeg pipes (rawvideo), 8/16 bit, SDR (BT.709/601) and HDR10 (BT.2020/PQ)."""
from __future__ import annotations

import queue
import re
import subprocess
import threading
from dataclasses import dataclass
from fractions import Fraction

import imageio_ffmpeg
import numpy as np

FFMPEG = imageio_ffmpeg.get_ffmpeg_exe()

# Inverse telecine: 3:2 pulldown (29.97i) back to 23.976p; leftover combing via yadif only on detected frames
IVTC_FILTER = "fieldmatch=order=auto:combmatch=full,yadif=deint=interlaced,decimate"


def snap_rate(f: float | Fraction) -> Fraction:
    """Snaps common (NTSC) frame rates to their exact fraction."""
    f = float(f)
    for base in (24, 25, 30, 48, 50, 60, 72, 96, 100, 120, 144, 240):
        if abs(f - base * 1000 / 1001) < 0.01:
            return Fraction(base * 1000, 1001)
        if abs(f - base) < 0.01:
            return Fraction(base)
    return Fraction(f).limit_denominator(1001)


def parse_rate(s: str) -> Fraction:
    return snap_rate(Fraction(s))


def probe(path: str) -> dict:
    gen = imageio_ffmpeg.read_frames(path)
    meta = next(gen)
    gen.close()
    return meta


@dataclass
class ColorInfo:
    matrix: str = "bt709"          # swscale name: bt709 | bt601 | bt2020
    space: str = "bt709"           # ffmpeg tag: bt709 | smpte170m | bt2020nc
    primaries: str = "bt709"
    trc: str = "bt709"             # bt709 | smpte170m | smpte2084 (PQ) | arib-std-b67 (HLG)
    master_display: str | None = None   # x265 format G(..)B(..)R(..)WP(..)L(..)
    max_cll: str | None = None          # "MaxCLL,MaxFALL"

    @property
    def is_pq(self) -> bool:
        return self.trc == "smpte2084"

    @property
    def transfer(self) -> str:
        """Transfer function for the pipeline: pq | gamma."""
        return "pq" if self.is_pq else "gamma"


def probe_color(path: str, start: float | None = None, height: int = 1080) -> ColorInfo:
    """Reads colour space tags and HDR10 metadata (via showinfo on the first frame)."""
    cmd = [FFMPEG, "-hide_banner"]
    if start:
        cmd += ["-ss", str(start)]
    cmd += ["-i", path, "-map", "0:v:0", "-frames:v", "1", "-vf", "showinfo", "-f", "null", "-"]
    err = subprocess.run(cmd, capture_output=True, text=True, errors="replace").stderr
    ci = ColorInfo() if height >= 576 else ColorInfo("bt601", "smpte170m", "smpte170m", "smpte170m")
    m = re.search(r"Video: [^\n]*?\((?:tv|pc)?,?\s*([\w-]+)(?:/([\w-]+)/([\w-]+))?[,)]", err)
    if m:
        space = m.group(1)
        prim = m.group(2) or space
        trc = m.group(3) or space
        if space.startswith("bt2020"):
            ci.matrix, ci.space = "bt2020", "bt2020nc"
        elif space == "bt709":
            ci.matrix, ci.space = "bt709", "bt709"
        elif space in ("smpte170m", "bt470bg"):
            ci.matrix, ci.space = "bt601", space
        if prim in ("bt709", "bt2020", "smpte170m", "bt470bg"):
            ci.primaries = prim
        if trc in ("bt709", "smpte2084", "arib-std-b67", "smpte170m"):
            ci.trc = trc
    md = re.search(r"r\(([\d.]+),\s*([\d.]+)\) g\(([\d.]+),\s*([\d.]+)\) b\(([\d.]+)[ ,]\s*([\d.]+)\) "
                   r"wp\(([\d.]+),\s*([\d.]+)\) min_luminance=([\d.]+), max_luminance=([\d.]+)", err)
    if md:
        rx, ry, gx, gy, bx, by, wx, wy = (round(float(v) * 50000) for v in md.groups()[:8])
        lmin, lmax = round(float(md.group(9)) * 10000), round(float(md.group(10)) * 10000)
        ci.master_display = f"G({gx},{gy})B({bx},{by})R({rx},{ry})WP({wx},{wy})L({lmax},{lmin})"
    cll = re.search(r"MaxCLL=(\d+), MaxFALL=(\d+)", err)
    if cll:
        ci.max_cll = f"{cll.group(1)},{cll.group(2)}"
    return ci


class VideoReader:
    def __init__(self, path: str, start: float | None = None, duration: float | None = None,
                 high_bit: bool | None = None, fps: str | None = None, vf: str | None = None,
                 color: ColorInfo | None = None, prefetch: int = 6):
        self.prefetch = prefetch
        meta = probe(path)
        self.meta = meta
        self.w, self.h = meta["size"]
        self.fps = parse_rate(fps) if fps else snap_rate(meta["fps"])
        pix = str(meta.get("pix_fmt", ""))
        self.high_bit = high_bit if high_bit is not None else bool(re.search(r"(10|12|16)", pix))
        self.maxval = 65535 if self.high_bit else 255
        self.dtype = np.uint16 if self.high_bit else np.uint8
        self.color = color or probe_color(path, start, self.h)
        fmt = "rgb48le" if self.high_bit else "rgb24"
        cmd = [FFMPEG, "-v", "fatal"]  # "fatal": no broken-pipe noise when stopping early
        if start:
            cmd += ["-ss", str(start)]
        cmd += ["-i", path]
        if duration:
            cmd += ["-t", str(duration)]
        pre = f"{vf}," if vf else ""
        cmd += ["-map", "0:v:0", "-vf",
                f"{pre}scale=in_color_matrix={self.color.matrix}:flags=accurate_rnd+full_chroma_int",
                # passthrough: no padding duplicates when the stream does not start at 0 (e.g. audio preroll)
                "-fps_mode", "passthrough", "-f", "rawvideo", "-pix_fmt", fmt, "-"]
        self.proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, bufsize=10 ** 8)
        self.frame_bytes = self.w * self.h * 3 * (2 if self.high_bit else 1)

    def _read_loop(self, q: "queue.Queue"):
        try:
            while not self._stop.is_set():
                buf = self.proc.stdout.read(self.frame_bytes)
                if len(buf) < self.frame_bytes:
                    break
                q.put(np.frombuffer(buf, dtype=self.dtype).reshape(self.h, self.w, 3))
        except (ValueError, OSError):  # pipe closed on abort
            pass
        q.put(None)

    def __iter__(self):
        """Yields frames; a background thread decodes up to `prefetch` frames ahead,
        so ffmpeg runs in parallel with the GPU work."""
        q: queue.Queue = queue.Queue(maxsize=self.prefetch)
        self._stop = threading.Event()
        th = threading.Thread(target=self._read_loop, args=(q,), daemon=True)
        th.start()
        try:
            while (f := q.get()) is not None:
                yield f
        finally:
            self._stop.set()
            while th.is_alive():  # unblock the thread in case it waits on q.put
                try:
                    q.get_nowait()
                except queue.Empty:
                    pass
                th.join(timeout=0.05)
            self.close()

    def close(self):
        if self.proc.poll() is None:
            self.proc.kill()  # stopped early: don't let ffmpeg write into a closed pipe
        self.proc.stdout.close()
        self.proc.wait()


class VideoWriter:
    def __init__(self, path: str, w: int, h: int, fps: Fraction, high_bit: bool = False,
                 codec: str = "libx264", crf: int = 14, preset: str = "slow",
                 audio_src: str | None = None, start: float | None = None,
                 duration: float | None = None, pix_fmt: str | None = None,
                 color: ColorInfo | None = None):
        self.high_bit = high_bit
        self.dtype = np.uint16 if high_bit else np.uint8
        in_fmt = "rgb48le" if high_bit else "rgb24"
        c = color or (ColorInfo() if h >= 576 else ColorInfo("bt601", "smpte170m", "smpte170m", "smpte170m"))
        cmd = [FFMPEG, "-v", "error", "-y", "-f", "rawvideo", "-pix_fmt", in_fmt,
               "-s", f"{w}x{h}", "-r", f"{fps.numerator}/{fps.denominator}", "-i", "-"]
        if audio_src:
            if start:
                cmd += ["-ss", str(start)]
            if duration:
                cmd += ["-t", str(duration)]
            cmd += ["-i", audio_src, "-map", "0:v", "-map", "1:a?", "-c:a", "copy", "-shortest"]
        cmd += ["-c:v", codec]
        if codec in ("libx264", "libx265"):
            cmd += ["-crf", str(crf), "-preset", preset,
                    "-pix_fmt", pix_fmt or ("yuv420p10le" if high_bit else "yuv420p")]
            if codec == "libx265":
                xp = [f"colorprim={c.primaries}", f"transfer={c.trc}", f"colormatrix={c.space}"]
                if c.is_pq:
                    xp += ["hdr10=1", "repeat-headers=1"]
                    if c.master_display:
                        xp.append(f"master-display={c.master_display}")
                    if c.max_cll:
                        xp.append(f"max-cll={c.max_cll}")
                cmd += ["-x265-params", ":".join(xp)]
        elif codec == "ffv1":
            cmd += ["-pix_fmt", pix_fmt or ("gbrp16le" if high_bit else "gbrp"), "-level", "3"]
        elif pix_fmt:
            cmd += ["-pix_fmt", pix_fmt]
        if codec != "ffv1":
            # setparams: otherwise the scale filter overwrites primaries/transfer with "unknown" (ffmpeg >= 7)
            cmd += ["-vf", f"scale=out_color_matrix={c.matrix}:out_range=tv:flags=accurate_rnd+full_chroma_int,"
                           f"setparams=range=tv:color_primaries={c.primaries}:color_trc={c.trc}:colorspace={c.space}",
                    "-colorspace", c.space, "-color_primaries", c.primaries, "-color_trc", c.trc]
        cmd += [path]
        self.proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, bufsize=10 ** 8)
        # writer thread: the encoder receives frames while the GPU already works on the next one
        self._q: queue.Queue = queue.Queue(maxsize=8)
        self._err: BaseException | None = None
        self._th = threading.Thread(target=self._write_loop, daemon=True)
        self._th.start()

    def _write_loop(self):
        while (f := self._q.get()) is not None:
            if self._err is None:
                try:
                    self.proc.stdin.write(f)
                except BaseException as e:  # e.g. encoder crashed
                    self._err = e

    def write(self, frame: np.ndarray):
        if self._err is not None:
            raise RuntimeError(f"Encoder error: {self._err}")
        self._q.put(np.ascontiguousarray(frame, dtype=self.dtype).tobytes())

    def close(self):
        self._q.put(None)
        self._th.join()
        self.proc.stdin.close()
        rc = self.proc.wait()
        if self._err is not None:
            raise RuntimeError(f"Encoder error: {self._err}")
        if rc != 0:
            raise RuntimeError(f"ffmpeg encoder exited with code {rc}")
