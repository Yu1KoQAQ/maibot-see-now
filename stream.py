# -*- coding: utf-8 -*-
"""ffmpeg 流式取帧：视频不落盘，只写缩略图。

## 为什么流式

15 分钟 1080P 视频约 500MB~1GB。压到 20MB 要**先把 1GB 搬下来**，
带宽和时间全花掉，最后只为得到 4MB 的东西。

ffmpeg 天生能读 HTTP：视频字节一个都不落盘，只有它解码出来的缩略图会写。
磁盘峰值从 1GB 降到约 4.5MB。

## ⚠️ 三个必须记住的坑

**1. 子进程三件套（红线 `三.2）**
宿主 runner 是**无控制台的派生进程**。`subprocess` / `create_subprocess_exec`
不传 `stdin=DEVNULL` + `creationflags=CREATE_NO_WINDOW` + `startupinfo`
会挂到超时，超时被 `except` 吞掉 = **静默返回错误结果**。
voiceguard 和 workbuddy 都栽在这，各踩过一次。

**2. `-ss` 必须在 `-i` 前面**
放在后面是 output seeking：ffmpeg 得把前面全解码一遍再丢，5 分钟视频能等 30 秒。
放在前面是 input seeking：发一个 range 请求直接跳过去。

**3. 要 `durl` 单文件 MP4，不是 DASH**
DASH 音视频分离，`-ss` 没法 seek。resolve.py 已经用 `fnval=1` 保证了这点。
"""
from __future__ import annotations

import asyncio
import os
import re
import shutil
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import httpx

#: 浏览器 UA，B站 CDN 会校验
_UA = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36"
)

#: 默认 ffmpeg 查找顺序里的环境变量名
_FFMPEG_ENV_VARS = ("FFMPEG_BINARY", "IMAGEIO_FFMPEG_EXE", "FFMPEG_PATH")


class StreamError(Exception):
    """取帧失败。

    Attributes:
        reason: 机器可读原因码，如 `no_ffmpeg` / `timeout` / `empty_output`。
    """

    def __init__(self, reason: str, detail: str = "") -> None:
        """初始化。

        Args:
            reason: 原因码。
            detail: 便于排查的细节。
        """
        super().__init__(f"{reason}: {detail}" if detail else reason)
        self.reason = reason
        self.detail = detail


@dataclass
class MediaMeta:
    """ffprobe 读出来的元信息。

    Attributes:
        duration: 时长（秒）。
        width: 宽。
        height: 高。
        has_audio: 有没有音轨。
        has_video: 有没有视频轨。
        size_bytes: 文件大小（远程流可能是 0）。
    """

    duration: float = 0.0
    width: int = 0
    height: int = 0
    has_audio: bool = False
    has_video: bool = False
    size_bytes: int = 0


def _hidden_startupinfo() -> Any:
    """构造隐藏窗口的 startupinfo（仅 Windows 有意义）。

    Returns:
        Any: subprocess.STARTUPINFO 实例，非 Windows 返回 None。
    """
    if sys.platform != "win32":
        return None
    info = subprocess.STARTUPINFO()
    info.dwFlags |= subprocess.STARTF_USESHOWWINDOW
    info.wShowWindow = subprocess.SW_HIDE
    return info


def _spawn_kwargs() -> dict[str, Any]:
    """子进程必须带的三个参数。

    ⚠️ 缺任何一个都可能挂到超时（红线 `三.2）。

    Returns:
        dict[str, Any]: 供 create_subprocess_exec 使用的关键字参数。
    """
    return {
        "stdin": asyncio.subprocess.DEVNULL,
        "creationflags": getattr(subprocess, "CREATE_NO_WINDOW", 0),
        "startupinfo": _hidden_startupinfo(),
    }


def find_ffmpeg(configured: str = "", logger: Any = None) -> str:
    """按四级顺序找 ffmpeg。

    顺序：配置项 → 环境变量 → PATH → imageio-ffmpeg 自带二进制。

    Args:
        configured: 配置里填的路径，空串表示没填。
        logger: 可选日志器。

    Returns:
        str: 可执行文件路径；找不到返回空串。
    """
    candidates: list[str] = []
    if configured:
        candidates.append(configured)
    for name in _FFMPEG_ENV_VARS:
        value = os.environ.get(name, "").strip()
        if value:
            candidates.append(value)
    found = shutil.which("ffmpeg")
    if found:
        candidates.append(found)

    for path in candidates:
        if path and Path(path).exists():
            return path

    # 最后一级：imageio-ffmpeg 自带的静态二进制
    try:
        import imageio_ffmpeg  # type: ignore

        exe = imageio_ffmpeg.get_ffmpeg_exe()
        if exe and Path(exe).exists():
            return exe
    except Exception:  # noqa: BLE001
        if logger is not None:
            logger.debug("imageio-ffmpeg 不可用，跳过第四级查找")

    return ""


def _header_args(referer: str, url: str = "", ua: str = "") -> list[str]:
    """构造 ffmpeg 的 -headers 参数。

    ffmpeg 的 header 字符串里换行必须写成字面的 `\r\n`，
    不能是真换行，否则会被当成参数分隔。

    Args:
        referer: Referer 值。
        url: 输入地址（本地文件不加 header）。
        ua: User-Agent；空串用默认桌面浏览器 UA（抖音要传 iPhone UA）。

    Returns:
        list[str]: 形如 `["-headers", "Referer: ...\r\nUser-Agent: ...\r\n"]`。
    """
    if url and not url.lower().startswith(("http://", "https://")):
        return []
    user_agent = (ua or "").strip() or _UA
    header = f"Referer: {referer}\r\nUser-Agent: {user_agent}\r\n"
    return ["-headers", header]


def _net_args(url: str) -> list[str]:
    """只在 http(s) 源上加断线重连参数。

    本地文件协议不认 -reconnect，传了会报 `Option reconnect not found`。

    Args:
        url: 输入地址。

    Returns:
        list[str]: 网络源返回重连三件套，本地文件返回空列表。
    """
    if not url.lower().startswith(("http://", "https://")):
        return []
    return ["-reconnect", "1", "-reconnect_streamed", "1", "-reconnect_delay_max", "5"]


async def _run(args: list[str], timeout: float) -> tuple[int, bytes, bytes]:
    """跑一个子进程，带超时和隐藏窗口。

    Args:
        args: 完整命令行。
        timeout: 超时秒数。

    Returns:
        tuple[int, bytes, bytes]: (返回码, stdout, stderr)。

    Raises:
        StreamError: 超时或启动失败。
    """
    try:
        proc = await asyncio.create_subprocess_exec(
            *args,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.PIPE,
            **_spawn_kwargs(),
        )
    except Exception as exc:  # noqa: BLE001
        raise StreamError("spawn_failed", str(exc)) from exc

    try:
        out, err = await asyncio.wait_for(proc.communicate(), timeout=timeout)
    except asyncio.TimeoutError as exc:
        # 超时必须真的杀掉，否则残留进程会被宿主当成孤儿
        try:
            proc.kill()
        except Exception:  # noqa: BLE001
            pass
        try:
            await proc.wait()
        except Exception:  # noqa: BLE001
            pass
        raise StreamError("timeout", f"{timeout}s") from exc
    except asyncio.CancelledError:
        # 任务被取消（插件卸载 / watch 取消）时同样要杀掉子进程，否则 ffmpeg 会一直挂着
        try:
            proc.kill()
        except Exception:  # noqa: BLE001
            pass
        raise

    return proc.returncode or 0, out or b"", err or b""


async def probe_meta(
    ffmpeg: str,
    url: str,
    *,
    referer: str = "https://www.bilibili.com/",
    ua: str = "",
    timeout: float = 20.0,
) -> MediaMeta:
    """用 ffprobe 读远程流的元信息（不下载）。

    Args:
        ffmpeg: ffmpeg 路径，同目录下找 ffprobe。
        url: 视频直链。
        referer: Referer。
        ua: User-Agent，空串用默认。
        timeout: 超时秒数。

    Returns:
        MediaMeta: 元信息；失败返回全零（调用方据此判断"读不到"）。
    """
    # ⚠️ **不依赖 ffprobe**。这台机器上只有 ffmpeg.exe，没有 ffprobe.exe，
    # 用 ffprobe 的写法会静默返回全零（时长 0、无音轨），
    # 下游就会把每个视频都判成"没有音轨"。改成让 ffmpeg 自己把元信息
    # 打到 stderr，从里面抠——多一次解码探测，但零额外依赖。
    args = [
        ffmpeg,
        "-nostdin",
        "-hide_banner",
        "-hwaccel", "auto",
        *_header_args(referer, url, ua),
        *_net_args(url),
        "-i", url,
        "-t", "0.1",
        "-f", "null",
        "-",
    ]
    try:
        _code, _out, err = await _run(args, timeout)
    except StreamError:
        return MediaMeta()

    text = err.decode("utf-8", "ignore")
    meta = MediaMeta()

    # Duration: 00:18:42.53, start: 0.000000, bitrate: 1234 kb/s
    match = re.search(r"Duration: (\d+):(\d+):([0-9.]+)", text)
    if match:
        try:
            meta.duration = (
                int(match.group(1)) * 3600
                + int(match.group(2)) * 60
                + float(match.group(3))
            )
        except ValueError:
            meta.duration = 0.0

    # Stream #0:0: Video: h264, yuv420p, 640x360 [SAR 1:1 DAR 16:9], ...
    for line in text.splitlines():
        if "Stream #" not in line:
            continue
        if "Video:" in line:
            meta.has_video = True
            size = re.search(r"(\d{2,5})x(\d{2,5})", line)
            if size:
                try:
                    meta.width = int(size.group(1))
                    meta.height = int(size.group(2))
                except ValueError:
                    pass
        elif "Audio:" in line:
            meta.has_audio = True

    return meta


async def scan_frames(
    ffmpeg: str,
    url: str,
    out_dir: Path,
    *,
    fps: float = 1.0,
    edge_px: int = 160,
    quality: int = 8,
    max_seconds: int = 600,
    max_output_mb: int = 60,
    referer: str = "https://www.bilibili.com/",
    ua: str = "",
    timeout: float = 300.0,
) -> list[Path]:
    """全片扫一遍，按 fps 抽缩略图（只写小图，不落视频）。

    Args:
        ffmpeg: ffmpeg 路径。
        url: 视频直链。
        out_dir: 输出目录。
        fps: 扫描帧率。
        edge_px: 缩略图长边像素。
        quality: JPEG 质量（2 最好 / 31 最差）。
        max_seconds: 最多扫多少秒。
        max_output_mb: 输出总量上限（异常保护阀）。
        referer: Referer。
        ua: User-Agent，空串用默认。
        timeout: 超时秒数。

    Returns:
        list[Path]: 按时间顺序的缩略图路径。

    Raises:
        StreamError: ffmpeg 失败或一张都没出来。
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    pattern = str(out_dir / "%06d.jpg")

    args = [
        ffmpeg,
        "-nostdin", "-y",
        "-loglevel", "error",
        "-hwaccel", "auto",
        *_header_args(referer, url, ua),
        *_net_args(url),
        "-i", url,
        "-t", str(int(max_seconds)),
        "-vf", f"fps={fps},scale={edge_px}:-2",
        "-q:v", str(quality),
        "-fs", str(max(1, max_output_mb) * 1024 * 1024),
        pattern,
    ]

    code, _out, err = await _run(args, timeout)
    files = sorted(out_dir.glob("*.jpg"))
    if not files:
        detail = err.decode("utf-8", "ignore")[-400:] if err else f"rc={code}"
        raise StreamError("empty_output", detail)

    return files


async def extract_frame(
    ffmpeg: str,
    url: str,
    timestamp: float,
    out_path: Path,
    *,
    edge_px: int = 512,
    quality: int = 3,
    referer: str = "https://www.bilibili.com/",
    ua: str = "",
    timeout: float = 30.0,
) -> bool:
    """取某一秒的高清帧（input seeking）。

    ⚠️ `-ss` 必须在 `-i` 前面。放后面就是 output seeking，
    得把前面全解码一遍再丢，5 分钟视频能等 30 秒。

    Args:
        ffmpeg: ffmpeg 路径。
        url: 视频直链。
        timestamp: 目标秒数。
        out_path: 输出文件。
        edge_px: 长边像素。
        quality: JPEG 质量。
        referer: Referer。
        ua: User-Agent，空串用默认。
        timeout: 超时秒数。

    Returns:
        bool: 成功返回 True；失败返回 False（调用方降级，不抛）。
    """
    out_path.parent.mkdir(parents=True, exist_ok=True)
    args = [
        ffmpeg,
        "-nostdin", "-y",
        "-loglevel", "error",
        *_header_args(referer, url, ua),
        *_net_args(url),
        "-ss", f"{max(0.0, timestamp):.3f}",
        "-i", url,
        "-frames:v", "1",
        "-vf", f"scale={edge_px}:-2",
        "-q:v", str(quality),
        str(out_path),
    ]
    try:
        code, _out, _err = await _run(args, timeout)
    except StreamError:
        return False
    return code == 0 and out_path.exists() and out_path.stat().st_size > 0



async def extract_many(
    ffmpeg: str,
    url: str,
    timestamps: list[float],
    out_dir: Path,
    *,
    edge_px: int = 384,
    quality: int = 5,
    concurrency: int = 6,
    referer: str = "https://www.bilibili.com/",
    ua: str = "",
    timeout: float = 40.0,
    logger: Any = None,
) -> list[Path]:
    """并发取帧：每个时间点单独 seek，互不依赖。

    ## 为什么不用顺序扫描

    2026-12-02 实测（116 分钟视频，B站 CDN）：

    | 方式 | 耗时 | 说明 |
    |---|---|---|
    | 顺序扫全片 1fps | 325s | O(时长)，视频越长越慢 |
    | 顺序扫 120s 段 | 12.8s | 按比例 116 分钟要 743s |
    | `-hwaccel auto` | 12.8s | **没有区别**——瓶颈是下载不是解码 |
    | `-discard nonkey` | 6.3s | 快但拿不到任意时刻 |
    | **并发 seek** | **6.8s / 3 帧** | **O(帧数)，与时长无关** |

    并发 seek 每个请求只拉那一小段（HTTP Range），
    192 帧 6 并发约 2 分钟，视频多长都一样。

    ## 三个注意

    ⚠️ **必须 input seeking**（`-ss` 在 `-i` 前），
    否则 ffmpeg 要从头解码到那个位置。

    ⚠️ **并发不能太高**。B站 CDN 对同一 IP 并发有限制，
    6 是实测稳定值；再高会开始超时。

    ⚠️ **单个失败不致命**。某个时间点取不到就跳过，
    只要最终帧数够拼图就行。

    Args:
        ffmpeg: ffmpeg 路径。
        url: 视频直链。
        timestamps: 要取的时间点（秒）。
        out_dir: 输出目录。
        edge_px: 长边像素。
        quality: JPEG 质量。
        concurrency: 并发数。
        referer: Referer。
        ua: User-Agent，空串用默认。
        timeout: 单帧超时。
        logger: 可选日志器。

    Returns:
        list[Path]: 成功的帧路径，按时间顺序。
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    semaphore = asyncio.Semaphore(max(1, concurrency))
    results: dict[int, Path] = {}

    async def _one(index: int, ts: float) -> None:
        """取一个时间点。

        Args:
            index: 序号。
            ts: 秒数。
        """
        async with semaphore:
            target = out_dir / f"f_{index:04d}.jpg"
            args = [
                ffmpeg,
                "-nostdin", "-y",
                "-loglevel", "error",
                *_header_args(referer, url, ua),
                *_net_args(url),
                "-ss", f"{max(0.0, ts):.3f}",
                "-i", url,
                "-frames:v", "1",
                "-vf", f"scale={edge_px}:-2",
                "-q:v", str(quality),
                str(target),
            ]
            try:
                code, _out, _err = await _run(args, timeout)
            except StreamError:
                return
            if code == 0 and target.exists() and target.stat().st_size > 0:
                results[index] = target

    await asyncio.gather(*(_one(i, ts) for i, ts in enumerate(timestamps)))

    ordered = [results[i] for i in sorted(results)]
    if logger is not None:
        logger.info(
            "看视频：并发取帧 %d/%d 成功（并发 %d）",
            len(ordered), len(timestamps), concurrency,
        )
    return ordered


async def download_audio(
    ffmpeg: str,
    url: str,
    out_path: Path,
    *,
    max_seconds: int = 600,
    referer: str = "https://www.bilibili.com/",
    ua: str = "",
    timeout: float = 180.0,
) -> bool:
    """只下音频（给 ASR 用）。

    ASR 只要声音。10 分钟音频约 10MB，比整段视频小两个数量级。
    转成 16kHz 单声道 wav —— whisper 内部本来也要这么做，
    在这里做能省掉它自己的解码开销。

    Args:
        ffmpeg: ffmpeg 路径。
        url: 音频直链（DASH 的 audio baseUrl）。
        out_path: 输出 wav 路径。
        max_seconds: 最多下多少秒。
        referer: Referer。
        ua: User-Agent，空串用默认。
        timeout: 超时秒数。

    Returns:
        bool: 成功返回 True。
    """
    out_path.parent.mkdir(parents=True, exist_ok=True)
    args = [
        ffmpeg,
        "-nostdin", "-y",
        "-loglevel", "error",
        "-hwaccel", "auto",
        *_header_args(referer, url, ua),
        *_net_args(url),
        "-i", url,
        "-t", str(int(max_seconds)),
        "-vn",
        "-ac", "1",
        "-ar", "16000",
        "-c:a", "pcm_s16le",
        str(out_path),
    ]
    try:
        code, _out, _err = await _run(args, timeout)
    except StreamError:
        return False
    return code == 0 and out_path.exists() and out_path.stat().st_size > 0


def _normalize_jpeg(path: Path) -> None:
    """把下载下来的图片统一转成 JPEG（视觉接口按 image/jpeg 编码）。

    Args:
        path: 图片文件路径，原地改写。
    """
    try:
        from PIL import Image  # type: ignore

        with Image.open(path) as img:
            canvas = img.convert("RGB")
            canvas.save(path, format="JPEG", quality=90)
    except Exception:  # noqa: BLE001 - 转换失败就保留原图
        return


async def download_images(
    urls: list[str],
    out_dir: Path,
    *,
    referer: str = "https://www.bilibili.com/",
    ua: str = "",
    timeout: float = 20.0,
    concurrency: int = 6,
    logger: Any = None,
) -> list[Path]:
    """下载图文作品的图片，作为「帧」交给视觉模型。

    抖音图文作品没有视频流，ffmpeg 没法抽帧；这里的每张图就是它的全部画面。

    Args:
        urls: 图片直链列表。
        out_dir: 输出目录。
        referer: Referer。
        ua: User-Agent，空串用默认。
        timeout: 单张超时秒数。
        concurrency: 并发数。
        logger: 可选日志器。

    Returns:
        list[Path]: 下载成功的图片路径（文件名 f_0000.jpg 递增，与视频帧一致）。
    """
    out_dir.mkdir(parents=True, exist_ok=True)
    headers = {
        "User-Agent": (ua or "").strip() or _UA,
        "Referer": referer,
        "Accept": "image/avif,image/webp,image/*,*/*;q=0.8",
    }
    semaphore = asyncio.Semaphore(max(1, concurrency))
    results: dict[int, Path] = {}

    async def _one(index: int, url: str) -> None:
        """下载一张图。

        Args:
            index: 序号。
            url: 图片地址。
        """
        async with semaphore:
            target = out_dir / f"f_{index:04d}.jpg"
            try:
                async with httpx.AsyncClient(
                    timeout=httpx.Timeout(timeout, connect=min(timeout, 8.0)),
                    follow_redirects=True,
                    headers=headers,
                ) as client:
                    resp = await client.get(url)
                if resp.status_code != 200 or not resp.content:
                    return
                target.write_bytes(resp.content)
                _normalize_jpeg(target)
                results[index] = target
            except Exception:  # noqa: BLE001 - 单张失败跳过
                return

    await asyncio.gather(*(_one(i, url) for i, url in enumerate(urls)))
    ordered = [results[i] for i in sorted(results)]
    if logger is not None:
        logger.info("看视频：图文下载 %d/%d 张成功", len(ordered), len(urls))
    return ordered
