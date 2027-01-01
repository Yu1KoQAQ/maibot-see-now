# -*- coding: utf-8 -*-
"""听懂「说了什么」：字幕优先，ASR 兜底。

## 优先级（这是整个插件的价值所在）

1. **CC 字幕** —— 逐句原文 + 时间戳。0 成本、最准。知识区视频大多有。
2. **ASR 转写** —— 兜底（mode=fallback 时只在没字幕才跑）。首次要下模型、10 分钟视频跑 2~4 分钟。
3. **声音结构** —— 至少判断「有人在讲」还是「纯音乐」。零成本。

## ASR 的定位

- 首次要下 460MB 模型，用户没预期会等；
- 10 分钟视频要 2~4 分钟，比字幕慢两个数量级；
- 大多数知识区视频有 CC 字幕，ASR 是兜底不是主力。
- 转写只覆盖前 `max_audio_seconds` 秒（默认 600）。没字幕的长视频，后半段只能靠画面。

开关在配置 ``[asr] mode``：fallback / always / off。

## 为什么不用在线 API

ElevenLabs Scribe、Azure fast transcription、微软 MAI-Transcribe 都能做，
时间轴也确实准（有博主说 95% 以上不用改轴）。但：

- 要密钥、要网络、要上传音频；
- 按小时计费，一个 10 分钟视频约 0.06~0.12 美元；
- 上传意味着视频内容出了本机。

本地方案零成本、零外传、离线可用。慢一点可以接受——反正要先回「等我看一下」。
"""
from __future__ import annotations

import asyncio
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from stream import _run, download_audio

#: 一段字幕最多保留多少字（防止超长视频把提示词撑爆）
MAX_SUBTITLE_CHARS = 12000

#: ASR 输出的单段最大字数
MAX_ASR_CHARS = 12000


class AudioError(Exception):
    """音频分析失败。

    Attributes:
        reason: 机器可读原因码。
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
class Transcript:
    """一次「听懂」的结果。

    Attributes:
        text: 纯文本全文（已去掉多余空白）。
        lines: 逐句列表，元素是（起始秒, 文本）。
        source: subtitle / asr / none。
        has_speech: 有没有检测到人声。
        duration: 音频时长（秒）。
        truncated: 是否被截断。
        note: 给模型看的补充说明。
    """

    text: str = ""
    lines: list[tuple[float, str]] = field(default_factory=list)
    source: str = "none"
    has_speech: bool = False
    duration: float = 0.0
    truncated: bool = False
    note: str = ""

    @property
    def ok(self) -> bool:
        """有没有拿到可用内容。

        Returns:
            bool: 有内容返回 True。
        """
        return bool(self.text.strip())


def _normalize(text: str) -> str:
    """把字幕/转写文本压成干净的一行行字。

    字幕接口返回的原文常有大量空格和换行，直接塞给模型会浪费 token。

    Args:
        text: 原始文本。

    Returns:
        str: 规范化后的文本。
    """
    if not text:
        return ""
    out = re.sub(r"[ \t\u3000]{2,}", " ", text)
    out = re.sub(r"\n{2,}", "\n", out)
    return out.strip()


def _join_texts(texts: list[str]) -> str:
    """2027-01-01（v0.8.5）：拼接字幕/转写纯文本。中文直接连；两边都是 ASCII 字母数字时补一个空格，英文单词不粘连。"""
    out = ""
    for raw in texts:
        t = str(raw or "")
        if not t:
            continue
        if out and out[-1].isascii() and out[-1].isalnum() and t[0].isascii() and t[0].isalnum():
            out += " "
        out += t
    return out


def from_subtitle(
    lines: list[tuple[float, str]],
    duration: float = 0.0,
    *,
    source: str = "subtitle",
) -> Transcript:
    """把字幕逐句列表包成 Transcript。

    Args:
        lines: （起始秒, 文本）列表。
        duration: 视频时长。
        source: 文字来源标记：subtitle / ai_summary（抖音官方总结）。

    Returns:
        Transcript: 结果。
    """
    if not lines:
        return Transcript(source="none", duration=duration)

    joined = _normalize(_join_texts([text for _ts, text in lines]))
    truncated = len(joined) > MAX_SUBTITLE_CHARS
    if truncated:
        joined = joined[:MAX_SUBTITLE_CHARS]

    return Transcript(
        text=joined,
        lines=list(lines),
        source=source,
        has_speech=True,
        duration=duration,
        truncated=truncated,
        note="（字幕已截断）" if truncated else "",
    )


def detect_silence(ffmpeg: str, wav_path: Path, timeout: float = 120.0) -> tuple[bool, float]:
    """判断音频里有没有人声（同步版本）。

    用 ffmpeg 的 silencedetect 滤镜：整段几乎全是静音，说明没有解说。
    这不是精确的人声检测，但足够区分「纯音乐」和「有人在讲」。

    Args:
        ffmpeg: ffmpeg 路径。
        wav_path: 本地音频文件。
        timeout: 超时秒数。

    Returns:
        tuple[bool, float]: （有没有人声, 有声段占比）。
    """
    if not wav_path.exists():
        return False, 0.0

    args = [
        ffmpeg,
        "-nostdin",
        "-i", str(wav_path),
        "-af", "silencedetect=noise=-35dB:d=1.5",
        "-f", "null",
        "-",
    ]
    try:
        code, _out, err = asyncio.run(_run(args, timeout))
    except Exception:  # noqa: BLE001
        return False, 0.0
    if code != 0:
        return False, 0.0

    text = err.decode("utf-8", "ignore")
    silence_total = 0.0
    for match in re.finditer(r"silence_duration: ([0-9.]+)", text):
        try:
            silence_total += float(match.group(1))
        except ValueError:
            continue

    duration = 0.0
    match = re.search(r"Duration: (\d+):(\d+):([0-9.]+)", text)
    if match:
        try:
            duration = (
                int(match.group(1)) * 3600
                + int(match.group(2)) * 60
                + float(match.group(3))
            )
        except ValueError:
            duration = 0.0

    if duration <= 0:
        return False, 0.0

    speech_ratio = max(0.0, 1.0 - silence_total / duration)
    return speech_ratio > 0.15, speech_ratio


async def detect_silence_async(
    ffmpeg: str,
    wav_path: Path,
    timeout: float = 120.0,
) -> tuple[bool, float]:
    """异步版静音检测（在插件里用这个，别用同步版）。

    Args:
        ffmpeg: ffmpeg 路径。
        wav_path: 本地音频文件。
        timeout: 超时秒数。

    Returns:
        tuple[bool, float]: （有没有人声, 有声段占比）。
    """
    return await asyncio.to_thread(detect_silence, ffmpeg, wav_path, timeout)


async def transcribe(
    wav_path: Path,
    *,
    model_size: str = "small",
    device: str = "cpu",
    compute_type: str = "int8",
    download_root: Path | None = None,
    timeout: float = 300.0,
    logger: Any = None,
) -> Transcript:
    """用 faster-whisper 转写。

    ⚠️ **faster-whisper 是同步阻塞的**。必须丢到线程池里跑，
    否则会把整个事件循环卡死——宿主的所有插件都会跟着熔断。

    ⚠️ **首次要下模型**。下载走 HuggingFace，国内可能超时。
    建议在配置里设 download_root，或用环境变量 HF_ENDPOINT 指镜像。

    Args:
        wav_path: 本地 wav 路径（16kHz 单声道）。
        model_size: tiny / base / small / medium。
        device: cpu / cuda。
        compute_type: int8 / float16 / float32。
        download_root: 模型缓存目录。
        timeout: 超时秒数（含模型加载）。
        logger: 可选日志器。

    Returns:
        Transcript: 转写结果；失败时 source 为 none 且 note 写明原因。
    """
    if not wav_path.exists():
        return Transcript(source="none", note="音频文件不存在")

    def _work() -> tuple[str, list[tuple[float, str]], str]:
        """在线程里跑的同步转写。

        Returns:
            tuple[str, list[tuple[float, str]], str]: （全文, 逐句, 错误说明）。
        """
        try:
            from faster_whisper import WhisperModel  # type: ignore
        except Exception as exc:  # noqa: BLE001
            return "", [], f"faster-whisper 未安装：{exc}"

        try:
            model = WhisperModel(
                model_size,
                device=device,
                compute_type=compute_type,
                download_root=str(download_root) if download_root else None,
            )
        except Exception as exc:  # noqa: BLE001
            return "", [], f"模型加载失败：{exc}"

        try:
            segments, _info = model.transcribe(
                str(wav_path),
                language="zh",
                beam_size=1,
                vad_filter=True,
                vad_parameters={"min_silence_duration_ms": 500},
            )
            lines: list[tuple[float, str]] = []
            for seg in segments:
                text = str(getattr(seg, "text", "") or "").strip()
                if not text:
                    continue
                try:
                    start = float(getattr(seg, "start", 0.0) or 0.0)
                except (TypeError, ValueError):
                    start = 0.0
                lines.append((start, text))
        except Exception as exc:  # noqa: BLE001
            return "", [], f"转写失败：{exc}"

        return _join_texts([text for _ts, text in lines]), lines, ""

    try:
        text, lines, error = await asyncio.wait_for(
            asyncio.to_thread(_work),
            timeout=timeout,
        )
    except asyncio.TimeoutError:
        if logger is not None:
            logger.warning("ASR 超时（%.0fs），放弃转写", timeout)
        return Transcript(source="none", note=f"转写超时（{int(timeout)} 秒）")

    if error:
        if logger is not None:
            logger.warning("ASR 失败：%s", error)
        return Transcript(source="none", note=error)

    joined = _normalize(text)
    truncated = len(joined) > MAX_ASR_CHARS
    if truncated:
        joined = joined[:MAX_ASR_CHARS]

    return Transcript(
        text=joined,
        lines=lines,
        source="asr",
        has_speech=bool(joined),
        truncated=truncated,
        note="（转写已截断）" if truncated else "",
    )


async def understand(
    *,
    subtitle_lines: list[tuple[float, str]],
    duration: float,
    audio_url: str,
    ffmpeg: str,
    workdir: Path,
    asr_mode: str = "fallback",
    model_size: str = "small",
    device: str = "cpu",
    compute_type: str = "int8",
    download_root: Path | None = None,
    asr_timeout: float = 300.0,
    max_audio_seconds: int = 600,
    detect_silence_flag: bool = True,
    referer: str = "https://www.bilibili.com/",
    ua: str = "",
    subtitle_source: str = "subtitle",
    logger: Any = None,
) -> Transcript:
    """一步到位：字幕 → ASR → 声音结构，逐级降级。

    Args:
        subtitle_lines: 已拿到的字幕逐句列表（可能为空）。
        duration: 视频时长。
        audio_url: DASH 音频直链（可能为空）。
        ffmpeg: ffmpeg 路径。
        workdir: 临时目录。
        asr_mode: 转写模式。
            fallback = 有字幕用字幕，没字幕才转写（默认）；
            always = 总是转写；
            off = 从不转写。
        model_size: 模型尺寸。
        device: 设备。
        compute_type: 量化精度。
        download_root: 模型缓存目录。
        asr_timeout: ASR 超时秒数。
        max_audio_seconds: 最多转写多少秒。
        detect_silence_flag: 是否做静音检测。
        referer: 下载音频时带的 Referer。
        ua: 下载音频时带的 User-Agent。
        subtitle_source: subtitle_lines 的来源标记（subtitle / ai_summary）。
        logger: 可选日志器。

    Returns:
        Transcript: 结果。任何一步失败都降级，不抛异常。
    """
    mode = (asr_mode or "fallback").strip().lower()
    if mode not in ("fallback", "always", "off"):
        mode = "fallback"

    # ⚠️ **有字幕就不用转写**（主人 2026-12-02 定）。
    # 字幕是逐句原文，比任何识别都准，而且零成本零等待。
    # 只有 fallback 模式下没字幕、或者显式 always，才走 ASR。
    if subtitle_lines and mode != "always":
        return from_subtitle(subtitle_lines, duration, source=subtitle_source)

    if mode == "off" or not audio_url:
        if subtitle_lines:
            return from_subtitle(subtitle_lines, duration, source=subtitle_source)
        note = "没有字幕，转写已关闭" if mode == "off" else "没有字幕，也没有可用的音频流"
        return Transcript(source="none", duration=duration, note=note)

    if audio_url:
        wav = workdir / "audio.wav"
        ok = await download_audio(
            ffmpeg,
            audio_url,
            wav,
            max_seconds=max_audio_seconds,
            referer=referer,
            ua=ua,
            timeout=min(180.0, asr_timeout),
        )
        if ok:
            result = await transcribe(
                wav,
                model_size=model_size,
                device=device,
                compute_type=compute_type,
                download_root=download_root,
                timeout=asr_timeout,
                logger=logger,
            )
            if result.ok:
                if duration > max_audio_seconds:
                    result.truncated = True
                    result.note = f"（只转写了前 {max_audio_seconds // 60} 分钟）"
                return result
            # always 模式下已有字幕但转写失败：不能用「转写失败的空结果」覆盖掉字幕
            if subtitle_lines:
                return from_subtitle(subtitle_lines, duration, source=subtitle_source)
            if detect_silence_flag:
                has_speech, ratio = await detect_silence_async(ffmpeg, wav)
                result.has_speech = has_speech
                extra = f"有声段约 {int(ratio * 100)}%"
                result.note = (result.note + "；" + extra).strip("；")
            return result

    if subtitle_lines:
        return from_subtitle(subtitle_lines, duration, source=subtitle_source)
    return Transcript(source="none", duration=duration, note="没有字幕，也没有可用的音频流")


def format_lines(lines: list[tuple[float, str]], max_chars: int = 0) -> tuple[str, bool]:
    """把逐句字幕压成 ``[mm:ss] 原文``，供 vlm 交叉引用。

    ⚠️ 原来喂给 vlm 的是**纯文本全文**，没有时间戳。
    而拼图上烧了 `#3 02:15` 这种水印——两套时间体系对不上，
    模型想说「02:15 那里」只能靠猜。
    改成 `[02:15] 原文` 后，字幕时间和画面时间戳能对齐。

    Args:
        lines: （起始秒, 文本）列表。
        max_chars: 字数上限，0 = 不限。

    Returns:
        tuple[str, bool]: (带时间锚的文本, 是否被截断)。
    """
    if not lines:
        return "", False

    out: list[str] = []
    total = 0
    truncated = False
    for start, text in lines:
        ts = int(start)
        hours, rem = divmod(ts, 3600)
        minutes, seconds = divmod(rem, 60)
        stamp = f"{hours}:{minutes:02d}:{seconds:02d}" if hours else f"{minutes:02d}:{seconds:02d}"
        line = f"[{stamp}] {text}"
        # 首行必留：哪怕超限也要给模型一点文字，否则「截断」等于「什么都没有」
        if out and max_chars > 0 and total + len(line) > max_chars:
            truncated = True
            break
        total += len(line)
        out.append(line)
    return "\n".join(out), truncated


def lines_between(transcript: Transcript, start: float, end: float) -> list[tuple[float, str]]:
    """取 ``[start, end)`` 时间范围内的字幕行（逐段看时给每段切字幕）。

    Args:
        transcript: 转写结果。
        start: 起始秒（含）。
        end: 结束秒（不含）。

    Returns:
        list[tuple[float, str]]: 这一段的字幕行。
    """
    return [(ts, text) for ts, text in transcript.lines if start <= ts < end]


def timed_text(transcript: Transcript, max_chars: int = 12000) -> str:
    """把字幕/转写压成带时间锚的文本（一次看完时用）。

    Args:
        transcript: 转写结果。
        max_chars: 字数上限。

    Returns:
        str: 带时间锚的文本；没有逐句时间时退回纯文本。
    """
    if not transcript.lines:
        return transcript.text[:max_chars]
    text, _truncated = format_lines(transcript.lines, max_chars)
    return text or transcript.text[:max_chars]


def brief_lines(transcript: Transcript, max_lines: int = 40) -> str:
    """把转写压成带时间戳的短列表（详细模式用）。

    Args:
        transcript: 转写结果。
        max_lines: 最多保留多少句。

    Returns:
        str: 形如「02:15 那里讲了…」的多行文本。
    """
    if not transcript.lines:
        return ""
    out: list[str] = []
    step = max(1, len(transcript.lines) // max_lines)
    for i in range(0, len(transcript.lines), step):
        ts, text = transcript.lines[i]
        total = int(ts)
        out.append(f"{total // 60:02d}:{total % 60:02d} {text}")
        if len(out) >= max_lines:
            break
    return "\n".join(out)
