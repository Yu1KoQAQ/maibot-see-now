# -*- coding: utf-8 -*-
"""本地声学分析 + 对数频谱图：给「纯音乐 / 无歌词」的歌一点真正来自音轨的听感依据。

设计取舍（2026-12-31）：
- 不依赖 librosa / essentia：宿主环境只有 numpy + scipy，就用它们做 STFT、能量曲线、
  频谱质心、频段占比、节拍估计、调性估计；
- 频谱图直接用 ffmpeg 的 showspectrumpic（对数频率、magma 配色、带 dBFS 图例）出 JPEG，
  交给现有 vlm 任务看；矩阵计算与 ffmpeg 调用都是同步阻塞的，调用方要用 asyncio.to_thread；
- 这些数值都是**估计**：节拍/调性只是给模型一个「听起来大概这样」的抓手，
  提示词里会写明别把参数当结论、更不要对用户报参数表；
- 子进程沿用红线清单的三件套（stdin=DEVNULL + CREATE_NO_WINDOW + STARTUPINFO）。
"""
from __future__ import annotations

import math
import os
import subprocess
import sys
import warnings
from pathlib import Path
from typing import Any

import numpy as np

SR = 16000
NPERSEG = 1024
HOP = 256
MAX_ANALYZE_SECONDS = 300.0
DECODE_TIMEOUT = 120.0
SPECTROGRAM_TIMEOUT = 120.0

_NOTE_NAMES = ["C", "C#", "D", "D#", "E", "F", "F#", "G", "G#", "A", "A#", "B"]
# Krumhansl-Kessler 调性轮廓
_MAJOR_PROFILE = np.array([6.35, 2.23, 3.48, 2.33, 4.38, 4.09, 2.52, 5.19, 2.39, 3.66, 2.29, 2.88])
_MINOR_PROFILE = np.array([6.33, 2.68, 3.52, 5.38, 2.60, 3.53, 2.54, 4.75, 3.98, 2.69, 3.34, 3.17])


class AcousticError(Exception):
    """音轨解码 / 声学分析 / 频谱图生成失败。"""


def _hidden_startupinfo() -> Any:
    """Windows：隐藏子进程窗口的 STARTUPINFO；非 Windows 返回 None。"""
    if sys.platform != "win32":
        return None
    info = subprocess.STARTUPINFO()
    info.dwFlags |= subprocess.STARTF_USESHOWWINDOW
    info.wShowWindow = getattr(subprocess, "SW_HIDE", 0)
    return info


def _subprocess_kwargs() -> dict[str, Any]:
    kw: dict[str, Any] = {"stdin": subprocess.DEVNULL}
    if sys.platform == "win32":
        kw["creationflags"] = getattr(subprocess, "CREATE_NO_WINDOW", 0)
        si = _hidden_startupinfo()
        if si is not None:
            kw["startupinfo"] = si
    return kw


def decode_pcm(
    audio_path: str, ffmpeg: str, *, sr: int = SR, max_seconds: float = MAX_ANALYZE_SECONDS,
    timeout: float = DECODE_TIMEOUT,
) -> np.ndarray:
    """用 ffmpeg 把任意音频解成单声道 16-bit PCM → float32 波形（[-1, 1]）。"""
    if not ffmpeg or not str(ffmpeg).strip():
        raise AcousticError("没有可用的 ffmpeg")
    if not os.path.isfile(audio_path) or os.path.getsize(audio_path) <= 0:
        raise AcousticError("音轨文件不存在或为空")
    cmd = [
        str(ffmpeg), "-v", "error", "-nostdin", "-y",
        "-t", str(float(max_seconds)),
        "-i", str(audio_path),
        "-ac", "1", "-ar", str(int(sr)), "-f", "s16le", "-",
    ]
    try:
        proc = subprocess.run(
            cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=timeout, **_subprocess_kwargs()
        )
    except subprocess.TimeoutExpired as exc:
        raise AcousticError(f"音轨解码超时（{timeout:.0f}s）") from exc
    except OSError as exc:
        raise AcousticError(f"启动 ffmpeg 失败：{exc}") from exc
    if proc.returncode != 0:
        err = (proc.stderr or b"").decode("utf-8", "replace").strip().splitlines()
        raise AcousticError("音轨解码失败：" + (err[-1][:200] if err else f"ffmpeg exit {proc.returncode}"))
    raw = proc.stdout or b""
    if len(raw) < 2:
        raise AcousticError("音轨解码结果为空（可能不是有效音频流）")
    if len(raw) % 2:
        raw = raw[:-1]
    samples = np.frombuffer(raw, dtype="<i2").astype(np.float32) / 32768.0
    if samples.size < int(sr * 2):
        raise AcousticError("音轨太短（不足 2 秒），没法分析")
    return samples


def _fmt_mmss(seconds: float) -> str:
    sec = max(0, int(round(float(seconds))))
    return f"{sec // 60}:{sec % 60:02d}"


def analyze_samples(x: np.ndarray, sr: int = SR) -> dict[str, Any]:
    """纯函数：PCM 波形 → 客观声学特征字典。不碰网络/文件。"""
    from scipy import signal

    x = np.asarray(x, dtype=np.float64).reshape(-1)
    if x.size < sr * 2:
        raise AcousticError("音轨太短（不足 2 秒），没法分析")
    x = x - float(np.mean(x))
    duration = float(x.size) / float(sr)
    eps = 1e-12

    rms = float(np.sqrt(np.mean(x * x)))
    peak = float(np.max(np.abs(x)))
    rms_dbfs = 20.0 * math.log10(max(rms, eps))
    peak_dbfs = 20.0 * math.log10(max(peak, eps))
    crest_db = peak_dbfs - rms_dbfs

    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        f, t, z = signal.stft(
            x, fs=sr, window="hann", nperseg=NPERSEG, noverlap=NPERSEG - HOP,
            boundary=None, padded=False,
        )
    mag = np.abs(z).astype(np.float64)  # (freq_bins, frames)
    power = mag * mag
    n_frames = power.shape[1]
    if n_frames < 8:
        raise AcousticError("音轨有效帧太少，没法分析")

    # ---- 响度走势：等分 8 段，相对最响一段的百分比 ----
    n_seg = 8
    edges = np.linspace(0, n_frames, n_seg + 1).astype(int)
    seg_energy = []
    for i in range(n_seg):
        a, b = int(edges[i]), int(edges[i + 1])
        seg_energy.append(float(power[:, a:b].mean()) if b > a else 0.0)
    seg_max = max(seg_energy) or eps
    curve = [int(round(100.0 * e / seg_max)) for e in seg_energy]
    peak_idx = int(np.argmax(seg_energy))
    peak_time = duration * (peak_idx + 0.5) / n_seg
    lo, hi = min(curve), max(curve)

    # ---- 动态范围：帧能量的 95 与 10 分位之差 ----
    frame_e = power.sum(axis=0)
    p95 = float(np.percentile(frame_e, 95))
    p10 = float(np.percentile(frame_e, 10))
    dyn_db = 10.0 * math.log10(max(p95, eps) / max(p10, eps))

    # ---- 节拍估计：频谱通量自相关，搜索 50~190 BPM ----
    flux = np.maximum(0.0, np.diff(mag, axis=1)).sum(axis=0)
    flux = flux - float(np.mean(flux))
    fps = float(sr) / float(HOP)
    bpm = 0.0
    beat_strength = 0.0
    try:
        ac = np.correlate(flux, flux, mode="full")[flux.size - 1:]
        if ac[0] > eps and flux.size > 64:
            ac = ac / ac[0]
            lag_min = max(1, int(round(fps * 60.0 / 190.0)))
            lag_max = min(ac.size - 2, int(round(fps * 60.0 / 50.0)))
            if lag_max > lag_min + 1:
                seg = ac[lag_min:lag_max + 1]
                best = int(np.argmax(seg))
                lag = lag_min + best
                beat_strength = float(ac[lag])
                # 抛物线插值细化
                if 0 < lag < ac.size - 1:
                    a0, a1, a2 = float(ac[lag - 1]), float(ac[lag]), float(ac[lag + 1])
                    denom = a0 - 2.0 * a1 + a2
                    if abs(denom) > 1e-9:
                        lag = lag + 0.5 * (a0 - a2) / denom
                if lag > 0:
                    bpm = 60.0 * fps / float(lag)
    except Exception:  # noqa: BLE001 - 节拍估不出来不影响其余特征
        bpm = 0.0
        beat_strength = 0.0

    # ---- 频谱质心 / 频段占比 ----
    fsum = mag.sum(axis=0) + eps
    centroids = (f[:, None] * mag).sum(axis=0) / fsum
    centroid_hz = float(np.median(centroids))
    psum = power.sum(axis=1)  # 每个频点的总功率
    total_p = float(psum.sum()) or eps
    lo_mask = (f >= 20.0) & (f < 250.0)
    mid_mask = (f >= 250.0) & (f < 2000.0)
    hi_mask = (f >= 2000.0) & (f <= 8000.0)
    bass_ratio = float(psum[lo_mask].sum()) / total_p
    mid_ratio = float(psum[mid_mask].sum()) / total_p
    high_ratio = float(psum[hi_mask].sum()) / total_p

    # ---- 调性估计：谱功率映射到 12 半音类（chroma），与 K-K 大小调轮廓相关 ----
    chroma = np.zeros(12, dtype=np.float64)
    key_text = ""
    key_conf = ""
    valid = (f >= 55.0) & (f <= 2000.0)
    if np.any(valid):
        midi = 69.0 + 12.0 * np.log2(f[valid] / 440.0)
        pcs = np.mod(np.round(midi).astype(int), 12)
        pvalid = psum[valid]
        for pc in range(12):
            chroma[pc] = float(pvalid[pcs == pc].sum())
        if float(chroma.sum()) > eps:
            c = chroma - float(np.mean(chroma))
            cn = float(np.sqrt(np.sum(c * c))) or eps
            scores: list[tuple[float, int, str]] = []
            for root in range(12):
                for mode, prof in (("大调", _MAJOR_PROFILE), ("小调", _MINOR_PROFILE)):
                    tpl = np.roll(prof, root)
                    tpl = tpl - float(np.mean(tpl))
                    tn = float(np.sqrt(np.sum(tpl * tpl))) or eps
                    scores.append((float(np.sum(c * tpl)) / (cn * tn), root, mode))
            scores.sort(key=lambda s: s[0], reverse=True)
            best_score, best_root, best_mode = scores[0]
            second_score = scores[1][0]
            gap = best_score - second_score
            if best_score >= 0.45:
                key_text = f"{_NOTE_NAMES[best_root]} {best_mode}"
                key_conf = "较明确" if (gap >= 0.08 and best_score >= 0.6) else ("仅供参考" if gap >= 0.03 else "偏模糊，仅供参考")

    return {
        "duration": duration,
        "rms_dbfs": rms_dbfs,
        "peak_dbfs": peak_dbfs,
        "crest_db": crest_db,
        "dyn_db": dyn_db,
        "seg_curve": curve,
        "seg_max": seg_max,
        "peak_idx": peak_idx,
        "peak_time": peak_time,
        "curve_lo": lo,
        "curve_hi": hi,
        "bpm": bpm,
        "beat_strength": beat_strength,
        "centroid_hz": centroid_hz,
        "bass_ratio": bass_ratio,
        "mid_ratio": mid_ratio,
        "high_ratio": high_ratio,
        "key_text": key_text,
        "key_conf": key_conf,
    }


def format_report(f: dict[str, Any]) -> str:
    """把特征字典写成给模型看的几行中文参考（不直接给他报数）。"""
    dur = float(f.get("duration") or 0.0)
    lines: list[str] = ["【本地声学分析（从音轨算出来的参考，不是歌词；数值都是估算）】"]
    truncated = bool(f.get("truncated"))
    if truncated:
        lines.append(
            f"- 音频时长：只分析了前 {_fmt_mmss(dur)}（原曲更长，后面没听）；以下走势只代表这一段，别说成整首"
        )
    else:
        lines.append(f"- 音频时长：约 {_fmt_mmss(dur)}")
    rms = float(f.get("rms_dbfs") or -99.0)
    dyn = float(f.get("dyn_db") or 0.0)
    lines.append(f"- 整体响度：均方根约 {rms:.1f} dBFS；动态起伏约 {dyn:.1f} dB（{'起伏很大' if dyn >= 18 else ('有一定起伏' if dyn >= 10 else '比较平稳')}）")
    curve = f.get("seg_curve") or []
    if curve:
        scope_txt = "所分析片段等分 8 段" if truncated else "全曲等分 8 段"
        lines.append(f"- 响度走势（{scope_txt}，相对最响一段的百分比）：{' → '.join(str(x) for x in curve)}")
        peak_time = float(f.get("peak_time") or 0.0)
        lo = int(f.get("curve_lo") or 0)
        hi = int(f.get("curve_hi") or 0)
        if hi - lo <= 18:
            shape = "全程能量比较均匀，没有明显的大起大落"
        else:
            parts = []
            first = int(curve[0])
            last = int(curve[-1])
            if first <= 55:
                parts.append("开头偏轻、像是慢慢铺开")
            elif first >= 85:
                parts.append("一上来就很满")
            if last <= 55 and int(f.get("peak_idx") or 0) < len(curve) - 2:
                parts.append("结尾收下来")
            parts.append(f"最强的一段大约在 {_fmt_mmss(peak_time)} 附近")
            shape = "，".join(parts)
        lines.append(f"- 能量起伏：{shape}")
    bpm = float(f.get("bpm") or 0.0)
    strength = float(f.get("beat_strength") or 0.0)
    if bpm > 0 and strength >= 0.08:
        conf = "节奏感较明确" if strength >= 0.25 else "有节拍感但不算很强"
        lines.append(f"- 节拍估计：约 {int(round(bpm))} BPM（{conf}）")
    else:
        lines.append("- 节拍估计：没有明显稳定的鼓点/节拍，可能是自由速度或氛围型")
    key_text = str(f.get("key_text") or "")
    key_conf = str(f.get("key_conf") or "")
    if key_text:
        lines.append(f"- 调性估计：约 {key_text}（{key_conf}）")
    else:
        lines.append("- 调性估计：调性中心不太明显")
    centroid = float(f.get("centroid_hz") or 0.0)
    bright = "偏暗、偏低沉"
    if centroid >= 2200:
        bright = "偏亮、清亮"
    elif centroid >= 1000:
        bright = "偏暖、亮度适中"
    bass = float(f.get("bass_ratio") or 0.0) * 100.0
    mid = float(f.get("mid_ratio") or 0.0) * 100.0
    high = float(f.get("high_ratio") or 0.0) * 100.0
    lines.append(
        f"- 音色：频谱重心约 {centroid:.0f} Hz（{bright}）；低/中/高频能量大致占 {bass:.0f}% / {mid:.0f}% / {high:.0f}%"
    )
    return "\n".join(lines)


def make_spectrogram(audio_path: str, ffmpeg: str, out_jpg: str, *, timeout: float = SPECTROGRAM_TIMEOUT) -> str:
    """用 ffmpeg showspectrumpic 生成带图例的对数频谱图（JPEG）。返回输出路径。"""
    if not ffmpeg or not str(ffmpeg).strip():
        raise AcousticError("没有可用的 ffmpeg")
    out_dir = os.path.dirname(os.path.abspath(out_jpg))
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
    filt = (
        "showspectrumpic=s=1024x512:legend=1:scale=log:color=magma:win_func=hann"
    )
    cmd = [
        str(ffmpeg), "-v", "error", "-nostdin", "-y",
        "-t", str(float(MAX_ANALYZE_SECONDS)),
        "-i", str(audio_path),
        "-lavfi", filt, "-frames:v", "1", "-q:v", "3", str(out_jpg),
    ]
    try:
        proc = subprocess.run(
            cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=timeout, **_subprocess_kwargs()
        )
    except subprocess.TimeoutExpired as exc:
        raise AcousticError(f"频谱图生成超时（{timeout:.0f}s）") from exc
    except OSError as exc:
        raise AcousticError(f"启动 ffmpeg 失败：{exc}") from exc
    if proc.returncode != 0 or not os.path.isfile(out_jpg) or os.path.getsize(out_jpg) < 1000:
        err = (proc.stderr or b"").decode("utf-8", "replace").strip().splitlines()
        raise AcousticError("频谱图生成失败：" + (err[-1][:200] if err else f"ffmpeg exit {proc.returncode}"))
    return out_jpg


def analyze_audio_file(
    audio_path: str, ffmpeg: str, out_jpg: str = "",
) -> tuple[dict[str, Any], str, str]:
    """一站式：解码 → 声学特征 → 写成文字 + 生成频谱图。

    返回 (features_dict, report_text, spectrogram_path)。频谱图失败不影响特征（路径为空串）。
    """
    samples = decode_pcm(audio_path, ffmpeg)
    feat = analyze_samples(samples)
    # 2026-12-31 修：decode_pcm 只取前 MAX_ANALYZE_SECONDS。满额就说明原曲可能更长，
    # 报告必须写明只分析了这一段，不能把前 5 分钟说成「全曲」。
    feat["truncated"] = bool(samples.size >= int(MAX_ANALYZE_SECONDS * SR) - 1)
    report = format_report(feat)
    spec_path = ""
    if out_jpg:
        try:
            spec_path = make_spectrogram(audio_path, ffmpeg, out_jpg)
        except AcousticError:
            spec_path = ""
    return feat, report, spec_path
