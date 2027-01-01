# -*- coding: utf-8 -*-
"""变化量打分 + 挑帧 + 打时间戳。

## 这是整个插件唯一有技术风险的地方

均匀抽帧是浪费：一个 5 分钟视频里可能有 3 分钟是静止画面（PPT、对着人脸讲话），
均匀抽 8 帧会有 5 帧长得一模一样，白白烧 token。

**核心思想（从 dsh 的 see-now 学的）**：先按 1fps 把全片扫成小图，
算相邻帧的"变化量"，只在变化大的地方取高清帧。

## 每帧两个指纹

1. **dHash（64 bit）** —— 结构变化。缩到 9x8 灰度，逐像素比较相邻大小关系。
   镜头切换、物体移动、人物进出画面，都会让汉明距离飙升。
2. **颜色网格（4x4 RGB 均值）** —— 色调变化。白天→夜晚、室内→室外、
   冷色→暖色，这类变化 dHash 抓不住（结构可能没变），但颜色网格能。

加权求和：`0.75 * dhash + 0.25 * color`。
结构比颜色重要，但颜色能补上"换场景"这种结构没变的情况。

## 三个必须处理的边界

- **静止视频**（PPT、聊天记录录屏）：变化分全线接近 0 → 退化成均匀抽帧，
  否则 8 帧全挤在同一秒。
- **镜头快切**（MV、剪辑）：峰值太多 → `min_gap` 强制分散，
  避免 8 帧全在一个镜头里。
- **首尾帧必选**：开头和结尾永远有信息（开场白、结论）。
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Sequence

try:
    from PIL import Image, ImageDraw, ImageFont
except Exception:  # noqa: BLE001
    Image = None  # type: ignore
    ImageDraw = None  # type: ignore
    ImageFont = None  # type: ignore

#: dHash 的缩略尺寸（9x8 → 8x8=64 bit）
_DHASH_SIZE = (9, 8)

#: 颜色网格的边长（4x4 = 16 个色块）
_COLOR_GRID = 4

#: 变化分低于这个值就认为"整片都是静止的"
_STATIC_THRESHOLD = 0.012


@dataclass
class FrameScore:
    """一帧的变化量打分。

    Attributes:
        index: 帧序号（从 0 开始）。
        timestamp: 该帧对应的秒数。
        score: 变化分（0~1，越大变化越剧烈）。
        dhash: 结构分。
        color: 颜色分。
    """

    index: int
    timestamp: float
    score: float
    dhash: float
    color: float
    blank: bool = False


def _load_gray(path: Path) -> "Image.Image | None":
    """读图并转灰度缩略图（算 dHash 用）。

    Args:
        path: 图片路径。

    Returns:
        灰度缩略图；读失败返回 None。
    """
    if Image is None:
        return None
    try:
        with Image.open(path) as img:
            return img.convert("L").resize(_DHASH_SIZE, Image.Resampling.LANCZOS)
    except Exception:  # noqa: BLE001
        return None


def dhash_bits(img: "Image.Image") -> int:
    """算 dHash 指纹。

    做法：缩到 9x8 灰度，逐行比较相邻像素，左边比右边亮记 1。
    一共 8x8 = 64 个 bit。

    Args:
        img: 9x8 的灰度图。

    Returns:
        int: 64 bit 指纹。
    """
    pixels = list(img.getdata())
    width, height = img.size
    bits = 0
    bit_index = 0
    for row in range(height):
        base = row * width
        for col in range(width - 1):
            left = pixels[base + col]
            right = pixels[base + col + 1]
            if left > right:
                bits |= 1 << bit_index
            bit_index += 1
    return bits


def color_grid(path: Path) -> list[tuple[int, int, int]]:
    """算 4x4 的颜色网格（每个格子的 RGB 均值）。

    Args:
        path: 图片路径。

    Returns:
        list[tuple[int, int, int]]: 16 个 RGB 三元组；失败返回空列表。
    """
    if Image is None:
        return []
    try:
        with Image.open(path) as img:
            small = img.convert("RGB").resize((_COLOR_GRID, _COLOR_GRID), Image.Resampling.BOX)
            return [(r, g, b) for (r, g, b) in small.getdata()]
    except Exception:  # noqa: BLE001
        return []


def _color_distance(a: Sequence[tuple[int, int, int]], b: Sequence[tuple[int, int, int]]) -> float:
    """两个颜色网格的距离，归一化到 0~1。

    Args:
        a: 网格 A。
        b: 网格 B。

    Returns:
        float: 0 表示完全一样，1 表示黑白对调。
    """
    if not a or not b or len(a) != len(b):
        return 0.0
    total = 0.0
    for (r1, g1, b1), (r2, g2, b2) in zip(a, b):
        total += abs(r1 - r2) + abs(g1 - g2) + abs(b1 - b2)
    # 每格最大差 255*3，共 len(a) 格
    return min(1.0, total / (255.0 * 3.0 * len(a)))


def is_blank(path: Path, threshold: float = 8.0) -> bool:
    """判断这一帧是不是纯色/黑屏/片头空白。

    **为什么需要**：真实视频开场常有 1~2 秒黑屏或纯色片头。
    首帧被强制选中，结果 8 帧里有一张全黑——纯浪费 token，
    模型还会说「开场是一片黑」。实测 BV1GJ411x7h7 第 1 帧就是全黑。

    判据：缩到 32x32 后算灰度标准差。纯色画面标准差接近 0。

    Args:
        path: 图片路径。
        threshold: 标准差阈值，低于它判为空白。

    Returns:
        bool: 空白返回 True；读不了也返回 True（当它没用）。
    """
    if Image is None:
        return False
    try:
        with Image.open(path) as img:
            gray = img.convert("L").resize((32, 32), Image.Resampling.BOX)
            pixels = list(gray.getdata())
    except Exception:  # noqa: BLE001
        return True
    if not pixels:
        return True
    mean = sum(pixels) / len(pixels)
    variance = sum((p - mean) ** 2 for p in pixels) / len(pixels)
    return (variance ** 0.5) < threshold


def score_frames(paths: Sequence[Path], fps: float = 1.0) -> list[FrameScore]:
    """对全片缩略图算相邻变化量。

    Args:
        paths: 按时间排序的缩略图路径。
        fps: 扫描帧率，用来把序号换成秒数。

    Returns:
        list[FrameScore]: 每帧的打分；第 0 帧的分数恒为 0（没有前一张可比）。
    """
    if not paths:
        return []

    out: list[FrameScore] = []
    prev_hash: int | None = None
    prev_grid: list[tuple[int, int, int]] = []

    for index, path in enumerate(paths):
        gray = _load_gray(path)
        grid = color_grid(path)

        blank = is_blank(path)
        if gray is None or index == 0 or prev_hash is None:
            out.append(FrameScore(index, index / fps, 0.0, 0.0, 0.0, blank))
            if gray is not None:
                prev_hash = dhash_bits(gray)
            prev_grid = grid
            continue

        current_hash = dhash_bits(gray)
        # 汉明距离 / 64 = 结构变化比例
        dhash_score = bin(prev_hash ^ current_hash).count("1") / 64.0
        color_score = _color_distance(prev_grid, grid)
        combined = 0.75 * dhash_score + 0.25 * color_score

        out.append(FrameScore(index, index / fps, combined, dhash_score, color_score, blank))
        prev_hash = current_hash
        prev_grid = grid

    return out


def pick_frames(
    scores: Sequence[FrameScore],
    count: int,
    min_gap: int = 1,
) -> list[FrameScore]:
    """从变化曲线里挑 count 个时刻。

    规则：
    1. 首帧和末帧必选（开场白、结论）；
    2. 剩下的按分数从高到低取，但相邻选中帧至少隔 `min_gap` 帧；
    3. 分数全线低于阈值（静止视频）→ 退化成均匀抽帧。

    Args:
        scores: 打分结果。
        count: 想要几帧。
        min_gap: 相邻选中帧的最小间隔（帧数）。

    Returns:
        list[FrameScore]: 按时间排序的选中帧。
    """
    if not scores:
        return []

    total = len(scores)
    count = max(1, min(count, total))
    if count == 1:
        return [scores[0]]

    gap = max(1, int(min_gap))

    # 静止视频：退化成均匀抽帧
    peak = max(s.score for s in scores)
    if peak < _STATIC_THRESHOLD:
        step = (total - 1) / (count - 1) if count > 1 else 0
        picked: list[FrameScore] = []
        for i in range(count):
            idx = int(round(i * step))
            idx = max(0, min(total - 1, idx))
            if not picked or picked[-1].index != idx:
                picked.append(scores[idx])
        return picked

    # 首尾必选，但**空白帧除外**（黑屏开场、纯色片头）。
    # 选不到有效首帧就往后找第一个非空白帧。
    first = 0
    for i in range(min(total, 10)):
        if not getattr(scores[i], "blank", False):
            first = i
            break
    last = total - 1
    for i in range(total - 1, max(first, total - 11), -1):
        if not getattr(scores[i], "blank", False):
            last = i
            break
    chosen: dict[int, FrameScore] = {first: scores[first], last: scores[last]}

    # 剩余名额按分数降序填
    ranked = sorted(scores[1:-1], key=lambda s: s.score, reverse=True)
    for candidate in ranked:
        if len(chosen) >= count:
            break
        if any(abs(candidate.index - picked.index) < gap for picked in chosen.values()):
            continue
        chosen[candidate.index] = candidate

    # 名额没填满（间隔约束太严）→ 放宽 gap 再来一轮
    if len(chosen) < count:
        for candidate in ranked:
            if len(chosen) >= count:
                break
            if candidate.index in chosen:
                continue
            chosen[candidate.index] = candidate

    return [chosen[key] for key in sorted(chosen)]


def plan_timestamps(
    scores: Sequence[FrameScore],
    count: int,
    duration: float,
    min_gap_ratio: float = 0.5,
) -> list[tuple[float, int]]:
    """挑帧并换算成时间戳（供 range 请求取高清帧用）。

    Args:
        scores: 打分结果。
        count: 想要几帧。
        duration: 视频总时长（秒）。
        min_gap_ratio: 相邻帧最小间隔占"平均间隔"的比例。

    Returns:
        list[tuple[float, int]]: `(秒数, 原始帧序号)`，按时间排序。
    """
    if not scores:
        return []
    total = len(scores)
    avg_gap = total / max(1, count)
    gap = max(1, int(avg_gap * max(0.0, min_gap_ratio)))

    picked = pick_frames(scores, count, gap)
    out: list[tuple[float, int]] = []
    for item in picked:
        ts = item.timestamp
        if duration > 0:
            ts = min(ts, max(0.0, duration - 0.5))
        out.append((round(ts, 3), item.index))
    return out


def _load_font(size: int) -> "ImageFont.ImageFont | None":
    """找一个能显示数字的字体（只需要数字和冒号，不用中文字体）。

    Args:
        size: 字号。

    Returns:
        字体对象；拿不到返回 None（调用方用默认字体）。
    """
    if ImageFont is None:
        return None
    for name in ("arial.ttf", "DejaVuSans.ttf", "segoeui.ttf"):
        try:
            return ImageFont.truetype(name, size)
        except Exception:  # noqa: BLE001
            continue
    try:
        return ImageFont.load_default()
    except Exception:  # noqa: BLE001
        return None


def _fmt_ts(seconds: float) -> str:
    """把秒数格式化成 mm:ss。

    Args:
        seconds: 秒数。

    Returns:
        str: 形如 `02:15`。
    """
    total = max(0, int(seconds))
    return f"{total // 60:02d}:{total % 60:02d}"


def stamp(path: Path, order: int, timestamp: float) -> bool:
    """在帧左上角烧上序号 + 时间戳（原地修改）。

    **为什么必须打标**：模型拿到 8 张没标记的图，只会说"某个画面里…"；
    打了序号才会说"第 3 个画面里…"，才可能对上时间戳说"02:15 那里"。

    Args:
        path: 图片路径。
        order: 序号（从 1 开始）。
        timestamp: 该帧的秒数。

    Returns:
        bool: 成功返回 True。
    """
    if Image is None or ImageDraw is None:
        return False
    try:
        with Image.open(path) as img:
            canvas = img.convert("RGB")
            draw = ImageDraw.Draw(canvas)
            label = f"#{order}  {_fmt_ts(timestamp)}"
            font = _load_font(max(14, canvas.width // 22))
            # 先画半透明黑底，保证任何画面上都看得清
            try:
                bbox = draw.textbbox((0, 0), label, font=font)
                tw, th = bbox[2] - bbox[0], bbox[3] - bbox[1]
            except Exception:  # noqa: BLE001
                tw, th = len(label) * 8, 16
            pad = 6
            draw.rectangle([0, 0, tw + pad * 2, th + pad * 2], fill=(0, 0, 0))
            draw.text((pad, pad), label, fill=(255, 255, 255), font=font)
            canvas.save(path, format="JPEG", quality=90)
        return True
    except Exception:  # noqa: BLE001
        return False


def build_sheet(paths: Sequence[Path], out_path: Path, cols: int = 3) -> bool:
    """把多帧拼成一张宫格图（`layout = "sheet"` 时用）。

    Args:
        paths: 帧路径（已打过标）。
        out_path: 输出路径。
        cols: 列数。

    Returns:
        bool: 成功返回 True。
    """
    if Image is None or not paths:
        return False
    try:
        images = []
        for path in paths:
            with Image.open(path) as img:
                images.append(img.convert("RGB").copy())
        if not images:
            return False
        cell_w = max(img.width for img in images)
        cell_h = max(img.height for img in images)
        rows = (len(images) + cols - 1) // cols
        sheet = Image.new("RGB", (cell_w * cols, cell_h * rows), (16, 16, 16))
        for i, img in enumerate(images):
            x = (i % cols) * cell_w
            y = (i // cols) * cell_h
            sheet.paste(img, (x, y))
        out_path.parent.mkdir(parents=True, exist_ok=True)
        sheet.save(out_path, format="JPEG", quality=88)
        return True
    except Exception:  # noqa: BLE001
        return False


def to_base64(path: Path | str) -> str:
    """把图片转成 base64（送 vlm 用）。

    Args:
        path: 图片路径（Path 或 str；听歌频谱图传进来的是 str）。

    Returns:
        str: base64 字符串；失败返回空串。
    """
    import base64

    try:
        # 2027-01-01（v0.8.7）：原来直接 path.read_bytes()，听歌频谱图传的是 str
        # 会 AttributeError 被吞成空串；v0.8.5 的严格校验随后让所有带频谱图的歌都失败。
        return base64.b64encode(Path(path).read_bytes()).decode("ascii")
    except Exception:  # noqa: BLE001
        return ""
