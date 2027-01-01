# -*- coding: utf-8 -*-
"""视觉调用：把帧 + 转写 + 元信息喂给模型，换回一段能接话的话。

## 两条路（2026-12-02 重构）

1. **一次看完**（短视频 / quick 档）：所有帧 + 全文字幕 → 一次调用 → `build_prompt`。
2. **逐段看**（长视频 / standard、deep 档）：
   - 每段一次 `build_chunk_prompt`：这一段的字幕 + 这一段的帧 → 写这段的「观看笔记」；
   - 最后一次 `build_summary_prompt`：全部笔记 + 评论 → 汇总成她要说的话。

为什么要分段：一次调用只能塞 1.2 万字，2 小时视频的字幕有 3 万多，
不分段她只读了前 40 分钟；而且 8 帧分到 2 小时里，15 分钟才一帧。
分段后每一段都有自己的一份字幕和 16 帧，字幕全读、画面密度高 60 倍。

## 两个刻意的取舍

1. **一次请求看多帧**，不是每帧调一次。图片 token 一样，但每次请求都要
   重复付一遍系统提示词和对话开销。
2. **只输出自然语言**，不输出 JSON。JSON 的引号键名括号都要花 token，
   而调用方只需要一段能读的话。

## 提示词的核心

模型很容易写成「画面里有个人在讲话」——那是废话。
要求它说内容：讲了什么、凭什么、有什么问题。
所以提示词里写死了「不要用视频中/画面显示这类旁观者措辞」。
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Sequence

from frames import to_base64

#: 单帧图片 token 估算（512px JPEG）
TOKENS_PER_FRAME = 320

#: 一次请求的固定开销
REQUEST_OVERHEAD = 120

#: 一张 16 格拼图的 token 估算（按 16 帧算，偏保守）
TOKENS_PER_SHEET = 16 * TOKENS_PER_FRAME

#: 主模型返回空文本时，依次换这些模型重试。
#:
#: ⚠️ 为什么需要：`vlm` 任务里 deepseek-flash 排第一，它是**思考型**模型，
#: 遇到「看 16 张拼图写一段笔记」这种任务会一直推理到预算耗尽，正文 0 字。
#: 实测 1 小时视频分 6 段，每一段都可能因此失败。
#: 加大 max_tokens 治不了根（4096 也不够），换模型才行。
MODEL_FALLBACKS: tuple[str, ...] = (
    "wb-auto-deepseek-v4.1-flash",
    "mimo-v2.6-flash",
    "wb-auto-glm-5.3-flash",
)

#: 旁观者措辞 / 影评腔 / 语气 三条铁律，一次看完和汇总都用
_STYLE_RULES = (
    "不要用「视频中」「画面显示」这类旁观者措辞，就像刚跟朋友聊起你看到的东西一样。",
    "⚠️ **不要给修改建议**。不要写「如果能…会更好」「应该更…」「略显不足」"
    "「稍显碎片化」这类影评人/创作者视角的话。你不是在评审，只是跟人说说自己的感受。"
    "说你自己的感受就行：哪里让你笑了、哪里让你走神、你联想到什么。",
    # 2026-12-31（v0.6.2）：只做正向引导，不再列禁词表（主人说提示词不要限得太死）。
    # 真碰上「看完了」这种汇报腔开头，由 plugin._strip_report_opener 在出站前轻轻摘掉。
    # 2026-12-31（v0.6.3）：v0.6.2 写成「第一句直接说最抓的画面」后 brief 只捡一个笑点说、
    # 不讲前因后果，主人反馈「看视频不够详细」。改回先讲清发生了什么，再说细节和感受。
    "就像刚看完顺手跟朋友聊起来一样：先把发生了什么讲清楚，再说最抓你的细节和你的感受。",
    "⚠️ **语气跟着内容走**。如果这个视频是伤感、感人、或情绪浓的，"
    "就用带感情的方式说，别用「讲述了…探讨了…展现了」这种论文腔。"
    "**先把那个让你有感觉的具体画面说出来**，再说你的感受——别一上来就总结主题。",
)


def persona_system_text(persona: dict[str, Any] | None) -> str:
    """把宿主当前人设卡拼成系统提示；拿不到或为空返回空串（回退默认口吻）。

    Args:
        persona: ``personality.get_current`` 的结果（name / personality / behavior_style / reply_style）。

    Returns:
        str: 系统提示文本；空串 = 不注入。
    """
    if not isinstance(persona, dict):
        return ""
    blocks: list[str] = []
    for key, title in (
        ("personality", "人格与身份"),
        ("behavior_style", "行为风格"),
        ("reply_style", "表达风格"),
    ):
        val = str(persona.get(key) or "").strip()
        if val:
            blocks.append(f"【{title}】\n{val}")
    if not blocks:
        return ""
    name = str(persona.get("name") or "").strip() or "她"
    return "\n".join([
        f"你是{name}，下面是你自己的人设。"
        "看完视频后那段话要用你的口吻讲给对方听，措辞和语气都要符合这个人设：",
        *blocks,
    ])


class VisionError(Exception):
    """视觉调用失败。"""


@dataclass
class VisionResult:
    """视觉调用结果。

    Attributes:
        text: 模型输出。
        frames: 送了几帧。
        tokens_estimate: token 估算。
        model: 实际使用的模型名。
        usage: 原始 usage 字段。
    """

    text: str = ""
    frames: int = 0
    tokens_estimate: int = 0
    model: str = ""
    usage: dict[str, Any] = field(default_factory=dict)

    def __add__(self, other: "VisionResult") -> "VisionResult":
        """合并多次调用的 token。

        Args:
            other: 另一次的结果。

        Returns:
            VisionResult: 两次调用 token 之和，文本取后者。
        """
        return VisionResult(
            text=other.text,
            frames=self.frames + other.frames,
            tokens_estimate=self.tokens_estimate + other.tokens_estimate,
            model=other.model or self.model,
            usage=other.usage or self.usage,
        )


def fmt_ts(seconds: float) -> str:
    """秒 → ``mm:ss``（超过 1 小时用 ``h:mm:ss``）。

    Args:
        seconds: 秒数。

    Returns:
        str: 形如 ``02:15`` / ``1:02:15``。
    """
    total = max(0, int(seconds))
    h, rem = divmod(total, 3600)
    m, s = divmod(rem, 60)
    return f"{h}:{m:02d}:{s:02d}" if h else f"{m:02d}:{s:02d}"


def _header(title: str, owner: str, duration: float, media_type: str = "video") -> str:
    """开头的元信息行。

    ⚠️ 不能写 `owner or 0`——owner 为空串时会输出「UP 主 0」。

    Args:
        title: 标题。
        owner: UP 主 / 作者。
        duration: 秒。
        media_type: video / note（抖音图文没有时长）。

    Returns:
        str: 一行。
    """
    if media_type == "note":
        return f"你在看一条图文作品（图片合集）：《{title}》，作者 {owner or '未知'}。"
    return f"你在看一个视频：《{title}》，UP 主 {owner or '未知'}，时长 {fmt_ts(duration)}。"


def _transcript_block(text: str, source: str, truncated: bool) -> list[str]:
    """字幕 / 转写正文块。

    Args:
        text: 带时间锚的文本。
        source: subtitle / asr / ai_summary / none。
        truncated: 是否只覆盖了一部分。

    Returns:
        list[str]: 若干行。
    """
    if source == "subtitle":
        source_desc = "视频的 CC 字幕"
    elif source == "ai_summary":
        source_desc = "视频的官方 AI 总结与章节要点（不是逐字稿，是平台提炼的内容要点）"
    else:
        source_desc = "视频的语音转写"
    parts = [
        f"下面是这段的{source_desc}，每行开头是它出现的时间，这是理解内容的主要依据：",
        "<<<",
        text.strip(),
        ">>>",
        "优先根据文字内容回答，画面只用来补充视觉细节（谁在讲、什么场景、演示了什么）。",
    ]
    if truncated:
        parts.append("⚠️ 上面这段文字**只覆盖了视频的一部分**（有截断）。被截掉的部分只能靠画面推断，说的时候要讲清。")
    return parts


def _comments_block(comments: Sequence[str]) -> list[str]:
    """评论区正文块。

    Args:
        comments: 热门评论（按点赞排序）。

    Returns:
        list[str]: 若干行；没评论返回空列表。
    """
    if not comments:
        return []
    parts = [
        "",
        "下面是这个视频的热门评论（按点赞排序），能补充视频本身没说到的信息：",
        "<<<",
    ]
    parts.extend(f"- {item}" for item in comments)
    parts.extend([
        ">>>",
        "**评论只当参考**：可以用它补充背景、印证你的判断，但别复述评论内容，"
        "也别让评论区带偏你的观点。如果评论和画面/字幕冲突，以画面为准。",
    ])
    return parts


def build_prompt(
    *,
    title: str,
    owner: str,
    duration: float,
    transcript: str,
    transcript_source: str,
    has_speech: bool,
    frame_count: int,
    transcript_truncated: bool = False,
    comments: Sequence[str] | None = None,
    style: str = "brief",
    include_timestamps: bool = False,
    max_chars: int = 300,
    persona_voice: bool = False,
    media_type: str = "video",
) -> str:
    """一次看完的指导语（短视频 / quick 档）。

    Args:
        title: 视频标题。
        owner: UP 主。
        duration: 时长（秒）。
        transcript: 字幕或转写全文。
        transcript_source: subtitle / asr / none。
        has_speech: 有没有人声。
        transcript_truncated: 文字是否被截断。
        frame_count: 送了几帧。
        comments: 热门评论。
        style: brief / detailed / deep。
        include_timestamps: 是否带时间戳。
        max_chars: 字数上限。
        persona_voice: 是否按人设卡口吻说（系统提示由调用方传给 describe）。
        media_type: video / note（抖音图文）。

    Returns:
        str: 指导语。
    """
    if media_type == "note":
        parts: list[str] = [
            _header(title, owner, duration, media_type=media_type),
            f"我给了你 {frame_count} 张这条图文作品里的图片（不是视频截图），按顺序看。",
        ]
    else:
        parts = [
            _header(title, owner, duration),
            f"我给了你 {frame_count} 张画面截图（可能是拼图），每张左上角烧了序号和时间戳。",
            "如果是 4×4 拼图，按从左到右、从上到下的顺序读，格子之间是连续的时间推进。",
        ]

    if transcript.strip():
        parts.extend(_transcript_block(transcript, transcript_source, transcript_truncated))
    elif has_speech:
        parts.append("这个视频有人在说话，但我没能拿到文字内容。请只根据画面推断，并明确说明这是从画面推测的。")
    else:
        parts.append("这个视频没有可用的文字内容。请只根据画面描述，不要编造对话内容。")

    parts.extend(_comments_block(comments or []))
    parts.extend(_style_rules(style, include_timestamps, max_chars, multi_segment=False))
    parts.extend(_STYLE_RULES)
    if persona_voice:
        parts.append(
            "⚠️ **用你自己的口吻说**：系统提示里给了你人设——按那个人设的说话方式、"
            "称呼和语气习惯来讲这个视频，像平时聊天一样。不要提「人设」「设定」这些词，"
            "也不要复述人设内容。"
        )
    parts.append(
        "长视频的拼图里，不同格子画面差异很大是正常的（换场景、换镜头），"
        "别把不同场景当成同一件事；先看整体走向，再挑一两个具体的说。"
    )
    parts.append("如果内容明显是纯音乐、无解说，就直接说这是一段什么样的音乐/画面，不要硬编内容。")
    return "\n".join(parts)


def build_chunk_prompt(
    *,
    title: str,
    owner: str,
    duration: float,
    index: int,
    total: int,
    start: float,
    end: float,
    transcript: str,
    transcript_source: str,
    has_speech: bool,
    frame_count: int,
    transcript_truncated: bool = False,
    notes_chars: int = 400,
    media_type: str = "video",
) -> str:
    """逐段看：给某一段写「观看笔记」的指导语。

    这一段只负责「记清楚」，不负责评价全片。
    要求引用原话、保留人名数字术语，是因为后面的汇总只能靠这些笔记。

    Args:
        title: 视频标题。
        owner: UP 主。
        duration: 全片时长（秒）。
        index: 第几段（从 1 开始）。
        total: 一共几段。
        start: 本段起始秒。
        end: 本段结束秒。
        transcript: 本段的字幕/转写（带时间锚）。
        transcript_source: subtitle / asr / none。
        has_speech: 全片有没有人声。
        frame_count: 本段送了几张图。
        transcript_truncated: 本段文字是否被截断。
        notes_chars: 笔记目标字数。

    Returns:
        str: 指导语。
    """
    parts: list[str] = [
        _header(title, owner, duration, media_type=media_type),
        f"现在看的是第 {index}/{total} 段，覆盖 {fmt_ts(start)} 到 {fmt_ts(end)}。",
        f"这一段有 {frame_count} 张画面截图（可能是拼图），每张左上角烧了序号和它**在全片里**的时间戳。",
        "如果是 4×4 拼图，按从左到右、从上到下的顺序读，格子之间是连续的时间推进。",
        "",
    ]

    if transcript.strip():
        parts.extend(_transcript_block(transcript, transcript_source, transcript_truncated))
    elif has_speech:
        parts.append("这一段没有拿到文字内容（字幕或转写没覆盖到这里），只能看画面。")
    else:
        parts.append("这一段没有可用的文字内容。请只根据画面记录，不要编造对话内容。")
    parts.append("")

    parts.append("请写这一段的**观看笔记**，要求：")
    parts.append(
        "1. 按顺序记这一段讲了什么：每个要点一两句，关键的原话直接逐字引用，"
        "人名、数字、术语、例子都要保留，别概括成「讲了几个方面」；"
    )
    parts.append(
        "2. 画面里有价值的细节：演示了什么、出现了什么图表或文字、场景有没有切换、谁在出镜；"
    )
    parts.append("3. 最后一句记这一段停在哪（为下一段衔接）。")
    parts.append(f"笔记控制在 {notes_chars} 字左右，用短句，不要客套。")
    parts.append(
        "不要评价整个视频，不要写「本视频讲述了」这种总括——你只负责这一段。"
        "不要给修改建议，不要用「视频中」「画面显示」这类旁观者措辞。"
        "AI 字幕常有错别字，按上下文理解，别照抄错字。"
    )
    return "\n".join(parts)


def _style_rules(style: str, include_timestamps: bool, max_chars: int, multi_segment: bool) -> list[str]:
    """按风格给出输出要求。

    Args:
        style: brief / detailed / deep。
        include_timestamps: 是否带时间戳。
        max_chars: 字数上限（brief 用）。
        multi_segment: 是否逐段看的（长视频）。brief 在长视频下放宽到三五句。

    Returns:
        list[str]: 若干行。
    """
    rules: list[str] = []
    if style == "deep":
        rules.append(
            "请按这个结构说：\n"
            "1) 先用两三句说清这个视频是什么、讲了什么；\n"
            "2) 再按时间分段细说：开头 / 中段 / 结尾各发生了什么"
            "（用时间戳定位，比如「02:15 那里」）；\n"
            "3) 引用至少三处你听到的原话（逐字引，不要改写）；\n"
            "4) 如果评论区有补充信息，单独说一段「评论区在聊什么」；\n"
            "5) 最后是你自己的整体感受。"
        )
        rules.append("每一部分都要有具体内容，别用「讲了几个方面」这种空话带过。")
    elif style == "detailed":
        rules.append(
            "请输出分点复述：3~6 个要点，每点一句话，"
            + ("并在每点前面标上对应的时间戳（如 02:15）。" if include_timestamps else "不用标时间戳。")
        )
        rules.append("不要写开场白和总结句，直接给要点。")
    elif multi_segment:
        # 2026-12-31（v0.6.3）：恢复「从头到尾讲清楚」，并放宽到五到八句；之前只让说最想说的，
        # 模型只挑一两个片段，细节丢太多。
        rules.append(
            "请用五到八句话把整个视频从头到尾的走向说清楚：开头讲了什么、中间怎么推进、"
            "转折或高潮在哪、结尾落到哪；中间带上两三处具体的画面或原话，"
            "最后一句说你自己整体的感受。"
            f"总字数不超过 {max_chars * 2} 字。"
        )
    else:
        # 2026-12-31（v0.6.3）：brief 也要先交代视频讲了什么/发生了什么，再补具体细节，最后才是感受。
        # 只让「说感受/说最抓的画面」会让模型跳过剧情，只剩一个笑点。
        rules.append(
            "请用四五句话把视频说清楚：第一句说清它讲了什么、发生了什么；"
            "第二句补充具体的画面、动作或原话；第三句说它哪里有意思或打动你；"
            "最后一句说你自己的感受或联想。说得具体些，"
            f"总字数不超过 {max_chars} 字。"
        )
    return rules


def build_summary_prompt(
    *,
    title: str,
    owner: str,
    duration: float,
    notes: Sequence[tuple[float, float, str]],
    comments: Sequence[str] | None = None,
    style: str = "brief",
    include_timestamps: bool = False,
    max_chars: int = 300,
    ask: str = "",
    unread: Sequence[tuple[float, float]] | None = None,
    persona_voice: bool = False,
) -> str:
    """逐段看：汇总全部笔记的指导语。

    Args:
        title: 视频标题。
        owner: UP 主。
        duration: 时长（秒）。
        notes: 每段笔记 ``(起始秒, 结束秒, 笔记文本)``，按时间顺序。
        comments: 热门评论。
        style: brief / detailed / deep。
        include_timestamps: 是否带时间戳。
        max_chars: 字数上限。
        ask: 用户的具体问题。
        persona_voice: 是否按人设卡口吻说（系统提示由调用方传给 describe）。
        unread: 没看到的区间 ``(起始秒, 结束秒)``。

    Returns:
        str: 指导语。
    """
    parts: list[str] = [
        f"你刚刚把《{title}》（UP 主 {owner or '未知'}，时长 {fmt_ts(duration)}）从头到尾看了一遍，"
        f"一共分 {len(notes)} 段逐段看的。下面是你边看边记的笔记，按时间顺序排列：",
    ]
    for i, (start, end, text) in enumerate(notes, 1):
        parts.append(f"【第 {i} 段 {fmt_ts(start)}–{fmt_ts(end)}】")
        parts.append(text.strip())
    if unread:
        missed = "、".join(f"{fmt_ts(s)}–{fmt_ts(e)}" for s, e in unread)
        parts.append(f"⚠️ {missed} 这几段没看成（调用失败）。说的时候要讲清这部分你没看到，别编。")
    parts.extend(_comments_block(comments or []))
    parts.extend(_style_rules(style, include_timestamps, max_chars, multi_segment=True))
    parts.append("")
    parts.append("写的时候遵守：\n- " + "\n- ".join(_STYLE_RULES))
    if persona_voice:
        parts.append(
            "⚠️ **用你自己的口吻说**：系统提示里给了你人设——按那个人设的说话方式、"
            "称呼和语气习惯来讲这个视频，像平时聊天一样。不要提「人设」「设定」这些词，"
            "也不要复述人设内容。"
        )

    parts.append("长视频的拼图里，不同格子画面差异很大是正常的（换场景、换镜头），别把不同场景当成同一件事。")
    parts.append("如果内容明显是纯音乐、无解说，就直接说这是一段什么样的音乐/画面，不要硬编内容。")
    if ask:
        parts.append(f"\n另外，对方还问了：{ask}")
    return "\n".join(parts)


def _clean(text: str) -> str:
    """清掉模型可能带出来的格式残留。

    Args:
        text: 原始输出。

    Returns:
        str: 清理后的文本。
    """
    out = text.strip()
    if out.startswith("```"):
        lines = [ln for ln in out.split("\n") if not ln.strip().startswith("```")]
        out = "\n".join(lines).strip()
    return out


def _extract(raw: Any) -> tuple[str, dict[str, Any], str]:
    """从宿主统一响应里取正文 / usage / 模型名。

    宿主的统一响应是 {success, response, reasoning, model}；
    不同版本还可能用 text / content。全兼容一遍。

    Args:
        raw: call_capability 的返回。

    Returns:
        tuple[str, dict, str]: (正文, usage, 模型名)。
    """
    if isinstance(raw, dict):
        text = str(raw.get("response") or raw.get("text") or raw.get("content") or "")
        usage = raw.get("usage") or {}
        model = str(raw.get("model") or "")
        return text, dict(usage) if isinstance(usage, dict) else {}, model
    if isinstance(raw, str):
        return raw, {}, ""
    return "", {}, ""


def _estimate_tokens(images: int, text: str, per_image: int) -> int:
    """没有 usage 时的 token 估算。

    Args:
        images: 送了几张图。
        text: 输出正文。
        per_image: 每张图的 token 估算（单帧 320，16 格拼图 5120）。

    Returns:
        int: 估算 token。
    """
    return images * per_image + REQUEST_OVERHEAD + len(text) // 2


async def describe(
    ctx: Any,
    frame_paths: Sequence[Any],
    *,
    prompt: str,
    task_name: str = "vlm",
    model_name: str = "",
    max_output_tokens: int = 2048,
    temperature: float = 0.2,
    tokens_per_image: int = TOKENS_PER_FRAME,
    system: str = "",
) -> VisionResult:
    """调一次模型，把帧（可为空）和提示词一起发。

    ⚠️ **图片必须编进 messages 的 content 里，不能当顶层 images 参数传。**
    2026-12-02 现场：我按 `images=[base64...]` 传，宿主根本不认这个键，
    于是模型只收到纯文本提示词，一个字都看不到图，返回空文本。
    正确写法抄自 video-vision：content 里先 text 后若干个 image 块。

    Args:
        ctx: 插件上下文（需要 call_capability）。
        frame_paths: 帧路径列表；空列表 = 纯文本调用（汇总用）。
        prompt: 指导语。
        task_name: 模型任务名。
        model_name: 强制指定的模型，空串用任务默认。
        max_output_tokens: 输出上限。
        temperature: 温度。
        tokens_per_image: 没有 usage 时每张图按多少 token 估。
        system: 可选的系统提示（如人设口吻），空串不注入。

    Returns:
        VisionResult: 结果。

    Raises:
        VisionError: 调用失败。
    """
    images: list[str] = []
    failed_paths: list[str] = []
    for path in frame_paths or []:
        data = to_base64(path)
        if data:
            images.append(data)
        else:
            failed_paths.append(str(path))
    if failed_paths:
        # 2027-01-01（v0.8.5）：以前读不到/编码失败的帧被静默丢掉，提示里还宣称共 N 张，模型可能凭空补画面。
        raise VisionError(f"有 {len(failed_paths)} 张画面读不出来，不能假装看到了：{failed_paths[0]}")

    content: list[dict[str, Any]] = [{"type": "text", "text": prompt}]
    for encoded in images:
        content.append({"type": "image", "image_format": "jpeg", "image_base64": encoded})
    messages: list[dict[str, Any]] = []
    if system.strip():
        messages.append({"role": "system", "content": system})
    messages.append({"role": "user", "content": content})

    kwargs: dict[str, Any] = {
        "prompt": messages,
        "temperature": temperature,
        "max_tokens": max_output_tokens,
    }
    # 2026-12-13：VLM 调用的超时（毫秒）。
    # 原来没传，用的是能力默认 30 秒；「5018 字人设 + 一张拼图」的请求
    # 实测 30 秒不够（23:31 那次就是超时，整条解析失败，她只发了一句「没看成」）。
    vlm_timeout_ms = 90000
    if task_name:
        kwargs["task_name"] = task_name
    if model_name:
        kwargs["model_name"] = model_name

    async def _call_once() -> VisionResult:
        """发一次请求并解析。"""
        try:
            # ⚠️ timeout_ms 是 call_capability 的独立参数，不能塞进 kwargs
            # （塞进去宿主会当成未知能力参数，报「RPC timeout_ms 无效」）。
            raw = await ctx.call_capability(
                "llm.generate", timeout_ms=vlm_timeout_ms, **kwargs
            )
        except Exception as exc:  # noqa: BLE001
            raise VisionError(f"llm.generate 调用失败：{exc}") from exc
        text, usage, model = _extract(raw)
        # 正文空但 reasoning 有内容时，说明思考吃满了预算，把思考当结果太脏，
        # 但要记下来，方便排查到底是「没调通」还是「思考太长」。
        reasoning = ""
        if isinstance(raw, dict):
            reasoning = str(raw.get("reasoning") or "")
        if not text.strip() and reasoning.strip():
            usage["_reasoning_len"] = len(reasoning)
        tokens = int(usage.get("total_tokens") or 0)
        if not tokens:
            tokens = _estimate_tokens(len(images), text + system, tokens_per_image)
        return VisionResult(
            text=_clean(text),
            frames=len(images),
            tokens_estimate=tokens,
            model=model,
            usage=usage,
        )

    async def _call() -> VisionResult:
        """发一次请求；**超时再试一次**。

        2026-12-13：原来只有「空文本」才重试（加大 max_tokens、换备用模型），
        超时直接抛错——一次超时就整条解析失败。23:31 那次就是这样：
        取帧、拼图、人设全对，最后一步 30 秒超时，她只发了一句「没看成」。
        """
        try:
            return await _call_once()
        except VisionError as exc:
            if "E_TIMEOUT" not in str(exc) and "超时" not in str(exc):
                raise
            return await _call_once()

    result = await _call()
    if result.text.strip():
        return result

    # ⚠️ 2026-12-02 现场：deepseek-flash 把 max_tokens 全用在思考上，正文 0 字。
    # vlm 任务本身配的是 8192，我们只给了 600。
    # 这里自动加大预算重试一次，而不是把「空文本」直接抛给用户。
    if max_output_tokens < 4096:
        kwargs["max_tokens"] = min(4096, max_output_tokens * 3)
        try:
            retry = await _call()
        except VisionError:
            retry = VisionResult()
        if retry.text.strip():
            return retry
        result.usage = retry.usage or result.usage

    # ⚠️ 2026-12-02 二次修（长视频分段场景）：
    #
    # 1 小时视频分 6 段，每段单独调模型。只要 `vlm` 任务选中 deepseek-flash，
    # 那一段就必然空文本——它会一直思考到预算耗尽。
    # 实测 4096 也不够（思考了 3149 字还没进正文）。
    #
    # 加大预算治不了根，**换模型**才行。这里按候选列表依次试：
    # 主模型空文本 → 换下一个，直到拿到正文。
    for alt in MODEL_FALLBACKS:
        if alt == model_name:
            continue
        try:
            kwargs["model_name"] = alt
            kwargs["max_tokens"] = max(4096, max_output_tokens)
            alt_result = await _call()
        except VisionError:
            continue
        if alt_result.text.strip():
            if isinstance(alt_result.usage, dict):
                alt_result.usage["_fallback_from"] = model_name or "task_default"
            return alt_result

    if result.usage.get("_reasoning_len"):
        hint = f"（思考了 {result.usage['_reasoning_len']} 字但没输出正文，把 max_output_tokens 调大）"
    else:
        hint = "（模型既没正文也没思考，可能是图没送进去或任务名不对）"
    raise VisionError(
        f"模型返回空文本（max_tokens={max_output_tokens}，帧 {len(images)} 张）{hint}"
    )
