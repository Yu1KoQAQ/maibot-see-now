# -*- coding: utf-8 -*-
"""「看完再说」插件的配置。

## 配置页的设计原则（2026-12-02 重构）

1. **页面上只留「日常会调」的**，一个分组 1~3 个字段。
   其余字段保留在模型里（config.toml 仍可改），但标 ``hidden``，页面不显示。
2. **每个分组至少留一个可见字段**。
   前端只对「基础」分组做「字段全隐藏就整组隐藏」，其他分组字段全隐藏会变成空标签页。
3. **详细度靠一个档位（read_depth）**，不再让用户调抽帧间隔、扫描帧数这些内部参数。

## 看多细的三档（READ_DEPTH_PRESETS）

| 档位 | 做法 | 2 小时视频 |
|---|---|---|
| quick 快速 | 一次调用看全片（旧行为） | 1 次调用，8 帧，字幕只读前 1.2 万字 |
| standard 标准 | 按时间切段，每段单独看 + 记笔记，最后汇总 | 8 段 + 1 次汇总，每段 16 帧，字幕全读 |
| deep 精读 | 切更细、每段帧更多、笔记更长 | 15 段 + 1 次汇总，每段 24 帧 |

短视频（短于一个分段）三档行为相同：一次调用看完。
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

from maibot_sdk import Field, PluginConfigBase


def _cn(label: str, hint: str = "", *, hidden: bool = False) -> dict:
    """构造中文字段的 UI 元信息。

    Args:
        label: 控件标题。
        hint: 控件下方的说明文字。
        hidden: True 则页面上不显示（config.toml 里仍可改）。

    Returns:
        dict: 供 json_schema_extra 使用的字典。
    """
    extra: dict = {"label": label}
    if hint:
        extra["hint"] = hint
    if hidden:
        extra["hidden"] = True
    return extra


@dataclass(frozen=True)
class ReadDepth:
    """一档「看多细」的全部参数。

    Attributes:
        label: 中文名。
        chunk_seconds: 每段多少秒；0 表示不分段（一次看完全片）。
        scan_frames: 全片最多抽多少帧。
        frames_per_chunk: 每段最多送几帧给模型。
        chars_per_chunk: 每段最多读多少字字幕（超出截断并告知模型）。
        max_chunks: 全片最多切几段（超过就拉长每段，保证不超）。
        notes_chars: 每段笔记的目标字数（0 = 不分段，不走笔记）。
    """

    label: str
    chunk_seconds: int
    scan_frames: int
    frames_per_chunk: int
    chars_per_chunk: int
    max_chunks: int
    notes_chars: int


#: 三档预设。插件 ID 和 config.toml 里都用 key（quick / standard / deep）。
READ_DEPTH_PRESETS: dict[str, ReadDepth] = {
    "quick": ReadDepth("快速", 0, 192, 8, 12000, 1, 0),
    "standard": ReadDepth("标准", 900, 192, 16, 6000, 16, 400),
    "deep": ReadDepth("精读", 480, 384, 24, 4500, 24, 700),
}

READ_DEPTH_KEYS = tuple(READ_DEPTH_PRESETS)


def depth_of(key: str) -> ReadDepth:
    """按 key 取档位，认不出就退到 standard。

    Args:
        key: 档位 key。

    Returns:
        ReadDepth: 预设。
    """
    return READ_DEPTH_PRESETS.get(str(key or "").strip().lower(), READ_DEPTH_PRESETS["standard"])


class PluginMetaConfig(PluginConfigBase):
    """宿主强制要求：plugin 段带 config_version + enabled。"""

    __ui_label__ = "基础"
    __ui_order__ = 0

    config_version: str = Field(
        default="1.0.0",
        json_schema_extra=_cn("配置版本", hidden=True),
    )
    enabled: bool = Field(
        default=True,
        json_schema_extra=_cn("插件总开关"),
    )


class DetectConfig(PluginConfigBase):
    """什么时候看。"""

    __ui_label__ = "怎么看"
    __ui_icon__ = "scan-search"
    __ui_order__ = 1

    trigger_mode: Literal["mention_or_private", "always", "off"] = Field(
        default="mention_or_private",
        json_schema_extra=_cn(
            "什么时候看",
            "自动直发打开时生效：群里要 @、私聊直接看。",
        ),
    )
    suppress_bare_link_reply: bool = Field(
        default=True,
        json_schema_extra=_cn(
            "纯链接只回一条",
            "自动直发打开时生效：只发链接时，不先敷衍一句。",
        ),
    )
    direct_send_enabled: bool = Field(
        default=False,
        json_schema_extra=_cn(
            "自动直发",
            "Bot 不调用工具时可以打开；默认关，让它自己调工具看/听。",
        ),
    )
    long_video_direct_minutes: float = Field(
        default=15.0, ge=0, le=600,
        json_schema_extra=_cn(
            "长视频转后台（分钟）",
            "超过这个时长就交给后台慢慢看、看完直接发评价；0=关闭。deep 档按分段线(8分钟)提前转。",
        ),
    )
    cooldown_seconds: float = Field(
        default=30.0, ge=0, le=3600,
        json_schema_extra=_cn("同一会话冷却（秒）", hidden=True),
    )
    ack_first: bool = Field(
        default=False,
        json_schema_extra=_cn("先回一句在看", hidden=True),
    )
    ack_delay_ms: int = Field(
        default=800, ge=0, le=10000,
        json_schema_extra=_cn("多久没结果才发预告", hidden=True),
    )
    ignore_if_annotated: bool = Field(
        default=True,
        json_schema_extra=_cn("已被别的插件标注就不重复回", hidden=True),
    )
    tool_soft_timeout_seconds: float = Field(
        default=45.0, ge=0, le=55,
        json_schema_extra=_cn("工具同步等待软超时（秒）", hidden=True),
    )


class FramesConfig(PluginConfigBase):
    """看多细 + 抽帧内部参数。"""

    __ui_label__ = "看多细"
    __ui_icon__ = "images"
    __ui_order__ = 2

    read_depth: Literal["quick", "standard", "deep"] = Field(
        default="standard",
        json_schema_extra=_cn(
            "看多细",
            "standard 标准（默认）= 长视频切段逐段看、逐段记笔记再汇总，字幕全读；"
            "deep 精读 = 段更细、帧更多、笔记更长，最慢最贵；"
            "quick 快速 = 一次看完全片，最省，但 2 小时视频只读前 40 分钟字幕。短视频三档一样。",
        ),
    )
    # ---- 以下为内部参数，页面不显示，改 config.toml 才生效 ----
    max_frames: int = Field(
        default=8, ge=1, le=24,
        json_schema_extra=_cn("quick 档最多送几帧", hidden=True),
    )
    min_frames: int = Field(
        default=3, ge=1, le=24,
        json_schema_extra=_cn("最少送几帧", hidden=True),
    )
    every_seconds: float = Field(
        default=3.0, ge=0.5, le=60.0,
        json_schema_extra=_cn("抽帧间隔（秒）", hidden=True),
    )
    max_scan_frames: int = Field(
        default=192, ge=16, le=2000,
        json_schema_extra=_cn("扫描帧数上限（各档预设会覆盖）", hidden=True),
    )
    scan_edge_px: int = Field(
        default=384, ge=64, le=640,
        json_schema_extra=_cn("扫描帧长边（同时决定拼图清晰度）", hidden=True),
    )
    frame_edge_px: int = Field(
        default=512, ge=256, le=1024,
        json_schema_extra=_cn("送模型帧长边", hidden=True),
    )
    extract_concurrency: int = Field(
        default=6, ge=1, le=16,
        json_schema_extra=_cn("取帧并发数", hidden=True),
    )
    extract_timeout_seconds: float = Field(
        default=40.0, ge=10.0, le=180.0,
        json_schema_extra=_cn("单帧超时（秒）", hidden=True),
    )
    min_gap_ratio: float = Field(
        default=0.5, ge=0.0, le=1.0,
        json_schema_extra=_cn("相邻选中帧最小间隔", hidden=True),
    )
    layout: Literal["auto", "sheet", "multi"] = Field(
        default="auto",
        json_schema_extra=_cn("帧的排版", hidden=True),
    )
    auto_sheet_threshold_seconds: int = Field(
        default=120, ge=30, le=1800,
        json_schema_extra=_cn("超过多久自动拼图（秒）", hidden=True),
    )
    stamp_timestamps: bool = Field(
        default=True,
        json_schema_extra=_cn("帧上打时间戳", hidden=True),
    )


class AnswerConfig(PluginConfigBase):
    """回答形态。"""

    __ui_label__ = "怎么说"
    __ui_icon__ = "message-square"
    __ui_order__ = 3

    style: Literal["brief", "detailed", "deep"] = Field(
        default="brief",
        json_schema_extra=_cn(
            "回答风格",
            "brief 简单说几句（默认）；detailed 分点 + 时间戳；deep 概述 + 分段细讲 + 引用原话 + 评论观点 + 感受。"
            "长视频想看完整拆解就选 deep。",
        ),
    )
    lyrics_audio_enabled: bool = Field(
        default=False,
        json_schema_extra=_cn(
            "有歌词也听音轨",
            "默认关：有歌词只读歌词和评论。打开后也听音轨看频谱图，更有听感（稍慢、略费 token）。",
        ),
    )
    quote_video_reply: bool = Field(
        default=True,
        json_schema_extra=_cn(
            "评价引用原视频消息",
            "默认开：看完视频发的评价，第一条消息引用原视频链接。关掉后不强挂引用，后台评价和同步评价都按此开关。",
        ),
    )
    include_timestamps: bool = Field(
        default=False,
        json_schema_extra=_cn("带上时间戳（只影响分点模式）", hidden=True),
    )
    max_chars: int = Field(
        default=300, ge=50, le=2000,
        json_schema_extra=_cn("字数上限（超过按 2 倍截断）", hidden=True),
    )
    persona_voice: bool = Field(
        default=True,
        json_schema_extra=_cn(
            "按人设卡说话",
            "看完视频后那段话按宿主当前人设卡的口吻讲（实时读，换人设自动跟）。关掉就是中性的讲解口吻。",
        ),
    )


class AudioConfig(PluginConfigBase):
    """评论区。"""

    __ui_label__ = "评论区"
    __ui_icon__ = "message-circle-heart"
    __ui_order__ = 4

    fetch_comments: bool = Field(
        default=True,
        json_schema_extra=_cn(
            "取热门评论（仅B站）",
            "评论区能补视频本身没讲的东西：哪个点全场共鸣、什么背景视频里没说。只取 B 站一级评论、按信息量排序（抖音暂不支持）。",
        ),
    )
    comment_limit: int = Field(
        default=12, ge=0, le=20,
        json_schema_extra=_cn("取几条评论", "默认 12，最多 20 条（B站接口单页上限）；太多会稀释重点。"),
    )
    prefer_subtitle: bool = Field(
        default=True,
        json_schema_extra=_cn("优先用 CC 字幕", hidden=True),
    )
    detect_silence: bool = Field(
        default=True,
        json_schema_extra=_cn("判断有没有人声", hidden=True),
    )


class AsrConfig(PluginConfigBase):
    """模型：没字幕时的转写 + 视觉模型。"""

    __ui_label__ = "模型"
    __ui_icon__ = "cpu"
    __ui_order__ = 5

    mode: Literal["fallback", "always", "off"] = Field(
        default="fallback",
        json_schema_extra=_cn(
            "没字幕时怎么办",
            "fallback（默认）= 有 CC 字幕直接用，没字幕才自动转写；"
            "always = 有字幕也转写；off = 不转写，没字幕只看画面。"
            "首次转写会下载约 460MB 模型。",
        ),
    )
    model_size: Literal["tiny", "base", "small", "medium", "large-v3"] = Field(
        default="small",
        json_schema_extra=_cn("转写模型大小", "small 够用；medium 更准但慢一倍。"),
    )
    model_name: str = Field(
        default="",
        json_schema_extra=_cn("视觉模型（留空用默认）", "想指定某个多模态模型看画面就填它的名字。"),
    )
    # ---- 以下为内部参数，页面不显示 ----
    task_name: str = Field(
        default="vlm",
        json_schema_extra=_cn("模型任务名", hidden=True),
    )
    device: Literal["cpu", "cuda"] = Field(
        default="cpu",
        json_schema_extra=_cn("设备", hidden=True),
    )
    compute_type: Literal["int8", "int8_float16", "float16", "float32"] = Field(
        default="int8",
        json_schema_extra=_cn("量化精度", hidden=True),
    )
    asr_timeout_seconds: int = Field(
        default=300, ge=30, le=1800,
        json_schema_extra=_cn("转写超时（秒）", hidden=True),
    )
    asr_max_audio_seconds: int = Field(
        default=600, ge=60, le=3600,
        json_schema_extra=_cn("最多转写多少秒", hidden=True),
    )
    max_output_tokens: int = Field(
        default=2048, ge=100, le=8000,
        json_schema_extra=_cn("输出上限", hidden=True),
    )
    temperature: float = Field(
        default=0.2, ge=0.0, le=2.0,
        json_schema_extra=_cn("温度", hidden=True),
    )


class BudgetConfig(PluginConfigBase):
    """限额。"""

    __ui_label__ = "限额"
    __ui_icon__ = "gauge"
    __ui_order__ = 6

    max_duration_minutes: int = Field(
        default=180, ge=1, le=360,
        json_schema_extra=_cn("最长看多久（分钟）", "超过就不看。"),
    )
    daily_video_limit: int = Field(
        default=30, ge=0, le=500,
        json_schema_extra=_cn("每天最多看几个", "0 = 不限。缓存命中不计。"),
    )
    daily_token_budget: int = Field(
        default=200000, ge=0, le=2000000,
        json_schema_extra=_cn(
            "每天 token 上限",
            "0 = 不限。精读一个 2 小时视频约 10~15 万，标准约 6~8 万。",
        ),
    )
    # ---- 以下为内部参数，页面不显示 ----
    long_video_threshold_seconds: int = Field(
        default=600, ge=60, le=7200,
        json_schema_extra=_cn("多长算长视频", hidden=True),
    )
    max_scan_output_mb: int = Field(
        default=60, ge=5, le=500,
        json_schema_extra=_cn("扫描输出上限（MB）", hidden=True),
    )
    prefer_quality: int = Field(
        default=16, ge=6, le=80,
        json_schema_extra=_cn("首选清晰度", hidden=True),
    )
    fallback_quality: int = Field(
        default=6, ge=6, le=80,
        json_schema_extra=_cn("降级清晰度", hidden=True),
    )
    cache_ttl_hours: float = Field(
        default=24.0, ge=0, le=720,
        json_schema_extra=_cn("缓存有效期（小时）", hidden=True),
    )
    max_concurrent: int = Field(
        default=1, ge=1, le=4,
        json_schema_extra=_cn("同时看几个", hidden=True),
    )


class CredentialConfig(PluginConfigBase):
    """B站 / 抖音登录（B站取字幕要用，抖音 Cookie 选填）。"""

    __ui_label__ = "B站 / 抖音登录"
    __ui_icon__ = "key"
    __ui_order__ = 7

    sessdata: str = Field(
        default="",
        json_schema_extra=_cn(
            "SESSDATA（推荐扫码，不用手填）",
            "在聊天里发 /see_login 扫码最省事。要手填就从浏览器登录B站后复制 Cookie 里的 SESSDATA。不登录拿不到 CC 字幕。",
        ),
    )
    douyin_cookie: str = Field(
        default="",
        json_schema_extra=_cn(
            "抖音 Cookie（选填）",
            "留空也能看抖音分享链接（匿名解析画面和标题）。填了才会额外取抖音官方 AI 总结/章节要点，内容理解更准。"
            "从浏览器登录 douyin.com 后复制整段 Cookie 填这里；不填不影响看。",
        ),
    )
    bili_jct: str = Field(default="", json_schema_extra=_cn("bili_jct", hidden=True))
    buvid3: str = Field(default="", json_schema_extra=_cn("buvid3", hidden=True))
    dedeuserid: str = Field(default="", json_schema_extra=_cn("DedeUserID", hidden=True))


class PermissionConfig(PluginConfigBase):
    """权限：谁能用会改写全局凭据的命令。"""

    __ui_label__ = "权限"
    __ui_icon__ = "shield"
    __ui_order__ = 8

    admin_users: list[str] = Field(
        default_factory=list,
        json_schema_extra=_cn(
            "管理员白名单（QQ号）",
            "只有名单里的人能用 /see_login、/see_logout（它们会改写全局B站凭据）。"
            "留空 = 所有人都不能用（安全默认，装完先填自己的 QQ）。"
            '写法："123456789" 或 "qq:123456789"。',
        ),
    )


class RuntimeConfig(PluginConfigBase):
    """高级：运行时路径 + 调试。"""

    __ui_label__ = "高级"
    __ui_icon__ = "settings-2"
    __ui_order__ = 9

    ffmpeg_path: str = Field(
        default="",
        json_schema_extra=_cn("ffmpeg 路径", "留空自动找（环境变量 → PATH → imageio-ffmpeg）。找不到再手填。"),
    )
    keep_debug_files: bool = Field(
        default=False,
        json_schema_extra=_cn("保留临时文件（排查用）", "开着不删抽出来的帧，日常必须关。"),
    )
    stale_after_minutes: int = Field(
        default=60, ge=5, le=1440,
        json_schema_extra=_cn("残留多久算过期", hidden=True),
    )


class SeeConfig(PluginConfigBase):
    """「看完再说」插件的完整配置。"""

    plugin: PluginMetaConfig = Field(default_factory=PluginMetaConfig)
    detect: DetectConfig = Field(default_factory=DetectConfig)
    frames: FramesConfig = Field(default_factory=FramesConfig)
    answer: AnswerConfig = Field(default_factory=AnswerConfig)
    audio: AudioConfig = Field(default_factory=AudioConfig)
    asr: AsrConfig = Field(default_factory=AsrConfig)
    budget: BudgetConfig = Field(default_factory=BudgetConfig)
    credential: CredentialConfig = Field(default_factory=CredentialConfig)
    permission: PermissionConfig = Field(default_factory=PermissionConfig)
    runtime: RuntimeConfig = Field(default_factory=RuntimeConfig)
