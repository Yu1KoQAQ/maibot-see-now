# -*- coding: utf-8 -*-
"""「看完再说」插件：发个B站链接，她真的看完再说话。

## 一句话

收到链接 → 字幕/转写听懂内容，画面做补充 → 回一段能接话的话 → 删临时文件。

## 两条看的方式（2026-12-02 重构）

- **一次看完**：短视频，或 read_depth=quick。所有帧 + 字幕一次喂给模型。
- **逐段看**：长视频（read_depth=standard / deep）。按时间切成 N 段，
  每段单独调一次模型：读这一段的字幕、看这一段的帧、写一段「观看笔记」；
  最后把全部笔记 + 评论汇总成她要说的话。
  这样字幕**全读**（不再只读前 1.2 万字），画面密度也高得多。

## 为什么不是「抽几帧看图猜」

画面只能答「长什么样」，答不了「说了啥」。
**内容在音频里。** 字幕和转写是主力，画面是配料。

## 三个必须避开的冲突

⚠️ **1. 绝不返回 modified_kwargs。**
宿主的 modified_kwargs 是**整体替换**。content-understanding 插件已经用
BLOCKING 钩子返回 {"modified_kwargs": {"message": message}} 做注入。
我们若也返回，谁后跑谁覆盖谁。
→ 我们走 OBSERVE，只返回 {"action": "continue"}，只发独立消息。
（Planner 注入钩子是另一个钩子、另一个 kwargs，不冲突。）

⚠️ **2. 钩子里只 create_task，绝不 await 网络。**
钩子超时会熔断，连续 3 次插件静默消失（arcade 踩过）。

⚠️ **3. 发送必须带 sync_to_maisaka_history=True + maisaka_source_kind=guided_reply。**
前者不传她「刚说完就忘」，后者不传她「把自己的话当成主人说的」。
（arcade plugin.py:758 的注释记着这两个坑）

## 数据目录

<instance>/data/plugins/local.whale.see/
  ├── cache.json    结论缓存
  ├── budget.json   每日额度
  ├── models/       ASR 模型（只在开 ASR 时用）
  └── tmp/          临时文件（看完就删）
"""
from __future__ import annotations

import asyncio
import hashlib
import re
import shutil
import sys
import tempfile
import time
import traceback
import uuid
from datetime import datetime
from pathlib import Path
from typing import Any

from maibot_sdk import Command, HookHandler, MaiBotPlugin, Tool
from maibot_sdk.types import ErrorPolicy, HookMode, HookOrder, ToolParameterInfo, ToolParamType

_PLUGIN_DIR = Path(__file__).resolve().parent
if str(_PLUGIN_DIR) not in sys.path:
    sys.path.insert(0, str(_PLUGIN_DIR))

import acoustics as AC  # noqa: E402
import audio as AUD  # noqa: E402
import frames as FR  # noqa: E402
import linkdetect as LD  # noqa: E402
import login as LG  # noqa: E402
import music as MU  # noqa: E402
import resolve as RS  # noqa: E402
import stream as ST  # noqa: E402
import vision as VS  # noqa: E402
from config import ReadDepth, depth_of  # noqa: E402
from config import SeeConfig  # noqa: E402
from store import CachedResult, Store  # noqa: E402

# ⚠️ 2026-12-12 修：宿主的 is_bot_self 原来是在**钩子里**现 import 的。
# 实测三次钩子超时（17:33:07 / 19:31:48 / 22:34:47，都是「熔断计数 1/3」）：
# 每次都是 Runner 刚重启后第一条带 @ 的群消息——那一行 import 会把整个宿主栈拉进来
# （src.config.config 读配置「正在品鉴配置文件」、启动表情包管理器、chat_manager、embedding_service…），
# 在冷进程里要 2 秒多，**把 Runner 的事件循环整段卡住**：see 自己的钩子超 1000ms，
# 同一条消息上别的插件的钩子也一起被拖（xsync 那次落库晚了 2.4 秒）。
# 所以挪到 on_load 付这个代价：钩子不可能在 on_load 之前跑，on_load 也没有超时。
# 不放模块导入期，是那时 Runner 刚起、RPC 还没连上，比 on_load 险。
# 拿不到就保持 None：退化成「@ 了谁就算」（和原来兜底一致），插件照常加载。
_HOST_IS_BOT_SELF: Any = None
_HOST_BOT_ACCOUNTS: Any = None


def _load_host_identity_helpers() -> None:
    """把宿主的 is_bot_self / get_bot_accounts 拿到手（只做一次，失败就保持 None）。"""
    global _HOST_IS_BOT_SELF, _HOST_BOT_ACCOUNTS
    if _HOST_IS_BOT_SELF is not None and _HOST_BOT_ACCOUNTS is not None:
        return
    try:
        from src.chat.utils.utils import is_bot_self as _is_bot_self
        from src.services.bot_account_service import get_bot_accounts as _get_bot_accounts
    except Exception:  # noqa: BLE001 - 宿主模块拿不到不该让插件起不来
        return
    _HOST_IS_BOT_SELF = _is_bot_self
    _HOST_BOT_ACCOUNTS = _get_bot_accounts


PLUGIN_ID = "local.whale.see"

#: 插件显示名（和 _manifest.json 的 name 保持一致）
PLUGIN_NAME = "看完再说"

#: 一张拼图几格（4×4）
SHEET_CELLS = 16

#: 图文作品最多送几张图给模型（每张图都是内容，不按视频 max_frames 精选）
NOTE_MAX_IMAGES = 24

#: 逐段看时同时跑几段（太多会被模型接口限流）
CHUNK_CONCURRENCY = 2

#: 一帧：路径 + 它在全片里的秒数
_Frame = tuple[Path, float]

#: 注入 Planner 的标记头，用于幂等替换（每轮重算，命中就先删再加）
PLANNER_HEADER = "【这条视频链接我已经在看了（不是话题，别接）】"
#: 2026-12-31（v0.8.2）：工具路下本轮有未看的视频链接/卡片时，提醒 Planner 别凭标题/封面装看过；v0.8.3 起允许其他消息先回。
PLANNER_VIDEO_REQUIRED_HEADER = "【这条视频还没真的看】"
#: 2027-01-01（v0.8.6）：群里别人分享、没有明确 @ 她的视频，不催着看；只提醒「感兴趣想聊的话先看再评价」。
PLANNER_VIDEO_OPTIONAL_HEADER = "【群里分享的视频，不必特意看】"

#: 解析评价发出后的「别重看」注入标记头（同上，幂等用）
SPOKE_HEADER = "【这条视频我已经看过、评价也发出去了】"
#: 2026-12-31（v0.7.1）：听歌后的对应标记头与文案（之前共用视频文案，/see 听歌后会被错告知「刚看完视频」）。
SPOKE_HEADER_MUSIC = "【这首歌我已经听过、评价也发出去了】"
#: 2026-12-31（v0.8.1）：后台评价第一条引用原视频消息，引用指令只在这段时间内有效。
BG_QUOTE_TTL_SECONDS = 30.0
#: 2027-01-01（v0.8.3）：后台评价开始直发后，Replyer 里排队/迟到的「在看了/等我回来」进度话术在这段时间内不再补发。
BG_ACK_STALE_SECONDS = 60.0
#: 2027-01-01（v0.8.4）：工具路同步看完视频后，最终评价从 Planner 定下 reply 到首条出站挂原视频引用的有效期（秒）。
DIRECT_VIDEO_QUOTE_TTL_SECONDS = 120.0

#: 「别重看」注入窗口（秒）。
#: ⚠️ 2026-12-11 现场：解析消息 22:00:28 发出（sync 进历史），
#: 宿主 22:00:47 才把它「接入当前思考」——滞后约 20 秒。
#: 滞后期间 Planner 的上下文里**没有**那条评价，
#: 她以为自己还没看过，重调 watch_video_link（被冷却挡一次，
#: 再调一次拿到一模一样的缓存文本），两轮白跑 ~20 秒。
#: 窗口盖过滞后即可，不用长——3 分钟后评价早就在她眼前了。
SPOKE_SUPPRESS_SECONDS = 180.0

#: 裸链接抑制的有效期（秒）。before_request 打标，after_response 兜底改 wait 用。
BARE_SUPPRESS_SECONDS = 120.0

#: 2026-12-31（v0.6.2）：工具看完/听完后多久内的回复要检查开头汇报腔。
WATCH_REPLY_TTL_SECONDS = 180.0
#: 2026-12-31（v0.6.4）：工具刚看完/听完时，把完整感受保住交给 Planner 的 reply 意图；
#: 参考正文最多带这么多字，别把 Planner 的 reply 参数撑爆。
REVIEW_INTENT_MAX_ANSWER = 600
#: 2026-12-31（v0.6.5）：工具路最终回复的目标长度与结构。
#: 宿主断句（rule）单条最大句数默认 8，超过就「保留全文」直接发一整坨（实测 11 段被并成一条）。
#: 主人认可的「之前讲解方式」：三段式、约 160~210 字——第一段交代内容，第二段最戳的细节，第三段收自己感受。
#: 所以让她像发微信一样分 3 小段（段间换行），每段只写一句完整的话（句号）、句中最多一个逗号（并列用顿号/冒号），
#: 这样宿主规则断句最坏 3 段 × 2 = 6 段 ≤ 8，不会触发「超限保留全文」，再自动合成 3 条气泡。
REVIEW_REPLY_TARGET_CHARS = 210
#: 2026-12-31（v0.6.6）：听歌的回复风格和视频分开——视频沿用主人认可的「讲解三段式」，
#: 听歌恢复主人认可的图二「随口听后感」：2~3 条短消息，每条一句话 20~45 字、最多一个逗号，
#: 整段约 80~150 字，像刚听完歌跟朋友安利/犯花痴/吐槽，不套视频的「讲了什么→第一反应→细节」讲解模板。
MUSIC_REPLY_TARGET_CHARS = 150

#: 2026-12-31（v0.6.8）：按配置页「回答风格」分档，不再把 detailed/deep 一律按 brief 长度压。
#: 不论哪档都保持「3 段 / 每条一句话 / 句中最多一个逗号」，保证宿主规则断句最坏 ≤ 6 段（≤ 8）。
#: 想写长一点时用顿号、冒号或**中文分号**分层——宿主规则断句只按换行、句号、逗号和半角分号切，
#: 中文分号/顿号/冒号不会增加句段数。
VIDEO_REVIEW_STYLE_GUIDE = {
    "brief": (
        "把刚才的观感像平时讲解那样自然说出来：分 3 小段（段与段之间换行），"
        "每段只讲一个点、只写一句完整的话（结尾句号），句中最多用一个逗号（并列用顿号、解释用冒号、分层用中文分号），"
        "每段约 50~70 字，整段约 160~210 字。"
        "第一段用一句话交代视频讲了什么或你的第一反应；"
        "第二段说你最戳的细节——一两处画面、原话或笑点；"
        "第三段收一句自己的心情或带点自嘲的联想。"
        "下面只是给你回忆的参考，别整段照抄，挑最想说的两三处用自己的话自然说："
    ),
    "detailed": (
        "把刚才的观感像平时讲解那样自然说出来：分 3 小段（段与段之间换行），"
        "每段只讲一个点、只写一句完整的话（结尾句号），句中最多用一个逗号（并列用顿号、解释用冒号、分层用中文分号），"
        "每段约 90~130 字，整段约 280~380 字。"
        "第一段用一句话交代视频的主要内容、走向和你的第一反应；"
        "第二段展开你最戳的两三处细节——画面、原话、笑点或评论区提到的点；"
        "第三段说你的整体感受、评价或带点自嘲的联想。"
        "下面只是给你回忆的参考，别整段照抄，挑最值得说的几处用自己的话自然说："
    ),
    "deep": (
        "把刚才的观感像平时讲解那样自然说出来：分 3 小段（段与段之间换行），"
        "每段只讲一个点、只写一句完整的话（结尾句号），句中最多用一个逗号（并列用顿号、解释用冒号、分层用中文分号），"
        "每段约 110~150 字，整段约 340~470 字。"
        "第一段用一句话交代视频的核心内容、结构和你的第一反应；"
        "第二段细说你最戳的三四处细节——画面、原话、笑点或评论区提到的点；"
        "第三段说你的整体感受、评价或带点自嘲的联想。"
        "下面只是给你回忆的参考，别整段照抄，挑最值得说的几处用自己的话自然说："
    ),
}
MUSIC_REVIEW_STYLE_GUIDE = {
    "brief": (
        "把刚才的听后感像刚听完歌随口跟朋友安利、犯花痴或吐槽那样说出来（不是讲解视频）："
        "分 2~3 条短消息（每条之间换行），每条只说一句话（结尾可用句号或～）、句中最多一个逗号（并列用顿号、解释用冒号、分层用中文分号），"
        "每条约 20~45 字，整段约 80~150 字。"
        "第一条直接说你听完的整体感觉（软乎乎、心里酸酸的、好上头……）；"
        "第二条挑最戳你的一句歌词画面，或哪里轻轻低唱、哪里突然热闹起来的听感；"
        "第三条接热评里的梗，或带一句自己的小情绪、俏皮联想。"
        "下面只是给你回忆的参考，别整段照抄、别写成乐评或播报，用自己的话自然说："
    ),
    "detailed": (
        "把刚才的听后感像刚听完歌随口跟朋友安利、犯花痴或吐槽那样说出来（不是讲解视频）："
        "分 3 条短消息（每条之间换行），每条只说一句话（结尾可用句号或～）、句中最多一个逗号（并列用顿号、解释用冒号、分层用中文分号），"
        "每条约 45~75 字，整段约 150~230 字。"
        "第一条说听完的整体感觉和第一印象；"
        "第二条挑最戳你的一两句歌词画面，或细说这段旋律的听感变化；"
        "第三条接一两句热评里的梗或背景，再收自己的小情绪或俏皮联想。"
        "下面只是给你回忆的参考，别整段照抄、别写成乐评或播报，用自己的话自然说："
    ),
    "deep": (
        "把刚才的听后感像刚听完歌随口跟朋友安利、犯花痴或吐槽那样说出来（不是讲解视频）："
        "分 3 条短消息（每条之间换行），每条只说一句话（结尾可用句号或～）、句中最多一个逗号（并列用顿号、解释用冒号、分层用中文分号），"
        "每条约 70~110 字，整段约 220~330 字。"
        "第一条说听完的整体感觉和第一印象；"
        "第二条细说最戳你的一两句歌词画面、或旋律和听感的变化；"
        "第三条多接两句热评里的梗、背景或不同观点，再收自己的整体感受或俏皮联想。"
        "下面只是给你回忆的参考，别整段照抄、别写成乐评或播报，用自己的话自然说："
    ),
}

#: 2026-12-31（v0.6.7）：我们补进 reply_intent 的引导开头（含历史版本）。
#: Planner 会在下一轮模仿历史里自己上一次被补过的 reply 调用，把旧引导+旧参考原样抄进新 intent；
#: 钩子再追加一次就会变成两遍。追加前先从这些标记处截断，只留 Planner 本轮自己写的那句意图。
REVIEW_GUIDE_MARKERS = (
    "把这份感受完整说出来，像平时聊天一样分成",
    "把刚才的观感像平时讲解那样自然说出来",
    "把刚才的听后感像刚听完歌随口",
)

#: 只认「开头单独成句」的汇报词：后面必须跟标点/空白/行尾，正常句子「看完了这部纪录片」不动。
_REPORT_OPENER_RE = re.compile(
    r"^\s*(?:我)?(?:刚)?(?:看完了|看过了|刚看完|听完了|听过了|刚听完)"
    r"(?:呀|啊|啦|咯|喽|哦|喔)?"
    r"(?:\s*[，,。.!！~～…、：:;；\-—]+|\s+|$)"
)


def _strip_report_opener(text: str) -> str:
    """去掉回复开头单独成句的汇报腔「看完了 / 听完了」，其余内容一个字不动。

    2026-12-31（v0.6.2）：主人说提示词不要限得太紧。与其在提示词里列一堆禁词，
    不如只在这里轻轻摘掉开头那一个词：\
      「看完了\n谁在你没人要的时候…」→「谁在你没人要的时候…」
      「听完了～旋律是好听的」→「旋律是好听的」
    不碰后面的正文；「看完了这部纪录片，我很喜欢」这种连贯句子不动；
    整条只有「看完了」也不清空（宁可留着，别发出空消息）。
    """
    s = str(text or "")
    m = _REPORT_OPENER_RE.match(s)
    if not m:
        return s
    rest = s[m.end():].lstrip()
    if not rest:
        return s
    return rest


def _progress_ack_norm(text: str) -> str:
    """把一句确认话术压成只剩文字/数字，用于核对 Replyer 被宿主拆出的各段气泡。"""
    return "".join(ch for ch in str(text or "") if ch.isalnum())


def _direct_quote_norm(text: str) -> str:
    """2027-01-01（v0.8.4）：同步评价出站前核对用的文本归一化（去零宽、折叠空白）。"""
    s = str(text or "").replace("\u200b", "").replace("\ufeff", "")
    return " ".join(s.split()).strip()


def _looks_like_watch_progress_ack(text: str) -> bool:
    """识别「收到，视频在看了 / 等我一会儿回来评价」这类**进度确认**，不拦正式评价。

    2027-01-01 13:37 现场：软超时转后台后 Planner 让 Replyer 生成「收到收到…视频在看了，
    等我一会儿回来评价！」，但 Replyer 重生成花了几秒；后台 VLM 先看完并直发了评价，
    这两句进度确认才姗姗来迟，变成「已经评价完却还在说在看了」的冲突。
    这里只认短句、没出现「看完了/看过了」等完成表述的进度确认；正式评价不动。
    """
    raw = str(text or "").strip()
    if not raw or len(raw) > 80:
        return False
    norm = _progress_ack_norm(raw)
    if not norm:
        return False
    # 已完成的表述不是「还在看」；哪怕句子里有「在看了」字样也不拦。
    if any(w in norm for w in (
        "看完了", "看完啦", "看过了", "已经看完", "刚看完",
        "看回来了", "评价来了", "看完回来", "看完了回来",
    )):
        return False
    # 「视频在看了 / 在看了在看了 / 看上头了」这类本身就像在看视频的进度话术。
    if any(w in norm for w in ("在看了", "在看啦", "在看呀", "看上头了", "在刷视频")):
        return True
    # 「正在看 / 还在看呢 / 正看着」单独出现可能只是「那本书我还在看呢」这类普通聊天；
    # 只有整句以确认词/视频指代开头时才算进度确认。
    ack_prefixes = (
        "收到", "好哒", "好的", "好嘞", "好哦", "行", "嗯", "知道", "了解", "明白",
        "ok", "OK", "Ok", "没问题", "在看了", "在看啦", "在看呀", "正在看", "正看着",
        "视频", "这期", "这个视频", "它", "等我", "等会", "待会", "稍等", "马上", "这就",
    )
    if norm.startswith(ack_prefixes) and any(w in norm for w in (
        "正在看", "正看着", "还在看", "看着呢", "在看呢", "正刷着", "看视频",
    )):
        return True
    # 2027-01-01（v0.8.5）：下面这些「等一下/马上看」太通用，普通聊天也常说
    # （「好的，等我一下，我看看怎么了」「等我回来再聊这个问题」）。
    # 只有句子里明确指到视频/这期/看完，才算视频进度确认；否则后台评价刚发出时会把正常回复整条 abort。
    video_ctx = any(w in norm for w in ("视频", "这期", "本期", "这集", "这视频", "那视频", "看上头"))
    if video_ctx and any(w in norm for w in (
        "马上看", "马上看看", "这就看", "这就去看", "我先看", "先去看",
        "去看啦", "去看咯", "先瞅瞅", "先瞅一眼", "先瞧瞧", "先瞄一眼",
        "等我回来", "等我一会儿", "等我一下", "等会儿回来", "待会儿回来",
        "一会回来", "一会儿回来", "等我看完", "等它看完", "看完再回来",
        "稍等马上回来", "马上就回来", "回来再说", "回来聊", "回来告诉你",
        "回来跟你说", "回来补", "回来分享", "回来继续", "回来夸", "回来吐槽",
    )):
        return True
    # 「等我一会儿回来评价」自带「评价」这个明确指代，不必再要求出现「视频」二字。
    if any(w in norm for w in ("回来评价", "回来点评", "回来打分", "回来交评价")):
        return True
    return False


def _make_system_item(text: str) -> dict[str, Any]:
    """造一条合法的 SystemMessageItem 快照。

    ⚠️ 宿主 `deserialize_context_item_snapshot` 对 `meta` 是**强校验**：
    `item_id` 非空、`logical_turn_id` 键必须存在（可为 null）、`timestamp` 合法 ISO。
    少任何一项，整批 items 都会被静默丢掉。照 arcade 的同名函数抄的。

    Args:
        text: 要注入的文本。

    Returns:
        dict[str, Any]: 合法的 SystemMessageItem。
    """
    return {
        "item_type": "SystemMessageItem",
        "meta": {
            "item_id": "see-%s" % uuid.uuid4().hex,
            "logical_turn_id": None,
            "timestamp": datetime.now().astimezone().isoformat(),
        },
        "parts": [{"type": "text", "text": text}],
    }


def _item_text(item: Any) -> str:
    """从一条 context item 里取出纯文本（用于幂等判断）。

    Args:
        item: context item 字典。

    Returns:
        str: 拼好的文本；取不到返回空串。
    """
    if not isinstance(item, dict):
        return ""
    parts = item.get("parts") or item.get("content") or []
    if isinstance(parts, str):
        return parts
    out: list[str] = []
    for part in parts if isinstance(parts, list) else []:
        if isinstance(part, dict):
            out.append(str(part.get("text") or ""))
        elif isinstance(part, str):
            out.append(part)
    return " ".join(out)


def _item_ts(item: Any) -> float | None:
    """取 context item 的 meta.timestamp（秒级时间戳）。

    Args:
        item: context item 字典。

    Returns:
        float | None: 时间戳；没有或解析失败返回 None。
    """
    if not isinstance(item, dict):
        return None
    meta = item.get("meta")
    if not isinstance(meta, dict):
        return None
    raw = meta.get("timestamp")
    if not isinstance(raw, str) or not raw.strip():
        return None
    try:
        return datetime.fromisoformat(raw.strip()).timestamp()
    except Exception:  # noqa: BLE001
        return None

#: watch() 失败时返回的那几句人话。工具入口据此判断「到底看没看成」。
#: ⚠️ 这几个字符串必须和 watch() 里的 return 保持一致，改一处就要改另一处。
_FAILURE_TEXTS: tuple[str, ...] = (
    "这个视频我打不开…",
    "这个视频我下不下来…",
    "这个我没看成…",
    "视频我打开了一点，但画面取不出来…",
    "我这台机器上找不到 ffmpeg，看不了视频…",
    "我这会儿看不了…",
)

#: 网易云「听歌」路径的失败文案（与视频分开：不写缓存、不记「已经评价过」）
_MUSIC_FAILURE_TEXTS: tuple[str, ...] = (
    "这首歌我打不开…",
    "这首歌我没听成…",
    "我这会儿听不了…",
)
#: 听歌额度提示（check_music_budget 返回，前缀匹配）——不是成功评价，不记「已说过」。
_MUSIC_LIMIT_PREFIX = "今天的听歌 token 额度用完了"


def _is_music_failure(text: Any) -> bool:
    """听歌返回的是不是失败/额度提示（不是可用的评价）。

    2026-12-31 修：原来只比对 _MUSIC_FAILURE_TEXTS，额度提示会被当成「评价已发出」
    写进 _spoke_at，后面几分钟她以为已经说过了。
    """
    s = str(text or "").strip()
    return (s in _MUSIC_FAILURE_TEXTS or s.startswith(_MUSIC_LIMIT_PREFIX)
            or s.startswith("刚看过/听过一个，还要等 ") or s.startswith("刚看过一个，还要等 "))


def _is_video_non_review(text: Any) -> bool:
    """2027-01-01（v0.8.5）：视频路径返回的是不是失败/额度拒绝/太长拒绝，而不是一份评价。

    这些句子会照常说给用户听，但不能当「看完了」写进评价参考、缓存引用目标或「已说过」记账。
    """
    s = str(text or "").strip()
    if s in _FAILURE_TEXTS:
        return True
    if (s.startswith("今天已经看了 ") or s.startswith("今天的 token 额度用完了")
            or s.startswith("刚看过一个，还要等 ")):
        return True
    return bool(re.fullmatch(r"《.*》有 \d+ 分钟，太长了。", s, re.S))


#: 参考页，B站对 referer 校验很严
_REFERER = "https://www.bilibili.com/"

#: 抖音分享文案里的固定套话。整段分享文本都算「卡片内容」，不是用户说的话。
_DOUYIN_SHARE_HINTS = (
    "复制打开抖音",
    "打开Dou音",
    "打开抖音",
    "复制此链接",
    "直接观看视频",
    "长按复制此条消息",
)


def _bare_residue(text: str) -> str:
    """剥掉视频链接和分享卡片套话，返回「用户真正说的话」。

    Args:
        text: 聊天消息纯文本（已确认含视频链接）。

    Returns:
        str: 剩下的用户文字；空/很短说明这条消息只是在分享链接。
    """
    # Planner 里的真实聊天消息带 `<message ...>...</message>` 包裹，先剥掉标签
    text = re.sub(r"</?message\b[^>]*>", " ", text or "")
    rest = text
    # 抖音分享文案形如：
    #   `3.33 复制打开抖音，看看【作者的作品】标题 https://v.douyin.com/xxx/ xse:/ :5pm c@a.nq 11/06`
    # 标题不在【】里，按普通规则剥不干净；先去掉链接前的套话整段，
    # 链接后再剥掉随机分享码，剩下的才是用户补的话。
    if any(hint in text for hint in _DOUYIN_SHARE_HINTS):
        m = LD._DOUYIN_SHORT_RE.search(text) or LD._DOUYIN_URL_RE.search(text)
        if m:
            before = text[:m.start()]
            after = text[m.end():].lstrip("/")
            # 只丢掉分享卡片套话（及它前面的发布时间数字），用户写在卡片前面的真话要留下
            cut = min(
                (before.find(h) for h in _DOUYIN_SHARE_HINTS if h in before),
                default=-1,
            )
            if cut >= 0:
                prefix = re.sub(r"(?:^|\s)\d+(?:\.\d+)?\s*$", " ", before[:cut]).strip()
                before = prefix
            rest = before + " " + after

    rest = LD.strip_links(rest)
    # 裸 BV/av 号同样属于「链接」，否则只发 BV 号会被当成用户在说话
    rest = LD._BV_RE.sub(" ", rest)
    rest = LD._AV_RE.sub(" ", rest)
    for marker in LD.ANNOTATED_MARKERS:
        if marker in rest:
            rest = rest.split(marker)[0]
    rest = rest.replace("【小程序】", "").strip()
    # 剥掉卡片标题。⚠️ 方括号可能**不配对地嵌套**：
    #   【【AI娘在大学】1~4集合篇-哔哩哔哩】 https://b23.tv/xxx
    # 正则 `【[^】]*】` 只吃掉「【【AI娘在大学】」，
    # 留下「1~4集合篇-哔哩哔哩】」被判成用户说的话，抑制就失效了。
    # 改用「从第一个【删到最后一个】」——一次吃掉整块，不管嵌套。
    while "【" in rest and "】" in rest:
        left = rest.find("【")
        right = rest.rfind("】")
        if right < left:
            break
        rest = rest[:left] + rest[right + 1:]
    # 抖音分享码：xse:/、:5pm、c@a.nq、11/06
    rest = re.sub(r"\b[A-Za-z]{1,5}:/", " ", rest)
    rest = re.sub(r"\b[A-Za-z]\d?@[A-Za-z0-9.]+", " ", rest)
    rest = re.sub(r":\d{1,2}[A-Za-z]{2}\b", " ", rest)
    rest = re.sub(r"\b\d{1,2}/\d{1,2}\b", " ", rest)
    # @ 提及（分享文案后面常带一个 @机器人昵称）不是用户说的话
    rest = re.sub(r"@\S+", " ", rest)
    # 剥掉「链接:」「分享」这类卡片固定文字
    for noise in ("哔哩哔哩", "链接:", "链接：", "分享", "http"):
        rest = rest.replace(noise, "")
    return rest.strip(" :：·.,，。[]【】\t\r\n")


def _build_review_guide(kind: str, style: str, ref_text: str) -> str:
    """按内容类型（music/video）与回答风格（brief/detailed/deep）拼最终回复引导。

    2026-12-31（v0.6.8）：之前无论配置什么风格都按 brief 压长度；现在按风格分档，
    但每档仍保持「每条一句话 / 句中最多一个逗号」，避免宿主规则断句超过 8 段。
    """
    key = str(style or "brief").strip().lower()
    if key not in ("brief", "detailed", "deep"):
        key = "brief"
    table = MUSIC_REVIEW_STYLE_GUIDE if kind == "music" else VIDEO_REVIEW_STYLE_GUIDE
    return table[key] + str(ref_text)


def _tool_review_guide(kind: str, style: str) -> str:
    """2026-12-31（v0.7.1）：工具 note 用的风格说明。

    直接复用 _build_review_guide，但不带末尾「下面只是给你回忆的参考…：」那句
    （工具 note 里的参考是上面的 message，不是再挂一段正文），并按配置的
    回答风格自动选 brief/detailed/deep，不再把工具 note 写死成 brief。
    """
    body = _build_review_guide(kind, style, "")
    cut = body.find("下面只是给你回忆的参考")
    if cut >= 0:
        body = body[:cut]
    return body.rstrip("，,：: ")


class SeePlugin(MaiBotPlugin):
    """让麦麦真的看完视频再说话。"""

    config_model = SeeConfig

    def __init__(self) -> None:
        """初始化（此时还没有 ctx）。

        ⚠️ 必须调 super().__init__()：基类要初始化 _dynamic_api_components 等
        注册期字段。漏掉它，宿主在 get_components() 阶段就会 AttributeError，
        而这个异常发生在第三方 Runner 进程内，会连带把所有第三方插件搞停。
        """
        super().__init__()
        self._store: Store | None = None
        self._ffmpeg = ""
        self._semaphore = asyncio.Semaphore(1)
        #: 逐段看时每段调模型的闸门（见 CHUNK_CONCURRENCY）
        self._llm_gate = asyncio.Semaphore(CHUNK_CONCURRENCY)
        self._tasks: set[asyncio.Task] = set()
        self._cred_store: Any = None
        #: 正在处理的视频（key -> Task），防止钩子和工具重复跑同一个。
        self._inflight: dict[str, asyncio.Task] = {}
        #: 2026-12-31（v0.8.0）：正在后台看的视频（缓存键 -> 信息）。工具路的长视频 / 软超时交接 / 后台排队都在这里。
        self._bg_watch: dict[str, dict[str, Any]] = {}
        #: 2026-12-31（v0.8.1）：会话 -> {视频 ref.key -> {message_id, ts}}；记录发来视频链接那条消息的 ID，后台评价第一条引用它。
        self._link_msg_ids: dict[str, dict[str, dict[str, Any]]] = {}
        #: 2026-12-31（v0.8.1）：会话 -> 待引用的后台评价首条（首条发出前由 _speak_review_parts 放，send_service.before_send 钩子消费）。
        self._bg_quote_pending: dict[str, dict[str, Any]] = {}
        #: 2027-01-01（v0.8.3）：会话 -> 后台评价开始直发的时间戳；用来拦截迟到的「还在看」进度确认。
        self._bg_review_sent_at: dict[str, float] = {}
        #: 2027-01-01（v0.8.3）：会话 -> Replyer 生成的进度确认（ts + 归一化全文）；出站前按气泡核对是否已过时。
        self._watch_progress_acks: dict[str, list[dict[str, Any]]] = {}
        #: 2027-01-01（v0.8.3）：会话 -> 正在由插件自己发出的后台评价气泡（归一化文本），出站钩子绝不动它们。
        self._bg_review_sending: dict[str, set[str]] = {}
        #: 2027-01-01（v0.8.4）：工具路同步看完视频、由普通 reply 直接发出的评价，也强制首条挂原视频引用。
        #: 会话 -> {target, ref, ts}：fresh 看完且拿到原视频消息 ID 时记下（Planner 还没选 reply）。
        self._direct_video_quote_target: dict[str, dict[str, Any]] = {}
        #: 会话 -> {target, ts}：Planner 的 reply 已被 keep_review_detail 保住，等 Replyer 定稿。
        self._direct_video_quote_armed: dict[str, dict[str, Any]] = {}
        #: 会话 -> [{target, texts, ts}]：Replyer 已定稿的待出站文本（整条 + 首段），首条气泡命中即消费。
        self._direct_video_quote_ready: dict[str, list[dict[str, Any]]] = {}
        #: 待认领的链接：会话 -> (VideoRef, 时间戳)。
        #: 群里常见「先发卡片，再单独 @ 一句」，两条消息分开；
        #: 链接那条没有 @，@ 那条没有链接，谁都触发不了。
        #: 所以把链接先存着，等后面的 @ 消息来认领。
        self._pending: dict[str, tuple[Any, float]] = {}
        #: 待认领的网易云音乐链接：会话 -> (MusicRef, 时间戳)。与视频分开存，互不覆盖。
        #: 网易云待 @ 认领：stream_key → (mref, ts, 发链接人的 uid)。只认同一个人认领。
        self._music_pending: dict[str, tuple[Any, float, str]] = {}
        #: 解析评价发出时间：会话 -> 时间戳（见 SPOKE_SUPPRESS_SECONDS）。
        #: 放内存即可——重载丢掉最多导致一次多余注入，无副作用。
        self._spoke_at: dict[str, float] = {}
        #: 2026-12-31（v0.7.1）：会话 -> "video" / "music"，给「别重看/别重听」提示按类型选文案和工具名。
        self._spoke_kind: dict[str, str] = {}
        #: 2027-01-01（v0.8.5）：会话 -> 刚评价的 ref.key；同一会话很快发来另一条视频时，不能拿旧的「别重看」压新视频。
        self._spoke_ref: dict[str, str] = {}
        #: 本轮是否刚给 Planner 注入过「裸链接别接」：会话 -> 时间戳。
        #: 给 planner.after_response 用：模型没听话仍要 reply 时改成 wait。
        self._bare_suppress: dict[str, float] = {}
        #: 2026-12-31（v0.6.2）：刚调过 watch_video_link 的会话 -> 时间戳；回复出站前轻摘开头「看完了/听完了」。
        self._watch_reply_pending: dict[str, float] = {}
        #: 2026-12-31（v0.6.4）：刚看完/听完的完整感受（会话 -> {ts, kind, answer}）。
        #: Planner 随后调 reply 时，用它补全 reply_intent 并把过短的「简短表达」升成「正常回复」。
        self._watch_review_details: dict[str, dict[str, Any]] = {}

    # ---------------- 生命周期 ----------------

    async def on_load(self) -> None:
        """注入上下文后建 store、找 ffmpeg、清残留。"""
        data_dir = self._data_dir()
        self._store = Store(data_dir)
        self._cred_store = LG.CredentialStore(data_dir / "credential.json")
        self._ffmpeg = ST.find_ffmpeg(str(self._cfg().runtime.ffmpeg_path), self.ctx.logger)
        concurrency = max(1, int(self._cfg().budget.max_concurrent))
        self._semaphore = asyncio.Semaphore(concurrency)
        self._clean_stale(data_dir)
        await self._persona_probe()
        # 2026-12-12：预热宿主 is_bot_self 的首次调用——它第一次要建 DB 会话查账号表，
        # 放在这里付，别让第一条 @ 消息在 1000ms 的钩子里付（见模块顶部那段注释）。
        _load_host_identity_helpers()   # 模块导入期没拿到的话，这里再试一次
        try:
            if _HOST_BOT_ACCOUNTS is not None:
                _HOST_BOT_ACCOUNTS("qq")
        except Exception as exc:  # noqa: BLE001 - 预热失败不影响加载
            self.ctx.logger.debug("看视频：预热宿主账号表失败（忽略）%s", exc)
        if self._ffmpeg:
            self.ctx.logger.info(
                "看视频已加载：ffmpeg=%s，看多细=%s，转写模式=%s",
                self._ffmpeg, self._cfg().frames.read_depth, self._cfg().asr.mode,
            )
        else:
            self.ctx.logger.warning("看视频已加载，但没有可用的 ffmpeg：视频解析会返回明确错误而不是静默降级")

    async def on_unload(self) -> None:
        """卸载：取消后台任务。"""
        for task in list(self._tasks):
            task.cancel()
        self._tasks.clear()
        self.ctx.logger.info("看视频已卸载")

    async def on_config_update(self, scope: str, config_data: dict, version: str) -> None:
        """配置热更新。

        Args:
            scope: 作用域。
            config_data: 新配置。
            version: 版本。
        """
        self.ctx.logger.info("看视频配置更新：scope=%s version=%s", scope, version)
        if scope in ("self", ""):
            self._semaphore = asyncio.Semaphore(max(1, int(self._cfg().budget.max_concurrent)))

    # ---------------- 内部工具 ----------------

    def _cfg(self) -> SeeConfig:
        """读强类型配置，异常时用原始字典兜底。

        Returns:
            SeeConfig: 配置实例。
        """
        try:
            return self.config  # type: ignore[return-value]
        except Exception:  # noqa: BLE001
            self.set_plugin_config(self.get_plugin_config_data())
            return self.config  # type: ignore[return-value]

    @staticmethod
    def _direct_send_enabled(cfg: Any) -> bool:
        """自动直发兜底是否打开（默认关）。

        关着时：视频/网易云链接不抢发，交给 Bot 自己调 watch_video_link 工具；/see 命令照常可用。
        打开时：钩子认出链接后在后台看完/听完直接发评价（Bot 不调用工具时兜底）。
        """
        try:
            return bool(getattr(cfg.detect, "direct_send_enabled", False))
        except Exception:  # noqa: BLE001
            return False

    async def _persona_system(self) -> str:
        """读宿主当前人设卡，拼成系统提示；失败回退空串（用默认口吻）。

        开关：answer.persona_voice。人设实时读——换人设，讲视频的口吻自动跟着换。

        Returns:
            str: 系统提示；空串 = 不注入。
        """
        try:
            persona = await self.ctx.personality.get_current()
        except Exception as exc:  # noqa: BLE001
            self.ctx.logger.warning("看视频：读人设失败，这次用默认口吻 %s", exc)
            return ""
        text = VS.persona_system_text(persona)
        if text:
            self.ctx.logger.info(
                "看视频：口吻跟随人设「%s」（%d 字）",
                str((persona or {}).get("name") or "未知"), len(text),
            )
        else:
            self.ctx.logger.warning("看视频：人设内容为空，这次用默认口吻")
        return text

    async def _persona_probe(self) -> None:
        """加载时探一次人设能力：权限没配好当场在日志里说清，不等到第一次看视频才发现。"""
        try:
            persona = await self.ctx.personality.get_current()
        except Exception as exc:  # noqa: BLE001
            self.ctx.logger.warning(
                "看视频：人设口吻不可用（宿主不支持或没授权 personality.get_current），"
                "开关打开时也会回退默认口吻 %s", exc,
            )
            return
        name = str((persona or {}).get("name") or "")
        self.ctx.logger.info("看视频：人设口吻可用（当前人设：%s）", name or "未命名")

    def _credential(self) -> Any:
        """构造 B站凭据对象（取字幕要用）。

        ⚠️ **未登录拿不到 CC 字幕**（2026-12-02 实测：四个视频 subtitle 全为空）。
        没填 SESSDATA 就返回 None，取字幕会静默失败，然后按 fallback 走转写或纯画面。

        Returns:
            Any: 填了 SESSDATA 返回简易凭据对象，否则 None。
        """
        # 优先级：扫码登录存的 > 配置里手填的
        store = getattr(self, "_cred_store", None)
        if store is not None:
            saved = store.load()
            if saved is not None and saved.ok:
                return saved

        cfg = self._cfg().credential
        if not str(cfg.sessdata or "").strip():
            return None

        class _SimpleCred:
            """够 _cookie_header 用的最小凭据。"""

            def __init__(self) -> None:
                """从配置读四个字段。"""
                self.sessdata = str(cfg.sessdata or "")
                self.bili_jct = str(cfg.bili_jct or "")
                self.buvid3 = str(cfg.buvid3 or "")
                self.dedeuserid = str(cfg.dedeuserid or "")

        return _SimpleCred()

    def _data_dir(self) -> Path:
        """插件持久化目录。

        Returns:
            Path: 目录路径。
        """
        try:
            base = Path(str(self.ctx.paths.plugin_data_dir))
        except Exception:  # noqa: BLE001
            base = Path.cwd() / "data" / "plugins" / PLUGIN_ID
        base.mkdir(parents=True, exist_ok=True)
        return base

    def _clean_stale(self, data_dir: Path) -> None:
        """清掉过期的临时目录。

        finally 挡不住进程被杀的情况，这是兜底。

        Args:
            data_dir: 数据目录。
        """
        tmp_root = data_dir / "tmp"
        if not tmp_root.exists():
            return
        limit = float(self._cfg().runtime.stale_after_minutes) * 60.0
        now = time.time()
        for child in tmp_root.iterdir():
            try:
                if child.is_dir() and (now - child.stat().st_mtime) > limit:
                    shutil.rmtree(child, ignore_errors=True)
            except Exception:  # noqa: BLE001
                continue

    async def _speak(self, stream_id: str, text: str) -> bool:
        """发一条**她说的**消息（会进她的对话历史）。

        用在「我看完了，这个视频讲的是…」这类**属于她的话**上。
        传 sync_to_maisaka_history=True + guided_reply，她下一轮才知道自己说过。

        Args:
            stream_id: 目标会话。
            text: 文本。

        Returns:
            bool: 真的交给宿主发送成功返回 True；空内容或发送异常返回 False。
        """
        return await self._send(stream_id, text, sync=True)

    async def _speak_review_parts(self, stream_id: str, text: str, *, quote_target: str = "") -> bool:
        """2026-12-31（v0.8.0）：后台直发长评价时按行拆成最多 3 条气泡，逐条进对话历史。

        2026-12-31（v0.8.1）：`quote_target` 非空时，只给第一条气泡挂引用（引用原视频链接那条消息），
        后续气泡不引用。具体引用参数由 send_service.before_send 钩子 quote_bg_review_first 写入。

        Returns:
            bool: 至少第一条气泡真的发出返回 True；空内容或第一条就失败返回 False。
        """
        raw = str(text or "").strip()
        if not raw:
            return False
        parts = [ln.strip() for ln in raw.splitlines() if ln.strip()]
        if len(parts) <= 1:
            parts = [raw]
        elif len(parts) > 3:
            step = (len(parts) + 2) // 3
            parts = [" ".join(parts[i:i + step]) for i in range(0, len(parts), step)][:3]
        # 2027-01-01（v0.8.3）：从第一句开始发出就算「后台评价已经在聊天里了」。
        # Planner 的「在看了/等我回来」确认可能还在 Replyer 里排队；出站钩子按下这个时间拦迟到的进度话术。
        sent_table = getattr(self, "_bg_review_sent_at", None)
        if not isinstance(sent_table, dict):
            sent_table = {}
            self._bg_review_sent_at = sent_table
        sent_table[stream_id] = time.time()
        table = getattr(self, "_bg_quote_pending", None)
        if not isinstance(table, dict):
            table = {}
            self._bg_quote_pending = table
        delivered = False
        for i, part in enumerate(parts):
            if i:
                await asyncio.sleep(0.35)
            token = ""
            if i == 0 and str(quote_target or "").strip():
                token = uuid.uuid4().hex
                now = time.time()
                for k in [k for k, v in table.items()
                          if not isinstance(v, dict) or now - float(v.get("ts") or 0.0) > BG_QUOTE_TTL_SECONDS]:
                    table.pop(k, None)
                table[stream_id] = {
                    "token": token, "target": str(quote_target).strip(),
                    "text": part.strip(), "ts": now,
                }
            active = getattr(self, "_bg_review_sending", None)
            if not isinstance(active, dict):
                active = {}
                self._bg_review_sending = active
            part_norm = _progress_ack_norm(part)
            if part_norm:
                active.setdefault(stream_id, set()).add(part_norm)
            try:
                ok = await self._speak(stream_id, part)
                if ok is False:
                    self.ctx.logger.warning(
                        "看视频：后台评价第 %d/%d 条没有发出去，停止后续气泡", i + 1, len(parts)
                    )
                    break
                delivered = True
            finally:
                cur_active = active.get(stream_id)
                if isinstance(cur_active, set):
                    cur_active.discard(part_norm)
                    if not cur_active:
                        active.pop(stream_id, None)
                if token:
                    cur = table.get(stream_id)
                    if isinstance(cur, dict) and cur.get("token") == token:
                        table.pop(stream_id, None)
        if not delivered:
            # 一条都没送达：撤回「后台评价已在发」的时间戳，避免过时拦截误伤正常进度回复。
            if isinstance(sent_table, dict) and sent_table.get(stream_id) is not None:
                sent_table.pop(stream_id, None)
        return delivered

    async def _notice(self, stream_id: str, text: str) -> bool:
        """发一条**系统回执**（不进她的对话历史）。

        ⚠️ 2026-12-02 修（主人现场：「为什么命令的消息她自己能看到」）：

        原来所有输出都走 sync_to_maisaka_history=True，于是
        「正在申请登录二维码…」「用B站手机客户端扫码…」这些**给用户看的操作回执**
        全都进了她的上下文。后果有两个：
          1. 她下一轮会读到「我正在申请二维码」，以为自己真说过这句话；
          2. 这类回执挤占上下文，还可能被 Planner 当成聊天内容接着往下聊。

        区分标准很简单：
          · 这句话是**她想说的**（看完视频的评价）→ _speak，进历史；
          · 这句话是**系统在告诉用户发生了什么**（二维码、状态、报错）→ _notice，不进。

        Args:
            stream_id: 目标会话。
            text: 文本。

        Returns:
            bool: 真的交给宿主发送成功返回 True；否则 False。
        """
        return await self._send(stream_id, text, sync=False)

    async def _send(self, stream_id: str, text: str, *, sync: bool) -> bool:
        """统一的发送实现。

        Args:
            stream_id: 目标会话。
            text: 文本。
            sync: 是否同步进 Maisaka 对话历史。

        Returns:
            bool: 成功交给宿主发送返回 True；空内容或发送异常返回 False。
        """
        # ⚠️ 2026-12-03 现场：分析跑完了（vlm 返回 169 字），但消息没发出去，
        # 日志里连一条发送记录都没有。原来这里空 stream_id/text 是**静默 return**，
        # 出问题完全看不见。现在每一步都留痕。
        if not stream_id:
            self.ctx.logger.warning("看视频：发送跳过——stream_id 为空（text %d 字）", len(text or ""))
            return False
        if not text:
            self.ctx.logger.warning("看视频：发送跳过——text 为空（stream %s）", stream_id[:12])
            return False
        try:
            await self.ctx.call_capability(
                "send.text",
                text=text,
                stream_id=stream_id,
                sync_to_maisaka_history=sync,
                maisaka_source_kind="guided_reply" if sync else "plugin_send",
            )
            self.ctx.logger.info("看视频：已发送 %d 字到 %s（sync=%s）", len(text), stream_id[:12], sync)
            return True
        except Exception as exc:  # noqa: BLE001
            self.ctx.logger.warning("看视频：发送失败（已忽略）%s", exc)
            return False

    def _spawn(self, coro: Any) -> None:
        """把协程丢到后台跑，并记账以便卸载时取消。

        Args:
            coro: 协程对象。
        """
        task = asyncio.create_task(coro)
        self._tasks.add(task)
        task.add_done_callback(self._tasks.discard)

    # ---------------- 核心流程 ----------------

    def _video_cache_key(self, ref: Any, stream_id: str, cfg: SeeConfig, ask: str = "") -> str:
        """视频缓存键：会话 + 回答风格/长度/人设/时间戳/朗读深度 + 本轮问法哈希。

        2026-12-31（v0.7.1）：原来只是 ref.key / ref.key@会话，换回答风格（brief→detailed/deep）、
        换问法或换会话都会命中旧视频缓存，且写全局 ref.key 会跨会话串结果。
        这里改成和 _music_cache_key 同思路：同一视频同一风格同一问法才算命中。
        """
        base = ref.key + ("@" + str(stream_id) if stream_id else "")
        ans = getattr(cfg, "answer", None)
        frames = getattr(cfg, "frames", None)
        sig = "|".join([
            str(getattr(ans, "style", "")),
            str(getattr(ans, "max_chars", "")),
            "1" if bool(getattr(ans, "persona_voice", False)) else "0",
            "1" if bool(getattr(ans, "include_timestamps", False)) else "0",
            str(getattr(frames, "read_depth", "")),
            " ".join(str(ask or "").split()),
        ])
        digest = hashlib.sha1(sig.encode("utf-8")).hexdigest()[:12]
        return base + "#" + digest

    async def watch(
        self, ref: LD.VideoRef, stream_id: str, *, ask: str = ""
    ) -> tuple[str, bool, bool]:
        """看一个视频。

        Args:
            ref: 视频引用。
            stream_id: 回哪个会话。
            ask: 用户的具体问题（可选）。

        Returns:
            tuple[str, bool, bool]:（要说的话, 是不是这次真的看了）。
            **fresh=True 表示会发给用户**（含缓存命中重发）；
            fresh=False 表示别人在发，调用方不用再说一遍。
            from_cache=True 表示缓存命中（已发过），False 表示这次真跑了。
        """
        cfg = self._cfg()
        store = self._store
        if store is None:
            return "我这会儿看不了…", True, False

        # ① 缓存（v0.7.1：键含会话 + 回答风格/档位/问法；不再用全局 ref.key 兜底，避免换风格/换会话拿到旧评价）
        cache_key = self._video_cache_key(ref, stream_id, cfg, ask)
        cached = store.get(cache_key, cfg.budget.cache_ttl_hours)
        if cached is not None and cached.answer:
            self.ctx.logger.info("看视频：缓存命中 %s（直接发缓存结果）", ref.key)
            # fresh=True：缓存命中也发（用户重新分享就是想再看）
            # 2026-12-03 现场：同一条链接触发两次 _handle，
            # 第一次跑完 + 发出去，第二次命中缓存又把同一段话发了一遍。
            return cached.answer, True, True  # (answer, fresh, from_cache)

        # ①.5 去重：同一个视频正在处理中，就等它，别再跑一遍。
        #
        # ⚠️ 2026-12-02 现场：私聊里发链接，**钩子和 Planner 工具会同时触发**——
        # 钩子 15:38:37 失败发出「这个我没看成」，工具 15:38:54 才成功。
        # 用户看到的是失败那句，以为没看成，其实另一条路径成了。
        # 两条路径跑同一个视频，既浪费 token 又互相打架。
        existing = self._inflight.get(cache_key)
        if existing is not None and not existing.done():
            self.ctx.logger.info("看视频：%s 正在处理中，等它", ref.key)
            try:
                answer = await asyncio.shield(existing)
                # ⚠️ fresh=False：结果由先到的那个调用方负责发，
                # 等待者只拿答案，不再发一遍（否则就是两条一样的消息）。
                return answer, False, False
            except asyncio.CancelledError:
                current = asyncio.current_task()
                if current is not None and current.cancelling():
                    # 是我们自己（等待者）被取消，正常向上传播
                    raise
                # 先到的那个调用方被取消了（占位 future 被 cancel）：
                # 不挂死在这里，继续往下自己接手跑流水线
            except Exception:  # noqa: BLE001
                pass

        # ② 预算
        reason = store.check_budget(cfg.budget.daily_video_limit, cfg.budget.daily_token_budget)
        if reason:
            return reason, True, False

        if not self._ffmpeg:
            return "我这台机器上找不到 ffmpeg，看不了视频…", True, False

        # S3: 先占位登记再进信号量
        _placeholder = asyncio.get_event_loop().create_future()
        self._inflight[cache_key] = _placeholder
        try:
            async with self._semaphore:
                # 回查缓存：排队期间可能已有人跑完
                _c2 = store.get(cache_key, cfg.budget.cache_ttl_hours) if store else None
                if _c2 is not None and _c2.answer:
                    if not _placeholder.done(): _placeholder.set_result(_c2.answer)
                    self._inflight.pop(cache_key, None)
                    return _c2.answer, False, True
                # 2027-01-01（v0.8.5）：预算/日额度必须在拿到闸门后再查一次。
                # 入闸前 A 还在跑、还没 record；排队等在这里的 B 当时看到的是旧计数，A 一完成 B 再跑就超限。
                _reason2 = store.check_budget(cfg.budget.daily_video_limit, cfg.budget.daily_token_budget)
                if _reason2:
                    if not _placeholder.done():
                        _placeholder.set_result(_reason2)
                    if self._inflight.get(cache_key) is _placeholder:
                        self._inflight.pop(cache_key, None)
                    return _reason2, True, False
                # 冷却也在闸门内复查：A 刚跑完写下 last_watch_at，排队等闸门的 B 不能拿入闸前的旧值直接开跑。
                _det_cd = getattr(cfg, "detect", None)
                _cd_sec = float(getattr(_det_cd, "cooldown_seconds", 0.0) or 0.0)
                _cool2 = store.cooldown_left(_cd_sec) if _cd_sec > 0 else 0.0
                if _cool2 > 0:
                    _cool_msg = f"刚看过一个，还要等 {int(_cool2)} 秒才能再看。"
                    if not _placeholder.done():
                        _placeholder.set_result(_cool_msg)
                    if self._inflight.get(cache_key) is _placeholder:
                        self._inflight.pop(cache_key, None)
                    return _cool_msg, True, False
                workdir = self._data_dir() / "tmp" / uuid.uuid4().hex
                task: asyncio.Task = asyncio.create_task(
                    self._run_pipeline(ref, stream_id, workdir, ask, cfg, store)
                )
                self._inflight[cache_key] = task
                try:
                    # 走完整流水线 = 这次真的看了，fresh=True
                    result = await task
                    if not _placeholder.done(): _placeholder.set_result(result)
                    return result, True, False
                except BaseException as _exc:
                    if not _placeholder.done():
                        if isinstance(_exc, asyncio.CancelledError):
                            _placeholder.cancel()
                        else:
                            _placeholder.set_exception(_exc)
                    raise
                finally:
                    if self._inflight.get(cache_key) is task:
                        self._inflight.pop(cache_key, None)
        finally:
            # 排队等信号量时被取消也要清掉占位，否则后来者会永远 await 一个不会完成的 future
            if not _placeholder.done():
                _placeholder.cancel()
            if self._inflight.get(cache_key) is _placeholder:
                self._inflight.pop(cache_key, None)

    async def _run_pipeline(
        self,
        ref: LD.VideoRef,
        stream_id: str,
        workdir: Path,
        ask: str,
        cfg: SeeConfig,
        store: Store,
    ) -> str:
        """跑流水线并把异常翻译成人话（返回纯文本，fresh 由调用方判定）。

        Args:
            ref: 视频引用。
            stream_id: 会话。
            workdir: 临时目录。
            ask: 用户问题。
            cfg: 配置。
            store: 存储。

        Returns:
            str: 要说的话。
        """
        try:
            workdir.mkdir(parents=True, exist_ok=True)
            return await self._pipeline(ref, stream_id, workdir, ask, cfg, store)
        except RS.ResolveError as exc:
            self.ctx.logger.warning("看视频：解析失败 %s %s", ref.key, exc)
            # 失败就直说，不编理由、不让对方猜原因。
            # 失败次数仍记在 store 里（供 /see status 查看），但不进对话。
            store.record_failure()
            return "这个视频我打不开…"
        except ST.StreamError as exc:
            self.ctx.logger.warning("看视频：取帧失败 %s %s", ref.key, exc)
            store.record_failure()
            return "这个视频我下不下来…"
        except VS.VisionError as exc:
            self.ctx.logger.warning("看视频：模型调用失败 %s %s", ref.key, exc)
            store.record_failure()
            return "这个我没看成…"
        except Exception as exc:  # noqa: BLE001
            self.ctx.logger.error("看视频：未预期错误 %s %s\n%s", ref.key, exc, traceback.format_exc())
            store.record_failure()
            return "这个我没看成…"
        finally:
            if not cfg.runtime.keep_debug_files:
                shutil.rmtree(workdir, ignore_errors=True)

    async def _pipeline(
        self,
        ref: LD.VideoRef,
        stream_id: str,
        workdir: Path,
        ask: str,
        cfg: SeeConfig,
        store: Store,
    ) -> str:
        """完整流水线：解析 → 听懂 → 看画面 → 生成回答。

        Args:
            ref: 视频引用。
            stream_id: 会话。
            workdir: 临时目录。
            ask: 用户问题。
            cfg: 配置。
            store: 存储。

        Returns:
            str: 要说的话。
        """
        # ① 解析元信息 + 字幕 + 直链（抖音匿名可用，Cookie 选填只增强文字）
        info = await RS.resolve(
            ref,
            self._credential(),
            quality=int(cfg.budget.prefer_quality),
            want_subtitle=bool(cfg.audio.prefer_subtitle),
            want_url=True,
            douyin_cookie=str(cfg.credential.douyin_cookie or ""),
        )

        max_duration = max(1, int(cfg.budget.max_duration_minutes)) * 60
        if info.duration > max_duration:
            # 只说事实，不加「你挑个短点的」——那是使唤人，不是她的语气。
            return f"《{info.title}》有 {int(info.duration // 60)} 分钟，太长了。"

        # ② 听懂内容（字幕 → ASR → 声音结构）
        # ⚠️ **有字幕就完全不碰音频**：不取音频流、不下载、不转写。字幕已经是逐句原文。
        audio_url = ""
        asr_mode = str(cfg.asr.mode or "fallback").strip().lower()
        need_asr = asr_mode == "always" or (asr_mode == "fallback" and not info.has_subtitle)
        # 图文作品没有音轨，不用去取音频
        if need_asr and not info.images:
            audio_url = await RS.fetch_dash_audio(info, self._credential())

        transcript = await AUD.understand(
            subtitle_lines=info.subtitle_lines,
            duration=info.duration,
            audio_url=audio_url,
            ffmpeg=self._ffmpeg,
            workdir=workdir,
            asr_mode=asr_mode,
            model_size=str(cfg.asr.model_size),
            device=str(cfg.asr.device),
            compute_type=str(cfg.asr.compute_type),
            download_root=self._data_dir() / "models",
            asr_timeout=float(cfg.asr.asr_timeout_seconds),
            max_audio_seconds=int(cfg.asr.asr_max_audio_seconds),
            detect_silence_flag=bool(cfg.audio.detect_silence),
            referer=info.referer or _REFERER,
            ua=info.user_agent,
            subtitle_source=str(info.extra.get("subtitle_source") or "subtitle"),
            logger=self.ctx.logger,
        )

        # 2026-12-31：把「字幕/转写到底有没有、从哪来、多少字」明确写进日志，别让主人猜。
        try:
            _src = str(getattr(transcript, "source", "none") or "none")
            _tlines = len(getattr(transcript, "lines", None) or [])
            _ttext = str(getattr(transcript, "text", "") or "")
            _tnote = str(getattr(transcript, "note", "") or "")
            if _src != "none" and _ttext.strip():
                self.ctx.logger.info(
                    "看视频：文字内容来源=%s，%d 行 / %d 字%s",
                    _src, _tlines, len(_ttext), ("（" + _tnote + "）") if _tnote else "",
                )
            else:
                self.ctx.logger.warning(
                    "看视频：没有拿到字幕/转写（%s），只能看画面",
                    _tnote or "没有字幕，也没有可用的音频流",
                )
        except Exception:  # noqa: BLE001
            pass

        # ②.5 取热门评论（补视频本身没有的信息）
        comments: list[str] = []
        if cfg.audio.fetch_comments and int(cfg.audio.comment_limit) > 0:
            comments = await RS.fetch_comments(
                info,
                self._credential(),
                limit=int(cfg.audio.comment_limit),
            )
            if comments:
                self.ctx.logger.info("看视频：取到 %d 条评论", len(comments))
            else:
                _cerr = str(info.extra.get("comments_error") or "").strip()
                self.ctx.logger.info(
                    "看视频：取到 0 条评论%s", ("（接口：" + _cerr + "）") if _cerr else ""
                )

        # ③ 抽帧：等间隔 + 自动放宽，覆盖全片
        #
        # 关键一句（照 dsh-bilibili-video-summary）：「视频过长时插件会自动放宽间隔以覆盖全片」。
        # 不是降 fps 硬扫几千帧，而是保证总帧数恒定、用更稀的间隔覆盖全片。
        depth = depth_of(cfg.frames.read_depth)
        if info.images:
            # 图文作品每张图固定按 3 秒折算，和视频的抽帧上限无关
            every = 3.0
        else:
            every = self._plan_interval(info.duration, depth, cfg)
        stamps = self._frame_stamps(info.duration, every, depth.scan_frames, len(info.images))
        total = len(stamps)

        # ⚠️ **并发 seek，不顺序扫全片**。
        # 顺序扫全片是 O(时长) 的：116 分钟要 325 秒，还超了 300s 超时。
        # -hwaccel auto 完全没加速——瓶颈是下载，不是解码。
        # 改成并发 seek：每个时间点单独 range 请求，O(帧数)，与视频多长无关。
        if info.images:
            # 抖音图文作品没有视频流，直接下载图片当帧用
            self.ctx.logger.info(
                "看视频：%s 是图文作品，下载 %d 张图", ref.key, len(info.images),
            )
            frame_paths = await ST.download_images(
                info.images,
                workdir / "scan",
                referer=info.referer or _REFERER,
                ua=info.user_agent,
                timeout=float(cfg.frames.extract_timeout_seconds),
                concurrency=int(cfg.frames.extract_concurrency),
                logger=self.ctx.logger,
            )
        else:
            self.ctx.logger.info(
                "看视频：%s 并发取 %d 帧（间隔 %.1fs，档位 %s）", ref.key, total, every, depth.label,
            )
            frame_paths = await ST.extract_many(
                self._ffmpeg,
                info.direct_url,
                stamps,
                workdir / "scan",
                edge_px=int(cfg.frames.scan_edge_px),
                concurrency=int(cfg.frames.extract_concurrency),
                timeout=float(cfg.frames.extract_timeout_seconds),
                referer=info.referer or _REFERER,
                ua=info.user_agent,
                logger=self.ctx.logger,
            )
        if not frame_paths:
            return "这个视频我下不下来…"

        # ④ 过滤空白帧 + 打时间戳
        frames = self._prepare_frames(frame_paths, stamps, cfg)
        if not frames:
            return "视频我打开了一点，但画面取不出来…"

        # ⑤ 看：一次看完 or 逐段看
        common = dict(
            title=info.title, owner=info.owner, duration=info.duration,
            transcript_source=transcript.source, has_speech=transcript.has_speech,
            media_type=str(info.extra.get("media_type") or "video"),
        )
        if depth.chunk_seconds > 0 and info.duration > depth.chunk_seconds:
            result, answer, used_frames = await self._read_in_chunks(
                frames, transcript, comments, ask, cfg, depth, every, workdir, **common,
            )
        else:
            result, answer, used_frames = await self._read_once(
                frames, transcript, comments, ask, cfg, every, workdir, **common,
            )

        # ⑥ 记账 + 缓存
        self.ctx.logger.info(
            "看视频：%s vlm 返回 %d 字（%d 张图，约 %d token）：%s",
            ref.key, len(answer), used_frames, result.tokens_estimate,
            answer[:80].replace("\n", " "),
        )
        store.record(result.tokens_estimate)
        cache_key = self._video_cache_key(ref, stream_id, cfg, ask)
        store.put(
            CachedResult(
                key=cache_key,
                title=info.title,
                answer=answer,
                style=str(cfg.answer.style),
                source=transcript.source,
                frames=used_frames,
                tokens=result.tokens_estimate,
            )
        )
        return answer

    # ---------------- 流水线零件 ----------------

    def _plan_interval(self, duration: float, depth: ReadDepth, cfg: SeeConfig) -> float:
        """算抽帧间隔：帧数不超过档位的 scan_frames，超了就等比放宽。

        Args:
            duration: 视频时长（秒）。
            depth: 档位。
            cfg: 配置（取 every_seconds 作为基准间隔）。

        Returns:
            float: 间隔秒。
        """
        every = max(0.5, float(cfg.frames.every_seconds))
        if duration > 0 and int(duration / every) > depth.scan_frames:
            relaxed = duration / depth.scan_frames
            self.ctx.logger.info(
                "看视频：时长 %.0fs，间隔 %.1fs -> %.1fs（帧数上限 %d）",
                duration, every, relaxed, depth.scan_frames,
            )
            every = max(0.5, relaxed)
        return every

    @staticmethod
    def _frame_stamps(
        duration: float,
        every: float,
        scan_frames: int,
        image_count: int = 0,
    ) -> list[float]:
        """算每个待取画面的时间点（秒）。

        Args:
            duration: 视频时长（秒）。
            every: 抽帧间隔（秒）。
            scan_frames: 视频最多取多少帧。
            image_count: 图文作品的图片张数；>0 时按每张 3 秒折算，与图片一一对应。

        Returns:
            list[float]: 时间点列表。
        """
        if image_count > 0:
            # 图文作品不能套用视频的 scan_frames 上限，否则超出的图片时间戳会全变成 0
            return [round(i * 3.0 + 1.5, 2) for i in range(image_count)]
        total = max(1, min(int(duration / every) if duration > 0 else 1, scan_frames))
        return [round(i * every + every / 2, 2) for i in range(total)]

    @staticmethod
    def _prepare_frames(frame_paths: list[Path], stamps: list[float], cfg: SeeConfig) -> list[_Frame]:
        """过滤空白帧，打时间戳，返回 (路径, 秒数)。

        ⚠️ 先过滤再打戳：序号要按**过滤后**的顺序编，否则模型看到 #1 #3 #5 会以为漏了。

        Args:
            frame_paths: 抽出来的帧。
            stamps: 每帧对应的秒数（按文件名序号索引）。
            cfg: 配置。

        Returns:
            list[tuple[Path, float]]: 非空白帧及其秒数，按时间顺序。
        """
        out: list[_Frame] = []
        for path in frame_paths:
            if FR.is_blank(path):
                continue
            try:
                idx = int(path.stem.split('_')[-1]) if '_' in path.stem else len(out)
            except ValueError:
                idx = len(out)
            ts = stamps[idx] if 0 <= idx < len(stamps) else 0.0
            if cfg.frames.stamp_timestamps:
                FR.stamp(path, len(out) + 1, ts)
            out.append((path, ts))
        return out

    def _pick_once_frames(
        self, frames: list[_Frame], want: int, every: float, media_type: str,
    ) -> list[_Frame]:
        """一次看完时挑图：视频按变化量精选；图文每张都是内容，保留全部（上限 24 张）。

        Args:
            frames: 全部非空白帧。
            want: 视频模式想精选到几张。
            every: 抽帧间隔。
            media_type: video / note。

        Returns:
            list[tuple[Path, float]]: 选中/保留的帧。
        """
        if media_type == "note":
            return frames[:NOTE_MAX_IMAGES]
        return self._select(frames, want, every)

    @staticmethod
    def _select(frames: list[_Frame], want: int, every: float) -> list[_Frame]:
        """按变化量精选到 want 张（保持时间顺序）。

        不足 want 张就原样返回；精选失败也原样返回（宁可多送，不可不看）。

        Args:
            frames: (路径, 秒数) 列表。
            want: 想要几张。
            every: 抽帧间隔（给打分换算用）。

        Returns:
            list[tuple[Path, float]]: 精选后的帧。
        """
        if len(frames) <= want:
            return frames
        scores = FR.score_frames([p for p, _ in frames], fps=1.0 / max(0.5, every))
        picked = {s.index for s in FR.pick_frames(scores, want, 1)}
        selected = [f for i, f in enumerate(frames) if i in picked]
        return selected or frames

    @staticmethod
    def _sheet_up(frames: list[_Frame], workdir: Path, tag: str) -> list[Path]:
        """把帧按 16 张一组拼成 4×4 拼图。

        Args:
            frames: (路径, 秒数) 列表（已按时间排序）。
            workdir: 输出目录。
            tag: 文件名前缀。

        Returns:
            list[Path]: 拼图路径；拼图失败退回逐帧。
        """
        if len(frames) <= 1:
            return [p for p, _ in frames]
        sheets: list[Path] = []
        for start in range(0, len(frames), SHEET_CELLS):
            chunk = frames[start:start + SHEET_CELLS]
            out = workdir / f"{tag}_sheet_{start // SHEET_CELLS + 1:02d}.jpg"
            if FR.build_sheet([p for p, _ in chunk], out, cols=4):
                sheets.append(out)
            else:
                # 2027-01-01（v0.8.5）：某一组拼图失败只退回这一组的原始帧，不能因为别的组成功就把这一组画面全丢掉。
                sheets.extend(p for p, _ in chunk)
        return sheets or [p for p, _ in frames]

    async def _read_once(
        self,
        frames: list[_Frame],
        transcript: Any,
        comments: list[str],
        ask: str,
        cfg: SeeConfig,
        every: float,
        workdir: Path,
        **meta: Any,
    ) -> tuple[VS.VisionResult, str, int]:
        """一次看完（短视频 / quick 档）。

        排版自动选：短视频帧数少，逐帧发看得更清楚；长视频帧多，拼图才不烧 token。

        Args:
            frames: 全部非空白帧。
            transcript: 转写结果。
            comments: 热门评论。
            ask: 用户问题。
            cfg: 配置。
            every: 抽帧间隔。
            workdir: 临时目录。
            **meta: title / owner / duration / transcript_source / has_speech。

        Returns:
            tuple: (结果, 回答, 送了几张图)。
        """
        want = max(1, int(cfg.frames.max_frames))
        media_type = str(meta.get("media_type") or "video")
        picked = self._pick_once_frames(frames, want, every, media_type)
        if media_type == "note" and len(frames) > len(picked):
            self.ctx.logger.info(
                "看视频：图文共 %d 张，只取前 %d 张", len(frames), len(picked),
            )

        layout = str(cfg.frames.layout or "auto").strip().lower()
        if layout == "auto":
            threshold = int(cfg.frames.auto_sheet_threshold_seconds)
            layout = "sheet" if float(meta["duration"]) > threshold else "multi"
            self.ctx.logger.info(
                "看视频：时长 %.0fs %s 阈值 %ds，自动选 %s",
                float(meta["duration"]), "超过" if float(meta["duration"]) > threshold else "不超过",
                threshold, layout,
            )
        images: list[Path] = [p for p, _ in picked]
        if layout == "sheet":
            images = self._sheet_up(picked, workdir, "full")
        if len(images) < len(picked):
            self.ctx.logger.info("看视频：%d 帧拼成 %d 张 4×4 图", len(picked), len(images))

        system_text = await self._persona_system() if cfg.answer.persona_voice else ""
        prompt = VS.build_prompt(
            transcript=AUD.timed_text(transcript),
            transcript_truncated=transcript.truncated,
            frame_count=len(images),
            comments=comments,
            style=str(cfg.answer.style),
            include_timestamps=bool(cfg.answer.include_timestamps),
            max_chars=int(cfg.answer.max_chars),
            persona_voice=bool(system_text.strip()),
            **meta,
        )
        if ask:
            prompt += f"\n另外，对方还问了：{ask}"

        self.ctx.logger.info("看视频：调 vlm（%d 张图，prompt %d 字）", len(images), len(prompt))
        result = await VS.describe(
            self.ctx,
            images,
            prompt=prompt,
            task_name=str(cfg.asr.task_name),
            model_name=str(cfg.asr.model_name),
            max_output_tokens=int(cfg.asr.max_output_tokens),
            temperature=float(cfg.asr.temperature),
            system=system_text,
        )
        return result, self._cap(result.text.strip(), cfg), len(images)

    async def _read_in_chunks(
        self,
        frames: list[_Frame],
        transcript: Any,
        comments: list[str],
        ask: str,
        cfg: SeeConfig,
        depth: ReadDepth,
        every: float,
        workdir: Path,
        **meta: Any,
    ) -> tuple[VS.VisionResult, str, int]:
        """逐段看（长视频 / standard、deep 档）。

        每段：这一段的字幕 + 这一段精选的帧（拼图）→ 观看笔记。
        最后：全部笔记 + 评论 → 汇总（纯文本，不送图）。

        某一段调用失败不致命：跳过它，汇总时说明「这几段没看成」。
        全部失败才算失败（抛 VisionError）。

        Args:
            frames: 全部非空白帧。
            transcript: 转写结果。
            comments: 热门评论。
            ask: 用户问题。
            cfg: 配置。
            depth: 档位。
            every: 抽帧间隔。
            workdir: 临时目录。
            **meta: title / owner / duration / transcript_source / has_speech。

        Returns:
            tuple: (结果, 回答, 送了几张图)。
        """
        duration = float(meta["duration"])
        n = max(2, int(duration // depth.chunk_seconds) + (1 if duration % depth.chunk_seconds else 0))
        n = min(n, depth.max_chunks)
        bounds = [duration * i / n for i in range(n + 1)]
        self.ctx.logger.info(
            "看视频：逐段看 %d 段（每段约 %.0f 分钟，每段最多 %d 帧）",
            n, depth.chunk_seconds / 60, depth.frames_per_chunk,
        )

        async def one(i: int) -> tuple[int, float, float, VS.VisionResult] | None:
            """看第 i 段（从 0 起）。失败返回 None。"""
            start, end = bounds[i], bounds[i + 1]
            last = i == n - 1
            seg = [f for f in frames if start <= f[1] < end or (last and f[1] >= start)]
            seg_lines = AUD.lines_between(transcript, start, end)
            if last:  # 最后一段把结尾之后残留的字幕行也收进来
                seg_lines += [(ts, t) for ts, t in transcript.lines if ts >= end]
            text, truncated = AUD.format_lines(seg_lines, depth.chars_per_chunk)
            picked = self._select(seg, depth.frames_per_chunk, every)
            images = self._sheet_up(picked, workdir, f"seg{i + 1:02d}")
            prompt = VS.build_chunk_prompt(
                index=i + 1, total=n, start=start, end=end,
                transcript=text, transcript_truncated=truncated,
                frame_count=len(images), notes_chars=depth.notes_chars, **meta,
            )
            async with self._llm_gate:
                result = await VS.describe(
                    self.ctx,
                    images,
                    prompt=prompt,
                    task_name=str(cfg.asr.task_name),
                    model_name=str(cfg.asr.model_name),
                    max_output_tokens=int(cfg.asr.max_output_tokens),
                    temperature=float(cfg.asr.temperature),
                    tokens_per_image=VS.TOKENS_PER_SHEET,
                )
            self.ctx.logger.info(
                "看视频：第 %d/%d 段 %s–%s 笔记 %d 字（%d 张图，约 %d token）",
                i + 1, n, VS.fmt_ts(start), VS.fmt_ts(end),
                len(result.text), len(images), result.tokens_estimate,
            )
            return i, start, end, result

        async def guarded(i: int) -> tuple[int, float, float, VS.VisionResult] | None:
            """把异常吞成 None——一段失败不该拖垮全片。"""
            try:
                return await one(i)
            except VS.VisionError as exc:
                self.ctx.logger.warning("看视频：第 %d/%d 段失败（跳过）%s", i + 1, n, exc)
                return None

        done = await asyncio.gather(*(guarded(i) for i in range(n)))
        ok = [item for item in done if item is not None]
        if not ok:
            raise VS.VisionError("逐段看：所有分段都失败了")
        notes = [(start, end, r.text) for _i, start, end, r in ok]
        seen = {item[0] for item in ok}
        unread = [(bounds[i], bounds[i + 1]) for i in range(n) if i not in seen]
        used = sum(r.frames for _i, _s, _e, r in ok)

        system_text = await self._persona_system() if cfg.answer.persona_voice else ""
        summary = VS.build_summary_prompt(
            notes=notes, comments=comments, unread=unread, ask=ask,
            style=str(cfg.answer.style),
            include_timestamps=bool(cfg.answer.include_timestamps),
            max_chars=int(cfg.answer.max_chars),
            title=meta["title"], owner=meta["owner"], duration=meta["duration"],
            persona_voice=bool(system_text.strip()),
        )
        self.ctx.logger.info("看视频：汇总 %d 段笔记（%d 字）", len(notes), len(summary))
        final = await VS.describe(
            self.ctx,
            [],
            prompt=summary,
            task_name=str(cfg.asr.task_name),
            model_name=str(cfg.asr.model_name),
            max_output_tokens=int(cfg.asr.max_output_tokens),
            temperature=float(cfg.asr.temperature),
            system=system_text,
        )
        total = final
        for _i, _s, _e, r in ok:
            total = total + r
        return total, self._cap(final.text.strip(), cfg), used

    @staticmethod
    def _cap(answer: str, cfg: SeeConfig) -> str:
        """按风格截断回答。

        ⚠️ 原来不分风格一律截到 max_chars×2（600 字），deep 档的「细讲」被砍没了。
        现在：brief 截 2 倍，detailed 截 4 倍，deep 不截（靠 max_output_tokens 兜底）。

        Args:
            answer: 模型输出。
            cfg: 配置。

        Returns:
            str: 截断后的回答。
        """
        # 2026-12-31（v0.6.2）：VLM/整理出来的评价若开头单独来一句「听完了/看完了」，轻摘掉再缓存/直发。
        answer = _strip_report_opener(answer)
        limit = int(cfg.answer.max_chars)
        if limit <= 0:
            return answer
        style = str(cfg.answer.style)
        if style == "deep":
            return answer
        cap = limit * (4 if style == "detailed" else 2)
        return answer[:cap] if len(answer) > cap else answer

    @HookHandler(
        "maisaka.replyer.after_response",
        name="see_trim_report_opener",
        description="刚用工具看完/听完的回复，开头若单独来一句「看完了/听完了」，轻轻摘掉",
        mode=HookMode.BLOCKING,
        order=HookOrder.LATE,
        error_policy=ErrorPolicy.SKIP,
        timeout_ms=800,
    )
    async def trim_report_opener(self, **kwargs: Any) -> dict[str, Any]:
        """2026-12-31（v0.6.1 现场）：提示词再怎么引导，模型仍可能先来一句「看完了」交作业。

        不再往提示词里堆禁令，改在出站前做一件小事：只摘掉开头那个汇报词，
        后面的评价原样保留。只对「刚调过 watch_video_link 的会话、第一份非空回复」生效，
        摘一次就清标记，不会误伤后面正常聊天里的「看完了」。
        """
        try:
            sid = str(kwargs.get("session_id") or kwargs.get("stream_id") or "")
            pending = getattr(self, "_watch_reply_pending", None)
            if not sid or not isinstance(pending, dict) or sid not in pending:
                return {"action": "continue"}
            ts = pending.get(sid)
            if ts is None:
                return {"action": "continue"}
            if time.time() - float(ts) > WATCH_REPLY_TTL_SECONDS:
                for k, v in list(pending.items()):
                    if v == ts:
                        pending.pop(k, None)
                return {"action": "continue"}
            response = str(kwargs.get("response") or "")
            # 2026-12-31（v0.6.8）：空回复不消费标记；不以汇报词开头不改写、也不消费标记，
            # 免得并发来的一条普通消息把真正的评价回复标记吃掉。
            if not response.strip():
                return {"action": "continue"}
            cleaned = _strip_report_opener(response)
            if not cleaned or cleaned == response:
                return {"action": "continue"}
            for k, v in list(pending.items()):
                if v == ts:
                    pending.pop(k, None)
            self.ctx.logger.info(
                "看视频：按需摘掉开头的汇报词（%d 字 → %d 字）", len(response), len(cleaned)
            )
            return {"action": "continue", "modified_kwargs": {**kwargs, "response": cleaned}}
        except Exception as exc:  # noqa: BLE001
            if "SHUTTING_DOWN" not in str(exc):
                self.ctx.logger.warning("看视频：摘汇报词失败（忽略）%s", exc)
            return {"action": "continue"}

    @HookHandler(
        "maisaka.replyer.after_response",
        name="see_drop_stale_watch_ack_response",
        description="后台评价已经发出后，中止 Replyer 还在补发的「收到，视频在看了/等我回来评价」进度话术",
        mode=HookMode.BLOCKING,
        order=HookOrder.LATE,
        error_policy=ErrorPolicy.SKIP,
        timeout_ms=800,
    )
    async def drop_stale_watch_ack_on_response(self, **kwargs: Any) -> dict[str, Any]:
        """2027-01-01（v0.8.3）：拦下看完之后才生成的「还在看」确认。

        现场（13:37）：watch_video_link 软超时转后台，工具 note 说「可以 wait 或只回一句还在看」，
        Planner 让 Replyer 回了「收到收到…视频在看了，等我一会儿回来评价！」。
        Replyer 重生成花了 ~7 秒，后台 VLM 先看完并直发了评价（29~31 秒），
        这句进度确认 31 秒才出站，变成「已经评价完却还在说视频在看了」。

        处理分两层：
          1) 这里（收到 Replyer 最终文本时）：若后台评价已开始直发，且这句只是进度确认，
             直接 abort 并把原因交还 Planner（别补发，没别的说就 wait）；
          2) 若 Replyer 完成时后台还没开始发，先记下这句；等真正出站前由
             `drop_stale_watch_ack_on_send` 再核对一次——如果这中间后台评价开始发了，
             就拦下它迟到的气泡。早于后台评价发出的确认照常放行（其他话可以先回）。
        只认短句进度确认；正式评价、普通聊天、插件自己的后台评价气泡都不动。
        """
        try:
            cfg = self._cfg()
            if not getattr(getattr(cfg, "plugin", None), "enabled", True):
                return {"action": "continue"}
            response = str(kwargs.get("response") or "")
            if not _looks_like_watch_progress_ack(response):
                return {"action": "continue"}
            sid = str(kwargs.get("session_id") or kwargs.get("stream_id") or "").strip()
            if not sid:
                return {"action": "continue"}
            now = time.time()
            sent_table = getattr(self, "_bg_review_sent_at", None)
            if not isinstance(sent_table, dict):
                sent_table = {}
                self._bg_review_sent_at = sent_table
            for k in [k for k, t in sent_table.items() if now - float(t or 0.0) > BG_ACK_STALE_SECONDS]:
                sent_table.pop(k, None)
            acks = getattr(self, "_watch_progress_acks", None)
            if not isinstance(acks, dict):
                acks = {}
                self._watch_progress_acks = acks
            for k in list(acks):
                fresh = [e for e in acks.get(k, [])
                         if isinstance(e, dict) and now - float(e.get("ts") or 0.0) <= BG_ACK_STALE_SECONDS]
                if fresh:
                    acks[k] = fresh
                else:
                    acks.pop(k, None)
            sent_at = float(sent_table.get(sid) or 0.0)
            if sent_at and now - sent_at <= BG_ACK_STALE_SECONDS:
                self.ctx.logger.info(
                    "看视频：后台评价已开始发出（%.1fs 前），中止迟到的进度确认（%d 字）",
                    now - sent_at, len(response),
                )
                return {
                    "action": "abort",
                    "custom_result": {
                        "reason": (
                            "这条视频后台已经看完、评价刚发到聊天里了；"
                            "「还在看/等我回来」这句进度话已经过时，别再补发。"
                            "没有别的要补充就 wait；想接着说就直接针对评价内容正常聊。"
                        ),
                    },
                }
            norm = _progress_ack_norm(response)
            if norm:
                acks.setdefault(sid, []).append({"ts": now, "norm": norm, "remaining": norm})
                self.ctx.logger.debug(
                    "看视频：记下 Replyer 的进度确认（%d 字），若发出前后台已看完则拦下", len(response)
                )
            return {"action": "continue"}
        except Exception as exc:  # noqa: BLE001
            if "SHUTTING_DOWN" not in str(exc):
                self.ctx.logger.warning("看视频：进度确认过时检查失败（忽略）%s", exc)
            return {"action": "continue"}

    # ---------------- 钩子 ----------------

    @HookHandler(
        "chat.receive.after_process",
        name="see_link_watcher",
        description="认出聊天里的B站/抖音视频链接，后台看完再回话",
        mode=HookMode.OBSERVE,
        order=HookOrder.NORMAL,
        # ⚠️ 2026-12-02 修：200ms 偶发超时（21:52:24 熔断 1/3）。
        # 钩子只做字符串匹配 + create_task，正常 <10ms；
        # 但首次调用要导入模块、读配置，冷启动会慢。
        # 放宽到 500ms——离熔断阈值（连续 3 次）还远，
        # 又不至于让真正卡住的钩子拖太久。
        timeout_ms=1000,
        error_policy=ErrorPolicy.SKIP,
    )
    async def on_message(self, **kwargs: Any) -> dict[str, Any]:
        """认出链接就起后台任务，0 毫秒返回。

        ⚠️ 不返回 modified_kwargs（见模块 docstring 第 1 条）。
        ⚠️ 只 create_task，不 await（第 2 条）。

        Args:
            **kwargs: 宿主传入的消息上下文。

        Returns:
            dict[str, Any]: 恒为 {"action": "continue"}。
        """
        try:
            cfg = self._cfg()
            if not cfg.plugin.enabled:
                return {"action": "continue"}
            message = kwargs.get("message")
            if not isinstance(message, dict):
                return {"action": "continue"}
            if message.get("is_notify"):
                return {"action": "continue"}

            text = self._text_of(message)
            if not text:
                return {"action": "continue"}
            # 2026-12-31（v0.8.1）：无论自动直发开没开，视频链接消息都先记下消息 ID，
            # 供工具路后台评价第一条引用原视频消息；解析失败不影响后面的自动直发判断。
            try:
                _vref_capture = LD.find_video(text)
                if _vref_capture is not None:
                    self._remember_video_link_message(
                        kwargs, message, _vref_capture, directed=self._explicitly_addressed(message),
                    )
                elif self._explicitly_addressed(message):
                    # 常见「先发卡片、再单独 @ 她一下」：后一条没有链接，但把同会话刚收到的卡片标成明确叫她看。
                    self._mark_recent_links_addressed(kwargs, message)
            except Exception:  # noqa: BLE001
                pass

            if cfg.detect.trigger_mode == "off":
                return {"action": "continue"}
            # 2026-12-31：自动直发兜底默认关——关着时不在后台抢发，交给 Bot 自己调 watch_video_link 工具
            if not self._direct_send_enabled(cfg):
                return {"action": "continue"}

            message_info = message.get("message_info") or {}
            is_group = bool(message_info.get("group_info"))
            stream_key = str(
                message.get("stream_id")
                or message.get("session_id")
                or kwargs.get("stream_id")
                or ""
            )

            ref = LD.find_video(text)

            if ref is None:
                # 这条没有链接。只有「这个会话刚存过链接等认领」才值得往下走。
                # 2026-12-12：原来每条消息都先跑一遍 _addressed（扫 components + 打一条 debug 日志），
                # 没链接、也没存链接时纯属白干——现在直接返回，钩子更快、日志也少一半。
                if not is_group or not stream_key or stream_key not in self._pending:
                    return {"action": "continue"}
                if not self._addressed(text, message, is_group, cfg):
                    return {"action": "continue"}
                # S4: 冷却检查提前到认领之前，避免认领后丢弃
                _sc = self._store
                if _sc is not None:
                    _lc = _sc.cooldown_left(float(cfg.detect.cooldown_seconds))
                    if _lc > 0:
                        self.ctx.logger.info("看视频：冷却中(%ds)链接暂不认领", int(_lc))
                        return {"action": "continue"}
                claimed = self._pending.pop(stream_key, None)
                if claimed is None:
                    return {"action": "continue"}
                saved_ref, saved_at = claimed
                if time.time() - saved_at > 60.0:
                    self.ctx.logger.info("看视频：链接过期丢弃 %s", saved_ref.key)
                    return {"action": "continue"}
                self.ctx.logger.info("看视频：认领之前的链接 %s", saved_ref.key)
                ref = saved_ref
            else:
                addressed = self._addressed(text, message, is_group, cfg)

                # ⚠️ 2026-12-02 修（群聊偶发不触发）：
                #
                # 原来的逻辑有个洞：链接和 @ 在**同一条消息**里，但 _addressed 没认出 @ 时，
                #   · 不满足 `ref is not None and not addressed` 的第一个分支？满足，会被存进 _pending
                #   · 然后 return，**这条消息自己再也不会被处理**
                #   · 后面也没有「同一条消息里既有链接又有 @」的补救路径
                #
                # 现在加一条兜底：消息里**确实有 at 段**（哪怕 is_bot_self 没匹配上），
                # 就当成「可能是在叫我」，直接处理。宁可多看一个，也别漏。
                if not addressed:
                    has_at_segment = self._has_at_segment(message)
                    if has_at_segment:
                        self.ctx.logger.info(
                            "看视频：%s 有 at 段但没匹配到 bot，按「可能叫我」处理", ref.key
                        )
                        addressed = True

                if not addressed:
                    # 有链接但确实没 @：先存着，等后面那条 @ 消息来认领。
                    # 群里常见「先发小程序卡片，再单独发 @鲸鲸」两条消息。
                    if stream_key:
                        # 写入时顺带清掉过期的（审查 S3：没人 @ 的链接会永久留在内存）
                        now_ts = time.time()
                        stale = [k for k, (_r, t) in self._pending.items() if now_ts - t > 300.0]
                        for k in stale:
                            self._pending.pop(k, None)
                        self._pending[stream_key] = (ref, now_ts)
                        self.ctx.logger.info("看视频：链接先存着等 @ %s", ref.key)
                    return {"action": "continue"}

            stream_id = str(
                message.get("stream_id")
                or message.get("session_id")
                or kwargs.get("stream_id")
                or ""
            )
            if not stream_id:
                return {"action": "continue"}

            store = self._store
            if store is not None:
                left = store.cooldown_left(float(cfg.detect.cooldown_seconds))
                if left > 0:
                    return {"action": "continue"}

            self._spawn(self._handle(ref, stream_id, cfg))
        except Exception as exc:  # noqa: BLE001
            self.ctx.logger.warning("看视频：钩子异常（已忽略）%s", exc)
        return {"action": "continue"}

    async def _handle(self, ref: LD.VideoRef, stream_id: str, cfg: SeeConfig) -> None:
        """后台任务：可选先应答，再跑流水线。

        Args:
            ref: 视频引用。
            stream_id: 会话。
            cfg: 配置。
        """
        ack_task: asyncio.Task | None = None
        self._forget_sync_review_state(stream_id)
        if cfg.detect.ack_first:
            ack_task = asyncio.create_task(self._ack_later(stream_id, cfg))
        # ⚠️ 2026-12-03 现场：vlm 返回 175 字之后，日志里既没有「已发送」
        # 也没有任何报错——`_handle` 静默结束了。
        # 这条链路上有三个可能的断点（watch 抛错 / fresh=False / _speak 没跑），
        # 全部留痕，下次一看就知道断在哪。
        self.ctx.logger.info("看视频：_handle 开始 %s → %s", ref.key, stream_id[:12])
        try:
            answer, fresh, _fc = await self.watch(ref, stream_id)
            self.ctx.logger.info("看视频：_handle 拿到结果 %s（%d 字，fresh=%s）", ref.key, len(answer or ""), fresh)
            # ⚠️ fresh=True 就发——含缓存命中重发（用户重新分享就是想再看）；
            # fresh=False = inflight 等待，先到的那个调用方负责发，这里不重复发。
            if fresh:
                sent = await self._speak(stream_id, answer)
                # 记账给 inject_spoke_note：窗口内告诉她「评价已发出，别重调 watch」。
                # 宿主把这条消息接进思考流有 ~20 秒滞后，不记她就会在滞后期间重看。
                # 失败文案不算评价（没看成不写缓存，也不该拦着她重试）。
                if sent is not False and not _is_video_non_review(answer):
                    self._mark_spoke(stream_id, "video", str(getattr(ref, "key", "") or ""))
                elif sent is False:
                    self.ctx.logger.warning("看视频：评价发送失败，不记「已说过」%s", ref.key)
            else:
                self.ctx.logger.info("看视频：_handle 跳过发送（inflight 等待，%s）", ref.key)
        except Exception as exc:  # noqa: BLE001
            self.ctx.logger.error("看视频：_handle 异常 %s %s", ref.key, exc)
        finally:
            if ack_task is not None and not ack_task.done():
                ack_task.cancel()

    # ---------------- 网易云音乐：读完歌词和评论区再评价 ----------------
    # 2026-12-31：网易云单曲链接单独走一条路（不抽帧、不转写、不碰音频流）。
    # 已下音乐插件的「自动解析」是 BLOCKING+normal，会在 after_process 里 abort，
    # 把后面的 OBSERVE 钩子全跳过；所以这条钩子必须是 BLOCKING + EARLY，
    # 赶在它前面只做「认链接 + create_task」，0 网络等待。

    @HookHandler(
        "chat.receive.after_process",
        name="see_music_link_watcher",
        description="认出聊天里的网易云音乐链接，读完歌词和评论区再回话",
        mode=HookMode.BLOCKING,
        order=HookOrder.EARLY,
        timeout_ms=1000,
        error_policy=ErrorPolicy.SKIP,
    )
    @staticmethod
    def _message_user_id(message: Any) -> str:
        """取发消息人的 QQ 号（拿不到返回空串）。"""
        try:
            if not isinstance(message, dict):
                return ""
            info = message.get("message_info") or {}
            ui = info.get("user_info") or {}
            if isinstance(ui, dict):
                return str(ui.get("user_id") or "").strip()
        except Exception:  # noqa: BLE001
            pass
        return ""

    def _music_cache_key(self, ref: Any, stream_id: str, cfg: SeeConfig, ask: str) -> str:
        """音乐缓存键：会话 + 回答口味（style / max_chars / persona_voice）+ 本轮具体要求。

        2026-12-31 修：原来键只有 ref.key 和 ref.key@会话，换档位/换问法/换会话
        都会命中旧评价；而且每次还写全局 ref.key，跨会话互相污染。
        ask 做哈希避免键过长。
        """
        base = ref.key + ("@" + str(stream_id) if stream_id else "")
        ans = getattr(cfg, "answer", None)
        sig = "|".join([
            str(getattr(ans, "style", "")),
            str(getattr(ans, "max_chars", "")),
            "1" if bool(getattr(ans, "persona_voice", False)) else "0",
            "1" if bool(getattr(ans, "lyrics_audio_enabled", False)) else "0",
            " ".join(str(ask or "").split()),
        ])
        digest = hashlib.sha1(sig.encode("utf-8")).hexdigest()[:12]
        return base + "#" + digest

    async def on_music_message(self, **kwargs: Any) -> dict[str, Any]:
        """认出网易云链接就起后台任务，立刻放行。

        ⚠️ 不返回 modified_kwargs / abort：音乐插件的卡还要照常发。
        """
        try:
            cfg = self._cfg()
            if not cfg.plugin.enabled or cfg.detect.trigger_mode == "off":
                return {"action": "continue"}
            # 2026-12-31：自动直发兜底默认关——关着时不在后台抢发，交给 Bot 自己调 watch_video_link 工具
            if not self._direct_send_enabled(cfg):
                return {"action": "continue"}
            message = kwargs.get("message")
            if not isinstance(message, dict) or message.get("is_notify"):
                return {"action": "continue"}
            text = self._text_of(message)
            if not text:
                return {"action": "continue"}

            message_info = message.get("message_info") or {}
            is_group = bool(message_info.get("group_info"))
            stream_key = str(
                message.get("stream_id")
                or message.get("session_id")
                or kwargs.get("stream_id")
                or ""
            )
            mref = MU.find_music(text)
            if mref is None:
                if not is_group or not stream_key or stream_key not in self._music_pending:
                    return {"action": "continue"}
                if not self._addressed(text, message, is_group, cfg):
                    return {"action": "continue"}
                _sc = self._store
                if _sc is not None:
                    _lc = _sc.cooldown_left(float(cfg.detect.cooldown_seconds))
                    if _lc > 0:
                        self.ctx.logger.info("听歌：冷却中(%ds)链接暂不认领", int(_lc))
                        return {"action": "continue"}
                claimed = self._music_pending.get(stream_key)
                if claimed is None:
                    return {"action": "continue"}
                saved_ref, saved_at = claimed[0], claimed[1]
                saved_by = str(claimed[2] if len(claimed) > 2 else "")
                if time.time() - float(saved_at) > 60.0:
                    self._music_pending.pop(stream_key, None)
                    self.ctx.logger.info("听歌：网易云链接过期丢弃 %s", saved_ref.key)
                    return {"action": "continue"}
                cur_sender = self._message_user_id(message)
                if saved_by and cur_sender and saved_by != cur_sender:
                    # 2026-12-31 修：A 发的歌只等 A 来 @。B 来 @ 不能替 A 认领、
                    # 也不能把 A 存的链接吃掉（留在槽里等 A 自己来）。
                    self.ctx.logger.info(
                        "听歌：链接是别人先存的，不替认领 %s（saved_by=%s cur=%s）",
                        saved_ref.key, saved_by[-4:], cur_sender[-4:],
                    )
                    return {"action": "continue"}
                self._music_pending.pop(stream_key, None)
                self.ctx.logger.info("听歌：认领之前的网易云链接 %s", saved_ref.key)
                mref = saved_ref
            else:
                addressed = self._addressed(text, message, is_group, cfg)
                if not addressed and self._has_at_segment(message):
                    self.ctx.logger.info(
                        "听歌：%s 有 at 段但没匹配到 bot，按「可能叫我」处理", mref.key
                    )
                    addressed = True
                if not addressed:
                    if stream_key:
                        now_ts = time.time()
                        stale = [
                            k for k, v in self._music_pending.items()
                            if now_ts - float(v[1]) > 300.0
                        ]
                        for k in stale:
                            self._music_pending.pop(k, None)
                        sender_id = self._message_user_id(message)
                        self._music_pending[stream_key] = (mref, now_ts, sender_id)
                        self.ctx.logger.info("听歌：网易云链接先存着等 @ %s", mref.key)
                    return {"action": "continue"}

            stream_id = str(
                message.get("stream_id")
                or message.get("session_id")
                or kwargs.get("stream_id")
                or ""
            )
            if not stream_id:
                return {"action": "continue"}
            store = self._store
            if store is not None:
                left = store.cooldown_left(float(cfg.detect.cooldown_seconds))
                if left > 0:
                    return {"action": "continue"}
            self._spawn(self._handle_music(mref, stream_id, cfg))
        except Exception as exc:  # noqa: BLE001
            self.ctx.logger.warning("听歌：钩子异常（已忽略）%s", exc)
        return {"action": "continue"}

    async def _handle_music(self, ref: Any, stream_id: str, cfg: SeeConfig) -> None:
        """后台任务：听歌 → 发评价（失败文案也照常发，只是不写缓存/不记账）。"""
        self._forget_sync_review_state(stream_id)
        self.ctx.logger.info("听歌：_handle 开始 %s → %s", ref.key, stream_id[:12])
        try:
            answer, fresh, _fc = await self.watch_music(ref, stream_id)
            self.ctx.logger.info(
                "听歌：_handle 拿到结果 %s（%d 字，fresh=%s）", ref.key, len(answer or ""), fresh
            )
            if fresh:
                sent = await self._speak(stream_id, answer)
                if sent is not False and not _is_music_failure(answer):
                    self._mark_spoke(stream_id, "music", str(getattr(ref, "key", "") or ""))
                elif sent is False:
                    self.ctx.logger.warning("听歌：评价发送失败，不记「已说过」%s", ref.key)
            else:
                self.ctx.logger.info("听歌：_handle 跳过发送（inflight 等待，%s）", ref.key)
        except Exception as exc:  # noqa: BLE001
            self.ctx.logger.error("听歌：_handle 异常 %s %s", ref.key, exc)

    async def watch_music(
        self, ref: Any, stream_id: str, *, ask: str = ""
    ) -> tuple[str, bool, bool]:
        """听完一首歌（元信息 + 歌词 + 热评 → 评价）。

        Returns:
            tuple[str, bool, bool]:（要说的话, fresh, from_cache），语义同 watch()。
        """
        cfg = self._cfg()
        store = self._store
        if store is None:
            return "我这会儿听不了…", True, False
        cache_key = self._music_cache_key(ref, stream_id, cfg, ask)
        cached = store.get(cache_key, cfg.budget.cache_ttl_hours)
        if cached is not None and cached.answer:
            self.ctx.logger.info("听歌：缓存命中 %s（直接发缓存结果）", ref.key)
            return cached.answer, True, True

        existing = self._inflight.get(cache_key)
        if existing is not None and not existing.done():
            self.ctx.logger.info("听歌：%s 正在处理中，等它", ref.key)
            try:
                answer = await asyncio.shield(existing)
                return answer, False, False
            except asyncio.CancelledError:
                current = asyncio.current_task()
                if current is not None and current.cancelling():
                    raise
            except Exception:  # noqa: BLE001
                pass

        # 2026-12-31 修：听歌只听 token 额度，不占视频名额；文案也不再说「看了几个视频」
        reason = store.check_music_budget(cfg.budget.daily_token_budget)
        if reason:
            return reason, True, False

        _placeholder = asyncio.get_event_loop().create_future()
        self._inflight[cache_key] = _placeholder
        try:
            async with self._semaphore:
                _c2 = store.get(cache_key, cfg.budget.cache_ttl_hours) if store else None
                if _c2 is not None and _c2.answer:
                    if not _placeholder.done():
                        _placeholder.set_result(_c2.answer)
                    self._inflight.pop(cache_key, None)
                    return _c2.answer, False, True
                # 2027-01-01（v0.8.5）：拿到闸门后复查 token 额度，别让入闸前读到旧计数、排队后照样超支。
                _reason2 = store.check_music_budget(cfg.budget.daily_token_budget)
                if _reason2:
                    if not _placeholder.done():
                        _placeholder.set_result(_reason2)
                    if self._inflight.get(cache_key) is _placeholder:
                        self._inflight.pop(cache_key, None)
                    return _reason2, True, False
                _det_cd = getattr(cfg, "detect", None)
                _cd_sec = float(getattr(_det_cd, "cooldown_seconds", 0.0) or 0.0)
                _cool2 = store.cooldown_left(_cd_sec) if _cd_sec > 0 else 0.0
                if _cool2 > 0:
                    _cool_msg = f"刚看过/听过一个，还要等 {int(_cool2)} 秒才能再试。"
                    if not _placeholder.done():
                        _placeholder.set_result(_cool_msg)
                    if self._inflight.get(cache_key) is _placeholder:
                        self._inflight.pop(cache_key, None)
                    return _cool_msg, True, False
                task: asyncio.Task = asyncio.create_task(
                    self._run_music_pipeline(ref, stream_id, ask, cfg, store)
                )
                self._inflight[cache_key] = task
                try:
                    result = await task
                    if not _placeholder.done():
                        _placeholder.set_result(result)
                    return result, True, False
                except BaseException as _exc:
                    if not _placeholder.done():
                        if isinstance(_exc, asyncio.CancelledError):
                            _placeholder.cancel()
                        else:
                            _placeholder.set_exception(_exc)
                    raise
                finally:
                    if self._inflight.get(cache_key) is task:
                        self._inflight.pop(cache_key, None)
        finally:
            if not _placeholder.done():
                _placeholder.cancel()
            if self._inflight.get(cache_key) is _placeholder:
                self._inflight.pop(cache_key, None)

    async def _run_music_pipeline(
        self, ref: Any, stream_id: str, ask: str, cfg: SeeConfig, store: Store
    ) -> str:
        """把网易云解析/模型异常翻成人话，返回纯文本。"""
        try:
            return await self._music_pipeline(ref, stream_id, ask, cfg, store)
        except MU.MusicError as exc:
            self.ctx.logger.warning("听歌：解析失败 %s %s", ref.key, exc)
            store.record_failure()
            return "这首歌我打不开…"
        except VS.VisionError as exc:
            self.ctx.logger.warning("听歌：模型调用失败 %s %s", ref.key, exc)
            store.record_failure()
            return "这首歌我没听成…"
        except Exception as exc:  # noqa: BLE001
            self.ctx.logger.error(
                "听歌：未预期错误 %s %s\n%s", ref.key, exc, traceback.format_exc()
            )
            store.record_failure()
            return "这首歌我没听成…"

    async def _music_pipeline(
        self, ref: Any, stream_id: str, ask: str, cfg: SeeConfig, store: Store
    ) -> str:
        """网易云：抓歌曲信息/歌词/热评 →（纯音乐/无歌词时）音轨声学分析+频谱图 → 调模型写听后评价 → 写缓存。"""
        comment_limit = int(cfg.audio.comment_limit) if cfg.audio.fetch_comments else 0
        info = await MU.resolve_music(
            ref, comment_limit=comment_limit, logger=self.ctx.logger
        )
        temp_dir = ""
        spec_path = ""
        # 2026-12-31 修：纯音乐/歌词失败时音轨分析没成或没 ffmpeg → degraded=True。
        # 降级出的纯文字评价不写缓存（否则 24h 内再发同一首一直复用降级版，不再重试音轨）。
        degraded = False
        # 2026-12-31 新增「有歌词也听音轨」：
        # 有歌词的歌只有在该开关打开时才额外分析音轨；分析失败时静默退回纯歌词评价并照常写缓存
        #（歌词还在，不必每次重试音轨）。纯音乐/无歌词/歌词失败的旧逻辑不变：没听成音轨仍不写缓存。
        lyrics_ok = (not info.instrumental) and info.lyrics_state == "ok"
        lyrics_audio_on = bool(getattr(getattr(cfg, "answer", None), "lyrics_audio_enabled", False))
        need_audio = info.instrumental or info.lyrics_state == "failed" or (lyrics_ok and lyrics_audio_on)
        try:
            # 2026-12-31 融合版：纯音乐 / 平台无歌词 / 歌词接口失败（以及打开开关时的有歌词歌）时，试着自己听音轨：
            # 下载公开外链音轨 → 本地声学特征（numpy/scipy）+ 对数频谱图 → 一起喂给 vlm。
            # 任何一步失败都只降级回纯文字评价，不挡主流程。
            if need_audio:
                ffmpeg = str(getattr(self, "_ffmpeg", "") or "")
                if ffmpeg:
                    try:
                        temp_dir = tempfile.mkdtemp(prefix="see-music-")
                        audio_path = str(Path(temp_dir) / "track.bin")
                        await MU.download_audio(info.song_id, audio_path, logger=self.ctx.logger)
                        jpg_path = str(Path(temp_dir) / "spectrogram.jpg")
                        feat, report, spec_path = await asyncio.to_thread(
                            AC.analyze_audio_file, audio_path, ffmpeg, jpg_path
                        )
                        info.acoustic_text = report
                        info.spectrogram = bool(spec_path)
                        self.ctx.logger.info(
                            "听歌：%s 音轨分析完成 时长=%.0fs BPM≈%.0f 调性=%s 频谱图=%s",
                            ref.key, float(feat.get("duration") or 0.0), float(feat.get("bpm") or 0.0),
                            str(feat.get("key_text") or "-"), "有" if spec_path else "无",
                        )
                    except Exception as exc:  # noqa: BLE001
                        spec_path = ""
                        info.acoustic_text = ""
                        info.spectrogram = False
                        if lyrics_ok:
                            self.ctx.logger.warning(
                                "听歌：%s 有歌词但音轨分析失败，退回纯歌词评价（照常写缓存）：%s", ref.key, exc
                            )
                        else:
                            degraded = True
                            self.ctx.logger.warning(
                                "听歌：%s 音轨分析失败，退回纯文字评价（不写缓存，下次还会重试）：%s", ref.key, exc
                            )
                    if not info.acoustic_text and not lyrics_ok:
                        degraded = True
                else:
                    if lyrics_ok:
                        self.ctx.logger.warning(
                            "听歌：%s 有歌词但没 ffmpeg，跳过音轨分析（仍按歌词评价，照常写缓存）", ref.key
                        )
                    else:
                        degraded = True
                        self.ctx.logger.warning(
                            "听歌：%s 是纯音乐/无歌词但没有 ffmpeg，跳过音轨分析（不写缓存）", ref.key
                        )
            prompt = MU.build_review_prompt(
                info,
                style=str(cfg.answer.style),
                max_chars=int(cfg.answer.max_chars),
                persona_voice=bool(cfg.answer.persona_voice),
                ask=ask,
            )
            system_text = await self._persona_system() if cfg.answer.persona_voice else ""
            frame_paths = [spec_path] if spec_path else []
            self.ctx.logger.info(
                "听歌：%s 《%s》- %s，歌词 %d 字(%s)，评论 %d 条，音轨分析=%s，频谱图=%d 张，调 %s",
                ref.key, info.name, info.artist_text, len(info.lyrics), info.lyrics_state,
                len(info.comments), "有" if info.acoustic_text else "无", len(frame_paths),
                str(cfg.asr.task_name),
            )
            result = await VS.describe(
                self.ctx,
                frame_paths,
                prompt=prompt,
                task_name=str(cfg.asr.task_name),
                model_name=str(cfg.asr.model_name),
                max_output_tokens=int(cfg.asr.max_output_tokens),
                temperature=float(cfg.asr.temperature),
                system=system_text,
            )
            answer = self._cap(str(result.text or "").strip(), cfg)
            if not answer:
                raise VS.VisionError("模型没有返回正文")
            self.ctx.logger.info(
                "听歌：%s 模型返回 %d 字（约 %d token）：%s",
                ref.key, len(answer), result.tokens_estimate, answer[:80].replace("\n", " "),
            )
            # 2026-12-31 修：听歌不计视频名额、不占视频每日上限
            store.record(result.tokens_estimate, count_video=False)
            if degraded:
                self.ctx.logger.info("听歌：%s 这次是降级版（没听成音轨），不写缓存", ref.key)
                return answer
            cache_key = self._music_cache_key(ref, stream_id, cfg, ask)
            store.put(
                CachedResult(
                    key=cache_key,
                    title=info.name,
                    answer=answer,
                    style=str(cfg.answer.style),
                    source="netease_music",
                    frames=len(frame_paths),
                    tokens=result.tokens_estimate,
                )
            )
            return answer
        finally:
            if temp_dir:
                shutil.rmtree(temp_dir, ignore_errors=True)

    def _mark_spoke(self, stream_id: str, kind: str, ref_key: str = "") -> None:
        """记录「视频/歌曲评价刚发出」+ 类型、对象（v0.8.5 增加 ref_key），供 inject_spoke_note 判断。"""
        if not stream_id:
            return
        self._spoke_at[stream_id] = time.time()
        kinds = getattr(self, "_spoke_kind", None)
        if not isinstance(kinds, dict):
            kinds = {}
            self._spoke_kind = kinds
        kinds[stream_id] = "music" if str(kind or "").lower() == "music" else "video"
        refs = getattr(self, "_spoke_ref", None)
        if not isinstance(refs, dict):
            refs = {}
            self._spoke_ref = refs
        refs[stream_id] = str(ref_key or "").strip()
        self._prune_spoke()

    def _prune_spoke(self) -> None:
        """清掉窗口外的记账，防止 dict 无限长。"""
        cutoff = time.time() - SPOKE_SUPPRESS_SECONDS
        drop = [s for s, t in self._spoke_at.items() if t < cutoff]
        for sid in drop:
            self._spoke_at.pop(sid, None)
        kinds = getattr(self, "_spoke_kind", None)
        if isinstance(kinds, dict):
            for sid in drop:
                kinds.pop(sid, None)
            for sid in list(kinds):
                if sid not in self._spoke_at:
                    kinds.pop(sid, None)
        refs = getattr(self, "_spoke_ref", None)
        if isinstance(refs, dict):
            for sid in list(refs):
                if sid not in self._spoke_at:
                    refs.pop(sid, None)

    async def _ack_later(self, stream_id: str, cfg: SeeConfig) -> None:
        """延迟一会儿再发「在看」，快的视频就不刷屏了。

        Args:
            stream_id: 会话。
            cfg: 配置。
        """
        delay = max(0, int(cfg.detect.ack_delay_ms)) / 1000.0
        if delay > 0:
            await asyncio.sleep(delay)
        await self._speak(stream_id, "等我看一下…")

    @staticmethod
    def _text_of(message: dict) -> str:
        """取消息纯文本。

        Args:
            message: 消息字典。

        Returns:
            str: 纯文本。
        """
        text = str(message.get("processed_plain_text") or "")
        if text:
            return text
        parts: list[str] = []
        for seg in message.get("raw_message") or []:
            if isinstance(seg, dict) and seg.get("type") == "text":
                data = seg.get("data")
                if isinstance(data, str) and data:
                    parts.append(data)
        return " ".join(parts)

    @staticmethod
    def _has_at_segment(message: dict) -> bool:
        """消息里有没有任何 at 段（不管指向谁）。

        用来兜底：`is_bot_self` 匹配不上时（平台配置缺失、bot id 不一致），
        至少知道「这条消息 @ 了某人」——那就按「可能是在叫我」处理。
        宁可多看一个视频，也别整条消息被漏掉。

        Args:
            message: 消息字典。

        Returns:
            bool: 有 at 段返回 True。
        """
        raw = message.get("raw_message") or {}
        comps: list[Any] = []
        if isinstance(raw, dict):
            comps = list(raw.get("components") or [])
        elif isinstance(raw, list):
            comps = list(raw)
        for comp in comps:
            if isinstance(comp, dict):
                ctype = str(comp.get("type") or comp.get("component_type") or "").lower()
                if "at" in ctype:
                    return True
            elif "at" in type(comp).__name__.lower():
                return True
        return False

    def _addressed(self, text: str, message: dict, is_group: bool, cfg: SeeConfig) -> bool:
        """判断该不该看。

        Args:
            text: 纯文本。
            message: 消息字典。
            is_group: 是不是群聊。
            cfg: 配置。

        Returns:
            bool: 该看返回 True。
        """
        mode = str(cfg.detect.trigger_mode)
        if mode == "always":
            return True
        if not is_group:
            return True

        # ⚠️ **用宿主的 is_bot_self 判断，别自己比对 self_id**（2026-12-02 修）。
        #
        # 现场：群里明明 @ 了鲸鲸，日志却是 `at=[]`——
        # 钩子拿到的 message 是**序列化后的 dict**，
        # `raw_message` 里没有顶层的 at 段，@ 藏在 components 里。
        #
        # 宿主 `chat/utils/utils.py:141` 用的是：
        #   isinstance(component, AtComponent) and is_bot_self(platform, target_user_id)
        # 它知道每个平台自己的 bot id 配置，比我们猜 self_id 可靠得多。
        at_targets: list[str] = []
        platform = str(message.get("platform") or "")
        raw = message.get("raw_message") or {}

        # raw_message 可能是 dict（含 components）或 list（直接是段列表）
        components: list[Any] = []
        if isinstance(raw, dict):
            components = list(raw.get("components") or [])
        elif isinstance(raw, list):
            components = list(raw)

        for comp in components:
            if isinstance(comp, dict):
                ctype = str(comp.get("type") or comp.get("component_type") or "")
                if "at" not in ctype.lower():
                    continue
                data = comp.get("data") if isinstance(comp.get("data"), dict) else comp
                target = str(
                    data.get("target_user_id")
                    or data.get("qq")
                    or data.get("user_id")
                    or comp.get("target_user_id")
                    or ""
                )
            else:
                ctype = type(comp).__name__
                if "at" not in ctype.lower():
                    continue
                target = str(getattr(comp, "target_user_id", "") or "")
            if target:
                at_targets.append(target)

        self.ctx.logger.debug(
            "看视频：群聊判定 platform=%s at=%s components=%d is_group=%s",
            platform, at_targets, len(components), is_group,
        )
        if not at_targets:
            return False

        # 有 at 段 → 用宿主的 is_bot_self 判断是不是 @ 的自己。
        # 2026-12-12：函数在模块导入期就拿好了（原来在这里现 import，冷进程要 2 秒多，
        # 会把钩子顶超时，见模块顶部那段注释）。
        _is_bot_self = _HOST_IS_BOT_SELF

        if _is_bot_self is not None and platform:
            for target in at_targets:
                try:
                    if _is_bot_self(platform, target):
                        return True
                except Exception:  # noqa: BLE001
                    continue
            return False

        # 拿不到宿主函数时退回宽松判断：@ 了谁就算（宁可多看一个）
        return True

    def _explicitly_addressed(self, message: Any) -> bool:
        """2027-01-01（v0.8.6）：这条群消息有没有**真的 @ 鲸鲸**（私聊一律算找她）。

        只用于判断视频分享要不要催着看：B站标题里出现「大肥鱼」等昵称时，宿主可能记为
        「提及消息」并起一轮 Planner，但消息本身没有 @ 段。这里严格认结构化 @ 对象，
        不把标题文字、@ 别人的消息算成专门找她；拿不到宿主身份函数时宁可不催（返回 False）。
        """
        try:
            if not isinstance(message, dict):
                return False
            info = message.get("message_info") or {}
            if not bool(info.get("group_info")):
                return True
            platform = str(message.get("platform") or "")
            raw = message.get("raw_message") or {}
            comps: list[Any] = []
            if isinstance(raw, dict):
                comps = list(raw.get("components") or [])
            elif isinstance(raw, list):
                comps = list(raw)
            targets: list[str] = []
            for comp in comps:
                if isinstance(comp, dict):
                    ctype = str(comp.get("type") or comp.get("component_type") or "")
                    if "at" not in ctype.lower():
                        continue
                    data = comp.get("data") if isinstance(comp.get("data"), dict) else comp
                    target = str(
                        data.get("target_user_id") or data.get("qq")
                        or data.get("user_id") or comp.get("target_user_id") or ""
                    ).strip()
                else:
                    if "at" not in type(comp).__name__.lower():
                        continue
                    target = str(getattr(comp, "target_user_id", "") or "").strip()
                if target:
                    targets.append(target)
            if not targets:
                return False
            if _HOST_IS_BOT_SELF is not None and platform:
                for target in targets:
                    try:
                        if _HOST_IS_BOT_SELF(platform, target):
                            return True
                    except Exception:  # noqa: BLE001
                        continue
                return False
            if _HOST_BOT_ACCOUNTS is not None and platform:
                try:
                    accounts = {str(x) for x in (_HOST_BOT_ACCOUNTS(platform) or set())}
                    if accounts & set(targets):
                        return True
                except Exception:  # noqa: BLE001
                    pass
            return False
        except Exception:  # noqa: BLE001
            return False

    # ---------------- Planner 注入：有未看的视频链接时必须先看再回（工具路） ----------------

    @HookHandler(
        "maisaka.planner.before_request",
        name="see_require_video_watch",
        description="工具路下本轮有新视频链接/卡片还没看过时，提醒 Planner 别凭标题/封面装看过；想聊视频先看，其他消息可以先回",
        mode=HookMode.BLOCKING,
        order=HookOrder.LATE,
        error_policy=ErrorPolicy.SKIP,
        timeout_ms=1000,
    )
    async def require_video_watch_note(self, **kwargs: Any) -> dict[str, Any]:
        """2026-12-31（v0.8.2）：专门发来视频卡片/链接时，不让 Planner 凭标题/封面直接接梗。

        现场（2027-01-01 13:23）：主人发了 B站小程序视频卡片（标题+封面描述），
        Planner 觉得标题已说明梗，直接 reply「原来如此…」没调 watch_video_link；
        实际视频内容并未看过。这里在工具路（direct_send_enabled=false）下，
        只检查「最近一条自己发言之后」的真人消息：若其中有 B站/抖音视频链接/卡片且
        本轮还没调过 watch_video_link，就注入【这条视频还没真的看】提醒。
        已调过 watch_video_link（工具历史在），或自己已经回过（self 消息把边界推后），不再注入；
        自动直发打开或插件关闭时不影响。

        2027-01-01（v0.8.3）：提醒改为「想聊这条视频的内容/评价它才必须先看；其他消息可以先回，
        不用等视频，也可以先应一句在看了」。现场 13:37 工具软超时转后台后 Planner 的进度确认
        比后台评价晚到，由 replyer.after_response + send_service.before_send 两个钩子拦住过时确认，
        不再靠限制 Planner 先回别的消息来避免冲突。
        """
        try:
            cfg = self._cfg()
            if not cfg.plugin.enabled:
                return {"action": "continue"}
            if self._direct_send_enabled(cfg):
                # 自动直发开启时由后台 watcher 处理，不需要强制 Planner 调工具（避免两边同时跑）
                return {"action": "continue"}
            items = kwargs.get("items")
            if not isinstance(items, list):
                items = kwargs.get("messages")
            if not isinstance(items, list):
                return {"action": "continue"}

            # 只看最近一条「她自己说的话」之后的新进展；已回过就把之前的视频链接边界推后
            last_self = -1
            for idx, item in enumerate(items):
                if not isinstance(item, dict):
                    continue
                if item.get("item_type") not in (None, "UserMessageItem"):
                    continue
                t = _item_text(item)
                if "<message " in t and 'is_self_message="true"' in t:
                    last_self = idx
            scan = items[last_self + 1:] if last_self >= 0 else items[-12:]

            pending_ref = None
            pending_directed = True
            _sid = str(kwargs.get("session_id") or kwargs.get("stream_id") or "")
            for item in scan:
                if not isinstance(item, dict):
                    continue
                if item.get("item_type") == "FunctionCallItem":
                    tc = item.get("tool_call") or {}
                    if str(tc.get("func_name") or "") == "watch_video_link":
                        # 只有调用的确实还是眼前这条待看视频才算看过；调了旧的/别的视频不能替新视频销账。
                        _args = tc.get("args") or {}
                        _called_ref = LD.find_video(str(_args.get("url") or "")) if isinstance(_args, dict) else None
                        if (pending_ref is not None and _called_ref is not None
                                and _called_ref.key == pending_ref.key):
                            pending_ref = None
                    continue
                if item.get("item_type") not in (None, "UserMessageItem"):
                    continue
                t = _item_text(item)
                if not t or "<message " not in t or 'is_self_message="true"' in t:
                    continue
                ref = LD.find_video(t)
                if ref is not None:
                    pending_ref = ref
                    # v0.8.6：没有真的 @ 她的群分享只给「感兴趣再看」的软提醒；无记录按明确叫她处理（兼容旧行为）。
                    _dir = self._video_link_directed(_sid, ref.key) if _sid else None
                    pending_directed = True if _dir is None else bool(_dir)
            if pending_ref is None:
                return {"action": "continue"}

            _quote_on = bool(getattr(getattr(cfg, "answer", None), "quote_video_reply", True))
            if pending_directed:
                header = PLANNER_VIDEO_REQUIRED_HEADER
                text = (
                    header + "\n"
                    "- 本轮新消息里有一条 B站/抖音视频链接或视频卡片，你还没真的看它。"
                    "标题、封面、播放数据、卡片简介只是识别信息，**不是视频内容**；"
                    "别凭标题猜里面讲了什么，也别直接回「原来如此」「懂了」装作看过。\n"
                    "- 想聊这条视频里讲了什么、要评价它，先调 `watch_video_link` 真正看一遍，"
                    "拿到结果后再根据结果说；回别的消息可以先回，不用等视频，"
                    "也可以先应一句「收到，在看了」或先 wait。\n"
                    "- 长视频/慢视频会转后台继续看，看完后的评价会自动"
                    + ("引用原视频发出来，" if _quote_on else "发出来，")
                    + "不用重复调工具、不用自己补写；后台评价已经发出后，"
                    "别再说「还在看」「等我回来评价」这种过时的话。\n"
                    "- 不禁你回应的口吻和长短。"
                )
            else:
                header = PLANNER_VIDEO_OPTIONAL_HEADER
                text = (
                    header + "\n"
                    "- 这条视频是群里有人分享的，没有明确 @ 你，不是专门发给你的；"
                    "不用每次分享都看或都接。\n"
                    "- 不感兴趣就照常聊别的或 wait，不用觉得非看不可，也不用为没看道歉。\n"
                    "- 如果标题或话题让你真的感兴趣、想参与聊它，再去调 `watch_video_link` "
                    "真正看一遍；看了就按视频内容自然聊，没看之前别凭标题、封面或简介接梗，"
                    "也别回「原来如此」「懂了」装作看过。\n"
                    "- 决定看以后，长视频/慢视频会自动转后台，看完的评价会自动"
                    + ("引用原视频发出来，" if _quote_on else "发出来，")
                    + "不用重复调工具；评价已发出后别再说「还在看」「等我回来评价」。\n"
                    "- 看或不看都由你的兴趣决定，口吻和长短也随你。"
                )
            cleaned = [
                item for item in items
                if not (isinstance(item, dict) and item.get("item_type") == "SystemMessageItem"
                        and (PLANNER_VIDEO_REQUIRED_HEADER in _item_text(item)
                             or PLANNER_VIDEO_OPTIONAL_HEADER in _item_text(item)))
            ]
            cleaned.append(_make_system_item(text))
            if pending_directed:
                self.ctx.logger.debug(
                    "看视频：本轮有未看的视频链接 %s，已注入 Planner「别凭标题装看过、其他消息可先回」说明", pending_ref.key
                )
            else:
                self.ctx.logger.debug(
                    "看视频：%s 是群里没 @ 她的分享，只注入「感兴趣再看、不看也行」软提醒", pending_ref.key
                )
            return {"action": "continue", "modified_kwargs": {**kwargs, "items": cleaned}}
        except Exception as exc:  # noqa: BLE001
            if "SHUTTING_DOWN" not in str(exc):
                self.ctx.logger.warning("看视频：未看视频提醒注入失败（本轮跳过）%s", exc)
            return {"action": "continue"}

    # ---------------- Planner 注入：别接纯链接消息 ----------------

    @HookHandler(
        "maisaka.planner.before_request",
        name="see_suppress_bare_link",
        description="纯链接消息由插件自己回复，让 Planner 别再接一遍",
        mode=HookMode.BLOCKING,
        order=HookOrder.LATE,
        error_policy=ErrorPolicy.SKIP,
        timeout_ms=1000,
    )
    async def inject_planner_note(self, **kwargs: Any) -> dict[str, Any]:
        """检测到本轮是「只发了个视频链接」时，告诉 Planner 不用回。

        ⚠️ 2026-12-02 现场：主人发链接，她先回了一句「标题都冲我来了」，
        然后插件才发出完整分析——**两条消息**，第一条是多余的。
        用户要的是「只看分析」，不是「先敷衍一句再分析」。

        做法：不改消息、不拦消息（那样插件自己也收不到链接），
        只在 Planner 的上下文里加一条系统说明，让它别把链接当话题接。

        Args:
            **kwargs: items / session_id 等。

        Returns:
            dict[str, Any]: 带 modified_kwargs 时用 {**kwargs, ...} 整体带回。
        """
        try:
            cfg = self._cfg()
            if (not getattr(getattr(cfg, "plugin", None), "enabled", True)
                    or str(getattr(getattr(cfg, "detect", None), "trigger_mode", "mention_or_private")) == "off"):
                sid = str(kwargs.get("session_id") or kwargs.get("stream_id") or "")
                if sid:
                    self._bare_suppress.pop(sid, None)
                return {"action": "continue"}
            # 2026-12-31：自动直发兜底关着时没有「后台直发」可等，禁止抑制 Planner 回复；
            # 否则 Planner 被喊 wait、插件又没直发，两边都不说话。
            if not self._direct_send_enabled(cfg):
                sid = str(kwargs.get("session_id") or kwargs.get("stream_id") or "")
                if sid:
                    self._bare_suppress.pop(sid, None)
                return {"action": "continue"}
            if not bool(getattr(cfg.detect, "suppress_bare_link_reply", True)):
                return {"action": "continue"}

            items = kwargs.get("items")
            if not isinstance(items, list):
                items = kwargs.get("messages")
            if not isinstance(items, list):
                return {"action": "continue"}

            # 只看最近两条「真人聊天」消息：旧消息里的链接不能拿来抑制新话题，
            # 但群里常见「先发链接，再单独 @ 一句」两条消息（2026-12-17 现场），
            # 最新一条只有 @ 时要去上一条找链接。
            #
            # ⚠️ 不能只看 item_type==UserMessageItem：宿主会在真实聊天消息后面
            # 追加「时间：…」「请分析后决定下一步：…」「【MaiWeave 当前生活】…」
            # 这些同为 UserMessageItem 的提示块（19:06 现场），把真实消息挤到后面。
            # 真实聊天消息统一带 `<message ...>` 包裹，认这个前缀。
            wrapped: list[tuple[str, float | None]] = []
            plain: list[tuple[str, float | None]] = []
            for item in reversed(items):
                if not isinstance(item, dict):
                    continue
                t = _item_text(item)
                if not t:
                    continue
                if "<message " in t:
                    # 只有用户消息才可能是真人发言；系统/助手/思考项里即使出现
                    # `<message ` 字样也不能拿到这里来当用户消息
                    if item.get("item_type") not in (None, "UserMessageItem"):
                        continue
                    if 'is_self_message="true"' in t:
                        continue
                    wrapped.append((t, _item_ts(item)))
                    if len(wrapped) >= 2:
                        break
                elif item.get("item_type") in (None, "UserMessageItem") and 'is_self_message="true"' not in t:
                    plain.append((t, _item_ts(item)))
            human = wrapped or plain[:2]

            sid = str(kwargs.get("session_id") or kwargs.get("stream_id") or "")
            target = ""
            if human:
                latest, _latest_ts = human[0]
                if LD.find_video(latest):
                    target = latest
                elif len(human) >= 2 and LD.find_video(human[1][0]):
                    # 先剥掉 `<message ...>...</message>` 包裹：否则标签文字会让
                    # 「只 @ 了一句」永远判成「用户说了很多话」，拆两条消息的抑制失效
                    only_mention = re.sub(r"</?message\b[^>]*>", " ", latest)
                    only_mention = re.sub(r"@\S+", "", only_mention)
                    only_mention = re.sub(r"[\s:：·.,，。!！~～？?]+", "", only_mention)
                    if len(only_mention) < 2:
                        prev_text, prev_ts = human[1]
                        # 链接消息如果早于最近一次「评价已发出」的时间，说明这个链接
                        # 已经看过了；用户之后再发个「?」「@她」不是在求重看，别误抑制
                        spoke_at = getattr(self, "_spoke_at", {}).get(sid) if sid else None
                        already_answered = (
                            spoke_at is not None
                            and prev_ts is not None
                            and prev_ts <= spoke_at
                        )
                        if not already_answered:
                            target = prev_text

            if not target:
                if sid:
                    self._bare_suppress.pop(sid, None)
                return {"action": "continue"}

            residue = _bare_residue(target)
            bare = len(residue) < 6
            if not bare:
                if sid:
                    self._bare_suppress.pop(sid, None)
                return {"action": "continue"}

            # 2027-01-01（v0.8.5）：只有 watcher 真的会接手这条链接时才让 Planner 等。
            # 冷却中没人看；群聊未 @ 时只躺在 _pending 等认领，也没人看——这两种情况抑制回复会造成两边都不说话。
            if sid and isinstance(getattr(self, "_pending", None), dict) and sid in self._pending:
                self._bare_suppress.pop(sid, None)
                return {"action": "continue"}
            _store = getattr(self, "_store", None)
            if _store is not None:
                try:
                    if _store.cooldown_left(float(cfg.detect.cooldown_seconds)) > 0:
                        if sid:
                            self._bare_suppress.pop(sid, None)
                        return {"action": "continue"}
                except Exception:  # noqa: BLE001
                    pass

            if sid:
                now = time.time()
                stale = [
                    key for key, stamp in self._bare_suppress.items()
                    if now - stamp > BARE_SUPPRESS_SECONDS
                ]
                for key in stale:
                    self._bare_suppress.pop(key, None)
                self._bare_suppress[sid] = now

            text = (
                PLANNER_HEADER + "\n"
                "- 他这条消息**只有视频分享链接（B站、抖音都算）**，没有别的话，是在等我看完给评价。\n"
                "- 视频内容我已经在后台用真正的识读流程处理了，**结果会由我自己发出去**。\n"
                "- 所以这一轮**不要回复这条链接**：别说「打不开」「看不了」，别接标题、别接 UP 主/作者、别猜内容。\n"
                "- 如果他没有别的话要说，就 wait（不说话），等我的分析发出来再说。\n"
                "- ⚠️ **不要调 parse_bilibili_video / watch_video**——那些是别的插件，只拿标题和简介，"
                "拿不到内容。视频我已经在后台用真正的识读流程处理了。\n"
                "- ⚠️ 消息里的「[B站视频信息]」「[视频简介]」**只是标题和简介，不是视频内容**。"
                "别说「看完了」「看完了看完了」——你还没看，正在看。"
            )
            cleaned = [
                item for item in items
                if not (isinstance(item, dict) and item.get("item_type") == "SystemMessageItem"
                        and PLANNER_HEADER in _item_text(item))
            ]
            cleaned.append(_make_system_item(text))
            self.ctx.logger.debug("看视频：已注入 Planner「别接裸链接」说明")
            return {"action": "continue", "modified_kwargs": {**kwargs, "items": cleaned}}
        except Exception as exc:  # noqa: BLE001
            if "SHUTTING_DOWN" not in str(exc):
                self.ctx.logger.warning("看视频：Planner 注入失败（本轮跳过）%s", exc)
            return {"action": "continue"}

    # ---------------- Planner 注入：评价已发出，别重看 ----------------

    @HookHandler(
        "maisaka.planner.before_request",
        name="see_suppress_rewatch",
        description="解析评价刚发出的窗口内，告诉 Planner 别重调 watch 工具",
        mode=HookMode.BLOCKING,
        order=HookOrder.LATE,
        error_policy=ErrorPolicy.SKIP,
        timeout_ms=1000,
    )
    async def inject_spoke_note(self, **kwargs: Any) -> dict[str, Any]:
        """评价发出后的滞后窗口内，拦住「重看一遍」。

        2026-12-11 现场：评价 22:00:28 已 sync 进历史，22:00:41 开的那轮
        上下文里却没有它（宿主接入滞后 ~20 秒）。她以为自己还没看过，
        重调 watch_video_link——被冷却挡一次，再调拿到同样的缓存文本，
        两轮白跑 ~20 秒。本钩子在窗口内补一条系统说明。

        注意会话匹配用宿主传来的 session_id（chat_loop_service.py L1329），
        和 _handle 记账用的 stream_id 是同一命名空间。
        """
        try:
            sid = str(kwargs.get("session_id") or kwargs.get("stream_id") or "")
            if not sid or sid not in self._spoke_at:
                return {"action": "continue"}
            age = time.time() - self._spoke_at[sid]
            if age > SPOKE_SUPPRESS_SECONDS:
                self._spoke_at.pop(sid, None)
                _k = getattr(self, "_spoke_kind", None)
                if isinstance(_k, dict):
                    _k.pop(sid, None)
                return {"action": "continue"}

            items = kwargs.get("items")
            if not isinstance(items, list):
                return {"action": "continue"}

            # 2027-01-01（v0.8.5）：刚评价完 A，同会话 3 分钟内又发来另一条视频/音乐 B。
            # 旧的「已经看完 A，别重调 watch」不能压到 B 上，否则新视频会被劝退不看了。
            # 只忽略「评价之后新出现的媒体消息」；宿主上下文滞后时带进来的原链接时间早于评价，仍照常抑制重看。
            _spoke_ref = ""
            _refs = getattr(self, "_spoke_ref", None)
            if isinstance(_refs, dict):
                _spoke_ref = str(_refs.get(sid) or "").strip()
            if _spoke_ref:
                _last_self = -1
                for _idx, _it in enumerate(items):
                    if not isinstance(_it, dict) or _it.get("item_type") not in (None, "UserMessageItem"):
                        continue
                    _t = _item_text(_it)
                    if "<message " in _t and 'is_self_message="true"' in _t:
                        _last_self = _idx
                _scan = items[_last_self + 1:] if _last_self >= 0 else items[-12:]
                for _it in _scan:
                    if not isinstance(_it, dict) or _it.get("item_type") not in (None, "UserMessageItem"):
                        continue
                    _t = _item_text(_it)
                    if not _t or "<message " not in _t or 'is_self_message="true"' in _t:
                        continue
                    _ts = _item_ts(_it)
                    if _ts is not None and _ts <= float(self._spoke_at.get(sid) or 0.0):
                        continue
                    _vr = LD.find_video(_t)
                    _mr = MU.find_music(_t) if _vr is None else None
                    _new_ref = str(getattr(_vr or _mr, "key", "") or "")
                    if _new_ref:
                        self.ctx.logger.info(
                            "看视频：评价后又有新媒体消息 %s（上一条 %s），不套用旧的「别重看」提示",
                            _new_ref, _spoke_ref[:32],
                        )
                        return {"action": "continue"}

            _kind = "video"
            _km = getattr(self, "_spoke_kind", None)
            if isinstance(_km, dict) and str(_km.get(sid) or "").lower() == "music":
                _kind = "music"
            if _kind == "music":
                text = (
                    SPOKE_HEADER_MUSIC + "\n"
                    f"- 这首歌我刚刚听完，评价**已经发到聊天里了**（约 {round(age)} 秒前）。\n"
                    "- 上下文里那条消息可能慢半拍才显示——**就算还没看到它，"
                    "也不要调 watch_music_link / watch_video_link 重听一遍**，"
                    "再调只会拿到一模一样的缓存结果，白等几十秒。\n"
                    "- 直接接着我的评价说话，或者回应他后面的消息。"
                )
            else:
                text = (
                    SPOKE_HEADER + "\n"
                    f"- 这个视频我刚刚看完，评价**已经发到聊天里了**（约 {round(age)} 秒前）。\n"
                    "- 上下文里那条消息可能慢半拍才显示——**就算还没看到它，"
                    "也不要调 watch_video_link / watch_video / parse_bilibili_video**，"
                    "再调只会拿到一模一样的缓存结果，白等几十秒。\n"
                    "- 直接接着我的评价说话，或者回应他后面的消息。"
                )
            cleaned = [
                item for item in items
                if not (isinstance(item, dict) and item.get("item_type") == "SystemMessageItem" and (
                    SPOKE_HEADER in _item_text(item) or SPOKE_HEADER_MUSIC in _item_text(item)
                ))
            ]
            cleaned.append(_make_system_item(text))
            self.ctx.logger.info(
                "%s：已注入 Planner「评价已发出别%s」（%.0f 秒前发的，会话 %s）",
                "听歌" if _kind == "music" else "看视频",
                "重听" if _kind == "music" else "重看", age, sid[:12],
            )
            return {"action": "continue", "modified_kwargs": {**kwargs, "items": cleaned}}
        except Exception as exc:  # noqa: BLE001
            if "SHUTTING_DOWN" not in str(exc):
                self.ctx.logger.warning("看视频：别重看注入失败（本轮跳过）%s", exc)
            return {"action": "continue"}

    # ---------------- Planner 兜底：裸链接轮次强制 wait ----------------

    @HookHandler(
        "maisaka.planner.after_response",
        name="see_force_wait_bare_link",
        description="裸视频链接轮次：Planner 仍决定回复时改成 wait，避免抢着说打不开",
        mode=HookMode.BLOCKING,
        order=HookOrder.LATE,
        error_policy=ErrorPolicy.SKIP,
        timeout_ms=1000,
    )
    async def force_wait_for_bare_link(self, **kwargs: Any) -> dict[str, Any]:
        """Planner 没听抑制说明仍要 reply 时，把 reply 调用改成 wait。

        ⚠️ 2026-12-17 现场：抑制说明确实注入了（prompt dump 里能看到），
        但 mimo-v2.5-flash 还是回了「用户又连着发链接……打不开呀」。
        弱模型不听劝，只能在 after_response 把 reply 换成 wait，
        本轮的话交给插件自己发出来的评价。

        Args:
            **kwargs: output_items / session_id 等。

        Returns:
            dict[str, Any]: 改写后整体带回 modified_kwargs。
        """
        try:
            # 2026-12-31：自动直发兜底关着时，不把 Planner 的 reply 改成 wait
            cfg_f = self._cfg()
            sid_f = str(kwargs.get("session_id") or kwargs.get("stream_id") or "")
            watcher_off = (
                not self._direct_send_enabled(cfg_f)
                or not getattr(getattr(cfg_f, "plugin", None), "enabled", True)
                or str(getattr(getattr(cfg_f, "detect", None), "trigger_mode", "mention_or_private")) == "off"
                or bool(sid_f and (getattr(self, "_pending", None) or {}).get(sid_f))
            )
            _store_f = getattr(self, "_store", None)
            if not watcher_off and _store_f is not None:
                try:
                    watcher_off = _store_f.cooldown_left(float(cfg_f.detect.cooldown_seconds)) > 0
                except Exception:  # noqa: BLE001
                    watcher_off = False
            if watcher_off:
                sid = str(kwargs.get("session_id") or kwargs.get("stream_id") or "")
                if sid:
                    self._bare_suppress.pop(sid, None)
                return {"action": "continue"}
            sid = str(kwargs.get("session_id") or kwargs.get("stream_id") or "")
            ts = self._bare_suppress.get(sid) if sid else None
            if ts is None:
                return {"action": "continue"}
            if time.time() - ts > BARE_SUPPRESS_SECONDS:
                self._bare_suppress.pop(sid, None)
                return {"action": "continue"}
            output_items = kwargs.get("output_items")
            if not isinstance(output_items, list):
                return {"action": "continue"}

            changed = False
            new_items: list[Any] = []
            for item in output_items:
                if isinstance(item, dict) and item.get("item_type") == "FunctionCallItem":
                    tool_call = item.get("tool_call") or {}
                    if str(tool_call.get("func_name") or "") == "reply":
                        replaced = dict(item)
                        replaced["tool_call"] = {**tool_call, "func_name": "wait", "args": {}}
                        new_items.append(replaced)
                        changed = True
                        continue
                new_items.append(item)
            if not changed:
                return {"action": "continue"}
            # 本次已经改成 wait，清掉标记，别让它跨轮残留误伤后面的正常回复
            self._bare_suppress.pop(sid, None)
            self.ctx.logger.info(
                "看视频：Planner 没听劝要接裸链接，已改成 wait（会话 %s）", sid[:12],
            )
            return {"action": "continue", "modified_kwargs": {**kwargs, "output_items": new_items}}
        except Exception as exc:  # noqa: BLE001
            if "SHUTTING_DOWN" not in str(exc):
                self.ctx.logger.warning("看视频：Planner 改 wait 失败（忽略）%s", exc)
            return {"action": "continue"}

    # ---------------- Planner 纠偏：模型把网易云链接误发给视频工具时改路由 ----------------

    @HookHandler(
        "maisaka.planner.after_response",
        name="see_route_music_tool",
        description="模型惯性调了 watch_video_link 但 url 是网易云音乐链接时，改写成 watch_music_link",
        mode=HookMode.BLOCKING,
        order=HookOrder.LATE,
        error_policy=ErrorPolicy.SKIP,
        timeout_ms=1000,
    )
    async def route_music_tool(self, **kwargs: Any) -> dict[str, Any]:
        """2026-12-31（v0.7.0）：v0.6.9 把工具拆成视频/音乐两个后，模型仍常按旧习惯调 watch_video_link 传网易云链接。

        这里在 Planner 输出工具调用之后、执行之前纠偏：只改工具名，参数原样保留；
        B站/抖音视频链接、普通回复、wait 一律不动。
        """
        try:
            output_items = kwargs.get("output_items")
            if not isinstance(output_items, list):
                return {"action": "continue"}
            new_items: list[Any] = []
            changed = False
            for item in output_items:
                if isinstance(item, dict) and item.get("item_type") == "FunctionCallItem":
                    tool_call = item.get("tool_call") or {}
                    if str(tool_call.get("func_name") or "") == "watch_video_link":
                        args = dict(tool_call.get("args") or {})
                        url = str(args.get("url") or "")
                        try:
                            mref = MU.find_music(url) if url else None
                        except Exception:  # noqa: BLE001
                            mref = None
                        if mref is not None:
                            replaced = dict(item)
                            replaced["tool_call"] = {**tool_call, "func_name": "watch_music_link", "args": args}
                            new_items.append(replaced)
                            changed = True
                            try:
                                self.ctx.logger.info(
                                    "看视频：工具路由纠偏 watch_video_link→watch_music_link（url=%s）",
                                    url[:80],
                                )
                            except Exception:  # noqa: BLE001
                                pass
                            continue
                new_items.append(item)
            if not changed:
                return {"action": "continue"}
            return {"action": "continue", "modified_kwargs": {**kwargs, "output_items": new_items}}
        except Exception as exc:  # noqa: BLE001
            try:
                if "SHUTTING_DOWN" not in str(exc):
                    self.ctx.logger.warning("看视频：工具路由纠偏失败（忽略）%s", exc)
            except Exception:  # noqa: BLE001
                pass
            return {"action": "continue"}

    # ---------------- Planner 兜底：刚看完/听完的回复保住详略 ----------------

    @HookHandler(
        "maisaka.planner.after_response",
        name="see_keep_review_detail",
        description="刚看完视频/听完歌时，保住完整感受：过短的简短表达升为正常回复，并把完整内容补进回复意图",
        mode=HookMode.BLOCKING,
        order=HookOrder.LATE,
        error_policy=ErrorPolicy.SKIP,
        timeout_ms=1000,
    )
    async def keep_review_detail(self, **kwargs: Any) -> dict[str, Any]:
        """2026-12-31（v0.6.4）：不让看/听完的评价被 Planner 压成一句话。

        只对刚成功调过 watch_video_link 的同一会话、下一份 reply 调用生效，一次就消费掉；
        不改宿主代码：reply_style 由「简短表达」升为宿主已有的「正常回复」，
        reply_intent 在原意图后面补上完整感受（她自己刚生成的文字）和 3~5 句的自然引导。
        过期、没回复（wait）或正常聊天都不碰。
        """
        try:
            sid = str(kwargs.get("session_id") or kwargs.get("stream_id") or "")
            table = getattr(self, "_watch_review_details", None)
            if not sid or not isinstance(table, dict) or sid not in table:
                return {"action": "continue"}
            entry = table.get(sid)
            if not isinstance(entry, dict) or time.time() - float(entry.get("ts") or 0.0) > WATCH_REPLY_TTL_SECONDS:
                for k in [k for k, v in table.items() if v is entry]:
                    table.pop(k, None)
                return {"action": "continue"}
            output_items = kwargs.get("output_items")
            if not isinstance(output_items, list):
                return {"action": "continue"}
            answer = str(entry.get("answer") or "").strip()
            if not answer:
                return {"action": "continue"}
            ref_text = answer[:REVIEW_INTENT_MAX_ANSWER]
            if len(answer) > REVIEW_INTENT_MAX_ANSWER:
                ref_text += "…"
            kind = str(entry.get("kind") or "video")
            # 2026-12-31（v0.6.8）：按配置页「回答风格」分档；brief 保持原长度，detailed/deep 才放宽。
            try:
                _ans_cfg = getattr(self._cfg(), "answer", None)
                _ans_style = str(getattr(_ans_cfg, "style", "brief") or "brief").strip().lower()
            except Exception:  # noqa: BLE001
                _ans_style = "brief"
            if _ans_style not in ("brief", "detailed", "deep"):
                _ans_style = "brief"
            guide = _build_review_guide(kind, _ans_style, ref_text)
            new_items: list[Any] = []
            changed = False
            for item in output_items:
                if isinstance(item, dict) and item.get("item_type") == "FunctionCallItem":
                    tool_call = item.get("tool_call") or {}
                    fn = str(tool_call.get("func_name") or "")
                    if fn == "wait":
                        # 她这轮选择不回复/等新消息：评价参考不沿用，免得污染后面的正常回复
                        for k in [k for k, v in table.items() if v is entry]:
                            table.pop(k, None)
                        return {"action": "continue"}
                    if fn == "reply":
                        args = dict(tool_call.get("args") or {})
                        orig_style = str(args.get("reply_style") or "")
                        if orig_style in ("", "简短表达"):
                            args["reply_style"] = "正常回复"
                        intent = str(args.get("reply_intent") or "").strip()
                        # v0.6.7：清掉 Planner 从历史 reply 里抄来的旧引导/旧参考，避免重复两遍
                        _raw_len = len(intent)
                        _cut = len(intent)
                        for _mk in REVIEW_GUIDE_MARKERS:
                            _i = intent.find(_mk)
                            if _i != -1 and _i < _cut:
                                _cut = _i
                        if _cut < len(intent):
                            intent = intent[:_cut].strip()
                        _stripped = _raw_len - len(intent)
                        args["reply_intent"] = (intent + "\n\n" + guide) if intent else guide
                        replaced = dict(item)
                        replaced["tool_call"] = {**tool_call, "args": args}
                        new_items.append(replaced)
                        changed = True
                        continue
                new_items.append(item)
            if not changed:
                return {"action": "continue"}
            for k in [k for k, v in table.items() if v is entry]:
                table.pop(k, None)
            # 2027-01-01（v0.8.4）：这次 reply 确实就是看完视频后的评价 → 挂上同步引用原视频消息。
            if kind == "video":
                self._arm_direct_video_quote(sid)
            self.ctx.logger.info(
                "看视频：保住完整评价(%s) reply_style=%s→%s，补全意图参考 %d 字%s",
                kind, orig_style or "(空)", args.get("reply_style"), len(ref_text),
                ("，清掉历史复制的旧引导 %d 字" % _stripped) if _stripped else "",
            )
            return {"action": "continue", "modified_kwargs": {**kwargs, "output_items": new_items}}
        except Exception as exc:  # noqa: BLE001
            if "SHUTTING_DOWN" not in str(exc):
                self.ctx.logger.warning("看视频：保住完整评价失败（忽略）%s", exc)
            return {"action": "continue"}

    def _forget_sync_review_state(self, stream_id: str) -> None:
        """2027-01-01（v0.8.5）：同会话开始处理另一条视频/音乐时，作废上一条尚未被 Planner 用掉的
        评价参考、摘汇报词标记和同步引用目标。

        否则上一条 A 刚同步看完、Planner 还没来得及 reply；下一条 B 转后台或失败后，
        旧参考和旧引用目标会劫持针对 B 的回复。只清本会话的待定状态，不碰历史/缓存/发送记录。
        """
        sid = str(stream_id or "").strip()
        if not sid:
            return
        details = getattr(self, "_watch_review_details", None)
        if isinstance(details, dict):
            ent = details.get(sid)
            for k in [k for k, v in list(details.items()) if k == sid or (ent is not None and v is ent)]:
                details.pop(k, None)
        pending = getattr(self, "_watch_reply_pending", None)
        if isinstance(pending, dict):
            pending.pop(sid, None)
        for name in ("_direct_video_quote_target", "_direct_video_quote_armed", "_direct_video_quote_ready"):
            table = getattr(self, name, None)
            if isinstance(table, dict):
                ent = table.get(sid)
                for k in [k for k, v in list(table.items()) if k == sid or (ent is not None and v is ent)]:
                    table.pop(k, None)

    def _remember_review_detail(self, kwargs: dict[str, Any], stream_id: str, kind: str, answer: str) -> None:
        """2026-12-31（v0.6.4）：记下这次看完/听完的完整感受，等 Planner 的 reply 调用时保住详略。

        现场（14:54、14:56）：工具已经把 200~258 字的完整感受给 Planner，但 Planner
        按群聊习惯选了 reply_style=简短表达，只把回复意图写成一句「点出最乐的梗」；
        宿主 Replyer 的简短模板又要求「1-2 句短句」，最后只剩 38~58 字。
        这里把完整感受按会话记几分钟，由 keep_review_detail 钩子升级回复风格并补全意图。
        """
        table = getattr(self, "_watch_review_details", None)
        if not isinstance(table, dict):
            table = {}
            self._watch_review_details = table
        now = time.time()
        for k in [k for k, v in table.items()
                  if not isinstance(v, dict) or now - float(v.get("ts") or 0.0) > WATCH_REPLY_TTL_SECONDS]:
            table.pop(k, None)
        entry: dict[str, Any] = {"ts": now, "kind": kind, "answer": str(answer or "")}
        keys = {
            stream_id,
            str(kwargs.get("stream_id") or ""),
            str(kwargs.get("session_id") or ""),
            str(kwargs.get("chat_id") or ""),
        }
        for k in keys:
            if k:
                table[k] = entry

    def _remember_watch_reply_pending(self, kwargs: dict[str, Any], stream_id: str) -> None:
        """2026-12-31（v0.6.8）：只有真正成功、且是本次新跑出的评价，才给后续 Replyer 打「可按需摘汇报词」标记。

        以前在工具入口、冷却/额度/成败检查之前就打标记：冷却被挡、失败返回、另一个在途调用等待(fresh=False)
        都会留下标记，可能误摘之后 unrelated 的回复。现在挪到成功结果返回处，与 `_remember_review_detail` 同步。
        """
        if not stream_id:
            return
        wp = getattr(self, "_watch_reply_pending", None)
        if not isinstance(wp, dict):
            wp = {}
            self._watch_reply_pending = wp
        now = time.time()
        for _k in [k for k, v in wp.items() if now - float(v) > WATCH_REPLY_TTL_SECONDS]:
            wp.pop(_k, None)
        for _k in (stream_id, str(kwargs.get("stream_id") or ""), str(kwargs.get("session_id") or ""), str(kwargs.get("chat_id") or "")):
            if _k:
                wp[_k] = now

    # ---------------- 长视频后台评价引用原视频消息（v0.8.1，2026-12-31） ----------------

    def _remember_video_link_message(
        self, kwargs: dict[str, Any], message: Any, ref: Any, *, directed: bool | None = None,
    ) -> None:
        """记录发来视频链接的那条消息的 ID（会话 + ref.key -> message_id）。

        2026-12-31（v0.8.1）：后台长视频评价要引用原视频消息，但 Planner 调工具时只带 url/question，
        不带消息 ID；所以在收消息钩子里提前记下来（模板开启与否都记）。
        """
        try:
            if not isinstance(message, dict):
                return
            mid = str(message.get("message_id") or message.get("msg_id")
                      or message.get("platform_message_id") or "").strip()
            if not mid:
                return
            ref_key = str(getattr(ref, "key", "") or "").strip()
            if not ref_key:
                return
            sids = {
                str(message.get("stream_id") or "").strip(),
                str(message.get("session_id") or "").strip(),
                str(kwargs.get("stream_id") or "").strip(),
            }
            sids.discard("")
            if not sids:
                return
            table = getattr(self, "_link_msg_ids", None)
            if not isinstance(table, dict):
                table = {}
                self._link_msg_ids = table
            now = time.time()
            for sid in sids:
                per = table.get(sid)
                if not isinstance(per, dict):
                    per = {}
                    table[sid] = per
                for k in [k for k, v in per.items()
                          if not isinstance(v, dict) or now - float(v.get("ts") or 0.0) > 3600.0]:
                    per.pop(k, None)
                ent: dict[str, Any] = {"message_id": mid, "ts": now}
                if directed is not None:
                    # 2027-01-01（v0.8.6）：这条分享有没有真的 @ 她；标题含她昵称只算宿主提及，不算 @。
                    ent["directed"] = bool(directed)
                per[ref_key] = ent
                if len(per) > 20:
                    for k in sorted(per, key=lambda k: float((per.get(k) or {}).get("ts") or 0.0))[:len(per) - 20]:
                        per.pop(k, None)
        except Exception:  # noqa: BLE001
            pass

    def _video_link_message_id(self, stream_id: str, ref_key: str) -> str:
        """取发来这个视频链接的消息 ID；没有记录/已过期返回空串。"""
        table = getattr(self, "_link_msg_ids", None)
        if not isinstance(table, dict):
            return ""
        per = table.get(str(stream_id or "").strip())
        if not isinstance(per, dict):
            return ""
        ent = per.get(str(ref_key or "").strip())
        if not isinstance(ent, dict):
            return ""
        if time.time() - float(ent.get("ts") or 0.0) > 3600.0:
            per.pop(str(ref_key or "").strip(), None)
            return ""
        return str(ent.get("message_id") or "").strip()

    def _mark_recent_links_addressed(self, kwargs: dict[str, Any], message: Any) -> None:
        """2027-01-01（v0.8.6）：收到明确找她的消息（如卡片后单独 @ 一句）时，把同会话刚分享的链接标成叫她看。"""
        try:
            if not isinstance(message, dict):
                return
            sids = {
                str(message.get("stream_id") or "").strip(),
                str(message.get("session_id") or "").strip(),
                str(kwargs.get("stream_id") or "").strip(),
            }
            sids.discard("")
            table = getattr(self, "_link_msg_ids", None)
            if not isinstance(table, dict):
                return
            now = time.time()
            for sid in sids:
                per = table.get(sid)
                if not isinstance(per, dict):
                    continue
                for ent in per.values():
                    if isinstance(ent, dict) and now - float(ent.get("ts") or 0.0) <= 60.0:
                        ent["directed"] = True
        except Exception:  # noqa: BLE001
            pass

    def _video_link_directed(self, stream_id: str, ref_key: str) -> bool | None:
        """2027-01-01（v0.8.6）：这条视频分享是否明确叫她看；无记录返回 None（兼容旧调用，按明确叫她处理）。"""
        table = getattr(self, "_link_msg_ids", None)
        if not isinstance(table, dict):
            return None
        per = table.get(str(stream_id or "").strip())
        if not isinstance(per, dict):
            return None
        ent = per.get(str(ref_key or "").strip())
        if not isinstance(ent, dict) or "directed" not in ent:
            return None
        if time.time() - float(ent.get("ts") or 0.0) > 3600.0:
            per.pop(str(ref_key or "").strip(), None)
            return None
        return bool(ent.get("directed"))

    @staticmethod
    def _outbound_text_of(message: Any) -> str:
        """从宿主的序列化出站消息里取纯文本（优先 processed_plain_text）。"""
        if not isinstance(message, dict):
            return ""
        txt = str(message.get("processed_plain_text") or "").strip()
        if txt:
            return txt
        parts: list[str] = []
        raw = message.get("raw_message")
        if isinstance(raw, list):
            for comp in raw:
                if not isinstance(comp, dict) or str(comp.get("type") or "") != "text":
                    continue
                data = comp.get("data")
                if isinstance(data, dict):
                    parts.append(str(data.get("text") or data.get("data") or ""))
                elif isinstance(data, str):
                    parts.append(data)
        return "".join(parts).strip()

    @HookHandler(
        "send_service.before_send",
        name="see_quote_bg_review_first",
        description="后台长视频评价：第一条气泡引用原视频链接消息，后续气泡不引用",
        mode=HookMode.BLOCKING,
        order=HookOrder.LATE,
        error_policy=ErrorPolicy.SKIP,
        timeout_ms=1000,
    )
    async def quote_bg_review_first(self, **kwargs: Any) -> dict[str, Any]:
        """2026-12-31（v0.8.1）：只给后台评价的第一条气泡挂 QQ 引用，引用原视频链接消息。

        宿主 send.text 能力不接受 reply_message_id；但 send_service.before_send 钩子的
        kwargs 有 set_reply / reply_message_id 可改写。`_speak_review_parts` 在发第一条前
        登记 (会话, 文本, 目标消息 ID)，本钩子只认领**同会话 + 文本完全一致**的那一条发出去，
        写入 set_reply=True + reply_message_id 后立刻消费掉；第二三条气泡不会命中。
        """
        try:
            cfg = self._cfg()
            if not getattr(getattr(cfg, "plugin", None), "enabled", True):
                return {"action": "continue"}
            if not bool(getattr(getattr(cfg, "answer", None), "quote_video_reply", True)):
                return {"action": "continue"}
            message = kwargs.get("message")
            if not isinstance(message, dict):
                return {"action": "continue"}
            sid = str(message.get("session_id") or "").strip()
            if not sid:
                return {"action": "continue"}
            table = getattr(self, "_bg_quote_pending", None)
            if not isinstance(table, dict) or sid not in table:
                return {"action": "continue"}
            ent = table.get(sid)
            if not isinstance(ent, dict):
                table.pop(sid, None)
                return {"action": "continue"}
            if time.time() - float(ent.get("ts") or 0.0) > BG_QUOTE_TTL_SECONDS:
                if table.get(sid) is ent:
                    table.pop(sid, None)
                return {"action": "continue"}
            target = str(ent.get("target") or "").strip()
            want = " ".join(str(ent.get("text") or "").split())
            got = " ".join(self._outbound_text_of(message).split())
            if not target:
                if table.get(sid) is ent:
                    table.pop(sid, None)
                return {"action": "continue"}
            if not want or got != want:
                return {"action": "continue"}
            # 只要第一条：命中立即消费；后续气泡没有待引用记录，不会被引用
            if table.get(sid) is ent:
                table.pop(sid, None)
            if bool(kwargs.get("set_reply")) and kwargs.get("reply_message_id"):
                return {"action": "continue"}
            modified = {**kwargs, "set_reply": True, "reply_message_id": target}
            self.ctx.logger.info(
                "看视频：后台评价第一条按引用回复原视频消息 %s（会话 %s）", target, sid[:12]
            )
            return {"action": "continue", "modified_kwargs": modified}
        except Exception as exc:  # noqa: BLE001
            if "SHUTTING_DOWN" not in str(exc):
                self.ctx.logger.warning("看视频：后台评价引用处理失败（忽略）%s", exc)
            return {"action": "continue"}

    # ---------------- 工具路同步看完：普通 reply 也强制引用原视频消息（v0.8.4，2027-01-01） ----------------

    def _remember_direct_video_quote_target(self, kwargs: dict[str, Any], stream_id: str, ref_key: str) -> bool:
        """2027-01-01（v0.8.4）：fresh 看完一个视频、还没轮到 Planner 选 reply 时，记下它来自哪条消息。

        只服务工具路同步返回（约 45 秒内看完）后由普通 `reply` 直接发出的评价：
        这类回复不受 v0.8.1 后台直发引用的照顾，宿主的随机引用又基本不会选中长评价。
        """
        try:
            cfg = self._cfg()
            if not getattr(getattr(cfg, "plugin", None), "enabled", True):
                return False
            if not bool(getattr(getattr(cfg, "answer", None), "quote_video_reply", True)):
                return False
            keys = {
                str(stream_id or "").strip(),
                str(kwargs.get("stream_id") or "").strip(),
                str(kwargs.get("session_id") or "").strip(),
                str(kwargs.get("chat_id") or "").strip(),
            }
            keys.discard("")
            if not keys or not str(ref_key or "").strip():
                return False
            target = ""
            for k in keys:
                target = self._video_link_message_id(k, ref_key)
                if target:
                    break
            if not target:
                return False
            table = getattr(self, "_direct_video_quote_target", None)
            if not isinstance(table, dict):
                table = {}
                self._direct_video_quote_target = table
            now = time.time()
            for k in [k for k, v in table.items()
                      if not isinstance(v, dict) or now - float(v.get("ts") or 0.0) > WATCH_REPLY_TTL_SECONDS]:
                table.pop(k, None)
            entry = {"target": target, "ref": str(ref_key), "ts": now}
            for k in keys:
                table[k] = entry
            # 新看了一条：上一次还没出站的同步引用登记作废，免得张冠李戴。
            for arming in ("_direct_video_quote_armed", "_direct_video_quote_ready"):
                old = getattr(self, arming, None)
                if isinstance(old, dict):
                    for k in keys:
                        old.pop(k, None)
            self.ctx.logger.debug(
                "看视频：同步看完，评价将引用原视频消息 %s（会话 %s）", target, str(stream_id or "")[:12]
            )
            return True
        except Exception as exc:  # noqa: BLE001
            if "SHUTTING_DOWN" not in str(exc):
                self.ctx.logger.warning("看视频：记同步评价引用目标失败（忽略）%s", exc)
            return False

    def _arm_direct_video_quote(self, sid: str) -> bool:
        """Planner 已把这次 reply 确定为看完视频后的评价：转入待定稿状态。"""
        try:
            sid = str(sid or "").strip()
            cfg = self._cfg()
            if (not getattr(getattr(cfg, "plugin", None), "enabled", True)
                    or not bool(getattr(getattr(cfg, "answer", None), "quote_video_reply", True))):
                for name in ("_direct_video_quote_target", "_direct_video_quote_armed", "_direct_video_quote_ready"):
                    table = getattr(self, name, None)
                    if isinstance(table, dict):
                        ent = table.get(sid)
                        for k in [k for k, v in list(table.items()) if k == sid or (ent is not None and v is ent)]:
                            table.pop(k, None)
                return False
            table = getattr(self, "_direct_video_quote_target", None)
            if not sid or not isinstance(table, dict) or sid not in table:
                return False
            ent = table.get(sid)
            if not isinstance(ent, dict) or time.time() - float(ent.get("ts") or 0.0) > WATCH_REPLY_TTL_SECONDS:
                for k in [k for k, v in table.items() if v is ent]:
                    table.pop(k, None)
                return False
            target = str(ent.get("target") or "").strip()
            for k in [k for k, v in table.items() if v is ent]:
                table.pop(k, None)
            if not target:
                return False
            now = time.time()
            armed = getattr(self, "_direct_video_quote_armed", None)
            if not isinstance(armed, dict):
                armed = {}
                self._direct_video_quote_armed = armed
            for k in [k for k, v in armed.items()
                      if not isinstance(v, dict) or now - float(v.get("ts") or 0.0) > DIRECT_VIDEO_QUOTE_TTL_SECONDS]:
                armed.pop(k, None)
            armed[sid] = {"target": target, "ts": now}
            self.ctx.logger.debug("看视频：同步评价已确定由 reply 发出，待定稿后引用原视频消息 %s", target)
            return True
        except Exception as exc:  # noqa: BLE001
            if "SHUTTING_DOWN" not in str(exc):
                self.ctx.logger.warning("看视频：挂同步评价引用目标失败（忽略）%s", exc)
            return False

    @HookHandler(
        "maisaka.replyer.after_response",
        name="see_quote_direct_video_reply_response",
        description="同步看完视频的正式评价定稿后，登记整条与首段文本，等首条气泡出站时挂原视频引用",
        mode=HookMode.BLOCKING,
        order=HookOrder.LATE,
        error_policy=ErrorPolicy.SKIP,
        timeout_ms=800,
    )
    async def remember_direct_video_quote_on_response(self, **kwargs: Any) -> dict[str, Any]:
        """2027-01-01（v0.8.4）：只登记，不改 Replyer 一个字；进度确认/失败文案不挂引用。"""
        try:
            cfg = self._cfg()
            if not getattr(getattr(cfg, "plugin", None), "enabled", True):
                return {"action": "continue"}
            sid = str(kwargs.get("session_id") or kwargs.get("stream_id") or "").strip()
            response = str(kwargs.get("response") or "")
            if not sid or not response.strip():
                return {"action": "continue"}
            if not bool(getattr(getattr(cfg, "answer", None), "quote_video_reply", True)):
                # 配置页关了引用：连目标一起清掉这条的登记，免得关开关期间残留、又开回来时旧状态复活。
                for name in ("_direct_video_quote_target", "_direct_video_quote_armed", "_direct_video_quote_ready"):
                    table = getattr(self, name, None)
                    if isinstance(table, dict):
                        ent = table.get(sid)
                        for k in [k for k, v in list(table.items()) if k == sid or (ent is not None and v is ent)]:
                            table.pop(k, None)
                return {"action": "continue"}
            armed = getattr(self, "_direct_video_quote_armed", None)
            if not isinstance(armed, dict) or sid not in armed:
                return {"action": "continue"}
            ent = armed.get(sid)
            if not isinstance(ent, dict):
                armed.pop(sid, None)
                return {"action": "continue"}
            if time.time() - float(ent.get("ts") or 0.0) > DIRECT_VIDEO_QUOTE_TTL_SECONDS:
                armed.pop(sid, None)
                return {"action": "continue"}
            target = str(ent.get("target") or "").strip()
            # 这次 Replyer 调用已经有非空定稿：无论挂不挂引用，arm 都只属于它，立即消费。
            for k in [k for k, v in list(armed.items()) if v is ent]:
                armed.pop(k, None)
            if not target:
                return {"action": "continue"}
            if _is_video_non_review(response) or _looks_like_watch_progress_ack(response):
                self.ctx.logger.debug("看视频：同步回复是失败文案/进度确认，不挂原视频引用")
                return {"action": "continue"}
            variants = [response]
            trimmed = _strip_report_opener(response)
            if trimmed and trimmed != response:
                variants.append(trimmed)
            texts: list[str] = []
            loose: list[str] = []
            for v in variants:
                full = _direct_quote_norm(v)
                if full and full not in texts:
                    texts.append(full)
                full_loose = _progress_ack_norm(v)
                if full_loose and full_loose not in loose:
                    loose.append(full_loose)
            if not texts and not loose:
                return {"action": "continue"}
            now = time.time()
            ready = getattr(self, "_direct_video_quote_ready", None)
            if not isinstance(ready, dict):
                ready = {}
                self._direct_video_quote_ready = ready
            for k in list(ready):
                fresh = [e for e in ready.get(k, [])
                         if isinstance(e, dict) and now - float(e.get("ts") or 0.0) <= DIRECT_VIDEO_QUOTE_TTL_SECONDS]
                if fresh:
                    ready[k] = fresh
                else:
                    ready.pop(k, None)
            bucket = ready.setdefault(sid, [])
            bucket.append({"target": target, "texts": texts, "loose": loose, "ts": now})
            if len(bucket) > 8:
                del bucket[:-8]
            self.ctx.logger.info(
                "看视频：同步评价定稿（%d 字），首条出站将引用原视频消息 %s（会话 %s）",
                len(response), target, sid[:12],
            )
            return {"action": "continue"}
        except Exception as exc:  # noqa: BLE001
            if "SHUTTING_DOWN" not in str(exc):
                self.ctx.logger.warning("看视频：登记同步评价引用失败（忽略）%s", exc)
            return {"action": "continue"}

    @HookHandler(
        "send_service.before_send",
        name="see_quote_direct_video_reply_send",
        description="同步看完视频的普通直回评价：只给第一条文字气泡挂原视频消息引用，后续气泡与别的消息不动",
        mode=HookMode.BLOCKING,
        order=HookOrder.LATE,
        error_policy=ErrorPolicy.SKIP,
        timeout_ms=1000,
    )
    async def quote_direct_video_reply_on_send(self, **kwargs: Any) -> dict[str, Any]:
        """2027-01-01（v0.8.4）：和 v0.8.1 的后台评价引用同样在出站口写 set_reply/reply_message_id。

        宿主普通 reply 的引用是按群聊概率抽签，长评价几乎不会中；这里只认刚定稿的同步视频评价：
        整条、去掉汇报词后的整条，以及它们在去掉标点后的连续前缀（宿主把长评价拆成多气泡，
        首条可能很短或丢句号也认）。命中第一条即消费；表情、别的消息、后续气泡不会命中。
        """
        try:
            cfg = self._cfg()
            if not getattr(getattr(cfg, "plugin", None), "enabled", True):
                return {"action": "continue"}
            if not bool(getattr(getattr(cfg, "answer", None), "quote_video_reply", True)):
                for name in ("_direct_video_quote_target", "_direct_video_quote_armed", "_direct_video_quote_ready"):
                    table_off = getattr(self, name, None)
                    if isinstance(table_off, dict) and table_off:
                        table_off.clear()
                return {"action": "continue"}
            message = kwargs.get("message")
            if not isinstance(message, dict):
                return {"action": "continue"}
            sid = str(message.get("session_id") or "").strip()
            if not sid:
                return {"action": "continue"}
            ready = getattr(self, "_direct_video_quote_ready", None)
            if not isinstance(ready, dict) or not ready.get(sid):
                return {"action": "continue"}
            now = time.time()
            fresh = [e for e in ready.get(sid, [])
                     if isinstance(e, dict) and str(e.get("target") or "").strip()
                     and now - float(e.get("ts") or 0.0) <= DIRECT_VIDEO_QUOTE_TTL_SECONDS]
            if not fresh:
                ready.pop(sid, None)
                return {"action": "continue"}
            ready[sid] = fresh
            got = _direct_quote_norm(self._outbound_text_of(message))
            if not got:
                return {"action": "continue"}
            got_loose = _progress_ack_norm(got)
            hit_index = -1
            for i, ent in enumerate(fresh):
                if got in [str(x) for x in (ent.get("texts") or [])]:
                    hit_index = i
                    break
                # 2027-01-01（v0.8.5）：宿主拆出的首条气泡可能很短（如「笑死我了」），也可能少了句号。
                # 只匹配「从评价开头起」的连续前缀；命中第一条即消费，不再把首行当成可独立命中的精确候选。
                if len(got_loose) >= 4:
                    for candidate in ent.get("loose") or []:
                        cand = str(candidate or "")
                        if cand.startswith(got_loose):
                            hit_index = i
                            break
                if hit_index >= 0:
                    break
            if hit_index < 0:
                return {"action": "continue"}
            hit = fresh.pop(hit_index)
            if fresh:
                ready[sid] = fresh
            else:
                ready.pop(sid, None)
            target = str(hit.get("target") or "").strip()
            already = str(kwargs.get("reply_message_id") or "").strip()
            if bool(kwargs.get("set_reply")) and already == target:
                self.ctx.logger.info(
                    "看视频：同步评价第一条已被宿主引用原视频消息 %s（会话 %s）", target, sid[:12]
                )
                return {"action": "continue"}
            if already and already != target:
                self.ctx.logger.info(
                    "看视频：同步评价第一条原引用 %s，改回引用原视频消息 %s（会话 %s）",
                    already, target, sid[:12],
                )
            modified = {**kwargs, "set_reply": True, "reply_message_id": target}
            self.ctx.logger.info(
                "看视频：同步评价第一条按引用回复原视频消息 %s（会话 %s）", target, sid[:12]
            )
            return {"action": "continue", "modified_kwargs": modified}
        except Exception as exc:  # noqa: BLE001
            if "SHUTTING_DOWN" not in str(exc):
                self.ctx.logger.warning("看视频：同步评价引用处理失败（忽略）%s", exc)
            return {"action": "continue"}

    @HookHandler(
        "send_service.before_send",
        name="see_drop_stale_watch_ack_send",
        description="后台评价开始直发后，拦下 Replyer 排队到此刻才出站的「在看了/等我回来」进度气泡",
        mode=HookMode.BLOCKING,
        order=HookOrder.LATE,
        error_policy=ErrorPolicy.SKIP,
        timeout_ms=800,
    )
    async def drop_stale_watch_ack_on_send(self, **kwargs: Any) -> dict[str, Any]:
        """2027-01-01（v0.8.3）：出站前的最后一道核对，接住「生成时还没看完、发出时已看完」的竞态。

        `drop_stale_watch_ack_on_response` 在 Replyer 给出最终文本时若后台还没开始发，会先把
        整句进度确认记进 `_watch_progress_acks`。宿主之后把它拆成若干气泡发出，每个气泡都经
        `send_service.before_send`；此时若 `_bg_review_sent_at` 已落下（后台 VLM 先看完了），
        就 abort 这个迟到的气泡，整段确认都不会在评价之后补发。

        放行：后台评价还没开始发（其他消息/在看了确认可以先回）；不是登记过的进度确认；
        插件自己正在发的后台评价气泡（`_bg_review_sending` 保护）。只拦短句进度话术，不拦正式评价。
        """
        try:
            cfg = self._cfg()
            if not getattr(getattr(cfg, "plugin", None), "enabled", True):
                return {"action": "continue"}
            message = kwargs.get("message")
            if not isinstance(message, dict):
                return {"action": "continue"}
            sid = str(message.get("session_id") or "").strip()
            if not sid:
                return {"action": "continue"}
            now = time.time()
            sent_table = getattr(self, "_bg_review_sent_at", None)
            sent_at = float((sent_table or {}).get(sid) or 0.0) if isinstance(sent_table, dict) else 0.0
            stale_sent = (not sent_at) or (now - sent_at > BG_ACK_STALE_SECONDS)
            acks = getattr(self, "_watch_progress_acks", None)
            if not isinstance(acks, dict) or not acks:
                return {"action": "continue"}
            for k in list(acks):
                fresh = [e for e in acks.get(k, [])
                         if isinstance(e, dict) and now - float(e.get("ts") or 0.0) <= BG_ACK_STALE_SECONDS]
                if fresh:
                    acks[k] = fresh
                else:
                    acks.pop(k, None)
            entries = acks.get(sid)
            if not entries:
                return {"action": "continue"}
            raw = self._outbound_text_of(message)
            norm = _progress_ack_norm(raw)
            if not norm:
                return {"action": "continue"}
            # 插件自己的后台评价气泡绝不能被当成「迟到的确认」拦掉。
            active = getattr(self, "_bg_review_sending", None)
            if isinstance(active, dict) and norm in (active.get(sid) or set()):
                return {"action": "continue"}
            # 2027-01-01（v0.8.5）：确认是宿主按原句顺序拆出的气泡，必须从「尚未送达的开头」起匹配。
            # 旧版用任意子串包含：提前正常送达后登记永不删除，之后普通短回复「收到/等我/评价」
            # 都会在后台评价发出后的 60 秒内被误 abort。
            hit = None
            for e in entries:
                rem = str(e.get("remaining") if e.get("remaining") is not None else (e.get("norm") or ""))
                if len(norm) >= 2 and rem.startswith(norm):
                    hit = e
                    break
            if hit is None:
                return {"action": "continue"}
            remaining = str(hit.get("remaining") if hit.get("remaining") is not None else (hit.get("norm") or ""))
            remaining = remaining[len(norm):]
            if remaining:
                hit["remaining"] = remaining
            else:
                try:
                    entries.remove(hit)
                except ValueError:
                    pass
                if entries:
                    acks[sid] = entries
                else:
                    acks.pop(sid, None)
            if stale_sent:
                # 后台评价还没开始发（或旧时间戳已过期）：这个气泡是提前到达的确认，照常放行；
                # 已送达的部分已从 remaining 扣掉，全部送完登记即消失，后续普通回复不会再被误拦。
                return {"action": "continue"}
            self.ctx.logger.info(
                "看视频：后台评价已在 %.1fs 前开始发出，拦下迟到的进度气泡（%d 字）",
                now - sent_at, len(raw),
            )
            return {
                "action": "abort",
                "custom_result": {
                    "reason": (
                        "这条视频后台已经看完、评价刚发到聊天里了；"
                        "「还在看/等我回来」这句进度话已经过时，别再补发。"
                        "没有别的要补充就 wait；想接着说就直接针对评价内容正常聊。"
                    ),
                },
            }
        except Exception as exc:  # noqa: BLE001
            if "SHUTTING_DOWN" not in str(exc):
                self.ctx.logger.warning("看视频：出站拦截过时进度确认失败（忽略）%s", exc)
            return {"action": "continue"}

    # ---------------- 工具：长视频转后台 / 工具软超时交接（v0.8.0，2026-12-31） ----------------

    def _video_long_threshold_seconds(self, cfg: Any) -> float:
        """工具路长视频转后台的时长阈值（秒）；0 = 关闭。

        取「长视频转后台（分钟）」与当前档位分段秒数的较小值（>0 时）：
        standard 分段线 900s（15 分钟）、deep 480s（8 分钟）、quick 不分段只看配置；
        这样 deep 档的 8 分钟以上视频也会提前转后台，不会等同步工具跑多段撞 60 秒。
        """
        try:
            minutes = float(getattr(getattr(cfg, "detect", None), "long_video_direct_minutes", 15.0) or 0.0)
        except Exception:  # noqa: BLE001
            minutes = 15.0
        if minutes <= 0:
            return 0.0
        limit = minutes * 60.0
        try:
            depth_key = str(getattr(getattr(cfg, "frames", None), "read_depth", "standard") or "standard")
            depth = depth_of(depth_key)
            if getattr(depth, "chunk_seconds", 0) and depth.chunk_seconds > 0:
                limit = min(limit, float(depth.chunk_seconds))
        except Exception:  # noqa: BLE001
            pass
        return limit

    @staticmethod
    def _tool_soft_timeout_seconds(cfg: Any) -> float:
        """工具同步等待的软超时（秒）；0 = 关闭。默认 45s，给宿主 60s 硬上限留余量。"""
        try:
            v = float(getattr(getattr(cfg, "detect", None), "tool_soft_timeout_seconds", 45.0) or 0.0)
            return max(0.0, min(v, 55.0))
        except Exception:  # noqa: BLE001
            return 45.0

    async def _probe_video_duration(self, ref: Any, cfg: Any) -> float | None:
        """轻量预探测视频时长（只解析元信息，不取字幕/直链/抽帧）。

        2026-12-31（v0.8.0）：工具路超过阈值的长视频先探测时长，避免进同步等待。
        失败返回 None（调用方按原来的同步路径继续），不挡正常看视频。
        """
        try:
            cred = self._credential()
            budget = getattr(cfg, "budget", None)
            cred_cfg = getattr(cfg, "credential", None)
            info = await RS.resolve(
                ref, cred,
                quality=int(getattr(budget, "prefer_quality", 16) or 16),
                want_subtitle=False,
                want_url=False,
                timeout=5.0,
                douyin_cookie=str(getattr(cred_cfg, "douyin_cookie", "") or ""),
            )
            dur = float(getattr(info, "duration", 0.0) or 0.0)
            return dur if dur > 0 else None
        except Exception as exc:  # noqa: BLE001
            self.ctx.logger.warning("看视频：预探测时长失败（按同步路径继续）%s", exc)
            return None

    def _start_bg_watch(self, key: str, ref: Any, stream_id: str, ask: str, cfg: Any,
                        task: asyncio.Task | None = None, quote_target: str | None = None) -> bool:
        """登记并启动后台观看任务；同一缓存键已在后台则返回 False（不重复启动）。"""
        table = getattr(self, "_bg_watch", None)
        if not isinstance(table, dict):
            table = {}
            self._bg_watch = table
        if key in table:
            return False
        # 新视频转后台/软超时交接：上一条同步评价的待定参考和旧引用目标立即作废，别劫持这次回复。
        self._forget_sync_review_state(stream_id)
        ref_key = str(getattr(ref, "key", "") or "")
        if quote_target is None:
            quote_target = self._video_link_message_id(stream_id, ref_key)
        table[key] = {
            "started": time.time(), "ref": ref_key, "ask": str(ask or ""),
            "quote_target": str(quote_target or ""),
        }
        self._spawn(self._bg_watch_task(key, ref, stream_id, ask, cfg, task, str(quote_target or "")))
        return True

    async def _bg_watch_task(self, key: str, ref: Any, stream_id: str, ask: str, cfg: Any,
                             task: asyncio.Task | None = None, quote_target: str = "") -> None:
        """后台看长视频 / 接住软超时的同步任务，跑完以后台直发把评价发出去（v0.8.0）。

        - 不改宿主、不依赖 Planner 再调工具；后台跑完直接 `_speak_review_parts` 发 2~3 条气泡；
        - 失败/未预期异常会发一句失败文案，不静默消失；
        - 不写 `_watch_review_details` / `_watch_reply_pending`，避免 Planner 下一轮再补一遍评价；
        - 成功后写 `_mark_spoke(stream_id, "video")`，后续提醒 Planner 别重看。
        """
        ref_key = str(getattr(ref, "key", "") or "")
        try:
            if task is not None:
                answer, fresh, _fc = await task
            else:
                answer, fresh, _fc = await self.watch(ref, stream_id, ask=ask)
            if not fresh:
                self.ctx.logger.info("看视频：后台任务跳过发送（fresh=False，已有别的调用方负责）%s", ref_key)
                return
            answer = str(answer or "").strip() or "这个视频我没看完…"
            self.ctx.logger.info(
                "看视频：后台任务拿到结果 %s（%d 字），开始后台直发", ref_key, len(answer)
            )
            delivered = await self._speak_review_parts(stream_id, answer, quote_target=quote_target)
            if delivered is False:
                self.ctx.logger.warning("看视频：后台评价没有送达，不记「已说过」%s", ref_key)
                return
            if not _is_video_non_review(answer):
                self._mark_spoke(stream_id, "video", ref_key)
            self.ctx.logger.info("看视频：后台任务已发送评价 %s", ref_key)
        except asyncio.CancelledError:
            self.ctx.logger.info("看视频：后台任务被取消 %s", ref_key)
            raise
        except Exception as exc:  # noqa: BLE001
            self.ctx.logger.error("看视频：后台任务异常 %s %s", ref_key, exc)
            try:
                await self._speak(stream_id, "这个视频我没看完…")
            except Exception:  # noqa: BLE001
                pass
        finally:
            table = getattr(self, "_bg_watch", None)
            if isinstance(table, dict):
                table.pop(key, None)

    # ---------------- 工具 ----------------

    @Tool(
        "watch_video_link",
        description=(
            "只看 B站/抖音视频：真正看一遍视频画面（抽帧 + CC 字幕/无字幕时转写 + 评论区热评），"
            "然后用自己的话说出视频里讲了什么、有哪些画面、原话或笑点。"
            "⚠️ 不看网易云音乐，也看不了网易云音乐——聊天里传来网易云单曲卡片/链接时，别调这个，改调 watch_music_link。"
            "和 parse_bilibili_video 的区别：那个只拿标题/简介/官方AI总结，"
            "很多视频没有AI总结，那个就只会返回空；这个会真的抽帧看画面。"
            "所以：想聊 B站/抖音视频内容、想知道「画面里是什么」「讲了什么」「有什么梗」时用这个；"
            "只想快速确认视频标题和UP主时用那个。"
            "短视频一般几十秒内返回；长视频（超过阈值、deep 档超过分段线）会自动转后台慢慢看，"
            "工具会先返回「已放后台」，看完后插件会直接把评价发出来，不用你再调工具。"
            "耗时几十秒到几分钟；想了解视频内容时优先用这个，别用 parse_bilibili_video。"
            "⚠️ 如果聊天里已经发出过你看完视频的评价（你自己发的那条解析消息），"
            "直接接着那条评价聊，**别再调这个**——再调只会拿到一模一样的缓存结果。"
        ),
        parameters=[
            ToolParameterInfo(
                name="url",
                param_type=ToolParamType.STRING,
                description="B站视频链接、BV号、av号，或抖音分享链接/分享文案",
                required=True,
            ),
            ToolParameterInfo(
                name="question",
                param_type=ToolParamType.STRING,
                description="对方具体想知道什么，比如「结论是什么」「讲了几个点」",
                required=False,
            ),
        ],
    )
    async def tool_watch_video_link(self, **kwargs: Any) -> dict[str, Any]:
        """给模型用的视频工具入口（B站/抖音；收到网易云链接时保留旧兼容，转交听歌）。

        Args:
            **kwargs: url / question。

        Returns:
            dict[str, Any]: 结论。
        """
        url = str(kwargs.get("url") or "")
        question = str(kwargs.get("question") or "")
        ref = LD.find_video(url)
        if ref is None and url:
            import re as _re
            cleaned = url.replace("\u200b", "").replace("\ufeff", "").strip()
            if cleaned != url:
                ref = LD.find_video(cleaned)
        if ref is None and url:
            import re as _re
            for u in _re.findall(r"https?://[^\s<>\"\']+", url):
                ref = LD.find_video(u)
                if ref:
                    break
        mref = None
        if ref is None:
            mref = MU.find_music(url)
        if ref is None and mref is None:
            return {
                "ok": False,
                "message": "这不是一个能认出来的链接（支持B站视频、抖音分享链接和网易云音乐单曲链接）。",
            }
        stream_id = str(kwargs.get("stream_id") or kwargs.get("session_id") or "")

        # ⚠️ 2026-12-02 加（第十六轮审查 O2）：工具路径也要走冷却。
        # 钩子路径有 30 秒冷却，但工具和 /see 命令原来绕过了——
        # 模型可能连环调 watch_video_link，一天额度瞬间烧完。
        # 手动 /see 仍然放行（明确意图），只约束模型自主调用。
        store = self._store
        try:
            cfg = self._cfg()
        except Exception:  # noqa: BLE001
            cfg = None
        if store is not None:
            left = store.cooldown_left(float(cfg.detect.cooldown_seconds))
            if left > 0:
                return {
                    "ok": False,
                    "message": f"刚看过一个，还要等 {int(left)} 秒才能再看。",
                    "note": "别连着调，先跟对方聊刚才那个。",
                }

        if mref is not None:
            return await self._tool_music_call(mref, stream_id, kwargs, question, "watch_video_link")

        # 新的一次视频请求已通过入口校验：先作废同会话上一条还没被回复消费的同步评价状态。
        self._forget_sync_review_state(stream_id)

        # 2026-12-31（v0.8.0）：工具路两道保护，防宿主 plugin.invoke_tool 60 秒硬超时
        #   1) 长视频（超时长阈值 / deep 超分段阈值）直接转后台看+后台直发；
        #   2) 同步等最多 tool_soft_timeout_seconds（默认 45s），超时把正在跑的任务交给后台继续等并直发。
        #   后台已有任务时，新视频请求也进后台排队，避免同步调用卡在 _semaphore 后面超时。
        cache_key = self._video_cache_key(ref, stream_id, cfg, question)
        cached = None
        if store is not None:
            try:
                cached = store.get(cache_key, float(cfg.budget.cache_ttl_hours))
            except Exception:  # noqa: BLE001
                cached = None
        has_cache = bool(cached is not None and getattr(cached, "answer", ""))
        table = getattr(self, "_bg_watch", None)
        if not isinstance(table, dict):
            table = {}
            self._bg_watch = table
        # 软超时预算从工具入口开始算（含预探测/解析耗时），保证工具整体在宿主 60 秒硬上限内返回
        soft = self._tool_soft_timeout_seconds(cfg)
        started = time.monotonic()
        if not has_cache:
            if cache_key in table:
                self.ctx.logger.info("看视频：%s 已在后台看着，重复调用直接返回", ref.key)
                return {
                    "ok": True,
                    "message": "这个视频已经在后台看着了，看完我会直接把评价发出来。",
                    "note": "已经在后台跑了，别再调 watch_video_link，也别自己编视频内容；这轮可以 wait 或只回一句还在看。",
                }
            if table:
                if self._start_bg_watch(cache_key, ref, stream_id, question, cfg):
                    self.ctx.logger.info("看视频：后台任务在跑，新视频 %s 也转后台排队", ref.key)
                return {
                    "ok": True,
                    "message": "前面还有个视频在后台看，这个我也排到后台了，看完会直接把评价发出来。",
                    "note": "已经排到后台了，别再调 watch_video_link，也别自己编视频内容；这轮可以 wait 或只回一句还在看。",
                }
            long_limit = self._video_long_threshold_seconds(cfg)
            if long_limit > 0 and getattr(self, "_ffmpeg", ""):
                dur = await self._probe_video_duration(ref, cfg)
                if dur is not None and dur > long_limit:
                    if self._start_bg_watch(cache_key, ref, stream_id, question, cfg):
                        self.ctx.logger.info(
                            "看视频：%s 时长 %.0fs 超过阈值 %.0fs，转后台看+后台直发",
                            ref.key, dur, long_limit,
                        )
                    return {
                        "ok": True,
                        "message": f"这个视频比较长（约 {int(round(dur / 60.0))} 分钟），我已经放到后台慢慢看了，看完会直接把评价发出来。",
                        "note": "已经交给后台看了，看完我会自己说；别再调 watch_video_link，也别自己编视频内容，这轮可以 wait 或只回一句还在看。",
                    }

        task = asyncio.create_task(self.watch(ref, stream_id, ask=question))
        timed_out = False
        try:
            if soft > 0:
                remain = max(0.01, soft - (time.monotonic() - started))
                try:
                    answer, fresh, from_cache = await asyncio.wait_for(asyncio.shield(task), timeout=remain)
                except asyncio.TimeoutError:
                    timed_out = True
            else:
                answer, fresh, from_cache = await task
        except Exception as exc:  # noqa: BLE001
            self.ctx.logger.warning("watch_video_link 失败：%s", exc)
            return {
                "ok": False,
                "message": f"看视频失败：{exc}",
            }
        if timed_out:
            if task.done():
                try:
                    answer, fresh, from_cache = task.result()
                    timed_out = False
                except Exception as exc:  # noqa: BLE001
                    self.ctx.logger.warning("watch_video_link 失败：%s", exc)
                    return {"ok": False, "message": f"看视频失败：{exc}"}
            if timed_out:
                if self._start_bg_watch(cache_key, ref, stream_id, question, cfg, task=task):
                    self.ctx.logger.info(
                        "看视频：%s 同步等待超过 %.0fs 软超时，转后台继续等并直发", ref.key, soft
                    )
                return {
                    "ok": True,
                    "message": "这个视频比预期慢，我已经让它在后台继续看，看完了会直接把评价发出来。",
                    "note": "已经在后台继续看了，看完我会自己说；别再调 watch_video_link，也别自己编视频内容，这轮可以 wait 或只回一句还在看。",
                }
        if not fresh:
            answer = f"（之前已经看过这个，以下是已有的感受）{answer}"

        # ⚠️ watch() 在失败时也会返回一句人话（「这个视频我打不开…」），
        # 那是**发出去的回复**，不是工具结果。工具结果要带明确标记，
        # 否则模型读到一句「没看成」，会以为工具失败了、不再往下追。
        # 2027-01-01（v0.8.5）：额度拒绝/太长拒绝不是「看完了的评价」，不能当 fresh 成功给 Planner 写评价参考。
        failed = _is_video_non_review(answer)
        if not failed and fresh:
            self._remember_review_detail(kwargs, stream_id, "video", answer)
            self._remember_watch_reply_pending(kwargs, stream_id)
            self._remember_direct_video_quote_target(kwargs, stream_id, str(getattr(ref, "key", "") or ""))
        try:
            _style = str(self._cfg().answer.style or "")
        except Exception:  # noqa: BLE001
            _style = ""
        return {
            "ok": not failed,
            "message": answer,
            "note": (
                "视频的内容和你的感受都在上面了。还没发出去，你需要自己说出来给对方听；"
                + _tool_review_guide("video", _style)
                + "上面 message 里是你的参考，别整段照抄，挑最想说的两三处用自己的话自然说；reply_style 用「正常回复」。"
                if not failed and fresh
                else ("这个视频已经发出去了/正在发，你不用再说一遍。"
                if not failed
                else "没看成。可以换个链接再试，或者直接告诉对方没看成。")
                if not failed
                else "没看成。可以换个链接再试，或者直接告诉对方没看成。"
            ),
        }

    async def _tool_music_call(self, mref: Any, stream_id: str, kwargs: dict[str, Any],
                              question: str, tool_name: str = "watch_music_link") -> dict[str, Any]:
        """听网易云单曲并返回工具结果（watch_music_link 专用；旧 watch_video_link 收到音乐链接也走这里）。

        不做冷却校验（调用前各自检查），保留记忆/摘词标记；回复形态按当前回答风格（brief/detailed/deep）给出。

        Args:
            mref: 网易云歌曲引用。
            stream_id: 会话 ID。
            kwargs: 工具原始参数（用于取 session_id 等）。
            question: 对方的具体问题（可为空）。
            tool_name: 日志/兼容用的工具名。

        Returns:
            dict[str, Any]: ok/message/note。
        """
        # 新的一次听歌请求：先作废同会话上一条未消费的同步评价状态（避免失败时旧视频参考残留）。
        self._forget_sync_review_state(stream_id)
        # 网易云：读完歌词和评论区，给出听后评价
        try:
            answer, fresh, from_cache = await self.watch_music(mref, stream_id, ask=question)
            if not fresh:
                answer = f"（之前已经听过这首，以下是已有的感受）{answer}"
        except Exception as exc:  # noqa: BLE001
            self.ctx.logger.warning("听歌：%s 失败：%s", tool_name, exc)
            return {"ok": False, "message": f"听歌失败：{exc}"}
        failed = _is_music_failure(answer) or answer.strip() in _FAILURE_TEXTS
        if not failed and fresh:
            self._remember_review_detail(kwargs, stream_id, "music", answer)
            self._remember_watch_reply_pending(kwargs, stream_id)
        try:
            _style = str(self._cfg().answer.style or "")
        except Exception:  # noqa: BLE001
            _style = ""
        return {
            "ok": not failed,
            "message": answer,
            "note": (
                "这首歌的听后感受都在上面了。还没发出去，你需要自己说出来给对方听；"
                + _tool_review_guide("music", _style)
                + "上面 message 里是你的参考，别整段照抄、别写成乐评或播报，用自己的话自然说；reply_style 用「正常回复」。"
                if not failed and fresh
                else ("这首已经发出去了/正在发，你不用再说一遍。"
                if not failed
                else "没听成。可以换个链接再试，或者直接告诉对方没听成。")
                if not failed
                else "没听成。可以换个链接再试，或者直接告诉对方没听成。"
            ),
        }

    @Tool(
        "watch_music_link",
        description=(
            "专管网易云音乐单曲：听一首网易云音乐，然后用自己的话说出听后感受（聊天里的网易云音乐卡片/链接都用这个，别调 watch_video_link）。"
            "会读歌曲信息、歌词（有翻译也带上）和评论区热评；"
            "纯音乐/纯伴奏或没歌词时还会分析音轨（节奏快慢、明暗、起伏）和频谱图。"
            "不抽帧看视频、不占视频每日额度，耗时一般几秒到几十秒。"
            "想聊网易云单曲「好不好听」「歌词讲了什么」「评论区在聊什么」时用这个。"
            "⚠️ 如果聊天里已经发出过你听完这首歌的评价（你自己发的那条），"
            "直接接着那条评价聊，**别再调这个**——再调只会拿到一模一样的缓存结果。"
        ),
        parameters=[
            ToolParameterInfo(
                name="url",
                param_type=ToolParamType.STRING,
                description="网易云音乐单曲链接（music.163.com / y.music.163.com / 163cn.tv 短链），或 QQ 网易云卡片的分享文案",
                required=True,
            ),
            ToolParameterInfo(
                name="question",
                param_type=ToolParamType.STRING,
                description="对方具体想知道什么，比如「歌词讲了什么」「评论区在聊什么」",
                required=False,
            ),
        ],
    )
    async def tool_watch_music_link(self, **kwargs: Any) -> dict[str, Any]:
        """给模型用的工具入口（只处理网易云音乐单曲；视频请用 watch_video_link）。

        Args:
            **kwargs: url / question。

        Returns:
            dict[str, Any]: ok/message/note。
        """
        url = str(kwargs.get("url") or "")
        question = str(kwargs.get("question") or "")
        cleaned = url.replace("\u200b", "").replace("\ufeff", "").strip()
        mref = MU.find_music(cleaned) if cleaned else None
        if mref is None and cleaned:
            import re as _re
            for u in _re.findall(r"https?://[^\s<>\"']+", cleaned):
                mref = MU.find_music(u)
                if mref is not None:
                    break
        if mref is None:
            return {
                "ok": False,
                "message": "这不是一个能认出来的网易云音乐单曲链接（支持 music.163.com / y.music.163.com 单曲链接、163cn.tv 短链，或 QQ 里的网易云分享文案）；B站/抖音视频请用 watch_video_link。",
                "note": "别硬猜歌名或歌词；确认是网易云单曲链接再试，视频请改用 watch_video_link。",
            }
        stream_id = str(kwargs.get("stream_id") or kwargs.get("session_id") or "")
        store = self._store
        if store is not None:
            cfg = self._cfg()
            left = store.cooldown_left(float(cfg.detect.cooldown_seconds))
            if left > 0:
                return {
                    "ok": False,
                    "message": f"刚看过/听过一个，还要等 {int(left)} 秒才能再试。",
                    "note": "别连着调，先跟对方聊刚才那个。",
                }
        return await self._tool_music_call(mref, stream_id, kwargs, question, "watch_music_link")


    # ---------------- 命令 ----------------

    @Command(
        "see",
        description="看一个B站或抖音视频，或听一首网易云音乐",
        pattern=r"^/see(?![_ ]+(?:login|logout|status|help)\b)[_ ]+(?P<url>\S+)(?:\s+(?P<question>.+))?$",
        intercept_message_level=1,
    )
    async def handle_see(self, **kwargs: Any) -> None:
        """手动命令：/see <链接> [问题]。

        Args:
            **kwargs: url / question / stream_id。
        """
        url = str(kwargs.get("url") or "")
        question = str(kwargs.get("question") or "")
        stream_id = str(kwargs.get("stream_id") or kwargs.get("session_id") or "")
        if not stream_id:
            return
        ref = LD.find_video(url)
        mref = MU.find_music(url) if ref is None else None
        if ref is None and mref is None:
            await self._notice(stream_id, "这个链接我认不出来…发个B站、抖音或网易云音乐的分享链接？")
            return
        if mref is not None:
            self._forget_sync_review_state(stream_id)
            await self._speak(stream_id, "等我去听听…")
            answer, _fresh, _fc = await self.watch_music(mref, stream_id, ask=question)
            if _fresh is False:
                self.ctx.logger.info("听歌：/see 等待了已有任务，评价由原调用方发送，不重复发 %s", mref.key)
                return
            sent = await self._speak(stream_id, answer)
            if sent is not False and not _is_music_failure(answer):
                self._mark_spoke(stream_id, "music", str(getattr(mref, "key", "") or ""))
            return
        self._forget_sync_review_state(stream_id)
        await self._speak(stream_id, "等我看一下…")
        answer, _fresh, _fc = await self.watch(ref, stream_id, ask=question)
        if _fresh is False:
            self.ctx.logger.info("看视频：/see 等待了已有任务，评价由原调用方发送，不重复发 %s", ref.key)
            return
        # /see 是用户明确要求，缓存命中也要回给他看
        sent = await self._speak(stream_id, answer)
        # 和 _handle 一样记账：窗口内告诉 Planner 别重调 watch 工具。
        if sent is not False and not _is_video_non_review(answer):
            self._mark_spoke(stream_id, "video", str(getattr(ref, "key", "") or ""))

    @Command(
        "see_help",
        description="看视频插件用法",
        pattern=r"^/see([_ ]+help)?$",
        intercept_message_level=1,
    )
    async def handle_help(self, **kwargs: Any) -> None:
        """用法说明。

        Args:
            **kwargs: stream_id。
        """
        stream_id = str(kwargs.get("stream_id") or kwargs.get("session_id") or "")
        if not stream_id:
            return
        await self._notice(stream_id, "\n".join([
            "/see <B站/抖音/网易云链接>  看这个视频，或听这首歌看评价",
            "/see_login      扫码登录B站（取字幕要用）",
            "/see_logout     退出登录",
            "/see_status     今天看了几个、花了多少",
            "",
            "命令带不带下划线都行：/see login 和 /see_login 一样。",
        ]))

    @staticmethod
    def _resolve_sender_id(kwargs: Any) -> str:
        """从命令上下文里拿发送者 ID（QQ号）。

        宿主会把 user_id 作为具名参数传进命令；老路径是
        message.message_info.user_info.user_id。两层都试，拿不到返回空串
        （拿不到 = 权限校验按拒绝处理，宁可误拒不误放）。
        """
        kwargs = kwargs or {}
        uid = kwargs.get("user_id")
        if uid:
            return str(uid).strip()
        message = kwargs.get("message")
        if isinstance(message, dict):
            user_info = (message.get("message_info") or {}).get("user_info") or {}
            return str(user_info.get("user_id") or "").strip()
        return ""

    def _is_login_admin(self, sender_id: str) -> bool:
        """/see_login、/see_logout 的权限校验：管理员白名单。

        2026-12-04 市场审核阻断项：这两个命令会改写/清空**全局**凭据
        credential.json，原来没有任何校验 —— 任意群成员或私聊用户触发
        一下就能把共享的B站登录态删掉，CC 字幕全挂。
        安全默认：白名单留空 = 谁都不放行（要先去配置页「权限」里填 QQ）。
        """
        raw: Any = []
        try:
            perm = getattr(self.config, "permission", None)
            raw = getattr(perm, "admin_users", []) if perm is not None else []
        except Exception:  # noqa: BLE001 强类型配置未注入时走下一层
            raw = []
        if not raw:
            try:
                raw = (
                    self.get_plugin_config_data().get("permission") or {}
                ).get("admin_users") or []
            except Exception:  # noqa: BLE001
                raw = []
        clean = str(sender_id or "").strip().lower()
        if clean.startswith("qq:"):
            clean = clean[3:].strip()
        if not clean:
            return False
        for admin in raw:
            a = str(admin or "").strip().lower()
            if a.startswith("qq:"):
                a = a[3:].strip()
            if a and a == clean:
                return True
        return False

    @Command(
        "see_login",
        description="扫码登录B站（取字幕要用）",
        pattern=r"^/see[_ ]+login$",
        intercept_message_level=1,
    )
    async def handle_login(self, **kwargs: Any) -> None:
        """扫码登录。

        流程：申请二维码 → 发图 → 轮询 → 存盘。

        ⚠️ 轮询在后台跑，命令本身立刻返回，
        否则钩子/命令链会被 180 秒的等待拖死。

        Args:
            **kwargs: stream_id。
        """
        stream_id = str(kwargs.get("stream_id") or kwargs.get("session_id") or "")
        if not stream_id:
            return
        # 2026-12-04 市场审核阻断项：登录会覆盖全局凭据，必须限定管理员。
        if not self._is_login_admin(self._resolve_sender_id(kwargs)):
            await self._notice(
                stream_id,
                "权限不足：/see_login 只有配置页「权限」白名单里的人能用。",
            )
            return
        await self._notice(stream_id, "正在申请登录二维码…")
        try:
            url, key = await LG.begin_login()
        except LG.LoginError as exc:
            await self._notice(stream_id, f"申请二维码失败：{exc}")
            return

        png = LG.make_qr_png(url)
        if not png:
            # ⚠️ 只有「画不出来」才是 qrcode 的问题。
            # 2026-12-02 现场：明明报的是 E_CAPABILITY_DENIED（manifest 没声明 send.image），
            # 却提示「qrcode 没装」，把人往错方向引。三种原因要分开说。
            await self._notice(stream_id, f"画不出二维码（qrcode 库不可用），用这个链接登录：{url}")
        else:
            try:
                import base64

                encoded = base64.b64encode(png).decode("ascii")
                await self.ctx.send.image(encoded, stream_id)
            except Exception as exc:  # noqa: BLE001
                text = str(exc)
                if "CAPABILITY" in text or "未获授权" in text:
                    self.ctx.logger.error("发送图片能力未授权：%s", exc)
                    await self._notice(
                        stream_id,
                        "发不出图片：插件没声明 send.image 能力。"
                        f"先用链接登录：{url}",
                    )
                else:
                    self.ctx.logger.warning("发二维码图片失败：%s", exc)
                    await self._notice(stream_id, f"二维码发不出去，用这个链接登录：{url}")

        await self._notice(stream_id, "用B站手机客户端扫码，180 秒内有效。扫完我告诉你结果。")

        async def _poll() -> None:
            """后台轮询。"""

            def _progress(state: str) -> None:
                """状态回调（只写日志，不刷屏）。"""
                self.ctx.logger.info("B站扫码：%s", state)

            try:
                cred = await LG.poll_login(key, on_progress=_progress)
            except LG.LoginError as exc:
                await self._notice(stream_id, f"登录没成：{exc}")
                return

            store = getattr(self, "_cred_store", None)
            if store is not None and store.save(cred):
                await self._notice(stream_id, f"登录成功（UID {cred.dedeuserid}）。现在能取 CC 字幕了。")
            else:
                await self._notice(stream_id, "扫码成功了，但凭据存盘失败，重启后会丢。")

        self._spawn(_poll())

    @Command(
        "see_logout",
        description="退出B站登录",
        pattern=r"^/see[_ ]+logout$",
        intercept_message_level=1,
    )
    async def handle_logout(self, **kwargs: Any) -> None:
        """清除凭据。

        Args:
            **kwargs: stream_id。
        """
        stream_id = str(kwargs.get("stream_id") or kwargs.get("session_id") or "")
        # 2026-12-04 市场审核阻断项：登出会直接删除全局凭据，必须限定管理员。
        if not self._is_login_admin(self._resolve_sender_id(kwargs)):
            if stream_id:
                await self._notice(
                    stream_id,
                    "权限不足：/see_logout 只有配置页「权限」白名单里的人能用。",
                )
            return
        store = getattr(self, "_cred_store", None)
        if store is not None:
            store.clear()
        if stream_id:
            await self._notice(stream_id, "已退出B站登录，字幕取不到了，只能靠转写或画面。")

    @Command(
        "see_status",
        description="看视频插件的状态",
        pattern=r"^/see[_ ]+status$",
        intercept_message_level=1,
    )
    async def handle_status(self, **kwargs: Any) -> None:
        """查状态。

        Args:
            **kwargs: stream_id。
        """
        stream_id = str(kwargs.get("stream_id") or kwargs.get("session_id") or "")
        store = self._store
        if store is None or not stream_id:
            return
        snap = store.snapshot()
        cfg = self._cfg()
        depth = depth_of(cfg.frames.read_depth)
        lines = [
            f"今天看了 {snap['videos']} 个，约 {snap['tokens']} token",
            f"缓存 {snap['cache_entries']} 条，ffmpeg {'有' if self._ffmpeg else '没有'}",
            f"看多细：{depth.label}（"
            + ("一次看完" if depth.chunk_seconds == 0 else f"超过 {depth.chunk_seconds // 60} 分钟就逐段看")
            + "）",
            f"没字幕时：{cfg.asr.mode}（fallback = 有字幕用字幕，没字幕才转写）",
        ]
        await self._notice(stream_id, "\n".join(lines))


def create_plugin() -> SeePlugin:
    """插件工厂。

    Returns:
        SeePlugin: 实例。
    """
    return SeePlugin()
