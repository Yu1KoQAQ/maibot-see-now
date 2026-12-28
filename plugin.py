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
import re
import shutil
import sys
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

import audio as AUD  # noqa: E402
import frames as FR  # noqa: E402
import linkdetect as LD  # noqa: E402
import login as LG  # noqa: E402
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

#: 解析评价发出后的「别重看」注入标记头（同上，幂等用）
SPOKE_HEADER = "【这条视频我已经看过、评价也发出去了】"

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
        #: 待认领的链接：会话 -> (VideoRef, 时间戳)。
        #: 群里常见「先发卡片，再单独 @ 一句」，两条消息分开；
        #: 链接那条没有 @，@ 那条没有链接，谁都触发不了。
        #: 所以把链接先存着，等后面的 @ 消息来认领。
        self._pending: dict[str, tuple[Any, float]] = {}
        #: 解析评价发出时间：会话 -> 时间戳（见 SPOKE_SUPPRESS_SECONDS）。
        #: 放内存即可——重载丢掉最多导致一次多余注入，无副作用。
        self._spoke_at: dict[str, float] = {}
        #: 本轮是否刚给 Planner 注入过「裸链接别接」：会话 -> 时间戳。
        #: 给 planner.after_response 用：模型没听话仍要 reply 时改成 wait。
        self._bare_suppress: dict[str, float] = {}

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

    async def _speak(self, stream_id: str, text: str) -> None:
        """发一条**她说的**消息（会进她的对话历史）。

        用在「我看完了，这个视频讲的是…」这类**属于她的话**上。
        传 sync_to_maisaka_history=True + guided_reply，她下一轮才知道自己说过。

        Args:
            stream_id: 目标会话。
            text: 文本。
        """
        await self._send(stream_id, text, sync=True)

    async def _notice(self, stream_id: str, text: str) -> None:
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
        """
        await self._send(stream_id, text, sync=False)

    async def _send(self, stream_id: str, text: str, *, sync: bool) -> None:
        """统一的发送实现。

        Args:
            stream_id: 目标会话。
            text: 文本。
            sync: 是否同步进 Maisaka 对话历史。
        """
        # ⚠️ 2026-12-03 现场：分析跑完了（vlm 返回 169 字），但消息没发出去，
        # 日志里连一条发送记录都没有。原来这里空 stream_id/text 是**静默 return**，
        # 出问题完全看不见。现在每一步都留痕。
        if not stream_id:
            self.ctx.logger.warning("看视频：发送跳过——stream_id 为空（text %d 字）", len(text or ""))
            return
        if not text:
            self.ctx.logger.warning("看视频：发送跳过——text 为空（stream %s）", stream_id[:12])
            return
        try:
            await self.ctx.call_capability(
                "send.text",
                text=text,
                stream_id=stream_id,
                sync_to_maisaka_history=sync,
                maisaka_source_kind="guided_reply" if sync else "plugin_send",
            )
            self.ctx.logger.info("看视频：已发送 %d 字到 %s（sync=%s）", len(text), stream_id[:12], sync)
        except Exception as exc:  # noqa: BLE001
            self.ctx.logger.warning("看视频：发送失败（已忽略）%s", exc)

    def _spawn(self, coro: Any) -> None:
        """把协程丢到后台跑，并记账以便卸载时取消。

        Args:
            coro: 协程对象。
        """
        task = asyncio.create_task(coro)
        self._tasks.add(task)
        task.add_done_callback(self._tasks.discard)

    # ---------------- 核心流程 ----------------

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

        # ① 缓存
        cache_key = ref.key + ("@" + stream_id if stream_id else "")
        cached = store.get(cache_key, cfg.budget.cache_ttl_hours)
        if cached is None and stream_id:
            cached = store.get(ref.key, cfg.budget.cache_ttl_hours)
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
        existing = self._inflight.get(ref.key)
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
        self._inflight[ref.key] = _placeholder
        try:
            async with self._semaphore:
                # 回查缓存：排队期间可能已有人跑完
                _c2 = store.get(ref.key, cfg.budget.cache_ttl_hours) if store else None
                if _c2 is not None and _c2.answer:
                    if not _placeholder.done(): _placeholder.set_result(_c2.answer)
                    self._inflight.pop(ref.key, None)
                    return _c2.answer, False, True
                workdir = self._data_dir() / "tmp" / uuid.uuid4().hex
                task: asyncio.Task = asyncio.create_task(
                    self._run_pipeline(ref, stream_id, workdir, ask, cfg, store)
                )
                self._inflight[ref.key] = task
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
                    self._inflight.pop(ref.key, None)
        finally:
            # 排队等信号量时被取消也要清掉占位，否则后来者会永远 await 一个不会完成的 future
            if not _placeholder.done():
                _placeholder.cancel()
            if self._inflight.get(ref.key) is _placeholder:
                self._inflight.pop(ref.key, None)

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

        # ②.5 取热门评论（补视频本身没有的信息）
        comments: list[str] = []
        if cfg.audio.fetch_comments and int(cfg.audio.comment_limit) > 0:
            comments = await RS.fetch_comments(
                info,
                self._credential(),
                limit=int(cfg.audio.comment_limit),
            )
            self.ctx.logger.info("看视频：取到 %d 条评论", len(comments))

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
        store.put(
            CachedResult(
                key=ref.key,
                title=info.title,
                answer=answer,
                style=str(cfg.answer.style),
                source=transcript.source,
                frames=used_frames,
                tokens=result.tokens_estimate,
            )
        )
        if stream_id:
            store.put(CachedResult(key=ref.key + "@" + stream_id, answer=answer, created_at=time.time()))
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
        limit = int(cfg.answer.max_chars)
        if limit <= 0:
            return answer
        style = str(cfg.answer.style)
        if style == "deep":
            return answer
        cap = limit * (4 if style == "detailed" else 2)
        return answer[:cap] if len(answer) > cap else answer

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
            if not cfg.plugin.enabled or cfg.detect.trigger_mode == "off":
                return {"action": "continue"}

            message = kwargs.get("message")
            if not isinstance(message, dict):
                return {"action": "continue"}
            if message.get("is_notify"):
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
                await self._speak(stream_id, answer)
                # 记账给 inject_spoke_note：窗口内告诉她「评价已发出，别重调 watch」。
                # 宿主把这条消息接进思考流有 ~20 秒滞后，不记她就会在滞后期间重看。
                # 失败文案不算评价（没看成不写缓存，也不该拦着她重试）。
                if (answer or "").strip() not in _FAILURE_TEXTS:
                    self._spoke_at[stream_id] = time.time()
                    self._prune_spoke()
            else:
                self.ctx.logger.info("看视频：_handle 跳过发送（inflight 等待，%s）", ref.key)
        except Exception as exc:  # noqa: BLE001
            self.ctx.logger.error("看视频：_handle 异常 %s %s", ref.key, exc)
        finally:
            if ack_task is not None and not ack_task.done():
                ack_task.cancel()

    def _prune_spoke(self) -> None:
        """清掉窗口外的记账，防止 dict 无限长。"""
        cutoff = time.time() - SPOKE_SUPPRESS_SECONDS
        for sid in [s for s, t in self._spoke_at.items() if t < cutoff]:
            self._spoke_at.pop(sid, None)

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
                if not (isinstance(item, dict) and PLANNER_HEADER in _item_text(item))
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
                return {"action": "continue"}

            items = kwargs.get("items")
            if not isinstance(items, list):
                return {"action": "continue"}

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
                if not (isinstance(item, dict) and SPOKE_HEADER in _item_text(item))
            ]
            cleaned.append(_make_system_item(text))
            self.ctx.logger.info(
                "看视频：已注入 Planner「评价已发出别重看」（%.0f 秒前发的，会话 %s）",
                age, sid[:12],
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

    # ---------------- 工具 ----------------

    @Tool(
        "watch_video_link",
        description=(
            "真正看一遍视频的画面，然后用自己的话说出视频里发生了什么。"
            "和 parse_bilibili_video 的区别：那个只拿标题/简介/官方AI总结，"
            "很多视频没有AI总结，那个就只会返回空；这个会真的抽帧看画面。"
            "所以：想聊视频内容、想知道「画面里是什么」「讲了什么」时用这个；"
            "只想快速确认视频标题和UP主时用那个。"
            "耗时几十秒到几分钟。想了解视频内容时优先用这个，别用 parse_bilibili_video。"
            "⚠️ 如果聊天里已经发出过你看完视频的评价（你自己发的那条解析消息），"
            "直接接着那条评价聊，**别再调这个**——再调只会拿到一模一样的缓存结果。"
        ),
        parameters=[
            ToolParameterInfo(
                name="url",
                param_type=ToolParamType.STRING,
                description="B站视频链接、BV号、av号，或抖音分享链接",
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
        """给模型用的工具入口。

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
        if ref is None:
            return {
                "ok": False,
                "message": "这不是一个能认出来的视频链接（支持B站和抖音分享链接）。",
            }
        stream_id = str(kwargs.get("stream_id") or kwargs.get("session_id") or "")

        # ⚠️ 2026-12-02 加（第十六轮审查 O2）：工具路径也要走冷却。
        # 钩子路径有 30 秒冷却，但工具和 /see 命令原来绕过了——
        # 模型可能连环调 watch_video_link，一天额度瞬间烧完。
        # 手动 /see 仍然放行（明确意图），只约束模型自主调用。
        store = self._store
        if store is not None:
            cfg = self._cfg()
            left = store.cooldown_left(float(cfg.detect.cooldown_seconds))
            if left > 0:
                return {
                    "ok": False,
                    "message": f"刚看过一个，还要等 {int(left)} 秒才能再看。",
                    "note": "别连着调，先跟对方聊刚才那个。",
                }

        try:
            answer, fresh, from_cache = await self.watch(ref, stream_id, ask=question)
            if not fresh:
                answer = f"（这个之前看过了）{answer}"
        except Exception as exc:  # noqa: BLE001
            self.ctx.logger.warning("watch_video_link 失败：%s", exc)
            return {
                "ok": False,
                "message": f"看视频失败：{exc}",
            }

        # ⚠️ watch() 在失败时也会返回一句人话（「这个视频我打不开…」），
        # 那是**发出去的回复**，不是工具结果。工具结果要带明确标记，
        # 否则模型读到一句「没看成」，会以为工具失败了、不再往下追。
        failed = answer.strip() in _FAILURE_TEXTS
        return {
            "ok": not failed,
            "message": answer,
            "note": (
                "视频看完了，下面是你看完后想说的话。还没发出去，你需要自己说出来给对方听。"
                if not failed and fresh and not from_cache
                else ("这个视频已经发出去了/正在发，你不用再说一遍。"
                if not failed
                else "没看成。可以换个链接再试，或者直接告诉对方没看成。")
                if not failed
                else "没看成。可以换个链接再试，或者直接告诉对方没看成。"
            ),
        }

    # ---------------- 命令 ----------------

    @Command(
        "see",
        description="看一个B站或抖音视频",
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
        if ref is None:
            await self._notice(stream_id, "这个链接我认不出来…发个B站或抖音的分享链接？")
            return
        await self._speak(stream_id, "等我看一下…")
        answer, _fresh, _fc = await self.watch(ref, stream_id, ask=question)
        # /see 是用户明确要求，缓存命中也要回给他看
        await self._speak(stream_id, answer)
        # 和 _handle 一样记账：窗口内告诉 Planner 别重调 watch 工具。
        if (answer or "").strip() not in _FAILURE_TEXTS:
            self._spoke_at[stream_id] = time.time()
            self._prune_spoke()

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
            "/see <B站/抖音链接>  看这个视频",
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