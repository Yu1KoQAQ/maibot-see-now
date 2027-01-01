# -*- coding: utf-8 -*-
"""B站解析：把 VideoRef 变成"能用的东西"。

产出四样：
1. **元信息** —— 标题、UP、时长、简介、播放量
2. **cid** —— 后面取字幕、取播放地址都要它
3. **字幕** —— 有就返回逐句原文（0 成本、最准）
4. **直链** —— 单文件 MP4（fnval=1），给 ffmpeg 流式抽帧用

## 三个必须知道的坑

⚠️ **fnval 不能用 4048。**
`bilibili_api` 的 `get_download_url()` 硬编码 `fnval=4048`（DASH，音视频分离），
拿到的流要 mux 才能给 ffmpeg 读，而且 `-ss` 没法 seek。
我们直接打 playurl 接口带 `fnval=1`，拿 `durl` 里的单文件 MP4。

⚠️ **字幕要登录态。**
未登录调 `get_player_info()` 返回的 `subtitle` 是空的。
没登录也能跑，只是拿不到字幕，那就只能靠 ASR 或画面。

⚠️ **网络调用一律包超时。**
宿主 runner 里任何没设超时的 await 都可能挂死整条链。
"""
from __future__ import annotations

import asyncio
import json
import re
from dataclasses import dataclass, field
from typing import Any

import httpx

from linkdetect import _DOUYIN_SHORT_HOSTS as LD_DOUYIN_SHORT_HOSTS
from linkdetect import _SHORT_HOSTS as LD_SHORT_HOSTS
from linkdetect import VideoRef

#: playurl 接口（单文件 MP4）
_PLAYURL = "https://api.bilibili.com/x/player/playurl"

#: 分 P 信息接口
_VIEW = "https://api.bilibili.com/x/web-interface/view"

#: 浏览器 UA，缺了会被 412
_UA = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36"
)

#: 抖音用 iPhone 分享页 UA（实测匿名可拿到 _ROUTER_DATA）
_DOUYIN_UA = (
    "Mozilla/5.0 (iPhone; CPU iPhone OS 17_2 like Mac OS X) "
    "AppleWebKit/605.1.15 (KHTML, like Gecko) Version/17.2 Mobile/15E148 Safari/604.1"
)

#: 抖音参考页
_DOUYIN_REFERER = "https://www.douyin.com/"

#: 分享页内嵌数据
_ROUTER_DATA_RE = re.compile(r"window\._ROUTER_DATA\s*=\s*(.*?)</script>", re.DOTALL)

#: 默认超时（秒）
DEFAULT_TIMEOUT = 15.0


class ResolveError(Exception):
    """解析失败。

    Attributes:
        reason: 机器可读原因码，如 `not_found` / `no_cid` / `timeout`。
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
class VideoInfo:
    """一个视频的完整信息。

    Attributes:
        bvid: BV 号。
        aid: av 号（数字）。
        cid: 当前分 P 的 cid。
        title: 标题。
        owner: UP 主昵称。
        duration: 时长（秒）。
        desc: 简介。
        view: 播放量。
        page: 分 P 序号。
        pages: 全部分 P 的 (序号, 标题, cid, 时长)。
        subtitle: 字幕纯文本（已拼好），空串表示没有。
        subtitle_lines: 字幕逐句列表 `(起始秒, 文本)`。
        direct_url: 单文件 MP4 直链。
        quality: 实际拿到的清晰度代码。
        platform: 平台标识：bilibili / douyin。
        referer: 取流时该带的 Referer。
        user_agent: 取流时该带的 UA；空串表示用 stream.py 的默认浏览器 UA。
        images: 图文作品的图片直链列表（抖音图文）；非空时 direct_url 为空。
        extra: 其他杂项。
    """

    bvid: str = ""
    aid: int = 0
    cid: int = 0
    title: str = ""
    owner: str = ""
    duration: float = 0.0
    desc: str = ""
    view: int = 0
    page: int = 1
    pages: list[tuple[int, str, int, float]] = field(default_factory=list)
    subtitle: str = ""
    subtitle_lines: list[tuple[float, str]] = field(default_factory=list)
    direct_url: str = ""
    quality: int = 0
    platform: str = "bilibili"
    referer: str = "https://www.bilibili.com/"
    user_agent: str = ""
    images: list[str] = field(default_factory=list)
    extra: dict[str, Any] = field(default_factory=dict)

    @property
    def has_subtitle(self) -> bool:
        """有没有拿到字幕。

        Returns:
            bool: 有返回 True。
        """
        return bool(self.subtitle.strip())


def _headers(referer: str = "https://www.bilibili.com/") -> dict[str, str]:
    """构造请求头。

    Args:
        referer: 来源页，B站对 referer 校验很严。

    Returns:
        dict[str, str]: 请求头。
    """
    return {"User-Agent": _UA, "Referer": referer, "Accept": "*/*"}


def _cookie_header(credential: Any) -> str:
    """把 credential 对象转成 Cookie 头。

    Args:
        credential: `bilibili_api.Credential` 实例或 None。

    Returns:
        str: Cookie 头，没有凭据时返回空串。
    """
    if credential is None:
        return ""
    parts: list[str] = []
    for name in ("sessdata", "bili_jct", "buvid3", "dedeuserid"):
        value = getattr(credential, name, None)
        if not value:
            continue
        cookie_name = {
            "sessdata": "SESSDATA",
            "bili_jct": "bili_jct",
            "buvid3": "buvid3",
            "dedeuserid": "DedeUserID",
        }[name]
        parts.append(f"{cookie_name}={value}")
    return "; ".join(parts)


def _host_from_raw(raw: str, allowed: tuple[str, ...], default: str) -> str:
    """从短链原始匹配文本里取回域名（协议可省）。

    Args:
        raw: VideoRef.raw，如 `bili2233.cn/zHhjVxC` 或 `https://b23.tv/abc`。
        allowed: 允许的域名列表。
        default: 认不出时的默认域名。

    Returns:
        str: 小写域名。
    """
    m = re.search(r"(?:https?://)?([0-9A-Za-z.-]+)/", raw or "")
    if m and m.group(1).lower() in allowed:
        return m.group(1).lower()
    return default


async def expand_short(ref: VideoRef, timeout: float = DEFAULT_TIMEOUT) -> VideoRef:
    """展开 b23.tv 短链，拿到真实的 BV 号。

    Args:
        ref: kind 为 `short` 的引用。
        timeout: 超时秒数。

    Returns:
        VideoRef: 展开后的引用；展不开就原样返回。

    Raises:
        ResolveError: 网络失败且无法降级时抛出。
    """
    if ref.kind != "short":
        return ref
    # ⚠️ 2026-12-03 修：原来硬拼 `https://b23.tv/{ident}`，
    # 丢掉了原始域名。B站有多个短链域名（bili2233.cn 等），
    # 用别的域名发来的 slug 拼到 b23.tv 上会 404 或跳到别处。
    # 现在从 ref.raw 里取回原 host；取不到才回落到 b23.tv。
    host = _host_from_raw(ref.raw, LD_SHORT_HOSTS, "b23.tv")
    url = f"https://{host}/{ref.ident}"
    try:
        async with httpx.AsyncClient(
            timeout=httpx.Timeout(timeout, connect=min(timeout, 8.0)),
            follow_redirects=True,
            headers=_headers(),
        ) as client:
            resp = await client.get(url)
            final = str(resp.url)
    except Exception as exc:  # noqa: BLE001
        raise ResolveError("short_expand_failed", str(exc)) from exc

    # 从最终 URL 里抠 BV 号（re 已在模块顶部导入，这里不能再 import，否则遮蔽）
    m = re.search(r"(BV[0-9A-Za-z]{10})", final, re.IGNORECASE)
    if not m:
        raise ResolveError("short_no_bvid", final[:120])
    return VideoRef("bvid", "BV" + m.group(1)[2:], ref.page, ref.raw)


async def expand_bangumi(ref: VideoRef, timeout: float = DEFAULT_TIMEOUT) -> VideoRef:
    """把番剧链接（ep/ss）解析成可播放的 bvid。

    ⚠️ 2026-12-03 加：原来完全不认番剧链接，用户发 `/bangumi/play/ep123` 等于没发。

    走 pgc 接口：ep 用 `ep_id`，ss 用 `season_id`；
    拿到 episodes 列表后取**第一集**（用户说「看这个番」通常指第一集）。

    Args:
        ref: kind 为 `bangumi` 的引用，ident 形如 `ep123456` / `ss12345`。
        timeout: 超时秒数。

    Returns:
        VideoRef: 展开后的 bvid 引用。

    Raises:
        ResolveError: 拿不到任何可播放分集时抛出。
    """
    if ref.kind != "bangumi":
        return ref
    ident = ref.ident  # ep123456 / ss12345
    # ⚠️ 2026-12-03 实测：pgc API（/pgc/view/web/season）不带登录态时
    # 返回 `code:0` 但 `data:{}` —— 空数据，猜不出是没权限还是没有。
    # 带 cookie 又可能返回非 JSON（风控页），直接 json() 会崩。
    #
    # 改走**网页解析**：番剧播放页 HTML 里有 `"bvid":"BV..."`，
    # 实测 ss33378 → BV1PQ4y1N7V8，不需要登录。
    url = f"https://www.bilibili.com/bangumi/play/{ident}"
    try:
        async with httpx.AsyncClient(
            timeout=httpx.Timeout(timeout, connect=min(timeout, 8.0)),
            follow_redirects=True,
            headers=_headers("https://www.bilibili.com/"),
        ) as client:
            resp = await client.get(url)
            html = resp.text
    except Exception as exc:  # noqa: BLE001
        raise ResolveError("bangumi_failed", str(exc)) from exc

    m = re.search(r'"bvid":"(BV[0-9A-Za-z]{10})"', html, re.IGNORECASE)
    if not m:
        raise ResolveError("bangumi_no_bvid", f"{ident} 页面里没找到 bvid")
    bvid = "BV" + m.group(1)[2:]
    # resolve.py 没有 logger（本模块只做纯解析，日志在 plugin.py 记）
    return VideoRef("bvid", bvid, 1, ref.raw)


async def fetch_info(
    ref: VideoRef,
    credential: Any = None,
    timeout: float = DEFAULT_TIMEOUT,
) -> VideoInfo:
    """拿视频元信息 + 分 P 列表。

    走原始 HTTP 而不是 `bilibili_api`，原因有两个：
    1. 少一层依赖，异常更可控；
    2. `bilibili_api` 的 `get_info()` 内部会做重试，超时行为不透明。

    Args:
        ref: 视频引用。
        credential: 可选凭据。
        timeout: 超时秒数。

    Returns:
        VideoInfo: 元信息（不含字幕和直链）。

    Raises:
        ResolveError: 视频不存在、被删、或网络失败。
    """
    params: dict[str, Any] = {}
    if ref.kind == "bvid":
        params["bvid"] = ref.ident
    elif ref.kind == "aid":
        params["aid"] = ref.ident
    else:
        raise ResolveError("need_expand", f"kind={ref.kind} 需要先展开")

    headers = _headers()
    cookie = _cookie_header(credential)
    if cookie:
        headers["Cookie"] = cookie

    try:
        async with httpx.AsyncClient(
            timeout=httpx.Timeout(timeout, connect=min(timeout, 8.0)),
            follow_redirects=True,
            headers=headers,
        ) as client:
            resp = await client.get(_VIEW, params=params)
            payload = resp.json()
    except Exception as exc:  # noqa: BLE001
        raise ResolveError("network", str(exc)) from exc

    # ⚠️ 不能写 `payload.get("code") or -1`：成功时 code 是 0，
    # `0 or -1` 会变成 -1，把成功判成失败。这个 bug 让 fetch_info 一直报 api_error。
    code = int(payload.get("code", -1))
    if code != 0:
        raise ResolveError("api_error", f"code={code} msg={payload.get('message')}")

    data = payload.get("data") or {}
    if not data:
        raise ResolveError("not_found", "data 为空")

    info = VideoInfo(
        bvid=str(data.get("bvid") or ""),
        aid=int(data.get("aid") or 0),
        title=str(data.get("title") or ""),
        owner=str((data.get("owner") or {}).get("name") or ""),
        duration=float(data.get("duration") or 0),
        desc=str(data.get("desc") or ""),
        view=int((data.get("stat") or {}).get("view") or 0),
        page=ref.page,
    )

    pages = data.get("pages") or []
    for item in pages:
        try:
            info.pages.append(
                (
                    int(item.get("page") or 0),
                    str(item.get("part") or ""),
                    int(item.get("cid") or 0),
                    float(item.get("duration") or 0),
                )
            )
        except (TypeError, ValueError):
            continue

    # 选当前分 P 的 cid
    chosen = None
    for page_no, _part, cid, dur in info.pages:
        if page_no == ref.page:
            chosen = (cid, dur)
            break
    if chosen is None and info.pages:
        chosen = (info.pages[0][2], info.pages[0][3])
    if chosen is None:
        cid = int(data.get("cid") or 0)
        chosen = (cid, info.duration)

    info.cid = int(chosen[0])
    if chosen[1] > 0:
        # 2027-01-01（v0.8.5）：B 站多 P 的 data.duration 是全系列总时长，第 1 P 也要用 pages 里自己的时长。
        # 只对 ref.page > 1 覆盖会让默认链接/第 1 P 按总时长排帧、切段，后半时间点全 seek 不到。
        info.duration = float(chosen[1])

    if not info.cid:
        raise ResolveError("no_cid", f"bvid={info.bvid}")

    return info


async def fetch_subtitle(
    info: VideoInfo,
    credential: Any = None,
    timeout: float = DEFAULT_TIMEOUT,
) -> None:
    """取 CC 字幕，填进 info（原地修改）。

    字幕是**最便宜也最准**的内容来源：逐句原文，零 token。
    拿不到不是错误——很多视频本来就没字幕。

    Args:
        info: 视频信息，会被原地填充。
        credential: 可选凭据（没登录基本拿不到）。
        timeout: 超时秒数。
    """
    headers = _headers(f"https://www.bilibili.com/video/{info.bvid}")
    cookie = _cookie_header(credential)
    if cookie:
        headers["Cookie"] = cookie

    try:
        async with httpx.AsyncClient(
            timeout=httpx.Timeout(timeout, connect=min(timeout, 8.0)),
            follow_redirects=True,
            headers=headers,
        ) as client:
            resp = await client.get(
                # ⚠️ **必须用 wbi/v2**（2026-12-02 实测）。
                # x/player/v2 返回的字幕 URL 是旧的，直接下会 403；
                # wbi/v2 返回的带签名，能正常下载。
                "https://api.bilibili.com/x/player/wbi/v2",
                params={"bvid": info.bvid, "cid": info.cid},
            )
            payload = resp.json()
    except Exception:  # noqa: BLE001
        return

    if int(payload.get("code", -1)) != 0:
        return

    data = payload.get("data") or {}
    subtitle = data.get("subtitle") or {}
    items = subtitle.get("subtitles") or []
    if not items:
        return

    # 语言优先级：人工中文字幕 > AI 中文字幕 > 第一个。
    #
    # ⚠️ 2026-12-02 修：原来只认 `lan.startswith("zh")`，
    # 但 B站 AI 字幕的 lan 是 `ai-zh`（不以 zh 开头），全被跳过。
    # 实测很多视频只有 ai-zh，等于永远拿不到字幕。
    def _rank(item: dict) -> int:
        """给字幕语言打分，越小越优先。

        Args:
            item: 字幕条目。

        Returns:
            int: 优先级。
        """
        lan = str(item.get("lan") or "").lower()
        if lan in ("zh-cn", "zh-hans", "zh"):
            return 0
        if lan == "ai-zh":
            return 1
        if lan.startswith("zh"):
            return 2
        return 9

    chosen = min(items, key=_rank)

    sub_url = str(chosen.get("subtitle_url") or "")
    if not sub_url:
        return
    if sub_url.startswith("//"):
        sub_url = "https:" + sub_url

    # 下载字幕也带 Cookie：aisubtitle.hdslb.com 对无凭据请求会 403。
    sub_headers = _headers()
    if cookie:
        sub_headers["Cookie"] = cookie
    try:
        async with httpx.AsyncClient(
            timeout=httpx.Timeout(timeout, connect=min(timeout, 8.0)),
            follow_redirects=True,
            headers=sub_headers,
        ) as client:
            resp = await client.get(sub_url)
            body = resp.json()
    except Exception:  # noqa: BLE001
        return

    lines: list[tuple[float, str]] = []
    for entry in body.get("body") or []:
        try:
            start = float(entry.get("from") or 0.0)
            text = str(entry.get("content") or "").strip()
        except (TypeError, ValueError):
            continue
        if text:
            lines.append((start, text))

    if lines:
        info.subtitle_lines = lines
        info.subtitle = "".join(text for _start, text in lines)


async def fetch_direct_url(
    info: VideoInfo,
    credential: Any = None,
    quality: int = 16,
    timeout: float = DEFAULT_TIMEOUT,
) -> None:
    """取单文件 MP4 直链（fnval=1），填进 info（原地修改）。

    ⚠️ **必须 fnval=1**。fnval=4048 返回的是 DASH（音视频分离），
    ffmpeg 拿到手没法直接 `-ss` seek，得先 mux 一遍。

    Args:
        info: 视频信息，会被原地填充。
        credential: 可选凭据（高清要登录，360P 匿名可用）。
        quality: 清晰度代码（16=360P，32=480P，6=240P）。
        timeout: 超时秒数。
    """
    params = {
        "bvid": info.bvid,
        "cid": info.cid,
        "qn": quality,
        "fnval": 1,          # ← 单文件 MP4，不是 DASH
        "fourk": 0,
        "platform": "html5",
        "high_quality": 1,
    }
    headers = _headers(f"https://www.bilibili.com/video/{info.bvid}")
    cookie = _cookie_header(credential)
    if cookie:
        headers["Cookie"] = cookie

    try:
        async with httpx.AsyncClient(
            timeout=httpx.Timeout(timeout, connect=min(timeout, 8.0)),
            follow_redirects=True,
            headers=headers,
        ) as client:
            resp = await client.get(_PLAYURL, params=params)
            payload = resp.json()
    except Exception as exc:  # noqa: BLE001
        raise ResolveError("playurl_network", str(exc)) from exc

    if int(payload.get("code", -1)) != 0:
        raise ResolveError("playurl_error", str(payload.get("message")))

    data = payload.get("data") or {}
    durl = data.get("durl") or []
    if not durl:
        raise ResolveError("no_durl", "playurl 没有返回 durl，可能是 DASH 或需要登录")

    info.direct_url = str(durl[0].get("url") or "")
    info.quality = int(data.get("quality") or quality)
    if not info.direct_url:
        raise ResolveError("empty_durl", "durl[0].url 为空")



async def fetch_comments(
    info: VideoInfo,
    credential: Any = None,
    *,
    limit: int = 12,
    timeout: float = DEFAULT_TIMEOUT,
) -> list[str]:
    """取热门评论（按点赞排序）。

    ## 为什么要评论

    视频本身只告诉你「它讲了什么」，评论区告诉你**别人怎么看**：
    哪个点是全场共鸣、哪句台词被反复引用、有什么背景是视频里没说的。
    这些能让她的评价更有血肉，也能避免她说些「大家都不同意」的话。

    ## 三个实现细节

    ⚠️ **按热度排（sort=2）**，不按时间。按时间拿到的是最新几条，
    往往是「沙发」「顶」这种没营养的；按热度才是真正的共识。

    ⚠️ **不要楼中楼**。只要一级评论，回复里的对话脱离上下文没意义。

    ⚠️ **过滤掉过短和纯表情**。三个字的「好看」「泪目」占地方但不提供信息。

    Args:
        info: 视频信息（要 aid）。
        credential: 可选凭据（评论不需要登录，但带上能拿更多）。
        limit: 最多取几条。
        timeout: 超时秒数。

    Returns:
        list[str]: 评论文本，按点赞降序；失败返回空列表。
    """
    if not info.aid:
        # 2026-12-31：抖音视频没有 B 站 aid，本来就不支持评论；写明原因，别静默当「0 条热评」。
        try:
            info.extra["comments_error"] = (
                "抖音视频暂不支持取评论"
                if str(info.platform or "").lower() == "douyin"
                else "没有B站aid（非B站视频），取不到评论"
            )
        except Exception:  # noqa: BLE001
            pass
        return []

    params = {
        "type": 1,
        "oid": info.aid,
        "sort": 2,      # 2 = 按热度
        # 2026-12-31 修：B站旧回复接口 ps 上限是 20，传 21~30 会返回 code=-400
        # 「ps out of bounds」且 data 为空——之前默认 limit=12 → ps=24 → 全部视频评论恒为 0 条。
        "ps": min(20, max(limit * 2, 20)),
        "pn": 1,
    }
    headers = _headers(f"https://www.bilibili.com/video/{info.bvid}")
    cookie = _cookie_header(credential)
    if cookie:
        headers["Cookie"] = cookie

    try:
        async with httpx.AsyncClient(
            timeout=httpx.Timeout(timeout, connect=min(timeout, 8.0)),
            follow_redirects=True,
            headers=headers,
        ) as client:
            resp = await client.get(
                "https://api.bilibili.com/x/v2/reply",
                params=params,
            )
            payload = resp.json()
    except Exception as exc:  # noqa: BLE001
        try:
            info.extra["comments_error"] = "网络异常：" + str(exc)[:80]
        except Exception:  # noqa: BLE001
            pass
        return []

    if int(payload.get("code", -1)) != 0:
        try:
            info.extra["comments_error"] = "code=%s %s" % (payload.get("code"), str(payload.get("message") or "")[:60])
        except Exception:  # noqa: BLE001
            pass
        return []

    _data = payload.get("data") or {}
    # 2026-12-31：置顶评论（top_replies）也要；有的视频热评在置顶里。
    replies = list(_data.get("top_replies") or []) + list(_data.get("replies") or [])
    out: list[tuple[float, str]] = []
    seen_ids: set[str] = set()
    for item in replies:
        if not isinstance(item, dict):
            continue
        _rpid = str(item.get("rpid") or "")
        if _rpid and _rpid in seen_ids:
            continue
        if _rpid:
            seen_ids.add(_rpid)
        content = item.get("content") or {}
        text = str(content.get("message") or "").strip()
        if not text:
            continue
        # 压掉换行和多余空格，一条评论压成一行
        text = " ".join(text.split())
        # 太短的（「好看」「泪目」「顶」）没有信息量，跳过
        if len(text) < 8:
            continue
        like = int(item.get("like") or 0)
        # ⚠️ 2026-12-02 加（审查 像4）：不只看点赞，也看信息量。
        # 一句话的高赞（「哈哈哈」「泪目」）信息量低，占地方；
        # 中等长度 + 高赞的才是真正有内容的评论。
        info_score = like * min(len(text), 100) / 100.0
        out.append((info_score, f"[{like}赞] {text[:120]}"))
        if len(out) >= limit * 2:
            break

    # 按信息量排序后取前 limit 条
    out.sort(key=lambda x: x[0], reverse=True)
    return [line for _score, line in out[:limit]]

    return out


# ==================== 抖音解析 ====================
#
# 匿名可看：分享页 HTML 里内嵌 `window._ROUTER_DATA`，含标题、作者、时长、
# 播放地址（playwm 带水印 → 去掉 wm 拿无水印版）。
# 抖音 Cookie 是**可选项**：填了才去取官方 AI 总结/章节要点作为文字补充；
# 不填照样能看（靠抽帧画面 + 元信息）。


def parse_douyin_share(html: str) -> dict[str, Any]:
    """从抖音分享页 HTML 里解析视频元信息和直链。

    Args:
        html: 分享页 HTML。

    Returns:
        dict[str, Any]: aweme_id / title / owner / duration / desc / view / direct_url。

    Raises:
        ResolveError: 页面里没有可用数据（风控页、图文、结构变化）。
    """
    m = _ROUTER_DATA_RE.search(html or "")
    if not m:
        raise ResolveError("douyin_no_data", "分享页里没有 _ROUTER_DATA（可能被风控页拦了）")
    raw_router = m.group(1).strip()
    try:
        data = json.loads(raw_router)
    except Exception:  # noqa: BLE001
        # 有些分享页写成 `window._ROUTER_DATA = {...};`，末尾多一个分号
        try:
            data = json.loads(raw_router.rstrip(";").strip())
        except Exception as exc:  # noqa: BLE001
            raise ResolveError("douyin_bad_json", str(exc)[:120]) from exc

    item: dict[str, Any] | None = None
    loader = data.get("loaderData") if isinstance(data, dict) else None
    if isinstance(loader, dict):
        for value in loader.values():
            if not isinstance(value, dict):
                continue
            info_res = value.get("videoInfoRes") or {}
            if not isinstance(info_res, dict):
                continue
            item_list = info_res.get("item_list") or []
            if item_list and isinstance(item_list[0], dict):
                item = item_list[0]
                break
    if item is None:
        raise ResolveError("douyin_no_item", "loaderData 里没有视频信息")

    # 图文作品（note）：分享数据在 note_(id)/page，item 里有 images 列表，
    # video.play_addr 指向的是背景音乐 mp3 而不是视频，不能当真视频下载。
    raw_images = item.get("images")
    raw_images = raw_images if isinstance(raw_images, list) else []
    is_note = bool(raw_images)
    images: list[str] = []
    for img in raw_images:
        if not isinstance(img, dict):
            continue
        url_list = img.get("url_list")
        if not isinstance(url_list, list) or not url_list:
            url_list = img.get("download_url_list")
        if not isinstance(url_list, list):
            url_list = []
        img_urls = [str(u) for u in url_list if u]
        if not img_urls:
            continue
        # 优先选 jpeg 版本（后续送视觉模型统一按 image/jpeg 编码）
        picked = next(
            (u for u in img_urls if ".jpeg" in u.lower() or ".jpg" in u.lower()),
            img_urls[0],
        )
        images.append(picked)
    media_type = "note" if is_note else "video"

    video = item.get("video")
    if not isinstance(video, dict):
        video = {}
    play = video.get("play_addr")
    if not isinstance(play, dict):
        play = {}
    url_list = play.get("url_list")
    urls = [str(u) for u in url_list if u] if isinstance(url_list, list) else []
    direct = urls[0] if urls else ""
    if not direct:
        uri = str(play.get("uri") or "")
        # play_addr.uri 对图文作品是背景音乐 mp3，不能当视频下载
        if uri and not is_note:
            direct = f"https://aweme.snssdk.com/aweme/v1/play/?video_id={uri}&ratio=720p&line=0"
    if is_note:
        direct = ""
        if not images:
            raise ResolveError("douyin_no_video", "图文作品没有取到可下载的图片")
    elif not direct:
        raise ResolveError("douyin_no_video", "这个分享没有可播放的视频（可能是图文）")
    else:
        # playwm 是带水印版；同一 CDN 的 /play/ 是无水印版
        direct = direct.replace("/playwm/", "/play/")

    if is_note:
        # 图文没有视频时长，按每张 3 秒折算成展示时长（默认抽帧步长也是 3s）
        duration = float(len(images) * 3)
    else:
        dur_raw = video.get("duration")
        if dur_raw is None:
            dur_raw = item.get("duration") or 0
        try:
            duration = float(dur_raw or 0)
        except (TypeError, ValueError):
            duration = 0.0
        if duration > 1000:  # 毫秒 → 秒
            duration = duration / 1000.0

    desc = str(item.get("desc") or "").strip()
    aweme_id = str(item.get("aweme_id") or "")
    # 抖音标题就是整段文案，可能很长：截断，别把提示词/发送消息撑爆
    if len(desc) > 1000:
        desc = desc[:1000] + "…"
    title = desc or (f"抖音视频 {aweme_id}" if aweme_id else "抖音视频")
    if len(title) > 100:
        title = title[:100] + "…"
    author = item.get("author")
    if not isinstance(author, dict):
        author = {}
    stats = item.get("statistics") or {}
    try:
        view = int(stats.get("play_count") or 0) if isinstance(stats, dict) else 0
    except (TypeError, ValueError):
        view = 0
    return {
        "aweme_id": aweme_id,
        "title": title,
        "owner": str(author.get("nickname") or "").strip(),
        "duration": duration,
        "desc": desc,
        "view": view,
        "direct_url": direct,
        "images": images,
        "media_type": media_type,
    }


def parse_douyin_chapters(html: str) -> tuple[list[tuple[float, str]], str]:
    """从抖音精选页 HTML 里抽 chapterInfo（章节要点）。

    Args:
        html: `https://www.douyin.com/jingxuan?modal_id=...` 的 HTML。

    Returns:
        tuple[list[tuple[float, str]], str]: (章节行 [(秒, 文本)], 章节摘要)。
    """
    pos = (html or "").find('"chapterInfo"')
    if pos == -1:
        return [], ""
    start = html.find("{", pos)
    if start == -1:
        return [], ""
    depth = 0
    in_str = False
    escape = False
    end = -1
    for i in range(start, min(len(html), start + 30000)):
        c = html[i]
        if escape:
            escape = False
            continue
        if c == "\\":
            escape = True
            continue
        if c == '"':
            in_str = not in_str
            continue
        if in_str:
            continue
        if c == "{":
            depth += 1
        elif c == "}":
            depth -= 1
            if depth == 0:
                end = i + 1
                break
    if end == -1:
        return [], ""
    raw = html[start:end]
    cleaned = raw.replace('\\\\\\"', '"').replace('\\\\"', '"').replace('\\"', '"')
    try:
        cdata = json.loads(cleaned)
    except Exception:  # noqa: BLE001
        return [], ""
    if not isinstance(cdata, dict):
        return [], ""

    lines: list[tuple[float, str]] = []
    for ch in cdata.get("list") or []:
        if not isinstance(ch, dict):
            continue
        try:
            ts = float(ch.get("timestamp") or 0) / 1000.0
        except (TypeError, ValueError):
            ts = 0.0
        desc = str(ch.get("desc") or "").strip()
        detail = str(ch.get("detail") or "").strip()
        text = "：".join(part for part in (desc, detail) if part)
        if text:
            lines.append((max(0.0, ts), f"【章节要点】{text}"))
    return lines, str(cdata.get("chapterAbstract") or "").strip()


def _clean_html_tags(text: str) -> str:
    """去掉摘要里的 HTML 标签。

    Args:
        text: 原始文本。

    Returns:
        str: 清理后的文本。
    """
    return re.sub(r"<[^>]+>", "", text or "").strip()


def parse_douyin_ai_summary(payload: dict[str, Any]) -> tuple[str, list[tuple[float, str]]]:
    """解析抖音预生成官方 AI 总结接口。

    Args:
        payload: 接口返回的 JSON。

    Returns:
        tuple[str, list[tuple[float, str]]]: (总结正文, 高光片段 [(秒, 文本)])。
    """
    if not isinstance(payload, dict):
        return "", []
    code = payload.get("status_code")
    try:
        if int(code) != 0:
            return "", []
    except (TypeError, ValueError):
        return "", []

    summary = ""
    highlights: list[tuple[float, str]] = []
    for card in payload.get("business_data") or []:
        if not isinstance(card, dict):
            continue
        cid = card.get("card_id")
        cdata = card.get("data") or {}
        bytesync = cdata.get("bytesync_data") or []
        if cid == "ai_chat_message_lynx":
            tokens: list[str] = []
            for bs in bytesync:
                try:
                    bso = json.loads(bs) if isinstance(bs, str) else bs
                except Exception:  # noqa: BLE001
                    continue
                if not isinstance(bso, dict):
                    continue
                display = bso.get("display") or {}
                for span in display.get("generation_spans") or []:
                    if not isinstance(span, dict):
                        continue
                    content = (span.get("text") or {}).get("content")
                    if content:
                        tokens.append(str(content))
            text = _clean_html_tags("".join(tokens))
            if text:
                summary = text
        elif cid == "ask_ai_high_light_clip":
            for bs in bytesync:
                try:
                    bso = json.loads(bs) if isinstance(bs, str) else bs
                except Exception:  # noqa: BLE001
                    continue
                if not isinstance(bso, dict):
                    continue
                for entry in bso.get("data") or []:
                    if not isinstance(entry, dict):
                        continue
                    title = str(entry.get("title") or "").strip()
                    if not title:
                        continue
                    try:
                        sec = float(entry.get("startTime") or 0)
                    except (TypeError, ValueError):
                        sec = 0.0
                    if sec > 1000:
                        sec = sec / 1000.0
                    highlights.append((max(0.0, sec), f"【高光片段】{title}"))
    return summary, highlights


async def fetch_douyin_extras(
    info: VideoInfo,
    vid: str,
    cookie: str,
    timeout: float = DEFAULT_TIMEOUT,
) -> None:
    """有抖音 Cookie 时补官方 AI 总结/章节要点（失败静默，不影响观看）。

    Args:
        info: 视频信息，会被原地填充 subtitle/subtitle_lines。
        vid: 抖音视频 id。
        cookie: 抖音 Cookie 字符串。
        timeout: 超时秒数。
    """
    if not cookie or not vid:
        return
    headers = {
        "User-Agent": _UA,
        "Cookie": cookie,
        "Accept": "text/html,application/xhtml+xml,application/xml;q=0.9,*/*;q=0.8",
        "Accept-Language": "zh-CN,zh;q=0.9",
    }
    chapter_lines: list[tuple[float, str]] = []
    abstract = ""
    summary = ""
    highlights: list[tuple[float, str]] = []
    try:
        async with httpx.AsyncClient(
            timeout=httpx.Timeout(min(timeout, 10.0), connect=min(timeout, 8.0)),
            follow_redirects=True,
            headers=headers,
        ) as client:
            results = await asyncio.gather(
                client.get(
                    f"https://www.douyin.com/jingxuan?modal_id={vid}",
                    headers={"Referer": _DOUYIN_REFERER},
                ),
                client.get(
                    "https://so-landing.douyin.com/douyin/select/v1/ai/generation/get/",
                    params={"key": vid, "aid": 6383},
                    headers={"Referer": "https://so-landing.douyin.com/search_ai_mobile/pc"},
                ),
                return_exceptions=True,
            )
    except Exception:  # noqa: BLE001
        return

    resp0 = results[0]
    if not isinstance(resp0, BaseException) and resp0.status_code == 200:
        chapter_lines, abstract = parse_douyin_chapters(resp0.text)
    resp1 = results[1]
    if not isinstance(resp1, BaseException) and resp1.status_code == 200:
        try:
            summary, highlights = parse_douyin_ai_summary(resp1.json())
        except Exception:  # noqa: BLE001
            pass

    lines: list[tuple[float, str]] = []
    if abstract:
        lines.append((0.0, f"【章节摘要】{abstract}"))
    if summary:
        lines.append((0.0, f"【抖音官方AI总结】{summary}"))
    lines.extend(chapter_lines)
    lines.extend(highlights)
    if not lines:
        return
    lines.sort(key=lambda item: item[0])
    info.subtitle_lines = lines
    info.subtitle = "".join(text for _ts, text in lines)
    info.extra["subtitle_source"] = "ai_summary"


async def _douyin_get(
    url: str,
    headers: dict[str, str],
    timeout: float = DEFAULT_TIMEOUT,
    attempts: int = 2,
) -> tuple[str, str]:
    """请求抖音页面，带一次重试（偶发读取超时）。

    Args:
        url: 请求地址。
        headers: 请求头。
        timeout: 单次超时秒数。
        attempts: 最多尝试次数。

    Returns:
        tuple[str, str]: (HTML 文本, 最终 URL)。

    Raises:
        ResolveError: HTTP 错误码或全部尝试都网络失败。
    """
    last_exc: Exception | None = None
    for attempt in range(max(1, attempts)):
        try:
            async with httpx.AsyncClient(
                timeout=httpx.Timeout(timeout, connect=min(timeout, 8.0)),
                follow_redirects=True,
                headers=headers,
            ) as client:
                resp = await client.get(url)
            if resp.status_code >= 400:
                raise ResolveError("douyin_http", f"status={resp.status_code}")
            return resp.text or "", str(resp.url)
        except ResolveError:
            raise
        except Exception as exc:  # noqa: BLE001
            last_exc = exc
            if attempt + 1 < max(1, attempts):
                await asyncio.sleep(0.6)
    detail = f"{type(last_exc).__name__}: {last_exc}" if last_exc is not None else "network"
    raise ResolveError("douyin_network", detail) from last_exc


async def resolve_douyin(
    ref: VideoRef,
    douyin_cookie: str = "",
    *,
    want_summary: bool = True,
    timeout: float = DEFAULT_TIMEOUT,
) -> VideoInfo:
    """解析抖音分享链接（匿名可用，Cookie 可选增强）。

    Args:
        ref: kind 为 `douyin` 或 `douyin_short` 的引用。
        douyin_cookie: 可选抖音 Cookie，仅用于拿官方 AI 总结/章节要点。
        want_summary: 是否尝试取官方总结（关掉就不发额外请求）。
        timeout: 超时秒数。

    Returns:
        VideoInfo: 解析结果（platform="douyin"）。

    Raises:
        ResolveError: 页面打不开/拿不到视频信息。
    """
    cookie = re.sub(r"\s*\r?\n\s*", "", str(douyin_cookie or "")).strip()
    headers = {
        "User-Agent": _DOUYIN_UA,
        "Referer": _DOUYIN_REFERER,
        "Accept": "*/*",
    }
    if cookie:
        headers["Cookie"] = cookie

    vid = ref.ident if ref.kind == "douyin" else ""
    if ref.kind == "douyin_short":
        host = _host_from_raw(ref.raw, LD_DOUYIN_SHORT_HOSTS, "v.douyin.com")
        url = f"https://{host}/{ref.ident}/"
    elif ref.kind == "douyin":
        url = f"https://www.iesdouyin.com/share/video/{vid}/"
    else:
        raise ResolveError("not_douyin", f"kind={ref.kind}")

    html, final_url = await _douyin_get(url, headers, timeout=timeout)

    if not vid:
        m = re.search(r"/(?:video|note)/(\d+)", final_url or "")
        if m:
            vid = m.group(1)
    try:
        parsed = parse_douyin_share(html)
    except ResolveError:
        # 短链落地页不是分享页时，按重定向里的 vid 再打一次分享页
        if ref.kind == "douyin_short" and vid:
            last_err: ResolveError | None = None
            for share_url in (
                f"https://www.iesdouyin.com/share/video/{vid}/",
                f"https://www.iesdouyin.com/share/note/{vid}/",
            ):
                try:
                    html, _final = await _douyin_get(share_url, headers, timeout=timeout)
                    parsed = parse_douyin_share(html)
                    break
                except ResolveError as exc:
                    last_err = exc
                    continue
            else:
                raise last_err or ResolveError("douyin_no_data", "分享页解析失败")
        else:
            raise

    vid = str(parsed.get("aweme_id") or vid)
    images = [str(u) for u in (parsed.get("images") or []) if u]
    info = VideoInfo(
        title=str(parsed["title"]),
        owner=str(parsed["owner"]),
        duration=float(parsed["duration"]),
        desc=str(parsed["desc"]),
        view=int(parsed["view"]),
        direct_url=str(parsed["direct_url"]),
        platform="douyin",
        referer=_DOUYIN_REFERER,
        user_agent=_DOUYIN_UA,
        images=images,
        extra={
            "platform": "douyin",
            "aweme_id": vid,
            "media_type": str(parsed.get("media_type") or "video"),
            "referer": _DOUYIN_REFERER,
            "ua": _DOUYIN_UA,
        },
    )
    if cookie and vid and want_summary:
        await fetch_douyin_extras(info, vid, cookie, timeout=timeout)
    return info


async def resolve(
    ref: VideoRef,
    credential: Any = None,
    *,
    quality: int = 16,
    want_subtitle: bool = True,
    want_url: bool = True,
    timeout: float = DEFAULT_TIMEOUT,
    douyin_cookie: str = "",
) -> VideoInfo:
    """一步到位：展开短链 → 元信息 → 字幕 → 直链。

    Args:
        ref: 视频引用。
        credential: 可选凭据。
        quality: 清晰度代码。
        want_subtitle: 是否取字幕。
        want_url: 是否取直链（只要元信息时关掉，省一次请求）。
        timeout: 单次请求超时。
        douyin_cookie: 可选抖音 Cookie（只影响抖音，填了才取官方总结/章节）。

    Returns:
        VideoInfo: 解析结果。字幕/直链失败不会抛错，只是字段为空。

    Raises:
        ResolveError: 元信息都拿不到时抛出（视频不存在/被删/网络全断）。
    """
    if ref.kind in ("douyin", "douyin_short"):
        return await resolve_douyin(
            ref,
            douyin_cookie,
            want_summary=want_subtitle,
            timeout=timeout,
        )

    if ref.kind == "short":
        ref = await expand_short(ref, timeout=timeout)
    elif ref.kind == "bangumi":
        ref = await expand_bangumi(ref, timeout=timeout)

    info = await fetch_info(ref, credential, timeout=timeout)

    tasks = []
    if want_subtitle:
        tasks.append(fetch_subtitle(info, credential, timeout=timeout))
    if tasks:
        await asyncio.gather(*tasks, return_exceptions=True)

    if want_url:
        try:
            await fetch_direct_url(info, credential, quality=quality, timeout=timeout)
        except ResolveError:
            # 降级到 240P 再试一次
            try:
                await fetch_direct_url(info, credential, quality=6, timeout=timeout)
            except ResolveError:
                pass

    return info


def audio_url_of(info: VideoInfo) -> str:
    """从直链里推断音频流地址。

    ⚠️ 单文件 MP4 的音视频是混在一起的，没有独立音频 URL。
    需要单独音频时（ASR），必须改用 DASH 接口拿 `dash.audio[0].baseUrl`。
    这个函数只是给调用方一个明确的"没有"信号，不是真的能取到。

    Args:
        info: 视频信息。

    Returns:
        str: 恒为空串——音频要走 DASH，见 `fetch_dash_audio`。
    """
    return ""


async def fetch_dash_audio(
    info: VideoInfo,
    credential: Any = None,
    timeout: float = DEFAULT_TIMEOUT,
) -> str:
    """取 DASH 音频流直链（ASR 用）。

    ASR 只需要音频，10 分钟视频的音频约 10MB，比整段视频小两个数量级。

    Args:
        info: 视频信息。
        credential: 可选凭据。
        timeout: 超时秒数。

    Returns:
        str: 音频直链，拿不到返回空串。
    """
    # 抖音没有分离的音频流，MP4 里自带音轨，ffmpeg 可以直接 -vn 抽出音频
    if info.platform == "douyin":
        return info.direct_url

    params = {
        "bvid": info.bvid,
        "cid": info.cid,
        "qn": 16,
        "fnval": 16,        # ← DASH，音视频分离
        "fourk": 0,
        "platform": "html5",
    }
    headers = _headers(f"https://www.bilibili.com/video/{info.bvid}")
    cookie = _cookie_header(credential)
    if cookie:
        headers["Cookie"] = cookie

    try:
        async with httpx.AsyncClient(
            timeout=httpx.Timeout(timeout, connect=min(timeout, 8.0)),
            follow_redirects=True,
            headers=headers,
        ) as client:
            resp = await client.get(_PLAYURL, params=params)
            payload = resp.json()
    except Exception:  # noqa: BLE001
        return ""

    if int(payload.get("code", -1)) != 0:
        return ""

    dash = (payload.get("data") or {}).get("dash") or {}
    audios = dash.get("audio") or []
    if not audios:
        return ""
    # 挑码率最高的那条
    best = max(audios, key=lambda a: int(a.get("bandwidth") or 0))
    url = str(best.get("baseUrl") or best.get("base_url") or "")
    return url
