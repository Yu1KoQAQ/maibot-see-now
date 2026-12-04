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
import re
from dataclasses import dataclass, field
from typing import Any

import httpx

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
    host = "b23.tv"
    m_host = re.search(r"https?://([0-9A-Za-z.-]+)/", ref.raw or "")
    if m_host:
        candidate = m_host.group(1).lower()
        if candidate in LD_SHORT_HOSTS:
            host = candidate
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
    m = re.search(r"(BV[0-9A-Za-z]{10})", final)
    if not m:
        raise ResolveError("short_no_bvid", final[:120])
    return VideoRef("bvid", m.group(1), ref.page, ref.raw)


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

    m = re.search(r'"bvid":"(BV[0-9A-Za-z]{10})"', html)
    if not m:
        raise ResolveError("bangumi_no_bvid", f"{ident} 页面里没找到 bvid")
    bvid = m.group(1)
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
    if ref.page > 1 and chosen[1] > 0:
        # 分 P 的时长和总时长不一样，以分 P 为准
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
        return []

    params = {
        "type": 1,
        "oid": info.aid,
        "sort": 2,      # 2 = 按热度
        "ps": min(30, max(limit * 2, 20)),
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
    except Exception:  # noqa: BLE001
        return []

    if int(payload.get("code", -1)) != 0:
        return []

    replies = ((payload.get("data") or {}).get("replies") or [])
    out: list[tuple[float, str]] = []
    for item in replies:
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


async def resolve(
    ref: VideoRef,
    credential: Any = None,
    *,
    quality: int = 16,
    want_subtitle: bool = True,
    want_url: bool = True,
    timeout: float = DEFAULT_TIMEOUT,
) -> VideoInfo:
    """一步到位：展开短链 → 元信息 → 字幕 → 直链。

    Args:
        ref: 视频引用。
        credential: 可选凭据。
        quality: 清晰度代码。
        want_subtitle: 是否取字幕。
        want_url: 是否取直链（只要元信息时关掉，省一次请求）。
        timeout: 单次请求超时。

    Returns:
        VideoInfo: 解析结果。字幕/直链失败不会抛错，只是字段为空。

    Raises:
        ResolveError: 元信息都拿不到时抛出（视频不存在/被删/网络全断）。
    """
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
