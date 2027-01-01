# -*- coding: utf-8 -*-
"""链接识别：从聊天文本里认出 B 站视频，归一成 (kind, id)。

## 为什么单独一个模块

正则写错会**误吞消息**（arcade 坑 11：宿主对所有入站消息都查命令链，
用正则匹配"游戏"会把"我今天玩了一天游戏"吞掉）。这里只做纯函数式识别，
不改消息、不拦消息，错了最多是"没认出链接"，不会影响聊天。

## 三种输入形态

1. `BV1xx411c7mD` —— 裸 BV 号
2. `av170001` —— 裸 av 号
3. `https://b23.tv/xxxx` / `https://www.bilibili.com/video/BV...` —— 完整链接

短链（b23.tv）需要一次 HEAD/GET 跟随重定向才能拿到真实 BV 号，
这一步是网络请求，放在 resolve.py 里做，本模块只负责"认出来 + 拆开"。
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Iterable

#: 裸 BV 号：BV + 10 位字母数字（B站现行规则）
_BV_RE = re.compile(r"\bBV([0-9A-Za-z]{10})\b")

#: 裸 av 号：至少 6 位数字，避免把 "av1" 这种噪声认成视频
_AV_RE = re.compile(r"\bav(\d{6,})\b", re.IGNORECASE)

#: B站短链域名。
#:
#: ⚠️ 2026-12-03 现场：主人发的是 `bili2233.cn/zHhjVxC`，
#: 而这里只认 `b23.tv` —— 链接根本没被认出来，视频完全没看。
#:
#: `bili2233.cn` 是 B站另一个官方短链域名（防屏蔽用），
#: 实测和 b23.tv 指向同一个视频（都 302 到 BV1LS12zsEqf）。
#: 同类还有 `bili22.cn` / `bili33.cn` / `bili23.cn`，一并收进来。
_SHORT_HOSTS = (
    "b23.tv",
    "bili2233.cn",
    "bili22.cn",
    "bili23.cn",
    "bili33.cn",
)
#: 短链。⚠️ 协议可省——QQ 里经常贴成 `b23.tv/xxxx`（没有 https://）。
_SHORT_RE = re.compile(
    r"(?<![0-9A-Za-z.\-])(?:https?://)?(?:"
    + "|".join(h.replace(".", r"\.") for h in _SHORT_HOSTS)
    + r")/([0-9A-Za-z]+)",
    re.IGNORECASE,
)

#: 番剧 / 影视链接：/bangumi/play/ep123456 或 ss12345。
#:
#: ⚠️ 2026-12-03 加：原来完全不认番剧，用户发番剧链接等于没发。
#: 这两种要用 pgc 接口解析成 bvid（见 resolve.fetch_bangumi）。
_BANGUMI_RE = re.compile(
    r"https?://(?:www\.|m\.)?bilibili\.com/bangumi/play/(ep|ss)(\d+)",
    re.IGNORECASE,
)

#: 完整视频链接（含分 P 参数）
_URL_RE = re.compile(
    r"https?://(?:www\.|m\.)?bilibili\.com/video/(BV[0-9A-Za-z]{10}|av\d+)",
    re.IGNORECASE,
)

#: 抖音短链域名（v.douyin.com / jx.douyin.com）。
#:
#: 2026-12-17 实测：分享文本 `https://v.douyin.com/demo123/` 302 到
#: `https://www.iesdouyin.com/share/video/{vid}/`，不需要登录就能解析。
_DOUYIN_SHORT_HOSTS = ("v.douyin.com", "jx.douyin.com")

#: 抖音短链。协议同样可省（分享文本里常带 https://，转贴时可能丢掉）。
_DOUYIN_SHORT_RE = re.compile(
    r"(?<![0-9A-Za-z.\-])(?:https?://)?(?:"
    + "|".join(h.replace(".", r"\.") for h in _DOUYIN_SHORT_HOSTS)
    + r")/([0-9A-Za-z_\-]+)",
    re.IGNORECASE,
)

#: 抖音视频页链接：www.douyin.com/video/{id}、m.douyin.com/share/video/{id}、
#: www.iesdouyin.com/share/video/{id}。
_DOUYIN_URL_RE = re.compile(
    r"(?<![0-9A-Za-z.\-])(?:https?://)?(?:(?:www\.|m\.)?(?:ies)?douyin\.com/(?:share/)?video/)(\d+)",
    re.IGNORECASE,
)

#: 分 P 参数 ?p=2
_PAGE_RE = re.compile(r"[?&]p=(\d+)")

#: content-understanding 注入的标记，用于判断"已被别的插件标注过"
ANNOTATED_MARKERS: tuple[str, ...] = ("[B站视频信息", "[B站官方AI总结", "[视频简介")


@dataclass(frozen=True)
class VideoRef:
    """一个被认出来的视频引用。

    Attributes:
        kind: `bvid` / `aid` / `short` / `bangumi` / `douyin` / `douyin_short`。
        ident: BV 号（带 BV 前缀）、av 号数字、短链 slug、或抖音视频 id。
        page: 分 P 序号，1 表示第一 P。
        raw: 原始匹配到的文本，便于日志排查。
    """

    kind: str
    ident: str
    page: int = 1
    raw: str = ""

    @property
    def key(self) -> str:
        """稳定的缓存键。

        Returns:
            str: 形如 `bv:BV1xx411c7mD:p1`。
        """
        return f"{self.kind}:{self.ident}:p{self.page}"


def _page_of(text: str) -> int:
    """从链接里抠分 P 序号。

    Args:
        text: 原始链接文本。

    Returns:
        int: 分 P 序号，认不出就是 1。
    """
    m = _PAGE_RE.search(text)
    if not m:
        return 1
    try:
        page = int(m.group(1))
    except (TypeError, ValueError):
        return 1
    return page if page >= 1 else 1


def _ref_from_url(match: "re.Match[str]", text: str) -> VideoRef:
    """把完整链接的匹配结果转成 VideoRef。

    Args:
        match: _URL_RE 的匹配对象。
        text: 完整文本，用来在附近找 ?p= 参数。

    Returns:
        VideoRef: 归一后的引用。
    """
    ident = match.group(1)
    # 2027-01-01（v0.8.5）：只解析紧跟在当前链接后面的 query，别把后文别的链接/普通文字里的 ?p= 算到前一个视频头上。
    tail = text[match.end():]
    query = ""
    if tail[:1] in ("?", "&"):
        qm = re.match(r"[?&][A-Za-z0-9\-._~:/?#\[\]@!$&'()*+,;=%]*", tail)
        query = qm.group(0) if qm else ""
    page = _page_of(query)
    if ident.upper().startswith("BV"):
        # 链接大小写不敏感，但 B 站 bvid 规范是大写 BV 前缀；统一后再当缓存键/请求参数。
        ident = "BV" + ident[2:]
        return VideoRef("bvid", ident, page, match.group(0))
    return VideoRef("aid", ident[2:], page, match.group(0))


def find_video(text: str) -> VideoRef | None:
    """从一段文本里找出第一个视频引用。

    优先级：完整链接 > 短链 > 裸 BV > 裸 av。
    完整链接排最前是因为它同时带分 P 信息，信息量最大。

    Args:
        text: 聊天消息的纯文本。

    Returns:
        VideoRef | None: 认出来就返回，认不出返回 None。
    """
    if not text:
        return None

    m = _URL_RE.search(text)
    if m:
        return _ref_from_url(m, text)

    # 番剧链接排第二：它也是完整 URL，但路径是 /bangumi/play/ 不是 /video/。
    m = _BANGUMI_RE.search(text)
    if m:
        kind, num = m.group(1).lower(), m.group(2)
        return VideoRef("bangumi", f"{kind}{num}", 1, m.group(0))

    # 抖音视频页链接排在抖音短链前：完整链接直接带视频 id，省一次重定向。
    m = _DOUYIN_URL_RE.search(text)
    if m:
        return VideoRef("douyin", m.group(1), 1, m.group(0))

    m = _DOUYIN_SHORT_RE.search(text)
    if m:
        return VideoRef("douyin_short", m.group(1), 1, m.group(0))

    m = _SHORT_RE.search(text)
    if m:
        return VideoRef("short", m.group(1), 1, m.group(0))

    m = _BV_RE.search(text)
    if m:
        return VideoRef("bvid", "BV" + m.group(1), 1, m.group(0))

    m = _AV_RE.search(text)
    if m:
        return VideoRef("aid", m.group(1), 1, m.group(0))

    return None


def find_all_videos(text: str) -> list[VideoRef]:
    """找出一段文本里的全部视频引用（去重，按出现位置排序）。

    Args:
        text: 聊天消息的纯文本。

    Returns:
        list[VideoRef]: 去重后的引用列表。
    """
    if not text:
        return []
    found: list[tuple[int, int, VideoRef]] = []
    for m in _URL_RE.finditer(text):
        found.append((m.start(), m.end(), _ref_from_url(m, text)))
    for m in _BANGUMI_RE.finditer(text):
        kind, num = m.group(1).lower(), m.group(2)
        found.append((m.start(), m.end(), VideoRef("bangumi", f"{kind}{num}", 1, m.group(0))))
    for m in _DOUYIN_URL_RE.finditer(text):
        found.append((m.start(), m.end(), VideoRef("douyin", m.group(1), 1, m.group(0))))
    for m in _DOUYIN_SHORT_RE.finditer(text):
        found.append((m.start(), m.end(), VideoRef("douyin_short", m.group(1), 1, m.group(0))))
    for m in _SHORT_RE.finditer(text):
        found.append((m.start(), m.end(), VideoRef("short", m.group(1), 1, m.group(0))))

    # 裸 BV/av 号如果落在完整链接里（`/video/BV...?p=3`），不能再单独算一条，
    # 否则同一个视频会被拆成 p3 和 p1 两条重复引用。
    url_spans = [(s, e) for s, e, _ in found]
    for m in _BV_RE.finditer(text):
        if any(s <= m.start() < e for s, e in url_spans):
            continue
        found.append((m.start(), m.end(), VideoRef("bvid", "BV" + m.group(1), 1, m.group(0))))
    for m in _AV_RE.finditer(text):
        if any(s <= m.start() < e for s, e in url_spans):
            continue
        found.append((m.start(), m.end(), VideoRef("aid", m.group(1), 1, m.group(0))))

    found.sort(key=lambda item: item[0])
    seen: set[str] = set()
    out: list[VideoRef] = []
    for _, _end, ref in found:
        if ref.key in seen:
            continue
        seen.add(ref.key)
        out.append(ref)
    return out


def is_annotated(text: str) -> bool:
    """判断这条消息是否已被别的插件注入过视频信息。

    content-understanding 会把总结追加到 processed_plain_text 末尾。
    我们据此决定"要不要重复报标题"——不据此决定"要不要抽帧"。

    Args:
        text: 聊天消息的纯文本。

    Returns:
        bool: 已标注返回 True。
    """
    return any(marker in text for marker in ANNOTATED_MARKERS)


def strip_links(text: str) -> str:
    """去掉文本里的所有视频链接，只留下人说的话。

    用于判断"她是不是被 @ 了"——@ 和链接混在一起时，
    纯文本匹配会被链接干扰。

    Args:
        text: 聊天消息的纯文本。

    Returns:
        str: 去掉链接后的文本。
    """
    if not text:
        return ""
    out = text
    for regex in (_URL_RE, _BANGUMI_RE, _DOUYIN_URL_RE, _DOUYIN_SHORT_RE, _SHORT_RE):
        out = regex.sub(" ", out)
    return out.strip()


def iter_candidates(texts: Iterable[str]) -> list[VideoRef]:
    """从多条文本里收集视频引用（去重，保序）。

    Args:
        texts: 若干段文本。

    Returns:
        list[VideoRef]: 去重后的引用列表。
    """
    seen: set[str] = set()
    out: list[VideoRef] = []
    for text in texts:
        for ref in find_all_videos(text):
            if ref.key in seen:
                continue
            seen.add(ref.key)
            out.append(ref)
    return out
