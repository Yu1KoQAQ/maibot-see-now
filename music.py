# -*- coding: utf-8 -*-
"""网易云音乐：链接识别 → 歌曲信息 / 歌词 / 热门评论 → 听后评价提示词。

设计取舍（2026-12-31）：
- 只认网易云「单曲」链接（含 163cn.tv 短链与分享卡片里的
  `[网易云音乐] 歌名 - 歌手 链接: https://y.music.163.com/m/song?id=...` 文本）。
- 有歌词：她「听完」靠的是歌曲元信息、去时间轴的歌词、评论区热评；评价必须落在这些原文上。
- 纯音乐 / 无歌词（2026-12-31 融合版）：额外用公开外链音轨做本地声学分析（acoustics.py）
  + 生成对数频谱图交给 vlm 看，评价依据是「真的来自音轨」的响度/节拍/调性/频段特征，
  不再只靠歌名和评论区脑补。音轨拿不到时自动退回纯文字版，不影响主流程。
- 全部用匿名公开接口（与桌面版网页同一套），不需要 MUSIC_U / Cookie。
  歌词失败与「平台明确无歌词」分开记录（lyrics_state=failed / nolyric），不再把网络失败当纯音乐。
- 只做纯函数 + 一个 httpx 抓取入口，方便单测注入假 transport。
"""
from __future__ import annotations

import html
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Iterable
from urllib.parse import parse_qs, urljoin, urlsplit

import httpx

USER_AGENT = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36"
)
_HEADERS = {
    "User-Agent": USER_AGENT,
    "Referer": "https://music.163.com/",
    "Accept": "application/json, text/plain, */*",
    "Accept-Language": "zh-CN,zh;q=0.9",
}
_PAGE_HOSTS = frozenset({"music.163.com", "y.music.163.com"})
_SHORT_HOSTS = frozenset({"163cn.tv"})
_ALLOWED_HOSTS = _PAGE_HOSTS | _SHORT_HOSTS
_DEFAULT_TIMEOUT = 20.0


class MusicError(Exception):
    """网易云歌曲解析/抓取失败（对外翻译成一句人话，不抛给聊天钩子）。"""


# ---------------------------------------------------------------------------
# 链接识别
# ---------------------------------------------------------------------------

#: 完整/无协议单曲页：music.163.com/song?id=…、/m/song?id=…、/#/song?id=…、
#: y.music.163.com/m/song?id=…（分享卡片与分享文案里都是这一种）
_SONG_LINK_RE = re.compile(
    # 2027-01-01（v0.8.5）：只吃 ASCII URL 字符。旧排除式会把紧跟的中文「好听」、全角括号/引号一起吞进 id，整条链接识别失败。
    r"(?<![0-9A-Za-z.\-])(?:https?://)?(?:y\.)?music\.163\.com/[A-Za-z0-9\-._~:/?#@!$&()*+,;=%]+",
    re.IGNORECASE,
)
#: 短链：163cn.tv/xxxx（协议可省）
_SHORT_LINK_RE = re.compile(
    r"(?<![0-9A-Za-z.\-])(?:https?://)?163cn\.tv/([A-Za-z0-9]+)",
    re.IGNORECASE,
)
_TRAILING_PUNCT = ".,;:!?)]}）】》」』\"'"


@dataclass(frozen=True)
class MusicRef:
    """一首网易云歌曲的引用。

    Attributes:
        kind: ``song``（已知歌曲 id）或 ``short``（163cn.tv 短链 slug）。
        ident: 歌曲 id 或短链 slug。
        raw: 原始匹配文本，便于日志排查。
    """

    kind: str
    ident: str
    raw: str = ""

    @property
    def key(self) -> str:
        """稳定缓存键，和视频的 ``bv:…`` 区分开。"""
        return f"music:163:{self.kind}:{self.ident}"

    @property
    def page_url(self) -> str:
        """原站单曲页（短链返回 None，需要先解析）。"""
        if self.kind == "song":
            return f"https://music.163.com/song?id={self.ident}"
        return ""


def parse_song_url(url: str) -> str | None:
    """从网易云单曲页 URL 里取歌曲 id。

    支持 ``/song?id=``、``/m/song?id=``、``/#/song?id=``、``y.music.163.com/m/song``。
    """
    if not url:
        return None
    text = str(url).strip()
    if not re.match(r"^[a-z][a-z0-9+.\-]*://", text, re.IGNORECASE):
        text = "https://" + text
    try:
        parts = urlsplit(text)
    except ValueError:
        return None
    host = (parts.hostname or "").lower()
    if host not in _PAGE_HOSTS:
        return None
    # 哈希路由：https://music.163.com/#/song?id=123
    frag = parts.fragment or ""
    route = urlsplit(frag) if frag.startswith(("/song", "/m/song")) else parts
    path = route.path.rstrip("/")
    if path not in ("/song", "/m/song"):
        return None
    try:
        qs = parse_qs(route.query)
    except ValueError:
        return None
    song_id = (qs.get("id") or [""])[0].strip()
    if re.fullmatch(r"[0-9]{1,20}", song_id):
        return song_id
    return None


def find_music(text: str) -> MusicRef | None:
    """从聊天文本里找出第一个网易云单曲引用（完整链接优先于短链）。"""
    if not text:
        return None
    for match in _SONG_LINK_RE.finditer(str(text)):
        raw = match.group(0).rstrip(_TRAILING_PUNCT)
        song_id = parse_song_url(raw)
        if song_id:
            return MusicRef("song", song_id, raw)
    m = _SHORT_LINK_RE.search(str(text))
    if m:
        return MusicRef("short", m.group(1), m.group(0))
    return None


def strip_music_links(text: str) -> str:
    """去掉文本里的网易云链接，只留下人说的话。"""
    if not text:
        return ""
    out = _SONG_LINK_RE.sub(" ", str(text))
    out = _SHORT_LINK_RE.sub(" ", out)
    return out.strip()


# ---------------------------------------------------------------------------
# 数据模型
# ---------------------------------------------------------------------------


@dataclass
class Comment:
    """一条网易云评论。"""

    nickname: str
    content: str
    liked: int = 0


@dataclass
class MusicInfo:
    """一首歌的「可读到的全部信息」。"""

    song_id: str
    name: str
    artists: list[str] = field(default_factory=list)
    album: str = ""
    duration_ms: int = 0
    alias: list[str] = field(default_factory=list)
    pic_url: str = ""
    ai_mark: str = ""
    lyrics: str = ""
    lyrics_truncated: bool = False
    translation: str = ""
    comments: list[Comment] = field(default_factory=list)
    total_comments: int = 0
    source_url: str = ""
    # 2026-12-31：ok=拿到正常歌词 / nolyric=平台明确无歌词（纯音乐/纯伴奏）/ failed=歌词接口失败
    lyrics_state: str = "ok"
    # 2026-12-31 修：网易云歌词接口的 pureMusic / nolyric 标志（平台明确说这首歌没有歌词）。
    # 有些伴奏的 lrc 里塞的是版权声明 / 「BPM：174」这类元信息，长得像歌词，不能靠字数猜。
    platform_nolyric: bool = False
    # 2026-12-31 融合：本地声学分析报告（给模型看的文字依据）与是否附了频谱图
    acoustic_text: str = ""
    spectrogram: bool = False

    @property
    def artist_text(self) -> str:
        return " / ".join(self.artists) if self.artists else "未知歌手"

    @property
    def duration_text(self) -> str:
        if self.duration_ms <= 0:
            return ""
        sec = int(round(self.duration_ms / 1000.0))
        return f"{sec // 60}:{sec % 60:02d}"

    @property
    def instrumental(self) -> bool:
        """平台明确无歌词 / 纯音乐（歌词接口失败不算纯音乐）。"""
        if self.platform_nolyric:
            return True
        if self.lyrics_state == "failed":
            return False
        if not self.lyrics.strip():
            return True
        return len(self.lyrics.strip()) <= 24 and "纯音乐" in self.lyrics


# ---------------------------------------------------------------------------
# LRC 解析 / 评论挑选
# ---------------------------------------------------------------------------

_TIME_TAG_RE = re.compile(r"\[\d{1,3}:\d{1,2}(?:[.:]\d{1,3})?\]")
_META_LINE_RE = re.compile(r"^\[(?:ti|ar|al|by|offset|re|ve|kana|length|hash|total|sign|qq):.*\]$", re.IGNORECASE)


def parse_lrc(raw: str) -> str:
    """把 LRC 歌词转成纯文本（去时间轴、去元信息行、去空行、还原 HTML 实体）。"""
    if not raw:
        return ""
    out: list[str] = []
    for line in str(raw).replace("\r\n", "\n").replace("\r", "\n").split("\n"):
        # v0.8.5：BOM 不属于 strip() 的空白；不去掉会让首行 [ti:…] 元信息被当成歌词。
        s = line.strip().lstrip("\ufeff").strip()
        if not s:
            continue
        if _META_LINE_RE.match(s):
            continue
        s = _TIME_TAG_RE.sub("", s).strip()
        if not s or _META_LINE_RE.match(s):
            continue
        s = html.unescape(s).strip()
        if not s:
            continue
        if out and out[-1] == s:
            continue
        out.append(s)
    return "\n".join(out)


def clip_text(text: str, max_chars: int) -> tuple[str, bool]:
    """截断到 max_chars（保留完整字符，尾部加省略号）。"""
    text = str(text or "")
    limit = max(1, int(max_chars or 0))
    if len(text) <= limit:
        return text, False
    return text[:limit].rstrip() + "…", True


def pick_comments(payload: dict[str, Any], limit: int = 12) -> tuple[list[Comment], int]:
    """从评论接口响应里挑热评：合并 hotComments/comments，按点赞降序去重取前 N。"""
    limit = max(0, min(30, int(limit or 0)))
    raw_items: list[dict[str, Any]] = []
    for key in ("hotComments", "comments"):
        seq = payload.get(key) if isinstance(payload, dict) else None
        if isinstance(seq, list):
            raw_items.extend(x for x in seq if isinstance(x, dict))
    seen: set[str] = set()
    picked: list[Comment] = []
    for item in raw_items:
        content = str(item.get("content") or "").replace("\r", " ").replace("\n", " ").strip()
        content = re.sub(r"\s+", " ", content)
        if len(content) < 2:
            continue
        user = item.get("user") if isinstance(item.get("user"), dict) else {}
        nick = str(user.get("nickname") or "网易云用户").strip()[:24]
        cid = str(item.get("commentId") or "")
        dedupe_key = cid or (nick + "|" + content[:60])
        if dedupe_key in seen:
            continue
        seen.add(dedupe_key)
        try:
            liked = int(item.get("likedCount") or 0)
        except (TypeError, ValueError):
            liked = 0
        picked.append(Comment(nickname=nick, content=content[:180], liked=liked))
    picked.sort(key=lambda c: c.liked, reverse=True)
    total = payload.get("total") if isinstance(payload, dict) else 0
    try:
        total_i = int(total or 0)
    except (TypeError, ValueError):
        total_i = 0
    return picked[:limit], max(total_i, len(picked))


# ---------------------------------------------------------------------------
# 网络抓取
# ---------------------------------------------------------------------------

_REDIRECT_CODES = {301, 302, 303, 307, 308}
_META_REFRESH_RE = re.compile(
    r"<meta[^>]+http-equiv=[\"']?refresh[\"']?[^>]*content=[\"'][^\"']*url=([^\"'>\s]+)",
    re.IGNORECASE,
)
_JS_REDIRECT_RE = re.compile(
    r"(?:window\.)?location(?:\.href)?\s*=\s*[\"']([^\"']+)[\"']",
    re.IGNORECASE,
)
_MAX_SHORT_HOPS = 5


def _redirect_target(url: str, status: int, headers: Any, body: str) -> str:
    """从重定向响应里取下一跳（Location / meta refresh / JS 跳转）。"""
    if status in _REDIRECT_CODES:
        target = ""
        try:
            target = str(headers.get("location") or headers.get("Location") or "")
        except Exception:  # noqa: BLE001
            target = ""
        return target.strip()
    if status == 200 and body:
        m = _META_REFRESH_RE.search(body) or _JS_REDIRECT_RE.search(body)
        if m:
            return html.unescape(m.group(1).strip())
    return ""


async def resolve_short(ref: MusicRef, *, timeout: float = 15.0, transport: Any = None) -> MusicRef:
    """解析 163cn.tv 短链成 ``song`` 引用；只跟随白名单主机。"""
    if ref.kind != "short":
        return ref
    current = f"https://163cn.tv/{ref.ident}"
    visited: set[str] = set()
    client_kwargs: dict[str, Any] = {"headers": _HEADERS, "timeout": timeout, "follow_redirects": False}
    if transport is not None:
        client_kwargs["transport"] = transport
    async with httpx.AsyncClient(**client_kwargs) as client:
        for _ in range(_MAX_SHORT_HOPS):
            if current in visited:
                break
            visited.add(current)
            song_id = parse_song_url(current)
            if song_id:
                return MusicRef("song", song_id, ref.raw)
            try:
                parts = urlsplit(current)
                if (parts.hostname or "").lower() not in _ALLOWED_HOSTS:
                    raise MusicError("网易云短链跳到了不受支持的站点")
                resp = await client.get(current)
            except MusicError:
                raise
            except httpx.HTTPError as exc:
                raise MusicError(f"网易云短链请求失败：{exc}") from exc
            target = _redirect_target(current, resp.status_code, resp.headers, resp.text[:4000])
            if not target:
                break
            try:
                current = urljoin(current, target)
            except ValueError:
                break
    raise MusicError("网易云短链没解析出歌曲 id")


async def _get_json(client: httpx.AsyncClient, url: str, params: dict[str, Any]) -> dict[str, Any]:
    # 2027-01-01（v0.8.5）：连接失败/超时等网络异常统一包成 MusicError，
    # 让调用方走「这首歌我打不开」的既定降级，而不是掉进「未预期错误」带 traceback。
    try:
        resp = await client.get(url, params=params)
    except httpx.HTTPError as exc:
        raise MusicError(f"网易云接口请求失败：{exc}") from exc
    if resp.status_code != 200:
        raise MusicError(f"网易云接口 HTTP {resp.status_code}")
    try:
        data = resp.json()
    except ValueError as exc:
        raise MusicError("网易云接口返回不是 JSON") from exc
    if not isinstance(data, dict):
        raise MusicError("网易云接口返回格式异常")
    return data


async def fetch_song(
    song_id: str,
    *,
    comment_limit: int = 12,
    timeout: float = _DEFAULT_TIMEOUT,
    transport: Any = None,
    logger: Any = None,
) -> MusicInfo:
    """抓歌曲信息 + 歌词（含翻译）+ 热评。详情失败抛 MusicError，歌词/评论失败降级。"""
    if not re.fullmatch(r"[0-9]{1,20}", str(song_id or "")):
        raise MusicError("网易云歌曲 id 不合法")
    client_kwargs: dict[str, Any] = {"headers": _HEADERS, "timeout": timeout, "follow_redirects": True}
    if transport is not None:
        client_kwargs["transport"] = transport
    async with httpx.AsyncClient(**client_kwargs) as client:
        detail = await _get_json(
            client, "https://music.163.com/api/song/detail/", {"ids": f"[{song_id}]"}
        )
        songs = detail.get("songs")
        if not isinstance(songs, list) or not songs or not isinstance(songs[0], dict):
            raise MusicError("这首歌在网易云上没找到")
        s = songs[0]
        artists = []
        for a in s.get("artists") or []:
            if isinstance(a, dict) and str(a.get("name") or "").strip():
                artists.append(str(a["name"]).strip())
        album = s.get("album") if isinstance(s.get("album"), dict) else {}
        alias = [str(x).strip() for x in (s.get("alias") or []) if str(x).strip()]
        try:
            duration_ms = int(s.get("duration") or 0)
        except (TypeError, ValueError):
            duration_ms = 0
        info = MusicInfo(
            song_id=str(song_id),
            name=str(s.get("name") or "").strip() or f"网易云歌曲 {song_id}",
            artists=artists,
            album=str(album.get("name") or "").strip(),
            duration_ms=duration_ms,
            alias=alias,
            pic_url=str(album.get("picUrl") or "").strip(),
            source_url=f"https://music.163.com/song?id={song_id}",
        )

        # 歌词 + 翻译（失败降级：当作没有歌词，不挡主流程）
        try:
            lyr = await _get_json(
                client,
                "https://music.163.com/api/song/lyric",
                {"id": song_id, "lv": 1, "kv": 1, "tv": -1},
            )
            main_raw = str(((lyr.get("lrc") or {}) if isinstance(lyr.get("lrc"), dict) else {}).get("lyric") or "")
            trans_raw = str(((lyr.get("tlyric") or {}) if isinstance(lyr.get("tlyric"), dict) else {}).get("lyric") or "")
            info.ai_mark = str(lyr.get("aiMark") or "").strip()
            # 2026-12-31 修：平台标志优先。纯音乐/伴奏的 lrc 里常是版权声明或 BPM/KEY 说明，
            # 以前被 parse_lrc 当歌词（100+ 字），被误判为有歌词，音轨分析整条跳过。
            if bool(lyr.get("pureMusic")) or bool(lyr.get("nolyric")):
                info.platform_nolyric = True
                info.lyrics = ""
                info.lyrics_truncated = False
                info.translation = ""
            else:
                info.lyrics = parse_lrc(main_raw)
                trans = parse_lrc(trans_raw)
                if trans and trans != info.lyrics:
                    info.translation = trans
        except Exception as exc:  # noqa: BLE001
            info.lyrics_state = "failed"
            if logger is not None:
                logger.warning("听歌：拿歌词失败（不当作纯音乐，提示词会说明没拿到）%s: %s", song_id, exc)
        if info.lyrics_state != "failed":
            info.lyrics_state = "nolyric" if info.instrumental else "ok"

        # 热评（失败降级：评论空）
        if int(comment_limit or 0) > 0:
            try:
                com = await _get_json(
                    client,
                    f"https://music.163.com/api/v1/resource/comments/R_SO_4_{song_id}",
                    {"limit": max(20, min(30, int(comment_limit) * 2)), "offset": 0},
                )
                info.comments, info.total_comments = pick_comments(com, int(comment_limit))
            except Exception as exc:  # noqa: BLE001
                if logger is not None:
                    logger.warning("听歌：拿评论失败（本轮不带评论）%s: %s", song_id, exc)
        return info


async def resolve_music(
    ref: MusicRef,
    *,
    comment_limit: int = 12,
    timeout: float = _DEFAULT_TIMEOUT,
    transport: Any = None,
    logger: Any = None,
) -> MusicInfo:
    """短链/单曲引用 → 完整 MusicInfo。"""
    real = await resolve_short(ref, timeout=min(timeout, 15.0), transport=transport) if ref.kind == "short" else ref
    if real.kind != "song":
        raise MusicError("不是网易云单曲链接")
    return await fetch_song(
        real.ident, comment_limit=comment_limit, timeout=timeout, transport=transport, logger=logger
    )


# ---------------------------------------------------------------------------
# 音轨下载（2026-12-31 融合版：纯音乐/无歌词时给本地声学分析用）
# ---------------------------------------------------------------------------

AUDIO_OUTER_URL = "https://music.163.com/song/media/outer/url?id={song_id}.mp3"
AUDIO_MAX_BYTES = 30 * 1024 * 1024
AUDIO_TIMEOUT = 45.0


async def download_audio(
    song_id: str,
    dest_path: str,
    *,
    timeout: float = AUDIO_TIMEOUT,
    max_bytes: int = AUDIO_MAX_BYTES,
    transport: Any = None,
    logger: Any = None,
) -> str:
    """匿名下载网易云公开外链音轨到本地文件。失败抛 MusicError（调用方降级回纯文字）。"""
    if not re.fullmatch(r"[0-9]{1,20}", str(song_id or "")):
        raise MusicError("网易云歌曲 id 不合法")
    dest = Path(dest_path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    headers = dict(_HEADERS)
    headers["Accept"] = "*/*"
    client_kwargs: dict[str, Any] = {"headers": headers, "timeout": timeout, "follow_redirects": True}
    if transport is not None:
        client_kwargs["transport"] = transport
    total = 0
    head = b""
    try:
        async with httpx.AsyncClient(**client_kwargs) as client:
            async with client.stream("GET", AUDIO_OUTER_URL.format(song_id=song_id)) as resp:
                if resp.status_code != 200:
                    raise MusicError(f"音轨外链 HTTP {resp.status_code}")
                ctype = str(resp.headers.get("content-type") or "").lower()
                if "text/html" in ctype or "application/json" in ctype:
                    raise MusicError("拿到的不是音轨（可能是 VIP/版权受限）")
                try:
                    total_expected = int(resp.headers.get("content-length") or 0)
                except (TypeError, ValueError):
                    total_expected = 0
                if total_expected and total_expected > max_bytes:
                    raise MusicError("音轨文件太大")
                with open(dest, "wb") as fh:
                    async for chunk in resp.aiter_bytes(65536):
                        if not chunk:
                            continue
                        total += len(chunk)
                        if total > max_bytes:
                            raise MusicError("音轨文件太大")
                        if len(head) < 16:
                            head += chunk[: 16 - len(head)]
                        fh.write(chunk)
        if total < 4096 or head.lstrip().startswith(b"<"):
            raise MusicError("音轨内容为空或不是音频")
        return str(dest)
    except MusicError:
        try:
            dest.unlink(missing_ok=True)
        except Exception:  # noqa: BLE001
            pass
        raise
    except Exception as exc:  # noqa: BLE001
        try:
            dest.unlink(missing_ok=True)
        except Exception:  # noqa: BLE001
            pass
        raise MusicError(f"音轨下载失败：{exc}") from exc


# ---------------------------------------------------------------------------
# 听后评价提示词
# ---------------------------------------------------------------------------

LYRIC_MAX_CHARS = 3200
TRANSLATION_MAX_CHARS = 1800

#: 2026-12-31（v0.6.2）：只留一句正向引导，不再列禁词表（主人说提示词不要限得太死）。
#: 真碰上模型复读「听完了」开场，由 plugin._strip_report_opener 在出站前轻轻摘掉那一个词。
MUSIC_NO_REPORT_RULE = (
    "⓪ 就像刚听完随口跟朋友聊起来一样，第一句直接说你最直接的感受、最戳你的那句歌词或那个听感细节。"
)


def _fmt_duration(ms: int) -> str:
    try:
        sec = int(round(int(ms) / 1000.0))
    except (TypeError, ValueError):
        return ""
    return f"{sec // 60}:{sec % 60:02d}" if sec > 0 else ""


def _comments_block(comments: Iterable[Comment], total: int) -> str:
    items = list(comments)
    if not items:
        return "（这次没取到评论）"
    lines = [f"共 {total or len(items)} 条评论，下面是按点赞数排在前面的 {len(items)} 条："]
    for i, c in enumerate(items, 1):
        like = f"，赞 {c.liked}" if c.liked else ""
        lines.append(f"{i}. [{c.nickname}{like}] {c.content}")
    return "\n".join(lines)


def build_review_prompt(
    info: MusicInfo,
    *,
    style: str = "brief",
    max_chars: int = 300,
    persona_voice: bool = False,
    ask: str = "",
) -> str:
    """拼「听完歌之后的评价」提示词。歌词 / 评论 / 声学分析是凭据，评价必须落在它们上面。"""
    meters = _fmt_duration(info.duration_ms)
    meta_lines = [f"【歌曲】《{info.name}》" + (f"（别名：{'、'.join(info.alias[:3])}）" if info.alias else "")]
    meta_lines.append(f"【歌手】{info.artist_text}")
    if info.album:
        meta_lines.append(f"【专辑】{info.album}")
    if meters:
        meta_lines.append(f"【时长】{meters}")
    if info.ai_mark:
        meta_lines.append(f"【平台标注】{info.ai_mark}")

    acoustic = str(getattr(info, "acoustic_text", "") or "").strip()
    has_audio = bool(acoustic)
    has_spect = bool(getattr(info, "spectrogram", False))
    state = "nolyric" if info.instrumental else ("failed" if getattr(info, "lyrics_state", "ok") == "failed" else "ok")

    if state == "ok" and has_audio:
        opening = (
            "下面是你刚接触到的这首歌的全部材料——歌词逐句看进去了，也真的听了音轨："
            "有从音轨算出来的声学分析"
            + ("，还附了一张这张音轨的对数频谱图，" if has_spect else "，")
            + "评论区也翻了一遍。"
        )
    elif state == "ok":
        opening = "下面是你刚接触到的这首歌的全部材料——歌词逐句看进去了，评论区也翻了一遍。"
    elif state == "nolyric" and has_audio:
        opening = (
            "这首歌没有歌词（纯音乐 / 纯伴奏），但你真的听了音轨："
            "下面有从音轨算出来的声学分析"
            + ("，还附了一张这张音轨的对数频谱图，" if has_spect else "，")
            + "评论区也翻了一遍。"
        )
    elif state == "nolyric":
        opening = "这首歌没有歌词（纯音乐 / 纯伴奏），评论区也翻了一遍。"
    elif has_audio:
        opening = (
            "这次没拿到歌词（不代表它没有歌词），但你真的听了音轨："
            "下面有从音轨算出来的声学分析"
            + ("，还附了一张这张音轨的对数频谱图，" if has_spect else "，")
            + "评论区也翻了一遍。"
        )
    else:
        opening = "这次没拿到歌词（接口没返回，不代表它没有歌词），评论区也翻了一遍。"

    parts: list[str] = [
        opening,
        "下面是你听到、看到的全部内容：",
        "",
        "\n".join(meta_lines),
        "",
    ]
    if state == "ok":
        lyric_text, truncated = clip_text(info.lyrics, LYRIC_MAX_CHARS)
        parts.append("【歌词】（已去掉时间轴，保留了原句）")
        parts.append(lyric_text + ("\n（歌词较长，后面截断了）" if truncated else ""))
        if info.translation:
            trans_text, _t = clip_text(info.translation, TRANSLATION_MAX_CHARS)
            parts.append("")
            parts.append("【歌词中文翻译】（辅助理解，引用时以原文为准）")
            parts.append(trans_text)
    elif state == "nolyric":
        parts.append("【歌词】这首歌没有可用的歌词（可能是纯音乐 / 纯伴奏）。不要编造歌词或人声内容。")
    else:
        parts.append("【歌词】这次没拿到歌词（接口或网络失败，并不代表这首歌是纯音乐）。不要编造歌词或人声内容。")
    if has_audio:
        parts.append("")
        parts.append("【内部参考 · 只给你自己把握听感用，不是台词，不许照念】下面这些数字、单位、术语都是算法估出来的，说给用户听的话里一个都不许出现。")
        parts.append(acoustic)
        if has_spect:
            parts.append(
                "（上面那张图是这张音轨的对数频谱图：横轴是时间、纵轴是频率、颜色越亮代表该频段能量越强，"
                "右侧是 dBFS 图例。看图只是辅助你感受，别把它说成乐谱。）"
            )
    parts.append("")
    parts.append("【网易云评论区】")
    parts.append(_comments_block(info.comments, info.total_comments))
    parts.append("")

    # 风格与长度
    style_l = str(style or "brief").lower()
    limit = max(60, int(max_chars or 300))
    if has_audio and state == "ok":
        # 2026-12-31：有歌词也听了音轨（「有歌词也听音轨」开关打开且分析成功）。
        # 歌词/评论为主，听感只是顺带一句；不能写成纯乐评，也不能照念声学参数。
        if style_l == "detailed":
            parts.append(
                f"请写一段你听完这首歌之后的真实评价，分 2~4 点说：整体听感（用大白话讲节奏快慢、声音偏亮还是偏闷，别报参数）、"
                f"歌词/主题里最打动或最想吐槽的地方、哪一段旋律或节奏变化最抓耳、评论区大家说的有没有戳中你；"
                f"最后给出你自己的态度。总长控制在 {max(limit, 240)} 字以内。"
            )
        elif style_l == "deep":
            parts.append(
                f"请认真写一篇你听完这首歌之后的评价：先用大白话讲整体听感（哪里安静哪里热闹、声音是亮还是闷），"
                f"再细讲歌词里的意象与情绪走向、哪几句写得最妙或最出戏、旋律和节奏怎么跟着歌词的情绪走"
                f"（也用日常话讲），评论区为什么会有这些反响，最后说你自己的判断（可以保留、可以挑刺）。"
                f"总长控制在 {max(limit * 2, 600)} 字以内。"
            )
        else:
            parts.append(
                f"请用两三句话说说你听完这首歌的真实感受和评价：第一句给最直接的印象/态度，"
                f"后面落到歌词里一个具体细节（或评论区里一条），再顺带一句你听出来的旋律/节奏感觉"
                f"（用大白话，比如「慢悠悠的」「鼓点厚厚的」「前面轻轻的低唱，后面一下热闹起来」）；"
                f"可以喜欢、可以吐槽，要有自己的判断，别和稀泥。总长控制在 {min(limit, 180)} 字以内。"
            )
    elif has_audio:
        if style_l == "detailed":
            parts.append(
                f"请写一段你听完这首歌之后的真实评价，分 2~4 点说：用大白话讲整体听感（节奏是快是慢、声音偏亮还是偏闷、整首是轻轻的还是热热闹闹的，别报参数）、"
                f"哪一段或哪个变化最抓耳、评论区大家说的有没有戳中你；最后给出你自己的态度。总长控制在 {max(limit, 240)} 字以内。"
            )
        elif style_l == "deep":
            parts.append(
                f"请认真写一篇你听完这首歌之后的评价：先用大白话讲整体听感，再细说哪里安静哪里热闹、声音是亮还是闷、情绪怎么跟着变，"
                f"频谱图给你的直观印象（比如低音铺得厚不厚、声音尖不尖，也用日常话讲），评论区为什么会有这些反响，"
                f"最后说你自己的判断（可以保留、可以挑刺）。总长控制在 {max(limit * 2, 600)} 字以内。"
            )
        else:
            parts.append(
                f"请用两三句话说说你听完这首歌的真实感受和评价：第一句给最直接的印象/态度，"
                f"后面落到一个具体的听感细节（用大白话说，比如「慢悠悠的」「鼓点厚厚的」「后面突然热闹起来」「结尾收得我心里一抖」）或评论区里一个具体细节"
                f"（可以喜欢、可以吐槽，要有自己的判断，别和稀泥）。总长控制在 {min(limit, 180)} 字以内。"
            )
    elif state != "ok":
        if style_l == "detailed":
            parts.append(
                f"请写一段你听完这首歌之后的真实评价，分 2~4 点说：整体感受和态度、歌名/专辑/评论区里最打动或最想吐槽的地方、"
                f"评论区大家说的有没有戳中你；最后给出你自己的态度。这首歌没有歌词可依赖，别硬谈歌词，更不要编造旋律或乐器细节。"
                f"总长控制在 {max(limit, 240)} 字以内。"
            )
        elif style_l == "deep":
            parts.append(
                f"请认真写一篇你听完这首歌之后的评价：先说整体感受，再聊歌名、专辑、评论区为什么会给人这些联想，"
                f"评论区为什么会有这些反响，最后说你自己的判断（可以保留、可以挑刺）。"
                f"这首歌没有歌词（或这次没拿到歌词），不许编造歌词、人声、旋律或编曲细节。总长控制在 {max(limit * 2, 600)} 字以内。"
            )
        else:
            parts.append(
                f"请用两三句话说说你听完这首歌的真实感受和评价：第一句给最直接的印象/态度，"
                f"后面落到评论区、歌名/专辑或「纯音乐没词可评」这个事实里一个具体细节"
                f"（可以喜欢、可以吐槽，要有自己的判断，别和稀泥）。总长控制在 {min(limit, 180)} 字以内。"
            )
    elif style_l == "detailed":
        parts.append(
            f"请写一段你听完这首歌之后的真实评价，分 2~4 点说：整体感受、歌词/主题里最打动或最想吐槽的地方、"
            f"评论区大家说的有没有戳中你；最后给出你自己的态度。总长控制在 {max(limit, 240)} 字以内。"
        )
    elif style_l == "deep":
        parts.append(
            f"请认真写一篇你听完这首歌之后的评价：先说整体感受，再细讲歌词里的意象与情绪走向、"
            f"哪几句写得最妙或最出戏、评论区为什么会有这些反响，最后说你自己的判断（可以保留、可以挑刺）。"
            f"总长控制在 {max(limit * 2, 600)} 字以内。"
        )
    else:
        parts.append(
            f"请用两三句话说说你听完这首歌的真实感受和评价：第一句给最直接的印象/态度，"
            f"后面落到歌词或评论区里一个具体细节（可以喜欢、可以吐槽，要有自己的判断，别和稀泥）。"
            f"总长控制在 {min(limit, 180)} 字以内。"
        )

    if has_audio and state == "ok":
        parts.append(
            "要求："
            "① 你是真的听过这首歌的人，用第一人称、平时聊天的口吻说你自己的感受，不要写成「歌曲介绍」「内容摘要」或百科词条；"
            "② 评价以歌词、翻译、评论为主：引用歌词/评论要准确，不要编造上面没有的歌词、数据或评论区内容；"
            "③ 也可以顺着声学分析谈节奏快慢、声音明暗、哪里安静哪里热闹这些来自音轨的听感（用大白话），"
            "但别把词意说成是听出来的，也别编造上面没有的具体乐器、唱腔、混音细节或画面；"
            "④ 绝对不许报数字、单位或专业术语：不许说 BPM、每分钟多少拍、拍号、调性、大调小调、调名、Hz/kHz、dB、百分比、频段占比、低频占比、频谱重心、响度曲线、自相关、置信度，"
            "也不许说「低频好扎实」「高频密集」「编曲层次」「混音/母带」这种乐评分析腔；上面没有的乐器、人声、画面别编；声学数值都是估算，连估算出来的数也不要报，别装得像专业乐评；"
            "⑤ 不要整段复读歌词或把热评抄一遍，挑一两处最有感觉的带过就行；评论里提到的流派或梗可以顺嘴带过，但别自己端出专业乐评人的口气；"
            "不要提及「提示词」「资料」「上下文」「根据提供的信息」「声学分析显示」这类词，像自己听完后的感觉；"
            "⑥ 评论区是网友的说法，不是事实定论：可以顺着聊，也可以不同意，但要像你自己在说话。"
        )
    elif has_audio:
        parts.append(
            "要求："
            "① 你是真的听过这首歌的人，用第一人称、平时聊天的口吻说你自己的感受，不要写成「歌曲介绍」「内容摘要」或百科词条；"
            "② 评价必须建立在上面的声学分析、歌词、翻译、评论或歌曲信息上，引用歌词/评论要准确，不要编造上面没有的歌词、数据或评论区内容；"
            "③ 把声学分析里的结论转成大白话的听感说给对方听——像「慢悠悠的」「鼓点厚厚的」「声音亮亮暖暖的」「前半段轻轻的，后面突然热闹起来」「结尾猛地一收」"
            "这样的日常话可以；但**绝对不许报数字、单位或专业术语**：不许说 BPM、每分钟多少拍、拍号、调性、大调小调、调名、Hz/kHz、dB、百分比、频段占比、低频占比、频谱重心、响度曲线、自相关、置信度，"
            "也不许说「低频好扎实」「高频密集」「编曲层次」「混音/母带」这种乐评分析腔；上面没有的乐器、人声、画面别编；声学数值都是估算，连估算出来的数也不要报，别装得像专业乐评；"
            "④ 不要整段复读歌词或把热评抄一遍，挑一两处最有感觉的带过就行；评论里提到的流派或梗可以顺嘴带过，但别自己端出专业乐评人的口气；"
            "不要提及「提示词」「资料」「上下文」「根据提供的信息」「声学分析显示」这类词，像自己听完后的感觉；"
            "⑤ 评论区是网友的说法，不是事实定论：可以顺着聊，也可以不同意，但要像你自己在说话。"
        )
    elif state != "ok":
        parts.append(
            "要求："
            "① 你是真的听过这首歌的人，用第一人称、平时聊天的口吻说你自己的感受，不要写成「歌曲介绍」「内容摘要」或百科词条；"
            "② 评价必须建立在上面的歌曲信息或评论上，引用要准确，不要编造上面没有的歌词、数据、评论区内容；"
            "③ 没有歌词或没有听到音轨时，不许编造歌词、人声、旋律、编曲或乐器细节，可以从歌名、专辑、评论区给的画面感和氛围出发；"
            "④ 不要整段把热评抄一遍，挑一两处最有感觉的带过就行；不要提及「提示词」「资料」「上下文」「根据提供的信息」这类词；"
            "⑤ 评论区是网友的说法，不是事实定论：可以顺着聊，也可以不同意，但要像你自己在说话。"
        )
    else:
        parts.append(
            "要求："
            "① 你是真的听过这首歌的人，用第一人称、平时聊天的口吻说你自己的感受，不要写成「歌曲介绍」「内容摘要」或百科词条；"
            "② 评价必须建立在上面的歌词、翻译、评论或歌曲信息上，引用歌词/评论要准确，不要编造上面没有的歌词、数据或评论区内容；"
            "③ 你的感受要从歌词、翻译、评论区里的真实内容出发：可以谈歌词的意境、情绪氛围和它带给你的画面感，"
            "但别编造上面没有的具体编曲、乐器、混响、唱腔细节，也别装作听到了资料里没有的东西；"
            "④ 不要整段复读歌词或把热评抄一遍，挑一两处最有感觉的带过就行；不要提及「提示词」「资料」「上下文」「根据提供的信息」这类词；"
            "⑤ 评论区是网友的说法，不是事实定论：可以顺着聊，也可以不同意，但要像你自己在说话。"
        )
    parts.append(MUSIC_NO_REPORT_RULE)
    if persona_voice:
        parts.append(
            "⚠️ 用你自己的口吻说：系统提示里给了你人设——按那个人设的说话方式、称呼和语气讲，"
            "像平时聊天一样。不要提「人设」「设定」这些词，也不要复述人设内容。"
        )
    if str(ask or "").strip():
        parts.append(f"另外，对方还问你：{str(ask).strip()}")
    return "\n".join(parts)
