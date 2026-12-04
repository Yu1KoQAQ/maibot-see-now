# -*- coding: utf-8 -*-
"""B站扫码登录：取 CC 字幕必须要登录态。

## 为什么需要这个

2026-12-02 实测：**未登录时 `x/player/v2` 返回的 `subtitle.subtitles` 恒为空数组**。
试了 4 个视频（MV、知识区、游戏区），一个都拿不到字幕。
也就是说，不登录的话「字幕优先」这条路等于不存在，
每个视频都会掉进转写（慢）或纯画面（不准）。

## 流程（和 local_bilibili-autopilot 同一套，B站官方接口）

1. `GET passport.bilibili.com/x/passport-login/web/qrcode/generate` → 拿 `url` + `qrcode_key`
2. 把 `url` 画成二维码 PNG，发到会话里
3. 每 2 秒 `GET .../qrcode/poll?qrcode_key=...` 轮询
   - `86101` = 等待扫码
   - `86090` = 已扫码，等手机确认
   - `0` = 成功，从响应 Cookie 里取凭据
   - `86038` = 二维码过期
4. 成功后在响应 Cookie 里筛出 `SESSDATA` / `bili_jct` / `buvid3` / `DedeUserID`，存盘

## 三个必须记住的坑

⚠️ **凭据要存盘，不能只放内存。** 插件会热重载，放内存等于每次改代码都要重扫。

⚠️ **Cookie 只从「轮询成功那一次的响应」里取。** 用共享 client 会拿到之前请求残留的 Cookie。

⚠️ **二维码有 180 秒寿命。** 超时要提示重新扫，不能一直挂着等。
"""
from __future__ import annotations

import asyncio
import base64
import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import httpx

#: 生成二维码
_GENERATE = "https://passport.bilibili.com/x/passport-login/web/qrcode/generate"

#: 轮询扫码状态
_POLL = "https://passport.bilibili.com/x/passport-login/web/qrcode/poll"

#: 要保留的 Cookie 名
_KEEP = ("SESSDATA", "bili_jct", "buvid3", "buvid4", "DedeUserID")

#: 浏览器 UA
_UA = (
    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 "
    "(KHTML, like Gecko) Chrome/131.0.0.0 Safari/537.36"
)

#: 二维码寿命（秒）
QR_LIFETIME = 180.0

#: 轮询间隔（秒）
POLL_INTERVAL = 2.0


class LoginError(Exception):
    """登录流程失败。

    Attributes:
        reason: 机器可读原因码。
    """

    def __init__(self, reason: str, detail: str = "") -> None:
        """初始化。

        Args:
            reason: 原因码。
            detail: 细节。
        """
        super().__init__(f"{reason}: {detail}" if detail else reason)
        self.reason = reason
        self.detail = detail


@dataclass
class Credential:
    """登录凭据。

    Attributes:
        sessdata: 会话标识。
        bili_jct: CSRF token。
        buvid3: 设备标识。
        dedeuserid: 用户 ID。
        name: 昵称。
        saved_at: 保存时间戳。
    """

    sessdata: str = ""
    bili_jct: str = ""
    buvid3: str = ""
    dedeuserid: str = ""
    name: str = ""
    saved_at: float = 0.0

    @property
    def ok(self) -> bool:
        """凭据是否够用。

        三个字段缺一个都取不到字幕（B站会当成未登录）。

        Returns:
            bool: 够用返回 True。
        """
        return bool(self.sessdata and self.bili_jct and self.dedeuserid)

    def to_dict(self) -> dict[str, Any]:
        """转字典（存盘用）。

        Returns:
            dict[str, Any]: 字典。
        """
        return {
            "SESSDATA": self.sessdata,
            "bili_jct": self.bili_jct,
            "buvid3": self.buvid3,
            "DedeUserID": self.dedeuserid,
            "name": self.name,
            "saved_at": self.saved_at,
        }

    @classmethod
    def from_dict(cls, raw: dict[str, Any]) -> "Credential":
        """从字典还原。

        Args:
            raw: 字典。

        Returns:
            Credential: 凭据对象。
        """
        return cls(
            sessdata=str(raw.get("SESSDATA") or ""),
            bili_jct=str(raw.get("bili_jct") or ""),
            buvid3=str(raw.get("buvid3") or ""),
            dedeuserid=str(raw.get("DedeUserID") or ""),
            name=str(raw.get("name") or ""),
            saved_at=float(raw.get("saved_at") or 0.0),
        )


class CredentialStore:
    """凭据的落盘存储。

    存在 `<data_dir>/credential.json`，权限尽量收紧。
    插件热重载不影响，重扫一次能管很久。
    """

    def __init__(self, path: Path) -> None:
        """初始化。

        Args:
            path: 凭据文件路径。
        """
        self._path = Path(path)

    def load(self) -> Credential | None:
        """读凭据。

        Returns:
            Credential | None: 读不到或不完整返回 None。
        """
        try:
            if not self._path.exists():
                return None
            raw = json.loads(self._path.read_text(encoding="utf-8"))
            cred = Credential.from_dict(raw)
            return cred if cred.ok else None
        except Exception:  # noqa: BLE001
            return None

    def save(self, cred: Credential) -> bool:
        """写凭据（原子写，避免写一半断电留半截文件）。

        Args:
            cred: 凭据。

        Returns:
            bool: 成功返回 True。
        """
        if not cred.saved_at:
            cred.saved_at = time.time()
        try:
            self._path.parent.mkdir(parents=True, exist_ok=True)
            temp = self._path.with_suffix(".tmp")
            temp.write_text(
                json.dumps(cred.to_dict(), ensure_ascii=False, indent=2),
                encoding="utf-8",
            )
            temp.replace(self._path)
            try:
                self._path.chmod(0o600)
            except Exception:  # noqa: BLE001
                pass
            return True
        except Exception:  # noqa: BLE001
            return False

    def clear(self) -> None:
        """删掉凭据。"""
        try:
            self._path.unlink(missing_ok=True)
        except Exception:  # noqa: BLE001
            pass


def make_qr_png(url: str) -> bytes:
    """把登录 URL 画成二维码 PNG。

    Args:
        url: B站返回的登录地址。

    Returns:
        bytes: PNG 字节；qrcode 没装时返回空 bytes。
    """
    try:
        import io

        import qrcode  # type: ignore
    except Exception:  # noqa: BLE001
        return b""
    try:
        buffer = io.BytesIO()
        qrcode.make(url).save(buffer, format="PNG")
        return buffer.getvalue()
    except Exception:  # noqa: BLE001
        return b""


def _headers() -> dict[str, str]:
    """构造请求头。

    Returns:
        dict[str, str]: 请求头。
    """
    return {"User-Agent": _UA, "Referer": "https://www.bilibili.com/"}


async def begin_login(timeout: float = 20.0) -> tuple[str, str]:
    """申请一个登录二维码。

    Args:
        timeout: 请求超时。

    Returns:
        tuple[str, str]: （二维码里的 url, qrcode_key）。

    Raises:
        LoginError: 申请失败。
    """
    try:
        async with httpx.AsyncClient(
            timeout=httpx.Timeout(timeout, connect=min(timeout, 8.0)),
            headers=_headers(),
        ) as client:
            resp = await client.get(_GENERATE)
            payload = resp.json()
    except Exception as exc:  # noqa: BLE001
        raise LoginError("generate_failed", str(exc)) from exc

    if int(payload.get("code", -1)) != 0:
        raise LoginError("generate_error", str(payload.get("message")))

    data = payload.get("data") or {}
    url = str(data.get("url") or "")
    key = str(data.get("qrcode_key") or "")
    if not url or not key:
        raise LoginError("generate_empty", "url 或 qrcode_key 为空")
    return url, key


async def poll_login(
    key: str,
    *,
    lifetime: float = QR_LIFETIME,
    on_progress: Any = None,
    timeout: float = 20.0,
) -> Credential:
    """轮询扫码状态直到成功。

    ⚠️ **Cookie 只从成功那一次的响应里取。** 用共享 client 会拿到之前请求的残留。

    Args:
        key: qrcode_key。
        lifetime: 最长等多久（秒）。
        on_progress: 状态回调，签名 `(状态文本) -> None`。
        timeout: 单次请求超时。

    Returns:
        Credential: 成功的凭据。

    Raises:
        LoginError: 过期 / 超时 / 缺字段。
    """
    deadline = time.monotonic() + max(10.0, lifetime)
    last_state = ""

    while time.monotonic() < deadline:
        try:
            async with httpx.AsyncClient(
                timeout=httpx.Timeout(timeout, connect=min(timeout, 8.0)),
                headers=_headers(),
            ) as client:
                resp = await client.get(_POLL, params={"qrcode_key": key})
                payload = resp.json()
                cookies = dict(resp.cookies)
        except Exception:  # noqa: BLE001
            # 网络抖动不致命，下一轮再试
            await asyncio.sleep(POLL_INTERVAL)
            continue

        if int(payload.get("code", -1)) != 0:
            raise LoginError("poll_error", str(payload.get("message")))

        data = payload.get("data") or {}
        code = data.get("code")

        if code == 0:
            kept = {name: cookies.get(name, "") for name in _KEEP}
            cred = Credential(
                sessdata=str(kept.get("SESSDATA") or ""),
                bili_jct=str(kept.get("bili_jct") or ""),
                buvid3=str(kept.get("buvid3") or ""),
                dedeuserid=str(kept.get("DedeUserID") or ""),
            )
            if not cred.ok:
                raise LoginError(
                    "missing_cookies",
                    f"拿到 {sorted(k for k, v in kept.items() if v)}",
                )
            return cred

        if code == 86038:
            raise LoginError("expired", "二维码已过期")

        state = {
            86101: "等待扫码",
            86090: "已扫码，等手机确认",
        }.get(code, f"未知状态 {code}")
        if state != last_state:
            last_state = state
            if callable(on_progress):
                try:
                    on_progress(state)
                except Exception:  # noqa: BLE001
                    pass

        await asyncio.sleep(POLL_INTERVAL)

    raise LoginError("timeout", f"等了 {int(lifetime)} 秒")


def qr_data_url(png: bytes) -> str:
    """把 PNG 转成 data URL（给 WebUI 预览用）。

    Args:
        png: PNG 字节。

    Returns:
        str: data URL；空输入返回空串。
    """
    if not png:
        return ""
    return "data:image/png;base64," + base64.b64encode(png).decode("ascii")
