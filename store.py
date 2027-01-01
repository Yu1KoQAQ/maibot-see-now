# -*- coding: utf-8 -*-
"""缓存与预算计数。

## 两件事

1. **缓存**：同一个视频 24 小时内再看，直接复用结论，0 下载 0 token。
   键是 bvid + 分 P 序号——同一个视频的不同分 P 是不同内容。
2. **预算**：今天看了几个、花了多少 token。跨天自动清零。

## 为什么落盘而不是放内存

插件会热重载。放内存里，每次改代码预算就清零，限额形同虚设。
"""
from __future__ import annotations

import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any


@dataclass
class CachedResult:
    """一条缓存记录。

    Attributes:
        key: 缓存键（bvid:pN）。
        title: 标题。
        answer: 结论全文。
        style: brief / detailed。
        source: subtitle / asr / none。
        frames: 送了几帧。
        tokens: 花了多少 token。
        created_at: 写入时间戳。
    """
    key: str = ""
    title: str = ""
    answer: str = ""
    style: str = "brief"
    source: str = "none"
    frames: int = 0
    tokens: int = 0
    created_at: float = 0.0


@dataclass
class BudgetState:
    """当天的预算状态。

    Attributes:
        day: 日期字符串 YYYY-MM-DD。
        videos: 今天看了几个。
        tokens: 今天花了多少 token。
        last_watch_at: 最后一次看视频的时间戳。
    """
    day: str = ""
    videos: int = 0
    tokens: int = 0
    last_watch_at: float = 0.0
    failures: int = 0


def _today() -> str:
    """当前日期字符串。

    Returns:
        str: YYYY-MM-DD。
    """
    return time.strftime("%Y-%m-%d", time.localtime())


class Store:
    """缓存 + 预算的持久化存储。"""

    def __init__(self, data_dir: Path) -> None:
        """初始化。

        Args:
            data_dir: 插件数据目录。
        """
        self._dir = Path(data_dir)
        self._dir.mkdir(parents=True, exist_ok=True)
        self._cache_path = self._dir / "cache.json"
        self._budget_path = self._dir / "budget.json"
        self._cache: dict[str, CachedResult] = {}
        self._budget = BudgetState(day=_today())
        self._load()

    def _load(self) -> None:
        """从磁盘读缓存与预算。"""
        try:
            if self._cache_path.exists():
                raw = json.loads(self._cache_path.read_text(encoding="utf-8"))
                for key, item in (raw.get("items") or {}).items():
                    self._cache[key] = CachedResult(
                        key=key,
                        title=str(item.get("title") or ""),
                        answer=str(item.get("answer") or ""),
                        style=str(item.get("style") or "brief"),
                        source=str(item.get("source") or "none"),
                        frames=int(item.get("frames") or 0),
                        tokens=int(item.get("tokens") or 0),
                        created_at=float(item.get("created_at") or 0.0),
                    )
        except Exception:  # noqa: BLE001
            self._cache = {}

        try:
            if self._budget_path.exists():
                raw = json.loads(self._budget_path.read_text(encoding="utf-8"))
                self._budget = BudgetState(
                    day=str(raw.get("day") or _today()),
                    videos=int(raw.get("videos") or 0),
                    tokens=int(raw.get("tokens") or 0),
                    last_watch_at=float(raw.get("last_watch_at") or 0.0),
                    failures=int(raw.get("failures") or 0),
                )
        except Exception:  # noqa: BLE001
            self._budget = BudgetState(day=_today())

        self._roll_over()

    def _save_cache(self) -> None:
        """把缓存写盘。"""
        try:
            payload = {
                "items": {
                    key: {
                        "title": item.title,
                        "answer": item.answer,
                        "style": item.style,
                        "source": item.source,
                        "frames": item.frames,
                        "tokens": item.tokens,
                        "created_at": item.created_at,
                    }
                    for key, item in self._cache.items()
                }
            }
            self._cache_path.write_text(
                json.dumps(payload, ensure_ascii=False, indent=2),
                encoding="utf-8",
            )
        except Exception:  # noqa: BLE001
            pass

    def _save_budget(self) -> None:
        """把预算写盘。"""
        try:
            payload = {
                "day": self._budget.day,
                "videos": self._budget.videos,
                "tokens": self._budget.tokens,
                "last_watch_at": self._budget.last_watch_at,
                "failures": int(getattr(self._budget, "failures", 0) or 0),
            }
            self._budget_path.write_text(
                json.dumps(payload, ensure_ascii=False, indent=2),
                encoding="utf-8",
            )
        except Exception:  # noqa: BLE001
            pass

    def _roll_over(self) -> None:
        """跨天清零。"""
        today = _today()
        if self._budget.day != today:
            self._budget = BudgetState(day=today)
            self._save_budget()

    def get(self, key: str, ttl_hours: float) -> CachedResult | None:
        """读缓存。

        Args:
            key: 缓存键。
            ttl_hours: 有效期（小时），0 表示永不过期。

        Returns:
            CachedResult | None: 命中且未过期返回记录，否则 None。
        """
        item = self._cache.get(key)
        if item is None:
            return None
        if ttl_hours > 0:
            age_hours = (time.time() - item.created_at) / 3600.0
            if age_hours > ttl_hours:
                return None
        return item

    def put(self, item: CachedResult, max_entries: int = 200) -> None:
        """写缓存。

        Args:
            item: 记录。
            max_entries: 最多保留多少条，超了删最旧的。
        """
        if not item.created_at:
            item.created_at = time.time()
        self._cache[item.key] = item
        if len(self._cache) > max_entries:
            ordered = sorted(self._cache.items(), key=lambda kv: kv[1].created_at)
            for key, _old in ordered[: len(self._cache) - max_entries]:
                self._cache.pop(key, None)
        self._save_cache()

    def clear(self) -> int:
        """清空缓存。

        Returns:
            int: 清掉几条。
        """
        count = len(self._cache)
        self._cache.clear()
        self._save_cache()
        return count

    def check_budget(self, daily_videos: int, daily_tokens: int) -> str:
        """检查今天的额度。

        Args:
            daily_videos: 每天最多看几个，0 表示不限。
            daily_tokens: 每天 token 上限，0 表示不限。

        Returns:
            str: 空串表示还有额度；否则返回拒绝原因。
        """
        self._roll_over()
        if daily_videos > 0 and self._budget.videos >= daily_videos:
            return f"今天已经看了 {self._budget.videos} 个视频了，到上限了"
        if daily_tokens > 0 and self._budget.tokens >= daily_tokens:
            return f"今天的 token 额度用完了（{self._budget.tokens}）"
        return ""

    def check_music_budget(self, daily_tokens: int) -> str:
        """听歌的额度检查：只听 token 额度，不占「每天看几个视频」的名额。

        2026-12-31 修：原来听歌走 check_budget，既吃视频名额、超限文案还说
        「今天已经看了 N 个视频了」，听满 30 首就误报。
        """
        self._roll_over()
        if daily_tokens > 0 and self._budget.tokens >= daily_tokens:
            return f"今天的听歌 token 额度用完了（{self._budget.tokens}）"
        return ""

    def record(self, tokens: int, *, count_video: bool = True) -> None:
        """记一次消费。

        Args:
            tokens: 本次估算的 token 数。
            count_video: 是否计入「今天看了几个视频」。听歌传 False（只记 token 与冷却时间）。
        """
        self._roll_over()
        if count_video:
            self._budget.videos += 1
        self._budget.tokens += max(0, int(tokens))
        self._budget.last_watch_at = time.time()
        self._save_budget()

    def record_failure(self) -> int:
        """记一次失败（不算进视频额度，单独计数）。

        ⚠️ 2026-12-02 加（审查 像6）：解析/下载失败实际花了带宽和时间，
        但原来不计任何数。而且连续失败多半是网络/接口问题，
        让她知道「今天老打不开」比假装没事更真实。

        Returns:
            int: 今天的累计失败次数。
        """
        self._roll_over()
        self._budget.failures = int(getattr(self._budget, "failures", 0) or 0) + 1
        self._save_budget()
        return self._budget.failures

    def cooldown_left(self, cooldown_seconds: float) -> float:
        """距离下次可以看还要等多久。

        Args:
            cooldown_seconds: 冷却时长。

        Returns:
            float: 剩余秒数，0 表示可以看。
        """
        if cooldown_seconds <= 0 or self._budget.last_watch_at <= 0:
            return 0.0
        elapsed = time.time() - self._budget.last_watch_at
        return max(0.0, cooldown_seconds - elapsed)

    def snapshot(self) -> dict[str, Any]:
        """当前状态快照（给 /see status 用）。

        Returns:
            dict[str, Any]: 状态字典。
        """
        self._roll_over()
        return {
            "day": self._budget.day,
            "videos": self._budget.videos,
            "tokens": self._budget.tokens,
            "cache_entries": len(self._cache),
            "last_watch_at": self._budget.last_watch_at,
        }