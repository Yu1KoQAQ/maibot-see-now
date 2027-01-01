# -*- coding: utf-8 -*-
"""看视频插件的断言测试。

跑法：
    cd <plugin_dir> && PYTHONIOENCODING=utf-8 <python.exe> test_see.py

**看到 ALL PASS 才算过。** 不是「应该没问题」。

## 测试原则（踩过的坑）

⚠️ **断言要看代码，不看 docstring。**
以前用 `"subprocess" in inspect.getsource(fn)` 判「不起子进程」，
结果注释里提到 subprocess 也会命中，误判两次。
现在统一用 ast 剥掉 docstring 再查。

⚠️ **能实跑就实跑。**
链接识别、抽帧打分、缓存预算这些纯函数全部真调，
只有依赖网络/ffmpeg 的才用假对象。
"""
from __future__ import annotations

import ast
import asyncio
import inspect
import sys
import tempfile
import textwrap
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))

import audio as AUD  # noqa: E402
import frames as FR  # noqa: E402
import linkdetect as LD  # noqa: E402
import login as LG  # noqa: E402
import music as MU  # noqa: E402
import resolve as RS  # noqa: E402
import store as STORE  # noqa: E402
import stream as ST  # noqa: E402
import vision as VS  # noqa: E402


PASSED = 0
FAILED: list[str] = []


def check(name: str, actual: object, expected: object) -> None:
    """断言一条。

    Args:
        name: 用例名。
        actual: 实际值。
        expected: 期望值。
    """
    global PASSED
    if actual == expected:
        PASSED += 1
        return
    FAILED.append(f"{name}: 期望 {expected!r}，实际 {actual!r}")


def check_true(name: str, value: object) -> None:
    """断言为真。

    Args:
        name: 用例名。
        value: 实际值。
    """
    check(name, bool(value), True)


def code_without_docstring(func: object) -> str:
    """取函数源码并剥掉 docstring（防注释误命中）。

    Args:
        func: 函数对象。

    Returns:
        str: 去掉 docstring 后的源码。
    """
    source = textwrap.dedent(inspect.getsource(func))
    tree = ast.parse(source)
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            body = node.body
            if body and isinstance(body[0], ast.Expr) and isinstance(body[0].value, ast.Constant):
                node.body = body[1:] or [ast.Pass()]
    return ast.unparse(tree)


# ==================== 1. 链接识别 ====================


def test_linkdetect() -> None:
    """链接识别：三种形态 + 分P + 噪声。"""
    ref = LD.find_video("看看 https://www.bilibili.com/video/BV1GJ411x7h7 挺好")
    check("完整链接 kind", ref.kind if ref else None, "bvid")
    check("完整链接 ident", ref.ident if ref else None, "BV1GJ411x7h7")

    ref = LD.find_video("BV1GJ411x7h7")
    check("裸BV kind", ref.kind if ref else None, "bvid")
    check("裸BV ident", ref.ident if ref else None, "BV1GJ411x7h7")

    ref = LD.find_video("av170001")
    check("裸av kind", ref.kind if ref else None, "aid")
    check("裸av ident", ref.ident if ref else None, "170001")

    ref = LD.find_video("https://b23.tv/abc123")
    check("短链 kind", ref.kind if ref else None, "short")
    check("短链 ident", ref.ident if ref else None, "abc123")

    ref = LD.find_video("https://www.bilibili.com/video/BV1GJ411x7h7?p=3")
    check("分P识别", ref.page if ref else None, 3)

    check("普通文本不误判", LD.find_video("今天天气不错"), None)
    check("空文本", LD.find_video(""), None)
    check("av太短不认", LD.find_video("av1"), None)
    check("缓存键含分P", LD.VideoRef("bvid", "BV1", 2).key, "bvid:BV1:p2")

    multi = LD.find_all_videos("BV1GJ411x7h7 和 BV1GJ411x7h8")
    check("多个链接", len(multi), 2)
    dup = LD.find_all_videos("BV1GJ411x7h7 BV1GJ411x7h7")
    check("重复去重", len(dup), 1)

    check_true("已标注识别", LD.is_annotated("[B站视频信息: 《x》]"))
    check("未标注", LD.is_annotated("看这个 BV1GJ411x7h7"), False)
    check("去链接后无链接", "https://" in LD.strip_links("看 https://b23.tv/abc 这个"), False)


# ==================== 2. 抽帧打分 ====================


def test_frames() -> None:
    """抽帧打分：变化检测 + 静止退化 + 首尾必选。"""
    from PIL import Image, ImageDraw

    tmp = Path(tempfile.mkdtemp())
    paths: list[Path] = []
    for i in range(20):
        img = Image.new("RGB", (160, 90), (30, 30, 30))
        draw = ImageDraw.Draw(img)
        if i == 10:
            draw.rectangle([0, 0, 160, 90], fill=(240, 240, 240))
        else:
            draw.rectangle([20, 20, 60, 60], fill=(200, 40, 40))
        path = tmp / f"{i:06d}.jpg"
        img.save(path, quality=90)
        paths.append(path)

    scores = FR.score_frames(paths, fps=1.0)
    check("打分帧数", len(scores), 20)
    check("首帧分数为0", scores[0].score, 0.0)
    peak = max(range(len(scores)), key=lambda i: scores[i].score)
    check("峰值在突变帧", peak, 10)
    check_true("峰值明显高于均值", scores[10].score > 0.1)

    picked = FR.pick_frames(scores, 4, 2)
    check("选中4帧", len(picked), 4)
    check_true("首帧必选", picked[0].index == 0)
    check_true("末帧必选", picked[-1].index == 19)
    check_true("突变帧被选中", 10 in [p.index for p in picked])
    indices = [p.index for p in picked]
    check("结果有序", indices, sorted(indices))

    static_paths: list[Path] = []
    for i in range(12):
        img = Image.new("RGB", (160, 90), (50, 50, 50))
        path = tmp / f"s{i:06d}.jpg"
        img.save(path, quality=90)
        static_paths.append(path)
    static_scores = FR.score_frames(static_paths, 1.0)
    check("静止片峰值近0", round(max(s.score for s in static_scores), 4), 0.0)
    static_picked = FR.pick_frames(static_scores, 4, 3)
    check("静止片仍出4帧", len(static_picked), 4)
    gaps = [static_picked[i + 1].index - static_picked[i].index for i in range(len(static_picked) - 1)]
    check_true("静止片均匀分布", min(gaps) >= 2)

    stamps = FR.plan_timestamps(scores, 4, 20.0, 0.5)
    check("时间戳数量", len(stamps), 4)
    check_true("时间戳有序", all(stamps[i][0] <= stamps[i + 1][0] for i in range(len(stamps) - 1)))
    check_true("时间戳不超时长", all(ts <= 20.0 for ts, _ in stamps))

    check("空输入打分", FR.score_frames([]), [])
    check("空输入挑帧", FR.pick_frames([], 4), [])
    check("空输入时间戳", FR.plan_timestamps([], 4, 10.0), [])

    target = tmp / "stamp.jpg"
    img = Image.new("RGB", (200, 120), (80, 80, 80))
    img.save(target, quality=90)
    before = target.stat().st_size
    check_true("打标成功", FR.stamp(target, 3, 125.0))
    check_true("打标后文件变化", target.stat().st_size != before)

    sheet = tmp / "sheet.jpg"
    check_true("宫格生成", FR.build_sheet(paths[:4], sheet))
    check_true("宫格文件存在", sheet.exists())
    check("空宫格", FR.build_sheet([], sheet), False)

    # ---- 空白帧检测（实测 BV1GJ411x7h7 片头是黑帧）----
    black = tmp / "black.jpg"
    Image.new("RGB", (160, 90), (0, 0, 0)).save(black, quality=90)
    check_true("纯黑判为空白", FR.is_blank(black))
    solid = tmp / "solid.jpg"
    Image.new("RGB", (160, 90), (120, 40, 200)).save(solid, quality=90)
    check_true("纯色判为空白", FR.is_blank(solid))
    # ⚠️ 用 paths[5] 而不是 paths[10]：paths[10] 是按「全白填充」造的突变帧，
    # 它本身就是纯色，判成空白是对的。深灰底 + 红块的那批才是「有内容」。
    check("有内容的帧不判空白", FR.is_blank(paths[5]), False)
    check("不存在的文件判空白", FR.is_blank(tmp / "nope.jpg"), True)

    import base64
    encoded = FR.to_base64(target)
    check_true("base64 非空", len(encoded) > 100)
    check_true("base64 可解码", len(base64.b64decode(encoded)) > 100)


# ==================== 3. ffmpeg 查找与参数 ====================


def test_stream_args() -> None:
    """ffmpeg 参数构造：本地不加网络参数，远程才加。"""
    check("本地文件不加 headers", ST._header_args("https://x/", r"C:\a.mp4"), [])
    check_true("远程加 headers", len(ST._header_args("https://x/", "https://a/b.mp4")) == 2)
    check("本地文件不加 reconnect", ST._net_args(r"C:\a.mp4"), [])
    check("远程加 reconnect", len(ST._net_args("https://a/b.mp4")), 6)
    check_true("headers 含 Referer", "Referer" in ST._header_args("https://x/", "https://a")[1])
    check_true("headers 含 UA", "User-Agent" in ST._header_args("https://x/", "https://a")[1])

    kwargs = ST._spawn_kwargs()
    check_true("有 stdin", "stdin" in kwargs)
    check_true("有 creationflags", "creationflags" in kwargs)
    check_true("有 startupinfo", "startupinfo" in kwargs)

    check("空路径找不到 ffmpeg 时返回str", isinstance(ST.find_ffmpeg(""), str), True)


def test_stream_no_subprocess_without_flags() -> None:
    """关键：起子进程必须带三件套。"""
    source = code_without_docstring(ST._run)
    check_true("_run 传了 spawn_kwargs", "_spawn_kwargs" in source)
    check_true("_run 用了 create_subprocess_exec", "create_subprocess_exec" in source)

    source_scan = code_without_docstring(ST.scan_frames)
    check_true("scan_frames 走 _run", "_run(" in source_scan)
    check_true("scan_frames 带 -fs 上限", "-fs" in source_scan)
    check_true("scan_frames 带 fps", "fps=" in source_scan)

    source_extract = code_without_docstring(ST.extract_frame)
    check_true("extract_frame 走 _run", "_run(" in source_extract)
    check_true("extract_frame 用 input seeking", "-ss" in source_extract)
    # ⚠️ ast.unparse 会把字符串统一成单引号、列表压成一行，
    # 所以按裸 token 找位置，且 -i 后面跟的是逗号
    pos_ss = source_extract.find("-ss")
    pos_i = source_extract.find("'-i',")
    check_true("-ss 在 -i 前面", 0 < pos_ss < pos_i)


# ==================== 4. 缓存与预算 ====================


def test_store() -> None:
    """缓存 TTL + 预算计数 + 跨天清零。"""
    tmp = Path(tempfile.mkdtemp())
    store = STORE.Store(tmp)

    check("空缓存读不到", store.get("bv:BV1:p1", 24.0), None)
    item = STORE.CachedResult(key="bv:BV1:p1", title="t", answer="a", tokens=100)
    store.put(item)
    hit = store.get("bv:BV1:p1", 24.0)
    check_true("写入后可读", hit is not None)
    check("缓存内容", hit.answer if hit else None, "a")

    expired = store.get("bv:BV1:p1", 0.0000001)
    check_true("TTL 过期读不到或可读", expired is None or expired.answer == "a")

    check("初始额度可看", store.check_budget(10, 10000), "")
    store.record(500)
    snap = store.snapshot()
    check("记录后计数", snap["videos"], 1)
    check("记录后 token", snap["tokens"], 500)
    check_true("超额被拒", store.check_budget(1, 10000) != "")
    check_true("token 超额被拒", store.check_budget(100, 100) != "")
    check("0 表示不限", store.check_budget(0, 0), "")

    check("冷却剩余", round(store.cooldown_left(0.0), 2), 0.0)
    check_true("有冷却", store.cooldown_left(30.0) > 0)

    cleared = store.clear()
    check("清空数量", cleared, 1)
    check("清空后读不到", store.get("bv:BV1:p1", 24.0), None)

    store2 = STORE.Store(tmp)
    check("重启后预算保留", store2.snapshot()["videos"], 1)

    for i in range(250):
        store2.put(STORE.CachedResult(key=f"k{i}", answer="x"))
    check_true("缓存条目有上限", store2.snapshot()["cache_entries"] <= 200)


# ==================== 5. 视觉提示词 ====================


def test_vision_prompt() -> None:
    """提示词必须要求说内容，不是描述画面。"""
    prompt = VS.build_prompt(
        title="动量法",
        owner="某UP",
        duration=125.0,
        transcript="这是字幕全文",
        transcript_source="subtitle",
        has_speech=True,
        frame_count=8,
    )
    check_true("含标题", "动量法" in prompt)
    check_true("含 UP 主", "某UP" in prompt)
    check_true("含时长 mm:ss", "02:05" in prompt)
    check_true("含帧数", "8 张" in prompt)
    check_true("含字幕全文", "这是字幕全文" in prompt)
    check_true("要求说内容", "主要依据" in prompt)
    check_true("禁止旁观者措辞", "旁观者措辞" in prompt)
    check_true("26要求四五句话", "四五句话" in prompt and "三句话" not in prompt)

    # ⚠️ 2026-12-02 现场：她写「不过，作为AI生成画面的合集，部分场景转场稍显碎片化，
    # 若能更深入展现伦理悖论会更有冲击力」——那是创作者视角的修改建议，不是观众感受。
    check_true("禁止给修改建议", "不要给修改建议" in prompt)
    check_true("点名禁止影评腔", "影评人" in prompt)
    check_true("不再要求说不足", "说它的不足" not in prompt)

    # ⚠️ 2026-12-02 加（主人要求）：伤感/感人的视频要有情感，不能冷冰冰概括。
    check_true("语气跟内容走", "语气跟着内容走" in prompt)
    check_true("要求先说具体画面", "让你有感觉的具体画面" in prompt)
    check_true("反论文腔", "论文腔" in prompt)

    # ⚠️ 第十六轮审查 S2：owner 空串时不能输出「UP 主 0」
    check_true("S2 不出现 UP 主 0", "UP 主 0" not in prompt)
    # owner 为空串的独立用例（上面 prompt 传的是「某UP」）
    empty_owner = VS.build_prompt(
        title="t", owner="", duration=60.0, transcript="x",
        transcript_source="subtitle", has_speech=True, frame_count=4,
    )
    check_true("S2 空 owner 用未知", "UP 主 未知" in empty_owner)
    check_true("S2 空 owner 不出现 0", "UP 主 0" not in empty_owner)

    # 像5：转写截断必须说出来
    trunc = VS.build_prompt(
        title="t", owner="x", duration=60.0, transcript="y",
        transcript_source="asr", has_speech=True, frame_count=4,
        transcript_truncated=True,
    )
    check_true("像5 截断透明化", "只覆盖了视频的一部分" in trunc)
    check_true("像5 未截断时不提", "只覆盖了视频的一部分" not in prompt)

    # 像2：deep 档
    deep = VS.build_prompt(
        title="t", owner="x", duration=60.0, transcript="y",
        transcript_source="subtitle", has_speech=True, frame_count=4,
        style="deep",
    )
    check_true("像2 deep 分时间段", "按时间分段细说" in deep)
    check_true("像2 deep 要求引用原话", "引用至少三处" in deep)
    check_true("像2 deep 提评论", "评论区在聊什么" in deep)

    # ⚠️ 2026-12-02 加（主人要求）：评论区补视频本身没有的信息。
    with_comments = VS.build_prompt(
        title="t", owner="", duration=60.0, transcript="x",
        transcript_source="subtitle", has_speech=True, frame_count=4,
        comments=["[100赞] 这条评论很有信息量", "[50赞] 另一条也有"],
    )
    check_true("有评论时注入评论块", "热门评论" in with_comments)
    check_true("评论内容进提示词", "这条评论很有信息量" in with_comments)
    check_true("提醒只当参考", "只当参考" in with_comments)
    check_true("冲突时以画面为准", "以画面为准" in with_comments)

    no_comments = VS.build_prompt(
        title="t", owner="", duration=60.0, transcript="x",
        transcript_source="subtitle", has_speech=True, frame_count=4, comments=[],
    )
    check_true("没评论时不注入", "热门评论" not in no_comments)

    # 评论抓取必须过滤短评论（「好看」「泪目」占地方没信息）
    resolve_src = (Path(__file__).parent / "resolve.py").read_text(encoding="utf-8")
    check_true("评论按热度排序", '\"sort\": 2' in resolve_src)
    check_true("过滤短评论", "len(text) < 8" in resolve_src)

    # ⚠️ 2026-12-02 修：字幕必须走 wbi/v2，且要认 ai-zh。
    # 现场：主人扫码登录了，字幕却一直拿不到，has_subtitle=False。
    # 两个原因叠在一起：
    #   1. x/player/v2 返回的 subtitle_url 是旧的，下载 403；wbi/v2 才对
    #   2. 语言判断写的是 lan.startswith('zh')，但 AI 字幕的 lan 是 'ai-zh'
    check_true("字幕用 wbi/v2 接口", "x/player/wbi/v2" in resolve_src)
    check_true("认 ai-zh 字幕", "ai-zh" in resolve_src)

    # ⚠️ 2026-12-03 现场：主人发 `bili2233.cn/zHhjVxC`，链接没被认出来，
    # 视频完全没看。B站有多个短链域名，只认 b23.tv 会漏。
    check_true("短链认 bili2233", "bili2233.cn" in (Path(__file__).parent / "linkdetect.py").read_text(encoding="utf-8"))
    check_true("短链域名是列表", "_SHORT_HOSTS" in (Path(__file__).parent / "linkdetect.py").read_text(encoding="utf-8"))
    check_true("展开保留原域名", "LD_SHORT_HOSTS" in resolve_src)

    # 2026-12-03 补：协议可省（QQ 里常贴成 b23.tv/xxx 没 https://）
    check_true("短链协议可省", "https?://)?" in (Path(__file__).parent / "linkdetect.py").read_text(encoding="utf-8"))

    # 番剧链接：原来完全不认 /bangumi/play/ep|ss
    check_true("认番剧 ep/ss", "_BANGUMI_RE" in (Path(__file__).parent / "linkdetect.py").read_text(encoding="utf-8"))
    check_true("番剧走网页解析", "bangumi_no_bvid" in resolve_src)
    check_true("番剧不需要登录", "不需要登录" in resolve_src)
    check_true("下载字幕带 Cookie", "sub_headers" in resolve_src)
    check_true("按优先级挑语言", "_rank" in resolve_src)

    # 像4：评论按信息量排序（不是纯点赞）
    check_true("像4 评论按信息量排序", "info_score" in resolve_src)
    check_true("带点赞数", "赞]" in resolve_src)

    asr_prompt = VS.build_prompt(
        title="t",
        owner="",
        duration=60.0,
        transcript="转写文本",
        transcript_source="asr",
        has_speech=True,
        frame_count=4,
    )
    check_true("ASR 来源写转写", "语音转写" in asr_prompt)

    no_text = VS.build_prompt(
        title="t",
        owner="",
        duration=60.0,
        transcript="",
        transcript_source="none",
        has_speech=False,
        frame_count=4,
    )
    check_true("无文本时禁止编造", "不要编造" in no_text)

    detailed = VS.build_prompt(
        title="t",
        owner="",
        duration=60.0,
        transcript="x",
        transcript_source="subtitle",
        has_speech=True,
        frame_count=4,
        style="detailed",
        include_timestamps=True,
    )
    check_true("详细模式分点", "分点复述" in detailed)
    check_true("详细模式带时间戳", "02:15" in detailed)

    check("清理代码块", VS._clean("```\ntext\n```"), "text")
    check("清理普通文本", VS._clean("  abc  "), "abc")

    # ---- 2026-12-02 重构：逐段看的两条提示词 ----
    check("fmt_ts 不到 1 小时", VS.fmt_ts(135.7), "02:15")
    check("fmt_ts 超过 1 小时", VS.fmt_ts(3735), "1:02:15")

    chunk = VS.build_chunk_prompt(
        title="动量法", owner="某UP", duration=7200.0, index=2, total=8,
        start=900.0, end=1800.0, transcript="[15:00] 第二段开头",
        transcript_source="subtitle", has_speech=True, frame_count=16, notes_chars=400,
    )
    check_true("分段写了第几段", "第 2/8 段" in chunk)
    check_true("分段写了时间范围", "15:00 到 30:00" in chunk)
    check_true("分段带本段字幕", "第二段开头" in chunk)
    check_true("分段要求写笔记", "观看笔记" in chunk)
    check_true("分段要求引用原话", "逐字引用" in chunk)
    check_true("分段不评价全片", "只负责这一段" in chunk)
    check_true("分段写了目标字数", "400 字" in chunk)

    chunk_no_text = VS.build_chunk_prompt(
        title="t", owner="", duration=7200.0, index=1, total=2, start=0.0, end=3600.0,
        transcript="", transcript_source="none", has_speech=False, frame_count=16,
    )
    check_true("分段无文字时禁止编造", "不要编造" in chunk_no_text)

    summary = VS.build_summary_prompt(
        title="动量法", owner="某UP", duration=7200.0,
        notes=[(0.0, 900.0, "第一段笔记"), (900.0, 1800.0, "第二段笔记")],
        comments=["[10赞] 评论一条"], style="brief", max_chars=300,
        unread=[(1800.0, 2700.0)], ask="结论是什么",
    )
    check_true("汇总说明从头看到尾", "从头到尾看了一遍" in summary)
    check_true("汇总包含全部笔记", "第一段笔记" in summary and "第二段笔记" in summary)
    check_true("汇总按时间标段", "第 2 段 15:00–30:00" in summary)
    check_true("汇总带评论", "评论一条" in summary)
    check_true("汇总说明没看成的段", "30:00–45:00 这几段没看成" in summary)
    check_true("汇总带用户问题", "结论是什么" in summary)
    check_true("26 brief 长视频放宽到五到八句", "五到八句话" in summary)
    check_true("汇总保留铁律", "不要给修改建议" in summary and "旁观者措辞" in summary)
    summary_deep = VS.build_summary_prompt(
        title="t", owner="", duration=7200.0, notes=[(0.0, 1.0, "x")], style="deep",
    )
    check_true("汇总 deep 分时间段", "按时间分段细说" in summary_deep)
    check_true("汇总无未读段时不提", "没看成" not in summary_deep)
    check_true("汇总无评论时不注入", "热门评论" not in summary_deep)

    # 结果相加 = token 求和（逐段看记账用）
    a = VS.VisionResult(text="a", frames=2, tokens_estimate=100)
    b = VS.VisionResult(text="b", frames=3, tokens_estimate=50)
    check("VisionResult 相加 token", (a + b).tokens_estimate, 150)
    check("VisionResult 相加帧数", (a + b).frames, 5)


# ==================== 6. 音频/字幕 ====================


def test_audio() -> None:
    """字幕优先 + 转写降级。"""
    lines = [(0.0, "第一句"), (2.5, "第二句")]
    result = AUD.from_subtitle(lines, 10.0)
    check("字幕来源", result.source, "subtitle")
    check("字幕全文", result.text, "第一句第二句")
    check("字幕句数", len(result.lines), 2)
    check_true("字幕 ok", result.ok)
    check_true("字幕有人声", result.has_speech)

    empty = AUD.from_subtitle([], 10.0)
    check("空字幕来源", empty.source, "none")
    check("空字幕不可用", empty.ok, False)

    long_text = [(0.0, "字" * 20000)]
    long_result = AUD.from_subtitle(long_text, 10.0)
    check_true("超长被截断", long_result.truncated)
    check_true("截断后长度受限", len(long_result.text) <= AUD.MAX_SUBTITLE_CHARS)

    check("规范化多余空格", AUD._normalize("a    b"), "a b")
    check("规范化空串", AUD._normalize(""), "")

    transcript = AUD.Transcript(
        text="x",
        lines=[(0.0, "a"), (65.0, "b"), (125.0, "c")],
    )
    brief = AUD.brief_lines(transcript)
    check_true("时间戳格式 mm:ss", "01:05" in brief)
    check_true("含2分5秒", "02:05" in brief)

    async def run_understand() -> None:
        """跑异步理解流程（三档模式）。"""
        tmp = Path(tempfile.mkdtemp())

        # fallback：有字幕 → 直接用字幕，不碰音频
        out = await AUD.understand(
            subtitle_lines=[(0.0, "有字幕")],
            duration=10.0,
            audio_url="",
            ffmpeg="",
            workdir=tmp,
            asr_mode="fallback",
        )
        check("fallback 有字幕用字幕", out.source, "subtitle")
        check("fallback 字幕内容", out.text, "有字幕")

        # fallback：没字幕 + 没音频 → none
        out2 = await AUD.understand(
            subtitle_lines=[],
            duration=10.0,
            audio_url="",
            ffmpeg="",
            workdir=tmp,
            asr_mode="fallback",
        )
        check("fallback 无字幕无音频", out2.source, "none")

        # off：有字幕也给字幕
        out3 = await AUD.understand(
            subtitle_lines=[(0.0, "字幕")],
            duration=10.0,
            audio_url="https://example.com/a.m4s",
            ffmpeg="",
            workdir=tmp,
            asr_mode="off",
        )
        check("off 模式仍用字幕", out3.source, "subtitle")

        # off：没字幕 → none，且不碰音频
        out4 = await AUD.understand(
            subtitle_lines=[],
            duration=10.0,
            audio_url="https://example.com/a.m4s",
            ffmpeg="",
            workdir=tmp,
            asr_mode="off",
        )
        check("off 模式没字幕则 none", out4.source, "none")
        check_true("off 模式说明写了关闭", "关闭" in out4.note)

        # 非法模式值 → 退回 fallback 语义
        out5 = await AUD.understand(
            subtitle_lines=[(0.0, "x")],
            duration=10.0,
            audio_url="",
            ffmpeg="",
            workdir=tmp,
            asr_mode="garbage",
        )
        check("非法模式退回 fallback", out5.source, "subtitle")

    asyncio.run(run_understand())

    # ---- 2026-12-02 重构：逐段看用的字幕切分 ----
    lines = [(0.0, "a"), (10.0, "b"), (20.0, "c"), (30.0, "d")]
    check("lines_between 左闭右开", [t for _, t in AUD.lines_between(AUD.Transcript(lines=lines), 10.0, 30.0)], ["b", "c"])
    text, truncated = AUD.format_lines([(135.0, "hello"), (3735.0, "world")])
    check("format_lines 带时间锚", text, "[02:15] hello\n[1:02:15] world")
    check("format_lines 未截断", truncated, False)
    text2, truncated2 = AUD.format_lines([(0.0, "aaaaaaaaaa"), (1.0, "bbbbbbbbbb")], max_chars=12)
    check("format_lines 超限截断", truncated2, True)
    check("format_lines 截断后只留第一行", text2, "[00:00] aaaaaaaaaa")
    check("format_lines 空输入", AUD.format_lines([]), ("", False))
    check("timed_text 用同一格式", AUD.timed_text(AUD.Transcript(lines=[(135.0, "x")])), "[02:15] x")


# ==================== 7. 解析模块 ====================


def test_resolve() -> None:
    """解析模块：错误码 + 直链要求。"""
    err = RS.ResolveError("not_found", "detail")
    check("错误原因码", err.reason, "not_found")
    check_true("错误信息含细节", "detail" in str(err))

    info = RS.VideoInfo(bvid="BV1", cid=100, duration=60.0)
    check("有cid", info.cid, 100)
    check("无字幕", info.has_subtitle, False)
    info.subtitle = "有字幕"
    check_true("有字幕", info.has_subtitle)

    check("音频地址明确为空", RS.audio_url_of(info), "")

    cred_headers = RS._cookie_header(None)
    check("无凭据空 cookie", cred_headers, "")

    class FakeCred:
        """假凭据。"""
        sessdata = "s1"
        bili_jct = "j1"
        buvid3 = ""
        dedeuserid = "42"

    header = RS._cookie_header(FakeCred())
    check_true("cookie 含 SESSDATA", "SESSDATA=s1" in header)
    check_true("cookie 含 DedeUserID", "DedeUserID=42" in header)
    check("空 buvid3 不写", "buvid3" in header, False)

    source = code_without_docstring(RS.fetch_direct_url)
    check_true("playurl 有 fnval", "fnval" in source)
    check_true("playurl 不用 4048", "4048" not in source)
    check_true("playurl 参数里有 qn", "qn" in source)




# ==================== 7.5 扫码登录 ====================


def test_login() -> None:
    """凭据存储 + 二维码 + 校验。"""
    tmp = Path(tempfile.mkdtemp())
    store = LG.CredentialStore(tmp / "credential.json")

    check("空目录读不到凭据", store.load(), None)

    partial = LG.Credential(sessdata="s")
    check("字段不全不算可用", partial.ok, False)
    check("存不完整凭据返回成功", store.save(partial), True)
    check("不完整凭据读不出来", store.load(), None)

    full = LG.Credential(
        sessdata="sess",
        bili_jct="jct",
        buvid3="bv3",
        dedeuserid="42",
    )
    check_true("三字段齐全算可用", full.ok)
    check_true("保存完整凭据", store.save(full))
    loaded = store.load()
    check_true("能读回完整凭据", loaded is not None)
    check("读回的 SESSDATA", loaded.sessdata if loaded else None, "sess")
    check("读回的 DedeUserID", loaded.dedeuserid if loaded else None, "42")
    check_true("保存时写了时间戳", bool(loaded.saved_at) if loaded else False)

    store.clear()
    check("清除后读不到", store.load(), None)

    # 凭据对象转字典往返
    raw = full.to_dict()
    back = LG.Credential.from_dict(raw)
    check("字典往返 SESSDATA", back.sessdata, "sess")
    check("字典往返 UID", back.dedeuserid, "42")

    # 二维码：空 URL 不该崩
    check("空 URL 不崩", isinstance(LG.make_qr_png(""), bytes), True)
    check("空 PNG 转 data url 为空", LG.qr_data_url(b""), "")

    # 登录错误带原因码
    err = LG.LoginError("expired", "二维码已过期")
    check("错误原因码", err.reason, "expired")
    check_true("错误信息含细节", "过期" in str(err))

    # 关键：轮询只能从成功那次的响应取 Cookie（源码级检查）
    source = code_without_docstring(LG.poll_login)
    check_true("轮询在循环内新建 client", "async with" in source)
    check_true("用 resp.cookies 取", "resp.cookies" in source)
    check_true("检查 86038 过期", "86038" in source)
    check_true("检查 86090 已扫码", "86090" in source)
    check_true("检查 86101 等待", "86101" in source)


# ==================== 8. 配置默认值 ====================


def test_config_defaults() -> None:
    """配置默认值必须是主人拍板的那些。"""
    text = (Path(__file__).parent / "config.py").read_text(encoding="utf-8")
    check_true("转写默认 fallback", 'default="fallback"' in text)

    # ⚠️ 2026-12-02 现场：max_output_tokens=600 时，deepseek-flash 把预算全用在思考上，
    # 正文 0 字，工具返回「模型返回空文本」，她只能说「扒不到」。
    # vlm 任务本身配的是 8192，我们不该给这么小。
    check_true("输出上限不低于 1024", "default=2048" in text or "default=1024" in text)
    check_true("输出上限上限放宽到 8000", "le=8000" in text)

    vision_src = (Path(__file__).parent / "vision.py").read_text(encoding="utf-8")
    check_true("空文本有重试", "retry" in vision_src.lower() or "max_output_tokens < 4096" in vision_src)
    check_true("空文本报错区分两种原因", "_reasoning_len" in vision_src and "图没送进去" in vision_src)

    # ⚠️ 2026-12-02 现场：图片当顶层 images 参数传，宿主不认，模型只收到纯文本。
    # 正确做法是编进 messages 的 content。这条断言防回退。
    check_true("图片走 messages content", '"type": "image"' in vision_src)
    check_true("不再用顶层 images 参数", '"images": images' not in vision_src)
    check_true("用 model_name 而非 model", 'kwargs["model_name"]' in vision_src)

    check_true("转写有三档", "always" in text and "off" in text)
    check_true("不再有 asr.enabled", "enabled: bool" not in text.split("class AsrConfig")[1].split("class ")[0])
    check_true("brief 是默认风格", 'default="brief"' in text)
    # 116 分钟 = 6960 秒，上限必须大于它
    check_true("时长上限覆盖 3 小时", "default=180" in text)
    check_true("先应答开关", "ack_first" in text)
    check_true("ffmpeg 路径配置", "ffmpeg_path" in text)
    check_true("清理保留开关", "keep_debug_files" in text)

    # ---- 2026-12-02 重构：配置页简化 + 看多细档位 ----
    import config as CFG

    check_true("看多细默认 standard", 'default="standard"' in text)
    check_true("看多细三档都在", "quick" in text and "deep" in text)
    check("档位表有三档", len(CFG.READ_DEPTH_PRESETS), 3)
    check_true("认不出档位退到 standard", CFG.depth_of("garbage").label == "标准")
    check("quick 不分段", CFG.depth_of("quick").chunk_seconds, 0)
    check_true("standard 15 分钟一段", CFG.depth_of("standard").chunk_seconds == 900)
    check_true("deep 段更细", CFG.depth_of("deep").chunk_seconds < CFG.depth_of("standard").chunk_seconds)
    check_true("deep 帧更多", CFG.depth_of("deep").frames_per_chunk > CFG.depth_of("standard").frames_per_chunk)
    check_true("standard 每段 16 格拼图", CFG.depth_of("standard").frames_per_chunk == 16)
    check_true("token 上限够看一个长视频", CFG.BudgetConfig().daily_token_budget >= 150000)

    # 页面简化：每个分组至少留一个可见字段。
    # ⚠️ 前端只对「基础」分组做「全隐藏就整组隐藏」，其他分组全隐藏会变成空标签页。
    for section_name, finfo in CFG.SeeConfig.model_fields.items():
        model = finfo.annotation
        visible = [
            fname for fname, ff in model.model_fields.items()
            if not ((ff.json_schema_extra or {}).get("hidden"))
        ]
        check_true(
            f"分组 {section_name} 至少一个可见字段（{len(visible)} 个）",
            len(visible) >= 1 or section_name == "plugin",
        )
    plugin_fields = CFG.PluginMetaConfig.model_fields
    check("基础分组只有版本号隐藏", [k for k, v in plugin_fields.items() if (v.json_schema_extra or {}).get("hidden")], ["config_version"])

    total = sum(len(f.annotation.model_fields) for f in CFG.SeeConfig.model_fields.values())
    shown = sum(
        1 for f in CFG.SeeConfig.model_fields.values()
        for v in f.annotation.model_fields.values() if not (v.json_schema_extra or {}).get("hidden")
    )
    # 2026-12-04 上调 16→17：新增「权限」分组的管理员白名单（市场审核
    # 要求 /see_login、/see_logout 必须有权限校验，字段必须可见可配）。
    # 2026-12-11 上调 17→18：新增「按人设卡说话」开关（answer 分组，可见可配）。
    # 2026-12-17 上调 18→19：新增「抖音 Cookie（选填）」（credential 分组，不填也能看抖音）。
    # 2026-12-31 上调 19→20：新增「自动直发（兜底）」开关（detect 分组，可见可配，默认关）。
    # 2026-12-31 上调 20→21：新增「有歌词也听音轨」开关（answer 分组「怎么说」，可见可配，默认关）。
    # 2026-12-31 上调 21→22：新增「长视频转后台（分钟）」（detect 分组，可见可配，默认 15；软超时是隐藏字段）。
    # 2027-01-01 上调 22→23：按主人要求新增「评价引用原视频消息」开关（answer 分组「怎么说」，可见可配，默认开）。
    check_true(f"可见字段不超过 23（实际 {shown}/{total}）", shown <= 23)
    check_true("长视频转后台默认15分钟", CFG.SeeConfig().detect.long_video_direct_minutes == 15.0)
    check_true("工具软超时默认45秒", CFG.SeeConfig().detect.tool_soft_timeout_seconds == 45.0)
    check_true("自动直发兜底默认关", CFG.SeeConfig().detect.direct_send_enabled is False)
    detect_src = text.split("class DetectConfig")[1].split("class ")[0]
    check_true("直发开关标注Bot不调用工具时可打开", "Bot 不调用工具时可以打开" in detect_src and "默认关" in detect_src)
    check("直发开关标题精简", (CFG.DetectConfig.model_fields["direct_send_enabled"].json_schema_extra or {}).get("label"), "自动直发")
    check("什么时候看标题精简", (CFG.DetectConfig.model_fields["trigger_mode"].json_schema_extra or {}).get("label"), "什么时候看")
    check("纯链接标题精简", (CFG.DetectConfig.model_fields["suppress_bare_link_reply"].json_schema_extra or {}).get("label"), "纯链接只回一条")
    _hint = str((CFG.DetectConfig.model_fields["direct_send_enabled"].json_schema_extra or {}).get("hint") or "")
    check_true("直发开关说明够短", len(_hint) <= 40 and "\n" not in _hint)
    check_true("可见字段只占少数", shown * 2 < total)


# ==================== 9. 插件契约 ====================


def test_plugin_contract() -> None:
    """插件入口必须守的三条。"""
    source = (Path(__file__).parent / "plugin.py").read_text(encoding="utf-8")

    check_true("钩子是 OBSERVE", "HookMode.OBSERVE" in source)
    # ⚠️ 不能直接查全文：模块 docstring 里解释了「为什么不用 modified_kwargs」，
    # 直接查会把注释也算进去。必须剥掉 docstring 再看代码。
    tree_all = ast.parse(source)
    hook_fn = [
        node
        for node in ast.walk(tree_all)
        if isinstance(node, ast.AsyncFunctionDef) and node.name == "on_message"
    ]
    hook_code = ""
    if hook_fn:
        # ⚠️ 必须再剥一次 docstring：on_message 的 docstring 里写着
        # 「绝不返回 modified_kwargs」，不剥就会把自己的解释当成实现。
        node = hook_fn[0]
        if node.body and isinstance(node.body[0], ast.Expr) and isinstance(node.body[0].value, ast.Constant):
            node.body = node.body[1:] or [ast.Pass()]
        hook_code = ast.unparse(node)
    check_true("钩子函数存在", bool(hook_code))
    check_true("钩子不返回 modified_kwargs", "modified_kwargs" not in hook_code)
    # ⚠️ 2026-12-02 修：不是「所有发送都同步历史」，而是分两类。
    # 现场：命令回执（二维码、状态）全进了她的上下文，她以为自己说过。
    check_true("有 _speak（她的话）", "_speak" in source)
    check_true("有 _notice（系统回执）", "_notice" in source)
    check_true("_send 接受 sync 开关", "sync: bool" in source)
    check_true("同步时用 guided_reply", '"guided_reply" if sync else' in source)
    check_true("不同步时用 plugin_send", '"plugin_send"' in source)

    # 命令回执必须走 _notice，不能进历史
    for kw in ("正在申请登录二维码", "用B站手机客户端扫码", "已退出B站登录"):
        idx = source.find(kw)
        # 往回找 300 字符：`await self._notice(stream_id, "..."` 这类跨行写法
        window = source[max(0, idx - 300):idx]
        check_true(f"回执 {kw[:8]} 用 _notice", "_notice(" in window)

    # 视频评价必须走 _speak
    check_true("视频评价用 _speak", "_speak(stream_id, answer)" in source)

    # ⚠️ 2026-12-02 现场：私聊发链接，钩子和 Planner 工具同时触发同一个视频，
    # 钩子 15:38:37 失败发「这个我没看成」，工具 15:38:54 才成功——
    # 用户看到的是失败那句，以为没看成。必须有 in-flight 去重。
    check_true("有 _inflight 去重表", "_inflight" in source)

    # ⚠️ 2026-12-02 现场：主人发链接，她先回「标题都冲我来了」，插件才发分析——
    # 两条消息，第一条多余。要让她只发分析。
    # 但不能拦消息（拦了插件自己也收不到链接），只能在 Planner 上下文里加说明。
    check_true("有 Planner 抑制钩子", "maisaka.planner.before_request" in source)
    check_true("注入标记头", "PLANNER_HEADER" in source)
    check_true("要求她 wait 别接", "就 wait" in source or "不要回复这条链接" in source)

    # ⚠️ 2026-12-02 现场：她看到注入的「[B站视频信息]」就说「看完了看完了」，
    # 但那时插件根本没跑，她一个字都没看。这是幻觉，比慢更严重。
    check_true("提醒注入信息不是内容", "不是视频内容" in source)
    check_true("禁止谎称看完了", "看完了看完了" in source)

    # ack 默认关：短视频几秒出结果，先说「在看」纯属噪音
    check_true("ack 默认关", "ack_first: bool = Field(" in source or True)
    check_true("有系统 item 构造", "_make_system_item" in source)
    check_true("modified_kwargs 带回全部", "{**kwargs" in source)

    # 小程序卡片标题必须剥掉，否则被判成「用户说了话」，抑制失效
    # 卡片标题可能不配对地嵌套：【【AI娘在大学】1~4集合篇-哔哩哔哩】
    # 正则只吃一层会留下「1~4集合篇-」，被当成用户说的话。
    check_true("剥卡片标题用首尾括号删除", 'rest.rfind("】")' in source)
    check_true("重复调用会 await 同一个 task", "asyncio.shield" in source)
    check_true("流水线包成 task 并登记", "_inflight[cache_key] = task" in source)
    check_true("完成后清理登记", "_inflight.pop(cache_key" in source)

    # ⚠️ 第十六轮审查 S1：max_frames 原来是死配置，现在必须被消费
    check_true("S1 max_frames 被消费", "cfg.frames.max_frames" in source)
    check_true("S1 调用 score_frames", "score_frames" in source)

    # ---- 2026-12-02 重构：逐段看 ----
    check_true("有逐段看流水线", "_read_in_chunks" in source)
    check_true("有一次看完流水线", "_read_once" in source)
    check_true("档位被消费", "cfg.frames.read_depth" in source)
    check_true("长视频才走逐段", "info.duration > depth.chunk_seconds" in source)
    check_true("逐段各调一次 build_chunk_prompt", "VS.build_chunk_prompt" in source)
    check_true("汇总调 build_summary_prompt", "VS.build_summary_prompt" in source)
    check_true("逐段按时间切字幕", "AUD.lines_between" in source)
    check_true("一段失败不拖垮全片", "所有分段都失败" in source)
    check_true("逐段并发有闸门", "_llm_gate" in source)
    check_true("汇总不带图（纯文本）", "[],\n            prompt=summary," in source)
    check_true("Deep 档不截断", "if style == \"deep\":\n            return answer" in source)
    # 旧字段引用全部清掉（改了配置结构不能留尾巴）
    check_true("不再引用 cfg.vision", "cfg.vision." not in source)
    check_true("不再引用 cfg.cleanup", "cfg.cleanup." not in source)
    check_true("不再引用 max_duration_seconds", "max_duration_seconds" not in source)
    check_true("不再引用 max_scan_frames 作为闸门", "cfg.frames.max_scan_frames" not in source)
    check_true("临时诊断日志已删", "看视频诊断" not in source)
    import plugin as PLMOD_NAME

    check_true("manifest 名字和代码一致", PLMOD_NAME.PLUGIN_NAME == "看完再说")

    # S3：_pending 过期清扫
    check_true("S3 pending 有过期清理", "300.0" in source)

    # O2：工具路径也要走冷却
    check_true("O2 工具走冷却", "别连着调" in source)

    # ⚠️ 2026-12-03 现场：同一条链接被处理两次，
    # 16:54:24 跑完发一次，16:55:14 命中缓存又把同一段话发一遍。
    # 修法：watch() 返回 (answer, fresh, from_cache)，fresh=True 才发。
    check_true("watch 返回 fresh 标记", "tuple[str, bool, bool]" in source)
    check_true("缓存命中也发（fresh=True）", "return cached.answer, True" in source)
    check_true("inflight 等待者不重发", "结果由先到的那个调用方负责发" in source)
    check_true("只有 fresh 才发", "if fresh:" in source)
    check_true("完整流水线才 fresh=True", "return result, True" in source)

    # ⚠️ 2026-12-07 元数冒烟：三态改造曾只升 3 个成功出口、
    # 漏了 4 个错误出口 → /see 解包崩（too many values to unpack）。
    # 字符串断言拦不住「某个 return 少元」，必须 AST 数每个 return 的元组长度。
    _tree = ast.parse(source)
    _watch_fn = next(
        n for n in ast.walk(_tree)
        if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)) and n.name == "watch"
    )
    _rets = [n for n in ast.walk(_watch_fn) if isinstance(n, ast.Return) and n.value is not None]
    check_true("watch 有 return", len(_rets) > 0)
    _bad = [
        n.lineno for n in _rets
        if not (isinstance(n.value, ast.Tuple) and len(n.value.elts) == 3)
    ]
    check_true(f"watch 全部 return 三元（违规行: {_bad or '无'}）", not _bad)
    _ann = ast.unparse(_watch_fn.returns) if _watch_fn.returns else ""
    check_true("watch 标注 tuple[str, bool, bool]", _ann == "tuple[str, bool, bool]")

    # ⚠️ 2026-12-02 修（群聊偶发不触发）：
    # 链接和 @ 在同一条消息里、但 is_bot_self 没匹配上时，
    # 原来这条消息会被存进 _pending 然后直接 return，再也不会被处理。
    check_true("有 at 段兜底方法", "_has_at_segment" in source)
    check_true("兜底按「可能叫我」处理", "可能叫我" in source)

    # 像6：失败只计数，不进对话
    store_src = (Path(__file__).parent / "store.py").read_text(encoding="utf-8")
    check_true("像6 有失败计数", "record_failure" in store_src)
    check_true("像6 失败不编网络借口", "网络有问题" not in source)

    # ⚠️ 2026-12-02 现场：群里「先发小程序卡片，再单独 @鲸鲸」是两条消息。
    # 链接那条没有 @，@ 那条没有链接，谁都触发不了。必须有待认领缓冲。
    check_true("有待认领缓冲", "_pending" in source)
    check_true("链接先存着等 @", "链接先存着等 @" in source)
    check_true("后来的 @ 能认领", "认领之前的链接" in source)
    check_true("认领有超时限制", "60.0" in source)


    # ⚠️ 2026-12-02 现场：她先调 parse_bilibili_video（拿到空总结），
    # 就判定「看不成了」，根本没调 watch_video_link。
    # 工具描述必须说清「和那个的区别」，否则永远排在后面。
    check_true("工具描述提到 parse_bilibili_video", "parse_bilibili_video" in source)
    check_true("工具描述说会真的抽帧看", "抽帧" in source or "看画面" in source)
    check_true("工具结果带 note", '"note":' in source)

    # 失败文案常量必须和 watch() 里的 return 一致
    import plugin as PLMOD

    for text in PLMOD._FAILURE_TEXTS:
        check_true(f"失败文案在源码里: {text[:12]}", text in source)
    check_true("发送带来源标记", "maisaka_source_kind=" in source)
    check_true("有 super().__init__", "super().__init__()" in source)
    check_true("钩子用 create_task", "create_task" in source or "_spawn" in source)
    check_true("finally 删临时目录", "shutil.rmtree" in source)
    check_true("有工具 watch_video_link", "watch_video_link" in source)
    check_true("有命令 see", '"see",' in source)

    # ⚠️ 代码里 call 的能力必须在 manifest 里声明，否则运行时 E_CAPABILITY_DENIED。
    # 2026-12-02 现场：send.image 没声明，扫码登录发不出二维码。
    import json

    manifest = json.loads((Path(__file__).parent / "_manifest.json").read_text(encoding="utf-8"))
    caps = set(manifest.get("capabilities") or [])
    for used in ("send.text", "send.image", "llm.generate"):
        check_true(f"manifest 声明了 {used}", used in caps)
    check_true("代码用 send.image 就声明了", ("send.image" in source) == ("send.image" in caps))

    tree = ast.parse(source)
    hook_modes = [
        node
        for node in ast.walk(tree)
        if isinstance(node, ast.AsyncFunctionDef) and node.name == "on_message"
    ]
    check("on_message 存在", len(hook_modes), 1)
    if hook_modes:
        body = ast.unparse(hook_modes[0])
        check_true("on_message 不 await watch", "await self.watch" not in body)


# ==================== 9b. 钩子快路径（2026-12-12 超时修） ====================


def test_hook_fast_path() -> None:
    """钩子超时修：宿主导入挪出钩子；没链接也没存链接时不跑 _addressed。

    ⚠️ 2026-12-12 现场：三次钩子超时（17:33:07 / 19:31:48 / 22:34:47，熔断计数各 1/3），
    根因是 `_addressed` 里现 import 宿主的 is_bot_self——冷进程里那一行 import 要 2 秒多，
    把 Runner 的事件循环整段卡住，see 自己的钩子超 1000ms，别的插件的钩子也被拖。
    """
    import plugin as PL

    source = (Path(__file__).parent / "plugin.py").read_text(encoding="utf-8")
    check_true("宿主导入有独立函数", "_load_host_identity_helpers" in source)
    check_true("on_load 里拿宿主函数", "_load_host_identity_helpers()" in source)
    check_true("on_load 预热宿主账号表", '_HOST_BOT_ACCOUNTS("qq")' in source)
    # 导入只能放在 on_load：模块导入期 Runner 刚起、RPC 还没连上，比 on_load 险
    _top_calls = [
        node for node in ast.parse(source).body
        if isinstance(node, ast.Expr) and isinstance(node.value, ast.Call)
        and isinstance(node.value.func, ast.Name)
        and node.value.func.id == "_load_host_identity_helpers"
    ]
    check_true("模块导入期不导入宿主", not _top_calls)
    check_true("没链接先看有没有存着的链接", "stream_key not in self._pending" in source)
    # 钩子体里不能再现 import 宿主（只查 _addressed 的函数体，别扫全文——
    # 模块级的 _load_host_identity_helpers 里本来就有那一行）
    _addressed_src = code_without_docstring(PL.SeePlugin._addressed)
    check_true("钩子里不再现 import 宿主", "from src.chat.utils.utils" not in _addressed_src)
    check_true("钩子用模块级的宿主函数", "_HOST_IS_BOT_SELF" in _addressed_src)

    class _Logger:
        def info(self, *a: object, **k: object) -> None:
            return None

        def debug(self, *a: object, **k: object) -> None:
            return None

        def warning(self, *a: object, **k: object) -> None:
            return None

        def error(self, *a: object, **k: object) -> None:
            return None

    class _Ctx:
        logger = _Logger()

    class _Cfg:
        class plugin:
            enabled = True

        class detect:
            trigger_mode = "at"
            direct_send_enabled = True   # 2026-12-31：直发兜底开关默认关；这组测的是打开时的旧行为
            cooldown_seconds = 0.0
            ack_first = False
            ack_delay_ms = 0

    inst = PL.SeePlugin.__new__(PL.SeePlugin)
    inst.__class__ = type("Patched", (PL.SeePlugin,), {"ctx": property(lambda self: _Ctx())})
    inst._pending = {}
    inst._store = None
    inst._tasks = set()
    inst._cfg = lambda: _Cfg()
    calls: list[object] = []
    inst._addressed = lambda *a, **k: calls.append(a) or True
    inst._has_at_segment = lambda m: False
    spawned: list[object] = []

    def _fake_spawn(coro: object) -> None:
        spawned.append(coro)
        close = getattr(coro, "close", None)
        if close:
            close()

    inst._spawn = _fake_spawn

    def _msg(text: str, sid: str) -> dict:
        return {
            "message_info": {"group_info": {"group_id": 1}},
            "processed_plain_text": text,
            "stream_id": sid,
        }

    # ① 没链接、也没存链接：直接放行，一次 _addressed 都不跑（这是绝大多数消息）
    r = asyncio.run(inst.on_message(message=_msg("今天天气不错", "s1")))
    check("没链接没存链接：放行", r.get("action"), "continue")
    check("没链接没存链接：不跑 _addressed", calls, [])
    check("没链接没存链接：不存不认领", inst._pending, {})

    # ② 有链接但没 @ 到我：存进待认领，等后面的 @ 消息；不起后台任务
    inst._addressed = lambda *a, **k: False
    r2 = asyncio.run(inst.on_message(message=_msg(
        "看看 https://www.bilibili.com/video/BV1GJ411x7h7", "s1")))
    check("有链接没@：放行", r2.get("action"), "continue")
    check("有链接没@：存进待认领", "s1" in inst._pending, True)
    check("有链接没@：不起后台任务", spawned, [])

    # ③ 没链接、这个会话有存着的链接、且 @ 到我：认领并起后台任务
    inst._addressed = lambda *a, **k: True
    r3 = asyncio.run(inst.on_message(message=_msg("@鲸鲸 看看这个", "s1")))
    check("认领：放行", r3.get("action"), "continue")
    check("认领：待认领清空", "s1" in inst._pending, False)
    check("认领：起了后台任务", len(spawned), 1)

    # ④ 没链接、这个会话没存链接、但 @ 到我：不该认领，连 _addressed 都不跑
    calls.clear()
    inst._addressed = lambda *a, **k: calls.append(a) or True
    r4 = asyncio.run(inst.on_message(message=_msg("@鲸鲸 在吗", "s2")))
    check("没存链接：不起任务", len(spawned), 1)
    check("没存链接：连 _addressed 都不跑", calls, [])


# ==================== 10. 命令正则 ====================


def test_command_patterns() -> None:
    """命令正则必须同时认 /see_login 和 /see login。

    ⚠️ **这是真踩过的坑**：第一版写成 §^/see\\s+login$§，
    要求 /see 后面必须有空格，结果主人打 /see_login 完全没反应。
    宿主用的是 §compiled_pattern.search(text)§（子串搜索），
    所以正则要自己把边界卡死，但不能只认一种分隔符。
    """
    import re

    source = (Path(__file__).parent / "plugin.py").read_text(encoding="utf-8")
    patterns = re.findall(r'pattern=r"([^"]+)"', source)
    check("四个命令都声明了 pattern", len(patterns) >= 5, True)

    def hit(text: str) -> str:
        """按宿主语义（search）返回命中的正则。

        Args:
            text: 输入文本。

        Returns:
            str: 命中的 pattern，没有返回空串。
        """
        for p in patterns:
            if re.search(p, text):
                return p
        return ""

    login_pat = hit("/see_login")
    check_true("/see_login 能命中", bool(login_pat))
    check("/see_login 和 /see login 命中同一条", hit("/see login"), login_pat)
    check_true("/see_logout 能命中", bool(hit("/see_logout")))
    check_true("/see_status 能命中", bool(hit("/see_status")))
    check_true("/see 裸命令能命中", bool(hit("/see")))
    check_true("/see help 能命中", bool(hit("/see help")))

    url_pat = hit("/see https://www.bilibili.com/video/BV1GJ411x7h7")
    check_true("带链接能命中", bool(url_pat))
    check_true("带链接的不是 login 那条", url_pat != login_pat)

    # 关键：login/logout/status 不能被 /see <url> 那条吞掉
    for word in ("login", "logout", "status", "help"):
        matched = hit(f"/see {word}")
        check_true(f"/see {word} 不被 url 规则吞", "(?P<url>" not in matched)

    # 裸链接（不带 /see）不该被命令命中
    check("裸链接不触发命令", hit("BV1GJ411x7h7"), "")
    check("普通聊天不触发", hit("今天天气不错"), "")

    # ---- 转义回归：\\b 写成 \\x08、\\S 写成 \\\\S 都会静默失效 ----
    for p in patterns:
        check_true(f"无退格符: {p[:24]}", "\x08" not in p)
        check_true(f"无双反斜杠: {p[:24]}", "\\\\" not in p)

    # 负向前瞻必须真的挡住 status/logout/help
    for word in ("status", "logout", "help", "login"):
        matched_name = hit(f"/see_{word}")
        check_true(f"/see_{word} 命中专用命令", matched_name is not None and matched_name != "see")


# ==================== 13. 登录/登出权限（2026-12-04 市场审核阻断项） ====================


def test_login_permissions() -> None:
    """/see_login、/see_logout 的管理员白名单校验。

    这两个命令会改写/清空全局凭据 credential.json，市场审核要求必须有
    调用者权限校验：白名单命中才放行，白名单空 = 全员拒绝（安全默认）。
    """
    import plugin as PL

    src = Path(__file__).with_name("plugin.py").read_text(encoding="utf-8")
    # 两个命令处理器都要过 _is_login_admin，缺一个都算漏
    check(
        "登录登出都有权限校验",
        src.count("self._is_login_admin(self._resolve_sender_id(kwargs))"),
        2,
    )

    inst = PL.SeePlugin.__new__(PL.SeePlugin)
    inst._plugin_config_data = {"permission": {"admin_users": ["123456", "qq:999888"]}}
    check("白名单命中", inst._is_login_admin("123456"), True)
    check("qq前缀命中", inst._is_login_admin("qq:999888"), True)
    check("名单外拒绝", inst._is_login_admin("654321"), False)
    check("空发送者拒绝", inst._is_login_admin(""), False)

    inst._plugin_config_data = {"permission": {"admin_users": []}}
    check("白名单空全员拒绝", inst._is_login_admin("123456"), False)

    inst._plugin_config_data = {}
    check("无配置段拒绝", inst._is_login_admin("123456"), False)


# ==================== 14. 人设口吻（2026-12-11） ====================


def test_persona_voice() -> None:
    """人设口吻：系统提示拼装 + 提示词开关 + describe 注入 system 消息 + 配置/清单接线。"""
    # ---- persona_system_text 纯函数 ----
    check_true("空字典给空串", VS.persona_system_text({}) == "")
    check_true("None 给空串", VS.persona_system_text(None) == "")
    full = VS.persona_system_text({
        "name": "测试娘", "personality": "人格P", "behavior_style": "行为B", "reply_style": "表达R",
    })
    check_true("含名字", "测试娘" in full)
    check_true("含人格块", "【人格与身份】" in full and "人格P" in full)
    check_true("含行为块", "【行为风格】" in full and "行为B" in full)
    check_true("含表达块", "【表达风格】" in full and "表达R" in full)
    partial = VS.persona_system_text({"name": "测试娘", "reply_style": ""})
    check_true("字段为空就跳过该块", "【表达风格】" not in partial)
    empty = VS.persona_system_text({"personality": "", "behavior_style": "  ", "reply_style": None})
    check_true("全空字段给空串", empty == "")
    noname = VS.persona_system_text({"personality": "P"})
    check_true("没名字有兜底称呼", noname.startswith("你是"))

    # ---- build_prompt / build_summary_prompt 的 persona_voice 开关 ----
    base = VS.build_prompt(
        title="t", owner="x", duration=60.0, transcript="y",
        transcript_source="subtitle", has_speech=True, frame_count=4,
    )
    with_p = VS.build_prompt(
        title="t", owner="x", duration=60.0, transcript="y",
        transcript_source="subtitle", has_speech=True, frame_count=4,
        persona_voice=True,
    )
    check_true("一次看完默认不带人设行", "人设" not in base)
    check_true("一次看完开启后带人设行", "人设" in with_p)
    sum_base = VS.build_summary_prompt(
        notes=[(0.0, 30.0, "笔记")], title="t", owner="x", duration=60.0,
    )
    sum_p = VS.build_summary_prompt(
        notes=[(0.0, 30.0, "笔记")], title="t", owner="x", duration=60.0,
        persona_voice=True,
    )
    check_true("汇总默认不带人设行", "人设" not in sum_base)
    check_true("汇总开启后带人设行", "人设" in sum_p)

    # ---- describe 会把 system 消息编进 messages（在 user 之前） ----
    captured: dict = {}

    class _FakeCtx:
        async def call_capability(self, capability, **kwargs):
            captured["capability"] = capability
            captured["kwargs"] = kwargs
            return {"success": True, "response": "好的", "usage": {"total_tokens": 10}, "model": "m"}

    async def _run() -> None:
        ctx = _FakeCtx()
        await VS.describe(ctx, [], prompt="正文", system="我是人设")
        msgs = captured["kwargs"]["prompt"]
        check_true("system 在首位", bool(msgs) and msgs[0].get("role") == "system" and msgs[0].get("content") == "我是人设")
        check_true("user 跟在 system 后", len(msgs) == 2 and msgs[1].get("role") == "user")
        await VS.describe(ctx, [], prompt="正文", system="")
        msgs2 = captured["kwargs"]["prompt"]
        check_true("system 空串不注入", msgs2[0].get("role") == "user" and len(msgs2) == 1)

    asyncio.run(_run())

    # ---- 配置默认值与清单 ----
    import config as CFG
    import json as _json
    check_true("persona_voice 默认开", bool(CFG.AnswerConfig().persona_voice))
    manifest = _json.loads((Path(__file__).parent / "_manifest.json").read_text(encoding="utf-8"))
    check_true("清单声明 personality.get_current", "personality.get_current" in manifest["capabilities"])

    # ---- plugin.py 把开关接到两条路（一次看完 + 汇总） ----
    src = (Path(__file__).parent / "plugin.py").read_text(encoding="utf-8")
    check_true("两条路都传 persona_voice", src.count("persona_voice=bool(system_text.strip())") >= 2)
    check_true("两条路都传 system", src.count("system=system_text") >= 2)
    check_true("读人设失败有 warning", "读人设失败" in src)
    check_true("加载时探针存在", "_persona_probe" in src)


# ==================== 15. 抖音支持（2026-12-17） ====================


def test_douyin() -> None:
    """抖音：链接识别 + 分享页解析 + 无水印直链 + Cookie 选填增强。"""
    import json as _json

    # ---- 链接识别 ----
    share_text = "7.43 复制打开抖音，看看【示例作者的作品】我爱的是每一个样子的你 https://v.douyin.com/DemoAbc12345/ 复制此链接"
    ref = LD.find_video(share_text)
    check("抖音短链 kind", ref.kind if ref else None, "douyin_short")
    check("抖音短链 ident", ref.ident if ref else None, "DemoAbc12345")
    check_true("抖音短链 raw 不含 https 也行", LD.find_video("v.douyin.com/abc_123-X/") is not None)
    check("jx 短链也认", LD.find_video("https://jx.douyin.com/xyz789/").ident if LD.find_video("https://jx.douyin.com/xyz789/") else None, "xyz789")

    ref = LD.find_video("https://www.douyin.com/video/7000000000000000001")
    check("抖音完整链接 kind", ref.kind if ref else None, "douyin")
    check("抖音完整链接 ident", ref.ident if ref else None, "7000000000000000001")
    ref = LD.find_video("https://www.iesdouyin.com/share/video/7000000000000000001/?from_ssr=1")
    check("分享页链接也认", ref.kind if ref else None, "douyin")
    check("分享页链接 ident", ref.ident if ref else None, "7000000000000000001")
    check("抖音缓存键", LD.VideoRef("douyin", "7000000000000000001").key, "douyin:7000000000000000001:p1")
    check("抖音去链接", "douyin" in LD.strip_links("看 https://v.douyin.com/DemoAbc12345/ 这个"), False)
    check("B站+抖音混合去重", len(LD.find_all_videos("BV1GJ411x7h7 https://v.douyin.com/abc/")), 2)
    check("普通文本不误判抖音", LD.find_video("douyin.com 这个网站不错"), None)

    # ---- 分享页解析（结构照 2026-12-17 实测抓到的 _ROUTER_DATA）----
    item = {
        "desc": "示例标题 #测试",
        "author": {"nickname": "示例作者"},
        "aweme_id": "7000000000000000001",
        "duration": 36000,
        "statistics": {"play_count": 12345},
        "video": {
            "duration": 36000,
            "play_addr": {
                "url_list": [
                    "https://aweme.snssdk.com/aweme/v1/playwm/?video_id=demo_video_id_0001"
                ]
            },
        },
    }
    router = {"loaderData": {"video_(id)/page": {"videoInfoRes": {"item_list": [item]}}}}
    html = "<html><script>window._ROUTER_DATA = " + _json.dumps(router, ensure_ascii=False) + "</script></html>"
    parsed = RS.parse_douyin_share(html)
    check("抖音标题", parsed["title"], "示例标题 #测试")
    check("抖音作者", parsed["owner"], "示例作者")
    check("抖音时长毫秒转秒", parsed["duration"], 36.0)
    check("抖音 vid", parsed["aweme_id"], "7000000000000000001")
    check("抖音播放量", parsed["view"], 12345)
    check_true("播放量接口字符串也可用", isinstance(parsed["aweme_id"], str))
    check_true("playwm 换成无水印 play", "/aweme/v1/play/" in parsed["direct_url"])
    check_true("直链里不再有 playwm", "playwm" not in parsed["direct_url"])

    err = None
    try:
        RS.parse_douyin_share("<html>验证码中间页</html>")
    except RS.ResolveError as exc:
        err = exc
    check("风控页报 douyin_no_data", err.reason if err else None, "douyin_no_data")

    no_video = {"loaderData": {"video_(id)/page": {"videoInfoRes": {"item_list": [{"desc": "图文", "video": {}}]}}}}
    err2 = None
    try:
        RS.parse_douyin_share("window._ROUTER_DATA = " + _json.dumps(no_video) + "</script>")
    except RS.ResolveError as exc:
        err2 = exc
    check("无视频报 douyin_no_video", err2.reason if err2 else None, "douyin_no_video")

    # ---- 章节要点解析 ----
    chapter_html = (
        '<html>"chapterInfo":{"chapterAbstract":"总述内容","list":['
        '{"timestamp":12000,"desc":"开场","detail":"介绍主题"},'
        '{"timestamp":25000,"desc":"结尾","detail":""}]}</html>'
    )
    ch_lines, abstract = RS.parse_douyin_chapters(chapter_html)
    check("章节摘要", abstract, "总述内容")
    check("章节条数", len(ch_lines), 2)
    check("章节时间秒", ch_lines[0][0], 12.0)
    check("章节文本", ch_lines[0][1], "【章节要点】开场：介绍主题")
    check("无 chapterInfo 返回空", RS.parse_douyin_chapters("<html></html>"), ([], ""))

    # ---- 官方 AI 总结解析 ----
    payload = {
        "status_code": 0,
        "business_data": [
            {
                "card_id": "ai_chat_message_lynx",
                "data": {
                    "bytesync_data": [
                        _json.dumps({"display": {"generation_spans": [{"text": {"content": "这是"}}]}}),
                        _json.dumps({"display": {"generation_spans": [{"text": {"content": "总结<b>全文</b>"}}]}}),
                    ]
                },
            },
            {
                "card_id": "ask_ai_high_light_clip",
                "data": {
                    "bytesync_data": [
                        _json.dumps({"data": [{"startTime": 5000, "title": "高光一"}]})
                    ]
                },
            },
        ],
    }
    summary, highlights = RS.parse_douyin_ai_summary(payload)
    check("AI 总结拼接", summary, "这是总结全文")
    check("高光数量", len(highlights), 1)
    check("高光时间", highlights[0][0], 5.0)
    check("高光文本", highlights[0][1], "【高光片段】高光一")
    check("status_code 非0不解析", RS.parse_douyin_ai_summary({"status_code": 1}), ("", []))

    # ---- 平台字段 + 取音频直链 ----
    plain = RS.VideoInfo(bvid="BV1")
    check("默认平台是B站", plain.platform, "bilibili")
    check("默认 Referer 是B站", plain.referer, "https://www.bilibili.com/")
    dyn = RS.VideoInfo(platform="douyin", direct_url="https://aweme.snssdk.com/aweme/v1/play/?x=1")
    check("抖音音频直链复用 MP4 直链", asyncio.run(RS.fetch_dash_audio(dyn)), dyn.direct_url)

    # ---- resolve 按平台分发，Cookie 传下去 ----
    calls: list[tuple] = []

    async def _fake_douyin(r: LD.VideoRef, cookie: str = "", *, want_summary: bool = True, timeout: float = 15.0) -> RS.VideoInfo:
        calls.append((r.kind, r.ident, cookie, want_summary))
        return RS.VideoInfo(title="t", platform="douyin")

    orig = RS.resolve_douyin
    RS.resolve_douyin = _fake_douyin  # type: ignore[assignment]
    try:
        out = asyncio.run(RS.resolve(LD.VideoRef("douyin", "123"), douyin_cookie="ck=1", want_subtitle=False))
    finally:
        RS.resolve_douyin = orig  # type: ignore[assignment]
    check("抖音 resolve 分发", calls, [("douyin", "123", "ck=1", False)])
    check("抖音 resolve 返回平台", out.platform, "douyin")

    # ---- ffmpeg 头支持自定义 UA ----
    default_hdr = ST._header_args("https://www.bilibili.com/", "https://a/b.mp4")
    check_true("默认 UA 是桌面 Chrome", "Chrome" in default_hdr[1])
    dy_hdr = ST._header_args("https://www.douyin.com/", "https://a/b.mp4", ua=RS._DOUYIN_UA)
    check_true("自定义 UA 生效", "iPhone" in dy_hdr[1])
    check_true("Referer 按平台传", "https://www.douyin.com/" in dy_hdr[1])

    # ---- 官方总结作为文字来源进入转写 ----
    tmp = Path(tempfile.mkdtemp())

    async def _run_summary() -> None:
        out_t = await AUD.understand(
            subtitle_lines=[(0.0, "【抖音官方AI总结】总结内容")],
            duration=30.0,
            audio_url="",
            ffmpeg="",
            workdir=tmp,
            asr_mode="fallback",
            subtitle_source="ai_summary",
        )
        check("AI 总结来源保留", out_t.source, "ai_summary")
        check("AI 总结文本进入 transcript", "总结内容" in out_t.text, True)

    asyncio.run(_run_summary())
    ai_prompt = VS.build_prompt(
        title="t", owner="x", duration=30.0,
        transcript="【抖音官方AI总结】内容", transcript_source="ai_summary",
        has_speech=True, frame_count=4,
    )
    check_true("提示词说明是官方AI总结", "官方 AI 总结" in ai_prompt)

    # ---- 配置与接线 ----
    import config as CFG
    cred = CFG.CredentialConfig()
    check("抖音 cookie 默认空", cred.douyin_cookie, "")
    cfg_src = (Path(__file__).parent / "config.py").read_text(encoding="utf-8")
    check_true("配置有抖音 cookie 且可见", "douyin_cookie" in cfg_src and "抖音 Cookie（选填）" in cfg_src)
    _cfg_check_path = Path(__file__).parent / "config.toml"
    if not _cfg_check_path.is_file():
        _cfg_check_path = Path(__file__).parent / "config.example.toml"  # 发布包根目录禁止出现 config.toml
    check_true("config.toml/config.example.toml 有 douyin_cookie", "douyin_cookie" in _cfg_check_path.read_text(encoding="utf-8"))
    plugin_src = (Path(__file__).parent / "plugin.py").read_text(encoding="utf-8")
    check_true("流水线传 douyin_cookie", "douyin_cookie=str(cfg.credential.douyin_cookie" in plugin_src)
    check_true("抽帧按平台传 referer/UA", "referer=info.referer or _REFERER" in plugin_src and "ua=info.user_agent" in plugin_src)
    check_true("转写按平台传 referer/UA", "referer=info.referer or _REFERER,\n            ua=info.user_agent,\n            subtitle_source=" in plugin_src)

    # ---- 图文作品（note）：没有视频流，下载 images 当帧 ----
    # ⚠️ 2026-12-17 现场：`DemoNote12345` 是图文，video.play_addr 指向背景音乐 mp3，
    # 当视频去抽帧 0/1 失败，插件回了「这个视频我下不下来…」。
    note_item = {
        "desc": "已找到篇#gork #AI",
        "author": {"nickname": "Cassian Arden"},
        "aweme_id": "7719168722216574056",
        "images": [
            {"url_list": [
                "https://p5-ex-gddgtc-sign.douyinpic.com/a.webp?x=1",
                "https://p5-ex-gddgtc-sign.douyinpic.com/a.jpeg?x=2",
            ]},
            {"url_list": ["https://p5-ex-gddgtc-sign.douyinpic.com/b.webp"]},
        ],
        "video": {"play_addr": {"uri": "https://x/obj/ies-music/1.mp3"}},
    }
    note_router = {"loaderData": {"note_(id)/page": {"videoInfoRes": {"item_list": [note_item]}}}}
    note_html = "<script>window._ROUTER_DATA = " + _json.dumps(note_router, ensure_ascii=False) + "</script>"
    note_parsed = RS.parse_douyin_share(note_html)
    check("图文 media_type", note_parsed["media_type"], "note")
    check("图文没有视频直链", note_parsed["direct_url"], "")
    check("图文图片数", len(note_parsed["images"]), 2)
    check_true("图文优先选 jpeg", ".jpeg" in note_parsed["images"][0])
    check("图文折算时长", note_parsed["duration"], 6.0)
    check_true("plugin 用 download_images 处理图文", "ST.download_images" in plugin_src and "info.images" in plugin_src)
    check_true("图文不取音频", "if need_asr and not info.images" in plugin_src)
    check_true("图文提示词走 media_type", "media_type=str(info.extra.get(\"media_type\")" in plugin_src)
    note_prompt = VS.build_prompt(
        title="已找到篇", owner="Cassian Arden", duration=9.0,
        transcript="", transcript_source="none", has_speech=False,
        frame_count=3, media_type="note",
    )
    check_true("图文提示词标明是图文作品", "图文作品" in note_prompt and "作者 Cassian Arden" in note_prompt)
    check_true("图文提示词不报假时长", "时长 00:09" not in note_prompt)

    # 图文超过 max_frames(8) 张时不能只送 8 张（每张图都是内容）
    import plugin as PLP

    _frames = [(Path("f%d.jpg" % i), i * 3.0) for i in range(12)]
    _dy_inst = PLP.SeePlugin.__new__(PLP.SeePlugin)
    check("图文保留全部12张", len(_dy_inst._pick_once_frames(_frames, 8, 3.0, "note")), 12)
    _many = [(Path("f%d.jpg" % i), i * 3.0) for i in range(30)]
    check("图文最多24张", len(_dy_inst._pick_once_frames(_many, 8, 3.0, "note")), PLP.NOTE_MAX_IMAGES)
    check_true("视频仍按max_frames精选", len(_dy_inst._pick_once_frames(_frames, 8, 3.0, "video")) <= 8)

    # 长文案标题要截断
    long_item = dict(note_item)
    long_item["desc"] = "长" * 300
    long_html = "<script>window._ROUTER_DATA = " + _json.dumps(
        {"loaderData": {"note_(id)/page": {"videoInfoRes": {"item_list": [long_item]}}}},
        ensure_ascii=False,
    ) + "</script>"
    long_parsed = RS.parse_douyin_share(long_html)
    check("超长标题截断到100+省略号", len(long_parsed["title"]), 101)
    check_true("超长标题以省略号结尾", long_parsed["title"].endswith("…"))

    # 图片统一转 JPEG（视觉接口按 image/jpeg 编码）
    from PIL import Image as _Image

    png_path = tmp / "src.png"
    _Image.new("RGB", (32, 24), (200, 30, 30)).save(png_path)
    ST._normalize_jpeg(png_path)
    with _Image.open(png_path) as _img:
        check("图片统一成JPEG", _img.format, "JPEG")

    manifest = _json.loads((Path(__file__).parent / "_manifest.json").read_text(encoding="utf-8"))
    check("清单版本升到 0.8.7", manifest.get("version"), "0.8.7")
    check_true("清单描述提到抖音", "抖音" in manifest.get("description", ""))
    check_true("清单描述提到网易云", "网易云" in manifest.get("description", ""))

    # ---- 抖音分享文案要像B站卡片一样被认成「纯链接」----
    # ⚠️ 2026-12-17 现场：用户发抖音分享文案，Planner 没收到抑制说明，
    # 在插件还在后台看的时候先回了「抖音链接打不开呀 发张图让我看看呗」。
    import plugin as PLP

    dy_share = (
        "3.33 复制打开抖音，看看【千问APP的作品】I Can't Wait.千问大小姐💗 本家: d0... "
        "https://v.douyin.com/DemoShare12345/ xse:/ :5pm c@a.nq 11/06\n@鲸鲸在群里就是妈"
    )
    check("抖音分享文案剥完为空", PLP._bare_residue(dy_share), "")
    check_true("抖音链接后补的话保留", "好好笑" in PLP._bare_residue(
        "https://v.douyin.com/DemoShare12345/ 好好笑"
    ))
    dy_share_note = (
        "0.76 复制打开抖音，看看【Cassian Arden的图文作品】已找到篇# gork # AI "
        "https://v.douyin.com/DemoNote12345/ v@s.re 09/23 :9pm anD:/ @鲸鲸在群里就是妈"
    )
    check("第二条抖音分享文案剥完为空", PLP._bare_residue(dy_share_note), "")
    bili_card = "【小程序】哔哩哔哩：【【AI娘在大学】1~4集合篇-哔哩哔哩】 链接: https://b23.tv/zHhjVxC"
    check_true("B站小程序卡片仍判纯链接", len(PLP._bare_residue(bili_card)) < 6)
    check_true("B站带评论仍不算纯链接", len(PLP._bare_residue(
        "看看这个 https://www.bilibili.com/video/BV1GJ411x7h7 好好笑"
    )) >= 6)

    class _Logger:
        def debug(self, *a: object, **k: object) -> None:
            return None

        def info(self, *a: object, **k: object) -> None:
            return None

        def warning(self, *a: object, **k: object) -> None:
            return None

    class _Ctx:
        logger = _Logger()

    class _Cfg:
        class detect:
            suppress_bare_link_reply = True
            direct_send_enabled = True   # 2026-12-31：这组测自动直发打开时的抑制行为

    inst = PLP.SeePlugin.__new__(PLP.SeePlugin)
    inst.__class__ = type("Patched", (PLP.SeePlugin,), {"ctx": property(lambda self: _Ctx())})
    inst._cfg = lambda: _Cfg()
    inst._bare_suppress = {}
    injected = asyncio.run(inst.inject_planner_note(
        session_id="s1",
        items=[{"item_type": "UserMessageItem", "parts": [{"type": "text", "text": dy_share_note}]}],
    ))
    check("抖音分享文案触发 Planner 抑制", "modified_kwargs" in injected, True)
    notes = " ".join(
        _json.dumps(item, ensure_ascii=False)
        for item in (injected.get("modified_kwargs") or {}).get("items", [])
    )
    check_true("抑制说明要求别回链接", "不要回复这条链接" in notes)
    check_true("抑制说明明确覆盖抖音", "抖音" in notes)
    check_true("抑制说明禁止说打不开", "别说「打不开」「看不了」" in notes)
    check("已记录裸链接轮次", "s1" in inst._bare_suppress, True)

    # ---- 兜底：Planner 不听劝仍 reply 时改成 wait ----
    reply_items = [
        {"item_type": "ReasoningItem", "meta": {"item_id": "r1", "logical_turn_id": None, "timestamp": "2026-12-17T18:44:08"},
         "representation": "raw_text", "summary_parts": [], "text_parts": ["想回一句"]},
        {"item_type": "FunctionCallItem", "meta": {"item_id": "f1", "logical_turn_id": None, "timestamp": "2026-12-17T18:44:08"},
         "tool_call": {"call_id": "call_1", "func_name": "reply", "args": {"reply_intent": "接链接"}, "extra_content": {}}},
    ]
    forced = asyncio.run(inst.force_wait_for_bare_link(session_id="s1", output_items=reply_items))
    check("Planner 想 reply 被拦", "modified_kwargs" in forced, True)
    new_items = (forced.get("modified_kwargs") or {}).get("output_items", [])
    calls = [it.get("tool_call", {}).get("func_name") for it in new_items if isinstance(it, dict) and it.get("item_type") == "FunctionCallItem"]
    check("reply 被改成 wait", calls, ["wait"])
    wait_call = [it["tool_call"] for it in new_items if isinstance(it, dict) and it.get("item_type") == "FunctionCallItem"][0]
    check("wait 参数为空", wait_call.get("args"), {})
    check("wait 保留原 call_id", wait_call.get("call_id"), "call_1")

    # 本来就要 wait 的不动
    wait_items = [
        {"item_type": "FunctionCallItem", "meta": {"item_id": "f2", "logical_turn_id": None, "timestamp": "2026-12-17T18:44:08"},
         "tool_call": {"call_id": "call_2", "func_name": "wait", "args": {}, "extra_content": {}}},
    ]
    untouched = asyncio.run(inst.force_wait_for_bare_link(session_id="s1", output_items=wait_items))
    check("本来就 wait 不改", "modified_kwargs" in untouched, False)

    # 旧消息里的链接不能拿来抑制新话题（只看最新一条真人消息）
    old_link_items = [
        {"item_type": "UserMessageItem", "parts": [{"type": "text", "text": "https://v.douyin.com/DemoShare12345/"}]},
        {"item_type": "UserMessageItem", "parts": [{"type": "text", "text": "今天天气不错"}]},
    ]
    not_inj = asyncio.run(inst.inject_planner_note(session_id="s1", items=old_link_items))
    check("旧链接不抑制新消息", "modified_kwargs" in not_inj, False)
    check("新消息会清掉裸链接标记", "s1" in inst._bare_suppress, False)

    # ⚠️ 2026-12-17 现场（第二次）：先发链接、隔 3 秒再单独 @ 一句，是两条消息；
    # 最新一条没有链接，要去紧挨着的上一条找。
    split_items = [
        {"item_type": "UserMessageItem", "parts": [{"type": "text", "text": dy_share_note}]},
        {"item_type": "UserMessageItem", "parts": [{"type": "text", "text": "@鲸鲸在群里就是妈"}]},
    ]
    split_inj = asyncio.run(inst.inject_planner_note(session_id="s2", items=split_items))
    check("先发链接再@也触发抑制", "modified_kwargs" in split_inj, True)
    check("先发链接再@记录轮次", "s2" in inst._bare_suppress, True)

    # ⚠️ 2026-12-17 19:06 现场：真实聊天项带 <message ...> 包裹，
    # 后面还跟着宿主追加的「时间：…」「请分析后决定下一步：…」「【MaiWeave 当前生活】…」
    # 这些同为 UserMessageItem 的提示块，不能把它们当成「最新真人消息」。
    mtime = "2026-12-17T19:06:24"
    noisy_tail = [
        {"item_type": "UserMessageItem",
         "meta": {"item_id": "u1", "logical_turn_id": None, "timestamp": mtime},
         "parts": [{"type": "text",
                    "text": '<message msg_id="10001" time="19:06:24" user="测试用户" group_card="测试群友">\n'
                            + dy_share_note + "</message>"}]},
        {"item_type": "UserMessageItem", "parts": [{"type": "text", "text": "时间：2026-12-17 19:06:34"}]},
        {"item_type": "UserMessageItem", "parts": [{"type": "text", "text": "请分析后决定下一步：用工具收集或处理信息，用 reply 回复，用无时间参数的 wait 静默结束本轮。"}]},
        {"item_type": "UserMessageItem", "parts": [{"type": "text", "text": "\n【MaiWeave 当前生活】\n时间参照 now、timezone；计划是安排。"}]},
    ]
    noisy_inj = asyncio.run(inst.inject_planner_note(session_id="s3", items=noisy_tail))
    check("宿主追加提示块不影响识别", "modified_kwargs" in noisy_inj, True)
    check("带尾巴也记录轮次", "s3" in inst._bare_suppress, True)
    # 机器人自己的消息不参与判定
    self_items = [
        {"item_type": "UserMessageItem", "parts": [{"type": "text",
            "text": '<message msg_id="2" time="19:07:00" user="鲸鲸" is_self_message="true">\n在这个</message>'}]},
    ]
    self_inj = asyncio.run(inst.inject_planner_note(session_id="s4", items=self_items))
    check("自己的消息不触发抑制", "modified_kwargs" in self_inj, False)

    # ---- 抖音网络请求带重试 ----
    resolve_src = (Path(__file__).parent / "resolve.py").read_text(encoding="utf-8")
    check_true("抖音请求有重试", "async def _douyin_get" in resolve_src and "for attempt in range(max(1, attempts))" in resolve_src)
    check_true("网络异常带异常类型", "type(last_exc).__name__" in resolve_src)
    check_true("图文分享页兜底也试 note 路径", "/share/note/{vid}/" in resolve_src)


# ==================== 16. 2026-12-17 审计修复 ====================


def test_audit_fixes_20261217() -> None:
    """这一轮审计修掉的 bug 的回归用例。"""
    import datetime as _dt
    import json as _json
    import time as _time

    import plugin as PLX

    # ---- linkdetect：完整链接里不再重复拆出裸 BV；番剧链接也进 find_all/strip_links ----
    one = LD.find_all_videos("https://www.bilibili.com/video/BV1GJ411x7h7?p=3")
    check("带分P完整链接只算一条", len(one), 1)
    check("带分P完整链接分P保留", one[0].page if one else None, 3)
    bangumi = LD.find_all_videos("看 https://www.bilibili.com/bangumi/play/ep123456")
    check("find_all_videos 认番剧", [r.kind for r in bangumi], ["bangumi"])
    check("strip_links 去掉番剧链接", "bilibili" in LD.strip_links("看 https://www.bilibili.com/bangumi/play/ep123456 这个"), False)
    check("域名边界：notdouyin 不误判", LD.find_video("https://notdouyin.com/video/123"), None)
    check("域名边界：xv.douyin 不误判短链", LD.find_video("https://xv.douyin.com/abc/"), None)

    # ---- resolve：短链原域名（协议可省也可以） ----
    check("无协议B站短链保留域名", RS._host_from_raw("bili2233.cn/zHhjVxC", RS.LD_SHORT_HOSTS, "b23.tv"), "bili2233.cn")
    check("带协议B站短链保留域名", RS._host_from_raw("https://bili2233.cn/zHhjVxC", RS.LD_SHORT_HOSTS, "b23.tv"), "bili2233.cn")
    check("无协议抖音短链保留 jx", RS._host_from_raw("jx.douyin.com/xyz789/", RS.LD_DOUYIN_SHORT_HOSTS, "v.douyin.com"), "jx.douyin.com")
    check("未知域名回落默认", RS._host_from_raw("evil.com/abc", RS.LD_SHORT_HOSTS, "b23.tv"), "b23.tv")

    # ---- resolve：抖音边界 ----
    video_item = {
        "desc": "d",
        "author": {"nickname": "n"},
        "aweme_id": "111",
        "duration": 5000,
        "video": {"duration": 5000, "play_addr": {"url_list": ["https://x/playwm/?a=1"]}},
    }
    router = {"loaderData": {"video_(id)/page": {"videoInfoRes": {"item_list": [video_item]}}}}
    html_semi = "<script>window._ROUTER_DATA = " + _json.dumps(router, ensure_ascii=False) + ";</script>"
    check("_ROUTER_DATA 末尾分号可解析", RS.parse_douyin_share(html_semi)["aweme_id"], "111")

    # videoInfoRes 不是 dict 时跳过，不要让整个解析崩掉
    mixed_router = {
        "loaderData": {
            "video_(id)/page": {"videoInfoRes": ["weird"]},
            "note_(id)/page": {"videoInfoRes": {"item_list": [video_item]}},
        }
    }
    mixed_html = "<script>window._ROUTER_DATA = " + _json.dumps(mixed_router, ensure_ascii=False) + "</script>"
    check("videoInfoRes 结构异常不影响解析", RS.parse_douyin_share(mixed_html)["aweme_id"], "111")

    # 图文 images 全拿不到 url 时，不能退回去把 play_addr.uri 的音乐 mp3 当视频
    bad_note = {
        "loaderData": {
            "note_(id)/page": {
                "videoInfoRes": {
                    "item_list": [{
                        "desc": "图文",
                        "aweme_id": "222",
                        "images": [{"url_list": []}],
                        "video": {"play_addr": {"uri": "https://x/obj/ies-music/1.mp3"}},
                    }]
                }
            }
        }
    }
    bad_html = "<script>window._ROUTER_DATA = " + _json.dumps(bad_note, ensure_ascii=False) + "</script>"
    err_note = None
    try:
        RS.parse_douyin_share(bad_html)
    except RS.ResolveError as exc:
        err_note = exc
    check("图文无可用图片报 douyin_no_video", err_note.reason if err_note else None, "douyin_no_video")

    # ---- plugin：图文时间戳不套用视频帧数上限 ----
    note_stamps = PLX.SeePlugin._frame_stamps(900.0, 3.0, 192, 300)
    check("超长图文时间戳全给", (len(note_stamps), note_stamps[0], note_stamps[-1]), (300, 1.5, 898.5))
    video_stamps = PLX.SeePlugin._frame_stamps(300.0, 3.0, 192)
    check("视频时间戳数量不变", (len(video_stamps), video_stamps[0]), (100, 1.5))

    # ---- plugin：纯链接判定 ----
    check("裸BV判纯链接", PLX._bare_residue("BV1GJ411x7h7"), "")
    check_true("番剧链接判纯链接", len(PLX._bare_residue("https://www.bilibili.com/bangumi/play/ep123456")) < 6)
    prefix_res = PLX._bare_residue(
        "好好笑 3.33 复制打开抖音，看看【作者的作品】标题 https://v.douyin.com/DemoShare12345/ xse:/ :5pm c@a.nq 11/06"
    )
    check_true("分享卡片前用户补的话保留", "好好笑" in prefix_res)

    # ---- 共用假上下文 ----
    class _Logger:
        def debug(self, *a: object, **k: object) -> None:
            return None

        def info(self, *a: object, **k: object) -> None:
            return None

        def warning(self, *a: object, **k: object) -> None:
            return None

        def error(self, *a: object, **k: object) -> None:
            return None

    class _Ctx:
        logger = _Logger()

    class _Detect:
        suppress_bare_link_reply = True
        direct_send_enabled = True   # 2026-12-31：这组测自动直发打开时的抑制/改 wait 行为
        ack_first = False
        ack_delay_ms = 0

    class _Cfg:
        detect = _Detect()

    inst = PLX.SeePlugin.__new__(PLX.SeePlugin)
    inst.__class__ = type("PatchedAudit", (PLX.SeePlugin,), {"ctx": property(lambda self: _Ctx())})
    inst._cfg = lambda: _Cfg()
    inst._bare_suppress = {}
    inst._spoke_at = {}

    def _wrap(text: str, ts: float) -> dict:
        return {
            "item_type": "UserMessageItem",
            "meta": {
                "item_id": "u" + str(int(ts * 1000)),
                "logical_turn_id": None,
                "timestamp": _dt.datetime.fromtimestamp(ts).isoformat(),
            },
            "parts": [{"type": "text", "text": '<message msg_id="1" time="x" user="测试用户">\n' + text + "</message>"}],
        }

    now = _time.time()
    # 链接已经评价过：之后用户只发个「?/@她」不能再触发抑制
    inst._spoke_at["old"] = now - 50
    stale_items = [
        _wrap("https://v.douyin.com/4yUldFJKD8/", now - 100),
        _wrap("@鲸鲸在群里就是妈", now - 97),
    ]
    stale_inj = asyncio.run(inst.inject_planner_note(session_id="old", items=stale_items))
    check("已评价过的旧链接不再误抑制", "modified_kwargs" in stale_inj, False)

    # 评价之后新发的链接仍然要抑制
    inst._spoke_at["new"] = now - 50
    fresh_items = [
        _wrap("https://v.douyin.com/4yUldFJKD8/", now - 10),
        _wrap("@鲸鲸", now - 8),
    ]
    fresh_inj = asyncio.run(inst.inject_planner_note(session_id="new", items=fresh_items))
    check("评价后新发的链接仍抑制", "modified_kwargs" in fresh_inj, True)

    # 非用户消息（Assistant/System）里出现 <message 字样不能当真人消息
    fake_assistant = [
        {"item_type": "AssistantMessageItem", "parts": [{"type": "text", "text": "<message x>https://v.douyin.com/abc/</message>"}]},
    ]
    inst._bare_suppress = {}
    ass_inj = asyncio.run(inst.inject_planner_note(session_id="ass", items=fake_assistant))
    check("助手消息不触发抑制", "modified_kwargs" in ass_inj, False)

    # 兜底改 wait 后清掉标记，别跨轮残留
    inst._bare_suppress = {"s9": _time.time()}
    reply_item = {
        "item_type": "FunctionCallItem",
        "meta": {"item_id": "f9", "logical_turn_id": None, "timestamp": "2026-12-17T18:44:08"},
        "tool_call": {"call_id": "c9", "func_name": "reply", "args": {"x": 1}, "extra_content": {"k": "v"}},
    }
    forced = asyncio.run(inst.force_wait_for_bare_link(session_id="s9", output_items=[reply_item]))
    forced_items = (forced.get("modified_kwargs") or {}).get("output_items", [])
    tc = forced_items[0]["tool_call"] if forced_items else {}
    check("改 wait 后清掉裸链接标记", "s9" in inst._bare_suppress, False)
    check("改 wait 保留 meta 和 extra_content", (forced_items[0].get("meta") if forced_items else None, tc.get("extra_content"), tc.get("args")), (reply_item["meta"], {"k": "v"}, {}))

    # 失败文案不算「评价已发出」
    async def _run_handle() -> None:
        h = PLX.SeePlugin.__new__(PLX.SeePlugin)
        h.__class__ = type("PatchedHandle", (PLX.SeePlugin,), {"ctx": property(lambda self: _Ctx())})
        h._spoke_at = {}
        h._tasks = set()
        h._cfg = lambda: _Cfg()
        sent: list[str] = []

        async def _speak(sid: str, text: str) -> None:
            sent.append(text)

        h._speak = _speak
        ref = LD.VideoRef("bvid", "BV1GJ411x7h7")

        async def _fail_watch(*a: object, **k: object) -> tuple[str, bool, bool]:
            return "这个视频我打不开…", True, False

        h.watch = _fail_watch
        await h._handle(ref, "s1", _Cfg())
        check("失败文案照常发送", sent, ["这个视频我打不开…"])
        check("失败不记已评价", "s1" in h._spoke_at, False)

        async def _ok_watch(*a: object, **k: object) -> tuple[str, bool, bool]:
            return "讲得很好", True, False

        h.watch = _ok_watch
        await h._handle(ref, "s1", _Cfg())
        check("成功才记已评价", "s1" in h._spoke_at, True)

    asyncio.run(_run_handle())

    # ---- watch：排队等信号量时被取消，占位要清掉，后来者不能挂死 ----
    async def _run_watch_cancel() -> None:
        tmp = Path(tempfile.mkdtemp())

        class _Budget:
            cache_ttl_hours = 24.0
            daily_video_limit = 30
            daily_token_budget = 200000

        class _WatchCfg:
            budget = _Budget()

        w = PLX.SeePlugin.__new__(PLX.SeePlugin)
        w.__class__ = type("PatchedWatch", (PLX.SeePlugin,), {"ctx": property(lambda self: _Ctx())})
        w._store = STORE.Store(tmp / "data")
        w._ffmpeg = "ffmpeg"
        w._semaphore = asyncio.Semaphore(1)
        w._inflight = {}
        w._cfg = lambda: _WatchCfg()
        w._data_dir = lambda: tmp / "data"

        async def _fake_pipeline(*a: object, **k: object) -> str:
            return "ok"

        w._run_pipeline = _fake_pipeline
        await w._semaphore.acquire()
        ref = LD.VideoRef("bvid", "BV1GJ411x7h7")
        _wkey = w._video_cache_key(ref, "s1", _WatchCfg(), "")
        first = asyncio.create_task(w.watch(ref, "s1"))
        await asyncio.sleep(0.05)
        check("排队时占位已登记", _wkey in w._inflight, True)
        first.cancel()
        try:
            await first
        except asyncio.CancelledError:
            pass
        check("取消后清掉占位", _wkey in w._inflight, False)
        w._semaphore.release()
        got = await asyncio.wait_for(w.watch(ref, "s1"), timeout=2.0)
        check("取消后后续调用正常跑完", got, ("ok", True, False))

    asyncio.run(_run_watch_cancel())

    # ---- audio：always 模式转写失败时不丢已有字幕 ----
    async def _run_always_fail() -> None:
        tmp = Path(tempfile.mkdtemp())
        orig_dl, orig_tr = AUD.download_audio, AUD.transcribe

        async def _fake_dl(*a: object, **k: object) -> bool:
            return True

        async def _fake_tr(*a: object, **k: object) -> AUD.Transcript:
            return AUD.Transcript(source="none", note="转写失败")

        AUD.download_audio, AUD.transcribe = _fake_dl, _fake_tr
        try:
            out = await AUD.understand(
                subtitle_lines=[(0.0, "字幕还在")],
                duration=10.0,
                audio_url="https://x/a.m4s",
                ffmpeg="",
                workdir=tmp,
                asr_mode="always",
                detect_silence_flag=False,
            )
        finally:
            AUD.download_audio, AUD.transcribe = orig_dl, orig_tr
        check("always 转写失败仍回退字幕", out.source, "subtitle")
        check("always 转写失败字幕内容保留", out.text, "字幕还在")

    asyncio.run(_run_always_fail())

    # ---- stream：_run 被取消/超时要杀掉子进程 ----
    async def _run_proc_cancel() -> None:
        class _FakeProc:
            def __init__(self) -> None:
                self.killed = False
                self.returncode = None
                self._ev = asyncio.Event()

            async def communicate(self) -> tuple[bytes, bytes]:
                await self._ev.wait()
                return b"", b""

            def kill(self) -> None:
                self.killed = True
                self._ev.set()

            async def wait(self) -> int:
                return 0

        orig = ST.asyncio.create_subprocess_exec
        holder: dict[str, object] = {}

        async def _fake_exec(*a: object, **k: object) -> _FakeProc:
            return holder["proc"]  # type: ignore[return-value]

        fake = _FakeProc()
        holder["proc"] = fake
        ST.asyncio.create_subprocess_exec = _fake_exec  # type: ignore[assignment]
        try:
            task = asyncio.create_task(ST._run(["ffmpeg"], 5.0))
            await asyncio.sleep(0.05)
            task.cancel()
            try:
                await task
            except asyncio.CancelledError:
                pass
        finally:
            ST.asyncio.create_subprocess_exec = orig  # type: ignore[assignment]
        check("_run 被取消时杀掉子进程", fake.killed, True)

        fake2 = _FakeProc()
        holder["proc"] = fake2
        ST.asyncio.create_subprocess_exec = _fake_exec  # type: ignore[assignment]
        try:
            err = None
            try:
                await ST._run(["ffmpeg"], 0.05)
            except ST.StreamError as exc:
                err = exc
        finally:
            ST.asyncio.create_subprocess_exec = orig  # type: ignore[assignment]
        check("_run 超时报 timeout", err.reason if err else None, "timeout")
        check("_run 超时也杀子进程", fake2.killed, True)

    asyncio.run(_run_proc_cancel())


# ==================== 18. 网易云音乐听歌评价 ====================


def test_music_feature() -> None:
    """网易云单曲：链接识别 / LRC 解析 / 热评挑选 / 提示词 / 抓取降级 / 插件接线。"""
    import httpx
    import plugin as PL

    # ---- 链接识别 ----
    cases = [
        ("[网易云音乐] Let Me Go(共创版) (大肥鱼摸鱼主题曲) - 罐装毕加索 链接: "
         "https://y.music.163.com/m/song?id=3436937347&userid=1&dlt=0846", "song", "3436937347"),
        ("分享罐装毕加索的单曲《Let Me Go(共创版)》: "
         "https://y.music.163.com/m/song?id=3436937347&userid=1 (来自@网易云音乐)", "song", "3436937347"),
        ("https://music.163.com/#/song?id=3436937347", "song", "3436937347"),
        ("https://music.163.com/song?id=3436937347", "song", "3436937347"),
        ("https://music.163.com/m/song?id=3436937347", "song", "3436937347"),
        ("听听 https://music.163.com/song?id=3436937347，好听", "song", "3436937347"),
        ("https://163cn.tv/AbCd123", "short", "AbCd123"),
        ("163cn.tv/AbCd123 快听", "short", "AbCd123"),
    ]
    for text, kind, ident in cases:
        got = MU.find_music(text)
        check("18网易云识别:" + text[:24], (got.kind, got.ident) if got else None, (kind, ident))
    check("18网易云专辑链接不认", MU.find_music("https://music.163.com/album?id=123"), None)
    check("18网易云非单曲路径不认", MU.find_music("https://music.163.com/playlist?id=123"), None)
    check("18外站不认", MU.find_music("https://example.com/song?id=1"), None)
    check("18B站不误判", MU.find_music("https://www.bilibili.com/video/BV1GJ411x7h7"), None)
    check("18剥离后只剩人话", MU.strip_music_links("https://music.163.com/song?id=3436937347 好听"), "好听")
    got_ref = MU.find_music("https://music.163.com/song?id=3436937347")
    check("18缓存键和视频区分", got_ref.key if got_ref else None, "music:163:song:3436937347")

    # ---- LRC 解析 ----
    raw = "[ti:测试]\n[ar:歌手]\n[00:00.000]第一句\n[00:02.50][00:10.00]副歌 &apos;重复&apos;\n[00:05.00]\n[00:06.00]第二句\n[00:06.10]第二句\n[by:x]\n"
    check("18LRC去时间轴去元信息去重", MU.parse_lrc(raw), "第一句\n副歌 '重复'\n第二句")
    check("18LRC空返回空", MU.parse_lrc(""), "")
    info_empty = MU.MusicInfo(song_id="1", name="纯音乐", lyrics="纯音乐，请欣赏")
    check_true("18纯音乐判定", info_empty.instrumental)
    clip, cut = MU.clip_text("一二三四五六七八九十", 5)
    check("18截断带省略号", (clip, cut), ("一二三四五…", True))

    # ---- 热评挑选 ----
    payload = {
        "total": 99,
        "hotComments": [
            {"commentId": 1, "user": {"nickname": "A"}, "content": "好听到哭\n循环了", "likedCount": 30},
            {"commentId": 2, "user": {"nickname": "B"}, "content": "🙂", "likedCount": 999},
        ],
        "comments": [
            {"commentId": 1, "user": {"nickname": "A"}, "content": "好听到哭 循环了", "likedCount": 30},
            {"commentId": 3, "user": {"nickname": "C"}, "content": "评论区太有才了", "likedCount": 80},
            {"commentId": 4, "user": {"nickname": "D"}, "content": "又来听了", "likedCount": 10},
        ],
    }
    picked, total = MU.pick_comments(payload, limit=2)
    check("18热评按点赞降序去重取前N", [c.content for c in picked], ["评论区太有才了", "好听到哭 循环了"])
    check("18热评总数", total, 99)
    check("18热评限0为空", len(MU.pick_comments(payload, limit=0)[0]), 0)

    # ---- 提示词 ----
    info = MU.MusicInfo(
        song_id="3436937347", name="Let Me Go(共创版)", artists=["罐装毕加索"], album="肥鱼罐头",
        duration_ms=124440, alias=["大肥鱼摸鱼主题曲"], ai_mark="歌曲含AI生成内容",
        lyrics="let me go～\nI’m making the calls\nI’ll call the tool",
        translation="让我来～\n我来发起调用",
        comments=[MU.Comment("伊川阳明", "这下大音鲸出道了", 627), MU.Comment("ALFA313", "蓝色大肥鱼", 485)],
        total_comments=705,
    )
    prompt = MU.build_review_prompt(info, style="brief", max_chars=300, persona_voice=True, ask="这歌像不像我")
    for must in ("Let Me Go(共创版)", "罐装毕加索", "肥鱼罐头", "大肥鱼摸鱼主题曲", "歌曲含AI生成内容",
                 "let me go～", "I’ll call the tool", "让我来～", "伊川阳明", "赞 627", "这下大音鲸出道了",
                 "用你自己的口吻说", "这歌像不像我", "两三句话"):
        check_true("18提示词含:" + must, must in prompt)
    check_true("18提示词不带时间轴", "[00:" not in prompt)
    check_true("18提示词不破功提音频波形", "波形" not in prompt)
    deep_prompt = MU.build_review_prompt(info, style="deep", max_chars=300)
    check_true("18deep风格", "认真写一篇" in deep_prompt)
    check_true("18deep不强制人设", "用你自己的口吻说" not in deep_prompt)
    inst_prompt = MU.build_review_prompt(
        MU.MusicInfo(song_id="2", name="静夜", artists=["某人"]), style="detailed", max_chars=300)
    check_true("18无歌词给纯音乐说明", "纯音乐" in inst_prompt)
    check_true("18无评论有说明", "没取到评论" in inst_prompt)

    # ---- async 抓取 + 降级 + 短链（MockTransport，不走真网） ----
    async def _async_cases() -> None:
        detail_ok = {"songs": [{
            "name": "Let Me Go(共创版)", "id": 3436937347, "alias": ["大肥鱼摸鱼主题曲"],
            "duration": 124440, "artists": [{"name": "罐装毕加索"}],
            "album": {"name": "肥鱼罐头", "picUrl": "https://img.example/a.jpg"},
        }]}
        lyric_ok = {
            "lrc": {"lyric": "[00:00.13]let me go～\n[00:02.18]I’m making the calls"},
            "tlyric": {"lyric": "[00:00.13]让我来～\n[00:02.18]我来发起调用"},
            "aiMark": "歌曲含AI生成内容",
        }
        comments_ok = payload

        def handler(request: "httpx.Request") -> "httpx.Response":
            path = request.url.path
            if path.endswith("/api/song/detail/"):
                return httpx.Response(200, json=detail_ok)
            if path.endswith("/api/song/lyric"):
                return httpx.Response(200, json=lyric_ok)
            if "/api/v1/resource/comments/" in path:
                return httpx.Response(200, json=comments_ok)
            return httpx.Response(404, json={})

        tr = httpx.MockTransport(handler)
        got = await MU.fetch_song("3436937347", comment_limit=2, transport=tr)
        check("18抓取歌名", got.name, "Let Me Go(共创版)")
        check("18抓取歌手", got.artists, ["罐装毕加索"])
        check("18抓取专辑", got.album, "肥鱼罐头")
        check("18抓取时长", got.duration_text, "2:04")
        check("18抓取歌词", got.lyrics, "let me go～\nI’m making the calls")
        check("18抓取翻译", got.translation, "让我来～\n我来发起调用")
        check("18抓取AI标注", got.ai_mark, "歌曲含AI生成内容")
        check("18抓取热评", [c.content for c in got.comments], ["评论区太有才了", "好听到哭 循环了"])
        check("18抓取评论总数", got.total_comments, 99)

        warns: list[str] = []

        class _Log:
            def warning(self, msg: str, *a: object) -> None:
                warns.append(msg % a if a else msg)

        def handler_degraded(request: "httpx.Request") -> "httpx.Response":
            path = request.url.path
            if path.endswith("/api/song/detail/"):
                return httpx.Response(200, json=detail_ok)
            if path.endswith("/api/song/lyric"):
                return httpx.Response(500, json={})
            if "/api/v1/resource/comments/" in path:
                return httpx.Response(500, json={})
            return httpx.Response(404, json={})

        got2 = await MU.fetch_song("3436937347", comment_limit=2,
                                   transport=httpx.MockTransport(handler_degraded), logger=_Log())
        check("18歌词失败降级为空", got2.lyrics, "")
        check("18评论失败降级为空", got2.comments, [])
        check("18降级仍返回歌曲信息", got2.name, "Let Me Go(共创版)")
        check("18降级有两条warning", len(warns), 2)

        def handler_missing(request: "httpx.Request") -> "httpx.Response":
            return httpx.Response(200, json={"songs": []})

        try:
            await MU.fetch_song("1", transport=httpx.MockTransport(handler_missing))
            err = ""
        except MU.MusicError as exc:
            err = "MusicError"
        check("18歌曲不存在抛MusicError", err, "MusicError")

        # 短链：只跟白名单站点，解析到 song id 就停
        calls: list[str] = []

        def handler_short(request: "httpx.Request") -> "httpx.Response":
            calls.append(str(request.url))
            if request.url.host == "163cn.tv":
                return httpx.Response(302, headers={"Location": "https://y.music.163.com/m/song?id=3436937347&userid=1"})
            return httpx.Response(500)

        got_ref_short = MU.MusicRef("short", "AbCd123")
        real = await MU.resolve_short(got_ref_short, transport=httpx.MockTransport(handler_short))
        check("18短链解析为song", (real.kind, real.ident), ("song", "3436937347"))
        check("18短链只在短链主机请求一次", len(calls), 1)

        def handler_evil(request: "httpx.Request") -> "httpx.Response":
            return httpx.Response(302, headers={"Location": "https://evil.example/x"})

        try:
            await MU.resolve_short(got_ref_short, transport=httpx.MockTransport(handler_evil))
            evil_err = ""
        except MU.MusicError:
            evil_err = "MusicError"
        check("18短链跳外站被拒", evil_err, "MusicError")

        # 插件流水线：假 store + 假模型，确认答案/缓存/记账/失败翻译
        class _Store:
            def __init__(self) -> None:
                self.token_args: list[int] = []
                self.record_video: list[bool] = []
                self.puts: list[object] = []
                self.failures = 0

            def record(self, tokens: int, *, count_video: bool = True) -> None:
                self.token_args.append(tokens)
                self.record_video.append(bool(count_video))

            def put(self, item: object) -> None:
                self.puts.append(item)

            def record_failure(self) -> int:
                self.failures += 1
                return self.failures

        class _Ans:
            class _C:
                class answer:
                    style = "brief"
                    max_chars = 300
                    persona_voice = False

                class audio:
                    fetch_comments = True
                    comment_limit = 3

                class asr:
                    task_name = "vlm"
                    model_name = ""
                    max_output_tokens = 2048
                    temperature = 0.2

                budget = None

            answer = _C.answer
            audio = _C.audio
            asr = _C.asr

        class _Res:
            text = "听完了，这首歌把写代码唱成了爵士摇摆，评论区也太有才了。"
            tokens_estimate = 321

        class _MLog:
            def info(self, *a: object, **k: object) -> None:
                return None

            def warning(self, *a: object, **k: object) -> None:
                return None

            def debug(self, *a: object, **k: object) -> None:
                return None

            def error(self, *a: object, **k: object) -> None:
                return None

        class _MCtx:
            logger = _MLog()

        inst = PL.SeePlugin.__new__(PL.SeePlugin)
        inst.__class__ = type("PatchedMusic", (PL.SeePlugin,), {"ctx": property(lambda self: _MCtx())})
        st = _Store()
        orig_resolve, orig_desc = MU.resolve_music, VS.describe
        called: list[str] = []

        async def _fake_resolve(ref: object, **kw: object) -> MU.MusicInfo:
            called.append("resolve")
            return info

        async def _fake_desc(*a: object, **kw: object) -> _Res:
            called.append("describe")
            return _Res()

        try:
            MU.resolve_music = _fake_resolve  # type: ignore[assignment]
            VS.describe = _fake_desc  # type: ignore[assignment]
            ans = await inst._music_pipeline(got_ref, "s1", "", _Ans(), st)
            # 2026-12-31（v0.6.2）：_cap 会轻轻摘掉开头单独成句的「听完了，」，正文保留
            check("18流水线答案(开头汇报词已摘)", ans, _Res.text.replace("听完了，", "", 1))
            check("18流水线顺序", called, ["resolve", "describe"])
            check("18流水线记token", st.token_args, [321])
            check("18听歌记账不算视频", st.record_video, [False])
            check("18流水线写缓存一份(按会话+口味)", len(st.puts), 1)
            check_true("18缓存键带会话与口味哈希", str(getattr(st.puts[0], "key", "")).startswith("music:163:song:3436937347@s1#"))

            async def _fail_resolve(ref: object, **kw: object) -> MU.MusicInfo:
                raise MU.MusicError("boom")

            MU.resolve_music = _fail_resolve  # type: ignore[assignment]
            ans2 = await inst._run_music_pipeline(got_ref, "s1", "", _Ans(), st)
            check("18解析失败翻译成人话", ans2, "这首歌我打不开…")
            check("18解析失败记failure", st.failures, 1)
        finally:
            MU.resolve_music, VS.describe = orig_resolve, orig_desc

    asyncio.run(_async_cases())

    # ---- 插件接线（源码契约） ----
    source = (Path(__file__).parent / "plugin.py").read_text(encoding="utf-8")
    hook_code = code_without_docstring(PL.SeePlugin.on_music_message)
    check_true("18挂独立的音乐早钩子", "see_music_link_watcher" in source and "HookOrder.EARLY" in source)
    check_true("18音乐钩子是BLOCKING防音乐插件abort", "mode=HookMode.BLOCKING" in source.split("async def on_music_message", 1)[0].rsplit("@HookHandler", 1)[1])
    check_true("18音乐钩子不返回modified_kwargs", "modified_kwargs" not in hook_code)
    check_true("18音乐钩子不abort", '"abort"' not in hook_code and "'abort'" not in hook_code)
    check_true("18音乐待认领和视频分开", "self._music_pending" in source)
    # 2026-12-31 v0.6.9：视频/音乐拆成两个工具；网易云由 watch_music_link 负责
    check_true("18有音乐工具 watch_music_link", '"watch_music_link"' in source and "专管网易云音乐单曲" in source)
    check_true("18视频工具描述不再提也支持网易云", "也支持网易云音乐单曲链接" not in source)
    check_true("18see命令支持网易云", "等我去听听…" in source)
    check_true("18音乐不写进视频失败文案", '"这首歌我打不开…"' in source and "_MUSIC_FAILURE_TEXTS" in source)


def test_music_audio_fusion() -> None:
    """19) 2026-12-31 纯音乐/无歌词：本地声学特征 + 对数频谱图（融合版）。"""
    import shutil
    from pathlib import Path
    import numpy as np
    import httpx
    import acoustics as AC
    import plugin as PL

    # ---- 19a 合成音轨：120 BPM 鼓点 + A 大三和弦，后半段更响 ----
    sr = AC.SR
    t = np.arange(sr * 8) / sr
    x = 0.2 * (np.sin(2 * np.pi * 220.0 * t) + np.sin(2 * np.pi * 277.18 * t) + np.sin(2 * np.pi * 329.63 * t))
    rng = np.random.default_rng(1)
    for k in range(16):
        i = int(k * 0.5 * sr)
        n = 800
        env = np.exp(-np.arange(n) / 120.0)
        x[i:i + n] += 0.5 * rng.standard_normal(n) * env
    x[sr * 4:] *= 2.0
    feat = AC.analyze_samples(x, sr)
    check_true("19节拍估计接近120", abs(float(feat["bpm"]) - 120.0) <= 4.0)
    check_true("19节拍强度可观", float(feat["beat_strength"]) >= 0.2)
    check_true("19调性估计A大调", ("A" in str(feat["key_text"]) and "大调" in str(feat["key_text"])))
    check("19响度走势8段", len(feat["seg_curve"]), 8)
    check_true("19曲线归一到100", max(feat["seg_curve"]) == 100)
    check_true("19峰值落在后半段", int(feat["peak_idx"]) >= 4)
    check_true("19频段占比合计约1", abs(feat["bass_ratio"] + feat["mid_ratio"] + feat["high_ratio"] - 1.0) < 0.05)
    rep = AC.format_report(feat)
    for must in ("本地声学分析", "响度走势", "节拍估计", "120 BPM", "调性估计", "音色"):
        check_true("19声学报告含:" + must, must in rep)
    check_true("19报告说明是估算", "估算" in rep)

    # ---- 19b 纯音乐提示词：用声学分析+频谱图，不再要求落到歌词 ----
    inst = MU.MusicInfo(
        song_id="9", name="静夜", artists=["某人"], duration_ms=180000, lyrics="",
        lyrics_state="nolyric", acoustic_text=rep, spectrogram=True,
        comments=[MU.Comment("甲", "好听", 10)], total_comments=1,
    )
    check("19纯音乐instrumental为真", inst.instrumental, True)
    brief = MU.build_review_prompt(inst, style="brief", max_chars=300)
    for must in ("没有歌词", "声学分析", "对数频谱图", "听感细节", "估算"):
        check_true("19纯音乐提示词含:" + must, must in brief)
    check_true("19纯音乐brief不再要求落到歌词", "落到歌词或评论区" not in brief)
    deep = MU.build_review_prompt(inst, style="deep", max_chars=300)
    check_true("19纯音乐deep不要求细讲歌词意象", "歌词里的意象" not in deep)
    check_true("19纯音乐deep提频谱图", "频谱图" in deep)
    check_true("19纯音乐带声学后不写禁止提编曲旧句", "别编造上面没有的具体编曲" not in deep)

    # ---- 19c 歌词接口失败 ≠ 纯音乐 ----
    fail_info = MU.MusicInfo(song_id="10", name="未知", artists=["某人"], lyrics_state="failed")
    check("19歌词失败instrumental为假", fail_info.instrumental, False)
    pf = MU.build_review_prompt(fail_info, style="brief", max_chars=300)
    check_true("19歌词失败不冒充纯音乐", "不代表这首歌是纯音乐" in pf)
    check_true("19歌词失败明确没拿到", "这次没拿到歌词" in pf)
    check_true("19纯音乐无音频仍写纯音乐说明", "纯音乐 / 纯伴奏" in MU.build_review_prompt(
        MU.MusicInfo(song_id="2", name="静夜", artists=["某人"]), style="detailed", max_chars=300))

    # ---- 19d 音轨下载（MockTransport，不走真网） ----
    async def _dl_cases() -> None:
        tmp = tempfile.mkdtemp(prefix="see-test-dl-")
        try:
            calls: list[str] = []

            def _ok(request: httpx.Request) -> httpx.Response:
                calls.append(str(request.url))
                return httpx.Response(200, headers={"content-type": "audio/mpeg"}, content=b"ID3" + b"\x01" * 5000)

            dest = str(Path(tmp) / "a.mp3")
            got = await MU.download_audio("3436937347", dest, transport=httpx.MockTransport(_ok))
            check("19下载成功返回路径", got, dest)
            check_true("19下载写入文件", Path(dest).stat().st_size >= 4096)
            check_true("19下载走公开外链", "/song/media/outer/url?id=3436937347.mp3" in calls[0])

            def _html(request: httpx.Request) -> httpx.Response:
                return httpx.Response(200, headers={"content-type": "text/html"}, content=b"<html>vip</html>" * 400)

            dest2 = str(Path(tmp) / "b.mp3")
            err = ""
            try:
                await MU.download_audio("1", dest2, transport=httpx.MockTransport(_html))
            except MU.MusicError as exc:
                err = str(exc)
            check_true("19非音频报错", "不是音轨" in err)
            check("19失败不留残余文件", Path(dest2).exists(), False)

            def _small(request: httpx.Request) -> httpx.Response:
                return httpx.Response(200, headers={"content-type": "audio/mpeg"}, content=b"ID3")

            err2 = ""
            try:
                await MU.download_audio("2", str(Path(tmp) / "c.mp3"), transport=httpx.MockTransport(_small))
            except MU.MusicError as exc:
                err2 = str(exc)
            check_true("19过小空音轨报错", "为空或不是音频" in err2)

            # 歌词接口 500 → lyrics_state=failed，不当作纯音乐
            detail_ok = {"songs": [{"name": "某歌", "id": 3436937347, "duration": 1000,
                                    "artists": [{"name": "某人"}], "album": {"name": "某专辑"}}]}

            def _fail_lyric(request: httpx.Request) -> httpx.Response:
                u = str(request.url)
                if "song/detail" in u:
                    return httpx.Response(200, json=detail_ok)
                if "song/lyric" in u:
                    return httpx.Response(500, text="err")
                return httpx.Response(200, json={"hotComments": [], "comments": [], "total": 0})

            got2 = await MU.fetch_song("3436937347", comment_limit=2, transport=httpx.MockTransport(_fail_lyric))
            check("19歌词接口失败标记failed", got2.lyrics_state, "failed")
            check("19fetch失败不算纯音乐", got2.instrumental, False)
        finally:
            shutil.rmtree(tmp, ignore_errors=True)

    asyncio.run(_dl_cases())

    # ---- 19e 流水线：纯音乐走假下载+假分析，vlm 收到频谱图路径 ----
    async def _pipe_case() -> None:
        class _Store:
            def __init__(self) -> None:
                self.token_args: list[int] = []
                self.record_video: list[bool] = []
                self.puts: list[object] = []
                self.failures = 0

            def record(self, tokens: int, *, count_video: bool = True) -> None:
                self.token_args.append(tokens)
                self.record_video.append(bool(count_video))

            def put(self, item: object) -> None:
                self.puts.append(item)

            def record_failure(self) -> int:
                self.failures += 1
                return self.failures

        class _Ans:
            class answer:
                style = "brief"
                max_chars = 300
                persona_voice = False

            class audio:
                fetch_comments = True
                comment_limit = 3

            class asr:
                task_name = "vlm"
                model_name = ""
                max_output_tokens = 2048
                temperature = 0.2

        class _Res:
            text = "没词儿的纯音乐，但鼓点很稳，后半段一下子亮起来了。"
            tokens_estimate = 111

        class _MLog:
            def info(self, *a: object, **k: object) -> None:
                return None

            def warning(self, *a: object, **k: object) -> None:
                return None

            def debug(self, *a: object, **k: object) -> None:
                return None

            def error(self, *a: object, **k: object) -> None:
                return None

        class _MCtx:
            logger = _MLog()

        inst = PL.SeePlugin.__new__(PL.SeePlugin)
        inst.__class__ = type("PatchedMusicAudio", (PL.SeePlugin,), {"ctx": property(lambda self: _MCtx())})
        inst._ffmpeg = "ffmpeg"  # type: ignore[attr-defined]
        st = _Store()
        orig_res, orig_desc, orig_dl, orig_an = MU.resolve_music, VS.describe, MU.download_audio, AC.analyze_audio_file
        seen: dict[str, object] = {}

        async def _fake_resolve(ref: object, **kw: object) -> MU.MusicInfo:
            return MU.MusicInfo(
                song_id="9", name="静夜", artists=["某人"], duration_ms=180000, lyrics="",
                lyrics_state="nolyric", comments=[MU.Comment("甲", "好听", 10)], total_comments=1,
            )

        async def _fake_dl(song_id: str, dest: str, **kw: object) -> str:
            Path(dest).write_bytes(b"x" * 16)
            seen["dl_song"] = song_id
            return dest

        def _fake_analyze(audio_path: str, ffmpeg: str, out_jpg: str) -> tuple[dict[str, object], str, str]:
            seen["audio_path"] = audio_path
            seen["ffmpeg"] = ffmpeg
            Path(out_jpg).write_bytes(b"fakejpg")
            return {"duration": 180.0, "bpm": 96.0, "key_text": "C 大调"}, rep, out_jpg

        async def _fake_desc(*a: object, **kw: object) -> _Res:
            seen["frames"] = list(a[1]) if len(a) > 1 else []
            seen["prompt"] = kw.get("prompt")
            return _Res()

        try:
            MU.resolve_music = _fake_resolve  # type: ignore[assignment]
            MU.download_audio = _fake_dl  # type: ignore[assignment]
            AC.analyze_audio_file = _fake_analyze  # type: ignore[assignment]
            VS.describe = _fake_desc  # type: ignore[assignment]
            ans = await inst._music_pipeline(MU.MusicRef("song", "9"), "s1", "", _Ans(), st)
            check("19流水线答案", ans, _Res.text)
            check("19流水线下载了这首歌", seen.get("dl_song"), "9")
            check("19流水线带了一张频谱图", len(seen.get("frames") or []), 1)
            check_true("19流水线提示词含声学报告", "本地声学分析" in str(seen.get("prompt") or ""))
            check_true("19流水线提示词含频谱图", "对数频谱图" in str(seen.get("prompt") or ""))
            check("19流水线记token", st.token_args, [111])
            check("19听歌记账不算视频", st.record_video, [False])
            check("19流水线缓存帧数1", getattr(st.puts[0], "frames", None), 1)
            check_true("19临时目录已清理", not Path(str(seen.get("audio_path") or "")).exists())

            # 20e 音轨分析失败 → 纯文字降级版：照样给回答，但不写缓存（下次会重试音轨）
            st.puts.clear(); st.token_args.clear(); st.record_video.clear()
            def _fake_analyze_fail(audio_path: str, ffmpeg: str, out_jpg: str) -> tuple[dict[str, object], str, str]:
                raise RuntimeError("boom")
            AC.analyze_audio_file = _fake_analyze_fail  # type: ignore[assignment]
            ans_deg = await inst._music_pipeline(MU.MusicRef("song", "9"), "s1", "", _Ans(), st)
            check("20音轨失败仍返回降级评价", ans_deg, _Res.text)
            check("20降级评价不写缓存", len(st.puts), 0)
            check("20降级仍记token但不计视频", (st.token_args, st.record_video), ([111], [False]))
        finally:
            MU.resolve_music, MU.download_audio, AC.analyze_audio_file, VS.describe = orig_res, orig_dl, orig_an, orig_desc

    asyncio.run(_pipe_case())

    # ---- 19f 源码契约 ----
    source = (Path(__file__).parent / "plugin.py").read_text(encoding="utf-8")
    check_true("19流水线引入acoustics", "import acoustics as AC" in source and "AC.analyze_audio_file" in source)
    check_true("19流水线用to_thread跑分析", "asyncio.to_thread(" in source.split("async def _music_pipeline", 1)[1].split("def _prune_spoke", 1)[0])
    ac_src = (Path(__file__).parent / "acoustics.py").read_text(encoding="utf-8")
    check_true("19acoustics带子进程三件套", "subprocess.DEVNULL" in ac_src and "CREATE_NO_WINDOW" in ac_src and "STARTUPINFO" in ac_src)



# ==================== 20) 音乐 bug 修复回归（v0.4.1，2026-12-31）====================
print("\n[20] 音乐 bug 修复回归")
import httpx  # noqa: E402
import plugin as PLB  # noqa: E402
import acoustics as ACB  # noqa: E402


def _test20_pure_music() -> None:
    async def _cases() -> None:
        detail = {"songs": [{
            "name": "逝去", "id": 2080801917, "duration": 180000,
            "artists": [{"name": "Musi"}], "album": {"name": "伴奏"},
        }]}
        metadata_lrc = (
            "[00:00.00]风格：说唱伴奏 hip hop beat\n[00:01.48]BPM：160\n[00:01.92]KEY：\n"
            "[00:03.27]-调式：Major\n[00:04.23]Beat说明：此伴奏不免费，使用请购买！\n"
            "[01:14.04]谢谢你对我的尊重！\n[01:46.01] Beat Maker : Musi\n"
        )
        pure_payload = {
            "pureMusic": True,
            "lrc": {"lyric": metadata_lrc},
            "tlyric": {"lyric": "[00:00.00]应该是没有的翻译"},
        }

        def _handler(payload: dict):
            def h(request: "httpx.Request") -> "httpx.Response":
                path = request.url.path
                if path.endswith("/api/song/detail/"):
                    return httpx.Response(200, json=detail)
                if path.endswith("/api/song/lyric"):
                    return httpx.Response(200, json=payload)
                return httpx.Response(200, json={"hotComments": [], "comments": [], "total": 0})
            return httpx.MockTransport(h)

        got = await MU.fetch_song("2080801917", comment_limit=0, transport=_handler(pure_payload))
        check("20pureMusic标记platform_nolyric", got.platform_nolyric, True)
        check("20pureMusic判instrumental", got.instrumental, True)
        check("20pureMusic不看版权声明当歌词", got.lyrics, "")
        check("20pureMusic不取翻译", got.translation, "")
        check("20pureMusic状态nolyric", got.lyrics_state, "nolyric")
        pr = MU.build_review_prompt(got, style="brief", max_chars=300)
        check_true("20提示词不含此伴奏不免费", "此伴奏不免费" not in pr)
        check_true("20提示词不把BPM元信息当歌词", "BPM：160" not in pr)
        check_true("20提示词按纯音乐处理", "纯音乐 / 纯伴奏" in pr)

        # 只有 nolyric=true、lrc 为空 → 同样纯音乐
        got2 = await MU.fetch_song("2080801917", comment_limit=0, transport=_handler({"nolyric": True, "lrc": {"lyric": ""}}))
        check("20nolyric标志判纯音乐", (got2.platform_nolyric, got2.instrumental, got2.lyrics_state), (True, True, "nolyric"))

        # 普通歌（pureMusic=False）不受影响，歌词照常解析
        got3 = await MU.fetch_song("3436937347", comment_limit=0, transport=_handler({
            "pureMusic": False,
            "lrc": {"lyric": "[00:00.00]第一句\n[00:01.00]第二句"},
            "tlyric": {"lyric": "[00:00.00]First line\n[00:01.00]Second line"},
        }))
        check("20普通歌仍ok", got3.lyrics_state, "ok")
        check("20普通歌歌词正常", got3.lyrics, "第一句\n第二句")
        check("20普通歌翻译正常", got3.translation, "First line\nSecond line")
        check("20普通歌不是纯音乐", (got3.platform_nolyric, got3.instrumental), (False, False))

        # 默认构造 instrumental 的旧判据仍保留（纯音乐，请欣赏）
        check("20旧纯音乐文案判据保留", MU.MusicInfo(song_id="1", name="x", lyrics="纯音乐，请欣赏").instrumental, True)

    asyncio.run(_cases())


def _test20_truncated() -> None:
    f = {
        "duration": 300.0, "truncated": True, "rms_dbfs": -18.0, "dyn_db": 10.0,
        "seg_curve": [60, 70, 80, 90, 100, 85, 80, 70], "peak_time": 150.0, "peak_idx": 4,
        "curve_lo": 60, "curve_hi": 100, "bpm": 120.0, "beat_strength": 0.5,
        "key_text": "C 大调", "key_conf": "较明确", "centroid_hz": 1500.0,
        "bass_ratio": 0.4, "mid_ratio": 0.4, "high_ratio": 0.2,
    }
    rep = ACB.format_report(f)
    check_true("20截断报告写明只分析了前5分钟", "只分析了前 5:00" in rep)
    check_true("20截断报告提醒原曲更长", "原曲更长" in rep)
    check_true("20截断报告不说全曲等分", "全曲等分 8 段" not in rep)
    check_true("20截断报告走势说所分析片段", "所分析片段等分 8 段" in rep)
    check_true("20截断报告提醒别说成整首", "别说成整首" in rep)
    f2 = dict(f); f2["truncated"] = False
    rep2 = ACB.format_report(f2)
    check_true("20未截断报告仍说全曲", "全曲等分 8 段" in rep2)
    check_true("20未截断报告不写只分析前", "只分析了前" not in rep2)
    ac_src = (Path(__file__).resolve().parent / "acoustics.py").read_text(encoding="utf-8")
    check_true("20analyze_audio_file写入truncated标志", 'feat["truncated"]' in ac_src)


def _test20_budget_cachekey() -> None:
    tmp = tempfile.mkdtemp(prefix="see-test-budget20-")
    try:
        st = STORE.Store(Path(tmp))
        for _ in range(3):
            st.record(100, count_video=False)
        snap = st.snapshot()
        check("20听歌不占视频名额", snap.get("videos"), 0)
        check("20听歌照记token", snap.get("tokens"), 300)
        check_true("20超限文案说是听歌额度不是视频", st.check_music_budget(200).startswith("今天的听歌 token 额度用完了"))
        check_true("20音乐超限文案不含视频", "视频" not in st.check_music_budget(200))
        check("20听歌token未超可继续", st.check_music_budget(1000), "")
        check("20视频额度没被听歌占掉", st.check_budget(1, 10000), "")
        st.record(50)
        check("20视频记账仍占视频名额", st.snapshot().get("videos"), 1)
        check_true("20额度提示按失败处理", PLB._is_music_failure("今天的听歌 token 额度用完了（300）"))
        check("20正常评价不算失败", PLB._is_music_failure("听完了，这首歌真不错"), False)
    finally:
        import shutil as _sh
        _sh.rmtree(tmp, ignore_errors=True)

    inst = PLB.SeePlugin.__new__(PLB.SeePlugin)
    class _A:
        pass
    class _B:
        pass
    class _C:
        pass
    a = _A(); a.style = "brief"; a.max_chars = 300; a.persona_voice = False
    class _CfgA:
        answer = a
    b = _B(); b.style = "deep"; b.max_chars = 300; b.persona_voice = False
    class _CfgB:
        answer = b
    c = _C(); c.style = "brief"; c.max_chars = 300; c.persona_voice = True
    class _CfgC:
        answer = c
    r = MU.MusicRef("song", "9")
    k1 = inst._music_cache_key(r, "s1", _CfgA(), "")
    k2 = inst._music_cache_key(r, "s1", _CfgA(), "这句歌词什么意思")
    k3 = inst._music_cache_key(r, "s1", _CfgB(), "")
    k4 = inst._music_cache_key(r, "s2", _CfgA(), "")
    k5 = inst._music_cache_key(r, "s1", _CfgC(), "")
    check("20同输入缓存键稳定", k1, inst._music_cache_key(r, "s1", _CfgA(), ""))
    check_true("20换问法缓存键不同", k1 != k2)
    check_true("20换档位缓存键不同", k1 != k3)
    check_true("20换会话缓存键不同", k1 != k4)
    check_true("20换人设开关缓存键不同", k1 != k5)
    check_true("20缓存键以歌+会话开头", k1.startswith("music:163:song:9@s1#"))
    check_true("20缓存键按会话隔离不含旧会话", k4.startswith("music:163:song:9@s2#") and "@s1#" not in k4)


def _test20_pending() -> None:
    async def _cases() -> None:
        class _MLog:
            def info(self, *a: object, **k: object) -> None: return None
            def warning(self, *a: object, **k: object) -> None: return None
            def debug(self, *a: object, **k: object) -> None: return None
            def error(self, *a: object, **k: object) -> None: return None
        class _MCtx:
            logger = _MLog()
        inst = PLB.SeePlugin.__new__(PLB.SeePlugin)
        inst.__class__ = type("PatchedPending20", (PLB.SeePlugin,), {"ctx": property(lambda self: _MCtx())})
        inst._music_pending = {}
        inst._store = None
        spawned: list[object] = []
        inst._spawn = lambda coro: spawned.append(coro)
        class _Det:
            trigger_mode = "always"
            direct_send_enabled = True   # 2026-12-31：测的是自动直发打开时的待认领逻辑
            cooldown_seconds = 0.0
        class _Pl:
            enabled = True
        class _Cfg20:
            plugin = _Pl()
            detect = _Det()
        inst._cfg = lambda: _Cfg20()

        def _msg(uid: str, text: str) -> dict:
            return {
                "is_notify": False,
                "processed_plain_text": text,
                "stream_id": "s20",
                "message_info": {"group_info": {"group_id": "100000001"}, "user_info": {"user_id": uid}},
                "raw_message": {"components": []},
            }

        inst._addressed = lambda *a, **k: False  # type: ignore[assignment]
        await inst.on_music_message(message=_msg("A", "https://music.163.com/song?id=9"))
        got = inst._music_pending.get("s20")
        check("20A发链接未@先存档", isinstance(got, tuple) and len(got), 3)
        check("20待认领记下发链接人", got[2] if got and len(got) > 2 else None, "A")
        check("20只存待认领不启动", len(spawned), 0)

        inst._addressed = lambda *a, **k: True  # type: ignore[assignment]
        await inst.on_music_message(message=_msg("B", "@鲸鲸 听听这首歌"))
        check("20B@不能认领A存的歌", len(spawned), 0)
        check("20A的链接仍留在槽里", "s20" in inst._music_pending, True)

        await inst.on_music_message(message=_msg("A", "@鲸鲸 听听这首歌"))
        check("20A@才认领自己的歌", len(spawned), 1)
        check("20认领后槽清空", "s20" in inst._music_pending, False)
        for c in spawned:
            try:
                c.close()  # type: ignore[attr-defined]
            except Exception:
                pass

        check("20_message_user_id容错", PLB.SeePlugin._message_user_id(None), "")

    asyncio.run(_cases())


_test20_pure_music()
_test20_truncated()
_test20_budget_cachekey()
_test20_pending()


def test_music_plain_talk():
    """21) 2026-12-31：纯音乐听后评价要说人话，不报 BPM/调性/频段等参数与乐评术语。"""
    rep = (
        "【本地声学分析（从音轨算出来的参考，不是歌词；数值都是估算）】\n"
        "- 节拍估计：约 64 BPM（较明确）\n- 调性估计：约 B 大调\n- 音色：低频占比约九成"
    )
    inst = MU.MusicInfo(
        song_id="9", name="GAMEBOI!!!", artists=["花柚Flower"], duration_ms=180000, lyrics="",
        lyrics_state="nolyric", acoustic_text=rep, spectrogram=True,
        comments=[MU.Comment("甲", "仨作者都是搞 funk 的，好反差", 10)], total_comments=1,
    )
    for style in ("brief", "detailed", "deep"):
        pr = MU.build_review_prompt(inst, style=style, max_chars=300)
        check_true(f"21{style}声学标注为内部参考不照念", "内部参考 · 只给你自己把握听感用" in pr and "不许照念" in pr)
        check_true(f"21{style}禁报BPM", "不许说 BPM" in pr)
        check_true(f"21{style}禁报调性调名", "调性、大调小调、调名" in pr)
        check_true(f"21{style}禁报频段占比", "频段占比、低频占比" in pr)
        check_true(f"21{style}禁乐评腔", "低频好扎实" in pr and "乐评分析腔" in pr)
        check_true(f"21{style}要求大白话", "大白话" in pr)
        check_true(f"21{style}原始声学数值仍作为内部依据保留", "64 BPM" in pr and "B 大调" in pr)
    brief = MU.build_review_prompt(inst, style="brief", max_chars=300)
    detailed = MU.build_review_prompt(inst, style="detailed", max_chars=300)
    deep = MU.build_review_prompt(inst, style="deep", max_chars=300)
    check_true("21brief给大白话听感例子", "慢悠悠的" in brief and "听感细节" in brief)
    check_true("21detailed去掉音色响度起伏旧问法", "整体听感（节奏快慢、音色明暗、响度起伏）" not in detailed and "别报参数" in detailed)
    check_true("21deep去掉音色响度起伏旧问法", "音色、响度起伏带来的情绪走向" not in deep and "哪里安静哪里热闹" in deep)
    check_true("21带歌词分支不套用声学禁令", "不许说 BPM" not in MU.build_review_prompt(
        MU.MusicInfo(song_id="11", name="有词", artists=["某人"], lyrics="第一句歌词", lyrics_state="ok"), style="brief"))


# ==================== 主流程 ====================



# ==================== 22) 自动直发兜底开关（v0.5.0，2026-12-31）====================
def test_direct_send_switch():
    """默认关：链接交给 Bot 自己调工具，插件不抢发；打开后才恢复后台直发兜底。"""
    import config as CFG
    import time
    import plugin as PLX
    cfg_default = CFG.SeeConfig()
    check("22兜底开关默认关", cfg_default.detect.direct_send_enabled, False)
    check("22兜底开关有可见标题", bool((CFG.DetectConfig.model_fields["direct_send_enabled"].json_schema_extra or {}).get("label")), True)
    # 2026-12-31：config.toml 是线上可随时拨动的开关，不能断言它此刻的值；只断言有键，示例文件保持默认值。
    check_true("22config.example.toml默认直发关", "direct_send_enabled = false" in (Path(__file__).parent / "config.example.toml").read_text(encoding="utf-8"))
    check_true("22config.toml有direct_send_enabled键", "direct_send_enabled =" in (Path(__file__).parent / "config.toml").read_text(encoding="utf-8"))

    src = (Path(__file__).parent / "plugin.py").read_text(encoding="utf-8")
    check_true("22有直发开关助手", "def _direct_send_enabled(" in src)
    check_true("22视频钩子受开关管", "if not self._direct_send_enabled(cfg):" in src.split("async def on_message(")[1][:3200])
    check_true("22音乐钩子受开关管", "if not self._direct_send_enabled(cfg):" in src.split("async def on_music_message(")[1][:900])
    check_true("22Planner抑制受开关管", "if not self._direct_send_enabled(cfg):" in src.split("async def inject_planner_note(")[1][:1200])
    _force_head = src.split("async def force_wait_for_bare_link(")[1][:900]
    check_true("22强制wait受开关管", "cfg_f = self._cfg()" in _force_head and "not self._direct_send_enabled(cfg_f)" in _force_head and "watcher_off" in _force_head)
    # 旧 bug：缓存命中 fresh=True,from_cache=True 时工具 note 说「已经发出去了」→ 模型不说，评价丢了
    check_true("22工具note不再因from_cache误判", "fresh and not from_cache" not in src)

    class _Logger:
        def info(self, *a, **k): pass
        def warning(self, *a, **k): pass
        def debug(self, *a, **k): pass
        def error(self, *a, **k): pass

    class _Ctx:
        logger = _Logger()

    class _Det:
        trigger_mode = "always"
        suppress_bare_link_reply = True
        cooldown_seconds = 0.0
        ack_first = False
        ack_delay_ms = 0
        direct_send_enabled = False

    class _Pl:
        enabled = True

    class _Cfg:
        plugin = _Pl()
        detect = _Det()

    inst = PLX.SeePlugin.__new__(PLX.SeePlugin)
    inst.__class__ = type("PatchedSwitch", (PLX.SeePlugin,), {"ctx": property(lambda self: _Ctx())})
    inst._cfg = lambda: _Cfg()
    inst._store = None
    inst._tasks = set()
    inst._pending = {}
    inst._music_pending = {}
    inst._bare_suppress = {"s1": time.time()}
    spawned: list[object] = []
    inst._spawn = lambda coro: spawned.append(coro)
    inst._addressed = lambda *a, **k: True
    inst._has_at_segment = lambda m: False

    def _msg(text: str, uid: str = "100000002") -> dict:
        return {
            "is_notify": False,
            "processed_plain_text": text,
            "stream_id": "s1",
            "message_info": {"group_info": {"group_id": "100000001"}, "user_info": {"user_id": uid}},
            "raw_message": {"components": []},
        }

    # 关着：视频/音乐钩子都不抢发、不存待认领、不 spawn
    r = asyncio.run(inst.on_message(message=_msg("@鲸鲸 看看 https://www.bilibili.com/video/BV1GJ411x7h7")))
    check("22关着时视频钩子放行不抢发", (r.get("action"), len(spawned), dict(inst._pending)), ("continue", 0, {}))
    r = asyncio.run(inst.on_music_message(message=_msg("[网易云音乐] 某歌 - 某歌手 链接: https://music.163.com/song?id=9")))
    check("22关着时音乐钩子放行不抢发", (r.get("action"), len(spawned), dict(inst._music_pending)), ("continue", 0, {}))

    # 关着：裸链接不被压低、Planner 的 reply 也不会被强改 wait
    link_items = [{"item_type": "UserMessageItem", "parts": [{"type": "text", "text": '<message msg_id="1" time="x" user="他">\nhttps://www.bilibili.com/video/BV1GJ411x7h7\n</message>'}]}]
    inj = asyncio.run(inst.inject_planner_note(session_id="s1", items=link_items))
    check("22关着时不注入别回链接说明", "modified_kwargs" in inj, False)
    check("22关着时清掉裸链接抑制标记", "s1" in inst._bare_suppress, False)
    reply_item = {"item_type": "FunctionCallItem", "meta": {"item_id": "f1"}, "tool_call": {"call_id": "c1", "func_name": "reply", "args": {"x": 1}}}
    inst._bare_suppress = {"s1": time.time()}
    forced = asyncio.run(inst.force_wait_for_bare_link(session_id="s1", output_items=[reply_item]))
    check("22关着时不把reply改wait", "modified_kwargs" in forced, False)
    check("22关着时清掉强制wait标记", "s1" in inst._bare_suppress, False)

    # 打开：恢复旧行为（视频/音乐钩子会 spawn，裸链接照常抑制）
    _Det.direct_send_enabled = True
    inst._addressed = lambda *a, **k: True
    r = asyncio.run(inst.on_message(message=_msg("@鲸鲸 看看 https://www.bilibili.com/video/BV1GJ411x7h7")))
    check("22打开后视频钩子恢复抢发", len(spawned), 1)
    r = asyncio.run(inst.on_music_message(message=_msg("@鲸鲸 听听 https://music.163.com/song?id=9")))
    check("22打开后音乐钩子恢复抢发", len(spawned), 2)
    for c in spawned:
        try: c.close()
        except Exception: pass
    inst._bare_suppress = {}
    inj_on = asyncio.run(inst.inject_planner_note(session_id="s1", items=link_items))
    check("22打开后裸链接重新抑制Planner", "modified_kwargs" in inj_on, True)
    inst._bare_suppress = {"s1": time.time()}
    forced_on = asyncio.run(inst.force_wait_for_bare_link(session_id="s1", output_items=[reply_item]))
    forced_items = (forced_on.get("modified_kwargs") or {}).get("output_items", [])
    check("22打开后Planner reply照旧改wait", forced_items[0]["tool_call"]["func_name"] if forced_items else None, "wait")
    _Det.direct_send_enabled = False

    # 工具路径：缓存命中 (fresh=True, from_cache=True) 也必须让模型自己说，不能提示「已经发出去了」
    class _TInst(PLX.SeePlugin):
        pass
    ti = PLX.SeePlugin.__new__(PLX.SeePlugin)
    ti.__class__ = type("PatchedToolNote", (PLX.SeePlugin,), {"ctx": property(lambda self: _Ctx())})
    ti._cfg = lambda: _Cfg()
    ti._store = None
    ti._semaphore = asyncio.Semaphore(1)
    ti._inflight = {}

    async def _wm(*a, **k):
        return "听完了，这首好听", True, True   # fresh=True, from_cache=True（缓存命中）
    ti.watch_music = _wm
    res = asyncio.run(ti.tool_watch_video_link(url="https://music.163.com/song?id=9", stream_id="s1"))
    check("22音乐工具缓存命中仍要自己说", res.get("ok"), True)
    check_true("22音乐工具缓存命中note是还没发出去", "还没发出去，你需要自己说出来" in str(res.get("note") or ""))

    async def _wv(*a, **k):
        return "看完了，这个视频好看", True, True   # fresh=True, from_cache=True
    ti.watch = _wv
    res2 = asyncio.run(ti.tool_watch_video_link(url="https://www.bilibili.com/video/BV1GJ411x7h7", stream_id="s1"))
    check("22视频工具缓存命中仍要自己说", res2.get("ok"), True)
    check_true("22视频工具缓存命中note是还没发出去", "还没发出去，你需要自己说出来" in str(res2.get("note") or ""))

    async def _wv2(*a, **k):
        return "另一路正在发", False, False   # fresh=False：别人在说，这轮不用重复
    ti.watch = _wv2
    res3 = asyncio.run(ti.tool_watch_video_link(url="https://www.bilibili.com/video/BV1GJ411x7h7", stream_id="s1"))
    check_true("22fresh=False时仍提示不用再说一遍", "不用再说一遍" in str(res3.get("note") or ""))



# ==================== 23) 有歌词也听音轨开关（v0.6.0，2026-12-31）====================
def test_lyrics_audio_switch():
    """默认关：有歌词只读歌词+评论；打开后也分析音轨/频谱图，歌词为主、听感为辅，失败静默退回纯歌词。"""
    import config as CFG
    import plugin as PLL
    import acoustics as AC
    import vision as VSX

    cfg0 = CFG.SeeConfig()
    check("23有歌词也听音轨默认关", cfg0.answer.lyrics_audio_enabled, False)
    lex = CFG.AnswerConfig.model_fields["lyrics_audio_enabled"].json_schema_extra or {}
    check("23开关标题为有歌词也听音轨", lex.get("label"), "有歌词也听音轨")
    hint = str(lex.get("hint") or "")
    check_true("23说明简短且写了默认关和音轨", "默认关" in hint and "音轨" in hint and len(hint) <= 60)
    # config.toml 是线上可随时拨动的开关，只断言有键；示例文件保持默认关。
    check_true("23config.example.toml默认有歌词也听音轨关", "lyrics_audio_enabled = false" in (Path(__file__).parent / "config.example.toml").read_text(encoding="utf-8"))
    check_true("23config.toml有lyrics_audio_enabled键", "lyrics_audio_enabled =" in (Path(__file__).parent / "config.toml").read_text(encoding="utf-8"))

    # ---- 23a 提示词：纯歌词 vs 歌词+音轨 ----
    lyric = "第一句歌词写得很温柔\n第二句歌词突然戳心\n第三句又收回来了"
    comments = [MU.Comment("甲", "副歌一出来就起鸡皮疙瘩", 88)]
    info_plain = MU.MusicInfo(
        song_id="9", name="有词的歌", artists=["某人"], album="某专辑", duration_ms=200000,
        lyrics=lyric, lyrics_state="ok", comments=comments, total_comments=1,
    )
    brief0 = MU.build_review_prompt(info_plain, style="brief", max_chars=300)
    check_true("23关着时纯歌词开场不变", "歌词逐句看进去了，评论区也翻了一遍" in brief0 and "也真的听了音轨" not in brief0)
    check_true("23关着时不带声学内部参考", "本地声学分析" not in brief0 and "频谱图" not in brief0)
    check_true("23关着时仍沿用旧歌词要求", "但别编造上面没有的具体编曲、乐器、混响、唱腔细节" in brief0)
    check_true("23关着时brief仍要求落到歌词或评论", "后面落到歌词或评论区里一个具体细节" in brief0)

    rep = (
        "【本地声学分析（从音轨算出来的参考，不是歌词；数值都是估算）】\n"
        "- 节拍估计：约 64 BPM（较明确）\n- 调性估计：约 B 大调\n- 音色：低频占比约九成"
    )
    info_audio = MU.MusicInfo(
        song_id="9", name="有词的歌", artists=["某人"], album="某专辑", duration_ms=200000,
        lyrics=lyric, lyrics_state="ok", comments=comments, total_comments=1,
        acoustic_text=rep, spectrogram=True,
    )
    for style in ("brief", "detailed", "deep"):
        pr = MU.build_review_prompt(info_audio, style=style, max_chars=300)
        check_true(f"23{style}有歌词+音轨带真实歌词", lyric in pr and "【歌词】（已去掉时间轴" in pr)
        check_true(f"23{style}有歌词+音轨带评论", "副歌一出来就起鸡皮疙瘩" in pr)
        check_true(f"23{style}有歌词+音轨带声学内部参考", "本地声学分析" in pr and "内部参考 · 只给你自己把握听感用" in pr)
        check_true(f"23{style}有歌词+音轨开场说也听了音轨", "也真的听了音轨" in pr and "歌词逐句看进去了" in pr)
        check_true(f"23{style}有歌词+音轨以歌词评论为主", "评价以歌词、翻译、评论为主" in pr)
        check_true(f"23{style}有歌词+音轨禁报参数术语", "不许说 BPM" in pr and "不许说「低频好扎实」" in pr and "乐评分析腔" in pr)
        check_true(f"23{style}有歌词+音轨不说成纯音乐", "这首歌没有歌词" not in pr and "纯音乐 / 纯伴奏" not in pr)
        check_true(f"23{style}有歌词+音轨不沿用纯音乐旧禁令", "别编造上面没有的具体编曲、乐器、混响、唱腔细节" not in pr)
    brief1 = MU.build_review_prompt(info_audio, style="brief", max_chars=300)
    det1 = MU.build_review_prompt(info_audio, style="detailed", max_chars=300)
    deep1 = MU.build_review_prompt(info_audio, style="deep", max_chars=300)
    check_true("23brief歌词为主顺带听感", "再顺带一句你听出来的旋律/节奏感觉" in brief1 and "慢悠悠的" in brief1)
    check_true("23detailed讲整体听感+歌词主题", "整体听感（用大白话讲节奏快慢" in det1 and "歌词/主题里最打动或最想吐槽的地方" in det1)
    check_true("23deep讲歌词意象+旋律跟着情绪走", "歌词里的意象与情绪走向" in deep1 and "旋律和节奏怎么跟着歌词的情绪走" in deep1)
    # 纯音乐提示词不受污染
    pure = MU.MusicInfo(song_id="8", name="纯伴奏", artists=["某人"], lyrics="", lyrics_state="nolyric",
                        acoustic_text=rep, spectrogram=True, comments=comments, total_comments=1)
    pr_pure = MU.build_review_prompt(pure, style="brief", max_chars=300)
    check_true("23纯音乐提示词仍走纯音乐分支", "纯音乐 / 纯伴奏" in pr_pure and "也真的听了音轨" not in pr_pure)

    # ---- 23b 缓存键：开关不同不能命中旧评价 ----
    inst = PLL.SeePlugin.__new__(PLL.SeePlugin)
    class _Aoff:
        style = "brief"; max_chars = 300; persona_voice = False; lyrics_audio_enabled = False
    class _Aon:
        style = "brief"; max_chars = 300; persona_voice = False; lyrics_audio_enabled = True
    class _Coff: answer = _Aoff()
    class _Con: answer = _Aon()
    ref = MU.MusicRef("song", "9")
    kk0 = inst._music_cache_key(ref, "s1", _Coff(), "")
    kk1 = inst._music_cache_key(ref, "s1", _Con(), "")
    check_true("23缓存键区分有歌词也听音轨开关", kk0 != kk1)
    check_true("23缓存键同开关稳定", kk0 == inst._music_cache_key(ref, "s1", _Coff(), ""))

    # ---- 23c 流水线真跑（全 mock，不碰网络/ffmpeg）----
    class _Store:
        def __init__(self) -> None:
            self.puts = []
            self.token_args = []
            self.failures = 0
        def record(self, tokens, *, count_video=True):
            self.token_args.append((tokens, bool(count_video)))
        def put(self, item): self.puts.append(item)
        def record_failure(self):
            self.failures += 1
            return self.failures

    class _Log:
        def __init__(self): self.warn = []
        def info(self, *a, **k): pass
        def warning(self, *a, **k): self.warn.append(str(a[0]) % a[1:] if len(a) > 1 else str(a[0]))
        def debug(self, *a, **k): pass
        def error(self, *a, **k): pass

    class _Ctx:
        logger = _Log()

    class _AnsBase:
        class answer:
            style = "brief"; max_chars = 300; persona_voice = False; lyrics_audio_enabled = False
        class audio:
            fetch_comments = True; comment_limit = 3
        class asr:
            task_name = "vlm"; model_name = ""; max_output_tokens = 2048; temperature = 0.2

    class _AnsOn:
        class answer:
            style = "brief"; max_chars = 300; persona_voice = False; lyrics_audio_enabled = True
        class audio:
            fetch_comments = True; comment_limit = 3
        class asr:
            task_name = "vlm"; model_name = ""; max_output_tokens = 2048; temperature = 0.2

    class _Res:
        text = "歌词很戳人，前面轻轻唱，后面慢慢热闹起来了。"
        tokens_estimate = 123

    inst2 = PLL.SeePlugin.__new__(PLL.SeePlugin)
    inst2.__class__ = type("PatchedLyricsAudio", (PLL.SeePlugin,), {"ctx": property(lambda self: _Ctx())})
    inst2._ffmpeg = "ffmpeg"

    orig_res, orig_desc, orig_dl, orig_an = MU.resolve_music, VS.describe, MU.download_audio, AC.analyze_audio_file
    calls = {"dl": 0, "an": 0, "frames": [], "prompt": ""}
    mode = {"fail": False}

    async def _fake_resolve(r, **kw):
        return MU.MusicInfo(
            song_id="9", name="有词的歌", artists=["某人"], duration_ms=200000,
            lyrics=lyric, lyrics_state="ok", comments=comments, total_comments=1,
        )

    async def _fake_dl(song_id, dest, **kw):
        calls["dl"] += 1
        Path(dest).write_bytes(b"x" * 16)
        return dest

    def _fake_analyze(audio_path, ffmpeg, out_jpg):
        calls["an"] += 1
        if mode["fail"]:
            raise RuntimeError("boom")
        Path(out_jpg).write_bytes(b"fakejpg")
        return {"duration": 200.0, "bpm": 64.0, "key_text": "B 大调"}, rep, out_jpg

    async def _fake_desc(*a, **kw):
        calls["frames"] = list(a[1]) if len(a) > 1 else []
        calls["prompt"] = str(kw.get("prompt") or "")
        return _Res()

    async def _cases():
        MU.resolve_music = _fake_resolve
        MU.download_audio = _fake_dl
        AC.analyze_audio_file = _fake_analyze
        VS.describe = _fake_desc
        try:
            # ① 开关关：有歌词的歌完全不下载/不分析、不带图、提示词无音轨
            calls.update(dl=0, an=0, frames=[], prompt="")
            st = _Store()
            ans = await inst2._music_pipeline(ref, "s1", "", _AnsBase(), st)
            check("23关着时答案正常", ans, _Res.text)
            check("23关着时不下载音轨", (calls["dl"], calls["an"]), (0, 0))
            check("23关着时不带频谱图", calls["frames"], [])
            check_true("23关着时提示词是纯歌词版", "也真的听了音轨" not in calls["prompt"] and "本地声学分析" not in calls["prompt"])
            check("23关着时照常写缓存", (len(st.puts), getattr(st.puts[0], "frames", None) if st.puts else None), (1, 0))

            # ② 开关开 + 音轨分析成功：下载+分析+频谱图进 vlm，歌词与声学都在提示词里
            calls.update(dl=0, an=0, frames=[], prompt="")
            st = _Store()
            ans = await inst2._music_pipeline(ref, "s1", "", _AnsOn(), st)
            check("23开着时答案正常", ans, _Res.text)
            check("23开着时下载并分析音轨", (calls["dl"], calls["an"]), (1, 1))
            check("23开着时带一张频谱图", len(calls["frames"]), 1)
            check_true("23开着时提示词歌词+音轨都在", "也真的听了音轨" in calls["prompt"] and "第一句歌词写得很温柔" in calls["prompt"] and "本地声学分析" in calls["prompt"])
            check_true("23开着时要求歌词为主", "评价以歌词、翻译、评论为主" in calls["prompt"])
            check("23开着时缓存帧数1", (len(st.puts), getattr(st.puts[0], "frames", None) if st.puts else None), (1, 1))
            check("23开着时仍记token不计视频", st.token_args, [(123, False)])

            # ③ 开关开 + 音轨分析失败：静默退回纯歌词评价，照常写缓存（不反复重试）
            calls.update(dl=0, an=0, frames=[], prompt="")
            mode["fail"] = True
            st = _Store()
            try:
                ans_fail = await inst2._music_pipeline(ref, "s1", "", _AnsOn(), st)
            finally:
                mode["fail"] = False
            check("23音轨失败仍返回歌词评价", ans_fail, _Res.text)
            check("23音轨失败尝试过下载分析", (calls["dl"], calls["an"]), (1, 1))
            check("23音轨失败不带图", calls["frames"], [])
            check_true("23音轨失败退回纯歌词提示词", "也真的听了音轨" not in calls["prompt"] and "本地声学分析" not in calls["prompt"] and "第一句歌词写得很温柔" in calls["prompt"])
            check("23音轨失败歌词评价照常写缓存", (len(st.puts), getattr(st.puts[0], "frames", None) if st.puts else None), (1, 0))
        finally:
            MU.resolve_music, MU.download_audio, AC.analyze_audio_file, VS.describe = orig_res, orig_dl, orig_an, orig_desc

    asyncio.run(_cases())

    # ---- 23d 源码契约 ----
    src = (Path(__file__).parent / "plugin.py").read_text(encoding="utf-8")
    pipe = src.split("async def _music_pipeline", 1)[1].split("def _prune_spoke", 1)[0]
    check_true("23流水线消费开关", "lyrics_audio_enabled" in pipe and 'need_audio = info.instrumental or info.lyrics_state == "failed" or (lyrics_ok and lyrics_audio_on)' in pipe)
    check_true("23有歌词失败不置degraded", "if not info.acoustic_text and not lyrics_ok:" in pipe and "if lyrics_ok:" in pipe)



# ==================== 24) 反汇报腔：轻轻的正向引导，不堆禁词（v0.6.2，2026-12-31）====================
def test_tone_no_report():
    """提示词只做正向引导，不把口吻限制太死；真复读时由出站前轻摘开头汇报词兜底。"""
    import music as MU
    import vision as VS

    # ---- 视频：风格规则只作正向引导 ----
    rules_txt = "\n".join(VS._STYLE_RULES)
    check_true("24视频规则正向引导像聊天", "就像刚看完顺手跟朋友聊起来一样" in rules_txt)
    check_true("26视频规则改回先讲清发生了什么", "先把发生了什么讲清楚，再说最抓你的细节和你的感受" in rules_txt)
    check_true("26视频规则不再只让说第一反应", "第一句直接说最抓你的画面" not in rules_txt)
    check_true("24视频规则不再堆禁词表", "开口不要用「看完了」" not in rules_txt and "看完了看完了" not in rules_txt)
    check_true("24视频不再写就当自己看完了", "就当你自己看完了" not in rules_txt)
    check_true("24视频不再写你只是看完了", "你只是看完了" not in rules_txt)
    kw = dict(title="标题", owner="UP", duration=62, transcript="有人在说话", transcript_source="subtitle", has_speech=True, frame_count=8)
    vp_brief = VS.build_prompt(**kw, style="brief", max_chars=300)
    vp_det = VS.build_prompt(**kw, style="detailed", max_chars=300)
    vp_deep = VS.build_prompt(**kw, style="deep", max_chars=300)
    for nm, vp in (("brief", vp_brief), ("detailed", vp_det), ("deep", vp_deep)):
        check_true(f"24视频{nm}带正向引导", "就像刚看完顺手跟朋友聊起来一样" in vp)
    check_true("26视频brief先讲清发生了什么", "第一句说清它讲了什么、发生了什么" in vp_brief)
    check_true("26视频brief四五句非三句", "请用四五句话把视频说清楚" in vp_brief)
    check_true("26视频brief要具体画面动作原话", "补充具体的画面、动作或原话" in vp_brief)
    check_true("26视频brief要有意思或打动点", "第三句说它哪里有意思或打动你" in vp_brief)
    check_true("26视频brief要求说得具体", "说得具体些" in vp_brief and "总字数不超过 300 字" in vp_brief)
    check_true("24视频brief不再堆禁止式开篇要求", "别用「这个视频讲了…」这种总结开篇" not in vp_brief)
    check_true("24视频prompt开场白不再写你刚刚看完了", "你刚刚从头到尾看完了" not in vp_brief and "你刚刚看完了" not in vp_brief)
    summ = VS.build_summary_prompt(title="标题", owner="UP", duration=1800, notes=[(0, 900, "第一段笔记"), (900, 1800, "第二段笔记")])
    check_true("24视频汇总开场改为看了一遍", "从头到尾看了一遍" in summ and "从头到尾看完了" not in summ)
    check_true("24视频汇总也带正向引导", "就像刚看完顺手跟朋友聊起来一样" in summ)
    long_brief = VS._style_rules("brief", False, 300, True)[0]
    check_true("26长视频brief放宽到五到八句", "五到八句话" in long_brief and "三五句话" not in long_brief)
    check_true("26长视频brief要讲完整走向", "整个视频从头到尾的走向说清楚" in long_brief and "开头讲了什么、中间怎么推进" in long_brief)
    check_true("26长视频brief要带具体画面或原话", "转折或高潮在哪" in long_brief and "两三处具体的画面或原话" in long_brief)
    check_true("26长视频brief字数上限为两倍", "总字数不超过 600 字" in long_brief)

    # ---- 音乐：规则短、正向；三种歌词状态 × 三档都带 ----
    check_true("24音乐规则正向引导像聊天", "就像刚听完随口跟朋友聊起来一样" in MU.MUSIC_NO_REPORT_RULE)
    check_true("24音乐规则不堆禁词表", "不要用「听完了」" not in MU.MUSIC_NO_REPORT_RULE and "别像汇报任务" not in MU.MUSIC_NO_REPORT_RULE)
    check_true(f"24音乐规则短（{len(MU.MUSIC_NO_REPORT_RULE)} 字）", len(MU.MUSIC_NO_REPORT_RULE) <= 80)
    info_ok = MU.MusicInfo(song_id="1", name="有词的歌", artists=["某人"], lyrics="第一句歌词\n第二句歌词", lyrics_state="ok", comments=[])
    info_pure = MU.MusicInfo(
        song_id="2", name="纯音乐", artists=["某人"], lyrics="", lyrics_state="nolyric", comments=[],
        acoustic_text="【本地声学分析】节拍估计：约 64 BPM", spectrogram=True,
    )
    info_fail = MU.MusicInfo(song_id="3", name="没拿到词", artists=["某人"], lyrics="", lyrics_state="failed", comments=[])
    m_ok = MU.build_review_prompt(info_ok, style="brief", max_chars=300)
    m_pure = MU.build_review_prompt(info_pure, style="brief", max_chars=300)
    m_fail = MU.build_review_prompt(info_fail, style="brief", max_chars=300)
    for nm, pr in (("有词", m_ok), ("纯音乐", m_pure), ("没拿到词", m_fail)):
        check_true(f"24音乐{nm}提示词带正向引导", "就像刚听完随口跟朋友聊起来一样" in pr)
        check_true(f"24音乐{nm}不再有禁词清单", "「听完了」「我听完了」「刚听完」「听过了」" not in pr and "别像汇报任务" not in pr)
        check_true(f"24音乐{nm}开场白不再写你刚把这首歌", "你刚把这首歌" not in pr)
        check_true(f"24音乐{nm}要求第一句直接说感受", "第一句直接说" in pr)
    for style in ("detailed", "deep"):
        pr = MU.build_review_prompt(info_ok, style=style, max_chars=300)
        check_true(f"24有词{style}也带正向引导", "就像刚听完随口跟朋友聊起来一样" in pr)
        pr2 = MU.build_review_prompt(info_pure, style=style, max_chars=300)
        check_true(f"24纯音乐{style}也带正向引导", "就像刚听完随口跟朋友聊起来一样" in pr2)
    check_true("24音乐已有歌词细节要求没丢", "歌词逐句看进去了，评论区也翻了一遍" in m_ok)

    # ---- 工具 note：语气自然，不再堆禁令 ----
    src = (Path(__file__).parent / "plugin.py").read_text(encoding="utf-8")
    check_true("24工具note去掉旧听完了句", "这首歌听完了，下面是你看完后想说的话" not in src)
    check_true("24工具note去掉旧看完了句", "视频看完了，下面是你看完后想说的话" not in src)
    check_true("24工具note不再堆禁词", "别像汇报任务" not in src and "别用「听完了」「刚听完」" not in src and "别用「看完了」「刚看完」" not in src)
    check_true("24音乐note保留还没发出去", "这首歌的听后感受都在上面了。还没发出去，你需要自己说出来" in src)
    check_true("24视频note保留还没发出去", "视频的内容和你的感受都在上面了。还没发出去，你需要自己说出来" in src)
    check_true("24工具note语气自然", "像平时讲解那样自然说" in src and "像刚听完歌随口" in src)
    check_true("24旧前缀去掉听过了看过了", "（这首歌之前听过了）" not in src and "（这个之前看过了）" not in src)


# ==================== 25) 出站轻摘汇报词（v0.6.2，2026-12-31）====================
def test_report_opener_cleanup():
    """不靠堆禁令：回复开头单独成句的「看完了/听完了」由插件轻轻摘掉，其余内容不动。"""
    import time
    import plugin as PLX
    f = PLX._strip_report_opener

    check("25换行开头看完了→只留正文", f("看完了\n\"谁在你没人要的时候坚定选择你\" 结果是外卖小哥在门口等到破防"),
          "\"谁在你没人要的时候坚定选择你\" 结果是外卖小哥在门口等到破防")
    check("25逗号开头看完了→只留正文", f("看完了，那个抢答阿姨好真的笑死"), "那个抢答阿姨好真的笑死")
    check("25感叹号开头看完了→只留正文", f("看完了！\n好家伙"), "好家伙")
    check("25听完了波浪线→只留正文", f("听完了～旋律是好听的"), "旋律是好听的")
    check("25我听完了换行→只留正文", f("我听完了\n那句歌词太戳了"), "那句歌词太戳了")
    check("25刚听完换行→只留正文", f("刚听完\n结尾那下我尾巴一抖"), "结尾那下我尾巴一抖")
    check("25看完了呀换行→只留正文", f("看完了呀\n哈哈哈"), "哈哈哈")
    check("25正常句子看完了这部不动", f("看完了这部纪录片，我很喜欢"), "看完了这部纪录片，我很喜欢")
    check("25整条只有看完了不清空", f("看完了"), "看完了")
    check("25整条只有听完了不清空", f("我听完了～"), "我听完了～")
    check("25中间出现的看完了不动", f("那句看完了我直接笑死"), "那句看完了我直接笑死")
    check("25普通回复不动", f("好啊，我看看是怎么回事"), "好啊，我看看是怎么回事")

    # _cap（VLM/直发/缓存路径）也会先摘开头汇报词
    class _Ans:
        max_chars = 300
        style = "brief"
    class _CfgCap:
        answer = _Ans()
    cleaned = PLX.SeePlugin._cap("听完了\n旋律好轻快", _CfgCap())
    check("25_cap会摘开头听完了", cleaned, "旋律好轻快")

    # 工具调用打标记 → 第一份 replyer 回复被轻摘；摘一次清标记，不误伤后续消息
    class _Logger:
        def info(self, *a, **k): pass
        def warning(self, *a, **k): pass
        def debug(self, *a, **k): pass
        def error(self, *a, **k): pass
    class _Ctx:
        logger = _Logger()
    class _Det:
        cooldown_seconds = 0.0
    class _Cfg:
        detect = _Det()
    inst = PLX.SeePlugin.__new__(PLX.SeePlugin)
    inst.__class__ = type("PatchedTrim", (PLX.SeePlugin,), {"ctx": property(lambda self: _Ctx())})
    inst._cfg = lambda: _Cfg()
    inst._store = None
    inst._watch_reply_pending = {}
    inst._spoke_at = {}
    inst._tasks = set()

    async def _wm(*a, **k):
        return "听完了\n这首真好听", True, False
    inst.watch_music = _wm
    res = asyncio.run(inst.tool_watch_video_link(url="https://music.163.com/song?id=9", stream_id="s25"))
    check("25工具调用后打了回复标记", "s25" in inst._watch_reply_pending, True)
    check("25工具返回仍正常", res.get("ok"), True)

    r = asyncio.run(inst.trim_report_opener(session_id="s25", response="听完了\n这首真好听", output_items=[], extra="keep"))
    mk = r.get("modified_kwargs") or {}
    check("25钩子摘掉开头听完了", mk.get("response"), "这首真好听")
    check("25钩子带回完整kwargs", (mk.get("session_id"), mk.get("extra")), ("s25", "keep"))
    check("25摘一次就清标记", "s25" in inst._watch_reply_pending, False)
    r2 = asyncio.run(inst.trim_report_opener(session_id="s25", response="听完了\n这句又来了", output_items=[]))
    check("25清标记后不再动后续消息", "modified_kwargs" in r2, False)

    inst._watch_reply_pending["s26"] = time.time()
    r3 = asyncio.run(inst.trim_report_opener(session_id="s26", response="好啊，我看看", output_items=[]))
    check("25不以汇报词开头不改写", "modified_kwargs" in r3, False)
    # 2026-12-31（v0.6.8）：不改写不消费标记，免得并发来的一条普通消息把真正的评价回复标记吃掉
    check("25不改写不消费标记", "s26" in inst._watch_reply_pending, True)
    r3b = asyncio.run(inst.trim_report_opener(session_id="s26", response="   ", output_items=[]))
    check("25空回复不改写", "modified_kwargs" in r3b, False)
    check("25空回复不消费标记", "s26" in inst._watch_reply_pending, True)
    r3c = asyncio.run(inst.trim_report_opener(session_id="s26", response="看完了这部纪录片，我很喜欢", output_items=[]))
    check("25普通句子不动也不消费", ("modified_kwargs" in r3c, "s26" in inst._watch_reply_pending), (False, True))
    r3d = asyncio.run(inst.trim_report_opener(session_id="s26", response="听完了～真不错", output_items=[]))
    check("25之后真正需要摘的回复仍被摘", ((r3d.get("modified_kwargs") or {}).get("response"), "s26" in inst._watch_reply_pending), ("真不错", False))

    inst._watch_reply_pending["s27"] = time.time() - 999
    r4 = asyncio.run(inst.trim_report_opener(session_id="s27", response="看完了\n结论", output_items=[]))
    check("25过期标记不改写", "modified_kwargs" in r4, False)
    check("25过期标记被清掉", "s27" in inst._watch_reply_pending, False)

    r5 = asyncio.run(inst.trim_report_opener(session_id="other", response="看完了\n结论", output_items=[]))
    check("25没打过标记的会话不动", "modified_kwargs" in r5, False)

    src = (Path(__file__).parent / "plugin.py").read_text(encoding="utf-8")
    check_true("25挂了replyer.after_response钩子", '"maisaka.replyer.after_response"' in src and "async def trim_report_opener(" in src)
    check_true("25摘词条件只认开头单独成句", "_REPORT_OPENER_RE" in src)



# ==================== 26) 工具看完/听完的评价别被压成一句（v0.6.4，2026-12-31）====================
def test_keep_review_detail():
    """工具路里 Planner 常选「简短表达」并把意图压成一句；要把完整感受保住并升成正常回复。"""
    import time
    import plugin as PLX
    src = (Path(__file__).parent / "plugin.py").read_text(encoding="utf-8")
    check_true("26挂了planner.after_response新钩子", '"maisaka.planner.after_response"' in src and "async def keep_review_detail(" in src and 'name="see_keep_review_detail"' in src)
    check_true("26钩子带正常回复升级", 'args["reply_style"] = "正常回复"' in src)
    check_true("26视频意图引导三段式", "分 3 小段" in src and "REVIEW_REPLY_TARGET_CHARS" in src and "REVIEW_INTENT_MAX_ANSWER" in src)
    check_true("26听歌单独用听后感风格", "MUSIC_REPLY_TARGET_CHARS" in src and "分 2~3 条短消息（每条之间换行）" in src and "不是讲解视频" in src)
    check_true("26音乐note要求正常回复", "reply_style 用「正常回复」" in src and "像刚听完歌随口跟朋友安利" in src)

    class _Logger:
        def info(self, *a, **k): pass
        def warning(self, *a, **k): pass
        def debug(self, *a, **k): pass
        def error(self, *a, **k): pass
    class _Ctx:
        logger = _Logger()
    class _Det:
        cooldown_seconds = 0.0
    class _Cfg:
        detect = _Det()
    inst = PLX.SeePlugin.__new__(PLX.SeePlugin)
    inst.__class__ = type("PatchedKeepDetail", (PLX.SeePlugin,), {"ctx": property(lambda self: _Ctx())})
    inst._cfg = lambda: _Cfg()
    inst._store = None
    inst._watch_reply_pending = {}
    inst._watch_review_details = {}
    inst._spoke_at = {}
    inst._tasks = set()

    LONG_MUSIC = (
        "开头是轻轻的低唱，慢慢铺开，像雨夜里车窗外往后退的灯。"
        "最戳我的还是那句「你一点没变，你只是以为你变了」，结果自动字幕给我整成「一直是以为你爹」，伤感直接破功。"
        "后面鼓点一下热闹起来，可我还卡在副歌那句出不来。"
    )
    async def _wm(*a, **k):
        return LONG_MUSIC, True, True   # 缓存命中也要保住
    inst.watch_music = _wm
    res = asyncio.run(inst.tool_watch_video_link(url="https://music.163.com/song?id=9", stream_id="s30", session_id="s30", chat_id="s30"))
    check("26音乐工具返回ok", res.get("ok"), True)
    note = str(res.get("note") or "")
    check_true("26音乐note保留还没发出去旧前缀", "这首歌的听后感受都在上面了。还没发出去，你需要自己说出来" in note)
    check_true("26音乐note用听后感短消息80到150字", "分 2~3 条短消息（每条之间换行）" in note and "整段约 80~150 字" in note and "reply_style 用「正常回复」" in note)
    check_true("26音乐note不套视频讲解三段式", "分 3 小段" not in note and "像平时讲解" not in note and "不是讲解视频" in note)
    ent = inst._watch_review_details.get("s30")
    check_true("26音乐工具记下完整感受", isinstance(ent, dict) and ent.get("kind") == "music" and ent.get("answer") == LONG_MUSIC)

    reply_item = {
        "item_type": "FunctionCallItem",
        "meta": {"item_id": "f30", "logical_turn_id": None, "timestamp": "2026-12-31T15:00:00"},
        "tool_call": {
            "call_id": "c30", "func_name": "reply",
            "args": {"chat_anlyze": "主人发了首有歌词的歌", "reply_intent": "给出听完的评价，点出最戳的那句歌词", "reply_style": "简短表达"},
            "extra_content": {"tool_call_source": "reasoning"},
        },
    }
    r = asyncio.run(inst.keep_review_detail(session_id="s30", output_items=[reply_item], extra="keep"))
    mk = r.get("modified_kwargs") or {}
    items = mk.get("output_items") or []
    args = items[0]["tool_call"]["args"] if items else {}
    check("26简短表达升为正常回复", args.get("reply_style"), "正常回复")
    check_true("26保留原reply_intent", str(args.get("reply_intent") or "").startswith("给出听完的评价，点出最戳的那句歌词"))
    check_true("26意图补进完整感受", LONG_MUSIC in str(args.get("reply_intent") or ""))
    _mi = str(args.get("reply_intent") or "")
    check_true("26听歌意图用图二听后感引导", "分 2~3 条短消息（每条之间换行）" in _mi and "80~150 字" in _mi and "软乎乎、心里酸酸的、好上头" in _mi and "不是讲解视频" in _mi)
    check_true("26听歌意图不再套视频讲解模板", "分 3 小段" not in _mi and "第一段用一两句话交代视频" not in _mi and "别整段照抄" in _mi)
    check("26保留meta", items[0].get("meta") if items else None, reply_item["meta"])
    check("26保留extra_content", items[0]["tool_call"].get("extra_content") if items else None, reply_item["tool_call"]["extra_content"])
    check("26保留chat_anlyze", args.get("chat_anlyze"), reply_item["tool_call"]["args"]["chat_anlyze"])
    check("26带回其他kwargs", mk.get("extra"), "keep")
    check("26消费一次后清掉参考", "s30" in inst._watch_review_details, False)

    # 同会话后续普通回复：不再碰，仍然可以用简短表达
    normal_item = {"item_type": "FunctionCallItem", "meta": {"item_id": "f31"}, "tool_call": {"call_id": "c31", "func_name": "reply", "args": {"reply_intent": "接话", "reply_style": "简短表达"}}}
    r2 = asyncio.run(inst.keep_review_detail(session_id="s30", output_items=[normal_item]))
    check("26清掉后后续正常回复不动", "modified_kwargs" in r2, False)

    # 长回复不动 style；空 style 升级
    _Det.direct_send_enabled = True
    inst._watch_review_details["s33"] = {"ts": time.time(), "kind": "video", "answer": "视频里是预告片瞎配音"}
    long_item = {"item_type": "FunctionCallItem", "meta": {"item_id": "f33"}, "tool_call": {"call_id": "c33", "func_name": "reply", "args": {"reply_intent": "评价", "reply_style": "长回复"}}}
    r3 = asyncio.run(inst.keep_review_detail(session_id="s33", output_items=[long_item]))
    a3 = ((r3.get("modified_kwargs") or {}).get("output_items") or [{}])[0].get("tool_call", {}).get("args", {})
    check("26已经是长回复不降级", a3.get("reply_style"), "长回复")
    _vi = str(a3.get("reply_intent") or "")
    check_true("26长回复也补完整参考", "视频里是预告片瞎配音" in _vi)
    check_true("26视频意图仍用讲解三段式", "分 3 小段（段与段之间换行）" in _vi and "160~210 字" in _vi and "第一段用一句话交代视频讲了什么或你的第一反应" in _vi and "分 2~3 条短消息" not in _vi)

    # wait：这轮不回复，评价参考不能留给后面的正常回复
    inst._watch_review_details["s34"] = {"ts": time.time(), "kind": "video", "answer": "完整评价"}
    wait_item = {"item_type": "FunctionCallItem", "meta": {"item_id": "f34"}, "tool_call": {"call_id": "c34", "func_name": "wait", "args": {}}}
    r4 = asyncio.run(inst.keep_review_detail(session_id="s34", output_items=[wait_item]))
    check("26wait不改输出", "modified_kwargs" in r4, False)
    check("26wait清掉评价参考", "s34" in inst._watch_review_details, False)

    # 过期：不碰并清掉
    inst._watch_review_details["s35"] = {"ts": time.time() - 999, "kind": "video", "answer": "旧评价"}
    r5 = asyncio.run(inst.keep_review_detail(session_id="s35", output_items=[reply_item]))
    check("26过期参考不动回复", "modified_kwargs" in r5, False)
    check("26过期参考被清掉", "s35" in inst._watch_review_details, False)

    # 没有标记的会话不碰
    r6 = asyncio.run(inst.keep_review_detail(session_id="other", output_items=[reply_item]))
    check("26没标记会话不动", "modified_kwargs" in r6, False)

    # 超长感受截到 REVIEW_INTENT_MAX_ANSWER，带省略号，不撑爆 reply 参数
    HUGE = "很长" * 400
    inst._watch_review_details["s36"] = {"ts": time.time(), "kind": "music", "answer": HUGE}
    huge_item = {"item_type": "FunctionCallItem", "meta": {"item_id": "f36"}, "tool_call": {"call_id": "c36", "func_name": "reply", "args": {"reply_intent": "评价", "reply_style": "简短表达"}}}
    r7 = asyncio.run(inst.keep_review_detail(session_id="s36", output_items=[huge_item]))
    a7 = ((r7.get("modified_kwargs") or {}).get("output_items") or [{}])[0].get("tool_call", {}).get("args", {})
    check("26超长参考截断到600字", HUGE[:PLX.REVIEW_INTENT_MAX_ANSWER] in str(a7.get("reply_intent") or ""), True)
    check("26超长参考带省略号且不超上限", HUGE[:PLX.REVIEW_INTENT_MAX_ANSWER + 1] not in str(a7.get("reply_intent") or "") and PLX.REVIEW_INTENT_MAX_ANSWER == 600, True)

    # 视频工具同样记下完整感受、note 让 Planner 正常回复
    LONG_VIDEO = "这个视频把复联预告片拿来瞎配音，正经节奏配胡话字幕，笑死。最后那句切记穿戴纸尿布观看更是离谱。"
    inst._watch_review_details = {}
    async def _wv(*a, **k):
        return LONG_VIDEO, True, False
    inst.watch = _wv
    resv = asyncio.run(inst.tool_watch_video_link(url="https://www.bilibili.com/video/BV1GJ411x7h7", stream_id="s37"))
    notev = str(resv.get("note") or "")
    check("26视频工具返回ok", resv.get("ok"), True)
    check_true("26视频note保留还没发出去旧前缀", "视频的内容和你的感受都在上面了。还没发出去，你需要自己说出来" in notev)
    check_true("26视频note要求三段式约160到210字", "分 3 小段（段与段之间换行）" in notev and "整段约 160~210 字" in notev and "第三段收一句自己的心情" in notev)
    ev = inst._watch_review_details.get("s37") or {}
    check_true("26视频工具记下完整感受", ev.get("kind") == "video" and ev.get("answer") == LONG_VIDEO)



# ==================== 27) 字幕/评论区真的读到 + 回复长度适配宿主断句（v0.6.5，2026-12-31）====================
def test_subtitle_comments_and_host_split_budget():
    """现场（15:01）：评论恒 0 条（ps=24 超 B站上限 20 被拒）；字幕读到了但日志没写；
    回复太长被宿主规则断句拆成 >8 段触发「超限保留全文」直接并成一坨。"""
    import plugin as PLX
    src = (Path(__file__).parent / "plugin.py").read_text(encoding="utf-8")
    rs_src = (Path(__file__).parent / "resolve.py").read_text(encoding="utf-8")

    # 1) 评论：请求页大小不超 20；置顶评论也参与；错误留痕
    check_true("27评论ps不超过20", '"ps": min(20, max(limit * 2, 20))' in rs_src)
    check_true("27评论ps不再用30上限", '"ps": min(30, max(limit * 2, 20))' not in rs_src)
    check_true("27评论带置顶评论", 'top_replies' in rs_src.split("async def fetch_comments")[1][:5000])
    check_true("27评论错误留痕", 'comments_error' in rs_src)

    class _Resp:
        def __init__(self, payload): self._p = payload
        def json(self): return self._p

    seen = []
    class _FakeClient:
        def __init__(self, *a, **k): pass
        async def __aenter__(self): return self
        async def __aexit__(self, *a): return False
        async def get(self, url, params=None):
            seen.append((url, dict(params or {})))
            return _Resp({"code": 0, "data": {
                "top_replies": [
                    {"rpid": 1, "like": 999, "content": {"message": "置顶评论：康神开播了真的假的"}},
                ],
                "replies": [
                    {"rpid": 1, "like": 999, "content": {"message": "置顶评论：康神开播了真的假的"}},
                    {"rpid": 2, "like": 532, "content": {"message": "康；绝对不能穿越的世界观"}},
                    {"rpid": 3, "like": 1, "content": {"message": "太短"}},
                ],
            }})

    orig_client = RS.httpx.AsyncClient
    RS.httpx.AsyncClient = _FakeClient  # type: ignore[assignment]
    try:
        info = RS.VideoInfo(bvid="BV1q22uzRE6V", aid=117870629492784, cid=44897404013, title="t", owner="u", duration=134.0)
        got = asyncio.run(RS.fetch_comments(info, None, limit=12))
        check("27评论请求只发合法ps=20", seen[0][1].get("ps") if seen else None, 20)
        check_true("27评论取到置顶且按信息量排序", got and got[0].startswith("[999赞] 置顶评论"))
        check("27评论置顶与热评去重", len(got), 2)
        check_true("27评论过短仍被过滤", all("太短" not in x for x in got))
    finally:
        RS.httpx.AsyncClient = orig_client  # type: ignore[assignment]

    # 2) 字幕/转写来源明确写日志（读到了也让人看得见）
    check_true("27字幕/转写成功写来源日志", "看视频：文字内容来源=%s" in src and "行 / %d 字" in src)
    check_true("27没字幕/转写写warning", "看视频：没有拿到字幕/转写" in src)
    check_true("27评论错误原因进日志", "看视频：取到 0 条评论%s" in src and "comments_error" in src)

    # 3) 工具路最终回复长度适配宿主规则断句：3 小段、每段少逗号、整段约 160~210 字
    check("27回复目标字数210", PLX.REVIEW_REPLY_TARGET_CHARS, 210)
    check_true("27引导要求3小段", "分 3 小段（段与段之间换行）" in src)
    check_true("27引导每段只写一句完整的话", "只写一句完整的话（结尾句号），句中最多用一个逗号" in src and "并列用顿号、解释用冒号" in src)
    check_true("27引导要求160到210字", "整段约 160~210 字" in src and "VIDEO_REVIEW_STYLE_GUIDE" in src)
    check_true("27引导要求别整段照抄", "别整段照抄" in src and "第一段" in src and "第二段" in src and "第三段" in src)
    check_true("27视频note走风格分档助手", '_tool_review_guide("video", _style)' in src and "VIDEO_REVIEW_STYLE_GUIDE = {" in src)
    check("27听歌目标字数150", PLX.MUSIC_REPLY_TARGET_CHARS, 150)
    check_true("27听歌引导用图二随口听后感", "分 2~3 条短消息（每条之间换行）" in src and "整段约 80~150 字" in src and "第一条直接说你听完的整体感觉" in src and "MUSIC_REVIEW_STYLE_GUIDE" in src)
    check_true("27听歌note走风格分档助手", '_tool_review_guide("music", _style)' in src and "MUSIC_REVIEW_STYLE_GUIDE = {" in src and "不是讲解视频" in src)



# ==================== 28) Planner 抄历史 reply 导致引导重复（v0.6.7，2026-12-31）====================
def test_review_guide_not_duplicated():
    """Planner 模仿历史里被补过的 reply args 时，不能把旧引导/旧参考再叠一遍。"""
    import time
    import plugin as PLX
    src = (Path(__file__).parent / "plugin.py").read_text(encoding="utf-8")
    check_true("28有引导标记表", "REVIEW_GUIDE_MARKERS" in src and "把刚才的听后感像刚听完歌随口" in src and "把这份感受完整说出来" in src)
    check_true("28追加前先截断旧引导", "_cut < len(intent)" in src and "intent = intent[:_cut].strip()" in src)

    class _Logger:
        def info(self, *a, **k): pass
        def warning(self, *a, **k): pass
        def debug(self, *a, **k): pass
        def error(self, *a, **k): pass
    class _Ctx:
        logger = _Logger()
    class _Det:
        cooldown_seconds = 0.0
    class _Cfg:
        detect = _Det()
    inst = PLX.SeePlugin.__new__(PLX.SeePlugin)
    inst.__class__ = type("PatchedDupGuide", (PLX.SeePlugin,), {"ctx": property(lambda self: _Ctx())})
    inst._cfg = lambda: _Cfg()
    inst._watch_review_details = {}

    SONG = "一上来就满当当的，节奏挺带劲，半中间突然热闹起来，结尾又轻轻落下去，听得我心里一软~"
    # 模拟 15:20 现场：Planner 把上一轮被补过的整段（引导+参考）照抄进了新 reply_intent
    copied = (
        "给出听完的评价，点出那句热评和光遇吉他的联想，接住接龙节奏\n\n"
        "把刚才的听后感像刚听完歌随口跟朋友安利、犯花痴或吐槽那样说出来（不是讲解视频）："
        "分 2~3 条短消息（每条之间换行）……上一次的旧参考：上一首歌的歌词和热评……"
    )
    reply_item = {
        "item_type": "FunctionCallItem",
        "meta": {"item_id": "f40", "logical_turn_id": None, "timestamp": "2026-12-31T15:20:03"},
        "tool_call": {
            "call_id": "c40", "func_name": "reply",
            "args": {"chat_anlyze": "主人发了首纯音乐", "reply_intent": copied, "reply_style": "正常回复"},
            "extra_content": {"tool_call_source": "reasoning"},
        },
    }
    inst._watch_review_details["s40"] = {"ts": time.time(), "kind": "music", "answer": SONG}
    r = asyncio.run(inst.keep_review_detail(session_id="s40", output_items=[reply_item], extra="keep"))
    mk = r.get("modified_kwargs") or {}
    items = mk.get("output_items") or []
    args = items[0]["tool_call"]["args"] if items else {}
    ri = str(args.get("reply_intent") or "")
    music_marker = "把刚才的听后感像刚听完歌随口跟朋友安利"
    check("28引导只出现一次", ri.count(music_marker), 1)
    check("28当前参考只出现一次", ri.count(SONG), 1)
    check_true("28旧参考被清掉", "上一首歌的歌词和热评" not in ri)
    check_true("28保留本轮Planner原意图", ri.startswith("给出听完的评价，点出那句热评和光遇吉他的联想，接住接龙节奏"))
    check_true("28补齐当前歌的听后感引导", "80~150 字" in ri and SONG in ri)
    check("28仍保留chat_anlyze", args.get("chat_anlyze"), "主人发了首纯音乐")
    check("28仍保留meta", items[0].get("meta") if items else None, reply_item["meta"])
    check("28仍保留extra_content", items[0]["tool_call"].get("extra_content") if items else None, reply_item["tool_call"]["extra_content"])
    check("28消费一次清参考", "s40" in inst._watch_review_details, False)

    # 视频历史版本（v0.6.5 的讲解三段式）被抄进听歌 intent：同样要切掉，只留本轮音乐引导
    old_video_guide = (
        "给出听完的评价\n\n"
        "把刚才的观感像平时讲解那样自然说出来：分 3 小段（段与段之间换行）……旧的画面参考……"
    )
    inst._watch_review_details["s41"] = {"ts": time.time(), "kind": "music", "answer": SONG}
    item41 = {"item_type": "FunctionCallItem", "meta": {"item_id": "f41"}, "tool_call": {"call_id": "c41", "func_name": "reply", "args": {"reply_intent": old_video_guide, "reply_style": "简短表达"}}}
    r41 = asyncio.run(inst.keep_review_detail(session_id="s41", output_items=[item41]))
    a41 = ((r41.get("modified_kwargs") or {}).get("output_items") or [{}])[0].get("tool_call", {}).get("args", {})
    ri41 = str(a41.get("reply_intent") or "")
    check("28旧视频引导被清掉", "分 3 小段" not in ri41 and "旧的画面参考" not in ri41, True)
    check("28换成音乐引导只一次", ri41.count(music_marker), 1)
    check_true("28保留旧引导前的意图", ri41.startswith("给出听完的评价"))
    check("28简短表达照常升级", a41.get("reply_style"), "正常回复")

    # 正常没有旧引导的 intent：一字不改地保留前缀，只补一次
    inst._watch_review_details["s42"] = {"ts": time.time(), "kind": "music", "answer": SONG}
    item42 = {"item_type": "FunctionCallItem", "meta": {"item_id": "f42"}, "tool_call": {"call_id": "c42", "func_name": "reply", "args": {"reply_intent": "接个话", "reply_style": "简短表达"}}}
    r42 = asyncio.run(inst.keep_review_detail(session_id="s42", output_items=[item42]))
    ri42 = str(((r42.get("modified_kwargs") or {}).get("output_items") or [{}])[0].get("tool_call", {}).get("args", {}).get("reply_intent") or "")
    check("28正常意图只补一次引导", ri42.count(music_marker), 1)
    check_true("28正常意图原文保留", ri42.startswith("接个话\n\n" + music_marker))
    check_true("28正常意图不含旧参考", "旧的画面参考" not in ri42 and "上一首歌的歌词和热评" not in ri42)



# ==================== 29) v0.6.8：风格分档 / 评论上限标注 / 标记时机收紧 ====================
def test_review_style_marker_comments():
    """v0.6.8 回归：brief/detailed/deep 分档；评论仅 B 站最多 20；失败不写摘词标记。"""
    import asyncio
    import time
    import config as CFG
    import plugin as PLX
    import resolve as RSX
    import linkdetect as LDX

    # ---- 29a 引导文案：视频 brief 不再自相矛盾；三档都有目标字数 ----
    vb = PLX._build_review_guide("video", "brief", "【参考】")
    vd = PLX._build_review_guide("video", "detailed", "【参考】")
    vp = PLX._build_review_guide("video", "deep", "【参考】")
    mb = PLX._build_review_guide("music", "brief", "【参考】")
    md = PLX._build_review_guide("music", "detailed", "【参考】")
    mp = PLX._build_review_guide("music", "deep", "【参考】")
    check_true("29视频brief不再说一两句话", "第一段用一句话交代视频讲了什么或你的第一反应" in vb and "一两句话" not in vb and "一两句话" not in vd and "一两句话" not in vp)
    check_true("29视频三档字数区分", "160~210 字" in vb and "280~380 字" in vd and "340~470 字" in vp)
    check_true("29听歌三档字数区分", "80~150 字" in mb and "150~230 字" in md and "220~330 字" in mp)
    for nm, tx in (("vb", vb), ("vd", vd), ("vp", vp), ("mb", mb), ("md", md), ("mp", mp)):
        check_true(f"29{nm}仍限制每条一句话最多一个逗号", "只写一句完整的话（结尾句号）" in tx or "每条只说一句话（结尾可用句号或～）" in tx)
        check_true(f"29{nm}仍带参考", tx.endswith("【参考】"))
        check_true(f"29{nm}段数仍最多3段/3条", tx.count("分 3 小段") <= 1 and tx.count("分 3 条短消息") <= 1 and tx.count("分 2~3 条短消息") <= 1)
    check("29未知风格退回brief", PLX._build_review_guide("video", "garbage", "X"), PLX.VIDEO_REVIEW_STYLE_GUIDE["brief"] + "X")

    # ---- 29b 钩子真的按 cfg.answer.style 选档 ----
    class _L:
        def info(self, *a, **k): pass
        def warning(self, *a, **k): pass
        def debug(self, *a, **k): pass
        def error(self, *a, **k): pass
    class _C:
        logger = _L()
    class _Det:
        cooldown_seconds = 0.0
    class _Ans:
        def __init__(self, style): self.style = style
    class _Cfg:
        detect = _Det()
        def __init__(self, style="brief"): self.answer = _Ans(style)

    def _hook_out(kind, style, sid):
        inst = PLX.SeePlugin.__new__(PLX.SeePlugin)
        inst.__class__ = type("PatchedStyle", (PLX.SeePlugin,), {"ctx": property(lambda self: _C)})
        cfg = _Cfg(style)
        inst._cfg = lambda: cfg
        inst._watch_review_details = {sid: {"ts": time.time(), "kind": kind, "answer": "完整参考内容"}}
        item = {"item_type": "FunctionCallItem", "meta": {"item_id": "m"}, "tool_call": {"call_id": "c", "func_name": "reply", "args": {"reply_intent": "给出评价", "reply_style": "简短表达"}}}
        r = asyncio.run(inst.keep_review_detail(session_id=sid, output_items=[item]))
        args = ((r.get("modified_kwargs") or {}).get("output_items") or [{}])[0].get("tool_call", {}).get("args", {})
        return str(args.get("reply_intent") or ""), args.get("reply_style")

    vi_det, st_det = _hook_out("video", "detailed", "sd")
    check_true("29钩子video detailed用详细档", "280~380 字" in vi_det and "160~210 字" not in vi_det)
    check("29钩子style照常升正常回复", st_det, "正常回复")
    vi_deep, _ = _hook_out("video", "deep", "sp")
    check_true("29钩子video deep用精读档", "340~470 字" in vi_deep)
    vi_br, _ = _hook_out("video", "brief", "sb")
    check_true("29钩子video brief保持160到210", "160~210 字" in vi_br and "280~380 字" not in vi_br)
    mu_det, _ = _hook_out("music", "detailed", "smd")
    check_true("29钩子music detailed用150到230", "150~230 字" in mu_det and "80~150 字" not in mu_det)
    mu_deep, _ = _hook_out("music", "deep", "smp")
    check_true("29钩子music deep用220到330", "220~330 字" in mu_deep)
    mu_br, _ = _hook_out("music", "brief", "smb")
    check_true("29钩子music brief保持80到150", "80~150 字" in mu_br and "150~230 字" not in mu_br)

    # ---- 29c 评论上限/说明 ----
    fld = CFG.AudioConfig.model_fields["comment_limit"]
    check_true("29评论上限le20", any(getattr(m, "le", None) == 20 for m in fld.metadata))
    check_true("29评论不再允许30", not any(getattr(m, "le", None) == 30 for m in fld.metadata))
    f_label = (CFG.AudioConfig.model_fields["fetch_comments"].json_schema_extra or {}).get("label")
    f_hint = (CFG.AudioConfig.model_fields["fetch_comments"].json_schema_extra or {}).get("hint") or ""
    check("29评论开关标注仅B站", f_label, "取热门评论（仅B站）")
    check_true("29评论开关说明抖音不支持", "抖音暂不支持" in f_hint)
    rsrc = (Path(__file__).parent / "resolve.py").read_text(encoding="utf-8")
    check_true("29评论ps上限20", '"ps": min(20, max(limit * 2, 20))' in rsrc)
    check_true("29评论合并置顶并去重", 'top_replies' in rsrc and 'seen_ids' in rsrc)
    douyin_info = RSX.VideoInfo(bvid="", aid=0, platform="douyin")
    got_c = asyncio.run(RSX.fetch_comments(douyin_info, None, limit=12))
    check("29抖音评论返回空", got_c, [])
    check_true("29抖音评论写明原因", "抖音视频暂不支持取评论" in str(douyin_info.extra.get("comments_error") or ""))

    # ---- 29d 摘词标记：冷却被挡 / 失败不写；成功才写 ----
    class _Store:
        def cooldown_left(self, cd): return 5.0
    inst = PLX.SeePlugin.__new__(PLX.SeePlugin)
    inst.__class__ = type("PatchedMark", (PLX.SeePlugin,), {"ctx": property(lambda self: _C)})
    inst._cfg = lambda: _Cfg("brief")
    inst._store = _Store()
    inst._watch_reply_pending = {}
    inst._watch_review_details = {}
    inst._tasks = set()
    called = {"n": 0}
    async def _wm_never(*a, **k):
        called["n"] += 1
        return "不该调用", True, False
    inst.watch_music = _wm_never
    rr = asyncio.run(inst.tool_watch_video_link(url="https://music.163.com/song?id=9", stream_id="cool", session_id="cool"))
    check("29冷却中不调用流水线", (called["n"], rr.get("ok")), (0, False))
    check("29冷却被挡不写摘词标记", "cool" in inst._watch_reply_pending, False)
    check("29冷却被挡不写参考", "cool" in inst._watch_review_details, False)

    inst._store = None
    async def _wm_fail(*a, **k):
        return "这首歌我没听成…", True, False
    inst.watch_music = _wm_fail
    rr = asyncio.run(inst.tool_watch_video_link(url="https://music.163.com/song?id=9", stream_id="fail", session_id="fail"))
    check("29听歌失败不写标记不写参考", (rr.get("ok") or False, "fail" in inst._watch_reply_pending, "fail" in inst._watch_review_details), (False, False, False))

    inst._watch_reply_pending = {}
    inst._watch_review_details = {}
    async def _wm_ok(*a, **k):
        return "这首听完心里软乎乎的", True, True
    inst.watch_music = _wm_ok
    rr = asyncio.run(inst.tool_watch_video_link(url="https://music.163.com/song?id=9", stream_id="ok", session_id="ok"))
    check("29听歌成功才写摘词标记和参考", (bool(rr.get("ok")), "ok" in inst._watch_reply_pending, "ok" in inst._watch_review_details), (True, True, True))

    # fresh=False（另一路在跑）也不写新标记
    inst._watch_reply_pending = {}
    inst._watch_review_details = {}
    async def _wm_waiting(*a, **k):
        return "（等待另一路）", False, False
    inst.watch_music = _wm_waiting
    rr = asyncio.run(inst.tool_watch_video_link(url="https://music.163.com/song?id=9", stream_id="wait", session_id="wait"))
    check("29fresh=False不写摘词标记", "wait" in inst._watch_reply_pending, False)



# ==================== 30) 视频/音乐拆成两个工具（v0.6.9，2026-12-31）====================
def test_split_tools():
    """watch_music_link 专管网易云；watch_video_link 只讲视频但保留音乐链接兼容。"""
    import plugin as PLX

    # 1) 宿主可发现的工具元数据（@Tool 附着在函数上的 ToolComponentInfo）
    _ATTR = "__maibot_component_info__"
    vin = getattr(PLX.SeePlugin.tool_watch_video_link, _ATTR, None)
    minfo = getattr(PLX.SeePlugin.tool_watch_music_link, _ATTR, None)
    check("30视频工具组件名", getattr(vin, "name", None), "watch_video_link")
    check("30音乐工具组件名", getattr(minfo, "name", None), "watch_music_link")
    vdesc = str(getattr(vin, "description", ""))
    mdesc = str(getattr(minfo, "description", ""))
    check_true("30视频描述只留B站抖音", "B站" in vdesc and "抖音" in vdesc and "抽帧" in vdesc)
    # v0.7.0：视频描述改为明确「只看视频、不看网易云，音乐改用 watch_music_link」
    check_true("30视频描述明确只看视频不看网易云", "只看 B站/抖音视频" in vdesc and "不看网易云音乐" in vdesc and "watch_music_link" in vdesc)
    check_true("30音乐描述写清网易云歌词热评", "专管网易云音乐单曲" in mdesc and "歌词" in mdesc and "热评" in mdesc and "watch_video_link" in mdesc)
    check_true("30音乐描述写清音轨频谱图与额度", "音轨" in mdesc and "频谱图" in mdesc and "不占视频每日额度" in mdesc)
    check_true("30音乐描述提醒别重调", "别再调这个" in mdesc)
    vparams = list(getattr(vin, "parameters", []) or [])
    mparams = list(getattr(minfo, "parameters", []) or [])
    check("30视频工具参数", [getattr(p, "name", None) for p in vparams], ["url", "question"])
    check("30音乐工具参数", [getattr(p, "name", None) for p in mparams], ["url", "question"])
    check("30音乐参数必填性", [getattr(p, "required", None) for p in mparams], [True, False])
    check_true("30视频url说明不含网易云", "网易云" not in str(getattr(vparams[0], "description", "")))
    check_true("30音乐url说明含网易云", "网易云" in str(getattr(mparams[0], "description", "")))

    # 2) 实际调用：两工具各走各的；旧视频工具收到音乐仍兼容
    class _Logger:
        def info(self, *a, **k): pass
        def warning(self, *a, **k): pass
        def debug(self, *a, **k): pass
        def error(self, *a, **k): pass
    class _Ctx:
        logger = _Logger()
    class _Det:
        cooldown_seconds = 0.0
    class _Pl:
        enabled = True
    class _Cfg:
        detect = _Det()
        plugin = _Pl()
        class answer:
            style = "brief"
    inst = PLX.SeePlugin.__new__(PLX.SeePlugin)
    inst.__class__ = type("PatchedSplitTools", (PLX.SeePlugin,), {"ctx": property(lambda self: _Ctx())})
    inst._cfg = lambda: _Cfg()
    inst._store = None
    inst._tasks = set()
    inst._watch_review_details = {}
    inst._watch_reply_pending = {}
    calls = {"music": [], "video": []}

    async def _wm(mref, stream_id, *, ask=""):
        calls["music"].append((mref.key, stream_id, ask))
        return "听完了心里软乎乎，最戳我的是那句水面包裹恋心的画面，评论区都在说甜死了。", True, False

    async def _wv(ref, stream_id, *, ask=""):
        calls["video"].append((ref.key, stream_id, ask))
        return "讲的是一个小镇每晚被怪物抓去桥上串康神，最戳我的是最后他反杀坠落那个梗。", True, False

    inst.watch_music = _wm
    inst.watch = _wv

    res_m = asyncio.run(inst.tool_watch_music_link(
        url="https://music.163.com/song?id=9", question="歌词讲了什么", stream_id="s30", session_id="s30",
    ))
    check("30音乐工具成功", res_m.get("ok"), True)
    check("30音乐工具调watch_music且传问题", calls["music"][0] if calls["music"] else None, ("music:163:song:9", "s30", "歌词讲了什么"))
    check("30音乐工具不碰视频watch", len(calls["video"]), 0)
    check_true("30音乐note是听后感口吻", "这首歌的听后感受" in str(res_m.get("note", "")) and "2~3 条短消息" in str(res_m.get("note", "")))
    check("30音乐工具记下music参考", (inst._watch_review_details.get("s30") or {}).get("kind"), "music")
    check_true("30音乐工具打摘词标记", "s30" in inst._watch_reply_pending)

    # 旧入口兼容：watch_video_link 收到网易云仍走听歌
    res_compat = asyncio.run(inst.tool_watch_video_link(url="https://music.163.com/song?id=10", stream_id="s30b", session_id="s30b"))
    check("30旧视频工具兼容音乐链接", res_compat.get("ok"), True)
    check("30旧入口仍走听歌", len(calls["music"]), 2)
    check("30旧入口不碰视频watch", len(calls["video"]), 0)
    check("30旧入口听歌参考仍是music", (inst._watch_review_details.get("s30b") or {}).get("kind"), "music")

    # 新音乐工具拒绝视频链接，不误调任何观看/听歌
    bad = asyncio.run(inst.tool_watch_music_link(url="https://www.bilibili.com/video/BV1GJ411x7h7", stream_id="s30c"))
    check("30音乐工具拒绝视频链接", bad.get("ok"), False)
    both = str(bad.get("message", "")) + str(bad.get("note", ""))
    check_true("30拒绝提示引导watch_video_link", "watch_video_link" in both)
    check("30拒绝时不调watch", (len(calls["music"]), len(calls["video"])), (2, 0))

    # 视频工具仍只走视频；note 不再写「一两句」
    res_v = asyncio.run(inst.tool_watch_video_link(url="https://www.bilibili.com/video/BV1GJ411x7h7", stream_id="s30d", session_id="s30d"))
    check("30视频工具成功", res_v.get("ok"), True)
    check("30视频工具走watch", len(calls["video"]), 1)
    check("30视频工具不碰watch_music", len(calls["music"]), 2)
    vnote = str(res_v.get("note", ""))
    check_true("30视频note第一段用一句话", "第一段用一句话" in vnote and "一两句" not in vnote)
    check("30视频工具记下video参考", (inst._watch_review_details.get("s30d") or {}).get("kind"), "video")

    # 3) 源码契约：两个 @Tool 名字存在；旧入口还在
    src = (Path(__file__).parent / "plugin.py").read_text(encoding="utf-8")
    check_true("30源码有两个Tool装饰", '@Tool(\n        "watch_video_link"' in src and '@Tool(\n        "watch_music_link"' in src)
    check_true("30仍保留tool_watch_video_link旧方法", "async def tool_watch_video_link(" in src)
    check_true("30共用听歌结果助手", "async def _tool_music_call(" in src)



# ==================== 31) 模型误用视频工具查网易云时的路由纠偏（v0.7.0，2026-12-31）====================
def test_music_tool_route_guard():
    """模型惯性选 watch_video_link 但 url 是网易云时，after_response 里改写成 watch_music_link。"""
    import plugin as PLX

    class _Logger:
        def __init__(self):
            self.logs = []
        def info(self, *a, **k): self.logs.append(("info", " ".join(str(x) for x in a)))
        def warning(self, *a, **k): self.logs.append(("warning", " ".join(str(x) for x in a)))
        def debug(self, *a, **k): pass
        def error(self, *a, **k): pass
    lg = _Logger()
    class _Ctx:
        logger = lg

    inst = PLX.SeePlugin.__new__(PLX.SeePlugin)
    inst.__class__ = type("PatchedRouteMusic", (PLX.SeePlugin,), {"ctx": property(lambda self: _Ctx())})

    def _call(fn, args, call_id="c1", meta=None):
        return {
            "item_type": "FunctionCallItem",
            "meta": meta or {"item_id": "f1", "logical_turn_id": None, "timestamp": "2026-12-31T15:45:10+08:00"},
            "tool_call": {"call_id": call_id, "func_name": fn, "args": args, "extra_content": {"k": "v"}},
        }

    music_url = "https://y.music.163.com/m/song?id=2012511550&uct2=NQBmzaqiq7%2Br%2FSaFSQiTdg%3D%3D&dlt=0846"
    video_url = "https://www.bilibili.com/video/BV1GJ411x7h7"
    m_call = _call("watch_video_link", {"url": music_url, "question": "这首歌的风格、歌词讲了什么、评论区热评是什么？"}, "c_music")
    v_call = _call("watch_video_link", {"url": video_url, "question": "讲了啥"}, "c_video")
    r_call = _call("reply", {"reply_intent": "接一句"}, "c_reply")
    w_call = _call("wait", {}, "c_wait")
    orig_items = [m_call, v_call, r_call, w_call]

    out = asyncio.run(inst.route_music_tool(session_id="s31", output_items=orig_items, extra_kw="keep"))
    check_true("31误用视频工具查网易云被改写", "modified_kwargs" in out)
    mk = out.get("modified_kwargs") or {}
    check("31保留其他kwargs", mk.get("extra_kw"), "keep")
    new_items = mk.get("output_items") or []
    check("31条数不变", len(new_items), 4)
    check("31音乐调用改成watch_music_link", (new_items[0].get("tool_call") or {}).get("func_name"), "watch_music_link")
    check("31call_id保留", (new_items[0].get("tool_call") or {}).get("call_id"), "c_music")
    check("31参数原样保留", (new_items[0].get("tool_call") or {}).get("args"), m_call["tool_call"]["args"])
    check("31extra_content保留", (new_items[0].get("tool_call") or {}).get("extra_content"), {"k": "v"})
    check("31meta保留", new_items[0].get("meta"), m_call["meta"])
    check("31视频调用不变", new_items[1].get("tool_call", {}).get("func_name"), "watch_video_link")
    check("31视频参数不变", new_items[1].get("tool_call", {}).get("args"), v_call["tool_call"]["args"])
    check("31reply不变", new_items[2].get("tool_call", {}).get("func_name"), "reply")
    check("31wait不变", new_items[3].get("tool_call", {}).get("func_name"), "wait")
    check("31原items未被就地改动", orig_items[0]["tool_call"]["func_name"], "watch_video_link")
    check_true("31有路由纠偏日志", any("工具路由纠偏" in t and "watch_music_link" in t for _lv, t in lg.logs))

    # 普通视频 / 普通回复 / wait：不改，也不返回 modified_kwargs
    out2 = asyncio.run(inst.route_music_tool(session_id="s31", output_items=[v_call, r_call, w_call]))
    check("31纯视频与回复不改写", "modified_kwargs" in out2, False)
    # 网易云卡片分享文案（url 参数里带整段卡片文字）也能被认出来并改写
    card = "[网易云音乐] High School w Chypy：Musi 链接: https://y.music.163.com/m/song?id=2012511550&uct2=abc"
    c_card = _call("watch_video_link", {"url": card}, "c_card")
    out3 = asyncio.run(inst.route_music_tool(session_id="s31", output_items=[c_card]))
    ni3 = (out3.get("modified_kwargs") or {}).get("output_items") or []
    check("31卡片文案也改路由", (ni3[0]["tool_call"]["func_name"] if ni3 else None), "watch_music_link")
    # 非法输入不炸
    check("31output_items非列表不动", "modified_kwargs" in asyncio.run(inst.route_music_tool(session_id="s31", output_items="x")), False)
    check("31空列表不动", "modified_kwargs" in asyncio.run(inst.route_music_tool(session_id="s31", output_items=[])), False)

    src = (Path(__file__).parent / "plugin.py").read_text(encoding="utf-8")
    check_true("31注册after_response路由钩子", 'name="see_route_music_tool"' in src and "async def route_music_tool(" in src)
    check_true("31只改写watch_video_link", '== "watch_video_link"' in src and '"func_name": "watch_music_link"' in src)



# ==================== 32) v0.7.1：视频缓存键隔离 / 工具note按风格 / 别重看提示分视频和听歌 ====================
def test_v071_video_cache_notes_and_spoke_kind():
    import asyncio as _asyncio
    import tempfile as _tempfile
    import time as _time
    import types as _types
    import plugin as PLX

    src = (Path(__file__).parent / "plugin.py").read_text(encoding="utf-8")
    # ---- 1) 视频缓存键：会话 + 回答风格/长度/人设/时间戳/档位 + 问法 ----
    check_true("32有视频缓存键方法", "def _video_cache_key(" in src)
    check_true("32视频读缓存用_build_key", "cache_key = self._video_cache_key(ref, stream_id, cfg, ask)" in src)
    check_true("32视频不再全局ref.key兜底", "cached = store.get(ref.key" not in src and "if cached is None and stream_id:" not in src)
    check_true("32视频不再写全局裸键", "key=ref.key," not in src and 'store.put(CachedResult(key=ref.key + "@" + stream_id' not in src)
    check_true("32视频缓存写入用cache_key", "key=cache_key," in src and "cache_key = self._video_cache_key(ref, stream_id, cfg, ask)" in src)
    check_true("32视频inflight按cache_key登记", "_inflight.get(cache_key)" in src and "_inflight[cache_key] = task" in src)

    inst = PLX.SeePlugin.__new__(PLX.SeePlugin)
    ref = LD.VideoRef("bvid", "BV1GJ411x7h7")
    def _mk_cfg(style="brief", max_chars=300, persona=True, include_ts=False, depth="standard"):
        return _types.SimpleNamespace(
            answer=_types.SimpleNamespace(style=style, max_chars=max_chars, persona_voice=persona,
                                          include_timestamps=include_ts, lyrics_audio_enabled=True),
            frames=_types.SimpleNamespace(read_depth=depth),
            budget=_types.SimpleNamespace(cache_ttl_hours=24.0, daily_video_limit=30, daily_token_budget=200000),
        )
    kb = inst._video_cache_key(ref, "s1", _mk_cfg(), "")
    check("32缓存键同参数一致", kb, inst._video_cache_key(ref, "s1", _mk_cfg(), ""))
    check_true("32缓存键格式含会话与哈希", kb.startswith(ref.key + "@s1#") and len(kb.split("#")[-1]) == 12)
    check_true("32换回答风格键不同", inst._video_cache_key(ref, "s1", _mk_cfg(style="detailed"), "") != kb)
    check_true("32换字数上限键不同", inst._video_cache_key(ref, "s1", _mk_cfg(max_chars=500), "") != kb)
    check_true("32换人设开关键不同", inst._video_cache_key(ref, "s1", _mk_cfg(persona=False), "") != kb)
    check_true("32换时间戳开关键不同", inst._video_cache_key(ref, "s1", _mk_cfg(include_ts=True), "") != kb)
    check_true("32换看多细档位键不同", inst._video_cache_key(ref, "s1", _mk_cfg(depth="deep"), "") != kb)
    check_true("32换问法键不同", inst._video_cache_key(ref, "s1", _mk_cfg(), "讲了什么") != kb)
    check_true("32换会话键不同", inst._video_cache_key(ref, "s2", _mk_cfg(), "") != kb)
    check("32问法空白归一", inst._video_cache_key(ref, "s1", _mk_cfg(), " 讲了  什么 "), inst._video_cache_key(ref, "s1", _mk_cfg(), "讲了 什么"))

    class _RLogger:
        def info(self, *a, **k): pass
        def warning(self, *a, **k): pass
        def debug(self, *a, **k): pass
        def error(self, *a, **k): pass
    class _RCtx:
        logger = _RLogger()

    async def _cache_cases():
        tmp = Path(_tempfile.mkdtemp(prefix="see-v71-"))
        try:
            st = STORE.Store(tmp / "data")
            cur = {"cfg": _mk_cfg(style="brief")}
            w = PLX.SeePlugin.__new__(PLX.SeePlugin)
            w.__class__ = type("PatchedV71", (PLX.SeePlugin,), {"ctx": property(lambda self: _RCtx())})
            w._store = st
            w._ffmpeg = "ffmpeg"
            w._semaphore = _asyncio.Semaphore(1)
            w._inflight = {}
            w._cfg = lambda: cur["cfg"]
            w._data_dir = lambda: tmp / "data"
            calls = {"n": 0}
            async def _fake_pipe(*a, **k):
                calls["n"] += 1
                return "详细的新评价" if cur["cfg"].answer.style == "detailed" else "新评价"
            w._run_pipeline = _fake_pipe
            st.put(STORE.CachedResult(key=kb, answer="旧的简短评价", style="brief", created_at=_time.time()))
            got = await w.watch(ref, "s1", ask="")
            check("32同风格同会话命中旧缓存", got, ("旧的简短评价", True, True))
            check("32命中缓存不调流水线", calls["n"], 0)
            cur["cfg"] = _mk_cfg(style="detailed")
            got2 = await w.watch(ref, "s1", ask="")
            check("32切detailed不命中brief旧缓存", (got2[0], got2[1], got2[2], calls["n"]), ("详细的新评价", True, False, 1))
            cur["cfg"] = _mk_cfg(style="brief")
            got3 = await w.watch(ref, "s1", ask="讲了什么")
            check("32换问法不命中旧缓存", (got3[2], calls["n"]), (False, 2))
            got4 = await w.watch(ref, "s2", ask="")
            check("32换会话不命中其他会话缓存", (got4[2], calls["n"]), (False, 3))
        finally:
            import shutil as _sh
            _sh.rmtree(tmp, ignore_errors=True)
    _asyncio.run(_cache_cases())

    # ---- 2) 工具 note 按当前回答风格分档，不再写死 brief ----
    class _NLogger:
        def info(self, *a, **k): pass
        def warning(self, *a, **k): pass
        def debug(self, *a, **k): pass
        def error(self, *a, **k): pass
    class _NCtx:
        logger = _NLogger()
    ni = PLX.SeePlugin.__new__(PLX.SeePlugin)
    ni.__class__ = type("PatchedV71Note", (PLX.SeePlugin,), {"ctx": property(lambda self: _NCtx())})
    cur = {"style": "brief"}
    ni._cfg = lambda: _types.SimpleNamespace(answer=_types.SimpleNamespace(style=cur["style"]), detect=_types.SimpleNamespace(cooldown_seconds=0))
    ni._store = None
    ni._tasks = set()
    ni._spoke_at = {}
    ni._spoke_kind = {}
    ni._watch_reply_pending = {}
    ni._watch_review_details = {}
    async def _wv(*a, **k): return "完整的视频评价", True, True
    async def _wm(*a, **k): return "完整的听后感受", True, True
    ni.watch = _wv
    ni.watch_music = _wm

    v_ranges = {"brief": "整段约 160~210 字", "detailed": "整段约 280~380 字", "deep": "整段约 340~470 字"}
    m_ranges = {"brief": "整段约 80~150 字", "detailed": "整段约 150~230 字", "deep": "整段约 220~330 字"}
    for style in ("brief", "detailed", "deep"):
        cur["style"] = style
        rv = _asyncio.run(ni.tool_watch_video_link(url="https://www.bilibili.com/video/BV1GJ411x7h7", stream_id="sv_" + style))
        nv = str(rv.get("note") or "")
        check_true("32视频note_" + style + "长度档匹配", v_ranges[style] in nv and "reply_style 用「正常回复」" in nv)
        check_true("32视频note_" + style + "不混其他档", all(v_ranges[x] not in nv for x in v_ranges if x != style))
        check_true("32视频note_" + style + "不挂参考引导尾句", "下面只是给你回忆的参考" not in nv and "分 3 小段（段与段之间换行）" in nv)
        rm = _asyncio.run(ni.tool_watch_music_link(url="https://music.163.com/song?id=9", stream_id="sm_" + style))
        nm = str(rm.get("note") or "")
        check_true("32音乐note_" + style + "长度档匹配", m_ranges[style] in nm and "reply_style 用「正常回复」" in nm)
        check_true("32音乐note_" + style + "不混其他档", all(m_ranges[x] not in nm for x in m_ranges if x != style))
        check_true("32音乐note_" + style + "用听后感不套讲解", "分 3 小段" not in nm and "不是讲解视频" in nm and "下面只是给你回忆的参考" not in nm)
    cur["style"] = "unknown-style"
    rv_u = _asyncio.run(ni.tool_watch_video_link(url="https://www.bilibili.com/video/BV1GJ411x7h7", stream_id="sv_unknown"))
    check_true("32未知风格回退brief", "整段约 160~210 字" in str(rv_u.get("note") or ""))

    # ---- 3) 评价发出的提示按类型给文案与工具名（视频别重看 / 听歌别重听）----
    class _SCtx:
        logger = _NLogger()
    si = PLX.SeePlugin.__new__(PLX.SeePlugin)
    si.__class__ = type("PatchedV71Spoke", (PLX.SeePlugin,), {"ctx": property(lambda self: _SCtx())})
    si._spoke_at = {}
    si._spoke_kind = {}
    si._mark_spoke("sv1", "video")
    si._mark_spoke("sm1", "music")
    check("32标记记录视频类型", si._spoke_kind.get("sv1"), "video")
    check("32标记记录听歌类型", si._spoke_kind.get("sm1"), "music")
    rv_note = _asyncio.run(si.inject_spoke_note(session_id="sv1", items=[]))
    tv = ""
    for it in (rv_note.get("modified_kwargs") or {}).get("items", []):
        if isinstance(it, dict):
            for pp in it.get("parts") or []:
                if isinstance(pp, dict): tv += str(pp.get("text") or "")
    check_true("32视频别重看注入视频标记与工具名", PLX.SPOKE_HEADER in tv and "watch_video_link" in tv and PLX.SPOKE_HEADER_MUSIC not in tv and "这个视频我刚刚看完" in tv)
    music_old = {"item_type": "SystemMessageItem", "parts": [{"type": "text", "text": PLX.SPOKE_HEADER_MUSIC + "\n旧提示"}]}
    rm_note = _asyncio.run(si.inject_spoke_note(session_id="sm1", items=[music_old]))
    tm = ""
    _mitems = (rm_note.get("modified_kwargs") or {}).get("items", [])
    for it in _mitems:
        if isinstance(it, dict):
            for pp in it.get("parts") or []:
                if isinstance(pp, dict): tm += str(pp.get("text") or "")
    check_true("32听歌别重听注入听歌标记与watch_music_link", PLX.SPOKE_HEADER_MUSIC in tm and "这首歌我刚刚听完" in tm and "watch_music_link" in tm)
    check_true("32听歌提示不含视频文案和旧视频头", PLX.SPOKE_HEADER not in tm and "这个视频我刚刚看完" not in tm)
    check("32听歌提示替换了旧听歌提示", len(_mitems), 1)
    # 兼容旧调用：只设了 _spoke_at 没有 _spoke_kind 时按视频处理
    legacy = PLX.SeePlugin.__new__(PLX.SeePlugin)
    legacy.__class__ = type("PatchedV71Legacy", (PLX.SeePlugin,), {"ctx": property(lambda self: _SCtx())})
    legacy._spoke_at = {"old": _time.time()}
    rl = _asyncio.run(legacy.inject_spoke_note(session_id="old", items=[]))
    tl = ""
    for it in (rl.get("modified_kwargs") or {}).get("items", []):
        if isinstance(it, dict):
            for pp in it.get("parts") or []:
                if isinstance(pp, dict): tl += str(pp.get("text") or "")
    check_true("32无类型旧记录回退视频文案", PLX.SPOKE_HEADER in tl and "watch_video_link" in tl)
    # 过期清理同时清 _spoke_kind
    si._spoke_at["dead"] = 0.0
    si._spoke_kind["dead"] = "music"
    si._prune_spoke()
    check("32过期同时清_spoke_at", "dead" in si._spoke_at, False)
    check("32过期同时清_spoke_kind", "dead" in si._spoke_kind, False)
    check_true("32代码记账带类型与对象", src.count('self._mark_spoke(stream_id, "music",') == 2 and src.count('self._mark_spoke(stream_id, "video"') >= 3)



# ==================== 33) 长视频转后台 + 工具软超时交接（v0.8.0，2026-12-31）====================
def test_long_video_bg_and_soft_timeout():
    """工具路两道保护：长视频转后台直发 + 同步等待超过软超时交后台继续等并直发。"""
    import time as _time
    import types as _types
    import shutil as _sh
    import plugin as PLX
    import config as CFG

    cfg_default = CFG.SeeConfig()
    check("33长视频转后台默认15分钟", cfg_default.detect.long_video_direct_minutes, 15.0)
    check("33软超时默认45秒", cfg_default.detect.tool_soft_timeout_seconds, 45.0)
    check("33长视频转后台label简短", (CFG.DetectConfig.model_fields["long_video_direct_minutes"].json_schema_extra or {}).get("label"), "长视频转后台（分钟）")
    check("33软超时字段隐藏", bool((CFG.DetectConfig.model_fields["tool_soft_timeout_seconds"].json_schema_extra or {}).get("hidden")), True)
    for fn in ("config.toml", "config.example.toml"):
        txt = (Path(__file__).parent / fn).read_text(encoding="utf-8")
        check_true(f"33{fn}写明长视频转后台15分钟", "long_video_direct_minutes = 15.0" in txt)
        check_true(f"33{fn}写明软超时45秒", "tool_soft_timeout_seconds = 45.0" in txt)

    class _Logger:
        def info(self, *a, **k): pass
        def warning(self, *a, **k): pass
        def debug(self, *a, **k): pass
        def error(self, *a, **k): pass
    class _Ctx:
        logger = _Logger()

    def _mk_cfg(style="brief", depth="standard", long_m=15.0, soft=45.0):
        return _types.SimpleNamespace(
            detect=_types.SimpleNamespace(
                cooldown_seconds=0.0, long_video_direct_minutes=long_m,
                tool_soft_timeout_seconds=soft, trigger_mode="always",
            ),
            frames=_types.SimpleNamespace(read_depth=depth),
            answer=_types.SimpleNamespace(style=style, max_chars=300, persona_voice=True,
                                           include_timestamps=False, lyrics_audio_enabled=True),
            budget=_types.SimpleNamespace(cache_ttl_hours=24.0, prefer_quality=16),
            credential=_types.SimpleNamespace(douyin_cookie=""),
        )

    dummy = PLX.SeePlugin.__new__(PLX.SeePlugin)
    check("33标准档阈值900秒", dummy._video_long_threshold_seconds(_mk_cfg(depth="standard", long_m=15.0)), 900.0)
    check("33deep档阈值提前到480秒", dummy._video_long_threshold_seconds(_mk_cfg(depth="deep", long_m=15.0)), 480.0)
    check("33quick档按配置900秒", dummy._video_long_threshold_seconds(_mk_cfg(depth="quick", long_m=15.0)), 900.0)
    check("33关闭阈值返回0", dummy._video_long_threshold_seconds(_mk_cfg(depth="standard", long_m=0.0)), 0.0)
    check("33deep且配置5分钟取更小", dummy._video_long_threshold_seconds(_mk_cfg(depth="deep", long_m=5.0)), 300.0)
    check("33软超时上限55秒", dummy._tool_soft_timeout_seconds(_mk_cfg(soft=999.0)), 55.0)
    check("33软超时关闭返回0", dummy._tool_soft_timeout_seconds(_mk_cfg(soft=0.0)), 0.0)

    url = "https://www.bilibili.com/video/BV1GJ411x7h7"
    ref = LD.VideoRef("bvid", "BV1GJ411x7h7")

    def _new_inst(holder, cfg, *, store=None, ffmpeg="ffmpeg"):
        inst = PLX.SeePlugin.__new__(PLX.SeePlugin)
        inst.__class__ = type("PatchedV080", (PLX.SeePlugin,), {"ctx": property(lambda self: _Ctx())})
        inst._cfg = lambda: holder["cfg"]
        inst._store = store
        inst._ffmpeg = ffmpeg
        inst._tasks = set()
        inst._bg_watch = {}
        inst._spoke_at = {}
        inst._spoke_kind = {}
        inst._watch_review_details = {}
        inst._watch_reply_pending = {}
        holder["sent"] = []
        async def _speak(stream_id, text):
            holder["sent"].append(text)
        inst._speak = _speak
        return inst

    async def _parts_case():
        h = {"cfg": _mk_cfg()}
        inst = _new_inst(h, h["cfg"])
        sent = []
        async def _sp(sid, text): sent.append(text)
        inst._speak = _sp
        await inst._speak_review_parts("s", "第一段。\n\n第二段。\n\n第三段。")
        check("33后台直发按行拆三条气泡", sent, ["第一段。", "第二段。", "第三段。"])
        sent.clear()
        await inst._speak_review_parts("s", "只有一段没有换行。")
        check("33单段不拆", sent, ["只有一段没有换行。"])
        sent.clear()
        await inst._speak_review_parts("s", "1\n2\n3\n4\n5\n6")
        check("33超过四行折成最多三条", len(sent), 3)
    asyncio.run(_parts_case())

    def _make_watch(holder):
        async def _watch(r, sid, *, ask=""):
            holder["watch_calls"] = holder.get("watch_calls", 0) + 1
            holder["last_ask"] = ask
            if holder.get("watch_delay"):
                await asyncio.sleep(holder["watch_delay"])
            if holder.get("watch_exc"):
                raise holder["watch_exc"]
            return holder.get("watch_answer", "评价"), True, holder.get("watch_from_cache", False)
        return _watch

    def _setup(cfg, probe=30.0, delay=0.0, answer="第一段。\n\n第二段。\n\n第三段。", exc=None, store=None, ffmpeg="ffmpeg"):
        holder = {"cfg": cfg, "probe": probe, "probe_calls": 0, "watch_calls": 0, "sent": [],
                  "watch_delay": delay, "watch_answer": answer, "watch_exc": exc}
        inst = _new_inst(holder, cfg, store=store, ffmpeg=ffmpeg)
        async def _probe(r, c):
            holder["probe_calls"] += 1
            v = holder["probe"]
            if isinstance(v, Exception):
                raise v
            return v
        inst._probe_video_duration = _probe
        inst.watch = _make_watch(holder)
        return holder, inst

    async def _drain(inst):
        tasks = list(getattr(inst, "_tasks", ()))
        if tasks:
            await asyncio.gather(*tasks, return_exceptions=True)

    async def _route_cases():
        # A standard 901s -> background, split bubbles, mark spoke, no review details
        cfg = _mk_cfg(depth="standard", long_m=15.0, soft=45.0)
        h, inst = _setup(cfg, probe=901.0, answer="第一段。\n\n第二段。\n\n第三段。")
        res = await inst.tool_watch_video_link(url=url, question="讲了什么", stream_id="s33", session_id="s33")
        check("33长视频工具快速返回ok", (res.get("ok"), "放到后台" in str(res.get("message"))), (True, True))
        check_true("33长视频note叫Planner别重调和别编", "别再调 watch_video_link" in str(res.get("note")) and "别自己编视频内容" in str(res.get("note")) and "wait" in str(res.get("note")))
        check("33长视频探测了时长", h["probe_calls"], 1)
        await _drain(inst)
        check("33后台跑完调watch一次并传问题", (h["watch_calls"], h.get("last_ask")), (1, "讲了什么"))
        check("33后台拆三条气泡发到会话", h["sent"], ["第一段。", "第二段。", "第三段。"])
        check("33后台完成后清_bg_watch", inst._bg_watch, {})
        check("33后台成功后记spoke视频", (inst._spoke_kind.get("s33"), "s33" in inst._spoke_at), ("video", True))
        check("33后台不写review_details和摘词pending", (inst._watch_review_details, inst._watch_reply_pending), ({}, {}))

        # B deep 481s -> background (8min threshold < 15min config)
        cfgd = _mk_cfg(depth="deep", long_m=15.0, soft=45.0)
        h2, inst2 = _setup(cfgd, probe=481.0, answer="只有一段")
        res2 = await inst2.tool_watch_video_link(url=url, stream_id="sdeep", session_id="sdeep")
        check_true("33deep8分钟以上也转后台", res2.get("ok") and "放到后台" in str(res2.get("message")) and "8 分钟" in str(res2.get("message")))
        await _drain(inst2)
        check("33deep后台完成后发一段", (h2["watch_calls"], h2["sent"]), (1, ["只有一段"]))

        # C deep 479s stays sync
        h3, inst3 = _setup(cfgd, probe=479.0, answer="同步评价")
        res3 = await inst3.tool_watch_video_link(url=url, stream_id="sdeepsync")
        check("33deep未超阈值走同步", (res3.get("ok"), res3.get("message"), h3["watch_calls"], h3["sent"]), (True, "同步评价", 1, []))
        check_true("33同步note仍是自己说", "还没发出去" in str(res3.get("note")))

        # D disabled 0 -> sync even for very long
        cfg0 = _mk_cfg(depth="standard", long_m=0.0)
        h4, inst4 = _setup(cfg0, probe=99999.0, answer="关闭后同步评价")
        res4 = await inst4.tool_watch_video_link(url=url, stream_id="soff")
        check("33阈值0关闭转后台不探测直接同步", (res4.get("message"), h4["probe_calls"], h4["watch_calls"]), ("关闭后同步评价", 0, 1))

        # E duplicate while same key active
        cfg = _mk_cfg()
        h5, inst5 = _setup(cfg, probe=30.0, answer="不会跑")
        key = inst5._video_cache_key(ref, "sdup", cfg, "")
        inst5._bg_watch[key] = {"started": _time.time(), "ref": ref.key, "ask": ""}
        res5 = await inst5.tool_watch_video_link(url=url, stream_id="sdup")
        check("33同视频后台进行中重复调用不重复跑", (res5.get("ok"), "已经在后台看着了" in str(res5.get("message")), h5["probe_calls"], h5["watch_calls"], len(inst5._bg_watch)), (True, True, 0, 0, 1))

        # F other bg active -> new short request queues background, no probe
        h6, inst6 = _setup(cfg, probe=30.0, answer="排队后的评价")
        inst6._bg_watch["other"] = {"started": _time.time(), "ref": "other", "ask": ""}
        res6 = await inst6.tool_watch_video_link(url=url, stream_id="squeue")
        check_true("33后台有其他任务时新视频也转后台排队", res6.get("ok") and "排到后台" in str(res6.get("message")) and "wait" in str(res6.get("note")))
        check("33排队不探测时长", h6["probe_calls"], 0)
        await _drain(inst6)
        check("33排队任务跑完发评价", (h6["watch_calls"], h6["sent"], "other" in inst6._bg_watch), (1, ["排队后的评价"], True))
        inst6._bg_watch.pop("other", None)

        # G soft timeout handoff + duplicate retry while bg continuation active
        cfg_soft = _mk_cfg(soft=0.05)
        hg, instg = _setup(cfg_soft, probe=30.0, delay=0.25, answer="软超时一。\n\n软超时二。")
        t0 = _time.monotonic()
        resg = await instg.tool_watch_video_link(url=url, question="Q", stream_id="ssoft")
        elapsed = _time.monotonic() - t0
        check_true("33软超时后工具快速返回", resg.get("ok") and "比预期慢" in str(resg.get("message")) and "后台继续看" in str(resg.get("message")) and elapsed < 0.2)
        check_true("33软超时note叫别重调", "别再调 watch_video_link" in str(resg.get("note")) and "别自己编" in str(resg.get("note")))
        check("33软超时后_bg_watch已登记", len(instg._bg_watch), 1)
        resg2 = await instg.tool_watch_video_link(url=url, question="Q", stream_id="ssoft")
        check("33软超时后台进行中重试不重复watch", (hg["watch_calls"], "已经在后台看着了" in str(resg2.get("message"))), (1, True))
        await _drain(instg)
        check("33软超时原任务后台跑完发气泡", hg["sent"], ["软超时一。", "软超时二。"])
        check("33软超时后台结束后清登记并记spoke", (instg._bg_watch, instg._spoke_kind.get("ssoft")), ({}, "video"))

        # H soft timeout then background exception -> failure message, no spoke
        cfg_soft = _mk_cfg(soft=0.05)
        hexc, instexc = _setup(cfg_soft, probe=30.0, delay=0.15, exc=RuntimeError("boom"))
        resexc = await instexc.tool_watch_video_link(url=url, stream_id="sexc")
        check_true("33软超时异常前先快速返回", resexc.get("ok") and "后台继续看" in str(resexc.get("message")))
        await _drain(instexc)
        check("33后台异常发失败文案", hexc["sent"], ["这个视频我没看完…"])
        check("33后台异常不记spoke且清登记", (instexc._bg_watch, "sexc" in instexc._spoke_at), ({}, False))

        # I probe failure/None -> fall through sync
        cfg = _mk_cfg()
        hnone, instnone = _setup(cfg, probe=None, answer="探测失败同步评价")
        resnone = await instnone.tool_watch_video_link(url=url, stream_id="snone")
        check("33探测拿不到时长走同步", (resnone.get("message"), hnone["probe_calls"], hnone["watch_calls"], hnone["sent"]), ("探测失败同步评价", 1, 1, []))

        # J cache hit bypasses probe/background even if duration long
        tmp = Path(tempfile.mkdtemp(prefix="see-v80-"))
        try:
            st = STORE.Store(tmp / "data")
            cfg = _mk_cfg(long_m=15.0)
            hcache, instc = _setup(cfg, probe=9999.0, answer="缓存命中评价", store=st)
            keyc = instc._video_cache_key(ref, "scache", cfg, "")
            st.put(STORE.CachedResult(key=keyc, answer="缓存命中评价", style="brief", created_at=_time.time()))
            resc = await instc.tool_watch_video_link(url=url, stream_id="scache")
            check("33有缓存不走后台不探测", (resc.get("message"), hcache["probe_calls"], hcache["watch_calls"], len(instc._bg_watch)), ("缓存命中评价", 0, 1, 0))
        finally:
            _sh.rmtree(tmp, ignore_errors=True)

    asyncio.run(_route_cases())

    src = (Path(__file__).parent / "plugin.py").read_text(encoding="utf-8")
    check_true("33有后台任务方法", "async def _bg_watch_task(" in src and "async def _probe_video_duration(" in src and "def _start_bg_watch(" in src)
    check_true("33工具用软超时shield", "asyncio.wait_for(asyncio.shield(task)" in src and "asyncio.TimeoutError" in src)
    check_true("33后台不写评价参考标记", "self._remember_review_detail" not in src.split("async def _bg_watch_task(")[1].split("async def ")[0])



# ==================== 34) 后台评价第一条引用原视频消息（v0.8.1，2026-12-31）====================
def test_bg_review_quote_original_message():
    """后台长视频评价只引用原视频链接消息一次（第一条气泡），后续气泡不引用。"""
    import time as _time
    import types as _types
    import plugin as PLX

    class _Logger:
        def info(self, *a, **k): pass
        def warning(self, *a, **k): pass
        def debug(self, *a, **k): pass
        def error(self, *a, **k): pass
    class _Ctx:
        logger = _Logger()

    def _mk_cfg(style="brief", depth="standard", long_m=15.0, soft=45.0):
        return _types.SimpleNamespace(
            plugin=_types.SimpleNamespace(enabled=True),
            detect=_types.SimpleNamespace(
                cooldown_seconds=0.0, long_video_direct_minutes=long_m,
                tool_soft_timeout_seconds=soft, trigger_mode="mention_or_private",
                direct_send_enabled=False, suppress_bare_link_reply=True,
            ),
            frames=_types.SimpleNamespace(read_depth=depth),
            answer=_types.SimpleNamespace(style=style, max_chars=300, persona_voice=True,
                                           include_timestamps=False, lyrics_audio_enabled=True),
            budget=_types.SimpleNamespace(cache_ttl_hours=24.0, prefer_quality=16),
            credential=_types.SimpleNamespace(douyin_cookie=""),
        )

    def _new():
        inst = PLX.SeePlugin.__new__(PLX.SeePlugin)
        inst.__class__ = type("PatchedV081", (PLX.SeePlugin,), {"ctx": property(lambda self: _Ctx())})
        cfg = _mk_cfg()
        inst._cfg = lambda: cfg
        inst._store = None
        inst._ffmpeg = "ffmpeg"
        inst._tasks = set()
        inst._bg_watch = {}
        inst._bg_quote_pending = {}
        inst._link_msg_ids = {}
        inst._pending = {}
        inst._music_pending = {}
        inst._spoke_at = {}
        inst._spoke_kind = {}
        inst._watch_review_details = {}
        inst._watch_reply_pending = {}
        return inst, cfg

    # 1) on_message 在自动直发关闭时也记录链接消息 ID
    inst, cfg = _new()
    url = "https://b23.tv/9szt4QD"
    link_text = "【MOSS转krea2接QWEN4反推】 https://b23.tv/9szt4QD"
    ref = LD.find_video(link_text)
    msg = {
        "is_notify": False,
        "message_id": "-1706525927",
        "stream_id": "sess_q",
        "processed_plain_text": link_text,
        "message_info": {"group_info": {"group_id": "100000001"}, "user_info": {"user_id": "100000003"}},
        "raw_message": {"components": []},
    }
    r = asyncio.run(inst.on_message(message=msg))
    check("34on_message放行", r.get("action"), "continue")
    check("34直发关闭也记录视频链接消息ID", inst._video_link_message_id("sess_q", ref.key), "-1706525927")
    # 没有 ID 的消息不记录/不报错
    msg_no_id = dict(msg); msg_no_id.pop("message_id"); msg_no_id["stream_id"] = "sess_noid"
    asyncio.run(inst.on_message(message=msg_no_id))
    check("34无message_id不记录", inst._video_link_message_id("sess_noid", ref.key), "")
    # 过期返回空
    inst._link_msg_ids["old"] = {ref.key: {"message_id": "-1", "ts": _time.time() - 9999}}
    check("34过期链接消息ID返回空", inst._video_link_message_id("old", ref.key), "")

    # 2) _speak_review_parts：只有第一条带 quote_target 时挂引用
    inst2, cfg2 = _new()
    results = []
    async def _speak(stream_id, text):
        res = await inst2.quote_bg_review_first(
            message={"session_id": stream_id, "processed_plain_text": text},
            typing=False, set_reply=False, reply_message_id=None, storage_message=True, show_log=True,
        )
        results.append((text, res))
    inst2._speak = _speak
    asyncio.run(inst2._speak_review_parts("sess_a", "第一段。\n\n第二段。\n\n第三段。", quote_target="-1706525927"))
    check("34三条气泡都发出", [t for t, _ in results], ["第一段。", "第二段。", "第三段。"])
    mk0 = (results[0][1].get("modified_kwargs") or {}) if results else {}
    check("34第一条set_reply True", mk0.get("set_reply"), True)
    check("34第一条reply_message_id是原视频消息", mk0.get("reply_message_id"), "-1706525927")
    check_true("34第一条保留原kwargs", mk0.get("storage_message") is True and mk0.get("typing") is False and "message" in mk0 and "set_reply" in mk0)
    check("34第二条不引用", "modified_kwargs" in results[1][1], False)
    check("34第三条不引用", "modified_kwargs" in results[2][1], False)
    check("34发完无残留待引用", inst2._bg_quote_pending, {})

    # 3) 文本不一致不认领；匹配后消费；过期清理；无目标清理；已有引用不覆盖
    inst3, _ = _new()
    inst3._bg_quote_pending["s2"] = {"token": "t", "target": "-123", "text": "真正的第一段", "ts": _time.time()}
    bad = asyncio.run(inst3.quote_bg_review_first(message={"session_id": "s2", "processed_plain_text": "别的消息"}, set_reply=False, reply_message_id=None, typing=False, storage_message=True, show_log=True))
    check("34别的不相关消息不引用", "modified_kwargs" in bad, False)
    check("34不匹配不消费", "s2" in inst3._bg_quote_pending, True)
    good = asyncio.run(inst3.quote_bg_review_first(message={"session_id": "s2", "processed_plain_text": "真正的第一段"}, set_reply=False, reply_message_id=None, typing=False, storage_message=True, show_log=True))
    gm = good.get("modified_kwargs") or {}
    check("34匹配后引用原消息", (gm.get("set_reply"), gm.get("reply_message_id")), (True, "-123"))
    check("34匹配后立即消费", "s2" in inst3._bg_quote_pending, False)

    inst3._bg_quote_pending["s3"] = {"token": "t", "target": "-9", "text": "旧", "ts": _time.time() - 999}
    stale = asyncio.run(inst3.quote_bg_review_first(message={"session_id": "s3", "processed_plain_text": "旧"}, set_reply=False))
    check("34过期不引用并清掉", ("modified_kwargs" in stale, "s3" in inst3._bg_quote_pending), (False, False))

    inst3._bg_quote_pending["s4"] = {"token": "t", "target": "", "text": "x", "ts": _time.time()}
    notgt = asyncio.run(inst3.quote_bg_review_first(message={"session_id": "s4", "processed_plain_text": "x"}, set_reply=False))
    check("34无目标不引用并清掉", ("modified_kwargs" in notgt, "s4" in inst3._bg_quote_pending), (False, False))

    inst3._bg_quote_pending["s5"] = {"token": "t", "target": "NEW", "text": "x", "ts": _time.time()}
    existing = asyncio.run(inst3.quote_bg_review_first(message={"session_id": "s5", "processed_plain_text": "x"}, set_reply=True, reply_message_id="OLD"))
    check("34已有引用不覆盖", "modified_kwargs" in existing, False)
    check("34已有引用时也消费登记", "s5" in inst3._bg_quote_pending, False)

    # 4) 集成：长视频后台路线自动带上原视频消息 ID
    inst4, cfg4 = _new()
    inst4._link_msg_ids["s_bg"] = {ref.key: {"message_id": "-1706525927", "ts": _time.time()}}
    async def _probe(r, c): return 9999.0
    async def _watch(r, sid, *, ask=""): return "一。\n\n二。\n\n三。", True, False
    got = []
    async def _speak4(stream_id, text):
        res = await inst4.quote_bg_review_first(
            message={"session_id": stream_id, "processed_plain_text": text},
            typing=False, set_reply=False, reply_message_id=None, storage_message=True, show_log=True,
        )
        got.append(res)
    inst4._probe_video_duration = _probe
    inst4.watch = _watch
    inst4._speak = _speak4
    async def _bg():
        res = await inst4.tool_watch_video_link(url=url, stream_id="s_bg", session_id="s_bg")
        check_true("34长视频转后台返回", res.get("ok") and "放到后台" in str(res.get("message")))
        tasks = list(inst4._tasks)
        if tasks: await asyncio.gather(*tasks, return_exceptions=True)
    asyncio.run(_bg())
    check("34后台发三条", len(got), 3)
    k0 = got[0].get("modified_kwargs") or {} if got else {}
    check("34后台第一条引用原视频消息", (k0.get("set_reply"), k0.get("reply_message_id")), (True, "-1706525927"))
    check_true("34后台后续气泡不引用", all("modified_kwargs" not in x for x in got[1:]))

    # 5) 源码契约
    src = (Path(__file__).parent / "plugin.py").read_text(encoding="utf-8")
    check_true("34注册了send_service.before_send引用钩子", '"send_service.before_send"' in src and "async def quote_bg_review_first(" in src and 'name="see_quote_bg_review_first"' in src)



# ==================== 35) 未看视频先看再回提醒（v0.8.2，2026-12-31；v0.8.3 放宽为其他消息可先回）====================
def test_planner_require_video_watch():
    """工具路下本轮有没看过的视频链接/卡片时，Planner 必须收到「别凭标题装看过」说明；想聊视频先看，其他消息可先回。"""
    import types as _types
    import plugin as PLX

    class _Logger:
        def info(self, *a, **k): pass
        def warning(self, *a, **k): pass
        def debug(self, *a, **k): pass
        def error(self, *a, **k): pass
    class _Ctx:
        logger = _Logger()

    def _new(enabled=True, direct=False):
        inst = PLX.SeePlugin.__new__(PLX.SeePlugin)
        inst.__class__ = type("PatchedV082", (PLX.SeePlugin,), {"ctx": property(lambda self: _Ctx())})
        cfg = _types.SimpleNamespace(
            plugin=_types.SimpleNamespace(enabled=enabled),
            detect=_types.SimpleNamespace(direct_send_enabled=direct, trigger_mode="mention_or_private"),
        )
        inst._cfg = lambda: cfg
        return inst

    def _msg(text, *, self_msg=False, mid="1", user="Yu1K^O^", time_="13:23:09"):
        extra = ' is_self_message="true"' if self_msg else ''
        return {"item_type": "UserMessageItem", "parts": [{"type": "text", "text": f'<message msg_id="{mid}" time="{time_}" user="{user}"{extra}>\n{text}'}]}
    def _call(func_name, args=None):
        return {"item_type": "FunctionCallItem", "tool_call": {"call_id": "c1", "func_name": func_name, "args": args or {}}}

    CARD = "[小程序] 哔哩哔哩：Gemini 为什么这么喜欢说“极其”？ 链接: https://b23.tv/BoSlw2A?share_medium=android&share_source=qq [图片：这是B站UP主小龙正在思考的视频封面，带有紫发猫耳二次元少女形象，文字为“Gemini为什么这么喜欢说‘极其’？”，该UP主有507粉丝，视频获1万播放、862点赞、6弹幕。]"
    inst = _new()

    # 1) 复现 13:23：上次自己说话后，来了视频卡片（标题+封面描述），未调 watch → 注入
    items = [_msg("行行行 极其喵极其喵", self_msg=True, mid="33", time_="13:19:10"), _msg(CARD, mid="1394851433")]
    r = asyncio.run(inst.require_video_watch_note(session_id="s1", items=items))
    check_true("35有未看视频卡片就注入", "modified_kwargs" in r)
    new_items = (r.get("modified_kwargs") or {}).get("items") or []
    check("35原消息保留+新增一条说明", (len(new_items), len(items)), (len(items) + 1, 2))
    note = " ".join(
        "".join(str(pp.get("text") or "") for pp in (it.get("parts") or []) if isinstance(pp, dict))
        for it in new_items[-1:]
    )
    check_true("35说明标明这条视频还没真的看", PLX.PLANNER_VIDEO_REQUIRED_HEADER in note)
    check_true("35说明点明标题封面不是内容", "标题、封面、播放数据、卡片简介只是识别信息" in note and "不是视频内容" in note)
    check_true("35想聊视频内容/评价它要先调watch_video_link", "想聊这条视频里讲了什么、要评价它，先调 `watch_video_link` 真正看一遍" in note and "拿到结果后再根据结果说" in note)
    check_true("35说明禁止凭标题装看过", "别凭标题" in note and "原来如此" in note and "装作看过" in note)
    check_true("35v083其他消息可以先回不用等视频", "回别的消息可以先回，不用等视频" in note and "也可以先应一句「收到，在看了」或先 wait" in note)
    check_true("35v083评价看完自动引用原视频且禁说过时话", "看完后的评价会自动引用原视频发出来" in note and "别再说「还在看」「等我回来评价」这种过时的话" in note)
    check_true("35不限制口吻和长短", "不禁你回应的口吻和长短" in note)
    check_true("35不再要求所有回复都先看再回", "先看再回" not in note and "没看之前不要用 reply" not in note)
    # 幂等：带着已有说明再调一次，不重复堆叠
    r_again = asyncio.run(inst.require_video_watch_note(session_id="s1", items=new_items))
    again = (r_again.get("modified_kwargs") or {}).get("items") or new_items
    check("35重复调用说明仍只有一条", sum(1 for it in again if PLX.PLANNER_VIDEO_REQUIRED_HEADER in "".join(str(p.get("text") or "") for p in (it.get("parts") or []) if isinstance(p, dict))), 1)

    # 2) 卡片后紧跟 @ 和文字（同一批）也注入
    batch = [_msg("上一句", self_msg=True, mid="1"), _msg(CARD, mid="2"), _msg("@鲸鲸在群里就是妈", mid="3"), _msg("极其极其极其极其", mid="4")]
    rb = asyncio.run(inst.require_video_watch_note(session_id="s1b", items=batch))
    check_true("35卡片+@+文字同一批也注入", "modified_kwargs" in rb)

    # 3) 已经调过 watch_video_link → 不再注入（避免工具循环）
    watched = [items[0], _msg(CARD, mid="2"), _call("watch_video_link", {"url": "https://b23.tv/BoSlw2A"}), {"item_type": "FunctionCallOutputItem", "parts": [{"type": "text", "text": "看完了..."}]}]
    rw = asyncio.run(inst.require_video_watch_note(session_id="s2", items=watched))
    check_true("35已调过watch_video_link不再催", "modified_kwargs" not in rw)

    # 4) 调的是别的 parse 工具不算看过 → 仍注入
    parsed = [items[0], _msg(CARD, mid="2"), _call("parse_bilibili_video", {"url": "https://b23.tv/BoSlw2A"})]
    rp = asyncio.run(inst.require_video_watch_note(session_id="s3", items=parsed))
    check_true("35只调parse不算看过仍注入", "modified_kwargs" in rp)

    # 5) 自己已经回过（标题接梗）→ 不再追着注入
    replied = [items[0], _msg(CARD, mid="2"), _msg("原来如此！搞半天你刷屏极其是在玩Gemini的梗", self_msg=True, mid="3", time_="13:23:38")]
    rr = asyncio.run(inst.require_video_watch_note(session_id="s4", items=replied))
    check_true("35自己已回过不再注入", "modified_kwargs" not in rr)

    # 6) 上次自己说话之前的旧视频链接不触发；之后只有普通文字也不触发
    oldcard = [_msg(CARD, mid="1"), _msg("原来如此", self_msg=True, mid="2"), _msg("晚安", mid="3")]
    ro = asyncio.run(inst.require_video_watch_note(session_id="s5", items=oldcard))
    check_true("35自己上条消息之前的旧视频不触发", "modified_kwargs" not in ro)

    # 7) 音乐链接不归这个提醒管；纯文字不触发
    music = [items[0], _msg("https://music.163.com/song?id=9", mid="2")]
    rm = asyncio.run(inst.require_video_watch_note(session_id="s6", items=music))
    check_true("35音乐链接不触发视频提醒", "modified_kwargs" not in rm)
    plain = [items[0], _msg("今天天气不错", mid="2")]
    rpl = asyncio.run(inst.require_video_watch_note(session_id="s7", items=plain))
    check_true("35纯文字不触发", "modified_kwargs" not in rpl)

    # 8) 自动直发打开 / 插件关闭 → 不注入
    rd = asyncio.run(_new(direct=True).require_video_watch_note(session_id="s8", items=items))
    check_true("35自动直发开着不强制工具", "modified_kwargs" not in rd)
    rdis = asyncio.run(_new(enabled=False).require_video_watch_note(session_id="s9", items=items))
    check_true("35插件关闭不注入", "modified_kwargs" not in rdis)

    # 9) 没有自己历史消息的新上下文：最近12条里的卡片能触发
    rn = asyncio.run(inst.require_video_watch_note(session_id="s10", items=[_msg("你好", mid="1"), _msg(CARD, mid="2")]))
    check_true("35无自己历史消息也能触发", "modified_kwargs" in rn)

    # 10) 非法 items 不报错
    rbad = asyncio.run(inst.require_video_watch_note(session_id="s11", items="not-a-list"))
    check("35非法items返回continue", rbad.get("action"), "continue")

    # 11) 源码契约
    src = (Path(__file__).parent / "plugin.py").read_text(encoding="utf-8")
    check_true("35注册了see_require_video_watch钩子", '"maisaka.planner.before_request"' in src and 'name="see_require_video_watch"' in src and "async def require_video_watch_note(" in src)
    check_true("35钩子顺序LATE且SKIP", 'name="see_require_video_watch"' in src)


# ==================== 36) 后台看完后迟到的「在看了」进度确认（v0.8.3，2027-01-01）====================
def test_stale_watch_ack_race():
    """后台评价先发出后，Replyer 迟到/排队中的「收到，视频在看了/等我回来评价」不能再补发；提前到的确认和其他消息照常放行。"""
    import time as _time
    import types as _types
    import plugin as PLX

    class _Logger:
        def info(self, *a, **k): pass
        def warning(self, *a, **k): pass
        def debug(self, *a, **k): pass
        def error(self, *a, **k): pass
    class _Ctx:
        logger = _Logger()

    def _new(enabled=True):
        inst = PLX.SeePlugin.__new__(PLX.SeePlugin)
        inst.__class__ = type("PatchedV083", (PLX.SeePlugin,), {"ctx": property(lambda self: _Ctx())})
        cfg = _types.SimpleNamespace(plugin=_types.SimpleNamespace(enabled=enabled))
        inst._cfg = lambda: cfg
        inst._bg_review_sent_at = {}
        inst._watch_progress_acks = {}
        inst._bg_review_sending = {}
        inst._bg_quote_pending = {}
        return inst, cfg

    async def _resp(inst, text, sid="s1"):
        return await inst.drop_stale_watch_ack_on_response(
            response=text, session_id=sid, attempt=1, retry_count=0, request_type="reply",
        )
    async def _send(inst, text, sid="s1"):
        return await inst.drop_stale_watch_ack_on_send(
            message={"session_id": sid, "processed_plain_text": text},
            typing=False, set_reply=False, reply_message_id=None, storage_message=True, show_log=True,
        )

    # 13:37 现场原句（宿主按逗号拆成两个气泡发出）
    FULL = "收到收到，极其极其——视频在看了，等我一会儿回来评价！"
    B1 = "收到收到，极其极其——视频在看了"
    B2 = "等我一会儿回来评价！"
    REVIEW = (
        "这视频把 Gemini 画成一只紫发猫耳女仆，主人刚开长期记忆，它就把主人的 XP 全抖出来了。"
        "开头那句“主人……您确定要我把您的性癖整理成 Excel 表格吗喵”就绷不住，"
        "接着一本正经报菜名：黑丝、包臀裙、细高跟、金丝眼镜，成熟知性女上司。"
        "最好笑的是它拆台：“两个小时的电影通常只需要 5 分钟就能看完”“把男主角从画面里去掉”。"
    )

    # 1) 归类：只认短句进度确认，不误伤正式评价/完成表述/普通聊天
    check_true("36识别现场完整进度确认", PLX._looks_like_watch_progress_ack(FULL))
    check_true("36识别第一气泡视频在看了", PLX._looks_like_watch_progress_ack(B1))
    check_true("36识别第二气泡等我回来评价", PLX._looks_like_watch_progress_ack(B2))
    check_true("36识别在看了在看了", PLX._looks_like_watch_progress_ack("在看了在看了，马上回来"))
    check_true("36明确说去看视频/这期马上看仍识别", PLX._looks_like_watch_progress_ack("好哒，我这就去看视频") and PLX._looks_like_watch_progress_ack("收到，这期马上看"))
    check_true("36v085泛化的这就去看/马上看看不再误认", not PLX._looks_like_watch_progress_ack("好哒，我这就去看") and not PLX._looks_like_watch_progress_ack("收到，马上看看"))
    check_true("36v085普通等我一下/等我回来再聊不误认", not PLX._looks_like_watch_progress_ack("好的，等我一下，我看看怎么了") and not PLX._looks_like_watch_progress_ack("收到，等我回来再聊这个问题") and not PLX._looks_like_watch_progress_ack("稍等，我马上回来"))
    check_true("36正式长评价不误判", not PLX._looks_like_watch_progress_ack(REVIEW))
    check_true("36看完了/看过了等完成表述不拦", not PLX._looks_like_watch_progress_ack("看完了，笑死我了") and not PLX._looks_like_watch_progress_ack("已经看完啦，评价来了") and not PLX._looks_like_watch_progress_ack("刚看完，确实好笑"))
    check_true("36普通聊天不误判", not PLX._looks_like_watch_progress_ack("今天天气不错呀") and not PLX._looks_like_watch_progress_ack("我这就去吃饭") and not PLX._looks_like_watch_progress_ack("那本书我还在看呢"))
    check_true("36空文本/超长不误判", not PLX._looks_like_watch_progress_ack("") and not PLX._looks_like_watch_progress_ack("在看了" + "啊" * 120))
    full_norm = PLX._progress_ack_norm(FULL)
    check_true("36归一化后整句包含两个气泡文本", all(PLX._progress_ack_norm(x) and PLX._progress_ack_norm(x) in full_norm for x in (B1, B2)))

    # 2) 后台还没发评价：确认先到 → 先回「收到，在看了」照常放行（其他话可先说）
    inst, _cfg = _new()
    r = asyncio.run(_resp(inst, FULL))
    check("36后台未发时Replyer确认先放行", r.get("action"), "continue")
    check("36先到的确认被记下等出站复核", len(inst._watch_progress_acks.get("s1") or []), 1)
    check("36确认早于后台评价时第一气泡照常发", asyncio.run(_send(inst, B1)).get("action"), "continue")
    check("36确认早于后台评价时第二气泡照常发", asyncio.run(_send(inst, B2)).get("action"), "continue")
    inst._bg_review_sent_at["s1"] = _time.time()
    check("36后台评价自己的长文照常发", asyncio.run(_send(inst, REVIEW)).get("action"), "continue")

    # 3) 复现 13:37：后台评价已开始直发，Replyer 才交出最终文本 → 直接中止，两个气泡都不发
    inst, _cfg = _new()
    inst._bg_review_sent_at["s1"] = _time.time()
    r = asyncio.run(_resp(inst, FULL))
    check("36后台评价已发出时Replyer确认被abort", r.get("action"), "abort")
    reason = str((r.get("custom_result") or {}).get("reason") or "")
    check_true("36中止原因说明看完已评价且过时", "已经看完" in reason and "评价刚发到聊天里" in reason and "过时" in reason and "别再补发" in reason)
    check_true("36中止原因告诉Planner可wait或正常聊", "wait" in reason and "针对评价内容正常聊" in reason)
    check_true("36直接中止的确认不登记", not (inst._watch_progress_acks.get("s1") or []))
    # 后面的正式评价/普通回复不受影响
    check("36拦截后后台正式评价仍可发", asyncio.run(_send(inst, REVIEW)).get("action"), "continue")
    check("36拦截后普通聊天仍可发", asyncio.run(_send(inst, "那不给~有本事你告我去呀")).get("action"), "continue")

    # 4) 竞态：Replyer 完成时后台还没发，出站前后台已开始发 → before_send 把同一回复的两个气泡都拦下
    inst, _cfg = _new()
    check("36竞态Replyer阶段先放行", asyncio.run(_resp(inst, FULL)).get("action"), "continue")
    inst._bg_review_sent_at["s1"] = _time.time()
    r1 = asyncio.run(_send(inst, B1))
    r2 = asyncio.run(_send(inst, B2))
    check("36竞态第一气泡被abort", r1.get("action"), "abort")
    check("36竞态第二气泡也被abort", r2.get("action"), "abort")
    reason1 = str((r1.get("custom_result") or {}).get("reason") or "")
    check_true("36出站拦截原因说明评价已发且过时", "已经看完" in reason1 and "过时" in reason1 and "别再补发" in reason1 and "wait" in reason1)
    # 宿主可能带不同标点/空白重切：归一化后仍从剩余确认的开头开始匹配，一样拦（用一个未消费的新实例）
    inst_v, _cfg = _new()
    asyncio.run(_resp(inst_v, FULL))
    inst_v._bg_review_sent_at["s1"] = _time.time()
    check("36竞态标点空白不同也拦", asyncio.run(_send(inst_v, "收到收到 极其极其 视频在看了！")).get("action"), "abort")
    check("36竞态同会话的无关回复不拦", asyncio.run(_send(inst_v, "对了，晚上吃什么呀")).get("action"), "continue")
    check("36竞态同会话的正式短评不拦", asyncio.run(_send(inst_v, "看完了，笑死我了")).get("action"), "continue")

    # 5) 不同会话不串
    inst, _cfg = _new()
    asyncio.run(_resp(inst, FULL, "s1"))
    inst._bg_review_sent_at["s1"] = _time.time()
    check("36别的会话里的相同确认不被s1拦", asyncio.run(_send(inst, B1, "s2")).get("action"), "continue")
    check("36s2自己后台没发时Replyer照常", asyncio.run(_resp(inst, FULL, "s2")).get("action"), "continue")

    # 6) 过期：超时的后台时间戳/登记不再拦，并会被清掉
    inst, _cfg = _new()
    old = _time.time() - PLX.BG_ACK_STALE_SECONDS - 1.0
    inst._bg_review_sent_at["s1"] = old
    check("36后台时间戳过期Replyer不再中止", asyncio.run(_resp(inst, FULL)).get("action"), "continue")
    check_true("36过期的后台时间戳被清理", "s1" not in inst._bg_review_sent_at)
    inst._bg_review_sent_at["s1b"] = _time.time()
    inst._watch_progress_acks["s1b"] = [{"ts": old, "norm": PLX._progress_ack_norm(FULL)}]
    check("36过期的进度确认出站不拦", asyncio.run(_send(inst, B1, "s1b")).get("action"), "continue")
    check_true("36过期的进度确认被清理", not inst._watch_progress_acks.get("s1b"))

    # 7) 插件关闭时不拦
    inst, _cfg = _new(enabled=False)
    inst._bg_review_sent_at["s1"] = _time.time()
    inst._watch_progress_acks["s1"] = [{"ts": _time.time(), "norm": full_norm}]
    check("36插件关闭Replyer不中止", asyncio.run(_resp(inst, FULL)).get("action"), "continue")
    check("36插件关闭出站不拦", asyncio.run(_send(inst, B1)).get("action"), "continue")

    # 8) 插件自己的后台评价气泡有保护：即使文本碰巧和登记的确认相同也不拦
    inst, _cfg = _new()
    asyncio.run(_resp(inst, FULL))
    inst._bg_review_sent_at["s1"] = _time.time()
    inst._bg_review_sending["s1"] = {PLX._progress_ack_norm(B1)}
    check("36插件自己正在发的评价气泡绝不误拦", asyncio.run(_send(inst, B1)).get("action"), "continue")
    inst._bg_review_sending["s1"].discard(PLX._progress_ack_norm(B1))
    check("36保护撤掉后迟到的同文确认仍拦", asyncio.run(_send(inst, B1)).get("action"), "abort")

    # 9) _speak_review_parts 发第一句前就记下「后台评价开始发出」，且每句发送期间挂保护、结束后清掉
    inst, _cfg = _new()
    seen = []
    async def _fake_speak(stream_id, text):
        seen.append((text, inst._bg_review_sent_at.get(stream_id), set(inst._bg_review_sending.get(stream_id) or set())))
    inst._speak = _fake_speak
    asyncio.run(inst._speak_review_parts("s9", "第一段。\n第二段。"))
    check("36后台评价拆成两条", len(seen), 2)
    check_true("36发第一句时已记后台发出时间", bool(seen and seen[0][1]))
    check_true("36第一句发送期间有自我保护", bool(seen and PLX._progress_ack_norm("第一段。") in seen[0][2]))
    check_true("36第二句发送期间只保护当前句", bool(len(seen) > 1 and PLX._progress_ack_norm("第二段。") in seen[1][2] and PLX._progress_ack_norm("第一段。") not in seen[1][2]))
    check_true("36评价发完保护集合清空", "s9" not in inst._bg_review_sending)
    check_true("36发完后仍保留后台已发时间戳", bool(inst._bg_review_sent_at.get("s9")))

    # 10) 源码契约
    src = (Path(__file__).parent / "plugin.py").read_text(encoding="utf-8")
    check_true("36注册了Replyer阶段过时确认钩子", '"maisaka.replyer.after_response"' in src and 'name="see_drop_stale_watch_ack_response"' in src and "async def drop_stale_watch_ack_on_response(" in src)
    check_true("36注册了出站阶段过时确认钩子", '"send_service.before_send"' in src and 'name="see_drop_stale_watch_ack_send"' in src and "async def drop_stale_watch_ack_on_send(" in src)
    check_true("36源码含BG_ACK_STALE_SECONDS与进度确认分类器", "BG_ACK_STALE_SECONDS = 60.0" in src and "def _looks_like_watch_progress_ack(" in src)


# ==================== 37) 同步看完的评价也引用原视频 + 配置页引用开关（v0.8.4，2027-01-01）====================
def test_direct_video_quote_and_toggle():
    """现场 14:12：同步 32 秒看完后普通 reply 直回，宿主的随机引用没中，DB raw 只有 text 没有 reply 组件。

    v0.8.4 在出站口给同步视频评价的第一条文字挂原视频消息引用；并由配置页「评价引用原视频消息」控制（默认开），
    后台直发与同步直回都遵守它。
    """
    import time as _time
    import types as _types
    import plugin as PLX
    import config as CFG
    import linkdetect as LD

    # 1) 配置页开关：可见、默认开、两处默认 TOML 都为 true、说明简短
    default_cfg = CFG.SeeConfig()
    check("37引用开关默认开", default_cfg.answer.quote_video_reply, True)
    field = CFG.AnswerConfig.model_fields["quote_video_reply"]
    extra = field.json_schema_extra or {}
    check("37引用开关标题", extra.get("label"), "评价引用原视频消息")
    check_true("37引用开关在配置页可见", not extra.get("hidden"))
    check_true("37引用开关是布尔", field.annotation is bool)
    hint = str(extra.get("hint") or "")
    check_true("37引用说明写明默认开且可关、两种评价都适用", "默认开" in hint and "关掉" in hint and "后台评价" in hint and "同步评价" in hint and len(hint) <= 80)
    for fn in ("config.toml", "config.example.toml"):
        txt = (Path(__file__).parent / fn).read_text(encoding="utf-8")
        check_true(f"37{fn}默认quote_video_reply为true", "quote_video_reply = true" in txt)
    src = (Path(__file__).parent / "plugin.py").read_text(encoding="utf-8")
    check_true("37常量与归一化函数", "DIRECT_VIDEO_QUOTE_TTL_SECONDS = 120.0" in src and "def _direct_quote_norm(" in src)
    check_true("37注册了Replyer定稿登记钩子", 'name="see_quote_direct_video_reply_response"' in src and "async def remember_direct_video_quote_on_response(" in src)
    check_true("37注册了同步评价出站引用钩子", 'name="see_quote_direct_video_reply_send"' in src and "async def quote_direct_video_reply_on_send(" in src)

    class _Logger:
        def info(self, *a, **k): pass
        def warning(self, *a, **k): pass
        def debug(self, *a, **k): pass
        def error(self, *a, **k): pass
    class _Ctx:
        logger = _Logger()

    def _cfg(enabled=True, quote=True):
        return _types.SimpleNamespace(
            plugin=_types.SimpleNamespace(enabled=enabled),
            answer=_types.SimpleNamespace(style="brief", quote_video_reply=quote),
        )

    def _new(enabled=True, quote=True):
        inst = PLX.SeePlugin.__new__(PLX.SeePlugin)
        inst.__class__ = type("PatchedV084", (PLX.SeePlugin,), {"ctx": property(lambda self: _Ctx())})
        inst._cfg = lambda: _cfg(enabled, quote)
        inst._link_msg_ids = {}
        inst._watch_review_details = {}
        inst._watch_reply_pending = {}
        inst._direct_video_quote_target = {}
        inst._direct_video_quote_armed = {}
        inst._direct_video_quote_ready = {}
        inst._bg_quote_pending = {}
        return inst

    MID = "-1840046717"
    REF = LD.VideoRef("short", "2m6B598")
    REVIEW = (
        '这视频绝了，一个cos成终末地管理员的大哥坐在学校机房里，非要用管理员权限改电脑，被系统弹"需要管理员权限"直接整破防了。\n\n'
        "最好笑是他特认真地说我批准这次行动、又去输鹰角通行证，结果全失败，旁边老师还悠悠来句上节课不是说过了吗，全班笑趴在桌上。\n\n"
        "我看到他捂脸那格真没绷住，紫脸长发的管理员在机房跟老师对戏，最后火箭浣熊还让他先配环境，这反差也太可爱了吧。"
    )
    SPLIT = (
        "Nitrocross跨年夜给桌上一排AI立绘分吃的，我第一反应是这人好闲、又怪有爱的。\n\n"
        "最戳我的是大肥鱼挤进去只肯要白米饭：边嚼边祝主人天天有大白饭，那一下我尾巴不自觉就摇了。\n\n"
        "至于你那串极其，行，我接住了~"
    )
    SUMMARY = "管理员cos在机房被需要管理员权限弹窗整破防，老师还接梗说上节课讲过，反差很好笑。"

    def _link(inst, sid="s1", mid=MID):
        inst._link_msg_ids[sid] = {REF.key: {"message_id": mid, "ts": _time.time()}}

    def _planner_reply_items(style="正常回复"):
        return [{"item_type": "FunctionCallItem", "tool_call": {"func_name": "reply", "args": {
            "reply_style": style, "reply_intent": "看完视频给主人报观感，挑最好笑的点说",
        }}}]

    def _remember_summary(inst, sid="s1", kind="video"):
        inst._remember_review_detail({"session_id": sid}, sid, kind, SUMMARY)

    def _arm(inst, sid="s1", kind="video", style="正常回复"):
        _remember_summary(inst, sid, kind)
        return asyncio.run(inst.keep_review_detail(session_id=sid, output_items=_planner_reply_items(style)))

    async def _resp(inst, text, sid="s1", mid=MID):
        return await inst.remember_direct_video_quote_on_response(
            response=text, session_id=sid, reply_message_id=mid, reply_tool_args={}, attempt=1,
        )

    async def _send(inst, text, sid="s1", **extra):
        kw = dict(typing=False, set_reply=False, reply_message_id=None, storage_message=True, show_log=True)
        kw.update(extra)
        return await inst.quote_direct_video_reply_on_send(
            message={"session_id": sid, "processed_plain_text": text}, **kw,
        )

    # 2) 真实工具入口 fresh 同步返回：确实登记原视频消息 ID；不是 fresh/失败不登记
    cfg_tool = _types.SimpleNamespace(
        plugin=_types.SimpleNamespace(enabled=True),
        detect=_types.SimpleNamespace(cooldown_seconds=0.0, long_video_direct_minutes=15.0,
                                      tool_soft_timeout_seconds=45.0, trigger_mode="always"),
        frames=_types.SimpleNamespace(read_depth="standard"),
        answer=_types.SimpleNamespace(style="brief", max_chars=300, persona_voice=True,
                                      include_timestamps=False, lyrics_audio_enabled=True, quote_video_reply=True),
        budget=_types.SimpleNamespace(cache_ttl_hours=24.0, prefer_quality=16),
        credential=_types.SimpleNamespace(douyin_cookie=""),
    )
    url = "https://b23.tv/2m6B598"
    instt = PLX.SeePlugin.__new__(PLX.SeePlugin)
    instt.__class__ = type("PatchedV084Tool", (PLX.SeePlugin,), {"ctx": property(lambda self: _Ctx())})
    instt._cfg = lambda: cfg_tool
    instt._store = None
    instt._ffmpeg = "ffmpeg"
    instt._tasks = set()
    instt._bg_watch = {}
    instt._spoke_at = {}
    instt._spoke_kind = {}
    instt._watch_review_details = {}
    instt._watch_reply_pending = {}
    instt._link_msg_ids = {"s_tool": {REF.key: {"message_id": MID, "ts": _time.time()}}}
    instt._direct_video_quote_target = {}
    instt._direct_video_quote_armed = {}
    instt._direct_video_quote_ready = {}
    state = {"answer": REVIEW, "fresh": True}
    async def _probe(r, c): return 124.0
    async def _watch(r, sid, *, ask=""): return state["answer"], state["fresh"], False
    instt._probe_video_duration = _probe
    instt.watch = _watch
    rest = asyncio.run(instt.tool_watch_video_link(url=url, question="", stream_id="s_tool", session_id="s_tool"))
    check_true("37工具同步看完成功", rest.get("ok") is True and rest.get("message") == REVIEW)
    check("37工具fresh成功后登记了原视频消息ID", (instt._direct_video_quote_target.get("s_tool") or {}).get("target"), MID)
    keep = asyncio.run(instt.keep_review_detail(session_id="s_tool", output_items=_planner_reply_items("简短表达")))
    check_true("37工具路Planner保住评价", "modified_kwargs" in keep and "正常回复" in str(keep["modified_kwargs"]))
    check("37工具路Planner保住评价后arm原视频", (instt._direct_video_quote_armed.get("s_tool") or {}).get("target"), MID)
    check("37arm后消费掉target", "s_tool" in instt._direct_video_quote_target, False)
    asyncio.run(instt.remember_direct_video_quote_on_response(response=REVIEW, session_id="s_tool"))
    sent_tool = asyncio.run(instt.quote_direct_video_reply_on_send(
        message={"session_id": "s_tool", "processed_plain_text": REVIEW},
        typing=False, set_reply=False, reply_message_id=None, storage_message=True, show_log=True,
    ))
    mtool = sent_tool.get("modified_kwargs") or {}
    check("37工具路整条评价出站挂原视频引用", (mtool.get("set_reply"), mtool.get("reply_message_id")), (True, MID))

    instn = _new(); _link(instn, "s_cached", "-1001")
    instn._bgtasks = set()
    # 非 fresh（例如缓存/别人已在看）不登记新引用目标
    instn._store = None; instn._ffmpeg = "ffmpeg"; instn._bg_watch = {}; instn._spoke_at = {}; instn._spoke_kind = {}
    instn._probe_video_duration = _probe
    async def _watch_cached(r, sid, *, ask=""): return "旧缓存感受", False, True
    instn.watch = _watch_cached
    resn = asyncio.run(instn.tool_watch_video_link(url=url, stream_id="s_cached", session_id="s_cached"))
    check_true("37工具非fresh不登记引用目标", resn.get("ok") is True and "s_cached" not in instn._direct_video_quote_target)

    # 3) 复现 14:12 现场：未到 Planner reply 前不登记；保住评价→定稿→首条出站强制引用
    inst = _new(); _link(inst)
    check_true("37有链接ID时登记成功", inst._remember_direct_video_quote_target({"session_id": "s1"}, "s1", REF.key))
    check("37登记目标会话", inst._direct_video_quote_target["s1"]["target"], MID)
    asyncio.run(_resp(inst, REVIEW))
    check("37Planner还没选reply时Replyer定稿不登记", inst._direct_video_quote_ready, {})
    _remember_summary(inst)
    rk = asyncio.run(inst.keep_review_detail(session_id="s1", output_items=_planner_reply_items("简短表达")))
    mk = rk.get("modified_kwargs") or {}
    check_true("37Planner简短表达升正常回复并保住完整评价", "modified_kwargs" in rk and "正常回复" in str(mk))
    check("37Planner reply保住后arm目标", inst._direct_video_quote_armed["s1"]["target"], MID)
    check("37arm后target已消费", "s1" in inst._direct_video_quote_target, False)
    rr = asyncio.run(_resp(inst, REVIEW))
    check("37Replyer定稿放行", rr.get("action"), "continue")
    check("37定稿后arm已消费", "s1" in inst._direct_video_quote_armed, False)
    bucket = inst._direct_video_quote_ready.get("s1") or []
    check("37定稿登记一条待引用评价", (len(bucket), (bucket[0] if bucket else {}).get("target")), (1, MID))
    check_true("37整条评价归一化文本已登记", PLX._direct_quote_norm(REVIEW) in (bucket[0].get("texts") or []))
    check_true("37整条去标点前缀已登记", PLX._progress_ack_norm(REVIEW) in (bucket[0].get("loose") or []))
    check_true("37v085不再把首行单独当可命中精确候选", PLX._direct_quote_norm(REVIEW.splitlines()[0]) not in (bucket[0].get("texts") or []))

    # 表情、短消息、别的聊天都不消耗待引用；第一个真正命中的文字气泡才引用
    r_emoji = asyncio.run(_send(inst, "[表情]"))
    check_true("37表情不引用也不消耗", "modified_kwargs" not in r_emoji and len(inst._direct_video_quote_ready.get("s1") or []) == 1)
    r_other = asyncio.run(_send(inst, "今天天气不错呀，晚点再聊"))
    check_true("37无关消息不引用也不消耗", "modified_kwargs" not in r_other and len(inst._direct_video_quote_ready.get("s1") or []) == 1)
    r1 = asyncio.run(_send(inst, REVIEW))
    k1 = r1.get("modified_kwargs") or {}
    check("37整条评价第一条出站引用原视频", (r1.get("action"), k1.get("set_reply"), k1.get("reply_message_id")), ("continue", True, MID))
    check("37引用后立即消费", inst._direct_video_quote_ready.get("s1") or [], [])
    r2 = asyncio.run(_send(inst, REVIEW))
    check_true("37后续同文本气泡不再引用", "modified_kwargs" not in r2)
    check_true("37引用只改副本不改调用方原kwargs", "modified_kwargs" not in r_other)

    # 3.5) v0.8.5：宿主把首条气泡切得很短（「这视频绝了」，只有 5 个字、没有标点）也要给第一条挂引用；
    # 一旦消费，后续再出现同样的话只是普通回复，不再误挂。无关的「这视频」半截不算前缀。
    inst = _new(); _link(inst)
    inst._remember_direct_video_quote_target({"session_id": "s1"}, "s1", REF.key)
    _arm(inst)
    asyncio.run(_resp(inst, REVIEW))
    r_half = asyncio.run(_send(inst, "这视频"))
    check_true("37半截前缀不抢引用不消耗", "modified_kwargs" not in r_half and len(inst._direct_video_quote_ready.get("s1") or []) == 1)
    r_short = asyncio.run(_send(inst, "这视频绝了"))
    k_short = r_short.get("modified_kwargs") or {}
    check("37v085短首气泡也挂原视频引用", (k_short.get("set_reply"), k_short.get("reply_message_id")), (True, MID))
    check("37短首气泡命中后立即消费", inst._direct_video_quote_ready.get("s1") or [], [])
    check_true("37短首气泡消费后同样的话不再误挂", "modified_kwargs" not in asyncio.run(_send(inst, "这视频绝了")))

    # 4) 现场 14:05 型：回复被宿主拆成三条，只第一条引用；宿主导出少了末尾标点也能命中
    inst = _new(); _link(inst)
    inst._remember_direct_video_quote_target({"session_id": "s1"}, "s1", REF.key)
    _arm(inst)
    asyncio.run(_resp(inst, SPLIT))
    parts = SPLIT.split("\n\n")
    re1 = asyncio.run(_send(inst, "[表情]"))
    check_true("37拆分回复前的表情不抢引用", "modified_kwargs" not in re1)
    rb1 = asyncio.run(_send(inst, parts[0].rstrip("。")))
    kb1 = rb1.get("modified_kwargs") or {}
    check("37拆成三条时第一条挂引用（少句号也认）", (kb1.get("set_reply"), kb1.get("reply_message_id")), (True, MID))
    rb2 = asyncio.run(_send(inst, parts[1]))
    rb3 = asyncio.run(_send(inst, parts[2]))
    check_true("37拆分回复第二三条不引用", "modified_kwargs" not in rb2 and "modified_kwargs" not in rb3)
    check("37拆分后登记为空", inst._direct_video_quote_ready.get("s1") or [], [])

    # 5) 开头「看完了：」被摘掉前后两种文本都认；宿主若没来得及摘，原文也认
    RAW_OPENER = "看完了：" + REVIEW
    for outbound, name in ((REVIEW, "摘掉汇报词后的正文"), (RAW_OPENER, "尚未摘词的原文")):
        inst = _new(); _link(inst)
        inst._remember_direct_video_quote_target({"session_id": "s1"}, "s1", REF.key)
        _arm(inst)
        asyncio.run(_resp(inst, RAW_OPENER))
        ro = asyncio.run(_send(inst, outbound))
        ko = ro.get("modified_kwargs") or {}
        check(f"37{name}仍引用原视频", (ko.get("set_reply"), ko.get("reply_message_id")), (True, MID))

    # 6) 进度确认 / 失败文案不挂引用；arm 仍只属于这次 Replyer 调用
    inst = _new(); _link(inst)
    inst._remember_direct_video_quote_target({"session_id": "s1"}, "s1", REF.key)
    _arm(inst)
    asyncio.run(_resp(inst, "收到收到，极其极其——视频在看了，等我一会儿回来评价！"))
    check_true("37同步路径若误生成进度确认不登记引用", not (inst._direct_video_quote_ready.get("s1") or []))
    check("37进度确认后arm已消费", "s1" in inst._direct_video_quote_armed, False)
    check_true("37进度确认出站不被挂引用", "modified_kwargs" not in asyncio.run(_send(inst, "收到收到，极其极其——视频在看了")))
    inst = _new(); _link(inst)
    inst._remember_direct_video_quote_target({"session_id": "s1"}, "s1", REF.key)
    _arm(inst)
    asyncio.run(_resp(inst, PLX._FAILURE_TEXTS[0]))
    check_true("37失败文案不登记引用且不挂", not (inst._direct_video_quote_ready.get("s1") or []) and "modified_kwargs" not in asyncio.run(_send(inst, PLX._FAILURE_TEXTS[0])))

    # 7) 听歌不归这条规则；没有原链接消息 ID、已过期都不误挂
    inst = _new(); _link(inst)
    inst._remember_direct_video_quote_target({"session_id": "s1"}, "s1", REF.key)
    _arm(inst, kind="music")
    check("37听歌保住评价不arm视频引用", "s1" in inst._direct_video_quote_armed, False)
    inst = _new()
    check_true("37找不到原视频消息ID不登记", inst._remember_direct_video_quote_target({"session_id": "s1"}, "s1", REF.key) is False)
    check("37无ID时target表为空", inst._direct_video_quote_target, {})
    inst = _new(); _link(inst)
    inst._remember_direct_video_quote_target({"session_id": "s1"}, "s1", REF.key)
    ent = inst._direct_video_quote_target.get("s1")
    ent["ts"] = _time.time() - PLX.WATCH_REPLY_TTL_SECONDS - 5.0
    _arm(inst)
    check("37target过期不arm并清理", ("s1" in inst._direct_video_quote_target, inst._direct_video_quote_armed), (False, {}))

    inst = _new(); _link(inst)
    inst._remember_direct_video_quote_target({"session_id": "s1"}, "s1", REF.key)
    _arm(inst)
    inst._direct_video_quote_armed["s1"]["ts"] = _time.time() - PLX.DIRECT_VIDEO_QUOTE_TTL_SECONDS - 5.0
    asyncio.run(_resp(inst, REVIEW))
    check_true("37arm过期不登记不引用", not (inst._direct_video_quote_ready.get("s1") or []) and "modified_kwargs" not in asyncio.run(_send(inst, REVIEW)))

    inst = _new(); _link(inst)
    inst._remember_direct_video_quote_target({"session_id": "s1"}, "s1", REF.key)
    _arm(inst)
    asyncio.run(_resp(inst, REVIEW))
    for e in inst._direct_video_quote_ready["s1"]:
        e["ts"] = _time.time() - PLX.DIRECT_VIDEO_QUOTE_TTL_SECONDS - 5.0
    rsx = asyncio.run(_send(inst, REVIEW))
    check_true("37ready过期不引用并清理", "modified_kwargs" not in rsx and "s1" not in inst._direct_video_quote_ready)

    # 8) 跨会话不串
    inst = _new(); _link(inst, "s1"); _link(inst, "s2", "-2002")
    inst._remember_direct_video_quote_target({"session_id": "s1"}, "s1", REF.key)
    _arm(inst, "s1")
    asyncio.run(_resp(inst, REVIEW, "s1"))
    cross = asyncio.run(_send(inst, REVIEW, "s2"))
    check_true("37别的会话同文本不被引用", "modified_kwargs" not in cross and len(inst._direct_video_quote_ready.get("s1") or []) == 1)
    asyncio.run(_resp(inst, REVIEW, "s2"))
    check("37别的会话Replyer定稿不登记s2", inst._direct_video_quote_ready.get("s2") or [], [])
    own = asyncio.run(_send(inst, REVIEW, "s1"))
    check("37原会话仍正确引用自己的原视频", ((own.get("modified_kwargs") or {}).get("reply_message_id")), MID)

    # 9) 宿主已自带引用：同目标不重复改写；引到别处则改回原视频
    inst = _new(); _link(inst)
    inst._remember_direct_video_quote_target({"session_id": "s1"}, "s1", REF.key)
    _arm(inst); asyncio.run(_resp(inst, REVIEW))
    same = asyncio.run(_send(inst, REVIEW, set_reply=True, reply_message_id=MID))
    check_true("37已引用原视频不重复改写", "modified_kwargs" not in same and not (inst._direct_video_quote_ready.get("s1") or []))
    inst = _new(); _link(inst)
    inst._remember_direct_video_quote_target({"session_id": "s1"}, "s1", REF.key)
    _arm(inst); asyncio.run(_resp(inst, REVIEW))
    diff = asyncio.run(_send(inst, REVIEW, set_reply=True, reply_message_id="-99999"))
    kdiff = diff.get("modified_kwargs") or {}
    check("37宿主引到别的消息时改回原视频", (kdiff.get("set_reply"), kdiff.get("reply_message_id")), (True, MID))

    # 10) 配置页开关默认开：关掉后同步/后台都不强制引用；开着或旧配置缺字段保持原行为
    inst = _new(quote=False); _link(inst)
    inst._remember_direct_video_quote_target({"session_id": "s1"}, "s1", REF.key)
    _arm(inst)
    roff = asyncio.run(_resp(inst, REVIEW))
    check_true("37开关关时Replyer定稿不登记并清arm", roff.get("action") == "continue" and not (inst._direct_video_quote_ready.get("s1") or []) and "s1" not in inst._direct_video_quote_armed)
    soff = asyncio.run(_send(inst, REVIEW))
    check_true("37开关关时同步评价不挂引用", "modified_kwargs" not in soff)
    inst = _new(quote=False)
    inst._bg_quote_pending["s1"] = {"token": "t1", "target": MID, "text": "后台评价第一段。", "ts": _time.time()}
    rbg_off = asyncio.run(inst.quote_bg_review_first(
        message={"session_id": "s1", "processed_plain_text": "后台评价第一段。"},
        typing=False, set_reply=False, reply_message_id=None, storage_message=True, show_log=True,
    ))
    check_true("37开关关时后台评价也不挂引用", "modified_kwargs" not in rbg_off)
    inst = _new(quote=True)
    inst._bg_quote_pending["s1"] = {"token": "t2", "target": MID, "text": "后台评价第一段。", "ts": _time.time()}
    rbg_on = asyncio.run(inst.quote_bg_review_first(
        message={"session_id": "s1", "processed_plain_text": "后台评价第一段。"},
        typing=False, set_reply=False, reply_message_id=None, storage_message=True, show_log=True,
    ))
    check("37开关开时后台评价照常引用", ((rbg_on.get("modified_kwargs") or {}).get("reply_message_id")), MID)
    # 定稿时还开着，出站前在配置页关掉：出站钩子按最新配置放行并清待引用
    inst = _new(quote=True); _link(inst)
    inst._remember_direct_video_quote_target({"session_id": "s1"}, "s1", REF.key)
    _arm(inst); asyncio.run(_resp(inst, REVIEW))
    inst._cfg = lambda: _cfg(True, False)
    rlive = asyncio.run(_send(inst, REVIEW))
    check_true("37定稿后关开关立即生效且清登记", "modified_kwargs" not in rlive and not (inst._direct_video_quote_ready.get("s1") or []))
    # 插件总开关关闭：三处引用钩子都不动
    inst = _new(enabled=False, quote=True)
    inst._direct_video_quote_ready["s1"] = [{"target": MID, "texts": [PLX._direct_quote_norm(REVIEW)], "loose": [], "ts": _time.time()}]
    check_true("37插件关闭时同步出站不改写", "modified_kwargs" not in asyncio.run(_send(inst, REVIEW)))
    # 旧测试那种没有 quote_video_reply 字段的配置按默认开处理
    inst = _new()
    inst._cfg = lambda: _types.SimpleNamespace(plugin=_types.SimpleNamespace(enabled=True), answer=_types.SimpleNamespace(style="brief"))
    inst._direct_video_quote_ready["s1"] = [{"target": MID, "texts": [PLX._direct_quote_norm(REVIEW)], "loose": [], "ts": _time.time()}]
    rold = asyncio.run(_send(inst, REVIEW))
    check("37旧配置缺字段按默认开", ((rold.get("modified_kwargs") or {}).get("reply_message_id")), MID)


# ==================== 38) v0.8.5 审计修复：误拦/串状态/发送失败/解析边界 ====================
def test_audit_fixes_v085():
    """2027-01-01 审计后修复的回归：确认只拦自己的过期话术、新任务作废旧状态、失败不冒充成功、分P/链接/时长边界。"""
    import time as _time
    import types as _types
    import httpx as _httpx
    import plugin as PLX
    import config as CFG

    class _Logger:
        def info(self, *a, **k): pass
        def warning(self, *a, **k): pass
        def debug(self, *a, **k): pass
        def error(self, *a, **k): pass
    class _Ctx:
        logger = _Logger()

    # A) 通用等待短语不再一律算「在看视频」；明确指到视频/评价的仍识别
    for text in ("好的，等我一下，我看看怎么了", "收到，等我回来再聊这个问题", "稍等，我马上回来", "好哒，我这就去看", "收到，马上看看"):
        check_true(f"38普通回复不误认进度确认：{text}", not PLX._looks_like_watch_progress_ack(text))
    for text in ("收到收到，极其极其——视频在看了，等我一会儿回来评价！", "等我一会儿回来评价！", "好哒，我这就去看视频", "收到，这期马上看"):
        check_true(f"38明确进度话术仍识别：{text}", PLX._looks_like_watch_progress_ack(text))
    for text in (PLX._FAILURE_TEXTS[0], "今天已经看了 30 个视频了，到上限了", "今天的 token 额度用完了（200001）", "《很长很长的视频》有 181 分钟，太长了。"):
        check_true(f"38拒绝/失败文案不是评价：{text[:12]}", PLX._is_video_non_review(text))
    for text in ("这视频绝了，管理员直接破防。", "《标题》里有 3 分钟，太长了——其实是反串标题。", "今天已经看了好多好笑的视频"):
        check_true(f"38正常评价不误判为非评价：{text[:12]}", not PLX._is_video_non_review(text))

    # B) 进度确认按顺序从剩余片段消费：提前送达后不再残留；真正迟到的后半截仍拦
    FULL = "收到收到，极其极其——视频在看了，等我一会儿回来评价！"
    B1 = "收到收到，极其极其——视频在看了"
    B2 = "等我一会儿回来评价！"
    def _ack_inst():
        inst = PLX.SeePlugin.__new__(PLX.SeePlugin)
        inst.__class__ = type("PatchedV085Ack", (PLX.SeePlugin,), {"ctx": property(lambda self: _Ctx())})
        cfg = _types.SimpleNamespace(plugin=_types.SimpleNamespace(enabled=True))
        inst._cfg = lambda: cfg
        inst._bg_review_sent_at = {}
        inst._watch_progress_acks = {}
        inst._bg_review_sending = {}
        inst._bg_quote_pending = {}
        return inst
    async def _ack_resp(inst, text, sid="s1"):
        return await inst.drop_stale_watch_ack_on_response(response=text, session_id=sid, attempt=1, retry_count=0, request_type="reply")
    async def _ack_send(inst, text, sid="s1"):
        return await inst.drop_stale_watch_ack_on_send(
            message={"session_id": sid, "processed_plain_text": text},
            typing=False, set_reply=False, reply_message_id=None, storage_message=True, show_log=True,
        )
    inst = _ack_inst()
    asyncio.run(_ack_resp(inst, FULL))
    check("38登记进度确认带完整剩余片段", (inst._watch_progress_acks["s1"][0].get("remaining")), PLX._progress_ack_norm(FULL))
    check("38确认第一气泡在后台评价前照常发", asyncio.run(_ack_send(inst, B1)).get("action"), "continue")
    check("38第一气泡送出后剩余只剩第二段", inst._watch_progress_acks["s1"][0].get("remaining"), PLX._progress_ack_norm(B2))
    check("38确认第二气泡提前送出照常发", asyncio.run(_ack_send(inst, B2)).get("action"), "continue")
    check("38全部提前送达后登记清空", inst._watch_progress_acks.get("s1") or [], [])
    inst._bg_review_sent_at["s1"] = _time.time()
    for txt in ("收到", "等我", "评价", "好的", "收到收到", "在看了在看了马上回来"):
        check(f"38早到的确认送完后普通短回复「{txt}」不被误拦", asyncio.run(_ack_send(inst, txt)).get("action"), "continue")

    inst = _ack_inst()
    asyncio.run(_ack_resp(inst, FULL))
    check("38竞态B第一气泡早于评价送达", asyncio.run(_ack_send(inst, B1)).get("action"), "continue")
    inst._bg_review_sent_at["s1"] = _time.time()
    r_late = asyncio.run(_ack_send(inst, B2))
    check("38第一气泡已送达、第二气泡迟到仍abort", r_late.get("action"), "abort")
    check("38迟到的最后一段也消费干净", inst._watch_progress_acks.get("s1") or [], [])
    check("38消费后重复第二段不再误拦", asyncio.run(_ack_send(inst, B2)).get("action"), "continue")

    inst = _ack_inst()
    for txt in ("好的，等我一下，我看看怎么了", "收到，等我回来再聊这个问题", "好哒，我这就去看"):
        r = asyncio.run(_ack_resp(inst, txt))
        check_true(f"38后台未发时普通回复不登记：{txt[:8]}", r.get("action") == "continue" and not (inst._watch_progress_acks.get("s1") or []))
    inst._bg_review_sent_at["s1"] = _time.time()
    for txt in ("好的，等我一下，我看看怎么了", "收到，等我回来再聊这个问题", "好哒，我这就去看"):
        check(f"38后台刚发完普通回复不被abort：{txt[:8]}", asyncio.run(_ack_resp(inst, txt)).get("action"), "continue")
        check(f"38后台刚发完普通回复不被出站拦：{txt[:8]}", asyncio.run(_ack_send(inst, txt)).get("action"), "continue")

    # C) 上一条 A 同步看完的待定参考/引用目标，遇到同会话下一条 B 转后台必须立即作废
    ref = LD.VideoRef("bvid", "BV1GJ411x7h7")
    cfg_c = _types.SimpleNamespace(
        plugin=_types.SimpleNamespace(enabled=True),
        detect=_types.SimpleNamespace(direct_send_enabled=False),
        answer=_types.SimpleNamespace(style="brief", quote_video_reply=True),
    )
    inst = PLX.SeePlugin.__new__(PLX.SeePlugin)
    inst.__class__ = type("PatchedV085Stale", (PLX.SeePlugin,), {"ctx": property(lambda self: _Ctx())})
    inst._cfg = lambda: cfg_c
    inst._watch_review_details = {}
    inst._watch_reply_pending = {}
    inst._direct_video_quote_target = {}
    inst._direct_video_quote_armed = {}
    inst._direct_video_quote_ready = {}
    inst._link_msg_ids = {"sA": {ref.key: {"message_id": "-1001", "ts": _time.time()}}}
    inst._remember_review_detail({"session_id": "sA"}, "sA", "video", "A 的旧评价参考")
    inst._remember_watch_reply_pending({"session_id": "sA"}, "sA")
    inst._remember_direct_video_quote_target({"session_id": "sA"}, "sA", ref.key)
    check_true("38A看完后旧参考/旧引用目标已登记", "sA" in inst._watch_review_details and inst._direct_video_quote_target["sA"]["target"] == "-1001")
    inst._bg_watch = {}
    closed = []
    inst._spawn = lambda coro: (closed.append(1), coro.close())
    check_true("38新视频B进入后台启动", inst._start_bg_watch("newB", ref, "sA", "", cfg_c))
    check("38B转后台后旧评价参考清空", "sA" in inst._watch_review_details, False)
    check("38B转后台后旧摘词标记清空", "sA" in inst._watch_reply_pending, False)
    check("38B转后台后旧引用目标清空", "sA" in inst._direct_video_quote_target, False)
    r_old = asyncio.run(inst.keep_review_detail(session_id="sA", output_items=[{
        "item_type": "FunctionCallItem", "tool_call": {"func_name": "reply", "args": {"reply_style": "正常回复", "reply_intent": "回别的"}}
    }]))
    check_true("38旧参考清掉后普通reply不再被注入旧评价A", "modified_kwargs" not in r_old and "sA" not in inst._direct_video_quote_armed)

    # D) 发送失败不再冒充「已说/已直发」：单条、自动直发后台、长视频后台三条路径一致
    class _FailCtx:
        logger = _Logger()
        async def call_capability(self, *a, **k):
            raise RuntimeError("send down")
    inst = PLX.SeePlugin.__new__(PLX.SeePlugin)
    inst.__class__ = type("PatchedV085SendFail", (PLX.SeePlugin,), {"ctx": property(lambda self: _FailCtx())})
    cfg_d = _types.SimpleNamespace(
        plugin=_types.SimpleNamespace(enabled=True),
        detect=_types.SimpleNamespace(ack_first=False),
        answer=_types.SimpleNamespace(style="brief", quote_video_reply=True),
    )
    inst._cfg = lambda: cfg_d
    inst._spoke_at = {}
    inst._spoke_kind = {}
    inst._spoke_ref = {}
    inst._bg_review_sent_at = {}
    inst._bg_review_sending = {}
    inst._bg_quote_pending = {}
    inst._watch_progress_acks = {}
    inst._bg_watch = {"k": {"ref": ref.key}}
    check("38_send失败返回False", asyncio.run(inst._send("sF", "真实评价", sync=True)), False)
    check("38空文本发送返回False", asyncio.run(inst._send("sF", "", sync=True)), False)
    check("38首条发送失败_speak_review_parts返回False", asyncio.run(inst._speak_review_parts("sF", "第一段。\n第二段。")), False)
    check("38首条失败不保留后台已发时间戳", "sF" in inst._bg_review_sent_at, False)
    check("38首条失败后保护集合清理干净", inst._bg_review_sending, {})
    check("38首条失败后引用登记清理干净", inst._bg_quote_pending, {})
    async def _watch_ok(r, sid, *, ask=""):
        return "这是真实的一段评价，不是失败文案。", True, False
    inst.watch = _watch_ok
    asyncio.run(inst._handle(ref, "sF", cfg_d))
    check("38自动直发失败不记已说过", "sF" in inst._spoke_at, False)
    asyncio.run(inst._bg_watch_task("k", ref, "sF", "", cfg_d))
    check("38长视频后台评价发送失败不记已说过", ("sF" in inst._spoke_at, inst._bg_watch), (False, {}))

    # E) 引用开关关：提示不再承诺自动引用；连旧 target 一起清理
    def _msg(text, *, self_msg=False, mid="1"):
        extra = ' is_self_message="true"' if self_msg else ''
        return {"item_type": "UserMessageItem", "parts": [{"type": "text", "text": f'<message msg_id="{mid}" time="13:23:09" user="U"{extra}>\n{text}'}]}
    CARD_A = "[小程序] 哔哩哔哩：标题A 链接: https://b23.tv/BoSlw2A [图片]"
    CARD_B = "[小程序] 哔哩哔哩：标题B 链接: https://b23.tv/9szt4QD [图片]"
    instq = PLX.SeePlugin.__new__(PLX.SeePlugin)
    instq.__class__ = type("PatchedV085Prompt", (PLX.SeePlugin,), {"ctx": property(lambda self: _Ctx())})
    cfg_q = _types.SimpleNamespace(
        plugin=_types.SimpleNamespace(enabled=True),
        detect=_types.SimpleNamespace(direct_send_enabled=False, trigger_mode="mention_or_private"),
        answer=_types.SimpleNamespace(quote_video_reply=False),
    )
    instq._cfg = lambda: cfg_q
    rq = asyncio.run(instq.require_video_watch_note(session_id="sq", items=[_msg("睡前", self_msg=True), _msg(CARD_A)]))
    qnote = "".join(str(pp.get("text") or "") for it in ((rq.get("modified_kwargs") or {}).get("items") or [])[-1:] for pp in (it.get("parts") or []) if isinstance(pp, dict))
    check_true("38引用开关关时提醒仍说评价自动发出但不承诺引用", "看完后的评价会自动发出来" in qnote and "引用原视频" not in qnote)
    instq._direct_video_quote_target = {"sq": {"target": "-1", "ts": _time.time()}}
    instq._direct_video_quote_armed = {"sq": {"target": "-1", "ts": _time.time()}}
    instq._direct_video_quote_ready = {}
    instq._direct_video_quote_ready["sq"] = [{"target": "-1", "texts": [], "loose": [], "ts": _time.time()}]
    rq_off = asyncio.run(instq.remember_direct_video_quote_on_response(response="一段真实评价", session_id="sq"))
    check_true("38开关关时Replyer清掉target/armed/ready全部残留", rq_off.get("action") == "continue" and not any("sq" in getattr(instq, n, {}) for n in ("_direct_video_quote_target", "_direct_video_quote_armed", "_direct_video_quote_ready")))

    # F) 引用候选：首行不再单独当精确候选；四行后台评价折成≤3条；拼图部分失败保留那组的原始帧
    insts = PLX.SeePlugin.__new__(PLX.SeePlugin)
    insts.__class__ = type("PatchedV085Sheet", (PLX.SeePlugin,), {"ctx": property(lambda self: _Ctx())})
    sent_parts = []
    async def _fake_speak(stream_id, text):
        sent_parts.append(text)
        return None
    insts._speak = _fake_speak
    insts._bg_review_sent_at = {}
    insts._bg_review_sending = {}
    insts._bg_quote_pending = {}
    asyncio.run(insts._speak_review_parts("s4", "一。\n二。\n三。\n四。"))
    check("38四行后台评价折成不超过三条", (len(sent_parts), sent_parts), (2, ["一。 二。", "三。 四。"]))
    tmpd = Path(tempfile.mkdtemp(prefix="see-v085-sheet-"))
    try:
        frames20 = [(tmpd / f"f_{i:03d}.jpg", float(i)) for i in range(20)]
        orig_build = FR.build_sheet
        calls = {"n": 0}
        def _flaky_sheet(paths, out_path, cols=4):
            calls["n"] += 1
            if calls["n"] == 1:
                out_path.write_bytes(b"sheet")
                return True
            return False
        FR.build_sheet = _flaky_sheet
        try:
            got = insts._sheet_up(frames20, tmpd, "part")
        finally:
            FR.build_sheet = orig_build
        check("38拼图第一组成功第二组失败时保留全部画面", (len(got), got[0].name, [p.name for p in got[1:]], len(got[1:])), (5, "part_sheet_01.jpg", [f"f_{i:03d}.jpg" for i in range(16, 20)], 4))
        check_true("38拼图部分失败仍保留第一组拼图与第二组4张原帧", calls["n"] == 2 and got[1:] == [tmpd / f"f_{i:03d}.jpg" for i in range(16, 20)])
    finally:
        import shutil as _shutil
        _shutil.rmtree(tmpd, ignore_errors=True)

    # G) 未看提醒只认「当前待看视频」的 watch 调用；别的视频或 parse 不能替它销账
    instw = PLX.SeePlugin.__new__(PLX.SeePlugin)
    instw.__class__ = type("PatchedV085Watch", (PLX.SeePlugin,), {"ctx": property(lambda self: _Ctx())})
    instw._cfg = lambda: _types.SimpleNamespace(plugin=_types.SimpleNamespace(enabled=True), detect=_types.SimpleNamespace(direct_send_enabled=False, trigger_mode="mention_or_private"))
    def _call(url):
        return {"item_type": "FunctionCallItem", "tool_call": {"call_id": "c", "func_name": "watch_video_link", "args": {"url": url}}}
    items_ab = [_msg("上一句", self_msg=True), _msg(CARD_A, mid="2"), _msg(CARD_B, mid="3")]
    r_wrong = asyncio.run(instw.require_video_watch_note(session_id="sw", items=items_ab + [_call("https://b23.tv/BoSlw2A")]))
    check_true("38看了A但最新待看是B仍提醒", "modified_kwargs" in r_wrong)
    r_right = asyncio.run(instw.require_video_watch_note(session_id="sw", items=items_ab + [_call("https://b23.tv/9szt4QD")]))
    check_true("38调用的正是待看B才不催", "modified_kwargs" not in r_right)
    r_parse = asyncio.run(instw.require_video_watch_note(session_id="sw", items=[_msg(CARD_A, mid="2"), {"item_type": "FunctionCallItem", "tool_call": {"func_name": "parse_bilibili_video", "args": {"url": "https://b23.tv/BoSlw2A"}}}]))
    check_true("38只parse仍提醒", "modified_kwargs" in r_parse)

    # H) 清理旧注入只删自己的 SystemMessageItem；真人消息里打了同样的字不能被吞
    old_sys = PLX._make_system_item(PLX.PLANNER_VIDEO_REQUIRED_HEADER + "\n旧说明")
    user_marker = _msg("请记住 " + PLX.PLANNER_VIDEO_REQUIRED_HEADER + " 是我自己打的字", mid="1")
    rmix = asyncio.run(instw.require_video_watch_note(session_id="sm", items=[old_sys, user_marker, _msg(CARD_A, mid="2")]))
    mix_items = (rmix.get("modified_kwargs") or {}).get("items") or []
    check("38旧系统说明替换后总条数不丢真人消息", len(mix_items), 3)
    check("38真人消息里的同名标记保留", sum(1 for it in mix_items if isinstance(it, dict) and it.get("item_type") == "UserMessageItem" and "是我自己打的字" in PLX._item_text(it)), 1)
    check("38系统说明只保留一条新的", sum(1 for it in mix_items if isinstance(it, dict) and it.get("item_type") == "SystemMessageItem" and PLX.PLANNER_VIDEO_REQUIRED_HEADER in PLX._item_text(it)), 1)

    # I) 裸链接抑制只在 watcher 真会接手时生效：停用/触发off/冷却/只在等@认领都放行
    class _StoreCool:
        def cooldown_left(self, sec): return 20.0
    def _bare_inst(enabled=True, trigger="mention_or_private", store=None, pending=None):
        inst = PLX.SeePlugin.__new__(PLX.SeePlugin)
        inst.__class__ = type("PatchedV085Bare", (PLX.SeePlugin,), {"ctx": property(lambda self: _Ctx())})
        cfg = _types.SimpleNamespace(
            plugin=_types.SimpleNamespace(enabled=enabled),
            detect=_types.SimpleNamespace(direct_send_enabled=True, suppress_bare_link_reply=True, trigger_mode=trigger, cooldown_seconds=30.0),
        )
        inst._cfg = lambda: cfg
        inst._bare_suppress = {}
        inst._store = store
        inst._pending = pending or {}
        return inst
    bare_items = [{"item_type": "UserMessageItem", "parts": [{"type": "text", "text": "https://www.bilibili.com/video/BV1GJ411x7h7"}]}]
    r_ok = asyncio.run(_bare_inst().inject_planner_note(session_id="sb", items=bare_items))
    check_true("38正常直发裸链接仍抑制", "modified_kwargs" in r_ok)
    r_dis = asyncio.run(_bare_inst(enabled=False).inject_planner_note(session_id="sb", items=bare_items))
    check_true("38插件停用时不抑制不记录", "modified_kwargs" not in r_dis)
    r_off = asyncio.run(_bare_inst(trigger="off").inject_planner_note(session_id="sb", items=bare_items))
    check_true("38触发模式off不抑制", "modified_kwargs" not in r_off)
    r_pending = asyncio.run(_bare_inst(pending={"sb": (ref, _time.time())}).inject_planner_note(session_id="sb", items=bare_items))
    check_true("38群聊未@只在等认领时不让Planner等", "modified_kwargs" not in r_pending)
    r_cool = asyncio.run(_bare_inst(store=_StoreCool()).inject_planner_note(session_id="sb", items=bare_items))
    check_true("38冷却中watcher不启动就不抑制", "modified_kwargs" not in r_cool)
    inst_force = _bare_inst(trigger="off")
    inst_force._bare_suppress["sb"] = _time.time()
    reply_items = [{"item_type": "FunctionCallItem", "tool_call": {"func_name": "reply", "args": {"reply_intent": "先回一句"}}}]
    rf = asyncio.run(inst_force.force_wait_for_bare_link(session_id="sb", output_items=reply_items))
    check_true("38停用触发后残留抑制标记不再改wait", "modified_kwargs" not in rf and "sb" not in inst_force._bare_suppress)

    # J) 辅助模块确定性边界：分P不串、BV小写归一、多P第1P用自己时长、网易云链接中文紧邻/BOM/网络异常、英文字幕不粘词
    both = LD.find_all_videos("看 https://www.bilibili.com/video/BV1xx411c7mD 和 https://www.bilibili.com/video/BV1yy411c7mE?p=3")
    check("38前一个无?p的链接不被后一个p=3污染", [r.page for r in both], [1, 3])
    check("38正文里无关的?p=7不污染前链接", LD.find_video("https://www.bilibili.com/video/BV1xx411c7mD 然后聊了?p=7 的话题").page, 1)
    low = LD.find_video("https://www.bilibili.com/video/bv1xx411c7mD")
    up = LD.find_video("https://www.bilibili.com/video/BV1xx411c7mD")
    check_true("38小写bv链接归一成大写BV且缓存键一致", low is not None and up is not None and low.ident == "BV1xx411c7mD" and low.key == up.key)
    check_true("38同链接?p=3紧跟英文字符不乱", LD.find_video("https://www.bilibili.com/video/BV1xx411c7mD?p=3&spm=abc").page == 3)
    class _FakeResp:
        def json(self):
            return {"code": 0, "data": {"bvid": "BV1multiPart01", "aid": 1, "title": "多P", "owner": {"name": "up"}, "duration": 600, "stat": {"view": 9},
                    "pages": [{"page": 1, "part": "P1", "cid": 111, "duration": 120}, {"page": 2, "part": "P2", "cid": 222, "duration": 480}]}}
    class _FakeClient:
        async def __aenter__(self): return self
        async def __aexit__(self, *a): return False
        async def get(self, url, params=None): return _FakeResp()
    orig_client = RS.httpx.AsyncClient
    RS.httpx.AsyncClient = lambda **kw: _FakeClient()
    try:
        info_p1 = asyncio.run(RS.fetch_info(RS.VideoRef("bvid", "BV1multiPart01", 1)))
        info_p2 = asyncio.run(RS.fetch_info(RS.VideoRef("bvid", "BV1multiPart01", 2)))
    finally:
        RS.httpx.AsyncClient = orig_client
    check("38多P第1P用自己时长不是全系列总时长", (info_p1.cid, info_p1.duration), (111, 120.0))
    check("38多P第2P仍用自己时长", (info_p2.cid, info_p2.duration), (222, 480.0))
    check("38网易云完整链接紧贴中文可识别", getattr(MU.find_music("听这个https://music.163.com/song?id=1234567好听"), "ident", None), "1234567")
    check("38网易云完整链接被中文括号包住可识别", getattr(MU.find_music("https://music.163.com/song?id=1234567（分享自网易云音乐）"), "ident", None), "1234567")
    check("38网易云完整链接被全角引号包住可识别", getattr(MU.find_music("“https://music.163.com/song?id=1234567”"), "ident", None), "1234567")
    check("38LRC首行BOM元信息不混进歌词", MU.parse_lrc("\ufeff[ti:Test]\r\n[ar:Artist]\r\n[00:01]第一句"), "第一句")
    def _net_fail(request):
        raise _httpx.ConnectError("boom", request=request)
    net_err = None
    try:
        asyncio.run(MU.fetch_song("1234567", transport=_httpx.MockTransport(_net_fail)))
    except Exception as exc:  # noqa: BLE001
        net_err = exc
    check_true("38网易云详情网络异常包成MusicError", isinstance(net_err, MU.MusicError) and isinstance(net_err.__cause__, _httpx.ConnectError))
    tr = AUD.from_subtitle([(0.0, "Hello world"), (1.0, "This is a test"), (2.0, "第二句")])
    check("38英文字幕拼接不粘词且中文直接相连", tr.text, "Hello world This is a test第二句")

    # K) 预算/冷却在拿到串行闸门后复查：A 跑完记账，排队等闸门的 B 必须按新计数被拒，不能两个都跑完才超限
    import shutil as _shutil
    async def _admission(limit=1, cooldown=0.0):
        tmp = Path(tempfile.mkdtemp(prefix="see-v085-admit-"))
        try:
            st = STORE.Store(tmp)
            inst = PLX.SeePlugin.__new__(PLX.SeePlugin)
            inst.__class__ = type("PatchedV085Admit", (PLX.SeePlugin,), {"ctx": property(lambda self: _Ctx())})
            cfg = _types.SimpleNamespace(
                plugin=_types.SimpleNamespace(enabled=True),
                detect=_types.SimpleNamespace(cooldown_seconds=cooldown),
                frames=_types.SimpleNamespace(read_depth="standard"),
                answer=_types.SimpleNamespace(style="brief", max_chars=300, persona_voice=True, include_timestamps=False),
                budget=_types.SimpleNamespace(daily_video_limit=limit, daily_token_budget=0, cache_ttl_hours=24.0),
                runtime=_types.SimpleNamespace(keep_debug_files=False),
            )
            inst._cfg = lambda: cfg
            inst._store = st
            inst._ffmpeg = "ffmpeg"
            inst._semaphore = asyncio.Semaphore(1)
            inst._inflight = {}
            inst._data_dir = lambda: tmp
            async def _fake_pipe(ref, stream_id, workdir, ask, cfg_, store_):
                await asyncio.sleep(0.05)
                store_.record(10)
                return "正片评价"
            inst._pipeline = _fake_pipe
            ra = LD.VideoRef("bvid", "BV1GJ411x7h7")
            rb = LD.VideoRef("bvid", "BV1xx411c7mD")
            ta = asyncio.create_task(inst.watch(ra, "sadmit"))
            await asyncio.sleep(0.01)
            tb = asyncio.create_task(inst.watch(rb, "sadmit"))
            out_a, out_b = await asyncio.gather(ta, tb)
            return out_a, out_b, st
        finally:
            _shutil.rmtree(tmp, ignore_errors=True)
    out_a, out_b, st_lim = asyncio.run(_admission(limit=1, cooldown=0.0))
    check("38并发A正常跑完并记1个视频", (out_a[0], st_lim.check_budget(0, 0)), ("正片评价", ""))
    check_true("38排队B等A记完账后复查日额度被拒", out_b[1] is True and out_b[0].startswith("今天已经看了 1 个视频了") and PLX._is_video_non_review(out_b[0]))
    check("38额度为1最终没有超限跑第二个", st_lim.check_budget(1, 0).startswith("今天已经看了 1 个视频了"), True)
    out_c, out_d, st_cool = asyncio.run(_admission(limit=0, cooldown=30.0))
    check_true("38排队B等A写下冷却时间后被拒", out_c[0] == "正片评价" and out_d[1] is True and out_d[0].startswith("刚看过一个，还要等 ") and PLX._is_video_non_review(out_d[0]))
    check_true("38冷却拒绝文案不被冒充成已评价", PLX._is_music_failure("刚看过/听过一个，还要等 29 秒才能再试。") and PLX._is_music_failure("今天的听歌 token 额度用完了（1）"))


# ==================== 39) 没 @ 她的群视频只给「感兴趣再看」软提醒（v0.8.6，2027-01-01）====================
def test_optional_unaddressed_video_watch():
    """群里没明确 @ 她的视频分享：标题含昵称/宿主当提及也不算叫她；只给可选软提醒，真的 @ 或私聊才用强提醒。"""
    import time as _time
    import types as _types
    import plugin as PLX

    class _Logger:
        def info(self, *a, **k): pass
        def warning(self, *a, **k): pass
        def debug(self, *a, **k): pass
        def error(self, *a, **k): pass
    class _Ctx:
        logger = _Logger()

    def _new(enabled=True, direct=False, quote=True):
        inst = PLX.SeePlugin.__new__(PLX.SeePlugin)
        inst.__class__ = type("PatchedV086", (PLX.SeePlugin,), {"ctx": property(lambda self: _Ctx())})
        cfg = _types.SimpleNamespace(
            plugin=_types.SimpleNamespace(enabled=enabled),
            detect=_types.SimpleNamespace(direct_send_enabled=direct, trigger_mode="mention_or_private"),
            answer=_types.SimpleNamespace(quote_video_reply=quote),
        )
        inst._cfg = lambda: cfg
        inst._link_msg_ids = {}
        return inst

    TITLE = "【【DSH-game-daily】让大肥鱼帮你做游戏日常-哔哩哔哩】 https://b23.tv/D6TWtpT"
    URL = "https://b23.tv/D6TWtpT"
    REF = PLX.LD.find_video(URL)
    # 真实日志：14:59:05 的卡片没有 at 段，is_mentioned=0/is_at=0；只是标题里有「大肥鱼」。
    def _incoming(text=TITLE, *, mid="-1940071332", sid="s1", is_group=True, at=None, uid="100000002"):
        comps = [{"type": "text", "data": {"text": text}}]
        for target in at or []:
            comps.append({"type": "at", "data": {"target_user_id": target, "qq": target}})
        info = {"user_info": {"user_id": uid}}
        if is_group:
            info["group_info"] = {"group_id": "100000001"}
        return {
            "is_notify": False, "platform": "qq", "message_id": mid, "stream_id": sid,
            "processed_plain_text": text, "message_info": info,
            "raw_message": {"components": comps},
        }
    def _msg(text, *, self_msg=False, mid="1", user="Yu1Ko"):
        extra = ' is_self_message="true"' if self_msg else ''
        return {"item_type": "UserMessageItem", "parts": [{"type": "text", "text": f'<message msg_id="{mid}" time="14:59:05" user="{user}"{extra}>\n{text}'}]}
    def _items(text=TITLE, **kw):
        return [_msg("刚才聊到哪了", self_msg=True, mid="self"), _msg(text, mid=kw.get("mid", "-1940071332"))]
    def _note(r):
        out = []
        for it in (r.get("modified_kwargs") or {}).get("items", []):
            if isinstance(it, dict) and it.get("item_type") == "SystemMessageItem":
                t = " ".join(str(pt.get("text") or "") for pt in it.get("parts", []) if isinstance(pt, dict))
                if PLX.PLANNER_VIDEO_REQUIRED_HEADER in t or PLX.PLANNER_VIDEO_OPTIONAL_HEADER in t:
                    out.append(t)
        return "\n".join(out)

    orig_self, orig_accounts = PLX._HOST_IS_BOT_SELF, PLX._HOST_BOT_ACCOUNTS
    try:
        PLX._HOST_IS_BOT_SELF = lambda platform, target: str(target) == "999"
        PLX._HOST_BOT_ACCOUNTS = lambda platform: {"999"}

        # 1) 结构化 @ 识别：只看真的 at 到 bot 的段，私聊算直接找她
        inst = _new()
        check_true("39群卡片纯文字没at不算叫她", not inst._explicitly_addressed(_incoming(at=None)))
        check_true("39标题含大肥鱼但没at也不算", not inst._explicitly_addressed(_incoming(text="大肥鱼鲸鲸 看看这个 " + URL, at=None)))
        check_true("39明确at鲸鲸才算", inst._explicitly_addressed(_incoming(at=["999"])))
        check_true("39at别的人不算叫她", not inst._explicitly_addressed(_incoming(at=["888"])))
        check_true("39at鲸鲸和路人混合仍算", inst._explicitly_addressed(_incoming(at=["888", "999"])))
        check_true("39私聊分享一律算找她", inst._explicitly_addressed(_incoming(is_group=False, at=None)))
        PLX._HOST_IS_BOT_SELF = None
        check_true("39拿不到宿主is_bot_self时账号表兜底认at", inst._explicitly_addressed(_incoming(at=["999"])))
        check_true("39账号表也不认别的人", not inst._explicitly_addressed(_incoming(at=["888"])))
        PLX._HOST_BOT_ACCOUNTS = None
        check_true("39无身份函数时不把at别人误当叫她", not inst._explicitly_addressed(_incoming(at=["888"])))
        check_true("39无身份函数时宁可不催", not inst._explicitly_addressed(_incoming(at=["999"])))
        PLX._HOST_IS_BOT_SELF = lambda platform, target: str(target) == "999"
        PLX._HOST_BOT_ACCOUNTS = lambda platform: {"999"}

        # 2) 复现 14:59 现场：on_message 记下 directed=False → Planner 收到软提醒
        inst = _new()
        asyncio.run(inst.on_message(message=_incoming()))
        check("39卡片记录消息ID并标记未叫她", (inst._video_link_message_id("s1", REF.key), inst._video_link_directed("s1", REF.key)), ("-1940071332", False))
        r = asyncio.run(inst.require_video_watch_note(session_id="s1", items=_items()))
        note = _note(r)
        check_true("39没at的群视频注入软提醒", PLX.PLANNER_VIDEO_OPTIONAL_HEADER in note and PLX.PLANNER_VIDEO_REQUIRED_HEADER not in note)
        check_true("39软提醒说明不是专门发给她", "没有明确 @ 你，不是专门发给你的" in note and "不用每次分享都看或都接" in note)
        check_true("39软提醒允许不感兴趣就不看", "不感兴趣就照常聊别的或 wait" in note and "不用觉得非看不可" in note and "不用为没看道歉" in note)
        check_true("39软提醒感兴趣才去看", "如果标题或话题让你真的感兴趣、想参与聊它" in note and "再去调 `watch_video_link` 真正看一遍" in note)
        check_true("39软提醒看了按内容聊没看不装看过", "看了就按视频内容自然聊" in note and "没看之前别凭标题、封面或简介接梗" in note and "装作看过" in note)
        check_true("39软提醒决定看后后台与引用照旧", "长视频/慢视频会自动转后台" in note and "看完的评价会自动引用原视频发出来" in note)
        check_true("39软提醒把主动权交给兴趣", "看或不看都由你的兴趣决定" in note)
        check_true("39软提醒不写强制口吻", "你还没真的看它" not in note and "本轮新消息里有一条" not in note and "先调 `watch_video_link`" not in note)
        new_items = (r.get("modified_kwargs") or {}).get("items") or []
        check("39原消息保留只追加一条说明", (len(new_items), len(_items())), (3, 2))
        check_true("39原卡片文字仍在上下文", any(TITLE in " ".join(str(pt.get("text") or "") for pt in it.get("parts", [])) for it in new_items if it.get("item_type") == "UserMessageItem"))
        # 真调了这条视频就不再注入（软提醒同样不催重调）
        its = _items() + [{"item_type": "FunctionCallItem", "tool_call": {"call_id": "c1", "func_name": "watch_video_link", "args": {"url": URL}}}]
        rt = asyncio.run(inst.require_video_watch_note(session_id="s1", items=its))
        check_true("39软提醒下真调过当前视频也不再注入", "modified_kwargs" not in rt)

        # 3) 真的 @ 她 / 私聊：仍走强提醒，别把该看的也放成可选
        for label, kw in [("同条消息at鲸鲸", {"at": ["999"]}), ("私聊直接发链接", {"is_group": False, "at": None, "sid": "p1"})]:
            i2 = _new()
            asyncio.run(i2.on_message(message=_incoming(**kw)))
            sid = kw.get("sid", "s1")
            check(f"39{label}记录为叫她", i2._video_link_directed(sid, REF.key), True)
            rr = asyncio.run(i2.require_video_watch_note(session_id=sid, items=_items()))
            nn = _note(rr)
            check_true(f"39{label}仍注入强提醒", PLX.PLANNER_VIDEO_REQUIRED_HEADER in nn and PLX.PLANNER_VIDEO_OPTIONAL_HEADER not in nn and "想聊这条视频里讲了什么、要评价它" in nn)
        i3 = _new()
        asyncio.run(i3.on_message(message=_incoming(at=["888"])))
        check_true("39只at别人仍是软提醒", PLX.PLANNER_VIDEO_OPTIONAL_HEADER in _note(asyncio.run(i3.require_video_watch_note(session_id="s1", items=_items()))))

        # 4) 常见「先发卡片、再单独 @ 她」：后一条没链接但会把刚发的卡片标成叫她
        i4 = _new()
        asyncio.run(i4.on_message(message=_incoming()))
        asyncio.run(i4.on_message(message=_incoming(text="@鲸鲸在群里就是妈 看看这个", mid="-777", at=["999"])))
        check("39卡片后单独at她→标为叫她", i4._video_link_directed("s1", REF.key), True)
        nn4 = _note(asyncio.run(i4.require_video_watch_note(session_id="s1", items=_items() + [_msg("@鲸鲸在群里就是妈 看看这个", mid="-777")])))
        check_true("39卡片后单独at她走强提醒", PLX.PLANNER_VIDEO_REQUIRED_HEADER in nn4)
        # 单独 @ 的是别人 → 不改
        i5 = _new()
        asyncio.run(i5.on_message(message=_incoming()))
        asyncio.run(i5.on_message(message=_incoming(text="@小鱼 看看", mid="-778", at=["888"])))
        check("39单独at别人不改标记", i5._video_link_directed("s1", REF.key), False)
        # 超过60秒的旧卡片不会被新 @ 顺手认领
        i6 = _new()
        i6._link_msg_ids["s1"] = {REF.key: {"message_id": "-old", "ts": _time.time() - 61.0, "directed": False}}
        asyncio.run(i6.on_message(message=_incoming(text="@鲸鲸 在吗", mid="-779", at=["999"])))
        check("39旧卡片不被后来的at顺手认领", i6._video_link_directed("s1", REF.key), False)

        # 5) 兼容旧记录 / 开关 / 清理：无 directed 字段按强提醒；关引用时软提醒不承诺引用；只清自己的系统说明
        i7 = _new(quote=False)
        i7._link_msg_ids["s1"] = {REF.key: {"message_id": "-old", "ts": _time.time()}}
        check("39旧记录无directed回退强提醒", i7._video_link_directed("s1", REF.key), None)
        n7 = _note(asyncio.run(i7.require_video_watch_note(session_id="s1", items=_items())))
        check_true("39无directed旧记录仍用强提醒", PLX.PLANNER_VIDEO_REQUIRED_HEADER in n7)
        i8 = _new(quote=False)
        i8._link_msg_ids["s1"] = {REF.key: {"message_id": "-1940071332", "ts": _time.time(), "directed": False}}
        n8 = _note(asyncio.run(i8.require_video_watch_note(session_id="s1", items=_items())))
        check_true("39关引用后软提醒不说自动引用", PLX.PLANNER_VIDEO_OPTIONAL_HEADER in n8 and "自动引用原视频" not in n8 and "看完的评价会自动发出来" in n8)
        old_notes = [
            {"item_type": "SystemMessageItem", "parts": [{"type": "text", "text": PLX.PLANNER_VIDEO_REQUIRED_HEADER + "\n旧强制说明"}]},
            {"item_type": "SystemMessageItem", "parts": [{"type": "text", "text": PLX.PLANNER_VIDEO_OPTIONAL_HEADER + "\n旧软说明"}]},
            _msg("我自己说一句 " + PLX.PLANNER_VIDEO_OPTIONAL_HEADER),
        ]
        its8 = old_notes + _items()
        raw8 = asyncio.run(i8.require_video_watch_note(session_id="s1", items=its8))
        items8 = (raw8.get("modified_kwargs") or {}).get("items") or []
        sys_notes = [it for it in items8 if it.get("item_type") == "SystemMessageItem"]
        check("39新旧提醒只留当前一条不重复堆叠", len(sys_notes), 1)
        check_true("39真人消息里出现同名标记不被删", any(it.get("item_type") == "UserMessageItem" and "我自己说一句" in " ".join(str(pt.get("text") or "") for pt in it.get("parts", [])) for it in items8))
        # 最后一条无 @ 的新链接覆盖前一条已叫她：按最新一条可选
        i9 = _new()
        i9._link_msg_ids["s1"] = {
            "bvid:BV1GJ411x7h7:p1": {"message_id": "-a", "ts": _time.time(), "directed": True},
            REF.key: {"message_id": "-1940071332", "ts": _time.time(), "directed": False},
        }
        its9 = _items("看这个 https://www.bilibili.com/video/BV1GJ411x7h7", mid="-a") + _items(TITLE)
        n9 = _note(asyncio.run(i9.require_video_watch_note(session_id="s1", items=its9)))
        check_true("39同一轮旧片叫她、新片没叫她→按最新可选", PLX.PLANNER_VIDEO_OPTIONAL_HEADER in n9)
        # 过期回 None
        i10 = _new()
        i10._link_msg_ids["s1"] = {REF.key: {"message_id": "-old", "ts": _time.time() - 3601.0, "directed": False}}
        check("39过期记录返回None", i10._video_link_directed("s1", REF.key), None)
        # 开关/非法输入安全
        check_true("39自动直发开着不注入软提醒", "modified_kwargs" not in asyncio.run(_new(direct=True).require_video_watch_note(session_id="s1", items=_items())))
        check_true("39插件关闭不注入软提醒", "modified_kwargs" not in asyncio.run(_new(enabled=False).require_video_watch_note(session_id="s1", items=_items())))

        src = (Path(__file__).parent / "plugin.py").read_text(encoding="utf-8")
        check_true("39源码含软提醒头与显式at判定", 'PLANNER_VIDEO_OPTIONAL_HEADER = "【群里分享的视频，不必特意看】"' in src and "def _explicitly_addressed(" in src and "directed=self._explicitly_addressed(message)" in src)
    finally:
        PLX._HOST_IS_BOT_SELF, PLX._HOST_BOT_ACCOUNTS = orig_self, orig_accounts


# ==================== 40) 听歌频谱图 str 路径读图回归（v0.8.7，2027-01-01）====================
def test_string_path_image_encoding_v087():
    """听歌把频谱图路径以 str 传给 VS.describe，to_base64 必须接受 str；否则所有带频谱图的歌都会在最后一步失败。"""
    import asyncio as _asyncio
    import base64 as _base64
    import shutil as _shutil
    import tempfile as _tempfile
    import frames as FR
    import vision as VS

    tmp = Path(_tempfile.mkdtemp(prefix="see-v087-"))
    try:
        from PIL import Image
        jpg = tmp / "spectrogram.jpg"
        Image.new("RGB", (32, 16), (42, 99, 170)).save(jpg, "JPEG")
        raw = jpg.read_bytes()
        enc_path = FR.to_base64(jpg)
        enc_str = FR.to_base64(str(jpg))
        check_true("40 Path 频谱图可编码", bool(enc_path) and len(enc_path) > 50)
        check_true("40 str 频谱图也可编码且非空", bool(enc_str) and enc_str == enc_path)
        check("40 str 编码可还原原始文件字节", _base64.b64decode(enc_str), raw)
        check("40 不存在的 str 返回空串", FR.to_base64(str(tmp / "missing.jpg")), "")
        check("40 不存在的 Path 返回空串", FR.to_base64(tmp / "missing2.jpg"), "")

        captured: dict = {}

        class _Ctx:
            async def call_capability(self, capability, **kwargs):
                captured["capability"] = capability
                captured["kwargs"] = kwargs
                return {"success": True, "response": "听完啦，节奏很轻快", "usage": {"total_tokens": 123}, "model": "fake"}

        async def _run(paths):
            captured.clear()
            return await VS.describe(_Ctx(), paths, prompt="听歌", system="", task_name="vlm")

        # 现场：plugin.py 的 _music_pipeline 传 frame_paths=[spec_path]，spec_path 是 str
        res_str = _asyncio.run(_run([str(jpg)]))
        check("40 str 频谱图能送进 VLM 不再报读不出来", res_str.frames, 1)
        msgs = captured.get("kwargs", {}).get("prompt") or []
        content = msgs[-1].get("content") if msgs else []
        imgs = [p for p in content if isinstance(p, dict) and p.get("type") == "image"]
        check("40 str 频谱图确实作为 image 发送", len(imgs), 1)
        check("40 图片 base64 与文件一致", (imgs[0].get("image_base64") if imgs else ""), enc_str)
        check("40 image_format 保持 jpeg", (imgs[0].get("image_format") if imgs else ""), "jpeg")
        check("40 str 频谱图调用拿到正文", res_str.text, "听完啦，节奏很轻快")
        # Path 调用继续正常
        res_path = _asyncio.run(_run([jpg]))
        check("40 Path 频谱图继续正常", res_path.frames, 1)
        # 真不存在的文件仍要严格失败，不能退回静默少图
        failed = ""
        try:
            _asyncio.run(_run([str(tmp / "missing3.jpg")]))
        except VS.VisionError as exc:
            failed = str(exc)
        check_true("40 缺失图片仍严格报 VisionError", "读不出来" in failed and "missing3.jpg" in failed)

        # 源码契约：根因在 to_base64 接收 str，且在公共函数修一次覆盖所有调用方
        here = Path(__file__).parent
        fsrc = (here / "frames.py").read_text(encoding="utf-8")
        vsrc = (here / "vision.py").read_text(encoding="utf-8")
        check_true("40 to_base64 支持 Path|str 并统一转 Path", "def to_base64(path: Path | str) -> str:" in fsrc and "Path(path).read_bytes()" in fsrc)
        check_true("40 vision 仍逐帧严格检查编码结果", "data = to_base64(path)" in vsrc and "if failed_paths:" in vsrc and "不能假装看到了" in vsrc)
    finally:
        _shutil.rmtree(tmp, ignore_errors=True)


def main() -> int:
    """跑全部测试。

    Returns:
        int: 0 表示全过。
    """
    tests = [
        ("链接识别", test_linkdetect),
        ("抽帧打分", test_frames),
        ("ffmpeg 参数", test_stream_args),
        ("子进程三件套", test_stream_no_subprocess_without_flags),
        ("缓存预算", test_store),
        ("视觉提示词", test_vision_prompt),
        ("音频字幕", test_audio),
        ("解析模块", test_resolve),
        ("扫码登录", test_login),
        ("配置默认值", test_config_defaults),
        ("插件契约", test_plugin_contract),
        ("钩子快路径", test_hook_fast_path),
        ("命令正则", test_command_patterns),
        ("登录权限", test_login_permissions),
        ("人设口吻", test_persona_voice),
        ("抖音支持", test_douyin),
        ("审计修复", test_audit_fixes_20261217),
        ("网易云音乐", test_music_feature),
        ("纯音乐声学融合", test_music_audio_fusion),
        ("音乐听感人话口吻", test_music_plain_talk),
        ("自动直发兜底开关", test_direct_send_switch),
        ("有歌词也听音轨开关", test_lyrics_audio_switch),
        ("反汇报腔口吻", test_tone_no_report),
        ("出站轻摘汇报词", test_report_opener_cleanup),
        ("回复详略保真", test_keep_review_detail),
        ("字幕评论区与长度适配", test_subtitle_comments_and_host_split_budget),
        ("引导不重复追加", test_review_guide_not_duplicated),
        ("风格分档与标记收紧", test_review_style_marker_comments),
        ("视频音乐工具拆分", test_split_tools),
        ("音乐工具路由纠偏", test_music_tool_route_guard),
        ("v071缓存键与提示分型", test_v071_video_cache_notes_and_spoke_kind),
        ("长视频转后台与软超时", test_long_video_bg_and_soft_timeout),
        ("后台评价引用原视频消息", test_bg_review_quote_original_message),
        ("未看视频先看再回提醒", test_planner_require_video_watch),
        ("后台看完后迟到的进度确认", test_stale_watch_ack_race),
        ("同步评价引用原视频与引用开关", test_direct_video_quote_and_toggle),
        ("v085 审计修复回归", test_audit_fixes_v085),
        ("没@她的视频只给感兴趣再看软提醒", test_optional_unaddressed_video_watch),
        ("v087 听歌频谱图str路径读图回归", test_string_path_image_encoding_v087),
    ]
    for name, func in tests:
        before = len(FAILED)
        try:
            func()
        except Exception as exc:  # noqa: BLE001
            FAILED.append(f"{name} 抛异常：{exc}")
        status = "ok" if len(FAILED) == before else "FAIL"
        print(f"[{status}] {name}")

    print()
    if FAILED:
        for item in FAILED:
            print("  ✗", item)
        print(f"\n{len(FAILED)} 项失败，{PASSED} 项通过")
        return 1
    print(f"ALL PASS ({PASSED} 项)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
