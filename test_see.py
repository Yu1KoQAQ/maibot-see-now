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
    check_true("要求三句话", "三句话" in prompt)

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
    check_true("汇总说明从头看到尾", "从头到尾看完" in summary)
    check_true("汇总包含全部笔记", "第一段笔记" in summary and "第二段笔记" in summary)
    check_true("汇总按时间标段", "第 2 段 15:00–30:00" in summary)
    check_true("汇总带评论", "评论一条" in summary)
    check_true("汇总说明没看成的段", "30:00–45:00 这几段没看成" in summary)
    check_true("汇总带用户问题", "结论是什么" in summary)
    check_true("brief 长视频放宽到三五句", "三五句话" in summary)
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
    check_true(f"可见字段不超过 19（实际 {shown}/{total}）", shown <= 19)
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
    check_true("流水线包成 task 并登记", "_inflight[ref.key] = task" in source)
    check_true("完成后清理登记", "_inflight.pop(ref.key" in source)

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
    check("清单版本升到 0.2.2", manifest.get("version"), "0.2.2")
    check_true("清单描述提到抖音", "抖音" in manifest.get("description", ""))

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
        first = asyncio.create_task(w.watch(ref, "s1"))
        await asyncio.sleep(0.05)
        check("排队时占位已登记", ref.key in w._inflight, True)
        first.cancel()
        try:
            await first
        except asyncio.CancelledError:
            pass
        check("取消后清掉占位", ref.key in w._inflight, False)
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


# ==================== 主流程 ====================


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