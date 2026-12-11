"""Build the Ultra-Concise 4-Slide Plain-Chinese Group Presentation Deck (2026-12-10).
Designed to slot directly into the group's 5-step storyline (3 slides for Experience
Mechanism + 1 slide for Cross-Hardware & Direct 2x2 Reflection), with ZERO code jargon
("非人类语言").

Slides (4 total):
  P1  经验机制设计：先“防作弊”去伪存真，再按显卡参数克制迁移
  P2  实测成果：逼近显卡带宽极限，同卡 6/6 全面超越 PyTorch 现代编译器
  P3  受控消融与洞察：干净经验显著提通过率，但“少而精”远胜“频繁硬塞”
  P4  边界延伸与总结反思：跨四代显卡迁移规律 × 轻量/重型框架效率对照
"""
from __future__ import annotations

import xml.etree.ElementTree as ET
import zipfile
from pathlib import Path
from xml.sax.saxutils import escape as xml_escape

from PIL import Image

OUT_DIR = Path(r"C:\Users\LanTF\Documents\Learning Place\CS\Innovation_Practice\yjx_kernel\deliverables")
ASSET_DIR = OUT_DIR / "assets_human_4p"
BASE_CONTAINER_PPTX = Path(r"C:\Users\LanTF\Documents\ChatGPT\Researching\deliverables\科研项目阶段汇报_Experience_v22与CrossGPU_20261208.pptx")
PPTX_PATH = OUT_DIR / "GPU_Kernel经验机制与延伸验证_4页极简人话版_20261210.pptx"

PT = 12700
SLIDE_W_PT = 960
SLIDE_H_PT = 540
SLIDE_W = SLIDE_W_PT * PT
SLIDE_H = SLIDE_H_PT * PT
TOTAL_PAGES = 4

C_NAVY = "0F172A"
C_NAVY2 = "1E293B"
C_TEAL = "0F766E"
C_TEAL_BG = "F0FDFA"
C_CYAN = "0284C7"
C_CYAN_BG = "F0F9FF"
C_RED = "DC2626"
C_RED_BG = "FEF2F2"
C_AMBER = "D97706"
C_AMBER_BG = "FFFBEB"
C_PURPLE = "7C3AED"
C_PURPLE_BG = "F5F3FF"
C_BG = "F8FAFC"
C_WHITE = "FFFFFF"
C_BORDER = "CBD5E1"
C_SLATE = "475569"
C_MUTED = "64748B"
C_ROW_ALT = "F1F5F9"


def emu(pt_val: float) -> int:
    return int(round(pt_val * PT))


class SlideBuilder:
    def __init__(self, bg_hex: str = C_BG):
        self.bg_hex = bg_hex
        self.shapes: list[str] = []
        self.next_id = 2
        self.images: list[tuple[str, Path]] = []
        self.notes: list[str] = []

    def _id(self) -> int:
        val = self.next_id
        self.next_id += 1
        return val

    def add_rect(
        self,
        x_pt: float,
        y_pt: float,
        w_pt: float,
        h_pt: float,
        fill: str | None = C_WHITE,
        border: str | None = None,
        border_pt: float = 0.75,
        rounded: bool = False,
        name: str = "Rect",
    ) -> None:
        sid = self._id()
        prst = "roundRect" if rounded else "rect"
        av = '<a:avLst><a:gd name="adj" fmla="val 4000"/></a:avLst>' if rounded else "<a:avLst/>"
        fill_xml = f'<a:solidFill><a:srgbClr val="{fill}"/></a:solidFill>' if fill else "<a:noFill/>"
        ln_xml = (
            f'<a:ln w="{emu(border_pt)}"><a:solidFill><a:srgbClr val="{border}"/></a:solidFill></a:ln>'
            if border else '<a:ln w="0"><a:noFill/></a:ln>'
        )
        self.shapes.append(
            f'<p:sp>'
            f'<p:nvSpPr><p:cNvPr id="{sid}" name="{xml_escape(name)}"/><p:cNvSpPr/><p:nvPr/></p:nvSpPr>'
            f'<p:spPr>'
            f'<a:xfrm><a:off x="{emu(x_pt)}" y="{emu(y_pt)}"/><a:ext cx="{emu(w_pt)}" cy="{emu(h_pt)}"/></a:xfrm>'
            f'<a:prstGeom prst="{prst}">{av}</a:prstGeom>'
            f'{fill_xml}{ln_xml}'
            f'</p:spPr>'
            f'<p:txBody><a:bodyPr wrap="square"/><a:lstStyle/><a:p><a:endParaRPr lang="zh-CN"/></a:p></p:txBody>'
            f'</p:sp>'
        )

    def add_textbox(
        self,
        x_pt: float,
        y_pt: float,
        w_pt: float,
        h_pt: float,
        paragraphs: list[dict],
        fill: str | None = None,
        border: str | None = None,
        border_pt: float = 0.75,
        rounded: bool = False,
        pad_lr_pt: float = 6,
        pad_tb_pt: float = 4,
        valign: str = "t",
        name: str = "TextBox",
    ) -> None:
        sid = self._id()
        prst = "roundRect" if rounded else "rect"
        av = '<a:avLst><a:gd name="adj" fmla="val 4000"/></a:avLst>' if rounded else "<a:avLst/>"
        fill_xml = f'<a:solidFill><a:srgbClr val="{fill}"/></a:solidFill>' if fill else "<a:noFill/>"
        ln_xml = (
            f'<a:ln w="{emu(border_pt)}"><a:solidFill><a:srgbClr val="{border}"/></a:solidFill></a:ln>'
            if border else '<a:ln w="0"><a:noFill/></a:ln>'
        )
        p_xmls = []
        for p in paragraphs:
            algn = {
                "l": "l", "left": "l",
                "c": "ctr", "ctr": "ctr", "center": "ctr",
                "r": "r", "right": "r",
                "j": "just",
            }.get(p.get("align", "l"), "l")
            spc_aft = int(round(p.get("spc_aft", 3) * 100))
            spc_bef = int(round(p.get("spc_bef", 0) * 100))
            ln_spc = p.get("line_pct", 120)
            pPr = (
                f'<a:pPr algn="{algn}">'
                f'<a:lnSpc><a:spcPct val="{int(ln_spc * 1000)}"/></a:lnSpc>'
                f'<a:spcBef><a:spcPts val="{spc_bef}"/></a:spcBef>'
                f'<a:spcAft><a:spcPts val="{spc_aft}"/></a:spcAft>'
                f'</a:pPr>'
            )
            runs = p.get("runs")
            if runs is None:
                runs = [{
                    "text": p.get("text", ""),
                    "size": p.get("size", 11),
                    "bold": p.get("bold", False),
                    "color": p.get("color", C_NAVY),
                    "font": p.get("font", "Microsoft YaHei"),
                }]
            r_xmls = []
            for r in runs:
                sz = int(round(r.get("size", 11) * 100))
                b = "1" if r.get("bold", False) else "0"
                col = r.get("color", C_NAVY)
                fnt = xml_escape(r.get("font", "Microsoft YaHei"))
                rPr_xml = (
                    f'<a:rPr lang="zh-CN" altLang="en-US" sz="{sz}" b="{b}" dirty="0">'
                    f'<a:solidFill><a:srgbClr val="{col}"/></a:solidFill>'
                    f'<a:latin typeface="{fnt}"/><a:ea typeface="{fnt}"/><a:cs typeface="{fnt}"/>'
                    f'</a:rPr>'
                )
                lines = str(r.get("text", "")).split("\n")
                for li, line in enumerate(lines):
                    if li > 0:
                        r_xmls.append(f'<a:br>{rPr_xml}</a:br>')
                    r_xmls.append(f'<a:r>{rPr_xml}<a:t>{xml_escape(line)}</a:t></a:r>')
            p_xmls.append(f'<a:p>{pPr}{"".join(r_xmls)}<a:endParaRPr lang="zh-CN" sz="1000"/></a:p>')

        self.shapes.append(
            f'<p:sp>'
            f'<p:nvSpPr><p:cNvPr id="{sid}" name="{xml_escape(name)}"/><p:cNvSpPr/><p:nvPr/></p:nvSpPr>'
            f'<p:spPr>'
            f'<a:xfrm><a:off x="{emu(x_pt)}" y="{emu(y_pt)}"/><a:ext cx="{emu(w_pt)}" cy="{emu(h_pt)}"/></a:xfrm>'
            f'<a:prstGeom prst="{prst}">{av}</a:prstGeom>'
            f'{fill_xml}{ln_xml}'
            f'</p:spPr>'
            f'<p:txBody>'
            f'<a:bodyPr wrap="square" lIns="{emu(pad_lr_pt)}" tIns="{emu(pad_tb_pt)}" '
            f'rIns="{emu(pad_lr_pt)}" bIns="{emu(pad_tb_pt)}" anchor="{valign}"/>'
            f'<a:lstStyle/>{"".join(p_xmls)}'
            f'</p:txBody>'
            f'</p:sp>'
        )

    def add_image(
        self,
        img_path: Path,
        x_pt: float,
        y_pt: float,
        max_w_pt: float,
        max_h_pt: float,
        border: str | None = C_BORDER,
        name: str = "Picture",
    ) -> None:
        with Image.open(img_path) as im:
            pw, ph = im.size
        scale = min(max_w_pt / pw, max_h_pt / ph)
        w_pt = pw * scale
        h_pt = ph * scale
        ox = emu(x_pt + (max_w_pt - w_pt) / 2.0)
        oy = emu(y_pt + (max_h_pt - h_pt) / 2.0)
        rid = f"rImg{len(self.images) + 1}"
        self.images.append((rid, img_path))
        sid = self._id()
        ln_xml = (
            f'<a:ln w="{emu(0.75)}"><a:solidFill><a:srgbClr val="{border}"/></a:solidFill></a:ln>'
            if border else '<a:ln w="0"><a:noFill/></a:ln>'
        )
        self.shapes.append(
            f'<p:pic>'
            f'<p:nvPicPr><p:cNvPr id="{sid}" name="{xml_escape(name)}"/>'
            f'<p:cNvPicPr><a:picLocks noChangeAspect="1"/></p:cNvPicPr><p:nvPr/></p:nvPicPr>'
            f'<p:blipFill><a:blip r:embed="{rid}"/><a:stretch><a:fillRect/></a:stretch></p:blipFill>'
            f'<p:spPr>'
            f'<a:xfrm><a:off x="{ox}" y="{oy}"/><a:ext cx="{emu(w_pt)}" cy="{emu(h_pt)}"/></a:xfrm>'
            f'<a:prstGeom prst="rect"><a:avLst/></a:prstGeom>{ln_xml}'
            f'</p:spPr>'
            f'</p:pic>'
        )

    def add_header(self, section_tag: str, title: str, subtitle: str, page_num: int, accent: str = C_TEAL) -> None:
        self.add_rect(36, 22, 5, 22, fill=accent, name="AccentBar")
        self.add_textbox(
            46, 17, 620, 18,
            [{"text": section_tag, "size": 10.0, "bold": True, "color": accent}],
            pad_lr_pt=2, pad_tb_pt=1, name="SectionTag",
        )
        self.add_textbox(
            46, 33, 876, 26,
            [{"text": title, "size": 19.2, "bold": True, "color": C_NAVY}],
            pad_lr_pt=2, pad_tb_pt=1, name="Title",
        )
        self.add_textbox(
            46, 59, 878, 17,
            [{"text": subtitle, "size": 10.4, "color": C_SLATE}],
            pad_lr_pt=2, pad_tb_pt=1, name="Subtitle",
        )
        self.add_rect(36, 78, 888, 1.2, fill=C_BORDER, name="TopRule")
        self.add_textbox(
            36, 514, 760, 18,
            [{"text": "自进化 GPU 算子优化 · 可信经验机制与边界延伸（全部结果基于严格高精度实测）", "size": 8.6, "color": C_MUTED}],
            pad_lr_pt=0, pad_tb_pt=1, name="FooterLeft",
        )
        self.add_textbox(
            820, 514, 104, 18,
            [{"text": f"{page_num} / {TOTAL_PAGES}", "size": 9.0, "bold": True, "color": C_SLATE, "align": "r"}],
            pad_lr_pt=0, pad_tb_pt=1, name="FooterRight",
        )

    def to_slide_xml(self) -> str:
        return (
            '<?xml version="1.0" encoding="utf-8"?>'
            '<p:sld xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main" '
            'xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships" '
            'xmlns:p="http://schemas.openxmlformats.org/presentationml/2006/main">'
            '<p:cSld>'
            f'<p:bg><p:bgPr><a:solidFill><a:srgbClr val="{self.bg_hex}"/></a:solidFill><a:effectLst/></p:bgPr></p:bg>'
            '<p:spTree>'
            '<p:nvGrpSpPr><p:cNvPr id="1" name=""/><p:cNvGrpSpPr/><p:nvPr/></p:nvGrpSpPr>'
            '<p:grpSpPr><a:xfrm><a:off x="0" y="0"/><a:ext cx="0" cy="0"/><a:chOff x="0" y="0"/><a:chExt cx="0" cy="0"/></a:xfrm></p:grpSpPr>'
            + "".join(self.shapes)
            + "</p:spTree></p:cSld><p:clrMapOvr><a:masterClrMapping/></p:clrMapOvr></p:sld>"
        )

    def to_notes_xml(self) -> str:
        paras = [
            f'<a:p><a:pPr marL="180000" indent="-90000"><a:buChar char="•"/></a:pPr>'
            f'<a:r><a:rPr lang="zh-CN" sz="1100"/><a:t>{xml_escape(n)}</a:t></a:r></a:p>'
            for n in (self.notes or ["极简人话汇报，零代码黑话。"])
        ]
        return (
            '<?xml version="1.0" encoding="utf-8"?>'
            '<p:notes xmlns:a="http://schemas.openxmlformats.org/drawingml/2006/main" '
            'xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships" '
            'xmlns:p="http://schemas.openxmlformats.org/presentationml/2006/main">'
            '<p:cSld><p:spTree>'
            '<p:nvGrpSpPr><p:cNvPr id="1" name=""/><p:cNvGrpSpPr/><p:nvPr/></p:nvGrpSpPr>'
            '<p:grpSpPr><a:xfrm/></p:grpSpPr>'
            '<p:sp><p:nvSpPr><p:cNvPr id="2" name="Slide Image Placeholder 1"/>'
            '<p:cNvSpPr><a:spLocks noGrp="1"/></p:cNvSpPr><p:nvPr><p:ph type="sldImg" idx="0"/></p:nvPr></p:nvSpPr><p:spPr/></p:sp>'
            '<p:sp><p:nvSpPr><p:cNvPr id="3" name="Notes Placeholder 2"/>'
            '<p:cNvSpPr><a:spLocks noGrp="1"/></p:cNvSpPr><p:nvPr><p:ph type="body" idx="1"/></p:nvPr></p:nvSpPr><p:spPr/>'
            f'<p:txBody><a:bodyPr/><a:lstStyle/>{"".join(paras)}</p:txBody></p:sp>'
            '</p:spTree></p:cSld><p:clrMapOvr><a:masterClrMapping/></p:clrMapOvr></p:notes>'
        )


def build_slides() -> list[SlideBuilder]:
    slides: list[SlideBuilder] = []

    # ==========================================================================
    # SLIDE 1 / 4: Complete Experience Mechanism Architecture (4-Stage Loop)
    # ==========================================================================
    s = SlideBuilder()
    s.add_header(
        "01 · 经验机制设计",
        "可信经验机制：一套“去伪存真 → 参数解耦 → 按需注入”的自进化闭环",
        "针对传统经验库“藏假经验、换卡失效、乱塞帮倒忙”三大痛点，设计四步闭环机制",
        1,
        accent=C_TEAL,
    )

    stages = [
        (
            "① 经验怎么攒？",
            "三关严审 · 去伪存真",
            C_RED, C_RED_BG,
            [
                "• 痛点：大模型会偷偷降精度刷 15 倍假加速，或偷调现成库。",
                "• 入库三道硬门槛：",
                "  1) 源码+运行双查禁偷跑",
                "  2) 换 4 种极端数据验真精度",
                "  3) 真提速且有可复用规律",
                "• 效果：回扫 51 个高分抓出 5 个作弊（0误伤），纯化出 64 条真经验。",
            ],
        ),
        (
            "② 经验怎么存？",
            "思路与显卡参数分离",
            C_TEAL, C_TEAL_BG,
            [
                "• 痛点：把旧显卡的分块数字写死在经验里，换张卡就变慢。",
                "• 模板化解耦存储：",
                "  1) 经验卡只保留通用算法思路（分块、缓存复用、防越界）",
                "  2) 具体硬件参数留成空白槽",
                "• 动态填参：用前实时填入当前显卡的算力、带宽与缓存规格。",
            ],
        ),
        (
            "③ 开局怎么选？",
            "举一反三 · 远域留白",
            C_CYAN, C_CYAN_BG,
            [
                "• 严格防抄答案：测新算子时自动屏蔽本题历史，只借同类题经验。",
                "• 同类算子精准匹配：优先抽取同家族最相关的干净经验卡。",
                "• 远域算子主动留白：遇到差异大的新类型算子，开局主动给 0 条经验，宁缺毋滥，杜绝硬塞经验反而变慢。",
            ],
        ),
        (
            "④ 卡壳怎么办？",
            "按 4 类症状动态提示",
            C_AMBER, C_AMBER_BG,
            [
                "• 开局不塞满上下文，边写边测，撞墙时按报错原因分诊派发锦囊：",
                "  1) 语法或违规写法被拦截",
                "  2) 隐式调回框架底层算子",
                "  3) 边界或非连续数据算错",
                "  4) 速度停滞进入性能瓶颈",
                "• 跑出的新合规高分算子过三关后自动入库，反哺后续任务。",
            ],
        ),
    ]

    for i, (st_num, st_sub, col, bg, bullets) in enumerate(stages):
        sx = 36 + i * 227
        # Outer card
        s.add_rect(sx, 92, 206, 268, fill=C_WHITE, border=col, border_pt=1.2, rounded=True)
        # Top colored banner
        s.add_rect(sx, 92, 206, 44, fill=bg, border=col, border_pt=0.75, rounded=True)
        s.add_textbox(
            sx + 6, 95, 194, 38,
            [
                {"text": st_num, "size": 10.6, "bold": True, "color": col, "align": "c", "spc_aft": 1},
                {"text": st_sub, "size": 9.2, "bold": True, "color": C_NAVY, "align": "c"},
            ],
            pad_lr_pt=2, pad_tb_pt=1,
        )
        paras = [{"text": b, "size": 8.9, "color": C_NAVY, "spc_aft": 4.2, "line_pct": 120} for b in bullets]
        s.add_textbox(sx + 8, 142, 190, 212, paras, pad_lr_pt=2, pad_tb_pt=2)
        if i < 3:
            s.add_textbox(
                sx + 206, 206, 21, 30,
                [{"text": "→", "size": 16, "bold": True, "color": C_SLATE, "align": "c"}],
                pad_lr_pt=0, pad_tb_pt=0, valign="ctr",
            )

    # Closed-loop flow ribbon
    s.add_textbox(
        36, 370, 888, 30,
        [
            {
                "runs": [
                    {"text": "⟲ 自进化在线闭环：", "size": 9.8, "bold": True, "color": "FBBF24"},
                    {"text": "新任务进来 → 按家族选卡并填入当前显卡规格 (②③) → 写代码与按症状救援 (④) → 过三关严审验真 (①) → 沉淀新真经验反哺下一题", "size": 9.5, "color": C_WHITE},
                ],
                "align": "c",
            }
        ],
        fill=C_NAVY, border=C_TEAL, border_pt=1.0, rounded=True, pad_lr_pt=8, pad_tb_pt=4, valign="ctr",
    )

    # Bottom contrast strip: Old vs Ours
    s.add_textbox(
        36, 410, 434, 94,
        [
            {"text": "对比 · 传统静态文本经验库为什么容易失效？", "size": 10.4, "bold": True, "color": C_SLATE, "spc_aft": 4},
            {"text": "• 不查精度作弊：容易把 15 倍假加速当“好经验”存进去，越学越歪。\n• 写死旧卡参数、不管相不相关全塞进提示词：换算子产生负迁移，换一张显卡性能直接崩盘。", "size": 9.1, "color": C_SLATE, "line_pct": 124},
        ],
        fill=C_ROW_ALT, border=C_BORDER, rounded=True, pad_lr_pt=11, pad_tb_pt=7,
    )
    s.add_textbox(
        490, 410, 434, 94,
        [
            {"text": "核心创新 · 我们的可信参数化经验机制解决了什么？", "size": 10.4, "bold": True, "color": C_TEAL, "spc_aft": 4},
            {"text": "• 入口绝对干净：严格防作弊把关，确保库里 64 条经验 100% 真实有效。\n• 存得通用、用得克制：思路与硬件参数解耦 + 远域留白 + 报错分诊，兼顾“不出错、能迁移、不帮倒忙”。", "size": 9.1, "color": C_NAVY, "line_pct": 124},
        ],
        fill=C_TEAL_BG, border=C_TEAL, rounded=True, pad_lr_pt=11, pad_tb_pt=7,
    )
    s.notes = [
        "60 秒把整套经验机制的 4 步设计闭环讲得明明白白：怎么攒（三关严审去伪）→ 怎么存（思路与硬件参数分离）→ 开局怎么选（同类匹配 + 远域留白 + 防抄原题）→ 卡壳怎么办（4 类症状动态提示 + 在线反哺）。",
    ]
    slides.append(s)

    # ==========================================================================
    # SLIDE 2 / 4: Main Experimental Results (Fig 2 + 3 Punchy Takeaways)
    # ==========================================================================
    s = SlideBuilder()
    s.add_header(
        "02 · 经验机制实测成果",
        "显著提效：逼近显卡带宽上限，同卡 6/6 全面超越 PyTorch 现代编译器",
        "全部实验在严格高精度、屏蔽原题答案的公平条件下完成，并在同一张空闲显卡上与现代编译器正面对比",
        2,
        accent=C_TEAL,
    )
    s.add_image(ASSET_DIR / "human_fig2_main_results.png", 36, 86, 888, 324, name="HumanFig2")

    cards2 = [
        ("救活失败任务 · 逼近物理上限", "同类算子全员跑到显卡带宽天花板的 93%–96%；救活无经验 2 次全败的极值查找（92.5%），最小值首次写对开销直降 71%。", C_TEAL, C_TEAL_BG),
        ("攻克高难算子 · 支持从零自进化", "在“矩阵乘+激活+Softmax”高难融合题上，无经验完全失败，引入经验后不降精度、不调现成矩阵库反超官方库（1.05×）；哪怕从 0 条经验起步也能连续 6 题通关并自动攒出 14 条真经验。", C_AMBER, C_AMBER_BG),
        ("不是只赢慢基准：6/6 胜现代编译器", "同卡对比 PyTorch 现代编译器：池化快 1.67×、层归一化快 1.54×、大张量求和/均值快 1.14×–1.17×，6 类代表任务全胜。", C_CYAN, C_CYAN_BG),
    ]
    for i, (hd, bd, col, bg) in enumerate(cards2):
        cx = 36 + i * 300
        s.add_textbox(
            cx, 418, 288, 90,
            [{"text": hd, "size": 10.2, "bold": True, "color": col, "spc_aft": 3}, {"text": bd, "size": 8.9, "color": C_NAVY, "line_pct": 118}],
            fill=bg, border=col, rounded=True, pad_lr_pt=10, pad_tb_pt=6,
        )
    s.notes = [
        "60 秒把经验机制的显著性打满：先看左图“有没有经验差多少”（从失败救活到 93–96% 天花板、高难题从 0 成功到胜官方库、空库也能 6 题自举），再看右图“同卡 6/6 全胜 PyTorch 现代编译器”。",
    ]
    slides.append(s)

    # ==========================================================================
    # SLIDE 3 / 4: Controlled Ablation & Core Insight (Fig 3)
    # ==========================================================================
    s = SlideBuilder()
    s.add_header(
        "03 · 受控消融与核心发现",
        "经验机制证实有效，但“少而精”远胜“频繁硬塞”",
        "在完全相同的干净经验库和严格验收标准下，横向对比 3 种经验使用方式（6 类算子 × 3 组 = 18 次完整实验）",
        3,
        accent=C_CYAN,
    )
    s.add_image(ASSET_DIR / "human_fig3_ablation.png", 36, 86, 888, 322, name="HumanFig3")

    s.add_textbox(
        36, 416, 434, 90,
        [
            {"text": "发现 ①：精选干净经验显著提高通关率与稳定性", "size": 10.6, "bold": True, "color": C_CYAN, "spc_aft": 4},
            {"text": "• 轻量精选经验组 6/6 全部写出合格纯算子（5/6 过全部严测），显著领先无经验组（4/6 · 3/6），且首次成功成本最低。\n• 动态提示组也在层归一化上跑出最快单核（超编译器 1.54×），说明经验本身能同时拔高下限与上限。", "size": 9.2, "color": C_NAVY, "line_pct": 122},
        ],
        fill=C_CYAN_BG, border=C_CYAN, rounded=True, pad_lr_pt=11, pad_tb_pt=7,
    )
    s.add_textbox(
        490, 416, 434, 90,
        [
            {"text": "发现 ②：找到机制边界——塞得太多反而“帮倒忙”", "size": 10.6, "bold": True, "color": C_RED, "spc_aft": 4},
            {"text": "• 频繁动态组在高难题上连续追加 5 次、塞进 9 条经验，引发信息过载反致失败；而轻量组只看 2 条核心经验就顺利通关。\n• 明确改进方向：验真门槛绝不能松，但给模型的经验要设上限（最多 2 次提示、最多 4 条经验），少而精最有效。", "size": 9.2, "color": C_NAVY, "line_pct": 122},
        ],
        fill=C_RED_BG, border=C_RED, rounded=True, pad_lr_pt=11, pad_tb_pt=7,
    )
    s.notes = [
        "45 秒讲透消融实验最值钱的结论：不要把消融讲成“自我否定”，而是讲成“证实了经验有用（6/6 vs 4/6），同时精准找到了最佳用法——宁少勿多、设上限防过载”。",
    ]
    slides.append(s)

    # ==========================================================================
    # SLIDE 4 / 4: Extension & Reflection — Cross-GPU Law + Direct 2x2 Reflection
    # ==========================================================================
    s = SlideBuilder()
    s.add_header(
        "04 · 延伸验证与未来方向",
        "边界拓展：跨四代显卡迁移规律 × 轻重框架效率反思",
        "在验证经验机制有效之后，进一步测试“换显卡还能不能用”以及“框架能不能做得更轻、更省钱”",
        4,
        accent=C_NAVY,
    )
    s.add_image(ASSET_DIR / "human_fig4_cross_gpu_and_direct.png", 36, 86, 888, 306, name="HumanFig4")

    s.add_textbox(
        36, 400, 434, 106,
        [
            {"text": "延伸 ① · 跨四代显卡测试（V100S / T4 / A30 / L4）", "size": 10.6, "bold": True, "color": C_PURPLE, "spc_aft": 4},
            {"text": "• 访存类算子天然通用：主力卡优化好的算子直接搬到另外三代卡上全部提速（达 77%–94% 带宽上限）。\n• 计算融合类受架构制约：哪怕搬到显存带宽更高的老卡（V100S）也会变慢，证明根因在于内部数据流水线与缓存结构变了，而非带宽不够。\n• 经验参数化可闭环救活：把新卡（L4）参数填进经验模板重新生成，把退化算子（0.98×）成功救回超越官方库（1.004×）。", "size": 8.9, "color": C_NAVY, "line_pct": 120},
        ],
        fill=C_PURPLE_BG, border=C_PURPLE, rounded=True, pad_lr_pt=11, pad_tb_pt=7,
    )
    s.add_textbox(
        490, 400, 434, 106,
        [
            {"text": "延伸 ② · 轻量 vs 重型框架 2×2 效率反思", "size": 10.6, "bold": True, "color": C_TEAL, "spc_aft": 4},
            {"text": "• 成本落差显著：早期对照显示，常规算子用“轻量 3 轮直接生成”仅需约 13.4 万 Token 就跑出近极限速度，比多轮复杂探索省 10–30 倍；但缺严格验真时边界泛化不足。\n• 未来最佳融合路线：随着模型越来越强，把“严格验真关卡 + 2–4 条精选经验”装进轻量短循环——常规算子低成本秒过，碰到高难融合或跨卡适配再按需启动多轮自进化。", "size": 8.9, "color": C_NAVY, "line_pct": 120},
        ],
        fill=C_TEAL_BG, border=C_TEAL, rounded=True, pad_lr_pt=11, pad_tb_pt=7,
    )
    s.notes = [
        "45 秒轻盈收口：不喧宾夺主，放在经验机制结论之后作为两点高质量延伸——① 跨四代显卡证明了经验什么时候能直接搬、什么时候必须按新卡参数重调；② 轻量 vs 重型 2×2 反思指出下一步可以把验真和精选经验搬到更轻量的框架里降本增效。",
    ]
    slides.append(s)

    assert len(slides) == TOTAL_PAGES
    return slides


def write_pptx(slides: list[SlideBuilder]) -> None:
    if not BASE_CONTAINER_PPTX.exists():
        raise FileNotFoundError(f"Base PPTX container not found: {BASE_CONTAINER_PPTX}")
    ref_zip = zipfile.ZipFile(BASE_CONTAINER_PPTX, "r")

    static_parts = [
        "ppt/theme/theme1.xml",
        "ppt/slideMasters/slideMaster1.xml",
        "ppt/slideMasters/_rels/slideMaster1.xml.rels",
        "ppt/slideMasters/theme/theme2.xml",
        *[f"ppt/slideLayouts/slideLayout{k}.xml" for k in range(1, 7)],
        *[f"ppt/slideLayouts/_rels/slideLayout{k}.xml.rels" for k in range(1, 7)],
        "ppt/notesMasters/notesMaster1.xml",
        "ppt/notesMasters/_rels/notesMaster1.xml.rels",
        "ppt/notesMasters/theme/theme3.xml",
        "ppt/presProps.xml",
        "ppt/tableStyles.xml",
    ]

    with zipfile.ZipFile(PPTX_PATH, "w", zipfile.ZIP_DEFLATED) as zout:
        for part in static_parts:
            zout.writestr(part, ref_zip.read(part))

        zout.writestr(
            "docProps/core.xml",
            '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
            '<cp:coreProperties xmlns:cp="http://schemas.openxmlformats.org/package/2006/metadata/core-properties" '
            'xmlns:dc="http://purl.org/dc/elements/1.1/" '
            'xmlns:dcterms="http://purl.org/dc/terms/" '
            'xmlns:dcmitype="http://purl.org/dc/dcmitype/" '
            'xmlns:xsi="http://www.w3.org/2001/XMLSchema-instance">'
            '<dc:title>GPU Kernel 经验机制与延伸验证（4页极简人话版）</dc:title>'
            '<dc:creator>Research Team</dc:creator>'
            '<cp:revision>1</cp:revision>'
            '</cp:coreProperties>',
        )
        zout.writestr(
            "docProps/app.xml",
            '<?xml version="1.0" encoding="UTF-8" standalone="yes"?>'
            '<Properties xmlns="http://schemas.openxmlformats.org/officeDocument/2006/extended-properties" '
            'xmlns:vt="http://schemas.openxmlformats.org/officeDocument/2006/docPropsVTypes">'
            '<PresentationFormat>On-screen Show (16:9)</PresentationFormat>'
            f'<Slides>{len(slides)}</Slides>'
            f'<Notes>{len(slides)}</Notes>'
            '<HiddenSlides>0</HiddenSlides>'
            '<SharedDoc>false</SharedDoc>'
            '<Application>Microsoft Office PowerPoint</Application>'
            '<DocSecurity>0</DocSecurity>'
            '</Properties>',
        )
        zout.writestr(
            "_rels/.rels",
            '<?xml version="1.0" encoding="utf-8"?>'
            '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
            '<Relationship Type="http://schemas.openxmlformats.org/package/2006/relationships/metadata/core-properties" Target="/docProps/core.xml" Id="rId1"/>'
            '<Relationship Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/extended-properties" Target="/docProps/app.xml" Id="rId2"/>'
            '<Relationship Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/officeDocument" Target="/ppt/presentation.xml" Id="rId3"/>'
            '</Relationships>',
        )

        media_idx = 0
        pres_sld_ids = []
        pres_rels = [
            '<Relationship Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/theme" Target="/ppt/theme/theme1.xml" Id="rTheme1"/>',
            '<Relationship Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/slideMaster" Target="/ppt/slideMasters/slideMaster1.xml" Id="rMaster1"/>',
            '<Relationship Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/notesMaster" Target="/ppt/notesMasters/notesMaster1.xml" Id="rNotesMaster1"/>',
            '<Relationship Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/presProps" Target="/ppt/presProps.xml" Id="rPresProps"/>',
            '<Relationship Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/tableStyles" Target="/ppt/tableStyles.xml" Id="rTableStyles"/>',
        ]
        ct_overrides = [
            '<Override PartName="/docProps/core.xml" ContentType="application/vnd.openxmlformats-package.core-properties+xml"/>',
            '<Override PartName="/docProps/app.xml" ContentType="application/vnd.openxmlformats-officedocument.extended-properties+xml"/>',
            '<Override PartName="/ppt/presentation.xml" ContentType="application/vnd.openxmlformats-officedocument.presentationml.presentation.main+xml"/>',
            '<Override PartName="/ppt/theme/theme1.xml" ContentType="application/vnd.openxmlformats-officedocument.theme+xml"/>',
            '<Override PartName="/ppt/slideMasters/slideMaster1.xml" ContentType="application/vnd.openxmlformats-officedocument.presentationml.slideMaster+xml"/>',
            '<Override PartName="/ppt/slideMasters/theme/theme2.xml" ContentType="application/vnd.openxmlformats-officedocument.theme+xml"/>',
            *[
                f'<Override PartName="/ppt/slideLayouts/slideLayout{k}.xml" ContentType="application/vnd.openxmlformats-officedocument.presentationml.slideLayout+xml"/>'
                for k in range(1, 7)
            ],
            '<Override PartName="/ppt/notesMasters/notesMaster1.xml" ContentType="application/vnd.openxmlformats-officedocument.presentationml.notesMaster+xml"/>',
            '<Override PartName="/ppt/notesMasters/theme/theme3.xml" ContentType="application/vnd.openxmlformats-officedocument.theme+xml"/>',
            '<Override PartName="/ppt/presProps.xml" ContentType="application/vnd.openxmlformats-officedocument.presentationml.presProps+xml"/>',
            '<Override PartName="/ppt/tableStyles.xml" ContentType="application/vnd.openxmlformats-officedocument.presentationml.tableStyles+xml"/>',
        ]

        for idx, sb in enumerate(slides, start=1):
            zout.writestr(f"ppt/slides/slide{idx}.xml", sb.to_slide_xml().encode("utf-8"))
            zout.writestr(f"ppt/notesSlides/notesSlide{idx}.xml", sb.to_notes_xml().encode("utf-8"))
            s_rels = [
                '<Relationship Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/slideLayout" Target="/ppt/slideLayouts/slideLayout6.xml" Id="rLayout"/>',
                f'<Relationship Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/notesSlide" Target="/ppt/notesSlides/notesSlide{idx}.xml" Id="rNotes"/>',
            ]
            for img_rid, img_path in sb.images:
                media_idx += 1
                media_name = f"image{media_idx}.png"
                zout.write(img_path, f"ppt/media/{media_name}")
                s_rels.append(
                    f'<Relationship Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/image" Target="/ppt/media/{media_name}" Id="{img_rid}"/>'
                )
            zout.writestr(
                f"ppt/slides/_rels/slide{idx}.xml.rels",
                '<?xml version="1.0" encoding="utf-8"?>'
                '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
                + "".join(s_rels)
                + "</Relationships>",
            )
            zout.writestr(
                f"ppt/notesSlides/_rels/notesSlide{idx}.xml.rels",
                '<?xml version="1.0" encoding="utf-8"?>'
                '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
                f'<Relationship Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/slide" Target="/ppt/slides/slide{idx}.xml" Id="rSld"/>'
                '<Relationship Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/notesMaster" Target="/ppt/notesMasters/notesMaster1.xml" Id="rNM"/>'
                "</Relationships>",
            )
            pres_sld_ids.append(f'<p:sldId id="{255 + idx}" r:id="rSld{idx}"/>')
            pres_rels.append(
                f'<Relationship Type="http://schemas.openxmlformats.org/officeDocument/2006/relationships/slide" Target="/ppt/slides/slide{idx}.xml" Id="rSld{idx}"/>'
            )
            ct_overrides.append(
                f'<Override PartName="/ppt/slides/slide{idx}.xml" ContentType="application/vnd.openxmlformats-officedocument.presentationml.slide+xml"/>'
            )
            ct_overrides.append(
                f'<Override PartName="/ppt/notesSlides/notesSlide{idx}.xml" ContentType="application/vnd.openxmlformats-officedocument.presentationml.notesSlide+xml"/>'
            )

        zout.writestr(
            "ppt/presentation.xml",
            '<?xml version="1.0" encoding="utf-8"?>'
            '<p:presentation xmlns:r="http://schemas.openxmlformats.org/officeDocument/2006/relationships" '
            'xmlns:p="http://schemas.openxmlformats.org/presentationml/2006/main">'
            '<p:sldMasterIdLst><p:sldMasterId id="2147483648" r:id="rMaster1"/></p:sldMasterIdLst>'
            '<p:notesMasterIdLst><p:notesMasterId r:id="rNotesMaster1"/></p:notesMasterIdLst>'
            f'<p:sldIdLst>{"".join(pres_sld_ids)}</p:sldIdLst>'
            f'<p:sldSz cx="{SLIDE_W}" cy="{SLIDE_H}"/>'
            '<p:notesSz cx="6858000" cy="9144000"/>'
            "</p:presentation>",
        )
        zout.writestr(
            "ppt/_rels/presentation.xml.rels",
            '<?xml version="1.0" encoding="utf-8"?>'
            '<Relationships xmlns="http://schemas.openxmlformats.org/package/2006/relationships">'
            + "".join(pres_rels)
            + "</Relationships>",
        )
        zout.writestr(
            "[Content_Types].xml",
            '<?xml version="1.0" encoding="utf-8"?>'
            '<Types xmlns="http://schemas.openxmlformats.org/package/2006/content-types">'
            '<Default Extension="rels" ContentType="application/vnd.openxmlformats-package.relationships+xml"/>'
            '<Default Extension="xml" ContentType="application/xml"/>'
            '<Default Extension="png" ContentType="image/png"/>'
            + "".join(ct_overrides)
            + "</Types>",
        )

    ref_zip.close()
    with zipfile.ZipFile(PPTX_PATH, "r") as zv:
        xml_count = 0
        for name in zv.namelist():
            if name.endswith(".xml") or name.endswith(".rels"):
                ET.fromstring(zv.read(name))
                xml_count += 1
        print(f"PPTX verified: {PPTX_PATH} ({len(slides)} slides, {xml_count} XML/rels parts parsed cleanly)")


if __name__ == "__main__":
    slides = build_slides()
    write_pptx(slides)
