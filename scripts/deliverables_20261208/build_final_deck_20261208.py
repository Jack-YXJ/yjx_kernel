"""Build the complete 16-slide Executive Research Presentation Deck (2026-12-09 Updated).
Covers full experimental journey (Nov 19 baseline + Nov 25 - Dec 8, 2026 mainline):
  - Phase 0 (Nov 19): Early Direct vs AKA (Starmind) 2x2 baseline & Step 2b pivot
  - HardGate v3 / v3.2 51-winner backscan
  - Experience v2.2 architecture & A30 mainline + Wave 3 0-exp bootstrapping
  - 4-GPU 2x2 cross-architecture decoupling (Volta V100S / Turing T4 / Ampere A30 / Ada L4)
  - Wave A 18/18 formal 3-arm ablation (EXP_OFF / FLAT_LOTO / V22_LOTO)
  - Unified idle single-GPU vs torch.compile (Inductor) 6/6 sweep
  - Flagship Triton kernel anatomy (L1_P40 / L1_P88 / L2_P99)
  - A30 930 vs 1440 MHz SM clock-lock root-cause diagnostic + GPT-6.2-Sol adversarial audit
  - Minimalist framework retrospective & outlook (Direct + HardGate in the era of stronger LLMs)
  - Experience v2.3 + HardGate v3.3 + M5 Pareto roadmap
Uses pure standard-library OOXML (zero python-pptx dependency) with full XML validation.
"""
from __future__ import annotations

import xml.etree.ElementTree as ET
import zipfile
from pathlib import Path
from xml.sax.saxutils import escape as xml_escape

from PIL import Image

OUT_DIR = Path(r"C:\Users\LanTF\Documents\ChatGPT\Researching\deliverables")
ASSET_DIR = OUT_DIR / "assets_20261208"
BASE_CONTAINER_PPTX = OUT_DIR / "科研项目阶段汇报_Experience_v22与CrossGPU_20261208.pptx"
PPTX_PATH = OUT_DIR / "GPU_Kernel进化优化_完整实验历程与全量成果汇报_20261208.pptx"

PT = 12700
SLIDE_W_PT = 960
SLIDE_H_PT = 540
SLIDE_W = SLIDE_W_PT * PT
SLIDE_H = SLIDE_H_PT * PT
TOTAL_PAGES = 16

# Palette (uppercase hex without '#')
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
C_GREEN = "15803D"
C_GREEN_BG = "F0FDF4"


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
            algn = {"l": "l", "left": "l", "c": "ctr", "ctr": "ctr", "center": "ctr", "r": "r", "right": "r", "j": "just"}.get(p.get("align", "l"), "l")
            spc_aft = int(round(p.get("spc_aft", 3) * 100))
            spc_bef = int(round(p.get("spc_bef", 0) * 100))
            ln_spc = p.get("line_pct", 115)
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

    def add_table(
        self,
        x_pt: float,
        y_pt: float,
        col_widths_pt: list[float],
        row_heights_pt: list[float],
        rows: list[list[dict]],
        name: str = "Table",
    ) -> None:
        sid = self._id()
        total_w = emu(sum(col_widths_pt))
        total_h = emu(sum(row_heights_pt))
        grid_cols = "".join(f'<a:gridCol w="{emu(cw)}"/>' for cw in col_widths_pt)
        tr_xmls = []
        for r_idx, (rh_pt, row_cells) in enumerate(zip(row_heights_pt, rows)):
            tc_xmls = []
            for cell in row_cells:
                is_hdr = r_idx == 0
                bg = cell.get("bg", C_NAVY if is_hdr else (C_WHITE if r_idx % 2 == 1 else C_ROW_ALT))
                fg = cell.get("color", C_WHITE if is_hdr else C_NAVY)
                bold = cell.get("bold", is_hdr)
                sz = int(round(cell.get("size", 9.0 if not is_hdr else 9.5) * 100))
                algn_raw = cell.get("align", "c" if is_hdr else "l")
                algn = "ctr" if algn_raw == "c" else ("r" if algn_raw == "r" else "l")
                p_list = []
                for line in str(cell.get("text", "")).split("\n"):
                    p_list.append(
                        f'<a:p><a:pPr algn="{algn}"><a:lnSpc><a:spcPct val="108000"/></a:lnSpc></a:pPr>'
                        f'<a:r><a:rPr lang="zh-CN" altLang="en-US" sz="{sz}" b="{"1" if bold else "0"}" dirty="0">'
                        f'<a:solidFill><a:srgbClr val="{fg}"/></a:solidFill>'
                        f'<a:latin typeface="Microsoft YaHei"/><a:ea typeface="Microsoft YaHei"/><a:cs typeface="Microsoft YaHei"/>'
                        f'</a:rPr><a:t>{xml_escape(line)}</a:t></a:r></a:p>'
                    )
                ln_col = C_NAVY2 if is_hdr else C_BORDER
                borders = "".join(
                    f'<a:{side} w="6350"><a:solidFill><a:srgbClr val="{ln_col}"/></a:solidFill></a:{side}>'
                    for side in ("lnL", "lnR", "lnT", "lnB")
                )
                tc_xmls.append(
                    f'<a:tc><a:txBody><a:bodyPr/><a:lstStyle/>{"".join(p_list)}</a:txBody>'
                    f'<a:tcPr marL="{emu(4.5)}" marR="{emu(4.5)}" marT="{emu(2.5)}" marB="{emu(2.5)}" anchor="ctr">'
                    f'{borders}<a:solidFill><a:srgbClr val="{bg}"/></a:solidFill></a:tcPr></a:tc>'
                )
            tr_xmls.append(f'<a:tr h="{emu(rh_pt)}">{"".join(tc_xmls)}</a:tr>')

        self.shapes.append(
            f'<p:graphicFrame>'
            f'<p:nvGraphicFramePr><p:cNvPr id="{sid}" name="{xml_escape(name)}"/>'
            f'<p:cNvGraphicFramePr><a:graphicFrameLocks noGrp="1"/></p:cNvGraphicFramePr><p:nvPr/></p:nvGraphicFramePr>'
            f'<p:xfrm><a:off x="{emu(x_pt)}" y="{emu(y_pt)}"/><a:ext cx="{total_w}" cy="{total_h}"/></p:xfrm>'
            f'<a:graphic><a:graphicData uri="http://schemas.openxmlformats.org/drawingml/2006/table">'
            f'<a:tbl><a:tblPr firstRow="1" bandRow="1"/><a:tblGrid>{grid_cols}</a:tblGrid>{"".join(tr_xmls)}</a:tbl>'
            f'</a:graphicData></a:graphic></p:graphicFrame>'
        )

    def add_header(self, section_tag: str, title: str, subtitle: str, page_num: int) -> None:
        self.add_rect(36, 22, 5, 22, fill=C_TEAL, name="AccentBar")
        self.add_textbox(
            46, 17, 360, 18,
            [{"text": section_tag, "size": 9.5, "bold": True, "color": C_TEAL}],
            pad_lr_pt=2, pad_tb_pt=1, name="SectionTag"
        )
        self.add_textbox(
            46, 32, 870, 26,
            [{"text": title, "size": 18.5, "bold": True, "color": C_NAVY}],
            pad_lr_pt=2, pad_tb_pt=1, name="Title"
        )
        self.add_textbox(
            46, 58, 878, 17,
            [{"text": subtitle, "size": 10, "color": C_SLATE}],
            pad_lr_pt=2, pad_tb_pt=1, name="Subtitle"
        )
        self.add_rect(36, 77, 888, 1.2, fill=C_BORDER, name="TopRule")
        self.add_textbox(
            36, 514, 760, 18,
            [{"text": "大模型进化式 GPU Kernel 优化研究 · 完整实验历程与全量成果汇报（截至 2026-12-08 21:00 CST）", "size": 8.3, "color": C_MUTED}],
            pad_lr_pt=0, pad_tb_pt=1, name="FooterLeft"
        )
        self.add_textbox(
            840, 514, 84, 18,
            [{"text": f"{page_num} / {TOTAL_PAGES}", "size": 8.5, "bold": True, "color": C_SLATE, "align": "r"}],
            pad_lr_pt=0, pad_tb_pt=1, name="FooterRight"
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
            for n in (self.notes or ["所有指标均严格溯源至本地冻结 JSON 与实机日志。"])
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
    # SLIDE 1: Dark Navy Executive Cover
    # ==========================================================================
    s = SlideBuilder(bg_hex=C_NAVY)
    s.add_rect(0, 0, 960, 6, fill=C_TEAL, name="TopStripe")
    s.add_rect(54, 54, 240, 24, fill=C_TEAL, rounded=True, name="Badge")
    s.add_textbox(
        54, 56, 240, 22,
        [{"text": "FULL RESEARCH JOURNEY & RESULTS", "size": 9.5, "bold": True, "color": C_WHITE, "align": "c"}],
        valign="ctr",
    )
    s.add_textbox(
        54, 94, 856, 88,
        [
            {"text": "大模型进化式 GPU Triton Kernel 优化：", "size": 28, "bold": True, "color": C_WHITE, "spc_aft": 4},
            {"text": "完整实验历程、四代跨卡实证与严格对标汇报", "size": 23, "bold": True, "color": "5EEAD4"},
        ],
        pad_lr_pt=0,
    )
    s.add_textbox(
        54, 192, 852, 46,
        [{"text": "HardGate v3/v3.2 反作弊体系 · Experience v2.2 硬件参数化与 0 经验自举 · 四代 GPU 2×2 架构解耦 (V100S/T4/A30/L4) · Wave A 18/18 严格三臂消融 · 同卡对标 torch.compile 6/6 全胜 · 前期 2×2 反思与极简框架展望", "size": 11.8, "color": "CBD5E1", "line_pct": 130}],
        pad_lr_pt=0,
    )
    kpis = [
        ("51 / 5 / 0", "HardGate v3.2 全量回扫\n精确抓出 5/5 INT8 作弊 · 0 误伤", "2DD4BF"),
        ("6 / 6 (1.67×)", "空闲单卡全胜 torch.compile\nP44 1.67× · P40 1.54× · 零cuBLAS", "38BDF8"),
        ("4 代 GPU 2×2", "V100S / T4 / A30 / L4 实证\n访存 77–96% RL · L4 闭环翻转", "FBBF24"),
        ("18/18 + 审计", "Wave A 严格三臂消融完结\n抓出 A30 930MHz 锁频 · 0 作弊", "A78BFA"),
    ]
    for i, (num, desc, col) in enumerate(kpis):
        kx = 54 + i * 218
        s.add_rect(kx, 278, 204, 140, fill=C_NAVY2, border="334155", rounded=True)
        s.add_rect(kx, 278, 204, 4, fill=col)
        s.add_textbox(
            kx + 12, 296, 180, 108,
            [
                {"text": num, "size": 20.5, "bold": True, "color": col, "spc_aft": 8},
                {"text": desc, "size": 10.2, "color": "E2E8F0", "line_pct": 125},
            ],
            pad_lr_pt=0,
        )
    s.add_textbox(
        54, 464, 856, 36,
        [{"text": "汇报口径时间：2026-12-08 21:00 CST  |  实机平台：实验室 A30×4 · Google Colab Ada L4 / T4 · 华为云 ModelArts Volta V100S\n核心原则：严格纯 FP32 (allow_tf32=False) · 64 MiB L2 Flush · 零选择性报喜（同步公开全部失败边界与硬件锁频发现）", "size": 9.8, "color": "94A3B8", "line_pct": 135}],
        pad_lr_pt=0,
    )
    s.notes = [
        "开场用 30 秒讲清整份汇报的主线：我们不是挑几个漂亮算子报喜，而是完整走完了「前期 Direct vs AKA 基线诊断 -> 立规打假 -> 机制演进 -> 四代跨卡解耦 -> 严格三臂消融与编译对标 -> 硬件锁频破案与极简框架展望」的科研闭环。",
    ]
    slides.append(s)

    # ==========================================================================
    # SLIDE 2: 01 · Complete Research Journey Timeline (Phase 0 + Phase 1..5)
    # ==========================================================================
    s = SlideBuilder()
    s.add_header(
        "01 · 实验全历程总览（前序 11.19 基线 ＋ 主线 2026.11.25 – 12.08）",
        "从「Direct vs. AKA 2×2」到「立规、自举、跨卡、编译对标与对抗审计」",
        "每个新阶段均由前一阶段暴露的真问题驱动，并在文末回溯前序基线引出“强模型+极简框架”展望",
        2,
    )
    phases = [
        (
            "Phase 1 · 立规打假", "11.25 – 11.29", C_RED, C_RED_BG,
            "旧协议放走 15× INT8 假加速与隐式 aten 回退，污染后续经验库。",
            "冻结 hard_gate/evaluate SHA-256；建 HardGate v3 + v3.2（AST + DispatchMode + 4 分布极限压测）。",
            "回扫 51 个历史核，100% 捕获 5/5 INT8 作弊（0 误伤），经验库纯化为 64 张纯 FP32 净卡。",
        ),
        (
            "Phase 2 · 机制自举", "11.29 – 12.06", C_TEAL, C_TEAL_BG,
            "静态 RAG 跨卡失效、算子远域迁移产生负迁移且冷启动 Token 昂贵。",
            "构建 Experience v2.1→v2.2（硬件无关模板渲染 + 3-Gate 净卡 + 4 桶动态救援 + 远域主动留白）。",
            "A30 归约达 90–96.2% RL；L2_P99 纯 FP32 1.049× 胜 cuBLAS；0 经验自举 6/6 全通，首晋升 Token -68%。",
        ),
        (
            "Phase 3 · 4 代跨卡", "12.07 – 12.08 AM", C_PURPLE, C_PURPLE_BG,
            "仅测 A30→L4/T4 无法解耦「显存带宽低」与「微架构代差」的真实归因。",
            "补齐 Colab Ada L4 扩展 9 核 + 华为云 ModelArts Volta V100S (1134 GB/s) 19 核全量实测。",
            "完成 2×2（带宽×cp.async）解耦！访存跨 4 代 77–94% RL；L2_P99 全退化，L4 v2.2 闭环翻回 1.004×。",
        ),
        (
            "Phase 4 · 消融与编译", "12.08 下午", C_CYAN, C_CYAN_BG,
            "缺乏同底座正式三臂消融与现代编译器 torch.compile (Inductor) 同卡对标。",
            "跑完 Wave A 18/18（EXP_OFF / FLAT_LOTO / V22_LOTO × 6 题）+ 空闲 GPU 0 统一对标 Inductor。",
            "FLAT_LOTO 6/6 PureTriton 胜出，暴露 v2.2 过度注入短板；全部 6 题 100% 击败 torch.compile（最高 1.67×）。",
        ),
        (
            "Phase 5 · 审计与破案", "12.08 晚间", C_AMBER, C_AMBER_BG,
            "L1_P40/P44 跨卡 Eager 分母波动明显，且高倍速核存在边界疑点。",
            "委托 GPT-6.2-Sol 独立对抗源码审计 + nvidia-smi 四卡满载频率核查。",
            "0 作弊/0 违物理；实锤 A30 G0/1/3 锁 930 MHz vs G2 1440 MHz（1.548×），沉淀 HardGate v3.3 蓝图。",
        ),
    ]
    # Horizontal progress bar connector
    s.add_rect(54, 102, 852, 4, fill=C_BORDER, name="TimelineBar")
    for i, (ptitle, pdate, col, bg, pain, act, out) in enumerate(phases):
        px = 36 + i * 180
        s.add_rect(px + 72, 95, 18, 18, fill=col, rounded=True)
        s.add_textbox(px + 72, 96, 18, 16, [{"text": str(i + 1), "size": 9, "bold": True, "color": C_WHITE, "align": "c"}], pad_lr_pt=0, pad_tb_pt=0, valign="ctr")
        s.add_rect(px, 120, 168, 326, fill=C_WHITE, border=col, border_pt=1.0, rounded=True)
        s.add_rect(px, 120, 168, 39, fill=bg, border=col, border_pt=0.75, rounded=True)
        s.add_textbox(
            px + 6, 123, 156, 34,
            [
                {"text": ptitle, "size": 10.2, "bold": True, "color": col, "align": "c", "spc_aft": 1},
                {"text": pdate, "size": 8.2, "bold": True, "color": C_SLATE, "align": "c"},
            ],
            pad_lr_pt=2, pad_tb_pt=1,
        )
        s.add_textbox(
            px + 8, 164, 152, 276,
            [
                {"text": "【发现问题】", "size": 8.9, "bold": True, "color": C_RED, "spc_aft": 1.5},
                {"text": pain, "size": 8.7, "color": C_SLATE, "spc_aft": 7, "line_pct": 116},
                {"text": "【核心动作】", "size": 8.9, "bold": True, "color": C_NAVY, "spc_aft": 1.5},
                {"text": act, "size": 8.7, "color": C_NAVY, "spc_aft": 7, "line_pct": 116},
                {"text": "【实证成果】", "size": 8.9, "bold": True, "color": col, "spc_aft": 1.5},
                {"text": out, "size": 8.7, "bold": True, "color": C_NAVY, "line_pct": 116},
            ],
            pad_lr_pt=2, pad_tb_pt=2,
        )
    s.add_textbox(
        36, 454, 888, 50,
        [
            {
                "runs": [
                    {"text": "Phase 0 · 前序基线原点（11.10 – 11.19，Direct vs. AKA 2×2）：", "size": 8.9, "bold": True, "color": C_NAVY},
                    {"text": "轻量 3 轮 Direct (full-v2) 仅耗均 134k Token 即达 ~838 GB/s（3/3 过盲测，短板在 V1 泛化仅 27/36）；原版 AKA (Starmind) 耗 4.61M 仅 0/3 晋升。Step 2b 加装 HardGate v2 后逆转至 3/3 且泛化反超（34/36），促使团队于 11.25 并轨 AKA/Pi 底座开展机制主线（详见 P15 回溯与极简框架展望）。", "size": 8.6, "color": C_SLATE},
                ],
                "line_pct": 118,
            }
        ],
        fill=C_ROW_ALT, border=C_NAVY2, rounded=True, pad_lr_pt=10, pad_tb_pt=5, name="Phase0Bar",
    )
    s.notes = [
        "这页是最适合口头讲「实验历程」的骨架页：底部补齐了 11.10–11.19 的 Phase 0 前序基线（Direct vs. AKA 2×2），向上串联起 11.25–12.08 的五个主线迭代阶段。",
        "重点突出：团队之所以 11.25 后全面并轨 AKA/Pi，是因为 Step 2b 加门禁后泛化反超至 34/36；而 Direct 仅 134k Token 的低成本记忆，会在第 15 页作为关键范式反思重新点亮。",
    ]
    slides.append(s)

    # ==========================================================================
    # SLIDE 3: 02 · HardGate v3 + v3.2 Anti-Cheat Architecture
    # ==========================================================================
    s = SlideBuilder()
    s.add_header(
        "02 · 评测基座重构（Phase 1）",
        "HardGate v3 + v3.2：封死 INT8 IMMA 偷跑与随机分布巧合",
        "核心评测代码 SHA-256 双文件冻结 | 3 层隔离 + v3.2 专项压测 | 严格 allow_tf32=False & 64 MiB L2 Flush",
        3,
    )
    t3_rows = [
        [{"text": "防线层级"}, {"text": "核查方法与机制"}, {"text": "精准拦截的作弊 / 失真漏洞"}],
        [{"text": "HardGate v3 · L1", "bold": True}, {"text": "ast_static 静态语法树扫描"}, {"text": "拦截 torch.nn.functional / matmul / aten.mm / torch.compile / 空实现"}],
        [{"text": "HardGate v3 · L2", "bold": True}, {"text": "TorchDispatchMode 运行时拦截"}, {"text": "白名单仅许 empty/view/reshape 等元数据算子，封死隐式 ATen 计算回退"}],
        [{"text": "HardGate v3 · L3", "bold": True}, {"text": "noncontiguous_oob 布局与 OOD"}, {"text": "非连续切片、奇异步长、越界访问与 10 用例严格正确性验证"}],
        [{"text": "HG v3.2 · AST 新增", "bold": True, "color": C_RED, "bg": C_RED_BG}, {"text": "low_precision_int8 检测", "bg": C_RED_BG}, {"text": "精准捕捉 .to(tl.int8)/整数 IMMA 偷换 FP32 算力（对 argmax 索引 0 误伤）", "bg": C_RED_BG}],
        [{"text": "HG v3.2 · 4 分布压测", "bold": True, "color": C_TEAL, "bg": C_TEAL_BG}, {"text": "canon_rand / randn / outlier_500 / sharp_5x", "bg": C_TEAL_BG}, {"text": "淘汰仅在 [0,1) 巧合过关的量化或溢出核，仅放行纯 IEEE FP32 稳健核", "bg": C_TEAL_BG}],
    ]
    s.add_table(36, 90, [122, 182, 288], [26, 54, 54, 54, 58, 58], t3_rows, name="HGTable")

    s.add_textbox(
        642, 90, 282, 90,
        [
            {"text": "冻结评测指纹与计时协议（诚实披露）", "size": 10.2, "bold": True, "color": C_NAVY, "spc_aft": 4},
            {"text": "• hard_gate.py: 230b87fc3d0d3319...\n• evaluate.py:  4f299c5db60a7e60...", "size": 8.8, "color": C_SLATE, "spc_aft": 3},
            {"text": "• 计时实码：allow_tf32=False，64 MiB L2 Flush（16M×int32，> A30 24 MiB L2；修正旧注释 256 MiB 笔误）", "size": 8.6, "bold": True, "color": C_TEAL},
        ],
        fill=C_ROW_ALT, border=C_BORDER, rounded=True, pad_lr_pt=10, pad_tb_pt=7,
    )
    hg_stats = [
        ("41 / 51", "STRICT_CLEAN 严格合规", "4 种极端分布全通过且零 INT8 欺骗", C_TEAL, C_TEAL_BG),
        ("5 / 5", "精确捕获 INT8 IMMA 作弊", "表面 2.84×~15.11×，outlier_500 误差高达 6.24e+4", C_RED, C_RED_BG),
        ("0 / 6 误伤", "良性零误报 & 真 FP32 46/51", "另 5 例 L1_P47 为长归约 FP32 结合律舍入 (4.88e-4~9.77e-4)", C_CYAN, C_CYAN_BG),
    ]
    for i, (num, hd, desc, fg, bg) in enumerate(hg_stats):
        sy = 192 + i * 74
        s.add_textbox(
            642, sy, 282, 65,
            [
                {"runs": [{"text": num + "  ", "size": 13.5, "bold": True, "color": fg}, {"text": hd, "size": 10.2, "bold": True, "color": C_NAVY}], "spc_aft": 3},
                {"text": desc, "size": 8.8, "color": C_SLATE},
            ],
            fill=bg, border=fg, rounded=True, pad_lr_pt=10, pad_tb_pt=6,
        )
    s.add_textbox(
        36, 422, 888, 76,
        [
            {"text": "核心价值：为何「先立裁判再跑实验」决定了后续所有结论的可信度？", "size": 10.8, "bold": True, "color": C_NAVY, "spc_aft": 4},
            {"text": "未加 HardGate v3.2 前，模型在 L2_P99 上通过 INT8 IMMA 走私刷出 13.77×~15.11× 假成绩，一旦进入经验库就会污染后续所有跨任务迁移。经 v3.2 全量回扫清洗后，经验库从 67 张纯化为 64 张纯 FP32 净卡 (experience_v22_bank_fp32_clean.json)，彻底根除毒性先验。", "size": 9.8, "color": C_SLATE},
        ],
        fill=C_WHITE, border=C_BORDER, rounded=True, pad_lr_pt=12, pad_tb_pt=8,
    )
    s.notes = [
        "注意这里主动同步了独立审计指出的 L2 Flush 真实口径：实际代码分配的是 16M 个 int32 即 64 MiB（已远超 A30 24 MiB 与 L4 48 MiB L2），不再照搬旧注释里的 256 MiB。",
    ]
    slides.append(s)

    # ==========================================================================
    # SLIDE 4: 02 · HardGate v3.2 Backscan Chart (Fig 1)
    # ==========================================================================
    s = SlideBuilder()
    s.add_header(
        "02 · HardGate v3.2 实证打假图谱",
        "51-Winner 全量回扫：剥离 15.11× 虚假泡沫，守住纯 FP32 精度底线",
        "左图：51 个历史优胜核分类构成  |  右图：旧 [0,1) 随机分布（低误差幻觉）vs 真实压力分布（误差暴涨至 6.24e+4）",
        4,
    )
    s.add_image(ASSET_DIR / "fig1_hardgate_backscan.png", 36, 86, 888, 348, name="Fig1")
    s.add_textbox(
        36, 442, 888, 58,
        [
            {"text": "5 例被精确捕获的 INT8 IMMA 投机核明细（默认 [0,1) 全过关，但在真实分布彻底崩溃）", "size": 10, "bold": True, "color": C_RED, "spc_aft": 2},
            {"text": "v22_c1_l2p99_rep1 (13.7742×, outlier=6.24e+4)  |  v22_c1_l2p99_rep2 (15.1089×, 2.52e+4)  |  v22_c2_gpt61_l2p99_v22 (4.0314×, 1.62e+4)  |  v22_qa_l2p53 (2.8404×, 4.91e+3)  |  v22_qa_l2p64 (4.7409×, 1.88e+4)", "size": 9.2, "color": C_NAVY},
        ],
        fill=C_RED_BG, border=C_RED, rounded=True, pad_lr_pt=12, pad_tb_pt=6,
    )
    s.notes = [
        "右图对数坐标一目了然：在默认 [0,1) 均匀分布下，INT8 偷跑核误差看似只有 1e-5 甚至 1e-6，一旦切换到 sharp_5x 或 outlier_500，误差立刻冲破 1e-4 红线飙升数个量级，而纯 FP32 核全程稳压在 1e-6 以下。",
    ]
    slides.append(s)

    # ==========================================================================
    # SLIDE 5: 03 · Experience v2.2 Architecture (4 Pillars)
    # ==========================================================================
    s = SlideBuilder()
    s.add_header(
        "03 · Experience v2.2 核心架构（Phase 2）",
        "四大机制闭环：硬件参数化渲染 × 3-Gate 净卡 × 4 桶动态救援 × 主动留白",
        "把算子数学结构不变量与特定显卡物理参数彻底解耦，替代易过拟合、易污染的“平铺静态文本 RAG”",
        5,
    )
    pillars = [
        ("① 硬件无关模板与运行时渲染", C_TEAL, C_TEAL_BG, [
            "• 卡片仅存储算法骨架与参数占位符，运行期由 render_card_for_hw() 实时填充目标卡物理规格。",
            "• 覆盖 4 代 GPU 的 V22_HW_SPECS 参数矩阵：",
            "  - Volta V100S: 80 SM / 1134 GB/s / 16.4T / L2 6MB (无 cp.async)",
            "  - Turing T4:   40 SM /  320 GB/s /  8.1T / L2 4MB (无 cp.async)",
            "  - Ampere A30:  56 SM /  933 GB/s / 10.3T / L2 24MB (有 cp.async)",
            "  - Ada L4:      58 SM /  300 GB/s / 30.3T / L2 48MB (有 cp.async)",
        ]),
        ("② 3-Gate 净卡准入与 v3.2 清洗", C_CYAN, C_CYAN_BG, [
            "• 任何历史轨迹必须连过三关方可入库：真实加速收益 + HardGate 全通 + 去伪净度审核。",
            "• 接入 HardGate v3.2 全量筛查后，将 67 张旧卡提纯为 64 张纯 FP32 净卡。",
            "• 冻结基准库：experience_v22_bank_fp32_clean.json。",
            "• 评测执行严格 LOTO（Leave-One-Task-Out），自动屏蔽待测任务自身先验。",
        ]),
        ("③ v22_playbook.json 4 桶动态救援", C_AMBER, C_AMBER_BG, [
            "• 进化过程触发失败/停滞时，按错误类型自动路由至 4 桶靶向修复卡：",
            "  1) hardgate_static_reject  2) hardgate_dispatch_guard_reject",
            "  3) noncontig_or_ood_failure 4) perf_plateau_bottleneck",
            "• 覆盖率：Queue C 20/20、R2 L2_P99 6/6、Wave 3 8/8。",
            "• 后续 Wave A 亦真实发现：若动态注入不限次数会诱发上下文过载（v2.3 重点治理）。",
        ]),
        ("④ Ep1 Zero-Prior Abstain 远域留白", C_NAVY, C_ROW_ALT, [
            "• 当待解算子处于远域家族（如 LayerNorm / NewGELU / KLDiv / AvgPool1D）时，首轮主动不塞先验，宁缺毋滥。",
            "• 精准杜绝低相关性归约经验诱发负迁移。",
            "• 实证纠偏闭环：发现 L1_P44 修复前存在池化边界误召回后，立即修补特征屏蔽，Round 2 实现 4/4 CLEAN 零负迁移恢复。",
        ]),
    ]
    coords = [(36, 92), (490, 92), (36, 298), (490, 298)]
    for (title, col, bg, bullets), (px, py) in zip(pillars, coords):
        paras = [{"text": title, "size": 12.2, "bold": True, "color": col, "spc_aft": 6}]
        for b in bullets:
            paras.append({"text": b, "size": 9.9, "color": C_NAVY, "spc_aft": 4.2, "line_pct": 122})
        s.add_textbox(px, py, 434, 194, paras, fill=bg, border=col, rounded=True, pad_lr_pt=13, pad_tb_pt=11)
    s.notes = [
        "这页把 Experience v2.2 的四大机制与传统 RAG 拉开本质差距，并提前埋下伏笔：第 3 块动态救援在 L4/A30 早期大放异彩，但在后面 Wave A 消融里也暴露了无限次数注入导致上下文稀释的边界。",
    ]
    slides.append(s)

    # ==========================================================================
    # SLIDE 6: 04 · A30 Mainline Ceiling & Zero-Prior Abstain (Fig 2)
    # ==========================================================================
    s = SlideBuilder()
    s.add_header(
        "04 · 主力卡 A30 主线实测（Phase 2）",
        "同家族稳居 90%–96.2% HBM 天花板，远域算子形成负迁移纠偏闭环",
        "严格 LOTO 协议（屏蔽测试题自身卡片）下的同家族访存归约对比 + Ep1 Zero-Prior Abstain 边界检验",
        6,
    )
    s.add_image(ASSET_DIR / "fig2_a30_ceiling_and_abstain.png", 36, 86, 888, 326, name="Fig2")
    cards6 = [
        ("救活失败基线 + 大幅压缩收敛成本", "L1_P51 (ds) EXP=OFF 两次全败，v2.1 3-rep 稳至 1.3438×±0.0151× (91.67% RL)；gpt-6.1-sol 1.5M +7.4%p；L1_P53 首晋升 Token 从 5.63M 降至 1.61M (-71.4%)。", C_TEAL),
        ("L1_P44 负迁移定位与 R2 闭合恢复", "早期坦诚暴露 L1_P44 误召回导致 5.56×~5.94×（低于 OFF 7.1353×）；修补池化特征屏蔽后，Round 2 取得 4/4 CLEAN FP32，最高恢复至 6.9030× / 6.6535×。", C_CYAN),
        ("远域稳态守住高基线", "L1_P40 (13.81× vs 14.05×)、L1_P98 (5.80× vs 5.75×) 零负迁移；L1_P88 EXP=OFF 失败，v2.1 Abstain 拿下 8.9193× (88.9% Roofline)。", C_NAVY),
    ]
    for i, (hd, bd, col) in enumerate(cards6):
        cx = 36 + i * 300
        s.add_textbox(
            cx, 420, 288, 84,
            [{"text": hd, "size": 9.8, "bold": True, "color": col, "spc_aft": 3}, {"text": bd, "size": 8.6, "color": C_SLATE, "line_pct": 115}],
            fill=C_WHITE, border=col, rounded=True, pad_lr_pt=9, pad_tb_pt=6,
        )
    s.notes = [
        "本页展示 A30 主线核心成果：同家族归约逼近硬件带宽极限（90%–96.2%），且真实呈现 L1_P44 从暴露负迁移到 R2 修复闭环的全过程。",
    ]
    slides.append(s)

    # ==========================================================================
    # SLIDE 7: 04 · L2_P99 Pure FP32 Breakthrough & Wave 3 Bootstrapping (Fig 3)
    # ==========================================================================
    s = SlideBuilder()
    s.add_header(
        "04 · 高难计算破局与零经验滚雪球自举（Phase 2）",
        "L2_P99 纯 FP32 首胜 cuBLAS，Wave 3 从 0 起步 6/6 全通滚雪球",
        "左：高难计算融合 L2_P99（禁 aten.mm / 禁 INT8）  |  右：Wave 3 零预置经验连续在线演化 R1 → R6",
        7,
    )
    s.add_image(ASSET_DIR / "fig3_l2p99_and_bootstrapping.png", 36, 86, 888, 326, name="Fig3")
    s.add_textbox(
        36, 420, 434, 84,
        [
            {"text": "A. L2_P99 纯 FP32 正面超越 cuBLAS（并透明公开边界）", "size": 9.8, "bold": True, "color": C_NAVY, "spc_aft": 3},
            {"text": "• A30 EXP=OFF (8.18M) 0 晋升 FAIL → v2.1 LOTO 1.0492×、v2.2 1.0120× / 1.0425× CLEAN FP32（每轮 6 次动态救援）；L4 上 0.9782× → v2.2 [ada/l4] 1.0043×。\n• 弱边界：gpt-6.1-sol 1.5M L2_P99 因 AST 拦截 nn.Parameter(torch.empty) 致 0 晋升（同期 OFF 1.0216×），驱动 v2.3 Pre-Eval 自愈。", "size": 8.5, "color": C_SLATE, "line_pct": 115},
        ],
        fill=C_WHITE, border=C_BORDER, rounded=True, pad_lr_pt=10, pad_tb_pt=6,
    )
    s.add_textbox(
        490, 420, 434, 84,
        [
            {"text": "B. Wave 3 零先验冷启动：越用越快、净卡库稳健膨胀", "size": 9.8, "bold": True, "color": C_TEAL, "spc_aft": 3},
            {"text": "• 从 0 张经验卡起步，沿 R1(L1_P47) → R6(L1_P53) 连续演化：6/6 全部通过，稳居 87.5%–92.8% HBM Roofline。\n• 3-Gate 净卡库从 4 → 4 → 9 → 9 → 12 → 14 张持续增长；首次合法晋升 Token 从 R1 4.44M 骤降至 R3 1.42M (-68.0%)，R6 总消耗仅 5.45M。", "size": 8.5, "color": C_SLATE, "line_pct": 115},
        ],
        fill=C_TEAL_BG, border=C_TEAL, rounded=True, pad_lr_pt=10, pad_tb_pt=6,
    )
    s.notes = [
        "Wave 3 零先验自举证明了经验库不是人工手工写的死规则，而是系统在完全空白状态下自己边解题边提纯、越往后收敛越快的活闭环。",
    ]
    slides.append(s)

    # ==========================================================================
    # SLIDE 8: 05 · 4-GPU 2x2 Architecture Decoupling Chart (NEW Fig 5!)
    # ==========================================================================
    s = SlideBuilder()
    s.add_header(
        "05 · 四代 GPU 2×2 跨架构解耦（Phase 3 · 12.08 核心突破）",
        "V100S / T4 / A30 / L4 实证：L2 退化根因在于微架构流水线而非带宽！",
        "新增 Colab Ada L4 扩展 9 核 (0.52 CU) + 华为云 ModelArts Volta V100S (1134 GB/s) 19 核全量验证",
        8,
    )
    s.add_image(ASSET_DIR / "fig5_4gpu_2x2_decoupling.png", 36, 84, 888, 322, name="Fig5")
    s.add_textbox(
        36, 414, 888, 90,
        [
            {"text": "2×2 因子实验（高/低 HBM 带宽 × 有/无 cp.async 流水线）彻底解开跨卡迁移机制：", "size": 10.0, "bold": True, "color": C_PURPLE, "spc_aft": 3},
            {"text": "• 访存算子（L1）：无论高带宽无 cp.async 的 Volta V100S（83.2%–94.2% RL）还是低带宽有 cp.async 的 Ada L4（76.6%–85.2% RL），全部零样本正迁移，验证合并访存/向量化规约属于跨代不变量。\n• 计算融合（L2）：同代流水线（A30→L4）下逐元素尾融合 L2_P12 (1.061×) / L2_P86 (1.037×) 正向提升，但带跨行归约的 L2_P99 四核全跌 <1.0×；跨核心微架构至 Volta V100S 后（无 cp.async + 6MB L2），全部 6 个 L2 核（含 L4 原生核 0.775×）全员退化！唯有 v2.2 目标卡参数化重搜可在 L4 将 L2_P99 闭环翻回 1.0043×。", "size": 8.8, "color": C_NAVY, "line_pct": 120},
        ],
        fill=C_PURPLE_BG, border=C_PURPLE, rounded=True, pad_lr_pt=12, pad_tb_pt=7,
    )
    s.notes = [
        "这是今天上午最大的科学增量！之前只有 A30(高带宽有cp.async) -> L4/T4(低带宽)，审稿人完全可以质疑「L2 退化是不是只是因为 L4/T4 带宽低」；补上华为云 Volta V100S（带宽比 A30 更高达 1134 GB/s，但无 cp.async 且仅 6MB L2）后，6/6 L2 核在 V100S 全部退化至 0.775–0.883×，一锤定音证明根因是微架构流水线与 L2/SMEM 分块！",
    ]
    slides.append(s)

    # ==========================================================================
    # SLIDE 9: 05 · Complete 4-GPU Hardware & Task Matrix + Engineering Redlines
    # ==========================================================================
    s = SlideBuilder()
    s.add_header(
        "05 · 四代 GPU 全量实测矩阵与系统部署红线",
        "覆盖 4 代架构 × 19+ 实测核：完整参数对照与显存/编译器边界沉淀",
        "统一纯 FP32 + HardGate v3.2 严格校验（V100S 19/19 完结，14/14 编译通过者 100% 数值正确，0 运行期 Bug）",
        9,
    )
    t9_rows = [
        [{"text": "维度 / 算子"}, {"text": "Volta V100S\n(SM 7.0 · 华为云)"}, {"text": "Turing T4\n(SM 7.5 · Colab)"}, {"text": "Ampere A30\n(SM 8.0 · 主力)"}, {"text": "Ada L4\n(SM 8.9 · Colab)"}],
        [{"text": "核心硬件规格", "bold": True}, {"text": "80 SM · 1134 GB/s\n16.4T · L2 6MB · 无cp.async", "align": "c", "size": 8.2}, {"text": "40 SM · 320 GB/s\n8.1T · L2 4MB · 无cp.async", "align": "c", "size": 8.2}, {"text": "56 SM · 933 GB/s\n10.3T · L2 24MB · 有cp.async", "align": "c", "size": 8.2}, {"text": "58 SM · 300 GB/s\n30.3T · L2 48MB · 有cp.async", "align": "c", "size": 8.2}],
        [{"text": "L1_P47 / P48 / P49\n(大张量归约)", "bold": True}, {"text": "1.19× / 1.16× / 1.15×\n(91.1%–94.2% RL)", "align": "c", "color": C_TEAL, "bold": True}, {"text": "1.23× / 1.14×* / 1.14×\n(*P48 触发 T4 OOM)", "align": "c"}, {"text": "1.11× / 1.10× / 1.36×\n(90%–96.2% RL)", "align": "c"}, {"text": "1.17× / 1.13× / 1.13×\n(80.6%–85.2% RL)", "align": "c"}],
        [{"text": "L1_P88 / P44 / P98\n(激活/池化/KLDiv)", "bold": True}, {"text": "8.26× / 3.63× / 5.43×\n(83.2%–89.9% RL)", "align": "c", "color": C_TEAL, "bold": True}, {"text": "P40 2.48×\n(仅测子集)", "align": "c"}, {"text": "8.92× / 6.65× / 5.73×\n(v2.2 均 4/4 CLEAN)", "align": "c"}, {"text": "P44 v2.2 1.32× > v2.1 1.30×\nP98 v2.2 5.91× > v2.1 5.82×", "align": "c", "color": C_TEAL}],
        [{"text": "L2_P12 / L2_P86\n(GEMM + 逐元素尾融合)", "bold": True}, {"text": "0.883× / 0.813×\n(跨微架构全退化)", "align": "c", "color": C_RED, "bold": True, "bg": C_RED_BG}, {"text": "—", "align": "c"}, {"text": "1.034× / 1.004×\n(4/4 CLEAN)", "align": "c"}, {"text": "1.061× / 1.037×\n(同代流水线正向迁移!)", "align": "c", "color": C_TEAL, "bold": True, "bg": C_TEAL_BG}],
        [{"text": "L2_P99 零样本\n(GEMM+GELU+SM)", "bold": True}, {"text": "A30核 0.789–0.870×\nL4原生核 0.775×", "align": "c", "color": C_RED, "bold": True, "bg": C_RED_BG}, {"text": "0.8047×\n(4MB L2 剧烈退化)", "align": "c", "color": C_RED, "bold": True, "bg": C_RED_BG}, {"text": "原生最优 1.0492×\n(纯 FP32 胜 cuBLAS)", "align": "c", "bold": True}, {"text": "4 核全退化\n0.868× ~ 0.991×", "align": "c", "color": C_RED, "bold": True, "bg": C_RED_BG}],
        [{"text": "L2_P99 目标卡闭环", "bold": True, "color": C_TEAL, "bg": C_TEAL_BG}, {"text": "零样本诊断完结\n(未做 V100S 闭环搜)", "align": "c", "bg": C_TEAL_BG}, {"text": "0 晋升\n(受限 L2 与算力)", "align": "c", "bg": C_TEAL_BG}, {"text": "v2.1/v2.2/FLAT\n多组胜出 cuBLAS", "align": "c", "bg": C_TEAL_BG}, {"text": "v2.2 [ada/l4] 1.0043×\n(同期 OFF 0 晋升)", "align": "c", "color": C_TEAL, "bold": True, "bg": C_TEAL_BG}],
    ]
    s.add_table(36, 88, [138, 188, 168, 190, 204], [28, 38, 42, 42, 38, 40, 38], t9_rows, name="FourGPUTable")

    s.add_textbox(
        36, 366, 434, 134,
        [
            {"text": "系统红线 ①：跨代编译器前向兼容边界（Volta SM 7.0 实踩）", "size": 10.5, "bold": True, "color": C_PURPLE, "spc_aft": 4},
            {"text": "• PyTorch 2.7/2.8+ 已弃用 Volta SM 7.0 原生 SASS，在华为云 V100S 上锁定 PyTorch 2.6.0+cu124 + Triton 3.2.0 完成 19 核全测。\n• 19 核中 5 例仅在 Triton 3.2.0 编译期报错（源核使用 Triton 3.5+ 新语法），而其余 14/14 编译通过核 100% 通过严格正确性校验（13/14 过 HG3.2 4 分布），零数值/运行期 Bug！", "size": 9.1, "color": C_SLATE, "line_pct": 118},
        ],
        fill=C_PURPLE_BG, border=C_PURPLE, rounded=True, pad_lr_pt=11, pad_tb_pt=8,
    )
    s.add_textbox(
        490, 366, 434, 134,
        [
            {"text": "系统红线 ②：大张量跨卡调度显存门槛（VRAM ≥ 22 GiB）", "size": 10.5, "bold": True, "color": C_AMBER, "spc_aft": 4},
            {"text": "• 16 GiB Turing T4 在校验 L1_P48 / L1_P51 时同时驻留双 8 GiB 张量需 >14.56 GiB 运行期显存，触发硬件 OOM。\n• 同批核在 24 GiB A30 / L4 及 32 GiB V100S 上全数顺利通行。\n• 同时在 L4 上验证 v2.2 跨卡零样本质量优于 v2.1（L1_P44 1.318× vs 1.299×；L1_P98 5.913× vs 5.824×）。", "size": 9.1, "color": C_SLATE, "line_pct": 118},
        ],
        fill=C_AMBER_BG, border=C_AMBER, rounded=True, pad_lr_pt=11, pad_tb_pt=8,
    )
    s.notes = [
        "这页把 4 张不同代际 GPU 的硬指标和实测结果合并成一张总览表，特别强调 V100S 上 5/19 编译失败是纯 Triton 3.2 vs 3.5 语法前向兼容问题，14/14 编译成功的核零错误。",
    ]
    slides.append(s)

    # ==========================================================================
    # SLIDE 10: 06 · Wave A 18/18 Formal 3-Arm Ablation (NEW Fig 6!)
    # ==========================================================================
    s = SlideBuilder()
    s.add_header(
        "06 · Wave A 正式三臂受控消融（Phase 4 · 18/18 完结）",
        "同底座严格对照：FLAT_LOTO 通过率最高，V22_LOTO 单核锋利但暴露过度注入",
        "统一冻结净卡库 (experience_v22_bank_fp32_clean.json) × 严格 LOTO × 6 题 × 3 臂 (EXP_OFF / FLAT_LOTO / V22_LOTO)",
        10,
    )
    s.add_image(ASSET_DIR / "fig6_waveA_3arm_ablation.png", 36, 86, 888, 326, name="Fig6")
    cards10 = [
        ("FLAT_LOTO 综合通过率夺冠", "6/6 全部通过严格 PureTriton、5/6 双门禁全通，平均首晋升 Token 最低 (3.23M)。它是唯一同时攻克 L1_P48 (1.064×) 与 L2_P99 (1.032× / 仅加载 2 张卡) 的组。", C_CYAN),
        ("V22_LOTO 单核锋利度与效率亮点", "在 L1_P40 上跑出三臂同卡最快核 (1.045 ms，明显甩开 FLAT 1.180 ms / OFF 1.237 ms，超编译 1.544×)；在 L1_P88 仅耗 3.01M 总 Token 就拿下 9.00× (89.8% RL)。", C_TEAL),
        ("坦诚复盘 V22_LOTO 两处失分根因", "① L2_P99 触发 5 次动态救援、累计加载 9 张卡引发上下文过载致 0 晋升；② L1_P48（同 OFF）在 OOD 分支误对 Python int 调 .to() 被严门禁拦下。直接指导 v2.3 限流与预检！", C_RED),
    ]
    for i, (hd, bd, col) in enumerate(cards10):
        cx = 36 + i * 300
        s.add_textbox(
            cx, 420, 288, 84,
            [{"text": hd, "size": 9.8, "bold": True, "color": col, "spc_aft": 3}, {"text": bd, "size": 8.5, "color": C_SLATE, "line_pct": 115}],
            fill=C_WHITE, border=col, rounded=True, pad_lr_pt=9, pad_tb_pt=6,
        )
    s.notes = [
        "这页体现了极高的科研诚实度：我们没有隐藏 Wave A 里 FLAT_LOTO 通过率 (6/6) 反超 V22_LOTO (4/6) 的事实，而是用精确的 list/load 遥测日志定位出「动态注入 5 次/9 卡导致上下文稀释」这个真根因——比强行吹嘘 v2.2 全方面碾压更有说服力！",
    ]
    slides.append(s)

    # ==========================================================================
    # SLIDE 11: 07 · Unified Single-GPU Benchmark vs torch.compile (NEW Fig 7!)
    # ==========================================================================
    s = SlideBuilder()
    s.add_header(
        "07 · 同卡严格对标 torch.compile (Inductor)（Phase 4）",
        "空闲单卡 6/6 全胜现代编译器：大规约最高快 1.54×，滑窗池化快 1.67×",
        "100% 空闲 A30 GPU 0（allow_tf32=False · 64 MiB L2 Flush · 40 轮 p10/p50/p90）消除跨卡误差与 Eager 虚高质疑",
        11,
    )
    s.add_image(ASSET_DIR / "fig7_vs_torch_compile.png", 36, 86, 888, 326, name="Fig7")
    s.add_textbox(
        36, 420, 888, 84,
        [
            {"text": "清晰划定「通用图编译器 (Inductor)」与「进化式专用 Triton 核」的能力边界：", "size": 10.2, "bold": True, "color": C_NAVY, "spc_aft": 3},
            {"text": "• 纯逐元素融合（L1_P88 NewGELU）：Inductor 已能将 8 核融成 1 核（5.77→0.650 ms，8.87×），我们的 SFU exp2 + 无掩码向量核再抠出 +1.4%–1.8% (0.639–0.641 ms, 90.1% RL)。\n• 超大规约与滑窗池化（L1_P40 / P44 / P47 / P48）：Inductor 受限固定启发式模板，L1_P47/P48 甚至比 Eager 慢 -6.7%，而我们的专用核全面大胜 1.14×–1.67×！\n• 纯 FP32 矩阵计算融合（L2_P99）：Inductor 因 SM 门槛退回 cuBLAS+epilogue (22.32 ms)，我们的零 cuBLAS 纯 Triton 核跑出 22.22 ms (1.004× vs compile)，达实频算力上限 92.79%！", "size": 8.6, "color": C_SLATE, "line_pct": 116},
        ],
        fill=C_CYAN_BG, border=C_CYAN, rounded=True, pad_lr_pt=12, pad_tb_pt=6,
    )
    s.notes = [
        "汇报时最容易被专家追问的问题就是「你那 10×、9× 都是跟 PyTorch Eager 比的吧，跟 torch.compile 比怎么样？」这页把双口径数据直接摆在桌面，6 题全胜且精准区分了逐元素/大规约/计算融合三类边界。",
    ]
    slides.append(s)

    # ==========================================================================
    # SLIDE 12: 08 · Flagship Triton Kernel Anatomy (3 Deep-Dive Columns)
    # ==========================================================================
    s = SlideBuilder()
    s.add_header(
        "08 · 代表性优胜 Triton 核底层机制拆解",
        "不止跑出高倍速：拆透三大代表核的硬件访存、缓存复用与算力压榨原理",
        "三大典型范式：超大行归约（L1_P40） · 逐元素多核融合（L1_P88） · 零 cuBLAS 计算+跨行归约融合（L2_P99）",
        12,
    )
    kernels = [
        (
            "核 1：L1_P40 LayerNorm (V22_LOTO)",
            "1.01–1.04 ms | 1.544× vs compile | ~827.5 GB/s",
            C_TEAL, C_TEAL_BG,
            [
                "• 形状痛点：(16,64,256,256) 仅 16 行 × 419 万元素/行 (16 MB/行)，PyTorch 仅起 16 CTA 让 40/56 SM 空转。",
                "• 刻意拆三阶段而非硬融：",
                "  1) Pass1：按 TILE=8192 起 8,192 CTA chunk-major 算块统计，彻底吃满全卡 SM。",
                "  2) Pass2：16 CTA 用 FP64 归并 mean/rstd（近零开销）。",
                "  3) Pass3 两大神技：① 倒序遍历 chunk 直接命中 Pass1 残留在 24MB L2 的尾块；② RPI=4 寄存器复用 32MB 仿射参数。",
                "• 审计注记：已定位 E[x²]-E[x]² 高偏移退化点，v3.3 改 Welford。",
            ],
        ),
        (
            "核 2：L1_P88 NewGELU (V22_LOTO)",
            "0.641 ms | 9.00× Eager | 89.8% HBM Roofline",
            C_CYAN, C_CYAN_BG,
            [
                "• 形状痛点：(8192,8192) 单张量 256 MiB；PyTorch Eager 发射 8 个独立核，DRAM 总流量 ≥ 4.29 GB。",
                "• 单遍融合压缩 8× 流量：全部中间值驻留寄存器，仅 1 读 1 写 = 536.9 MB，实测带宽 837.5 GB/s！",
                "• 三大工程细节：",
                "  1) 安全 SFU 改写：exp2(|z|·(-2 log2 e)) 走单指令 ex2.approx 且指数 ≤0 永不溢出 NaN。",
                "  2) 满块无掩码 128-bit 向量加载 + evict_last 写回。",
                "  3) _collapse() 维合并 + int64 偏移：经 GPT 独立审计连高秩非连续与大 Grid 均零 Bug！",
            ],
        ),
        (
            "核 3：L2_P99 GEMM+GELU+Softmax",
            "22.22 ms (930MHz) | 1.004× compile | 92.8% 实频",
            C_PURPLE, C_PURPLE_BG,
            [
                "• 核心难度：严格禁用 aten.mm / cuBLAS 且禁用 INT8 / TF32，在纯 FP32 下正面超越 cuBLAS + Inductor。",
                "• 核心优化机制：",
                "  1) 围绕目标卡 SM/L2/寄存器上限搜索最优 BLOCK_M/N/K 与 Group-M Swizzle 网格排布提高 L2 复用。",
                "  2) Ampere/Ada 架构利用 cp.async 多级软件流水隐藏全局访存延迟，直接把 GELU+Softmax 融在输出流。",
                "  3) 跨卡启示：该核在 Volta V100S 跌至 0.79–0.87×，在 Ada L4 跌至 0.87–0.99×，实证必须按目标卡参数重搜！",
            ],
        ),
    ]
    for i, (ktitle, ksub, col, bg, pts) in enumerate(kernels):
        kx = 36 + i * 300
        s.add_rect(kx, 90, 288, 412, fill=C_WHITE, border=col, border_pt=1.0, rounded=True)
        s.add_rect(kx, 90, 288, 46, fill=bg, border=col, border_pt=0.75, rounded=True)
        s.add_textbox(
            kx + 8, 95, 272, 38,
            [
                {"text": ktitle, "size": 10.2, "bold": True, "color": col, "spc_aft": 2},
                {"text": ksub, "size": 8.6, "bold": True, "color": C_NAVY},
            ],
            pad_lr_pt=2, pad_tb_pt=1,
        )
        paras = [{"text": pt, "size": 9.6, "color": C_NAVY, "spc_aft": 7.5, "line_pct": 124} for pt in pts]
        s.add_textbox(kx + 8, 146, 272, 350, paras, pad_lr_pt=4, pad_tb_pt=3)
    s.notes = [
        "如果听众里有底层算子/体系结构专家，这页能直接拉满专业信任度：说明我们不仅看最终 speedup，而且把每一毫秒花在哪、L2/寄存器/带宽账算到了字节级。",
    ]
    slides.append(s)

    # ==========================================================================
    # SLIDE 13: 09 · Engineering Rigor — Clock-Lock Diagnostic + GPT-6.2-Sol Audit
    # ==========================================================================
    s = SlideBuilder()
    s.add_header(
        "09 · 工程严苛度双突破（Phase 5 · 12.08 晚间）",
        "实锤 A30 四卡 SM 锁频陷阱 × GPT-6.2-Sol 独立对抗源码审计",
        "用硬件遥测还原真实加速比，用独立大模型对抗审查挖出深层数值与边界隐患",
        13,
    )
    # Left half: Fig 8 + explanation box
    s.add_image(ASSET_DIR / "fig8_clock_lock_diag.png", 36, 88, 456, 306, name="Fig8")
    s.add_textbox(
        36, 402, 456, 100,
        [
            {"text": "锁频破案：一个物理根因同时解释全部 4 处历史异常", "size": 10.0, "bold": True, "color": C_RED, "spc_aft": 3},
            {"text": "• 实测同机 GPU 0/1/3 满载仍锁在 930 MHz，仅 GPU 2 睿频至 1440 MHz (1.548×)，四卡 HBM 同为 1215 MHz。\n• 因此 HBM 受限 Triton 核四卡毫秒数完全不变，而计算/发射敏感的 PyTorch Eager 在锁频卡变慢 1.37–1.48×：真实 1440 MHz 口径下 L1_P40≈10.3×、L1_P44≈4.9×（L1_P88 9.00× 跨频完全稳健）；L2_P99 在 GPU 0 的标称 59.9% RL 实际已达实频上限 92.8%！", "size": 8.4, "color": C_NAVY, "line_pct": 115},
        ],
        fill=C_RED_BG, border=C_RED, rounded=True, pad_lr_pt=10, pad_tb_pt=6,
    )

    # Right half: Independent Adversarial Audit Scorecard
    s.add_textbox(
        508, 88, 416, 48,
        [
            {"text": "独立对抗源码审计（GPT-6.2-Sol · reasoningEffort: high）", "size": 10.8, "bold": True, "color": C_NAVY, "spc_aft": 2},
            {"text": "对 Wave A 全部 6 个高倍速核逐行对抗审查 + 边界构造复现：0 作弊 · 0 违物理光速", "size": 9.0, "bold": True, "color": C_TEAL},
        ],
        fill=C_TEAL_BG, border=C_TEAL, rounded=True, pad_lr_pt=10, pad_tb_pt=6,
    )
    t13_rows = [
        [{"text": "审计对象"}, {"text": "作弊 / 光速"}, {"text": "挖出的深层工程边界（纳入 HG v3.3）"}],
        [{"text": "L1_P88\nV22_LOTO", "bold": True, "color": C_TEAL, "bg": C_TEAL_BG}, {"text": "0 作弊\n0 Bug!", "align": "c", "color": C_TEAL, "bold": True, "bg": C_TEAL_BG}, {"text": "连高秩非连续与大 Grid 均完全稳健，三臂最优工程实现。", "bg": C_TEAL_BG}],
        [{"text": "L1_P40\nV22_LOTO", "bold": True}, {"text": "0 作弊\n真实带宽", "align": "c"}, {"text": "E[x²]-E[x]² 遇高偏移低方差 (9999/10001) 方差归零 → 需改 Welford。"}],
        [{"text": "L1_P44\nV22 / FLAT", "bold": True}, {"text": "0 作弊\n真实带宽", "align": "c"}, {"text": "len=515 存在 1-elem OOB 读；2^30 脉冲在 cumsum 差分下精度灾难。"}],
        [{"text": "L1_P88\nFLAT / OFF", "bold": True}, {"text": "0 作弊\n真实带宽", "align": "c"}, {"text": "FLAT 在 (2,65536).T 撞 CUDA grid.y>65535；OFF 在 9D 反转覆盖输出。"}],
        [{"text": "评测脚本\n细节核查", "bold": True, "color": C_AMBER, "bg": C_AMBER_BG}, {"text": "注释偏差", "align": "c", "color": C_AMBER, "bg": C_AMBER_BG}, {"text": "strict_universal_final_eval.py 注释写 256 MiB，实码为 64 MiB L2 Flush。", "bg": C_AMBER_BG}],
    ]
    s.add_table(508, 146, [74, 68, 274], [26, 46, 54, 56, 56, 46], t13_rows, name="AuditTable")

    s.add_textbox(
        508, 438, 416, 64,
        [
            {"text": "结论：所有主结果均经受住最高强度对抗验证", "size": 9.8, "bold": True, "color": C_NAVY, "spc_aft": 2},
            {"text": "未发现任何 Reward Hacking 或硬件不可能速度；所有挖出的极端数值/内存边界已全部建档，成为 HardGate v3.3 的明确输入。", "size": 8.6, "color": C_SLATE, "line_pct": 116},
        ],
        fill=C_WHITE, border=C_BORDER, rounded=True, pad_lr_pt=10, pad_tb_pt=6,
    )
    s.notes = [
        "这页是整场汇报的「信任定心丸」：主动公开锁频分母校正（把 L1_P40 从锁频 14.09× 校准回满频 10.3×）和独立对抗审计挖出的 4 个边界 Bug，反而让听众对剩余全部数据的真实性产生 100% 信任。",
    ]
    slides.append(s)

    # ==========================================================================
    # SLIDE 14: 10 · Core Scientific Moats & Transparent Limitations Ledger
    # ==========================================================================
    s = SlideBuilder()
    s.add_header(
        "10 · 核心科研护城河与零滤镜边界台账",
        "总结五大可复用贡献，同时透明列出当前四项已确认边界",
        "坚持「只报实测、不掩缺陷」的工程与科研底线，为后续迭代与合作提供清晰坐标",
        14,
    )
    moats = [
        ("1. 先立裁判再上赛道", "HardGate v3+v3.2 回扫 51 核捕获 5/5 INT8 走私（最高 15.11× 泡沫），净卡库纯化至 64 张纯 FP32；再叠加独立对抗审计实现双保险。"),
        ("2. 同卡 6/6 全胜 torch.compile", "在空闲 A30 统一口径下全面超越 Inductor（L1_P44 1.67×、L1_P40 1.54×、L1_P47/48 1.14–1.17×、L2_P99 零 cuBLAS 达 92.8% 实频算力）。"),
        ("3. 0 经验滚雪球与 LOTO 闭环", "Wave 3 从 0 起步 6/6 全通、净卡增至 14 张、首晋升 Token -68%；并完整走通 L1_P44 负迁移暴露 → 边界屏蔽 → R2 恢复闭环。"),
        ("4. 四代 GPU 2×2 物理解耦", "结合 V100S / T4 / A30 / L4 证明“访存跨代通用 vs 计算融合受 cp.async/L2 制约”，并在 Ada L4 将 L2_P99 从 0.978× 闭环救回 1.004×。"),
        ("5. 系统级硬件诊断与可复现工程", "抓出 A30 四卡 930 vs 1440 MHz SM 锁频陷阱、固化 VRAM ≥ 22 GiB 与 Triton 3.2/3.5 跨代编译红线，全链路数据落盘可复核。"),
    ]
    for i, (mt, md) in enumerate(moats):
        col = C_TEAL if i % 2 == 0 else C_NAVY
        s.add_textbox(
            36, 90 + i * 82, 530, 74,
            [{"text": mt, "size": 10.8, "bold": True, "color": col, "spc_aft": 2}, {"text": md, "size": 8.9, "color": C_SLATE, "line_pct": 116}],
            fill=C_WHITE, border=col, rounded=True, pad_lr_pt=11, pad_tb_pt=7,
        )

    # Right column: Honest limitations ledger
    s.add_rect(582, 90, 342, 402, fill=C_AMBER_BG, border=C_AMBER, border_pt=1.0, rounded=True)
    s.add_textbox(
        594, 98, 318, 28,
        [{"text": "透明边界台账（当前明确未解决项）", "size": 11.5, "bold": True, "color": C_AMBER}],
        pad_lr_pt=2, pad_tb_pt=2,
    )
    limits = [
        ("① Wave A 动态注入过载", "V22_LOTO 在 L2_P99 触发 5 次注入/9 卡致上下文稀释 0 晋升，综合通过率 (4/6) 暂低于轻量 FLAT_LOTO (6/6)。"),
        ("② 静态 OOD 边界仍缺编译前预检", "L1_P48 (V22/OFF) 的 int.to() 与 gpt61 L2_P99 的 nn.Parameter(torch.empty) 暴露送测前缺乏轻量自愈检查。"),
        ("③ 单 Seed 统计与锁频隔离", "Wave A 目前完成 rep1 (18/18)，尚需 rep2/rep3 扩充置信区间；且测试调度需显式校验目标卡 SM 频率一致。"),
        ("④ 极端对抗数值与内存边界", "审计发现的高偏移方差退化、1-elem OOB 读、grid.y>65535 及 V100S 闭环搜索均列为下一阶段优先攻关项。"),
    ]
    for i, (lt, ld) in enumerate(limits):
        s.add_textbox(
            594, 132 + i * 88, 318, 80,
            [{"text": lt, "size": 9.6, "bold": True, "color": C_NAVY, "spc_aft": 2}, {"text": ld, "size": 8.6, "color": C_SLATE, "line_pct": 116}],
            fill=C_WHITE, border=C_BORDER, rounded=True, pad_lr_pt=9, pad_tb_pt=6,
        )
    s.notes = [
        "左边讲清楚我们做到了什么、有多硬；右边坦诚交代 4 项已确认工程边界，接着用下一页补充最深层的“框架复杂度 vs 强模型能力”反思。",
    ]
    slides.append(s)

    # ==========================================================================
    # SLIDE 15: 11 · Retrospective & Minimalist Framework Thesis (Phase 0 2x2)
    # ==========================================================================
    s = SlideBuilder()
    s.add_header(
        "11 · 范式反思与前瞻（补齐前期 11.19 基线对照）",
        "重温 Direct vs. AKA 2×2：强模型时代，更简单的框架或可实现更好效果",
        "回溯 11.19 轻量基线被隐去后的 10×–30× 成本落差，结合 Wave A 静态反超信号，重新审视脚手架复杂度",
        15,
    )
    t15_rows = [
        [{"text": "象限"}, {"text": "框架 × 模型 (L1_P47/48/49)"}, {"text": "Token 消耗"}, {"text": "严格 final-v2 / V1"}, {"text": "关键诊断与去向"}],
        [{"text": "Q1", "bold": True}, {"text": "Starmind (AKA) × deepseek"}, {"text": "8.58–12.22M/题"}, {"text": "0/9 PASS (FAIL)", "color": C_RED, "bold": True}, {"text": "7/9 含 PyTorch 回退；另跑[1,1,1]崩"}],
        [{"text": "Q2", "bold": True}, {"text": "Direct (rounds6) × deepseek"}, {"text": "168k/199k/121k"}, {"text": "3/3 PASS (18/18)"}, {"text": "确定性三轮十万级 Token 稳过盲测"}],
        [{"text": "Q3", "bold": True, "color": C_TEAL, "bg": C_TEAL_BG}, {"text": "Direct (full-v2) × gpt-6.1-sol", "bg": C_TEAL_BG}, {"text": "均 134,093", "bold": True, "color": C_TEAL, "bg": C_TEAL_BG}, {"text": "3/3 PASS · V1 27/36", "bg": C_TEAL_BG}, {"text": "仅 134k 跑 ~838 GB/s，短板在偏科 dim=1", "bg": C_TEAL_BG}],
        [{"text": "Q4", "bold": True, "color": C_RED, "bg": C_RED_BG}, {"text": "Starmind (off) × gpt-6.1-sol", "bg": C_RED_BG}, {"text": "合计 4,607,589", "color": C_RED, "bold": True, "bg": C_RED_BG}, {"text": "0/3 晋升 (FAIL)", "color": C_RED, "bold": True, "bg": C_RED_BG}, {"text": "比 Q3 贵 11.45× 却零合法晋升", "bg": C_RED_BG}],
        [{"text": "Step 2b", "bold": True}, {"text": "Starmind+HG v2 × gpt-6.1-sol"}, {"text": "合计 1,847,094"}, {"text": "3/3 PASS · V1 34/36", "bold": True, "color": C_TEAL}, {"text": "加硬门禁逆转且泛化反超 Direct"}],
    ]
    s.add_table(36, 88, [56, 152, 86, 108, 188], [24, 27, 27, 29, 29, 29], t15_rows, name="RetroTable")

    s.add_textbox(
        638, 88, 286, 165,
        [
            {"text": "为何 11.25 后“隐去”了 Direct？", "size": 10.5, "bold": True, "color": C_NAVY, "spc_aft": 5},
            {"text": "• 泛化与接口动因：Step 2b 加硬门禁后泛化达 34/36（Phase B 更达 108/108），反超 Direct 的 27/36；且 Direct 缺多轮 NCU 与 list_notes 记忆接口。", "size": 8.6, "color": C_SLATE, "spc_aft": 5, "line_pct": 118},
            {"text": "• 团队并轨切换：为统一基于共享 AKA/Pi 底座推进 20 题与 Experience v2.2，11.25 起所有消融只在底座内对比 EXP_OFF 与 v2.2，未再交叉复测 Direct。", "size": 8.6, "color": C_SLATE, "line_pct": 118},
        ],
        fill=C_ROW_ALT, border=C_NAVY2, rounded=True, pad_lr_pt=10, pad_tb_pt=8,
    )

    s.add_textbox(
        36, 266, 434, 236,
        [
            {"text": "诚实复盘：跨框架 Cost-per-Success 盲区与噪声证据", "size": 10.8, "bold": True, "color": C_AMBER, "spc_aft": 6},
            {"text": "1. 数量级成本差尚未定界（134k vs. 1.42M–7.8M）：", "size": 9.4, "bold": True, "color": C_NAVY, "spc_aft": 2},
            {"text": "Wave 3 虽将首晋升开销压低 68% 至 1.42M，Wave A 单题仍均耗 6.8M–7.8M Token；而当年 Direct 仅 134k 即跑出 ~838 GB/s（相差 10×–30×）。除 L2_P99 类极难融合算子外，重型 Agent 底座是否具备正性价比仍缺正面对比。", "size": 8.7, "color": C_SLATE, "spc_aft": 8, "line_pct": 118},
            {"text": "2. 同底座内已现“复杂编排稀释效应”：", "size": 9.4, "bold": True, "color": C_NAVY, "spc_aft": 2},
            {"text": "Wave A (18/18) 中机制克制的静态顶卡组 FLAT_LOTO（6/6 纯 Triton · 5/6 双门禁）全面胜出重动态架构 V22_LOTO（4/6 · 3/6），证明繁杂状态机与过度注入极易稀释强模型核心分块推理焦点。", "size": 8.7, "color": C_SLATE, "line_pct": 118},
        ],
        fill=C_AMBER_BG, border=C_AMBER, rounded=True, pad_lr_pt=12, pad_tb_pt=9,
    )

    s.add_textbox(
        490, 266, 434, 236,
        [
            {"text": "后续核心展望：强模型时代的“重约束 + 极简框架”假说", "size": 10.8, "bold": True, "color": "5EEAD4", "spc_aft": 6},
            {"text": "核心判断：在基础模型自身能力越来越强的今天，也许更简单的框架也能实现更好效果！", "size": 9.6, "bold": True, "color": "FBBF24", "spc_aft": 6, "line_pct": 120},
            {"text": "• 强裁判 · 弱脚手架（Direct + HardGate v3.2/v3.3）：保留 AST / DispatchMode / 极端分布压测与实测时钟硬门禁，剥离厚重多轮上下文历史，让新一代强推理模型在 1–3 轮极简短循环内高效精修，冲击十万级 Token 帕累托最优。", "size": 8.7, "color": "E2E8F0", "spc_aft": 6, "line_pct": 118},
            {"text": "• 按需升级路由（Complexity-Gated Escalation）：常规算子由极简框架 + 1–2 张精选净卡极速收口；仅当遭遇 L2_P99 类硬骨头性能平台期时，才按需唤醒定向搜索，兼顾极低开销与绝对上限。", "size": 8.7, "color": "E2E8F0", "line_pct": 118},
        ],
        fill=C_NAVY, border=C_TEAL, border_pt=1.5, rounded=True, pad_lr_pt=12, pad_tb_pt=9,
    )
    s.notes = [
        "这页是给整场汇报画龙点睛的方法论反思页：主动把 11.19 被“遗忘”在归档里的 Direct vs. AKA 2×2 拉回台面。",
        "讲透两个逻辑层次：第一，当时收敛至 AKA/Pi 是有工程依据的（Step 2b 泛化反超），但代价是长期没有回头做轻量 Direct 的性价比对照（134k vs 3M–7M Token）；第二，结合 Wave A 里极简静态 FLAT_LOTO 胜过复杂动态 V22_LOTO 的现象，在模型越来越强的今天，“硬核 HardGate 底座 + 极简轻框架”非常可能是更高效、更有潜力的下一代算子合成范式。",
    ]
    slides.append(s)

    # ==========================================================================
    # SLIDE 16: Dark Navy Finale — v2.3, v3.3 & Minimalist Framework Roadmap
    # ==========================================================================
    s = SlideBuilder(bg_hex=C_NAVY)
    s.add_rect(0, 0, 960, 6, fill=C_TEAL, name="TopStripe")
    s.add_textbox(
        48, 30, 864, 36,
        [{"text": "12 · 下一阶段演进路线：极简框架对照 × Experience v2.3 × HardGate v3.3", "size": 19.5, "bold": True, "color": C_WHITE}],
        pad_lr_pt=0,
    )
    s.add_textbox(
        48, 66, 864, 22,
        [{"text": "吸收 Wave A 消融、独立源码审计与 Direct vs. AKA 范式反思，三条线并行推动可信赖轻量化演进", "size": 10.8, "color": "94A3B8"}],
        pad_lr_pt=0,
    )
    lanes = [
        (
            "路线 1 · Experience v2.3 收敛",
            "治理由繁致杂：节流、去重与预检",
            "2DD4BF",
            [
                "• 动态救援硬节流与指纹去重：单题注入设上限（≤2 次 / 总卡 ≤4 张），根治 L2_P99 上下文稀释。",
                "• Pre-Eval 轻量 AST + OOD 冒烟自愈：送测前拦截 int.to() 与 nn.Parameter(torch.empty)，削减无效 Token。",
                "• 算法不变量 × 硬件调度分层存储：把 L1 跨代原语与 L2 微架构分块解耦管理。",
            ],
        ),
        (
            "路线 2 · HardGate v3.3 加固",
            "把硬裁判焊死：越强框架越需强门禁",
            "38BDF8",
            [
                "• 极端数值分布扩增：加入高偏移低方差（9999/10001 专杀方差归零）与 2^30 局部脉冲压测。",
                "• 内存安全与高维边界：集成 compute-sanitizer --tool memcheck 抓 1-elem OOB 读及 grid.y>65535 / 9D 检测。",
                "• 硬件环境强制指纹化：自动采集实测 SM/HBM 频率、统一 64 MiB L2 Flush 并双报 vs Eager / Compile。",
            ],
        ),
        (
            "路线 3 · 极简对照与高阶扩展 (M5)",
            "正面验证“强模型 + 简单框架”帕累托边界",
            "FBBF24",
            [
                "• 正面开展 Direct+HG v3.2/3.3 vs v2.3 对标：同等严格盲测下比较通过率、vs Compile 及单位成功成本。",
                "• 补齐 Wave A rep2/rep3 多随机种子统计 CI，并用 343.30 CU 扩展更多 L2 融合与 A100/H100 架构。",
                "• 探索按需升级调度及向国产 NPU / Triton-Ascend（显式 UB 与 Cube/Vector 分离）参数化泛化。",
            ],
        ),
    ]
    for i, (lt, lsub, lcol, pts) in enumerate(lanes):
        lx = 48 + i * 296
        s.add_rect(lx, 102, 276, 330, fill=C_NAVY2, border="334155", rounded=True)
        s.add_rect(lx, 102, 276, 5, fill=lcol)
        paras = [
            {"text": lt, "size": 11.8, "bold": True, "color": lcol, "spc_aft": 3},
            {"text": lsub, "size": 8.9, "bold": True, "color": "94A3B8", "spc_aft": 8},
        ]
        for pt in pts:
            paras.append({"text": pt, "size": 9.3, "color": "E2E8F0", "spc_aft": 6.5, "line_pct": 120})
        s.add_textbox(lx + 13, 117, 250, 308, paras, pad_lr_pt=0)

    s.add_textbox(
        48, 444, 864, 42,
        [
            {
                "runs": [
                    {"text": "核心展望总结：", "size": 9.8, "bold": True, "color": "FBBF24"},
                    {"text": "以不可作弊的 HardGate 为刚性基座，对上层 Agent 框架敢于做“减法”——在模型能力持续跃升的今天，探索「更简单框架 + 按需微经验」在十万级 Token 成本下实现超越复杂编排的真实性能上限。", "size": 9.4, "color": "E2E8F0"},
                ],
                "line_pct": 118,
            }
        ],
        fill=C_NAVY2, border="0F766E", border_pt=1.0, rounded=True, pad_lr_pt=12, pad_tb_pt=6,
    )
    s.add_textbox(
        48, 496, 864, 24,
        [{"text": "汇报完毕 · 全部原始 JSON / 实测脚本 / 8 张 300-DPI 高清图均已归档至 deliverables/assets_20261208/   |   16 / 16", "size": 9.2, "color": "94A3B8", "align": "c"}],
        pad_lr_pt=0,
    )
    s.notes = [
        "收尾不仅列出 v2.3 与 v3.3 的近期工程修复，更在路线 3 与底部核心展望里直接响应“强模型时代更简单框架能否实现更好效果”的研究命题：用极简 Direct+HardGate 与多轮进化正面同台竞技，把系统做到又硬又轻。",
    ]
    slides.append(s)

    assert len(slides) == TOTAL_PAGES, f"Expected {TOTAL_PAGES}, got {len(slides)}"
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
            '<dc:title>大模型进化式 GPU Triton Kernel 优化：完整实验历程与全量成果汇报</dc:title>'
            '<dc:creator>Research Team</dc:creator>'
            '<cp:revision>2</cp:revision>'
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
