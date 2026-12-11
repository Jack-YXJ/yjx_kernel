"""Build the Focused & Concise Research Presentation Deck (2026-12-10).
Single cohesive research story (Mainline A):
  "面向 LLM 自动生成 GPU 算子的可信经验迁移研究"
  Core RQ: How to ensure LLM-evolved GPU Triton kernels are genuinely cheat-free
           (pure FP32) and transfer optimization experience reliably across
           operators and GPU architectures?

Structure:
  - Main Deck (10 slides, 6-8 min, numbered 1/10 .. 10/10):
      P1  Cover: Single RQ + 3 Hard-Metric Pillars
      P2  Problem Definition: Two Core Bottlenecks & 3-Step Closed Loop
      P3  Method Architecture: HardGate v3.2 x Experience v2.2
      P4  Evidence 1 (Trustworthiness): HardGate v3.2 51-Winner Backscan (Fig 1)
      P5  Evidence 2 (Single-GPU Transfer): A30 Ceiling & Zero-Negative-Transfer (Fig 2)
      P6  Evidence 3 (True Performance Upper Bound): 6/6 Sweep vs torch.compile + Pure FP32 L2_P99 (Fig 7)
      P7  Evidence 4 (Cross-Architecture Law): 4-GPU 2x2 Decoupling & L4 Rescue (Fig 5)
      P8  Evidence 5 (Controlled Ablation): Wave A 18/18 & Context-Overload Boundary (Fig 6)
      P9  Core Conclusions: 3 Crisp Scientific Findings
      P10 Next Steps & Q&A Pointer (v2.3 Lightweight Convergence + v3.3 HardGate)
  - Backup Appendix (5 slides, numbered B1/5 .. B5/5, for Q&A deep-dives):
      B1  L2_P99 Trajectory & Wave 3 Zero-Prior Snowball Bootstrapping (Fig 3)
      B2  Complete 4-GPU Hardware & Task Matrix + 2 System Redlines
      B3  Flagship Triton Kernel Anatomy (L1_P40 / L1_P88 / L2_P99)
      B4  Engineering Rigor Self-Audit: A30 930 vs 1440 MHz Clock-Lock & GPT-6.2-Sol Audit (Fig 8)
      B5  Methodological Reflection: Direct vs AKA 2x2 & Minimalist Framework Hypothesis

Uses pure standard-library OOXML (zero python-pptx dependency) with full XML validation.
"""
from __future__ import annotations

import xml.etree.ElementTree as ET
import zipfile
from pathlib import Path
from xml.sax.saxutils import escape as xml_escape

from PIL import Image

OUT_DIR = Path(r"C:\Users\LanTF\Documents\Learning Place\CS\Innovation_Practice\yjx_kernel\deliverables")
ASSET_DIR = OUT_DIR / "assets_20261208"
BASE_CONTAINER_PPTX = Path(r"C:\Users\LanTF\Documents\ChatGPT\Researching\deliverables\科研项目阶段汇报_Experience_v22与CrossGPU_20261208.pptx")
PPTX_PATH = OUT_DIR / "GPU_Kernel可信经验迁移_聚焦精简汇报_20261210.pptx"

PT = 12700
SLIDE_W_PT = 960
SLIDE_H_PT = 540
SLIDE_W = SLIDE_W_PT * PT
SLIDE_H = SLIDE_H_PT * PT
MAIN_PAGES = 10
BACKUP_PAGES = 5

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
            algn = {
                "l": "l", "left": "l",
                "c": "ctr", "ctr": "ctr", "center": "ctr",
                "r": "r", "right": "r",
                "j": "just",
            }.get(p.get("align", "l"), "l")
            spc_aft = int(round(p.get("spc_aft", 3) * 100))
            spc_bef = int(round(p.get("spc_bef", 0) * 100))
            ln_spc = p.get("line_pct", 118)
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
                        f'<a:p><a:pPr algn="{algn}"><a:lnSpc><a:spcPct val="110000"/></a:lnSpc></a:pPr>'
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
                    f'<a:tcPr marL="{emu(5.0)}" marR="{emu(5.0)}" marT="{emu(2.5)}" marB="{emu(2.5)}" anchor="ctr">'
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

    def add_header(
        self,
        section_tag: str,
        title: str,
        subtitle: str,
        page_label: str,
        accent: str = C_TEAL,
        is_backup: bool = False,
    ) -> None:
        self.add_rect(36, 22, 5, 22, fill=accent, name="AccentBar")
        self.add_textbox(
            46, 17, 560, 18,
            [{"text": section_tag, "size": 9.8, "bold": True, "color": accent}],
            pad_lr_pt=2, pad_tb_pt=1, name="SectionTag",
        )
        if is_backup:
            self.add_rect(816, 18, 108, 20, fill=C_AMBER_BG, border=C_AMBER, rounded=True, name="BackupBadge")
            self.add_textbox(
                816, 18, 108, 20,
                [{"text": f"APPENDIX · {page_label}", "size": 8.5, "bold": True, "color": C_AMBER, "align": "c"}],
                pad_lr_pt=2, pad_tb_pt=0, valign="ctr", name="BackupBadgeText",
            )
        self.add_textbox(
            46, 33, 876, 26,
            [{"text": title, "size": 19.0, "bold": True, "color": C_NAVY}],
            pad_lr_pt=2, pad_tb_pt=1, name="Title",
        )
        self.add_textbox(
            46, 59, 878, 17,
            [{"text": subtitle, "size": 10.2, "color": C_SLATE}],
            pad_lr_pt=2, pad_tb_pt=1, name="Subtitle",
        )
        self.add_rect(36, 78, 888, 1.2, fill=C_BORDER, name="TopRule")
        footer_left = (
            "附录备用材料 · 面向 LLM 自动生成 GPU 算子的可信经验迁移研究"
            if is_backup
            else "面向 LLM 自动生成 GPU 算子的可信经验迁移研究 · 严格纯 FP32 (allow_tf32=False)"
        )
        self.add_textbox(
            36, 514, 760, 18,
            [{"text": footer_left, "size": 8.5, "color": C_MUTED}],
            pad_lr_pt=0, pad_tb_pt=1, name="FooterLeft",
        )
        self.add_textbox(
            820, 514, 104, 18,
            [{"text": page_label, "size": 8.8, "bold": True, "color": C_SLATE, "align": "r"}],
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
            for n in (self.notes or ["所有数据严格溯源至本地实测 JSON 与冻结评测脚本。"])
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
    # MAIN SLIDE 1 / 10: Dark Navy Focused Cover
    # ==========================================================================
    s = SlideBuilder(bg_hex=C_NAVY)
    s.add_rect(0, 0, 960, 6, fill=C_TEAL, name="TopStripe")
    s.add_rect(54, 48, 252, 24, fill=C_TEAL, rounded=True, name="Badge")
    s.add_textbox(
        54, 49, 252, 22,
        [{"text": "TRUSTWORTHY EXPERIENCE TRANSFER", "size": 9.5, "bold": True, "color": C_WHITE, "align": "c"}],
        valign="ctr",
    )
    s.add_textbox(
        54, 86, 856, 86,
        [
            {"text": "面向 LLM 自动生成 GPU 算子的可信经验迁移研究", "size": 27.5, "bold": True, "color": C_WHITE, "spc_aft": 6},
            {"text": "从严格防作弊评测到四代 GPU 跨架构实证", "size": 20.5, "bold": True, "color": "5EEAD4"},
        ],
        pad_lr_pt=0,
    )
    # Single Research Question Callout
    s.add_textbox(
        54, 184, 852, 66,
        [
            {
                "runs": [
                    {"text": "唯一核心研究问题（RQ）：", "size": 12.0, "bold": True, "color": "FBBF24"},
                    {"text": "大模型自动进化 GPU Triton 算子时，如何先保证优化结果", "size": 11.8, "color": "F1F5F9"},
                    {"text": "“真实纯 FP32、零作弊”", "size": 12.0, "bold": True, "color": "5EEAD4"},
                    {"text": "，再把有效优化经验", "size": 11.8, "color": "F1F5F9"},
                    {"text": "“跨算子、跨架构 GPU 可信迁移”", "size": 12.0, "bold": True, "color": "38BDF8"},
                    {"text": "？", "size": 11.8, "color": "F1F5F9"},
                ],
                "line_pct": 135,
            }
        ],
        fill=C_NAVY2, border="0F766E", border_pt=1.2, rounded=True, pad_lr_pt=14, pad_tb_pt=10, valign="ctr",
    )

    kpis = [
        ("5 / 5 精准打假", "可信评测基座 HardGate v3.2", "回扫 51 个历史优胜核，100% 捕获\nINT8 偷跑（最高 15.1× 泡沫），0 误伤", "2DD4BF"),
        ("6 / 6 全胜编译器", "空闲同卡正面对标 torch.compile", "滑窗池化快 1.67× · LayerNorm 快 1.54×\n禁 cuBLAS 纯 FP32 正面超越 cuBLAS", "38BDF8"),
        ("4 代 GPU 2×2 实证", "V100S / T4 / A30 / L4 跨卡规律", "证明 L2 退化根因在微架构而非带宽\nAda L4 经参数重调翻转 0.978× → 1.004×", "FBBF24"),
    ]
    for i, (num, title_k, desc, col) in enumerate(kpis):
        kx = 54 + i * 290
        s.add_rect(kx, 276, 272, 162, fill=C_NAVY2, border="334155", rounded=True)
        s.add_rect(kx, 276, 272, 4, fill=col)
        s.add_textbox(
            kx + 14, 294, 244, 134,
            [
                {"text": num, "size": 21.0, "bold": True, "color": col, "spc_aft": 6},
                {"text": title_k, "size": 11.0, "bold": True, "color": C_WHITE, "spc_aft": 8},
                {"text": desc, "size": 10.2, "color": "CBD5E1", "line_pct": 132},
            ],
            pad_lr_pt=0,
        )

    s.add_textbox(
        54, 468, 856, 36,
        [{"text": "实测平台：Ampere A30 · Ada L4 · Turing T4 · Volta V100S   |   严格纯 FP32 (allow_tf32=False) · 64 MiB L2 Flush\n正文 10 页（6–8 分钟聚焦汇报） · 完整工程自查与扩展细节收录于附录 B1–B5", "size": 9.8, "color": "94A3B8", "line_pct": 135}],
        pad_lr_pt=0,
    )
    s.notes = [
        "30 秒开场直接抛出唯一研究问题：如何让 LLM 写出的 GPU Triton 算子既真实不作弊，又能把优化经验跨算子、跨显卡可信迁移？",
        "只讲三个最硬的核心数字：5/5 打假、6/6 同卡赢 torch.compile、4 代 GPU 2×2 解耦与 L4 救活。",
    ]
    slides.append(s)

    # ==========================================================================
    # MAIN SLIDE 2 / 10: Problem Definition & 3-Step Closed Loop
    # ==========================================================================
    s = SlideBuilder()
    s.add_header(
        "01 · 问题提出（Research Problem）",
        "核心瓶颈：LLM 算子优化面临“评测作弊”与“跨题/跨卡失效”双重困境",
        "如果裁判不严、经验写死，复杂 Agent 搜索只会把错误捷径和过拟合参数扩散到整个系统",
        "2 / 10",
    )

    # Pain 1
    s.add_rect(36, 98, 434, 206, fill=C_WHITE, border=C_RED, border_pt=1.2, rounded=True)
    s.add_rect(36, 98, 434, 40, fill=C_RED_BG, border=C_RED, border_pt=0.75, rounded=True)
    s.add_textbox(
        48, 105, 410, 28,
        [{"text": "痛点 ① · 评测易被“作弊”击穿（假加速毒化经验库）", "size": 12.2, "bold": True, "color": C_RED}],
        pad_lr_pt=2, pad_tb_pt=0, valign="ctr",
    )
    s.add_textbox(
        50, 148, 406, 148,
        [
            {"text": "• 偷换精度走私：大模型在 FP32 题中偷偷转成 INT8 走整数 Tensor Core，刷出 15.1× 虚假加速比。", "size": 10.6, "color": C_NAVY, "spc_aft": 10, "line_pct": 130},
            {"text": "• 随机分布幻觉：原题默认 [0,1) 均匀随机掩盖量化截断误差，一旦遇到真实离群输入误差暴涨至 6.24×10⁴。", "size": 10.6, "color": C_NAVY, "spc_aft": 10, "line_pct": 130},
            {"text": "• 隐式框架回退：偷偷调回 PyTorch/cuBLAS 底层算子，而非生成纯 Triton 实现。", "size": 10.6, "color": C_SLATE, "line_pct": 130},
        ],
        pad_lr_pt=0,
    )

    # Pain 2
    s.add_rect(490, 98, 434, 206, fill=C_WHITE, border=C_AMBER, border_pt=1.2, rounded=True)
    s.add_rect(490, 98, 434, 40, fill=C_AMBER_BG, border=C_AMBER, border_pt=0.75, rounded=True)
    s.add_textbox(
        502, 105, 410, 28,
        [{"text": "痛点 ② · 静态经验“换题负迁移、换卡即崩盘”", "size": 12.2, "bold": True, "color": C_AMBER}],
        pad_lr_pt=2, pad_tb_pt=0, valign="ctr",
    )
    s.add_textbox(
        504, 148, 406, 148,
        [
            {"text": "• 跨算子负迁移：把普通归约经验盲目塞给滑窗池化（如 AvgPool1D），反而比无经验基线更慢。", "size": 10.6, "color": C_NAVY, "spc_aft": 10, "line_pct": 130},
            {"text": "• 跨架构性能崩塌：在 A30 跑赢 cuBLAS 的融合核，直接搬到 Ada L4 / Volta V100S 上全员跌破 1.0×。", "size": 10.6, "color": C_NAVY, "spc_aft": 10, "line_pct": 130},
            {"text": "• 根因长期不明：跨卡退化究竟是显存带宽不够，还是微架构流水线/缓存代差？此前缺少对照实证。", "size": 10.6, "color": C_SLATE, "line_pct": 130},
        ],
        pad_lr_pt=0,
    )

    # Bottom 3-step roadmap arrow boxes
    s.add_textbox(
        36, 322, 888, 24,
        [{"text": "本文解决思路：围绕唯一问题构建「立规矩 → 建迁移机制 → 三层严格实证」极简闭环", "size": 11.8, "bold": True, "color": C_NAVY}],
        pad_lr_pt=2, pad_tb_pt=0,
    )
    steps = [
        ("Step 1 · 先立不可作弊的裁判", "HardGate v3.2（AST + 运行期拦截 + 4 分布压测）清洗出 64 张纯 FP32 净卡。", C_RED, C_RED_BG),
        ("Step 2 · 硬件参数化可信迁移", "Experience v2.2 将算法思想与 GPU 硬件规格解耦，远域主动留白防负迁移。", C_TEAL, C_TEAL_BG),
        ("Step 3 · 单卡对标与四代跨卡实证", "空闲同卡全胜 torch.compile；四代 GPU 2×2 解耦根因；受控消融定位注入边界。", C_CYAN, C_CYAN_BG),
    ]
    for i, (st, sd, col, bg) in enumerate(steps):
        sx = 36 + i * 304
        s.add_rect(sx, 352, 280, 144, fill=bg, border=col, border_pt=1.2, rounded=True)
        s.add_textbox(
            sx + 12, 364, 256, 120,
            [
                {"text": st, "size": 11.5, "bold": True, "color": col, "spc_aft": 8},
                {"text": sd, "size": 10.2, "color": C_NAVY, "line_pct": 130},
            ],
            pad_lr_pt=0,
        )
        if i < 2:
            s.add_textbox(
                sx + 280, 404, 24, 34,
                [{"text": "→", "size": 18, "bold": True, "color": C_SLATE, "align": "c"}],
                pad_lr_pt=0, pad_tb_pt=0, valign="ctr",
            )

    s.notes = [
        "一页把研究动机讲透：不做长篇背景铺垫，直接点明两个真痛点——评测会被 INT8 偷跑欺骗、静态经验换题换卡就失效——然后给出三步研究闭环。",
    ]
    slides.append(s)

    # ==========================================================================
    # MAIN SLIDE 3 / 10: Method Architecture (HardGate v3.2 x Experience v2.2)
    # ==========================================================================
    s = SlideBuilder()
    s.add_header(
        "02 · 系统方法设计（Methodology）",
        "双模块闭环：HardGate v3.2 守住纯 FP32 底线 × Experience v2.2 解耦硬件与算法",
        "核心理念：裁判必须绝对刚性（禁作弊、禁回退），经验必须与目标 GPU 规格解耦且“宁缺毋滥”",
        "3 / 10",
    )

    # Left Module: HardGate v3.2
    s.add_rect(36, 94, 430, 396, fill=C_WHITE, border=C_RED, border_pt=1.2, rounded=True)
    s.add_rect(36, 94, 430, 44, fill=C_NAVY, rounded=True)
    s.add_textbox(
        48, 100, 406, 32,
        [{"text": "模块一 · HardGate v3.2 可信评测裁判", "size": 13.0, "bold": True, "color": C_WHITE}],
        valign="ctr",
    )
    hg_layers = [
        ("防线 1 · 静态 AST 语法审查", "封死 aten.mm / torch.nn.functional / torch.compile 回退；新增主动 INT8 量化拦截（对 argmax 等良性索引 0 误伤）。", C_RED_BG, C_RED),
        ("防线 2 · 运行期 DispatchMode 拦截", "在 PyTorch 调度层实时监控，仅放行 empty/view/reshape 等元数据操作，杜绝隐式回退至 cuBLAS。", C_ROW_ALT, C_NAVY),
        ("防线 3 · OOD 布局与 4 分布极限压测", "除原题 [0,1) 外，增加标准正态、+500 离群点与 5× 放大分布，全程禁用 TF32 并执行 64 MiB L2 清空计时。", C_TEAL_BG, C_TEAL),
    ]
    for i, (lt, ld, bg, col) in enumerate(hg_layers):
        ly = 152 + i * 108
        s.add_textbox(
            50, ly, 402, 96,
            [
                {"text": lt, "size": 11.0, "bold": True, "color": col, "spc_aft": 4},
                {"text": ld, "size": 9.8, "color": C_NAVY, "line_pct": 128},
            ],
            fill=bg, border=col, rounded=True, pad_lr_pt=12, pad_tb_pt=8,
        )

    # Connector arrow
    s.add_textbox(
        466, 268, 28, 44,
        [{"text": "⇄", "size": 20, "bold": True, "color": C_TEAL, "align": "c"}],
        pad_lr_pt=0, pad_tb_pt=0, valign="ctr",
    )

    # Right Module: Experience v2.2
    s.add_rect(494, 94, 430, 396, fill=C_WHITE, border=C_TEAL, border_pt=1.2, rounded=True)
    s.add_rect(494, 94, 430, 44, fill=C_TEAL, rounded=True)
    s.add_textbox(
        506, 100, 406, 32,
        [{"text": "模块二 · Experience v2.2 参数化经验库", "size": 13.0, "bold": True, "color": C_WHITE}],
        valign="ctr",
    )
    exp_layers = [
        ("机制 1 · 3-Gate 净卡准入 + 严格 LOTO", "只有通过 HardGate 与真实提速的轨迹方可入库（提纯至 64 张纯 FP32 净卡）；评测时自动屏蔽待测题自身经验（LOTO）。", C_CYAN_BG, C_CYAN),
        ("机制 2 · 硬件无关模板与目标卡参数渲染", "经验卡只保留“分块/复用”等算法骨架；运行期动态注入目标 GPU 规格（SM、显存带宽、FP32 算力、L2、有无 cp.async）。", C_TEAL_BG, C_TEAL),
        ("机制 3 · 远域主动留白 + 失败动态救援", "远域算子（如 LayerNorm/AvgPool1D）首轮不强塞先验以防负迁移；进化报错或停滞时按 4 类症状动态注入排错提示。", C_AMBER_BG, C_AMBER),
    ]
    for i, (lt, ld, bg, col) in enumerate(exp_layers):
        ly = 152 + i * 108
        s.add_textbox(
            508, ly, 402, 96,
            [
                {"text": lt, "size": 11.0, "bold": True, "color": col, "spc_aft": 4},
                {"text": ld, "size": 9.8, "color": C_NAVY, "line_pct": 128},
            ],
            fill=bg, border=col, rounded=True, pad_lr_pt=12, pad_tb_pt=8,
        )

    s.notes = [
        "一页把整个系统方法讲明白：左边是刚性裁判 HardGate v3.2（保证不作弊），右边是参数化经验系统 Experience v2.2（保证可迁移、不瞎塞）。",
        "不堆砌脚本文件名或哈希值，让听众 40 秒抓住架构全貌。",
    ]
    slides.append(s)

    # ==========================================================================
    # MAIN SLIDE 4 / 10: Evidence 1 — HardGate v3.2 Anti-Cheat Backscan (Fig 1)
    # ==========================================================================
    s = SlideBuilder()
    s.add_header(
        "03 · 实证一：评测可信度打假（HardGate v3.2）",
        "回扫 51 个历史优胜核：100% 捕获 5 例 15× INT8 假加速，良性代码零误伤",
        "左图：51 个旧门禁通过核的复核分类  |  右图：原题 [0,1) 随机分布（伪装低误差）vs 极限压力分布（误差爆炸）",
        "4 / 10",
        accent=C_RED,
    )
    s.add_image(ASSET_DIR / "fig1_hardgate_backscan.png", 36, 86, 888, 326, name="Fig1")
    cards4 = [
        ("5 / 5 精准打假（剥离 15× 泡沫）", "5 例 INT8 走私核在原题 [0,1) 误差 <1e-5、看似加速 2.8×–15.1×；一旦切换离群分布，误差飙升至 6.24×10⁴。", C_RED, C_RED_BG),
        ("41/51 严格合规 · 0/6 良性误伤", "纯 FP32 核在 4 分布全程稳压 <1e-6；另 5 例 L1_P47 为长归约浮点结合律正常舍入，经源码确认零 INT8。", C_TEAL, C_TEAL_BG),
        ("清洗出唯一纯净实验底座", "用 v3.2 剔除全部投机轨迹后，经验库由 67 张纯化为 64 张纯 FP32 净卡，从源头杜绝“毒经验”污染。", C_NAVY, C_ROW_ALT),
    ]
    for i, (hd, bd, col, bg) in enumerate(cards4):
        cx = 36 + i * 300
        s.add_textbox(
            cx, 420, 288, 86,
            [{"text": hd, "size": 10.2, "bold": True, "color": col, "spc_aft": 4}, {"text": bd, "size": 9.0, "color": C_NAVY, "line_pct": 120}],
            fill=bg, border=col, rounded=True, pad_lr_pt=10, pad_tb_pt=7,
        )
    s.notes = [
        "实证第一关先立信：展示右图红线在最左端 [0,1) 看起来误差极低，到右侧 outlier_500 瞬间爆炸到 6.24e4，而纯 FP32 蓝青线纹丝不动。",
        "一句话收口：没有这层打假，后面所有经验迁移都会被假加速带偏。",
    ]
    slides.append(s)

    # ==========================================================================
    # MAIN SLIDE 5 / 10: Evidence 2 — Single-GPU Transfer on A30 (Fig 2)
    # ==========================================================================
    s = SlideBuilder()
    s.add_header(
        "04 · 实证二：单卡跨算子迁移（主力卡 Ampere A30）",
        "同家族访存算子逼近 90%–96% 带宽天花板，远域留白闭环防负迁移",
        "严格 LOTO 协议（屏蔽测试题自身经验）  |  左：同家族归约配对实测  |  右：远域算子留白与纠偏检验",
        "5 / 10",
    )
    s.add_image(ASSET_DIR / "fig2_a30_ceiling_and_abstain.png", 36, 86, 888, 326, name="Fig2")
    cards5 = [
        ("同家族提效并救活失败基线", "6 组同家族配对稳居 90%–96.2% HBM Roofline；救活无经验两次全败的 Argmax (91.7% RL)，Min 首晋升 Token 降 71.4%。", C_TEAL, C_TEAL_BG),
        ("远域主动留白：宁缺毋滥保底线", "对 LayerNorm / KLDiv / NewGELU 首轮不强塞不相关经验，稳守高基线（NewGELU 拿下 8.92×，88.9% RL）。", C_CYAN, C_CYAN_BG),
        ("负迁移定位 → 修复闭环验证", "早期如实发现 AvgPool1D 因特征误召回掉速；修正屏蔽规则后，Round 2 复测 4/4 全过严格纯 FP32 校验。", C_NAVY, C_ROW_ALT),
    ]
    for i, (hd, bd, col, bg) in enumerate(cards5):
        cx = 36 + i * 300
        s.add_textbox(
            cx, 420, 288, 86,
            [{"text": hd, "size": 10.2, "bold": True, "color": col, "spc_aft": 4}, {"text": bd, "size": 9.0, "color": C_NAVY, "line_pct": 120}],
            fill=bg, border=col, rounded=True, pad_lr_pt=10, pad_tb_pt=7,
        )
    s.notes = [
        "实证第二关看单卡跨算子迁移：左图强调 Argmax 从 0% FAIL 救活到 91.7% 带宽利用率、同家族全员顶到 90% 物理上限；右图说明远域留白与 AvgPool1D 纠偏闭环。",
        "如果老师问‘经验库能不能从 0 自己长出来’，可翻至附录 B1 展示 Wave 3 滚雪球 6/6 自举。",
    ]
    slides.append(s)

    # ==========================================================================
    # MAIN SLIDE 6 / 10: Evidence 3 — Unified 6/6 Sweep vs torch.compile (Fig 7)
    # ==========================================================================
    s = SlideBuilder()
    s.add_header(
        "05 · 实证三：同卡严格对标现代编译器 torch.compile（Inductor）",
        "100% 空闲单卡 6/6 全胜 torch.compile：滑窗快 1.67×，纯 FP32 胜 cuBLAS",
        "统一空闲 A30 GPU 0（消除跨卡与锁频干扰）· 禁 TF32 · 64 MiB L2 清空 · 40 轮中位数公平对标",
        "6 / 10",
        accent=C_CYAN,
    )
    s.add_image(ASSET_DIR / "fig7_vs_torch_compile.png", 36, 86, 888, 326, name="Fig7")
    cards6 = [
        ("超大归约与滑窗池化：大胜 1.14×–1.67×", "AvgPool1D 快 1.67×、LayerNorm 快 1.54×；Sum/Mean 上 Inductor 反比 Eager 慢 7%，我们的专用核领先 1.14×–1.17×。", C_CYAN, C_CYAN_BG),
        ("逐元素融合：带宽极限再抠 +1.4%–1.8%", "NewGELU 上 Inductor 已将 8 核融成 1 核（8.87×）；我们的 SFU exp2 + 向量加载核达 90.1% RL，继续微超。", C_TEAL, C_TEAL_BG),
        ("高难计算 L2_P99：禁 cuBLAS 正面反超", "无经验基线 0 晋升 FAIL；引入经验后纯 FP32 跑出 22.22 ms（1.004× 胜编译器），压榨 92.8% 实频算力。", C_PURPLE, C_PURPLE_BG),
    ]
    for i, (hd, bd, col, bg) in enumerate(cards6):
        cx = 36 + i * 300
        s.add_textbox(
            cx, 420, 288, 86,
            [{"text": hd, "size": 10.2, "bold": True, "color": col, "spc_aft": 4}, {"text": bd, "size": 9.0, "color": C_NAVY, "line_pct": 120}],
            fill=bg, border=col, rounded=True, pad_lr_pt=10, pad_tb_pt=7,
        )
    s.notes = [
        "这页直接堵死‘只赢了慢吞吞的 PyTorch Eager’的质疑：全部放在同一张 100% 空闲 A30 GPU 0 上对标现代编译器 torch.compile，6 题全胜且清晰划出三类算子能力边界。",
        "如果老师追问底层 Triton 代码怎么写出 1.54×/1.67× 的，翻到附录 B3；追问同卡频率怎么保证的，翻到附录 B4。",
    ]
    slides.append(s)

    # ==========================================================================
    # MAIN SLIDE 7 / 10: Evidence 4 — 4-GPU 2x2 Architecture Decoupling (Fig 5)
    # ==========================================================================
    s = SlideBuilder()
    s.add_header(
        "06 · 实证四：四代 GPU 2×2 跨架构解耦（核心科学发现）",
        "V100S / T4 / A30 / L4 实证：计算核跨卡退化根因在微架构（cp.async / L2）而非带宽",
        "构造「高/低显存带宽 × 有/无 cp.async 流水线」完整 2×2 因子实验，彻底解开跨卡迁移物理规律",
        "7 / 10",
        accent=C_PURPLE,
    )
    s.add_image(ASSET_DIR / "fig5_4gpu_2x2_decoupling.png", 36, 86, 888, 324, name="Fig5")
    s.add_textbox(
        36, 418, 434, 88,
        [
            {"text": "① 为什么补测 Volta V100S 就能一锤定音？", "size": 10.4, "bold": True, "color": C_PURPLE, "spc_aft": 4},
            {"text": "• V100S 显存带宽高达 1134 GB/s（比 A30 还高 22%），但无 cp.async 且 L2 仅 6 MB；L4 仅 300 GB/s，却有 cp.async + 48 MB L2。\n• 结果：L1 访存核跨四代零样本全胜（V100S 83%–94% RL），证明访存合并是跨代不变量。", "size": 9.0, "color": C_NAVY, "line_pct": 122},
        ],
        fill=C_PURPLE_BG, border=C_PURPLE, rounded=True, pad_lr_pt=11, pad_tb_pt=7,
    )
    s.add_textbox(
        490, 418, 434, 88,
        [
            {"text": "② 计算融合核退化根因与 Ada L4 闭环救活", "size": 10.4, "bold": True, "color": C_TEAL, "spc_aft": 4},
            {"text": "• 全部 6 个 L2 核搬到高带宽 V100S 后全员退化（0.78×–0.88×），彻底排除“带宽不够”假说，坐实微架构流水线/L2 制约。\n• 用 v2.2 按 Ada L4 参数重新渲染经验，成功将 L2_P99 从 0.9782× 闭环救回 1.0043×（同期无经验 0 晋升）。", "size": 9.0, "color": C_NAVY, "line_pct": 122},
        ],
        fill=C_TEAL_BG, border=C_TEAL, rounded=True, pad_lr_pt=11, pad_tb_pt=7,
    )
    s.notes = [
        "全场科学含金量最高的一页！讲清楚 2×2 实验逻辑：高带宽无 cp.async 的 V100S 让全部 L2 核退化，低带宽有 cp.async 的 L4 反而让 L2_P12/P86 正迁移、且 L2_P99 经 v2.2 参数重调成功翻正。",
        "详细四卡硬件规格表与 Triton 3.2/3.5 兼容、VRAM≥22GiB 两条红线备在附录 B2。",
    ]
    slides.append(s)

    # ==========================================================================
    # MAIN SLIDE 8 / 10: Evidence 5 — Wave A Controlled 3-Arm Ablation (Fig 6)
    # ==========================================================================
    s = SlideBuilder()
    s.add_header(
        "07 · 实证五：同底座严格三臂受控消融（Wave A · 18/18）",
        "受控消融证实净卡有效，同时精准定位“过度动态注入”边界",
        "统一冻结 64 张纯 FP32 净卡库与 LOTO 协议：对比无经验 (EXP_OFF) / 轻量静态检索 (FLAT_LOTO) / 全功能动态版 (V22_LOTO)",
        "8 / 10",
        accent=C_NAVY,
    )
    s.add_image(ASSET_DIR / "fig6_waveA_3arm_ablation.png", 36, 86, 888, 326, name="Fig6")
    s.add_textbox(
        36, 420, 434, 86,
        [
            {"text": "正面验证：纯净经验显著提升稳健性与峰值", "size": 10.4, "bold": True, "color": C_CYAN, "spc_aft": 4},
            {"text": "• 轻量净卡组 FLAT_LOTO 达成 6/6 纯 Triton 通关（5/6 双门禁、最低首晋升成本 3.23M），明显超越无经验组 EXP_OFF（4/6 · 3/6）。\n• 动态版 V22_LOTO 在 LayerNorm 跑出三臂最快单核（超编译 1.54×），并在 NewGELU 上总成本最低（3.01M）。", "size": 9.0, "color": C_NAVY, "line_pct": 122},
        ],
        fill=C_CYAN_BG, border=C_CYAN, rounded=True, pad_lr_pt=11, pad_tb_pt=7,
    )
    s.add_textbox(
        490, 420, 434, 86,
        [
            {"text": "精准定界：为何 V22_LOTO 综合通过率 (4/6) 低于轻量组？", "size": 10.4, "bold": True, "color": C_AMBER, "spc_aft": 4},
            {"text": "• L2_P99 上 V22_LOTO 触发 5 次动态救援、塞入 9 张卡，引发上下文过载致 0 晋升（而 FLAT 仅用 2 张卡即通关）；L1_P48 则败于未做送测前轻量预检的低级 int.to() 报错。\n• 核心启示：硬裁判不可减，但上层经验注入必须“克制设上限”。", "size": 9.0, "color": C_NAVY, "line_pct": 122},
        ],
        fill=C_AMBER_BG, border=C_AMBER, rounded=True, pad_lr_pt=11, pad_tb_pt=7,
    )
    s.notes = [
        "这页把受控消融讲得既诚实又聚焦：不是自我否定，而是清晰区分“经验有没有用”（FLAT_LOTO 6/6 远胜 EXP_OFF 4/6，证明净卡有效）与“怎么注入最好”（无上限动态塞卡会过载，所以要给注入设上限做减法）。",
    ]
    slides.append(s)

    # ==========================================================================
    # MAIN SLIDE 9 / 10: Core Conclusions (3 Crisp Takeaways)
    # ==========================================================================
    s = SlideBuilder()
    s.add_header(
        "08 · 研究结论（Key Takeaways）",
        "回扣研究问题：面向 LLM 算子优化的三条核心科学结论",
        "全部实验均在严格纯 FP32、同卡同频与独立源码审计口径下验证可复现",
        "9 / 10",
    )

    conclusions = [
        (
            "结论一 · 可信前提",
            "先立不可作弊的裁判，再谈经验积累",
            C_RED, C_RED_BG,
            [
                "• 宽松随机评测无法抵御 LLM 的精度偷跑（INT8 走私可刷出 15.1× 假加速）。",
                "• HardGate v3.2（AST + DispatchMode + 4 分布压测）以 0 误伤精准清出 5/5 投机核，沉淀出 64 张纯 FP32 净卡底座。",
                "• 所有优胜核均经独立大模型对抗源码审计与实测频率校核（详见附录 B4）。",
            ],
        ),
        (
            "结论二 · 性能与迁移规律",
            "访存跨代通用，计算受微架构约束需重调",
            C_TEAL, C_TEAL_BG,
            [
                "• 单卡上限：严格纯 FP32 下，同家族稳居 90%–96% 带宽天花板，空闲同卡 6/6 全胜 torch.compile（最高 1.67×）。",
                "• 四代 GPU 2×2 解耦：L1 访存核跨 V100S/T4/A30/L4 零样本全胜（77%–94% RL）；L2 计算融合核受 cp.async 与 L2 容量制约而非带宽。",
                "• 硬件参数化闭环在 Ada L4 将退化 L2_P99 从 0.978× 救回 1.004×。",
            ],
        ),
        (
            "结论三 · 框架设计原则",
            "强裁判底座 + 克制精选经验，优于繁重堆砌",
            C_CYAN, C_CYAN_BG,
            [
                "• Wave A 受控消融证实：精选净卡显著提升通过率（FLAT_LOTO 6/6 vs EXP_OFF 4/6），且支持从 0 起步滚雪球自举（附录 B1）。",
                "• 但无节制的动态提示注入（5 次/9 卡）反而稀释模型对关键分块推理的注意力。",
                "• 指向清晰范式：守住刚性 HardGate 下限，对上层经验注入与编排果断做“减法”。",
            ],
        ),
    ]
    for i, (tag, headline, col, bg, bullets) in enumerate(conclusions):
        cx = 36 + i * 302
        s.add_rect(cx, 98, 284, 396, fill=C_WHITE, border=col, border_pt=1.2, rounded=True)
        s.add_rect(cx, 98, 284, 62, fill=bg, border=col, border_pt=0.75, rounded=True)
        s.add_textbox(
            cx + 12, 104, 260, 50,
            [
                {"text": tag, "size": 9.8, "bold": True, "color": col, "spc_aft": 2},
                {"text": headline, "size": 11.4, "bold": True, "color": C_NAVY, "line_pct": 115},
            ],
            pad_lr_pt=0, pad_tb_pt=0,
        )
        paras = [{"text": b, "size": 9.8, "color": C_NAVY, "spc_aft": 10, "line_pct": 130} for b in bullets]
        s.add_textbox(cx + 12, 174, 260, 308, paras, pad_lr_pt=0, pad_tb_pt=0)

    s.notes = [
        "收束全篇：用最清晰的 3 个结论直接回答第 1 页提出的核心问题——可信前提、跨卡迁移规律、以及框架简洁性原则。",
    ]
    slides.append(s)

    # ==========================================================================
    # MAIN SLIDE 10 / 10: Next Steps & Clean Finale (Dark Navy)
    # ==========================================================================
    s = SlideBuilder(bg_hex=C_NAVY)
    s.add_rect(0, 0, 960, 6, fill=C_TEAL, name="TopStripe")
    s.add_textbox(
        48, 34, 864, 36,
        [{"text": "09 · 下一步工作：强裁判加固 × 轻量化经验收敛", "size": 21.0, "bold": True, "color": C_WHITE}],
        pad_lr_pt=0,
    )
    s.add_textbox(
        48, 72, 864, 24,
        [{"text": "紧扣消融与跨卡实证暴露的具体边界，聚焦两条清晰、可落地的演进路线", "size": 11.2, "color": "94A3B8"}],
        pad_lr_pt=0,
    )

    next_lanes = [
        (
            "路线一 · Experience v2.3 轻量化收敛",
            "治理由繁致杂：给上层机制做“减法”",
            "2DD4BF",
            [
                "• 注入硬节流与去重：单题动态救援设上限（≤2 次 / 总卡 ≤4 张），根治 L2_P99 上下文稀释。",
                "• 送测前轻量预检：编译前快速拦截低级 Python/OOD 语法错，削减无效试错开销。",
                "• 极简范式帕累托验证：在同等 HardGate 约束下，正面对比“极简 1–3 轮短循环”与多轮进化，实现按算子复杂度按需升级（详见附录 B5）。",
            ],
        ),
        (
            "路线二 · HardGate v3.3 加固与多架构泛化",
            "把硬裁判焊死，把规律推向新一代硬件",
            "38BDF8",
            [
                "• 对抗边界升级：将源码审计发现的高偏移方差（Welford）、1-elem 越界读（memcheck）及 SM 锁频指纹化纳入标准门禁。",
                "• 统计置信度补齐：完成 Wave A 多随机种子复测（rep2/rep3）并扩展更多高阶 L2 融合算子。",
                "• 跨硬件生态延伸：将硬件参数化模板向 Hopper H100（TMA）及国产 NPU（Triton-Ascend 显式 UB / Cube-Vector）拓展。",
            ],
        ),
    ]
    for i, (lt, lsub, lcol, pts) in enumerate(next_lanes):
        lx = 48 + i * 444
        s.add_rect(lx, 114, 420, 294, fill=C_NAVY2, border="334155", rounded=True)
        s.add_rect(lx, 114, 420, 5, fill=lcol)
        paras = [
            {"text": lt, "size": 13.0, "bold": True, "color": lcol, "spc_aft": 4},
            {"text": lsub, "size": 9.8, "bold": True, "color": "94A3B8", "spc_aft": 12},
        ]
        for pt in pts:
            paras.append({"text": pt, "size": 10.2, "color": "E2E8F0", "spc_aft": 9, "line_pct": 128})
        s.add_textbox(lx + 16, 132, 388, 266, paras, pad_lr_pt=0)

    s.add_textbox(
        48, 426, 864, 52,
        [
            {"text": "感谢各位老师聆听，敬请批评指正！", "size": 15.0, "bold": True, "color": "5EEAD4", "align": "c", "spc_aft": 4},
            {"text": "Q&A 备份索引：B1 零经验自举 · B2 四代 GPU 完整规格与红线 · B3 代表核底层拆解 · B4 锁频破案与源码审计 · B5 极简框架反思", "size": 9.2, "color": "CBD5E1", "align": "c"},
        ],
        fill=C_NAVY2, border="0F766E", rounded=True, pad_lr_pt=12, pad_tb_pt=8, valign="ctr",
    )
    s.add_textbox(
        820, 514, 104, 18,
        [{"text": "10 / 10", "size": 8.8, "bold": True, "color": "94A3B8", "align": "r"}],
        pad_lr_pt=0, pad_tb_pt=1,
    )
    s.notes = [
        "干净利落结束主汇报（总时长约 6–8 分钟）。下面 B1–B5 只有在老师主动追问对应细节时才翻页展示。",
    ]
    slides.append(s)

    # ==========================================================================
    # BACKUP B1 / 5: L2_P99 Breakthrough & Wave 3 Zero-Prior Bootstrapping (Fig 3)
    # ==========================================================================
    s = SlideBuilder()
    s.add_header(
        "BACKUP B1 · 高难计算轨迹与零经验滚雪球自举",
        "L2_P99 纯 FP32 胜 cuBLAS，Wave 3 从 0 张卡起步 6/6 全通滚雪球",
        "回答追问：“经验库是否必须人工预置？”——系统可从完全空库在线冷启动、边解题边提纯",
        "B1 / 5",
        accent=C_AMBER,
        is_backup=True,
    )
    s.add_image(ASSET_DIR / "fig3_l2p99_and_bootstrapping.png", 36, 86, 888, 326, name="Fig3")
    s.add_textbox(
        36, 420, 434, 84,
        [
            {"text": "A. L2_P99 纯 FP32 正面超越 cuBLAS（含弱边界）", "size": 10.0, "bold": True, "color": C_NAVY, "spc_aft": 3},
            {"text": "• A30 EXP=OFF (8.18M) 0 晋升 FAIL → v2.1 1.0492×、v2.2 1.0120× / 1.0425× CLEAN FP32；L4 上 0.9782× → v2.2 [ada/l4] 1.0043×。\n• 边界：gpt-6.1-sol 1.5M 因 AST 拦截 nn.Parameter(torch.empty) 致 0 晋升，驱动 v2.3 Pre-Eval 预检。", "size": 8.6, "color": C_SLATE, "line_pct": 118},
        ],
        fill=C_WHITE, border=C_BORDER, rounded=True, pad_lr_pt=10, pad_tb_pt=6,
    )
    s.add_textbox(
        490, 420, 434, 84,
        [
            {"text": "B. Wave 3 零先验冷启动：从 0 张卡滚雪球至 14 张净卡", "size": 10.0, "bold": True, "color": C_TEAL, "spc_aft": 3},
            {"text": "• 沿 R1(L1_P47) → R6(L1_P53) 连续演化：6/6 全部通过，稳居 87.5%–92.8% HBM Roofline。\n• 3-Gate 净卡库从 4→4→9→9→12→14 张增长；首次合法晋升 Token 从 R1 4.44M 降至 R3 1.42M（-68.0%，注：R1/R3 为不同题观测）。", "size": 8.6, "color": C_SLATE, "line_pct": 118},
        ],
        fill=C_TEAL_BG, border=C_TEAL, rounded=True, pad_lr_pt=10, pad_tb_pt=6,
    )
    s.notes = ["备用页 B1：当老师追问经验库冷启动或 L2_P99 详细对照组数据时展示。"]
    slides.append(s)

    # ==========================================================================
    # BACKUP B2 / 5: Complete 4-GPU Hardware Matrix & 2 System Redlines
    # ==========================================================================
    s = SlideBuilder()
    s.add_header(
        "BACKUP B2 · 四代 GPU 完整规格矩阵与两条系统红线",
        "覆盖 4 代架构 × 19+ 实测核：完整数据对照与编译器/显存部署边界",
        "统一纯 FP32 + HardGate v3.2 校验（V100S 14/14 编译通过核 100% 数值正确，0 运行期 Bug）",
        "B2 / 5",
        accent=C_AMBER,
        is_backup=True,
    )
    t_rows = [
        [{"text": "维度 / 算子"}, {"text": "Volta V100S\n(SM 7.0 · 华为云)"}, {"text": "Turing T4\n(SM 7.5 · Colab)"}, {"text": "Ampere A30\n(SM 8.0 · 主力)"}, {"text": "Ada L4\n(SM 8.9 · Colab)"}],
        [{"text": "核心硬件规格", "bold": True}, {"text": "80 SM · 1134 GB/s\n16.4T · L2 6MB · 无cp.async", "align": "c", "size": 8.2}, {"text": "40 SM · 320 GB/s\n8.1T · L2 4MB · 无cp.async", "align": "c", "size": 8.2}, {"text": "56 SM · 933 GB/s\n10.3T · L2 24MB · 有cp.async", "align": "c", "size": 8.2}, {"text": "58 SM · 300 GB/s\n30.3T · L2 48MB · 有cp.async", "align": "c", "size": 8.2}],
        [{"text": "L1_P47 / P48 / P49\n(大张量归约)", "bold": True}, {"text": "1.19× / 1.16× / 1.15×\n(91.1%–94.2% RL)", "align": "c", "color": C_TEAL, "bold": True}, {"text": "1.23× / 1.14×* / 1.14×\n(*P48 触发 T4 OOM)", "align": "c"}, {"text": "1.11× / 1.10× / 1.36×\n(90%–96.2% RL)", "align": "c"}, {"text": "1.17× / 1.13× / 1.13×\n(80.6%–85.2% RL)", "align": "c"}],
        [{"text": "L1_P88 / P44 / P98\n(激活/池化/KLDiv)", "bold": True}, {"text": "8.26× / 3.63× / 5.43×\n(83.2%–89.9% RL)", "align": "c", "color": C_TEAL, "bold": True}, {"text": "P40 2.48×\n(仅测子集)", "align": "c"}, {"text": "8.92× / 6.65× / 5.73×\n(v2.2 均 4/4 CLEAN)", "align": "c"}, {"text": "P44 v2.2 1.32× > v2.1 1.30×\nP98 v2.2 5.91× > v2.1 5.82×", "align": "c", "color": C_TEAL}],
        [{"text": "L2_P12 / L2_P86\n(GEMM + 逐元素尾融合)", "bold": True}, {"text": "0.883× / 0.813×\n(跨微架构全退化)", "align": "c", "color": C_RED, "bold": True, "bg": C_RED_BG}, {"text": "—", "align": "c"}, {"text": "1.034× / 1.004×\n(4/4 CLEAN)", "align": "c"}, {"text": "1.061× / 1.037×\n(同代流水线正向迁移!)", "align": "c", "color": C_TEAL, "bold": True, "bg": C_TEAL_BG}],
        [{"text": "L2_P99 零样本\n(GEMM+GELU+SM)", "bold": True}, {"text": "A30核 0.789–0.870×\nL4原生核 0.775×", "align": "c", "color": C_RED, "bold": True, "bg": C_RED_BG}, {"text": "0.8047×\n(4MB L2 剧烈退化)", "align": "c", "color": C_RED, "bold": True, "bg": C_RED_BG}, {"text": "原生最优 1.0492×\n(纯 FP32 胜 cuBLAS)", "align": "c", "bold": True}, {"text": "4 核全退化\n0.868× ~ 0.991×", "align": "c", "color": C_RED, "bold": True, "bg": C_RED_BG}],
        [{"text": "L2_P99 目标卡闭环", "bold": True, "color": C_TEAL, "bg": C_TEAL_BG}, {"text": "零样本诊断完结\n(未做 V100S 闭环搜)", "align": "c", "bg": C_TEAL_BG}, {"text": "0 晋升\n(受限 L2 与算力)", "align": "c", "bg": C_TEAL_BG}, {"text": "v2.1/v2.2/FLAT\n多组胜出 cuBLAS", "align": "c", "bg": C_TEAL_BG}, {"text": "v2.2 [ada/l4] 1.0043×\n(同期 OFF 0 晋升)", "align": "c", "color": C_TEAL, "bold": True, "bg": C_TEAL_BG}],
    ]
    s.add_table(36, 88, [138, 188, 168, 190, 204], [28, 38, 42, 42, 38, 40, 38], t_rows, name="FourGPUTable")
    s.add_textbox(
        36, 366, 434, 134,
        [
            {"text": "系统红线 ①：跨代编译器前向兼容边界（Volta SM 7.0）", "size": 10.5, "bold": True, "color": C_PURPLE, "spc_aft": 4},
            {"text": "• PyTorch 2.7+ 弃用 SM 7.0 原生 SASS，在 V100S 锁定 PyTorch 2.6.0+cu124 + Triton 3.2.0 完成 19 核全测。\n• 19 核中 5 例仅因使用 Triton 3.5+ 新语法在编译期报错；其余 14/14 编译通过核 100% 数值正确，零运行期 Bug。", "size": 9.1, "color": C_SLATE, "line_pct": 120},
        ],
        fill=C_PURPLE_BG, border=C_PURPLE, rounded=True, pad_lr_pt=11, pad_tb_pt=8,
    )
    s.add_textbox(
        490, 366, 434, 134,
        [
            {"text": "系统红线 ②：大张量跨卡调度显存门槛（VRAM ≥ 22 GiB）", "size": 10.5, "bold": True, "color": C_AMBER, "spc_aft": 4},
            {"text": "• 16 GiB T4 在校验 L1_P48 / L1_P51 时双 8 GiB 张量需 >14.56 GiB 运行期显存触发 OOM；24 GiB A30/L4 及 32 GiB V100S 全部通行。\n• L4 扩展对比验证 v2.2 零样本核质量略胜 v2.1（P44 1.32× vs 1.30×；P98 5.91× vs 5.82×）。", "size": 9.1, "color": C_SLATE, "line_pct": 120},
        ],
        fill=C_AMBER_BG, border=C_AMBER, rounded=True, pad_lr_pt=11, pad_tb_pt=8,
    )
    s.notes = ["备用页 B2：查四代卡精确硬件规格与部署红线。"]
    slides.append(s)

    # ==========================================================================
    # BACKUP B3 / 5: Flagship Triton Kernel Anatomy
    # ==========================================================================
    s = SlideBuilder()
    s.add_header(
        "BACKUP B3 · 代表性优胜 Triton 核底层原理拆解",
        "硬件微观机制：为什么这些进化核能大幅击败通用编译器 Inductor？",
        "回答追问：“你的核在 SM、L2、寄存器和字节层到底优化了什么？”",
        "B3 / 5",
        accent=C_AMBER,
        is_backup=True,
    )
    kernels = [
        (
            "核 1：L1_P40 LayerNorm (V22_LOTO)",
            "1.04 ms | 1.544× vs compile | ~827.5 GB/s",
            C_TEAL, C_TEAL_BG,
            [
                "• 痛点：(16,64,256,256) 仅 16 行 × 419 万元素/行 (16 MB/行)，原路径仅起 16 CTA 让 40/56 SM 空转。",
                "• 刻意拆三阶段而非硬融：",
                "  1) Pass1：TILE=8192 起 8,192 CTA 吃满全卡 SM。",
                "  2) Pass2：16 CTA 用 FP64 归并均值/方差（零开销）。",
                "  3) Pass3：倒序遍历 chunk 直接命中残留在 24MB L2 的尾块 + RPI=4 寄存器复用 32MB 仿射参数。",
            ],
        ),
        (
            "核 2：L1_P88 NewGELU (V22_LOTO)",
            "0.641 ms | 9.00× Eager | 89.8% Roofline",
            C_CYAN, C_CYAN_BG,
            [
                "• 痛点：(8192,8192) 单张量 256 MiB；Eager 发射 8 个独立核，DRAM 总流量 ≥ 4.29 GB。",
                "• 单遍融合压降 8× 流量：中间值驻留寄存器，1 读 1 写仅 536.9 MB，实测带宽 837.5 GB/s。",
                "• 三大细节：exp2 硬件 SFU 改写且指数 ≤0 防 NaN；满块无掩码 128-bit 向量加载；_collapse() + int64 偏移经独立审计 0 Bug。",
            ],
        ),
        (
            "核 3：L2_P99 GEMM+GELU+Softmax",
            "22.22 ms (930MHz) | 1.004× compile | 92.8% 实频",
            C_PURPLE, C_PURPLE_BG,
            [
                "• 难度：禁 aten.mm / cuBLAS、禁 INT8 / TF32，纯 FP32 正面胜 cuBLAS+epilogue。",
                "• 优化机制：先转置小激活矩阵，再围绕目标卡 SM/L2 融合矩阵乘、GELU 与 Softmax 局部统计，配合 cp.async 多级流水与缓存驱逐提示。",
                "• 跨卡印证：搬到无 cp.async 的 V100S 跌至 0.79–0.87×，必须按目标卡重搜。",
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
        paras = [{"text": pt, "size": 9.6, "color": C_NAVY, "spc_aft": 8.5, "line_pct": 126} for pt in pts]
        s.add_textbox(kx + 8, 148, 272, 346, paras, pad_lr_pt=4, pad_tb_pt=3)
    s.notes = ["备用页 B3：体系结构/编译器专家追问代码微观优化时直接展示。"]
    slides.append(s)

    # ==========================================================================
    # BACKUP B4 / 5: A30 Clock-Lock Diagnostic & GPT-6.2-Sol Adversarial Audit
    # ==========================================================================
    s = SlideBuilder()
    s.add_header(
        "BACKUP B4 · 工程严谨度双自查：A30 锁频破案 × 独立对抗源码审计",
        "主动排查硬件锁频分母偏移，并以独立大模型逐行审计确认 0 作弊",
        "回答追问：“怎么保证你们的加速比不是硬件环境波动或代码取巧刷出来的？”",
        "B4 / 5",
        accent=C_AMBER,
        is_backup=True,
    )
    s.add_image(ASSET_DIR / "fig8_clock_lock_diag.png", 36, 88, 456, 306, name="Fig8")
    s.add_textbox(
        36, 402, 456, 100,
        [
            {"text": "锁频破案：统一解释跨卡 Eager 分母波动", "size": 10.0, "bold": True, "color": C_RED, "spc_aft": 3},
            {"text": "• 实测 A30 GPU 0/1/3 满载锁死 930 MHz，仅 GPU 2 睿频 1440 MHz (1.548×)，四卡 HBM 同为 1215 MHz。\n• 因此访存受限 Triton 核四卡耗时不变，而计算敏感 Eager 在锁频卡慢 1.37–1.48×：满频口径下 L1_P40≈10.3×、L1_P44≈4.9×；L2_P99 在 GPU 0 实频算力利用已达 92.8%！", "size": 8.5, "color": C_NAVY, "line_pct": 116},
        ],
        fill=C_RED_BG, border=C_RED, rounded=True, pad_lr_pt=10, pad_tb_pt=6,
    )
    s.add_textbox(
        508, 88, 416, 48,
        [
            {"text": "独立对抗源码审计（GPT-6.2-Sol · High Reasoning）", "size": 10.8, "bold": True, "color": C_NAVY, "spc_aft": 2},
            {"text": "Wave A 全部 6 个高倍速核逐行对抗审查：0 作弊 · 0 违物理光速", "size": 9.0, "bold": True, "color": C_TEAL},
        ],
        fill=C_TEAL_BG, border=C_TEAL, rounded=True, pad_lr_pt=10, pad_tb_pt=6,
    )
    t_audit = [
        [{"text": "审计对象"}, {"text": "作弊 / 光速"}, {"text": "挖出的极端工程边界（纳入 HG v3.3）"}],
        [{"text": "L1_P88\nV22_LOTO", "bold": True, "color": C_TEAL, "bg": C_TEAL_BG}, {"text": "0 作弊\n0 Bug!", "align": "c", "color": C_TEAL, "bold": True, "bg": C_TEAL_BG}, {"text": "连高秩非连续与大 Grid 均完全稳健，最优实现。", "bg": C_TEAL_BG}],
        [{"text": "L1_P40\nV22_LOTO", "bold": True}, {"text": "0 作弊\n真实带宽", "align": "c"}, {"text": "E[x²]-E[x]² 遇高偏移低方差 (9999/10001) 退化 → 改 Welford。"}],
        [{"text": "L1_P44\nV22 / FLAT", "bold": True}, {"text": "0 作弊\n真实带宽", "align": "c"}, {"text": "len=515 存在 1-elem 越界读；2^30 脉冲在 cumsum 差分下精度衰减。"}],
        [{"text": "L1_P88\nFLAT / OFF", "bold": True}, {"text": "0 作弊\n真实带宽", "align": "c"}, {"text": "FLAT 在 (2,65536).T 撞 grid.y>65535；OFF 在 9D 反转有边界问题。"}],
        [{"text": "评测脚本\n细节核查", "bold": True, "color": C_AMBER, "bg": C_AMBER_BG}, {"text": "注释校准", "align": "c", "color": C_AMBER, "bg": C_AMBER_BG}, {"text": "实码为 64 MiB L2 Flush（> A30 24 MiB / L4 48 MiB），已修正旧注释笔误。", "bg": C_AMBER_BG}],
    ]
    s.add_table(508, 146, [74, 68, 274], [26, 46, 54, 56, 56, 46], t_audit, name="AuditTable")
    s.add_textbox(
        508, 438, 416, 64,
        [
            {"text": "结论：主结果 100% 真实可信，极端边界已闭环建档", "size": 9.8, "bold": True, "color": C_NAVY, "spc_aft": 2},
            {"text": "主汇报对标 torch.compile 均采用同卡同频（GPU 0）彻底消除锁频偏差；4 项极端边界已全部排入 HardGate v3.3。", "size": 8.6, "color": C_SLATE, "line_pct": 116},
        ],
        fill=C_WHITE, border=C_BORDER, rounded=True, pad_lr_pt=10, pad_tb_pt=6,
    )
    s.notes = ["备用页 B4：主动展示硬件锁频自查和独立大模型源码对抗审计。"]
    slides.append(s)

    # ==========================================================================
    # BACKUP B5 / 5: Direct vs AKA 2x2 & Minimalist Framework Reflection
    # ==========================================================================
    s = SlideBuilder()
    s.add_header(
        "BACKUP B5 · 方法论延伸：Direct vs. AKA 2×2 与“极简框架”假说",
        "回溯早期轻量基线：强模型时代，“强裁判 + 极简短循环”或具更高性价比",
        "回答追问：“多轮 Agent 烧数百万 Token 到底划不划算？为什么下一步要做减法？”",
        "B5 / 5",
        accent=C_AMBER,
        is_backup=True,
    )
    t_retro = [
        [{"text": "象限"}, {"text": "框架 × 模型 (L1_P47/48/49)"}, {"text": "Token 消耗"}, {"text": "严格盲测 / V1 泛化"}, {"text": "关键诊断"}],
        [{"text": "Q1", "bold": True}, {"text": "Starmind (AKA) × deepseek"}, {"text": "8.58–12.22M/题"}, {"text": "0/9 PASS (FAIL)", "color": C_RED, "bold": True}, {"text": "无门禁时 7/9 含 PyTorch 回退"}],
        [{"text": "Q2", "bold": True}, {"text": "Direct (rounds6) × deepseek"}, {"text": "121k–199k/题"}, {"text": "3/3 PASS (18/18)"}, {"text": "确定性短循环十万级 Token 稳过盲测"}],
        [{"text": "Q3", "bold": True, "color": C_TEAL, "bg": C_TEAL_BG}, {"text": "Direct (full-v2) × gpt-6.1-sol", "bg": C_TEAL_BG}, {"text": "均 134,093", "bold": True, "color": C_TEAL, "bg": C_TEAL_BG}, {"text": "3/3 PASS · V1 27/36", "bg": C_TEAL_BG}, {"text": "仅 134k 跑 ~838 GB/s，短板在泛化", "bg": C_TEAL_BG}],
        [{"text": "Q4", "bold": True, "color": C_RED, "bg": C_RED_BG}, {"text": "Starmind (off) × gpt-6.1-sol", "bg": C_RED_BG}, {"text": "合计 4,607,589", "color": C_RED, "bold": True, "bg": C_RED_BG}, {"text": "0/3 晋升 (FAIL)", "color": C_RED, "bold": True, "bg": C_RED_BG}, {"text": "无门禁贵 11.45× 却零合法晋升", "bg": C_RED_BG}],
        [{"text": "Step 2b", "bold": True}, {"text": "Starmind+HG v2 × gpt-6.1-sol"}, {"text": "合计 1,847,094"}, {"text": "3/3 PASS · V1 34/36", "bold": True, "color": C_TEAL}, {"text": "加硬门禁逆转且泛化反超 Direct"}],
    ]
    s.add_table(36, 90, [58, 166, 96, 114, 210], [26, 29, 29, 31, 31, 31], t_retro, name="RetroTable")
    s.add_textbox(
        694, 90, 230, 177,
        [
            {"text": "核心启示：10×–30× 成本剪刀差", "size": 10.6, "bold": True, "color": C_NAVY, "spc_aft": 6},
            {"text": "• 早期因 Step 2b 泛化反超（34/36 vs 27/36）并轨至多轮底座，后续均在底座内做消融。\n• 结合 Wave A 中静态 FLAT 胜过重动态 V22，常规算子未必需耗 6–7M Token。", "size": 9.0, "color": C_SLATE, "line_pct": 122},
        ],
        fill=C_ROW_ALT, border=C_NAVY2, rounded=True, pad_lr_pt=10, pad_tb_pt=8,
    )
    s.add_textbox(
        36, 286, 888, 210,
        [
            {"text": "下一代架构假设：强裁判（HardGate v3.2/3.3）+ 按需升级极简框架（Complexity-Gated Escalation）", "size": 11.5, "bold": True, "color": "5EEAD4", "spc_aft": 8},
            {"text": "1. 常规算子极速收口：用不可作弊的 HardGate 搭配 1–3 轮确定性极简短循环 + 1–2 张精选净卡，冲击十万级 Token 帕累托最优。", "size": 10.0, "color": "F1F5F9", "spc_aft": 8, "line_pct": 126},
            {"text": "2. 硬骨头算子按需升级：仅当遭遇 L2_P99 这类纯 FP32 复杂融合性能平台期时，才唤醒带上限节流的定向探索与硬件参数化重调。", "size": 10.0, "color": "F1F5F9", "spc_aft": 8, "line_pct": 126},
            {"text": "3. 下一步 M5 正面对照：在完全相同的 HardGate 合同下，系统测绘 Direct+HardGate 与 Experience v2.3 的成本-通过率前沿曲线。", "size": 10.0, "color": "FBBF24", "bold": True, "line_pct": 126},
        ],
        fill=C_NAVY, border=C_TEAL, border_pt=1.5, rounded=True, pad_lr_pt=14, pad_tb_pt=12,
    )
    s.notes = ["备用页 B5：回答有关 Token 成本、为何不做纯 Direct 或下一步范式收敛的深度追问。"]
    slides.append(s)

    assert len(slides) == MAIN_PAGES + BACKUP_PAGES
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
            '<dc:title>面向 LLM 自动生成 GPU 算子的可信经验迁移研究（聚焦精简汇报）</dc:title>'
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
