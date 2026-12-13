"""Build the 5-minute, 16:9 PPTX from the generated figures.

    python -m scripts.make_ppt

Output: S2D_5min_ppt.pptx
"""

from __future__ import annotations

from pathlib import Path

from PIL import Image
from pptx import Presentation
from pptx.dml.color import RGBColor
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.oxml.ns import qn
from pptx.util import Inches, Pt

REPO_ROOT = Path(__file__).resolve().parents[1]
FIG = REPO_ROOT / "figures"
OUT = REPO_ROOT / "S2D_5min_ppt.pptx"

INK = RGBColor(0x19, 0x19, 0x19)
INK2 = RGBColor(0x66, 0x66, 0x66)
BLUE = RGBColor(0x25, 0x7D, 0xE0)
DARK = RGBColor(0x0E, 0x3D, 0x7E)
ORANGE = RGBColor(0xF4, 0x72, 0x30)
AQUA = RGBColor(0x00, 0xB8, 0x94)
RED = RGBColor(0xDC, 0x3C, 0x3D)
LIGHT = RGBColor(0xF5, 0xF5, 0xF2)
GRID = RGBColor(0xE7, 0xE7, 0xE7)
WHITE = RGBColor(0xFF, 0xFF, 0xFF)
FONT = "Microsoft YaHei"


def set_font(run, size, bold=False, color=INK, font=FONT):
    run.font.name = font
    run.font.size = Pt(size)
    run.font.bold = bold
    run.font.color.rgb = color
    rpr = run._r.get_or_add_rPr()
    ea = rpr.find(qn("a:ea"))
    if ea is None:
        ea = rpr.makeelement(qn("a:ea"), {})
        latin = rpr.find(qn("a:latin"))
        if latin is not None:
            latin.addnext(ea)
        else:
            rpr.append(ea)
    ea.set("typeface", font)


def add_text(slide, text, left, top, width, height, size=16, bold=False,
             color=INK, align=PP_ALIGN.LEFT, anchor=MSO_ANCHOR.TOP,
             line_spacing=1.15):
    box = slide.shapes.add_textbox(
        Inches(left), Inches(top), Inches(width), Inches(height))
    tf = box.text_frame
    tf.word_wrap = True
    tf.vertical_anchor = anchor
    tf.margin_left = 0
    tf.margin_right = 0
    tf.margin_top = 0
    tf.margin_bottom = 0
    for i, line in enumerate(str(text).split("\n")):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.alignment = align
        p.line_spacing = line_spacing
        run = p.add_run()
        run.text = line
        set_font(run, size, bold, color)
    return box


def add_bullets(slide, items, left, top, width, height, size=15,
                color=INK, bullet_color=BLUE, line_spacing=1.2,
                space_after=7):
    box = slide.shapes.add_textbox(
        Inches(left), Inches(top), Inches(width), Inches(height))
    tf = box.text_frame
    tf.word_wrap = True
    tf.margin_left = 0
    tf.margin_right = 0
    tf.margin_top = 0
    tf.margin_bottom = 0
    for i, item in enumerate(items):
        p = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
        p.line_spacing = line_spacing
        p.space_after = Pt(space_after)
        r1 = p.add_run()
        r1.text = "• "
        set_font(r1, size, True, bullet_color)
        r2 = p.add_run()
        r2.text = item
        set_font(r2, size, False, color)
    return box


def add_chip(slide, text, left, top, width, height, fill=LIGHT,
             color=INK, size=12, bold=False):
    shape = slide.shapes.add_shape(
        MSO_SHAPE.ROUNDED_RECTANGLE, Inches(left), Inches(top),
        Inches(width), Inches(height))
    shape.fill.solid()
    shape.fill.fore_color.rgb = fill
    shape.line.fill.background()
    shape.shadow.inherit = False
    tf = shape.text_frame
    tf.word_wrap = True
    tf.vertical_anchor = MSO_ANCHOR.MIDDLE
    tf.margin_left = Inches(0.08)
    tf.margin_right = Inches(0.08)
    tf.margin_top = 0
    tf.margin_bottom = 0
    p = tf.paragraphs[0]
    p.alignment = PP_ALIGN.CENTER
    run = p.add_run()
    run.text = text
    set_font(run, size, bold, color)


def add_title(slide, title, number=None, backup=False):
    add_text(slide, title, 0.55, 0.30, 12.2, 0.72, size=26, bold=True)
    bar = slide.shapes.add_shape(
        MSO_SHAPE.RECTANGLE, Inches(0.55), Inches(1.03),
        Inches(1.15), Inches(0.055))
    bar.fill.solid()
    bar.fill.fore_color.rgb = BLUE
    bar.line.fill.background()
    bar.shadow.inherit = False
    if backup:
        add_chip(slide, "BACKUP", 11.55, 0.30, 1.2, 0.38,
                 fill=GRID, color=INK2, size=9, bold=True)
    if number is not None:
        add_text(slide, str(number), 12.55, 7.10, 0.5, 0.25,
                 size=9, color=INK2, align=PP_ALIGN.RIGHT)


def add_footer(slide):
    add_text(slide, "稀疏深度补全 · 5 min", 0.55, 7.12, 4.5, 0.22,
             size=8.5, color=INK2)


def add_picture_fit(slide, path, left, top, max_w, max_h):
    path = Path(path)
    if not path.is_file():
        return None
    with Image.open(path) as im:
        w, h = im.size
    scale = min(max_w / w, max_h / h)
    width = w * scale
    height = h * scale
    x = left + (max_w - width) / 2.0
    y = top + (max_h - height) / 2.0
    return slide.shapes.add_picture(
        str(path), Inches(x), Inches(y), Inches(width), Inches(height))


def add_table(slide, data, left, top, width, height, col_widths=None,
              font_size=12, header=True, bold_rows=()):
    rows, cols = len(data), len(data[0])
    shape = slide.shapes.add_table(
        rows, cols, Inches(left), Inches(top), Inches(width), Inches(height))
    table = shape.table
    if col_widths:
        total = sum(col_widths)
        for i, cw in enumerate(col_widths):
            table.columns[i].width = Inches(width * cw / total)
    for r, row in enumerate(data):
        table.rows[r].height = Inches(height / rows)
        for c, value in enumerate(row):
            cell = table.cell(r, c)
            cell.text = str(value)
            cell.margin_left = Inches(0.08)
            cell.margin_right = Inches(0.08)
            cell.margin_top = Inches(0.02)
            cell.margin_bottom = Inches(0.02)
            cell.vertical_anchor = MSO_ANCHOR.MIDDLE
            if header and r == 0:
                cell.fill.solid()
                cell.fill.fore_color.rgb = BLUE
                color, bold = WHITE, True
            else:
                cell.fill.solid()
                cell.fill.fore_color.rgb = WHITE if r % 2 else LIGHT
                color, bold = INK, (r in bold_rows)
            p = cell.text_frame.paragraphs[0]
            p.alignment = PP_ALIGN.CENTER
            for run in p.runs:
                set_font(run, font_size, bold, color)
    return table


def notes(slide, text):
    slide.notes_slide.notes_text_frame.text = text


def build():
    prs = Presentation()
    prs.slide_width = Inches(13.333)
    prs.slide_height = Inches(7.5)
    blank = prs.slide_layouts[6]

    # ------------------------------------------------------------------ S1
    s = prs.slides.add_slide(blank)
    accent = s.shapes.add_shape(
        MSO_SHAPE.RECTANGLE, 0, 0, Inches(0.18), Inches(7.5))
    accent.fill.solid()
    accent.fill.fore_color.rgb = BLUE
    accent.line.fill.background()
    add_text(s, "稀疏深度补全", 0.85, 1.35, 7.0, 0.9, size=44, bold=True)
    add_text(s, "从 baseline 复现到 A+B+C + lr=0.02", 0.85, 2.35, 7.5, 0.6,
             size=24, color=INK)
    add_text(s, "NYU Depth V2 · 500 sparse points · ResNet50 + UpProj",
             0.85, 3.10, 7.5, 0.4, size=13, color=INK2)
    add_text(s, "0.1872 → 0.1336", 0.85, 4.30, 7.0, 0.9, size=40, bold=True,
             color=DARK)
    add_text(s, "image RMSE · −28.6%", 0.85, 5.30, 6.0, 0.4, size=18,
             bold=True, color=ORANGE)
    add_picture_fit(s, FIG / "ppt" / "task_panel.png", 7.35, 1.55, 5.4, 1.05)
    add_text(s, "计算机视觉 · 期末项目 · 2026-12", 0.85, 6.85, 6.0, 0.3,
             size=9, color=INK2)
    notes(s, "开场：这次工作做的是 RGB + 500 个稀疏深度点恢复稠密深度。"
             "最终方案把 image RMSE 从 baseline 的 0.1872 降到 0.1336，降了 28.6%。")

    # ------------------------------------------------------------------ S2
    s = prs.slides.add_slide(blank)
    add_title(s, "任务：500 个稀疏点 → 稠密深度", 2)
    add_footer(s)
    add_picture_fit(s, FIG / "ppt" / "task_panel.png", 0.55, 1.30, 12.2, 2.35)
    add_bullets(s, [
        "输入：RGB + 500 个稀疏深度点（覆盖 <1% 像素）",
        "输出：228×304 稠密深度；NYU val 654 张",
        "主指标：image RMSE（每图先算再平均）；辅以 AbsRel / δ1",
        "难点：物体边界、无纹理区域、稀疏点分布",
    ], 0.65, 3.95, 12.0, 2.0, size=16)
    add_chip(s, "image RMSE 越低越好 · δ1 越高越好", 0.65, 6.25, 4.6, 0.42,
             fill=LIGHT, color=INK2, size=11)
    notes(s, "输入只有 500 个稀疏点，覆盖不到 1% 的像素。真正的难点是物体边界、"
             "白墙/桌面这类无纹理区域，以及稀疏点怎么放。")

    # ------------------------------------------------------------------ S3
    s = prs.slides.add_slide(blank)
    add_title(s, "方法：baseline + 三个改动", 3)
    add_footer(s)
    add_picture_fit(s, FIG / "ppt" / "architecture.png", 0.45, 1.15, 12.4, 5.25)
    add_text(s, "A 训练侧  ·  B 输入侧  ·  C 结构侧  ·  lr 0.01→0.02",
             0.55, 6.62, 12.0, 0.35, size=11.5, color=INK2)
    notes(s, "基线是 ResNet50 + UpProj，没有 skip。三个改动：A 去掉过强的增广，"
             "B 把无效深度换成 sparse 处理，C 加编码器到解码器的 skips；"
             "最后把学习率从 0.01 提到 0.02。A 是训练侧、B 是输入侧、C 是结构侧。")

    # ------------------------------------------------------------------ S4
    s = prs.slides.add_slide(blank)
    add_title(s, "主结果：RMSE 0.1872 → 0.1336（−28.6%）", 4)
    add_footer(s)
    add_picture_fit(s, FIG / "ppt" / "baseline_vs_final.png",
                    0.45, 1.30, 6.3, 4.45)
    add_table(s, [
        ["配置", "RMSE", "AbsRel", "δ1"],
        ["baseline lr=0.01", "0.1872", "0.0410", "0.9818"],
        ["baseline lr=0.02", "0.1734", "0.0362", "0.9851"],
        ["A+B+C lr=0.02", "0.1336", "0.0242", "0.9908"],
    ], 7.05, 1.38, 5.75, 2.15, col_widths=[2.4, 1.0, 1.0, 1.0],
        font_size=12, bold_rows=(3,))
    add_chip(s, "−28.6% vs baseline lr=0.01", 7.05, 3.85, 5.75, 0.48,
             fill=ORANGE, color=WHITE, size=12.5, bold=True)
    add_chip(s, "−22.9% vs baseline lr=0.02", 7.05, 4.43, 5.75, 0.48,
             fill=LIGHT, color=INK, size=12.5)
    add_chip(s, "3 seeds · best evaluate 0.1331", 7.05, 5.01, 5.75, 0.42,
             fill=LIGHT, color=INK2, size=10.5)
    add_text(s, "P3 复现 20/50/200 点与论文差 +2.1% / +2.1% / −3.7%",
             7.05, 5.65, 5.8, 0.35, size=10, color=INK2)
    notes(s, "主结果：最终 RMSE 0.1336，比 lr=0.01 的 baseline 降 28.6%，"
             "比 lr=0.02 的 baseline 降 22.9%，δ1 从 0.9818 提到 0.9908。"
             "三个 seed 的标准差只有 0.0010。论文协议 20/50/200 点也在 2% 到 4% 内。")

    # ------------------------------------------------------------------ S5
    s = prs.slides.add_slide(blank)
    add_title(s, "单因子消融：只有 skips 稳定有效", 5)
    add_footer(s)
    add_picture_fit(s, FIG / "ablation" / "forest_single_factor.png",
                    0.70, 1.08, 11.9, 6.05)
    notes(s, "单因子看，skips 是最大且稳定的收益，−10.4%；去掉增广也有 −5.7%。"
             "grid 看起来最好，但它约 713 点，不是严格 500，不能直接比。"
             "sparse 单独用均值 +68.8%，但三个 seed 是 0.173、0.577、0.198，"
             "会崩，所以不能单独用。上采样四种差异都在噪声内，我们保留 UpProj。")

    # ------------------------------------------------------------------ S6
    s = prs.slides.add_slide(blank)
    add_title(s, "组合与 seed 稳定性：C 让 B 稳定；lr=0.02 再降 8%", 6)
    add_footer(s)
    add_picture_fit(s, FIG / "ablation" / "seed_spread.png",
                    0.35, 1.10, 7.90, 4.20)
    add_table(s, [
        ["配置", "RMSE"],
        ["baseline", "0.1872"],
        ["A+C", "0.1563"],
        ["B+C", "0.1511"],
        ["A+B+C lr=.01", "0.1450"],
        ["A+B+C lr=.02", "0.1336"],
    ], 8.45, 1.15, 4.35, 2.60, col_widths=[2.7, 1.2],
        font_size=11.0, bold_rows=(5,))
    chips = [
        "lr .005 → 0.1677",
        "lr .01 → 0.1450",
        "lr .02 → 0.1336",
        "batch 16 → 0.1664",
        "20 epoch → 0.1446",
    ]
    for i, text in enumerate(chips):
        add_chip(s, text, 0.45 + i * 2.48, 5.45, 2.35, 0.52,
                 fill=LIGHT, color=INK, size=10.5,
                 bold=(i == 2))
    add_text(s, "最终：A+B+C · lr=0.02 · batch 8 · 15 epoch · 500 points",
             0.55, 6.10, 12.2, 0.40, size=17, bold=True, color=DARK)
    add_text(s, "batch 16 更差；20 epoch 无收益；15 epoch 足够。",
             0.55, 6.58, 12.2, 0.30, size=10.5, color=INK2)
    notes(s, "这张图每个点是一个 seed。baseline、A、C 都很稳；B 和 A+B 的崩溃 "
             "seed 很清楚（0.577 / 0.586）。把 C 加上后，A+C、B+C、A+B+C "
             "都回到 0.15 左右。最后只改学习率到 0.02，再降到 0.1336。"
             "batch 16 和 20 epoch 都没有收益，所以最终配置是 A+B+C、lr=0.02、"
             "batch 8、15 epoch、500 点。")

    # ------------------------------------------------------------------ S7
    s = prs.slides.add_slide(blank)
    add_title(s, "边界：4× 误差、尾部主导，轻量方法修不动", 7)
    add_footer(s)
    add_picture_fit(s, FIG / "analysis" / "stratified_boundary_texture.png",
                    0.40, 1.18, 6.35, 4.05)
    add_picture_fit(s, FIG / "analysis" / "error_tail.png",
                    6.95, 1.18, 5.95, 2.30)
    add_bullets(s, [
        "top 10% 梯度 RMSE 0.395 vs 0.100（3.94×）",
        "threshold 0.5：boundary/flat 4.10×，边界仅 8.2% 像素",
        "边界贡献 ~60% 平方误差；top 5% 边界像素贡献 63%",
        "61.6% 边界像素 |err| > 0.1 m",
        "E1–E5 全部 <2%；E1 flat +7.1%（vs control）→ 拒绝",
    ], 6.95, 3.70, 5.95, 2.9, size=12.5)
    notes(s, "剩下的主要问题是边界。top 10% 梯度区域的 RMSE 是其余区域的 3.94 倍；"
             "边界只占 8% 像素，却贡献约 60% 的平方误差，误差由 top 5% 尾部主导。"
             "我们试了 guided filter、边界加权 loss、BerHu、top-k、edge head、"
             "CSPN-lite，boundary 改善都不到 2%，E1 还让 flat 变差 7%，所以都拒了。"
             "边界不是简单后处理或小损失权重能修的。")

    # ------------------------------------------------------------------ S8
    s = prs.slides.add_slide(blank)
    add_title(s, "定性 & 结论：边界仍糊，是下一步", 8)
    add_footer(s)
    add_picture_fit(s, FIG / "ppt" / "qualitative_342.png",
                    0.40, 1.15, 6.25, 4.75)
    add_text(s, "结论", 7.0, 1.15, 5.8, 0.4, size=17, bold=True, color=BLUE)
    add_bullets(s, [
        "RMSE 0.1872 → 0.1336（−28.6%）；AbsRel 0.0410 → 0.0242；δ1 0.9818 → 0.9908",
        "A+B+C + lr=0.02 稳定最优；3 seed std 0.0010",
        "边界仍糊：轻量方法全部 <2%",
    ], 7.0, 1.60, 5.8, 2.0, size=12.5)
    add_text(s, "下一步", 7.0, 3.75, 5.8, 0.4, size=17, bold=True,
             color=ORANGE)
    add_bullets(s, [
        "高分辨率 decoder 长训练（E3b 3ep 未收敛）",
        "更强的边界 / 边缘建模",
        "真实场景、不确定性",
    ], 7.0, 4.20, 5.8, 1.8, size=12.5, bullet_color=ORANGE)
    add_chip(s, "0.1336  ·  0.0242  ·  0.9908", 7.0, 6.10, 5.8, 0.55,
             fill=LIGHT, color=DARK, size=14, bold=True)
    notes(s, "定性上看，final 在边界和薄结构上更接近 GT，但边界仍然糊，"
             "和前面的分析一致。总结：结构上 A+B+C、协议上 lr=0.02，"
             "把 RMSE 降了 28.6%；边界问题做了系统分析，确认轻量方法不够，"
             "这是下一步要解决的方向。")

    # ------------------------------------------------------------- Backup 1
    s = prs.slides.add_slide(blank)
    add_title(s, "Backup · P3 论文协议复现", None, backup=True)
    add_footer(s)
    add_table(s, [
        ["点数", "论文 RMSE", "P3 RMSE", "gap"],
        ["20", "0.351", "0.3583", "+2.1%"],
        ["50", "0.281", "0.2870", "+2.1%"],
        ["200", "0.230", "0.2214", "−3.7%"],
    ], 1.40, 1.5, 10.5, 2.6, col_widths=[1.0, 1.4, 1.4, 1.2],
        font_size=14)
    add_text(s, "Lua 对齐协议：probabilistic + Lighting 0.1 + Nesterov + "
                "geo 240/2.5 + bicubic/nearest + lr .01×.2 + batch 16/20ep",
             0.8, 4.45, 11.5, 0.8, size=12, color=INK2)
    notes(s, "备份页：P3 复现的完整数字。")

    # ------------------------------------------------------------- Backup 2
    s = prs.slides.add_slide(blank)
    add_title(s, "Backup · 5×9 全图", None, backup=True)
    add_footer(s)
    add_picture_fit(s, FIG / "qualitative" / "compare_grid.png",
                    0.35, 1.15, 12.6, 5.95)
    notes(s, "备份页：5 个样本 × 6 个配置的全图。")

    # ------------------------------------------------------------- Backup 3
    s = prs.slides.add_slide(blank)
    add_title(s, "Backup · 边界方法一览", None, backup=True)
    add_footer(s)
    add_table(s, [
        ["方法", "image Δ", "boundary Δ", "flat Δ", "结论"],
        ["E1 guided filter", "+0.0021", "−1.6%", "+6.5%", "拒绝"],
        ["E2 edge-weighted", "+0.0003", "−0.36%", "+0.9%", "拒绝"],
        ["E2 gradient", "+0.0001", "+0.05%", "0", "拒绝"],
        ["R1 BerHu", "0", "−0.05%", "0", "拒绝"],
        ["R2 top-k", "+0.0008", "−0.38%", "+2.0%", "拒绝"],
        ["E3a edge head", "−0.0011", "−0.20%", "−1.1%", "拒绝"],
        ["E5 CSPN-lite", "−0.0007", "−0.28%", "−0.7%", "拒绝"],
    ], 0.7, 1.35, 12.0, 4.8, col_widths=[2.6, 1.3, 1.4, 1.3, 1.0],
        font_size=11)
    add_text(s, "E1 相对 baseline；其余相对 control。所有 boundary 改善 <2%。",
             0.7, 6.35, 12.0, 0.35, size=10.5, color=INK2)
    notes(s, "备份页：所有边界方法的完整对比，没有一种达到 5% 目标。")

    prs.save(OUT)
    print("wrote", OUT)


if __name__ == "__main__":
    build()
