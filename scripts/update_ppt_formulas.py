"""Edit the saved S2D_5min_ppt.pptx in place:

- keep the user's saved slide order
- fix slide numbers/tags for the new order
- add formula cards on slides 2, 3, 9
- add a text-only summary slide 12

    python -m scripts.update_ppt_formulas
"""

from __future__ import annotations

from pathlib import Path

from pptx import Presentation
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.util import Inches, Pt

from scripts.make_ppt import (DARK, FONT, INK, INK2, LIGHT, add_chip,
                              add_footer, add_text, add_title, set_font)

REPO_ROOT = Path(__file__).resolve().parents[1]
PPT = REPO_ROOT / "S2D_5min_ppt.pptx"


def remove_shape(shape):
    element = shape._element
    element.getparent().remove(element)


def find_text_shape(slide, startswith):
    for shape in slide.shapes:
        if shape.has_text_frame:
            text = shape.text_frame.text.strip()
            if text.startswith(startswith):
                return shape
    return None


def replace_text(shape, text):
    tf = shape.text_frame
    p = tf.paragraphs[0]
    if p.runs:
        p.runs[0].text = text
        for run in p.runs[1:]:
            run.text = ""
    else:
        p.text = text


def add_number(slide, number):
    add_text(slide, str(number), 12.55, 7.10, 0.5, 0.25,
             size=9, color=INK2, align=PP_ALIGN.RIGHT)


def add_formula_card(slide, formulas, note, left, top, width, height,
                     formula_size=9.6, note_size=8.4):
    shape = slide.shapes.add_shape(
        MSO_SHAPE.ROUNDED_RECTANGLE, Inches(left), Inches(top),
        Inches(width), Inches(height))
    shape.fill.solid()
    shape.fill.fore_color.rgb = LIGHT
    shape.line.fill.background()
    shape.shadow.inherit = False
    tf = shape.text_frame
    tf.word_wrap = True
    tf.vertical_anchor = MSO_ANCHOR.TOP
    tf.margin_left = Inches(0.12)
    tf.margin_right = Inches(0.12)
    tf.margin_top = Inches(0.06)
    tf.margin_bottom = Inches(0.04)

    first = True
    for line in formulas:
        p = tf.paragraphs[0] if first else tf.add_paragraph()
        first = False
        p.alignment = PP_ALIGN.LEFT
        p.line_spacing = 1.0
        p.space_after = Pt(0)
        run = p.add_run()
        run.text = line
        set_font(run, formula_size, False, INK, font="Cambria Math")

    if note:
        p = tf.add_paragraph()
        p.alignment = PP_ALIGN.LEFT
        p.space_before = Pt(2)
        p.line_spacing = 1.0
        run = p.add_run()
        run.text = note
        set_font(run, note_size, False, INK2)


def main():
    prs = Presentation(str(PPT))
    slides = list(prs.slides)

    # ---------------------------------------------------------- slide 2
    s = slides[1]
    chip = find_text_shape(s, "image RMSE 越低越好")
    if chip is not None:
        remove_shape(chip)
    add_formula_card(
        s,
        [
            "RMSE_image = (1/M) Σ_m sqrt( (1/|V_m|) Σ_{p∈V_m} (pred - gt)² )",
            "AbsRel = (1/M) Σ_m (1/|V_m|) Σ_{p∈V_m} |pred - gt| / gt",
        ],
        "M = 654 张验证图；V_m = 第 m 张图的有效像素；"
        "先按图算 RMSE / AbsRel，再对 654 张取平均。",
        0.65, 6.00, 12.0, 1.02, formula_size=10.0, note_size=8.4)

    # ---------------------------------------------------------- slide 3
    s = slides[2]
    for shape in s.shapes:
        if shape.shape_type == 13:  # PICTURE
            shape.left = Inches(1.15)
            shape.top = Inches(1.08)
            shape.width = Inches(11.0)
            shape.height = Inches(11.0 * 5.11 / 12.4)
            break
    old = find_text_shape(s, "A 训练侧")
    if old is not None:
        remove_shape(old)
    add_formula_card(
        s,
        [
            "S ⊂ {p | gt_p > 0}, |S| = 500（均匀无放回）；"
            "sparse_p = gt_p (p∈S)，否则 0",
            "B: m_p = 1[sparse_p > 0]；"
            "f_p = (Σ_{q∈N3(p)} w_{p-q}·sparse_q) / "
            "max(1, Σ_{q∈N3(p)} m_q) + b",
        ],
        "input = [RGB, sparse]；B 输出 [RGB, f, m]（5 通道）；"
        "N3 = 3×3 邻域；A 训练侧 · B 输入侧 · C 结构侧。",
        0.55, 5.75, 12.2, 1.00, formula_size=9.8, note_size=8.4)

    # ---------------------------------------------------------- slide 7
    s = slides[6]
    title = find_text_shape(s, "Backup · 5×9")
    if title is not None:
        replace_text(title, "5×9 全图：5 个样本 × 6 个配置")
    for shape in list(s.shapes):
        if shape.has_text_frame and shape.text_frame.text.strip() == "BACKUP":
            remove_shape(shape)
    add_number(s, 7)

    # ---------------------------------------------------------- slide 9
    s = slides[8]
    for shape in s.shapes:
        if (shape.has_text_frame and shape.text_frame.text.strip() == "7"
                and shape.left is not None and shape.left > Inches(12)):
            replace_text(shape, "9")
            break
    add_formula_card(
        s,
        [
            "g_p = sqrt( (∂x gt_p)² + (∂y gt_p)² )",
            "B = {p | gt_p > 0 且 g_p ≥ 0.5}",
            "share_B = Σ_{p∈B} (pred_p - gt_p)² / "
            "Σ_{p∈V} (pred_p - gt_p)²",
        ],
        "∂x/∂y = Sobel 梯度；V = 有效像素；B = 边界像素（8.2%）。",
        0.45, 5.30, 6.4, 1.20, formula_size=9.6, note_size=8.4)

    # ---------------------------------------------------------- slide 10
    s = slides[9]
    title = find_text_shape(s, "Backup · 边界方法一览")
    if title is not None:
        replace_text(title, "边界方法一览：全部 <2%")
    for shape in list(s.shapes):
        if shape.has_text_frame and shape.text_frame.text.strip() == "BACKUP":
            remove_shape(shape)
    add_number(s, 10)

    # ---------------------------------------------------------- slide 11
    add_number(slides[10], 11)

    # ---------------------------------------------------------- slide 12
    s = prs.slides.add_slide(prs.slide_layouts[6])
    add_title(s, "总结", 12)
    add_footer(s)
    add_text(
        s,
        "A+B+C + lr=0.02 在 500 点稀疏输入下\n"
        "把 image RMSE 从 0.1872 降到 0.1336（−28.6%）；\n"
        "边界仍是主要误差来源，也是下一步方向。",
        0.8, 1.7, 11.7, 2.4, size=24, bold=True, color=INK)
    add_chip(s, "0.1336  ·  0.0242  ·  0.9908",
             0.8, 5.15, 11.7, 0.7, fill=LIGHT, color=DARK,
             size=20, bold=True)
    add_text(s, "谢谢 / Q&A", 0.8, 6.35, 6.0, 0.4,
             size=16, color=INK2)
    s.notes_slide.notes_text_frame.text = (
        "一句话总结：A+B+C + lr=0.02 把 image RMSE 从 0.1872 降到 0.1336，"
        "降了 28.6%；边界仍是主要误差来源，也是下一步方向。")

    prs.save(str(PPT))
    print("updated", PPT, "slides:", len(prs.slides))


if __name__ == "__main__":
    main()
