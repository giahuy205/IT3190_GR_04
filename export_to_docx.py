import os
import re
from docx import Document
from docx.shared import Inches, Pt, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.enum.table import WD_TABLE_ALIGNMENT, WD_ALIGN_VERTICAL
from docx.oxml import OxmlElement, parse_xml
from docx.oxml.ns import nsdecls, qn

BASE_DIR = os.path.dirname(__file__)
MD_FILE = os.path.join(BASE_DIR, "BAO_CAO_TIEN_DO.md")
DOCX_FILE = os.path.join(BASE_DIR, "Bao_Cao_Tien_Do_Nhom_4.docx")


def set_cell_border(cell, **kwargs):
    """Đặt viền mỏng chuyên nghiệp cho ô bảng trong Word."""
    tc = cell._tc
    tcPr = tc.get_or_add_tcPr()
    tcBorders = parse_xml(
        f'<w:tcBorders {nsdecls("w")}>\n'
        f'<w:top w:val="single" w:sz="4" w:space="0" w:color="CCCCCC"/>\n'
        f'<w:left w:val="none"/>\n'
        f'<w:bottom w:val="single" w:sz="4" w:space="0" w:color="CCCCCC"/>\n'
        f'<w:right w:val="none"/>\n'
        f'</w:tcBorders>'
    )
    tcPr.append(tcBorders)


def set_cell_shading(cell, color_hex):
    shading = parse_xml(f'<w:shd {nsdecls("w")} w:fill="{color_hex}"/>')
    cell._tc.get_or_add_tcPr().append(shading)


def format_run_text(p, text):
    """Xử lý in đậm **text**, in nghiêng *text* và code `text`."""
    pattern = r"(\*\*.*?\*\*|\*.*?\*|`.*?`)"
    parts = re.split(pattern, text)
    for part in parts:
        if not part:
            continue
        if part.startswith("**") and part.endswith("**"):
            run = p.add_run(part[2:-2])
            run.bold = True
        elif part.startswith("*") and part.endswith("*") and len(part) > 2:
            run = p.add_run(part[1:-1])
            run.italic = True
        elif part.startswith("`") and part.endswith("`"):
            run = p.add_run(part[1:-1])
            run.font.name = "Consolas"
            run.font.size = Pt(10.5)
            run.font.color.rgb = RGBColor(199, 37, 78)
        else:
            p.add_run(part)


def convert_md_to_docx():
    print(f"[*] Đang đọc nội dung từ {MD_FILE}...")
    with open(MD_FILE, "r", encoding="utf-8") as f:
        content = f.read()

    doc = Document()

    # Thiết lập căn lề trang chuẩn (Top, Bottom: 2cm, Left: 2.5cm, Right: 2cm)
    for section in doc.sections:
        section.top_margin = Inches(0.8)
        section.bottom_margin = Inches(0.8)
        section.left_margin = Inches(1.0)
        section.right_margin = Inches(0.8)

    # Đặt font chữ mặc định Times New Roman
    style = doc.styles["Normal"]
    font = style.font
    font.name = "Times New Roman"
    font.size = Pt(12)
    font.color.rgb = RGBColor(33, 37, 41)

    lines = content.split("\n")
    i = 0
    in_table = False
    table_lines = []

    while i < len(lines):
        line = lines[i].rstrip()

        # Kiểm tra nếu đang là dòng của Table Markdown (| col | col |)
        if line.startswith("|") and line.endswith("|"):
            table_lines.append(line)
            i += 1
            continue
        elif table_lines:
            # Render bảng Word
            render_table(doc, table_lines)
            table_lines = []

        # Xử lý các dòng rỗng
        if not line:
            i += 1
            continue

        # Tiêu đề cấp 1 (# Title)
        if line.startswith("# "):
            h = doc.add_heading(level=1)
            h.paragraph_format.space_before = Pt(14)
            h.paragraph_format.space_after = Pt(6)
            h.paragraph_format.alignment = WD_ALIGN_PARAGRAPH.CENTER
            run = h.add_run(line[2:])
            run.font.name = "Times New Roman"
            run.font.size = Pt(18)
            run.bold = True
            run.font.color.rgb = RGBColor(16, 44, 87)

        # Tiêu đề cấp 2 (## Heading)
        elif line.startswith("## "):
            h = doc.add_heading(level=2)
            h.paragraph_format.space_before = Pt(12)
            h.paragraph_format.space_after = Pt(4)
            run = h.add_run(line[3:])
            run.font.name = "Times New Roman"
            run.font.size = Pt(14)
            run.bold = True
            run.font.color.rgb = RGBColor(28, 78, 128)

        # Tiêu đề cấp 3 (### Subheading)
        elif line.startswith("### "):
            h = doc.add_heading(level=3)
            h.paragraph_format.space_before = Pt(10)
            h.paragraph_format.space_after = Pt(3)
            run = h.add_run(line[4:])
            run.font.name = "Times New Roman"
            run.font.size = Pt(12.5)
            run.bold = True
            run.font.color.rgb = RGBColor(40, 50, 60)

        # Đường kẻ ngang
        elif line.startswith("---"):
            p = doc.add_paragraph()
            p.paragraph_format.space_before = Pt(4)
            p.paragraph_format.space_after = Pt(4)
            r = p.add_run("―" * 55)
            r.font.color.rgb = RGBColor(180, 180, 180)
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER

        # Hình ảnh markdown: ![Caption](path)
        elif line.startswith("![") and "](" in line:
            caption_match = re.search(r"!\[(.*?)\]\((.*?)\)", line)
            if caption_match:
                caption = caption_match.group(1)
                img_path = caption_match.group(2)
                full_img_path = os.path.join(BASE_DIR, img_path)
                if os.path.exists(full_img_path):
                    p_img = doc.add_paragraph()
                    p_img.alignment = WD_ALIGN_PARAGRAPH.CENTER
                    p_img.paragraph_format.space_before = Pt(8)
                    p_img.paragraph_format.space_after = Pt(2)
                    p_img.add_run().add_picture(full_img_path, width=Inches(6.2))

        # Chú thích hình ảnh (*Hình ...*)
        elif line.startswith("*Hình ") and line.endswith("*"):
            p_cap = doc.add_paragraph()
            p_cap.alignment = WD_ALIGN_PARAGRAPH.CENTER
            p_cap.paragraph_format.space_before = Pt(2)
            p_cap.paragraph_format.space_after = Pt(8)
            r_cap = p_cap.add_run(line[1:-1])
            r_cap.italic = True
            r_cap.font.size = Pt(10.5)
            r_cap.font.color.rgb = RGBColor(100, 100, 100)

        # Danh sách gạch đầu dòng (- Item)
        elif line.startswith("- "):
            p = doc.add_paragraph(style="List Bullet")
            p.paragraph_format.space_after = Pt(3)
            p.paragraph_format.line_spacing = 1.2
            format_run_text(p, line[2:])

        # Danh sách số (1. Item)
        elif re.match(r"^\d+\.\s+", line):
            prefix = re.match(r"^\d+\.\s+", line).group(0)
            p = doc.add_paragraph()
            p.paragraph_format.left_indent = Inches(0.25)
            p.paragraph_format.space_after = Pt(3)
            p.paragraph_format.line_spacing = 1.2
            run_num = p.add_run(prefix)
            run_num.bold = True
            format_run_text(p, line[len(prefix):])

        # Đoạn văn thông thường
        else:
            p = doc.add_paragraph()
            p.paragraph_format.space_after = Pt(4)
            p.paragraph_format.line_spacing = 1.25
            format_run_text(p, line)

        i += 1

    if table_lines:
        render_table(doc, table_lines)

    doc.save(DOCX_FILE)
    print(f"[+] ĐÃ XUẤT THÀNH CÔNG TỆP WORD HOÀN HẢO: {DOCX_FILE}")


def render_table(doc, lines):
    """Chuyển đổi bảng Markdown sang bảng Word chuyên nghiệp."""
    if len(lines) < 2:
        return

    # Tách các ô theo dấu |
    rows = []
    for line in lines:
        cells = [c.strip() for c in line.split("|")[1:-1]]
        # Bỏ qua dòng phân cách | :--- | :---: |
        if all(re.match(r"^:?-+:?$", c) for c in cells):
            continue
        rows.append(cells)

    if not rows:
        return

    num_cols = max(len(r) for r in rows)
    table = doc.add_table(rows=len(rows), cols=num_cols)
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    table.autofit = True

    for row_idx, row_data in enumerate(rows):
        is_header = (row_idx == 0)
        row = table.rows[row_idx]
        for col_idx in range(num_cols):
            cell = row.cells[col_idx]
            cell_text = row_data[col_idx] if col_idx < len(row_data) else ""
            cell.text = ""
            p = cell.paragraphs[0]
            p.paragraph_format.space_before = Pt(4)
            p.paragraph_format.space_after = Pt(4)
            p.paragraph_format.line_spacing = 1.15

            # Căn giữa cho các cột số liệu, căn trái cho cột tên
            if col_idx > 0:
                p.alignment = WD_ALIGN_PARAGRAPH.CENTER
            else:
                p.alignment = WD_ALIGN_PARAGRAPH.LEFT

            set_cell_border(cell)

            if is_header:
                set_cell_shading(cell, "2B4C7E")  # Màu xanh đậm cho Header
                run = p.add_run(cell_text)
                run.bold = True
                run.font.name = "Times New Roman"
                run.font.size = Pt(11)
                run.font.color.rgb = RGBColor(255, 255, 255)
            else:
                bg_color = "F7F9FC" if row_idx % 2 == 1 else "FFFFFF"
                set_cell_shading(cell, bg_color)
                format_run_text(p, cell_text)
                for r in p.runs:
                    r.font.name = "Times New Roman"
                    r.font.size = Pt(11)

    p_after = doc.add_paragraph()
    p_after.paragraph_format.space_after = Pt(4)


if __name__ == "__main__":
    convert_md_to_docx()
