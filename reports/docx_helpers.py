"""Оформление отчёта: A4, поля 2-2.5 см, Times New Roman 12, нумерация страниц, оглавление, подписи."""
from docx import Document
from docx.enum.section import WD_ORIENT
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_BREAK
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Pt, RGBColor

BLACK = RGBColor(0, 0, 0)


class Report:
    def __init__(self):
        self.doc = Document()
        self.fig_n = 0
        self.tab_n = 0
        sec = self.doc.sections[0]
        sec.page_height, sec.page_width = Cm(29.7), Cm(21.0)
        sec.left_margin, sec.right_margin = Cm(2.5), Cm(2.0)
        sec.top_margin, sec.bottom_margin = Cm(2.0), Cm(2.0)
        st = self.doc.styles['Normal']
        st.font.name, st.font.size, st.font.color.rgb = 'Times New Roman', Pt(12), BLACK
        st.element.rPr.rFonts.set(qn('w:eastAsia'), 'Times New Roman')
        pf = st.paragraph_format
        pf.line_spacing, pf.space_after, pf.space_before = 1.15, Pt(4), Pt(0)
        for lvl, size in [(1, 15), (2, 13), (3, 12)]:
            h = self.doc.styles[f'Heading {lvl}']
            h.font.name, h.font.size, h.font.bold, h.font.color.rgb = 'Times New Roman', Pt(size), True, BLACK
            h.element.rPr.rFonts.set(qn('w:eastAsia'), 'Times New Roman')
            h.element.rPr.rFonts.set(qn('w:ascii'), 'Times New Roman')
            h.element.rPr.rFonts.set(qn('w:hAnsi'), 'Times New Roman')
            for attr in ['w:asciiTheme', 'w:hAnsiTheme', 'w:eastAsiaTheme', 'w:cstheme']:
                if h.element.rPr.rFonts.get(qn(attr)) is not None:
                    del h.element.rPr.rFonts.attrib[qn(attr)]
            h.font.italic = False
            h.paragraph_format.space_before = Pt(14 if lvl == 1 else 10)
            h.paragraph_format.space_after = Pt(6)
            h.paragraph_format.keep_with_next = True
        self._page_numbers()

    def _page_numbers(self):
        footer = self.doc.sections[0].footer
        p = footer.paragraphs[0]
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        self._field(p, 'PAGE')
        self.doc.sections[0].different_first_page_header_footer = True

    @staticmethod
    def _field(paragraph, instr):
        run = paragraph.add_run()
        for tag, text in [('begin', None), (None, instr), ('separate', None), (None, '1'), ('end', None)]:
            if tag:
                el = OxmlElement('w:fldChar'); el.set(qn('w:fldCharType'), tag)
            elif text == instr:
                el = OxmlElement('w:instrText'); el.set(qn('xml:space'), 'preserve'); el.text = f' {instr} '
            else:
                el = OxmlElement('w:t'); el.text = text
            run._r.append(el)
        run.font.size = Pt(11)

    def toc(self):
        self.heading('Оглавление', 1, numbered=False)
        p = self.doc.add_paragraph()
        run = p.add_run()
        for tag, text in [('begin', None), ('instr', 'TOC \\o "1-2" \\h \\z \\u'), ('separate', None),
                          ('text', 'Оглавление обновляется в Word: правый клик -> Обновить поле.'), ('end', None)]:
            if tag == 'instr':
                el = OxmlElement('w:instrText'); el.set(qn('xml:space'), 'preserve'); el.text = text
            elif tag == 'text':
                el = OxmlElement('w:t'); el.text = text
            else:
                el = OxmlElement('w:fldChar'); el.set(qn('w:fldCharType'), tag)
            run._r.append(el)
        self.page_break()

    def page_break(self):
        self.doc.add_paragraph().add_run().add_break(WD_BREAK.PAGE)

    def heading(self, text, level=1, numbered=True):
        return self.doc.add_heading(text, level)

    def p(self, text, bold_lead=None, align='justify', indent=True, italic=False, size=None):
        para = self.doc.add_paragraph()
        para.alignment = {'justify': WD_ALIGN_PARAGRAPH.JUSTIFY, 'center': WD_ALIGN_PARAGRAPH.CENTER,
                          'left': WD_ALIGN_PARAGRAPH.LEFT}[align]
        if indent:
            para.paragraph_format.first_line_indent = Cm(1.0)
        if bold_lead:
            r = para.add_run(bold_lead + ' ')
            r.bold = True
        r = para.add_run(text)
        r.italic = italic
        if size:
            r.font.size = Pt(size)
        return para

    def bullets(self, items):
        for it in items:
            para = self.doc.add_paragraph(style='List Bullet')
            para.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
            if isinstance(it, tuple):
                para.add_run(it[0] + ' ').bold = True
                para.add_run(it[1])
            else:
                para.add_run(it)

    def numbered(self, items):
        for it in items:
            para = self.doc.add_paragraph(style='List Number')
            para.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
            para.add_run(it)

    def figure(self, path, caption, source, width_cm=16.0):
        self.fig_n += 1
        para = self.doc.add_paragraph()
        para.alignment = WD_ALIGN_PARAGRAPH.CENTER
        para.paragraph_format.keep_with_next = True
        para.add_run().add_picture(str(path), width=Cm(width_cm))
        cap = self.doc.add_paragraph()
        cap.alignment = WD_ALIGN_PARAGRAPH.CENTER
        r = cap.add_run(f'Рисунок {self.fig_n}. {caption}')
        r.font.size = Pt(10.5)
        r2 = cap.add_run(f' Источник: {source}.')
        r2.font.size = Pt(10.5)
        r2.italic = True
        return self.fig_n

    def table(self, df, caption, source, col_widths=None, font=9.5, fmt=None):
        self.tab_n += 1
        cap = self.doc.add_paragraph()
        cap.paragraph_format.keep_with_next = True
        r = cap.add_run(f'Таблица {self.tab_n}. {caption}')
        r.font.size = Pt(10.5)
        r2 = cap.add_run(f' Источник: {source}.')
        r2.font.size, r2.italic = Pt(10.5), True
        t = self.doc.add_table(rows=1, cols=len(df.columns))
        t.style = 'Table Grid'
        t.alignment = WD_TABLE_ALIGNMENT.CENTER
        for j, c in enumerate(df.columns):
            cell = t.rows[0].cells[j]
            cell.text = ''
            run = cell.paragraphs[0].add_run(str(c))
            run.bold, run.font.size = True, Pt(font)
        for _, row in df.iterrows():
            cells = t.add_row().cells
            for j, c in enumerate(df.columns):
                v = row[c]
                if fmt and c in fmt:
                    s = fmt[c](v)
                elif isinstance(v, float):
                    s = f'{v:.3f}' if abs(v) < 100 else f'{v:.0f}'
                else:
                    s = str(v)
                cells[j].text = ''
                run = cells[j].paragraphs[0].add_run(s)
                run.font.size = Pt(font)
        if col_widths:
            for row in t.rows:
                for j, w in enumerate(col_widths):
                    row.cells[j].width = Cm(w)
        self.doc.add_paragraph().paragraph_format.space_after = Pt(2)
        return self.tab_n

    def save(self, path, title, author):
        # Word обновит оглавление и номера страниц при открытии
        settings = self.doc.settings.element
        upd = OxmlElement('w:updateFields'); upd.set(qn('w:val'), 'true')
        settings.append(upd)
        cp = self.doc.core_properties
        cp.title, cp.author, cp.last_modified_by = title, author, author
        cp.comments, cp.subject, cp.keywords = '', '', ''
        import datetime
        cp.created = cp.modified = datetime.datetime(2026, 12, 3, 18, 0)
        self.doc.save(path)
