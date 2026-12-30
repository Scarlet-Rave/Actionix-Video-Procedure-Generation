"""Creates the Word and PDF files from a saved procedure, without changing its wording."""
import hashlib
import json
import re
from xml.sax.saxutils import escape

from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Mm, Pt, RGBColor
from pypdf import PdfReader
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, KeepTogether

NOTE = 'Automatically generated from video-based human-object interaction evidence.'


def period(a, b):
    return f'{a:.2f}–{b:.2f} s'


def blocks(data):
    """A shared presentation stream keeps Word and PDF semantic text identical."""
    result = [('title', data['procedure_title']),
              ('h1', 'Procedure Summary'), ('body', data['procedure_summary']),
              ('h1', 'Tools Required')]
    for tool in data['tools']:
        result.extend([('strong', tool['name']), ('body', tool['evidence'])])
    result.append(('h1', 'Procedure Steps'))
    for step in data['procedure_steps']:
        result.extend([
            ('h2', f"Step {step['step_number']}"),
            ('instruction', step['instruction']),
            ('detail', 'Tool: ' + step['tool']),
            ('detail', 'Target: ' + step['target']),
            ('detail', 'Evidence: ' + period(step['start_time'], step['end_time'])),
            ('detail', 'Confidence: ' + step['confidence_level'].capitalize()),
            ('h3', 'Evidence Notes'),
            ('body', step['evidence_summary']),
            ('body', 'Uncertainty: ' + step['uncertainty'])])
        if len(step['evidence_periods']) > 1:
            result.append(('body', 'Observed periods: ' + '; '.join(
                period(p['start_time'], p['end_time']) for p in step['evidence_periods'])))
    result.append(('h1', 'Supporting Transition Evidence'))
    result.append(('body', 'Supporting observations only; these are not standalone procedure steps.'))
    for item in data['supporting_transitions']:
        result.extend([('body', item['observation']),
                       ('body', 'Uncertainty: ' + item['uncertainty']),
                       ('detail', 'Observed periods: ' + '; '.join(
                           period(p['start_time'], p['end_time']) for p in item['evidence_periods']))])
    result.append(('h1', 'Unresolved Observations'))
    for item in data['unresolved_observations']:
        result.append(('bullet', item))
    return result


def word_document(content, output):
    doc = Document()
    # Remove decorative borders and contextual spacing inherited from templates.
    for style in doc.styles:
        for tag in ('pBdr', 'contextualSpacing'):
            for element in style.element.findall('.//' + qn('w:' + tag)):
                element.getparent().remove(element)
    sec = doc.sections[0]
    sec.page_width, sec.page_height = Mm(210), Mm(297)
    sec.top_margin = sec.bottom_margin = Mm(20)
    sec.left_margin = sec.right_margin = Mm(22)
    sec.footer_distance = Mm(9)
    for name in ['Normal', 'Title', 'Heading 1', 'Heading 2', 'Heading 3', 'List Bullet']:
        style = doc.styles[name]
        style.font.name = 'Arial'
        style.font.color.rgb = RGBColor(0, 0, 0)
        fonts = style.element.find('.//' + qn('w:rFonts'))
        if fonts is not None:
            for attribute in list(fonts.attrib):
                if 'theme' in attribute.lower():
                    del fonts.attrib[attribute]
    normal = doc.styles['Normal']
    normal.font.size = Pt(10.5)
    normal.paragraph_format.line_spacing = 1.12
    normal.paragraph_format.space_after = Pt(6)
    for name, size in [('Title', 20), ('Heading 1', 14), ('Heading 2', 12), ('Heading 3', 10.5)]:
        doc.styles[name].font.size = Pt(size)
        doc.styles[name].font.bold = True
        doc.styles[name].paragraph_format.space_before = Pt(12)
        doc.styles[name].paragraph_format.space_after = Pt(6)
    mapping = {'title': 'Title', 'h1': 'Heading 1', 'h2': 'Heading 2', 'h3': 'Heading 3', 'bullet': 'List Bullet'}
    for kind, text in content:
        p = doc.add_paragraph(text, style=mapping.get(kind, 'Normal'))
        p.paragraph_format.widow_control = True
        if kind == 'title':
            p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        if kind in ('instruction', 'strong'):
            p.runs[0].bold = True
            p.runs[0].font.size = Pt(12 if kind == 'instruction' else 10.5)
        if kind in ('detail', 'strong', 'instruction'):
            p.paragraph_format.keep_with_next = True
        if kind == 'detail':
            p.paragraph_format.space_after = Pt(3)
    footer = sec.footer.paragraphs[0]
    footer.alignment = WD_ALIGN_PARAGRAPH.CENTER
    footer.add_run(NOTE + '\nPage ')
    field = OxmlElement('w:fldSimple')
    field.set(qn('w:instr'), 'PAGE')
    footer._p.append(field)
    for run in footer.runs:
        run.font.name, run.font.size = 'Arial', Pt(8)
    doc.core_properties.title = content[0][1]
    doc.core_properties.author = ''
    doc.save(output)


def pdf_document(content, output):
    base = dict(fontName='Helvetica', fontSize=10.5, leading=13, spaceAfter=6)
    styles = {'body': ParagraphStyle('body', **base)}
    for name, size in [('title', 20), ('h1', 14), ('h2', 12), ('h3', 10.5), ('instruction', 12), ('strong', 10.5)]:
        styles[name] = ParagraphStyle(name, fontName='Helvetica-Bold', fontSize=size,
                                     leading=size * 1.2, spaceBefore=12 if name.startswith('h') else 0,
                                     spaceAfter=6, keepWithNext=True,
                                     alignment=TA_CENTER if name == 'title' else 0)
    styles['detail'] = ParagraphStyle('detail', **{**base, 'spaceAfter': 3}, keepWithNext=True)
    styles['bullet'] = ParagraphStyle('bullet', **base, leftIndent=12, firstLineIndent=-8)
    story = []
    for kind, text in content:
        text = escape(text).replace('\n', '<br/>')
        if kind == 'bullet':
            text = '• ' + text
        story.append(Paragraph(text, styles[kind]))
    def footer(canvas, doc):
        canvas.saveState()
        canvas.setFont('Helvetica', 8)
        canvas.setFillColor(colors.black)
        canvas.drawCentredString(A4[0] / 2, 29, NOTE)
        canvas.drawCentredString(A4[0] / 2, 18, f'Page {doc.page}')
        canvas.restoreState()
    SimpleDocTemplate(str(output), pagesize=A4, leftMargin=22 * 72 / 25.4,
                      rightMargin=22 * 72 / 25.4, topMargin=20 * 72 / 25.4,
                      bottomMargin=20 * 72 / 25.4, title=content[0][1], author='').build(
                          story, onFirstPage=footer, onLaterPages=footer)


def validate(data, content, docx_path, pdf_path, original_hash, input_path):
    normalize = lambda s: re.sub(r'\s+', ' ', s).strip()
    word = Document(docx_path)
    pdf = PdfReader(pdf_path)
    texts = {'docx': '\n'.join(p.text for p in word.paragraphs),
             'pdf': '\n'.join(p.extract_text() or '' for p in pdf.pages)}
    required = [text for _, text in content]
    source_text = json.dumps(data, ensure_ascii=False).lower()
    # Include inflections, and forbid increased occurrence counts as well.
    prohibited = re.compile(r'\b(?:tighten\w*|loosen\w*|fasten\w*)\b', re.I)
    audit = {'step_count': len(data['procedure_steps']), 'pdf_pages': len(pdf.pages), 'files': {}}
    for kind, path in [('docx', docx_path), ('pdf', pdf_path)]:
        missing = [s for s in required if normalize(s) not in normalize(texts[kind])]
        new_terms = [w for w in set(prohibited.findall(texts[kind].lower()))
                     if texts[kind].lower().count(w) > source_text.count(w)]
        audit['files'][kind] = {'exists': path.exists(), 'bytes': path.stat().st_size,
                               'missing_content': missing, 'introduced_prohibited_terms': new_terms}
    audit['source_unchanged'] = hashlib.sha256(input_path.read_bytes()).hexdigest() == original_hash
    audit['validation_success'] = audit['source_unchanged'] and all(
        v['exists'] and v['bytes'] > 0 and not v['missing_content'] and not v['introduced_prohibited_terms']
        for v in audit['files'].values())
    return audit
