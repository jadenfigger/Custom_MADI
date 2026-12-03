"""Render the illustrated manuscript from its HTML source with ReportLab."""

import re
from pathlib import Path

from lxml import etree, html
from PIL import Image as PillowImage
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER
from reportlab.lib.pagesizes import letter
from reportlab.lib.styles import ParagraphStyle
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import (
    Image, PageBreak, Paragraph, SimpleDocTemplate, Table, TableStyle,
)


BASE = Path(__file__).resolve().parent
MANUSCRIPT = BASE / 'madi_post_abstract_v3.html'
OUTPUT = BASE / 'MADI_post_abstract_v3.pdf'
WINDOWS_FONTS = Path('C:/Windows/Fonts')
for name, filename in [('Segoe', 'segoeui.ttf'), ('SegoeBold', 'segoeuib.ttf'),
                       ('SegoeItalic', 'segoeuii.ttf'), ('SegoeBoldItalic', 'segoeuiz.ttf')]:
    pdfmetrics.registerFont(TTFont(name, WINDOWS_FONTS / filename))
pdfmetrics.registerFontFamily('Segoe', normal='Segoe', bold='SegoeBold',
                              italic='SegoeItalic', boldItalic='SegoeBoldItalic')

INK = colors.HexColor('#182d3b')
MUTED = colors.HexColor('#405663')
TEAL = colors.HexColor('#137b70')
RULE = colors.HexColor('#d4e2e8')
DOC = SimpleDocTemplate(str(OUTPUT), pagesize=letter, topMargin=35, bottomMargin=36,
                        leftMargin=40, rightMargin=40, title='MADI after the abstract — illustrated explainer v3',
                        pageCompression=1)
WIDTH = DOC.width - 12
HEIGHT = DOC.height - 12

STYLES = {}
for name, size, leading, before, after, options in [
    ('body', 10.7, 14.9, 0, 7, {}),
    ('compact', 10.4, 14.0, 0, 6, {}),
    ('title', 38, 40, 14, 7, {'fontName': 'SegoeBold'}),
    ('heading', 23.8, 26.6, 0, 11, {'fontName': 'SegoeBold'}),
    ('subhead', 13.1, 16.0, 6, 4, {'fontName': 'SegoeBold'}),
    ('kicker', 9, 12, 0, 6, {'fontName': 'SegoeBold', 'textColor': TEAL}),
    ('lead', 13.7, 19, 0, 9, {'textColor': colors.HexColor('#244b60')}),
    ('caption', 9.3, 12.7, 4, 8, {'textColor': MUTED}),
    ('source', 8.8, 11.8, 4, 4, {'textColor': MUTED}),
    ('cell', 9.7, 13.0, 0, 0, {}),
    ('table_head', 9.7, 13.0, 0, 0, {'fontName': 'SegoeBold'}),
    ('list', 10.3, 14.2, 0, 5, {'leftIndent': 13, 'bulletIndent': 0}),
    ('formula', 13.1, 18.0, 1, 8, {'alignment': TA_CENTER}),
    ('center', 10.5, 14.6, 0, 0, {'alignment': TA_CENTER}),
]:
    STYLES[name] = ParagraphStyle(name, fontName='Segoe', fontSize=size, leading=leading,
                                  spaceBefore=before, spaceAfter=after, textColor=INK)
    for key, value in options.items():
        setattr(STYLES[name], key, value)


def inner(element):
    for anchor in element.iter('a'):
        href = anchor.get('href', '')
        if href and not href.startswith(('https:', 'http:', '#', 'file:')):
            anchor.set('href', (BASE / href).resolve().as_uri())
        anchor.set('color', '#165482')
    serialized = etree.tostring(element, encoding='unicode', with_tail=False)
    return serialized[serialized.index('>') + 1: serialized.rfind('</')]


def paragraph(element, style, bullet=None):
    return Paragraph(inner(element), STYLES[style], bulletText=bullet)


def boxed(content, background, widths):
    box = Table([content], colWidths=widths, spaceBefore=3, spaceAfter=9)
    box.setStyle(TableStyle([
        ('BACKGROUND', (0, 0), (-1, -1), background), ('VALIGN', (0, 0), (-1, -1), 'MIDDLE'),
        ('TOPPADDING', (0, 0), (-1, -1), 7), ('BOTTOMPADDING', (0, 0), (-1, -1), 7),
        ('LINEBEFORE', (0, 0), (0, 0), 2, TEAL),
    ]))
    return box


def table(element):
    result = []
    for row in element.xpath('.//tr'):
        result.append([paragraph(col, 'table_head' if col.tag == 'th' else 'cell') for col in row])
    n = len(result[0])
    if n == 2:
        ratios = (.33, .67)
    elif n == 3:
        ratios = (.22, .39, .39)
    elif 'Whole-brain signal class' in element.text_content():
        ratios = (.36, .13, .13, .19, .19)
    else:
        ratios = (.32, .12, .17, .25, .14)
    out = Table(result, colWidths=[WIDTH * r for r in ratios], spaceBefore=3, spaceAfter=8)
    out.setStyle(TableStyle([
        ('BACKGROUND', (0, 0), (-1, 0), colors.HexColor('#e8f0f3')),
        ('VALIGN', (0, 0), (-1, -1), 'TOP'), ('LINEBELOW', (0, 0), (-1, -1), .45, RULE),
        ('TOPPADDING', (0, 0), (-1, -1), 4), ('BOTTOMPADDING', (0, 0), (-1, -1), 5),
    ]))
    return out


def page_content(section, image_scale):
    story = []
    for element in section:
        tag = element.tag
        flags = element.get('class', '').split()
        if tag in ('h1', 'h2', 'h3'):
            prefix = f'<a name="{section.get("id")}"/>' if section.get('id') and tag in ('h1', 'h2') else ''
            story.append(Paragraph(prefix + inner(element), STYLES[{'h1': 'title', 'h2': 'heading', 'h3': 'subhead'}[tag]]))
        elif tag == 'p' and 'note' in flags:
            story.append(boxed([paragraph(element, 'body')], colors.HexColor('#edf6f4'), [WIDTH]))
        elif tag == 'p':
            style = next((f for f in flags if f in STYLES), 'body')
            story.append(paragraph(element, style))
        elif tag in ('ol', 'ul'):
            for i, item in enumerate(element, 1):
                story.append(paragraph(item, 'list', bullet=f'{i}.' if tag == 'ol' else '•'))
        elif tag == 'figure':
            path = BASE / element.find('img').get('src')
            with PillowImage.open(path) as im:
                w, h = im.size
            max_height = float(re.search(r'([0-9.]+)in', element.get('style')).group(1)) * 72 * image_scale
            dw = min(WIDTH, max_height * w / h)
            image = Image(str(path), width=dw, height=dw * h / w)
            image.hAlign = 'CENTER'
            story += [image, paragraph(element.find('figcaption'), 'caption')]
        elif tag == 'table':
            story.append(table(element))
        elif tag == 'div' and 'roadmap' in flags:
            cells = [Paragraph(f'<a href="{a.get("href")}" color="#165482">' +
                               inner(a).replace('</strong>', '</strong><br/>') + '</a>', STYLES['cell'])
                     for a in element.findall('a')]
            rows = [cells[:3], cells[3:]]
            grid = Table(rows, colWidths=[WIDTH / 3] * 3, spaceBefore=3, spaceAfter=9)
            grid.setStyle(TableStyle([
                ('BACKGROUND', (0, 0), (-1, -1), colors.HexColor('#eef5f6')),
                ('INNERGRID', (0, 0), (-1, -1), 3, colors.white),
                ('VALIGN', (0, 0), (-1, -1), 'TOP'),
                ('TOPPADDING', (0, 0), (-1, -1), 7), ('BOTTOMPADDING', (0, 0), (-1, -1), 7),
            ]))
            story.append(grid)
        elif tag == 'div' and 'pools' in flags:
            story.append(boxed([paragraph(col, 'center') for col in element],
                               colors.HexColor('#eef5f6'), [WIDTH * r for r in (.39, .22, .39)]))
    return story


def page_number(canvas, doc):
    canvas.saveState()
    canvas.setStrokeColor(RULE)
    canvas.line(46, 32, letter[0] - 46, 32)
    canvas.setFillColor(MUTED)
    canvas.setFont('Segoe', 8)
    canvas.drawString(46, 19, 'MADI  /  POST-ABSTRACT EXPLAINER V3')
    canvas.drawRightString(letter[0] - 46, 19, str(doc.page))
    canvas.restoreState()


def main():
    tree = html.parse(str(MANUSCRIPT), parser=html.HTMLParser(encoding='utf-8'))
    story = []
    for section in tree.xpath('//main/section'):
        scale = 1.0
        for _ in range(12):
            flows = page_content(section, scale)
            height = sum(f.wrap(WIDTH, HEIGHT)[1] + f.getSpaceBefore() + f.getSpaceAfter() for f in flows)
            if height <= HEIGHT - 3:
                break
            if not section.findall('figure'):
                raise ValueError(f'Text overflow: {section[1].text}, height {height:.1f}')
            scale -= .035
        else:
            raise ValueError(f'Page overflow: {section[1].text}')
        if story:
            story.append(PageBreak())
        story.extend(flows)
    DOC.build(story, onFirstPage=page_number, onLaterPages=page_number)


if __name__ == '__main__':
    main()
