"""Turn an uploaded one-pager (PDF, DOCX, text) into plain text for the strategy agent."""
import hashlib
import io
import re
import zipfile
from xml.etree import ElementTree

MAX_BYTES = 4_000_000
MAX_CHARS = 60_000
KINDS = {'pdf', 'docx', 'txt', 'md'}
W = '{http://schemas.openxmlformats.org/wordprocessingml/2006/main}'


class OnePagerError(ValueError):
    pass


def kind_of(filename, body):
    ext = (filename or '').rsplit('.', 1)[-1].lower() if '.' in (filename or '') else ''
    if body[:5] == b'%PDF-':
        return 'pdf'
    if body[:2] == b'PK' and ext in ('docx', ''):
        return 'docx'
    if ext in ('txt', 'md', ''):
        return ext or 'txt'
    raise OnePagerError(f'Unsupported file type .{ext}; use PDF, DOCX, TXT or MD')


def pdf_text(body):
    from pypdf import PdfReader
    try:
        reader = PdfReader(io.BytesIO(body))
        pages = [page.extract_text() or '' for page in reader.pages[:6]]
    except Exception as e:  # pypdf raises many types on damaged files
        raise OnePagerError(f'Could not read the PDF: {e}') from e
    return '\n\n'.join(pages)


def docx_text(body):
    try:
        with zipfile.ZipFile(io.BytesIO(body)) as z:
            xml = z.read('word/document.xml')
    except (zipfile.BadZipFile, KeyError) as e:
        raise OnePagerError('Could not read the DOCX file') from e
    root = ElementTree.fromstring(xml)
    lines = []
    for block in root.iter():
        if block.tag == W + 'p':
            text = ''.join(t.text or '' for t in block.iter(W + 't'))
            if text.strip():
                lines.append(text)
    return '\n'.join(lines)


def extract(filename, body):
    """Return (text, source) where source describes the file without its contents."""
    if not body:
        raise OnePagerError('The file is empty')
    if len(body) > MAX_BYTES:
        raise OnePagerError('One-pagers must be smaller than 4 MB')
    kind = kind_of(filename, body)
    if kind == 'pdf':
        text = pdf_text(body)
    elif kind == 'docx':
        text = docx_text(body)
    else:
        text = body.decode('utf-8', errors='replace')
    text = clean(text)
    if len(text) < 80:
        raise OnePagerError('No readable text found; a scanned PDF needs to be exported with text, or paste the text')
    return text, {'filename': filename or f'one-pager.{kind}', 'kind': kind, 'bytes': len(body),
                  'sha256': hashlib.sha256(body).hexdigest(), 'chars': len(text)}


def from_text(text):
    text = clean(text or '')
    if len(text) < 80:
        raise OnePagerError('Paste the full one-pager text (at least a few sentences)')
    return text, {'filename': 'pasted text', 'kind': 'text', 'bytes': len(text.encode()),
                  'sha256': hashlib.sha256(text.encode()).hexdigest(), 'chars': len(text)}


def clean(text):
    text = text.replace('\x00', '').replace('\r\n', '\n')
    text = re.sub(r'[ \t]{3,}', '  ', text)
    text = re.sub(r'\n{3,}', '\n\n', text)
    return text.strip()[:MAX_CHARS]
