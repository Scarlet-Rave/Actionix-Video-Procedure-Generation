"""Bounded deterministic DOCX inspection and immutable template registration."""
from collections import Counter
from datetime import datetime, timezone
from io import BytesIO
from pathlib import Path, PurePosixPath, PureWindowsPath
import hashlib
import json
import re
from uuid import UUID, uuid4
from threading import Lock
from zipfile import ZipFile
from docx import Document
from lxml import etree
from fastapi import HTTPException
from ..config import BACKEND_ROOT
from .draft_export import filesystem_path

SUPPORTED = ('TITLE','SUMMARY','TARGET','TOOLS','STEPS','REVIEW_STATUS','OBSERVATIONS')
BLOCKS = {'TOOLS','STEPS','OBSERVATIONS'}
REQUIRED = {'TITLE','STEPS'}
MAX_UPLOAD_BYTES = 5*1024*1024
MAX_EXPANDED_BYTES = 40*1024*1024
TAG = re.compile(r'\{\{[^{}]*\}\}')
W = '{http://schemas.openxmlformats.org/wordprocessingml/2006/main}'
UPLOAD_LOCK = Lock()


def template_root():
    return BACKEND_ROOT/'storage/templates'


def sha(path):
    return hashlib.sha256(filesystem_path(path).read_bytes()).hexdigest()


def read_json(path):
    return json.loads(filesystem_path(path).read_text(encoding='utf-8'))


def save_new_json(path, value):
    with filesystem_path(path).open('x',encoding='utf-8') as stream:
        json.dump(value,stream,ensure_ascii=False,indent=2,allow_nan=False)


def xml(data):
    if b'<!DOCTYPE' in data or b'<!ENTITY' in data:
        raise ValueError('XML entities are unsupported')
    return etree.fromstring(data,etree.XMLParser(resolve_entities=False,no_network=True))


def package(data):
    """Inspect OOXML in memory; never extract or resolve external resources."""
    if len(data)>MAX_UPLOAD_BYTES:
        raise HTTPException(413,'Company templates must be 5 MiB or smaller.')
    try:
        with ZipFile(BytesIO(data)) as archive:
            entries=archive.infolist()
            if len(entries)>500 or sum(e.file_size for e in entries)>MAX_EXPANDED_BYTES:
                raise ValueError('DOCX expanded size or entry limit exceeded')
            names=[e.filename for e in entries]
            if len(set(names))!=len(names):raise ValueError('Duplicate package entries')
            if any(e.flag_bits & 1 for e in entries):raise ValueError('Encrypted files are not supported')
            if any('..' in PurePosixPath(n).parts or n.startswith(('/','\\')) or '\\' in n for n in names):
                raise ValueError('Unsafe package paths')
            if any('vbaproject' in n.lower() or '/activex/' in n.lower() or '/embeddings/' in n.lower() for n in names):
                raise ValueError('Macros, ActiveX and embedded objects are not supported')
            contents={n:archive.read(n) for n in names}
        types=xml(contents['[Content_Types].xml'])
        main=next((e.get('ContentType') for e in types if e.get('PartName')=='/word/document.xml'),None)
        if main!='application/vnd.openxmlformats-officedocument.wordprocessingml.document.main+xml':
            raise ValueError('A non-macro Word DOCX is required')
        for name,blob in contents.items():
            if name.endswith(('.xml','.rels')):
                node=xml(blob)
                if any('macroenabled' in str(v).lower() or 'vbaproject' in str(v).lower() for e in node.iter() for v in e.attrib.values()):
                    raise ValueError('Macro-enabled content is not supported')
                if any(e.tag in (W+'documentProtection',W+'writeProtection') and e.get(W+'enforcement','1') not in ('0','false','off') for e in node.iter()):
                    raise ValueError('Protected documents are not supported')
                if name.endswith('.rels') and any(e.get('TargetMode')=='External' and not e.get('Type','').endswith('/hyperlink') for e in node):
                    raise ValueError('Externally linked content is not supported; embed the logo/image instead')
        Document(BytesIO(data))
        return contents
    except HTTPException:raise
    except Exception as error:
        # Password-encrypted Office documents are not ZIP DOCX packages either.
        raise HTTPException(400,'Invalid, encrypted, protected or unsupported DOCX template: '+str(error)[:160]) from None


def paragraph_text(element):
    return ''.join(e.text or '' for e in element.iter(W+'t'))


def inspect_template(data):
    contents=package(data)
    detected=Counter();unknown=set();errors=[]
    for name,blob in contents.items():
        if not name.startswith('word/') or not name.endswith('.xml'):continue
        root=xml(blob)
        for para in root.iter(W+'p'):
            text=paragraph_text(para)
            tags=TAG.findall(text)
            if not tags:
                if '{{' in text or '}}' in text:errors.append('Incomplete placeholder in '+name)
                continue
            ancestors=list(para.iterancestors())
            for tag in tags:
                key=tag[2:-2]
                if key not in SUPPORTED:
                    unknown.add(tag);continue
                detected[key]+=1
                if name!='word/document.xml' or any(a.tag in (W+'txbxContent',W+'sdt') for a in ancestors):
                    errors.append(tag+' is in an unsupported location (headers/footers/text boxes/content controls).')
                tables=[a for a in ancestors if a.tag==W+'tbl']
                if len(tables)>1 or any(a.tag==W+'tc' and (list(a.iter(W+'gridSpan')) or list(a.iter(W+'vMerge'))) for a in ancestors):
                    errors.append(tag+' is inside a nested or merged table cell.')
                if any(list(para.iter(W+kind)) for kind in ('hyperlink','fldSimple','fldChar','instrText','sdt','ins','del')):
                    errors.append(tag+' must be in ordinary paragraph runs, not a field or hyperlink.')
                if key in BLOCKS:
                    if text.strip()!=tag:errors.append(tag+' must occupy its own paragraph in V1.')
                    if list(para.iter(W+'drawing')) or list(para.iter(W+'pict')):
                        errors.append(tag+' must not share its paragraph with a logo/image.')
                else:
                    position=0
                    spans=[(m.start(),m.end()) for m in re.finditer(re.escape(tag),text)]
                    for run in para.findall(W+'r'):
                        value=paragraph_text(run);end=position+len(value)
                        touched=any(position<b and end>a for a,b in spans)
                        if touched and any(e.tag in (W+'drawing',W+'pict',W+'fldChar',W+'object') for e in run.iter()):
                            errors.append(tag+' must not share a text run with an image/object/field.')
                        position=end
    missing=[key for key in SUPPORTED if not detected[key]]
    errors += ['Missing required placeholder {{'+key+'}}.' for key in sorted(REQUIRED) if not detected[key]]
    errors += ['Block placeholder {{'+key+'}} may appear only once.' for key in sorted(BLOCKS) if detected[key]>1]
    errors += ['Unsupported placeholder '+tag+'.' for tag in sorted(unknown)]
    optional=[key for key in missing if key not in REQUIRED]
    warnings=[]
    if optional:warnings.append('Missing optional fields will be appended under Additional procedure information: '+', '.join(optional)+'.')
    return dict(compatible=not errors,detected_placeholders=[k for k in SUPPORTED if detected[k]],
                missing_placeholders=missing,unsupported_placeholders=sorted(unknown),
                errors=list(dict.fromkeys(errors)),warnings=warnings)


def register_template(filename, data):
    if not filename or Path(filename).suffix.lower()!='.docx':
        raise HTTPException(400,'Upload a .docx file only; .doc and .docm are unsupported.')
    result=inspect_template(data)
    digest=hashlib.sha256(data).hexdigest()
    with UPLOAD_LOCK:
        for existing in list_templates():
            if existing['sha256']==digest:return dict(existing,already_uploaded=True)
        tid=str(uuid4());folder=filesystem_path(template_root()/tid);folder.mkdir(parents=True,exist_ok=False)
        with (folder/'original.docx').open('xb') as stream:stream.write(data)
        manifest=dict(id=tid,original_filename=PureWindowsPath(filename).name[:255],
                      sha256=digest,uploaded_at=datetime.now(timezone.utc).isoformat(),**result)
        save_new_json(folder/'manifest.json',manifest)
        return manifest


def load_template(template_id):
    root=filesystem_path(template_root());folder=root/str(UUID(str(template_id)))
    if root.is_symlink() or folder.is_symlink() or folder.resolve().parent!=root.resolve():
        raise HTTPException(409,'The saved template failed its path integrity check.')
    if not (folder/'manifest.json').is_file():raise HTTPException(404,'Company template not found.')
    manifest=read_json(folder/'manifest.json')
    if manifest['id']!=str(template_id) or (folder/'original.docx').is_symlink() or not (folder/'original.docx').is_file() or sha(folder/'original.docx')!=manifest['sha256']:
        raise HTTPException(409,'The saved template failed its integrity check.')
    return manifest,folder/'original.docx'


def list_templates():
    root=filesystem_path(template_root())
    if not root.exists():return []
    records=[]
    for folder in root.iterdir():
        try:
            UUID(folder.name)
            if (folder/'manifest.json').is_file():records.append(load_template(folder.name)[0])
        except (ValueError,HTTPException):continue
    # Keep the earliest verified original as the stable representative. Never
    # delete historical duplicates: existing exports may still reference them.
    unique={}
    for record in sorted(records,key=lambda r:(r['uploaded_at'],r['id'])):
        unique.setdefault(record['sha256'],record)
    return sorted(unique.values(),key=lambda r:r['uploaded_at'],reverse=True)
