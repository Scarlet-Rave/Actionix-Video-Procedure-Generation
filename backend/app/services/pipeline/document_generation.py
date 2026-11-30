import hashlib
from .common import research, save, PipelineError


def render_procedure(source, path, folder, review_note=None):
    """Shared deterministic renderer; source is an immutable JSON snapshot."""
    folder.mkdir(parents=True, exist_ok=True)
    renderer=research('generate_procedure_documents')
    content=renderer.blocks(source)
    for step in reversed(source['procedure_steps']):
        if step.get('instruction_ms'):
            index=content.index(('h2', f"Step {step['step_number']}"))
            current=step.get('instruction_en')==step['instruction']
            content.insert(index+2, ('body','Malay: '+step['instruction_ms'] if current else 'Malay translation requires review after English edit.'))
            for warning in reversed(step.get('warnings',[])):
                content.insert(index+3,('body','Warning: '+warning))
    if review_note:
        content.insert(1, ('body', review_note))
        # Review documents also show the editable action field verbatim.
        # Initial pipeline document formatting is unchanged.
        for step in reversed(source['procedure_steps']):
            index=content.index(('h2', f"Step {step['step_number']}"))
            content.insert(index+2, ('detail', 'Action: '+step['action']))
    # Preserve tool identity uncertainty in both documents as well as in JSON.
    index=next(i for i,b in enumerate(content) if b==('h1','Procedure Steps'))
    notes=[]
    for tool in source['tools']:
        notes.extend([('detail','Tool identity status: '+tool['identity_status']),
            ('body','Tool uncertainty: '+tool['uncertainty'])])
    content[index:index]=notes
    docx=folder/'generated_procedure.docx'; pdf=folder/'generated_procedure.pdf'
    digest=hashlib.sha256(path.read_bytes()).hexdigest()
    renderer.word_document(content,docx)
    # Word and ReportLab paginate independently. Modest academic spacing avoids
    # an orphaned final bullet in native Word without changing any source text.
    from docx import Document
    from docx.shared import Pt
    word=Document(docx)
    normal=word.styles['Normal']
    normal.font.size=Pt(10)
    normal.paragraph_format.line_spacing=1.05
    normal.paragraph_format.space_after=Pt(5)
    for name in ('Heading 1','Heading 2','Heading 3'):
        word.styles[name].paragraph_format.space_before=Pt(10)
        word.styles[name].paragraph_format.space_after=Pt(5)
    for index,paragraph in enumerate(word.paragraphs[:-1]):
        if paragraph.style.name=='List Bullet' and word.paragraphs[index+1].style.name=='List Bullet':
            paragraph.paragraph_format.keep_with_next=True
    word.save(docx)
    renderer.pdf_document(content,pdf)
    audit=renderer.validate(source,content,docx,pdf,digest,path)
    save(folder/'validation.json',audit)
    if not audit['validation_success']:
        raise PipelineError('Generated document content failed deterministic validation.')
    return {'docx':docx, 'pdf':pdf}


def run(ctx):
    ctx.data['documents']=render_procedure(ctx.data['procedure'], ctx.data['procedure_path'], ctx.folder('documents'))
    return list(ctx.data['documents'].items())
