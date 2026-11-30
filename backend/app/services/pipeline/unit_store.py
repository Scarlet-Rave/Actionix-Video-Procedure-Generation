"""Hash-verified SQL unit records + atomic files; no SQL transaction during inference."""
import hashlib,json,os,time,uuid
from pathlib import Path
from sqlalchemy import select
from sqlalchemy.orm import Session
from ...models import ProcessingUnit,ProcessingJob
from ...models.common import utcnow
from .common import PipelineError,read

def digest(value):return hashlib.sha256(json.dumps(value,sort_keys=True,separators=(',',':'),allow_nan=False).encode()).hexdigest()
def file_hash(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda:stream.read(1024*1024),b''):h.update(block)
    return h.hexdigest()
def atomic(path,value):
    path=Path(path);path.parent.mkdir(parents=True,exist_ok=True);temp=path.with_name(path.name+'.'+uuid.uuid4().hex+'.tmp')
    try:
        with temp.open('w',encoding='utf-8') as stream:
            json.dump(value,stream,ensure_ascii=False,allow_nan=False,indent=2);stream.flush();os.fsync(stream.fileno())
        os.replace(temp,path)
    finally:
        if temp.exists():temp.unlink()

class UnitStore:
    def __init__(self,engine,job_id,workspace,contract,semantic_contract=None):
        self.engine=engine;self.job_id=job_id;self.root=Path(workspace);self.contract=contract
        path=self.root/'units/contract.json'
        if path.exists():
            if read(path)!=dict(contract=contract):raise PipelineError('Persistent unit configuration/source hash changed; mixed replay refused')
        else:atomic(path,dict(contract=contract))
        self.semantic_kind='semantic';self.semantic_registry={};self.semantic_replanned=False
        if semantic_contract is not None:
            registry_path=self.root/'units/semantic_domains.json'
            registry=read(registry_path) if registry_path.exists() else {'contracts':{},'current':None}
            self.semantic_kind='s_'+semantic_contract[:12]
            if registry['current']!=self.semantic_kind:
                old=registry['current'];archive=self.root/'semantic_revisions'/((old or 'legacy')+'-'+uuid.uuid4().hex[:8])
                archive.mkdir(parents=True,exist_ok=False)
                import shutil
                for source in (self.root/'execution.json',self.root/'failure.log',*(self.root/'semantic_interpretation').glob('*.json')):
                    if source.is_file():shutil.copy2(source,archive/source.name)
                registry.update(current=self.semantic_kind,needs_replan=True,last_archive=str(archive))
            if self.semantic_kind in registry['contracts'] and registry['contracts'][self.semantic_kind]!=semantic_contract:raise PipelineError('Semantic namespace hash collision')
            registry['contracts'][self.semantic_kind]=semantic_contract
            atomic(registry_path,registry);self.semantic_registry=registry['contracts'];self.semantic_replanned=registry.get('needs_replan',False)
        self.verify_saved()
    def physical_kind(self,kind):return self.semantic_kind if kind=='semantic' else kind
    def contract_for(self,kind):
        if kind in ('local','semantic'):return self.contract
        if kind in self.semantic_registry:return self.semantic_registry[kind]
        raise PipelineError('Unknown persisted semantic namespace; refusing mixed replay')
    def batch_root(self,folder):return Path(folder) if self.semantic_kind=='semantic' else Path(folder)/self.semantic_kind
    def mark_semantic_ready(self):
        if self.semantic_kind!='semantic':
            path=self.root/'units/semantic_domains.json';value=read(path);value['needs_replan']=False;atomic(path,value)
            self.semantic_replanned=False
    def verify_saved(self):
        # Runs before any resumed stage, even when the enclosing local or
        # semantic stage has already completed and would otherwise be skipped.
        with Session(self.engine) as session:
            rows=session.scalars(select(ProcessingUnit).where(ProcessingUnit.processing_job_id==self.job_id,ProcessingUnit.status=='completed')).all()
            for row in rows:
                expected=self.root/'units'/row.kind/f'{row.unit_index:05}.json'
                if row.configuration_hash!=self.contract_for(row.kind):raise PipelineError('Completed unit configuration hash mismatch')
                if not expected.is_file() or not row.artifact_path or Path(row.artifact_path).resolve()!=expected.resolve():raise PipelineError('Completed unit artifact is missing or moved')
                if file_hash(expected)!=row.artifact_hash:raise PipelineError('Completed unit artifact checksum changed')
                value=read(expected)
                if (value.get('unit_id'),value.get('configuration_hash'),value.get('input_hash'))!=(row.id,self.contract_for(row.kind),row.input_hash) or digest(value['payload'])!=value['payload_hash']:
                    raise PipelineError('Completed unit checkpoint ownership/payload mismatch')
    def rows(self,kind):
        kind=self.physical_kind(kind)
        with Session(self.engine,expire_on_commit=False) as session:
            return session.scalars(select(ProcessingUnit).where(ProcessingUnit.processing_job_id==self.job_id,ProcessingUnit.kind==kind).order_by(ProcessingUnit.unit_index)).all()
    def progress(self,message,percent):
        atomic(self.root/'progress.json',dict(detail=message,progress_percent=percent,updated_at=utcnow().isoformat()))
        with Session(self.engine) as session:
            job=session.get(ProcessingJob,self.job_id)
            if job is None:raise PipelineError('Persistent unit requires its existing ProcessingJob')
            job.progress_percent=max(job.progress_percent,percent);session.commit()
    def semantic_state(self,status):
        with Session(self.engine) as session:
            for row in session.scalars(select(ProcessingUnit).where(ProcessingUnit.processing_job_id==self.job_id,ProcessingUnit.kind=='local')):
                row.semantic_status=status
            session.commit()
    def register(self,kind,index,spec,input_hash):
        kind=self.physical_kind(kind);expected_contract=self.contract_for(kind)
        with Session(self.engine,expire_on_commit=False) as session:
            row=session.scalar(select(ProcessingUnit).where(ProcessingUnit.processing_job_id==self.job_id,ProcessingUnit.kind==kind,ProcessingUnit.unit_index==index))
            if row is None:
                row=ProcessingUnit(processing_job_id=self.job_id,kind=kind,unit_index=index,status='pending',configuration_hash=expected_contract,input_hash=input_hash,specification=spec)
                session.add(row);session.commit()
            if row.configuration_hash!=self.contract_for(row.kind) or row.input_hash!=input_hash or row.specification!=spec:raise PipelineError('Persistent unit input/configuration hash mismatch; mixed replay refused')
            return row.id,row.artifact_hash,row.status
    def run(self,kind,index,spec,input_hash,compute,validate):
        kind=self.physical_kind(kind);expected_contract=self.contract_for(kind)
        path=self.root/'units'/kind/f'{index:05}.json'
        unit_id,old_hash,status=self.register(kind,index,spec,input_hash)
        if path.exists():
            envelope=read(path)
            if old_hash and file_hash(path)!=old_hash:raise PipelineError('Completed unit artifact checksum changed')
            if (envelope.get('unit_id'),envelope.get('configuration_hash'),envelope.get('input_hash'))!=(unit_id,expected_contract,input_hash):raise PipelineError('Unit checkpoint ownership/hash mismatch')
            if digest(envelope['payload'])!=envelope['payload_hash']:raise PipelineError('Unit payload checksum mismatch')
            errors=validate(envelope['payload'])
            if errors:raise PipelineError('Cached unit validation failed: '+'; '.join(errors))
            self._complete(unit_id,path,envelope['metrics'])
            return envelope['payload']
        if status=='completed':raise PipelineError('Completed unit artifact is missing; refusing silent re-inference')
        with Session(self.engine) as session:
            row=session.get(ProcessingUnit,unit_id)
            if row.status=='processing':
                row.retry_history=list(row.retry_history or [])+[dict(attempt=row.attempt_count,error_type='Interrupted',error='Previous unit attempt interrupted before checkpoint completion',at=utcnow().isoformat())]
            row.status='processing';row.attempt_count+=1;row.started_at=utcnow();row.completed_at=None;row.error=None;session.commit()
        started=time.perf_counter()
        try:
            payload,metrics=compute();errors=validate(payload)
            if errors:raise PipelineError('Persistent unit validation failed: '+'; '.join(errors))
            metrics=dict(metrics,duration_seconds=time.perf_counter()-started)
            atomic(path,dict(unit_id=unit_id,configuration_hash=expected_contract,input_hash=input_hash,payload_hash=digest(payload),payload=payload,metrics=metrics))
            self._complete(unit_id,path,metrics);return payload
        except Exception as error:
            with Session(self.engine) as session:
                row=session.get(ProcessingUnit,unit_id);row.status='failed';row.error=str(error);row.completed_at=utcnow()
                row.retry_history=list(row.retry_history or [])+[dict(attempt=row.attempt_count,error_type=type(error).__name__,error=str(error),at=utcnow().isoformat(),elapsed_seconds=time.perf_counter()-started)]
                session.commit()
            raise
    def _complete(self,unit_id,path,metrics):
        with Session(self.engine) as session:
            row=session.get(ProcessingUnit,unit_id)
            if row.status!='completed':row.completed_at=utcnow()
            row.status='completed';row.artifact_path=str(path);row.artifact_hash=file_hash(path);row.metrics=metrics
            row.error=None
            if row.kind=='semantic' or row.kind.startswith('s_'):row.semantic_status='completed'
            session.commit()

def store_for(ctx):
    if '_unit_store' not in ctx.data:
        factory=getattr(ctx.client,'unit_store_factory',None)
        if factory is None:raise PipelineError('Durable Qwen unit store is not configured by the active runner')
        ctx.data['_unit_store']=factory(ctx)
    return ctx.data['_unit_store']
