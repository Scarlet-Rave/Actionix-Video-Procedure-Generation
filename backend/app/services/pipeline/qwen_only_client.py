"""Local-only multimodal Ollama adapter; no Gemini state or other LLM loading."""
import base64,gc,hashlib,json,sys,time
from pathlib import Path
import requests
from .common import PipelineError,save,read
from .gemini_client import strict_json,image_bytes
from .qwen_only_config import MODEL,MODEL_DIGEST,settings

SYSTEM='Return only the minimal classification JSON. No reasoning text, instructions, explanations or repeated evidence. Preserve source IDs and uncertainty; never invent identities, intent or mechanical outcomes.'

def budget(prompt,schema,images,config):
    content=prompt+'\nJSON schema:'+json.dumps(schema,separators=(',',':'),ensure_ascii=False)
    text_bytes=len((SYSTEM+content).encode('utf-8'))
    estimated_input=text_bytes+len(images)*config.estimated_vision_tokens_per_image+512
    total=estimated_input+config.num_predict
    return dict(image_count=len(images),text_and_schema_utf8_bytes=text_bytes,estimated_input_tokens=estimated_input,
        estimated_total_tokens=total,num_ctx=config.num_ctx,num_predict=config.num_predict,
        remaining_estimated_tokens=config.num_ctx-total,
        fits=text_bytes<=config.max_request_bytes and total<=config.num_ctx,
        estimate_is_not_exact=True,
        estimate_method='Conservative UTF-8 byte text bound + 1024 per <=384px image + 512 chat/envelope margin + reserved output; not exact multimodal tokenization')

def build_request(prompt,schema,images,config):
    if not 1<=len(images)<=config.max_images_per_request:raise PipelineError('Qwen keyframes must fit the global image budget')
    estimate=budget(prompt,schema,images,config)
    if not estimate['fits']:
        raise PipelineError('Qwen3-VL 8B preflight budget exceeded before inference: estimated '+str(estimate['estimated_total_tokens'])+
            ' total tokens including reserved output versus num_ctx='+str(config.num_ctx)+'; request not sent.')
    payload=dict(model=MODEL,messages=[dict(role='system',content=SYSTEM),dict(role='user',
        content=prompt+'\nJSON schema:'+json.dumps(schema,separators=(',',':'),ensure_ascii=False),
        images=[base64.b64encode(image_bytes(p,config)).decode('ascii') for p in images])],
        format=schema,think=False,stream=False,keep_alive='5m',options=dict(temperature=0,seed=42,num_ctx=config.num_ctx,num_predict=config.num_predict))
    return payload,estimate

def safe_cuda_cleanup():
    gc.collect()
    if 'torch' in sys.modules:
        cuda=sys.modules['torch'].cuda
        if cuda.is_available():
            cuda.synchronize();cuda.empty_cache()

class QwenOnly:
    def __init__(self,url='http://127.0.0.1:11434',config=None,session=None):
        self.url=url.rstrip('/');self.config=config or settings()
        self.session=session or requests.Session();self.session.trust_env=False

    def preflight(self):
        try:
            response=self.session.get(self.url+'/api/tags',timeout=15);response.raise_for_status()
            model=next((m for m in response.json()['models'] if m['name']==MODEL),None)
        except (requests.RequestException,ValueError,KeyError):
            raise PipelineError('Local Ollama metadata is unavailable for Qwen3-VL 8B.') from None
        if not model or model.get('digest')!=MODEL_DIGEST:
            raise PipelineError('Exact installed '+MODEL+' model is missing or its digest changed; no fallback. Install with: ollama pull '+MODEL)

    def resident(self):
        try:
            response=self.session.get(self.url+'/api/ps',timeout=15);response.raise_for_status()
            return response.json().get('models',[])
        except (requests.RequestException,ValueError):raise PipelineError('Cannot verify local semantic model residency.') from None

    def unload(self,names):
        for name in names:
            try:
                response=self.session.post(self.url+'/api/generate',json=dict(model=name,stream=False,keep_alive=0),timeout=60)
                response.raise_for_status()
            except requests.RequestException:raise PipelineError('Local semantic model unload failed; no next-model inference was sent.') from None

    def release(self):
        # A keep_alive=0 request is made only for an already-resident owned model.
        owned=[m.get('name') or m.get('model','') for m in self.resident()]
        owned=[name for name in owned if name.split(':')[0].casefold() in ('qwen3-vl','deepseek-r1','gemma3','ministral-3')]
        self.unload(owned)

    def prepare_semantic(self):
        safe_cuda_cleanup()
        names=[m.get('name') or m.get('model','') for m in self.resident()]
        others=[name for name in names if name!=MODEL]
        owned=[name for name in others if name.split(':')[0].casefold() in ('qwen3-vl','deepseek-r1','gemma3','ministral-3')]
        self.unload(owned)
        if any((m.get('name') or m.get('model',''))!=MODEL for m in self.resident()):
            raise PipelineError('Another local model is resident; refusing concurrent large semantic inference.')

    def finish_semantic(self):
        names=[m.get('name') or m.get('model','') for m in self.resident()]
        if MODEL in names:self.unload([MODEL])

    def generate(self,prompt,schema,images,folder,validator,segment_id='joint-batch',image_limit=None,request_estimates=None):
        folder=Path(folder);folder.mkdir(parents=True,exist_ok=True)
        payload,estimate=build_request(prompt,schema,images,self.config)
        fingerprint=hashlib.sha256(json.dumps(payload,sort_keys=True,separators=(',',':')).encode()).hexdigest()
        audit=folder/'request_metadata.json'
        if audit.exists():
            if read(audit)['request_sha256']!=fingerprint:raise PipelineError('Cached Qwen request changed; refusing mixed semantic replay.')
            if (folder/'parsed.json').exists():
                result=read(folder/'parsed.json')
                if validator(result):raise PipelineError('Cached Qwen output no longer validates')
                return result
        else:
            save(audit,dict(model=MODEL,model_digest=MODEL_DIGEST,segment_id=segment_id,image_count=len(images),
                request_sha256=fingerprint,options=payload['options'],schema=schema,budget=estimate))
        self.preflight();self.prepare_semantic()
        attempt=folder/'attempts'/str(len(list((folder/'attempts').glob('*')))+1);attempt.mkdir(parents=True,exist_ok=False)
        metadata=dict(model=MODEL,model_digest=MODEL_DIGEST,segment_id=segment_id,image_count=len(images),
            request_sha256=fingerprint,request_estimates=estimate,prompt_tokens=None,candidate_tokens=None,total_tokens=None,
            thoughts_tokens=None,api_request_sent=False,api_attempt_count=0,retry_count=0,validation_success=False,final_error=None)
        start=time.perf_counter()
        try:
            metadata.update(api_request_sent=True,api_attempt_count=1)
            try:
                response=self.session.post(self.url+'/api/chat',json=payload,timeout=(15,self.config.timeout_seconds))
                metadata['http_status']=response.status_code
                (attempt/'http_response.txt').write_text(response.text,encoding='utf-8')
                response.raise_for_status();data=response.json()
            except (requests.RequestException,ValueError) as error:
                metadata['exception_type']=type(error).__name__
                metadata['exception_message']=str(error)
                raise PipelineError('Local Qwen3-VL 8B request failed; completed local stages remain saved. No automatic semantic retry.') from None
            save(attempt/'response.json',data)
            metadata['prompt_tokens']=data.get('prompt_eval_count');metadata['candidate_tokens']=data.get('eval_count')
            if metadata['prompt_tokens'] is not None and metadata['candidate_tokens'] is not None:
                metadata['total_tokens']=metadata['prompt_tokens']+metadata['candidate_tokens']
            metadata.update(done_reason=data.get('done_reason'),load_seconds=data.get('load_duration',0)/1e9,
                evaluation_seconds=data.get('eval_duration',0)/1e9)
            raw=data.get('message',{}).get('content','');(attempt/'raw.txt').write_text(raw,encoding='utf-8')
            if data.get('done_reason')=='length':
                raise PipelineError('Qwen3-VL 8B output truncated: generation reached the configured output-token budget (num_predict='+str(self.config.num_predict)+'); no JSON parsing or validation attempted.')
            try:result=strict_json(raw)
            except (ValueError,TypeError):raise PipelineError('Qwen3-VL 8B returned malformed structured JSON.') from None
            errors=validator(result)
            if data.get('done_reason')!='stop' or data.get('done') is not True:errors=list(errors)+['Output incomplete']
            metadata['validation_errors']=errors
            if errors:raise PipelineError('Qwen3-VL 8B output failed strict deterministic validation; see preserved audit.')
            metadata['validation_success']=True;save(attempt/'parsed.json',result);save(folder/'parsed.json',result)
            return result
        except PipelineError as error:
            metadata['final_error']=str(error);raise
        finally:
            metadata['duration_seconds']=time.perf_counter()-start;save(attempt/'inference_metadata.json',metadata)

    def close(self):
        try:self.finish_semantic()
        finally:self.session.close()
