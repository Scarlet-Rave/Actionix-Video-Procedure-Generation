"""Official Google Gen AI SDK; strict JSON, bounded transient retries, no secret persistence."""
import hashlib,io,json,os,time,random
from pathlib import Path
from PIL import Image
from .common import PipelineError,read,save
from .gemini_config import settings

def strict_json(raw):
    def pairs(items):
        result={}
        for key,value in items:
            if key in result:raise ValueError('Duplicate JSON property')
            result[key]=value
        return result
    value=json.loads(raw,object_pairs_hook=pairs,parse_constant=lambda _:(_ for _ in ()).throw(ValueError('Non-finite JSON')))
    if not isinstance(value,dict):raise ValueError('JSON object required')
    return value

def image_bytes(path,config):
    with Image.open(path) as image:
        image=image.convert('RGB');image.thumbnail((config.image_max_side,config.image_max_side))
        output=io.BytesIO();image.save(output,format='JPEG',quality=85)
        return output.getvalue()

def create_sdk(config):
    # Explicit argument prevents GOOGLE_API_KEY or cloud credentials taking precedence.
    key=os.environ.get('GEMINI_API_KEY','').strip()
    if not key:raise PipelineError('GEMINI_API_KEY is missing; hybrid inference was not sent.')
    try:
        from google import genai
        from google.genai import types
        return genai.Client(api_key=key,vertexai=False,http_options=types.HttpOptions(
            timeout=config.timeout_ms,retry_options=types.HttpRetryOptions(attempts=1)))
    except Exception:
        raise PipelineError('Gemini SDK initialization failed; check the non-secret development configuration.') from None


def api_failure(error):
    """Classify by status/type only; never serialize provider error text."""
    import httpx,requests
    code=getattr(error,'code',None)
    if not isinstance(code,int):code=getattr(getattr(error,'response',None),'status_code',None)
    code=code if type(code) is int else None
    status=getattr(error,'status',None)
    if status is None:status=getattr(error,'code',None)
    status=getattr(status,'name',status)
    category=('authentication' if code in (401,403) else 'quota/rate limit' if code==429 or status=='RESOURCE_EXHAUSTED' else
        'model unavailable' if code==404 else 'service' if (code and code>=500) or status=='UNAVAILABLE' else 'network/API')
    if code is not None:
        retryable=code in (429,500,502,503,504)
    else:
        retryable=status in ('UNAVAILABLE','RESOURCE_EXHAUSTED','DEADLINE_EXCEEDED') or isinstance(error,
            (httpx.TransportError,requests.ConnectionError,requests.Timeout,TimeoutError,ConnectionError))
    return code,category,retryable

class Gemini:
    def __init__(self,config=None,sdk_factory=None):
        self.config=config or settings();self.sdk_factory=sdk_factory or create_sdk;self.sdk=None

    def preflight(self):
        if not os.environ.get('GEMINI_API_KEY','').strip():
            raise PipelineError('GEMINI_API_KEY is missing; hybrid inference was not sent.')
        try:
            from google import genai
        except ImportError:raise PipelineError('Install the official google-genai SDK for hybrid development.') from None

    def release(self):
        """Unload only resident local generative models; never load any model."""
        import requests
        with requests.Session() as session:
            session.trust_env=False
            try:
                response=session.get('http://127.0.0.1:11434/api/ps',timeout=5)
                response.raise_for_status();resident=response.json().get('models',[])
            except requests.ConnectionError:return  # Ollama is optional in hybrid mode.
            except (requests.RequestException,ValueError):
                raise PipelineError('Could not verify local model release before hybrid inference.') from None
            for model in resident:
                name=model.get('name') or model.get('model','')
                if name.split(':')[0].casefold() in ('qwen3-vl','deepseek-r1','gemma3','ministral-3'):
                    try:
                        r=session.post('http://127.0.0.1:11434/api/generate',json={'model':name,'stream':False,'keep_alive':0},timeout=30)
                        r.raise_for_status()
                    except requests.RequestException:
                        raise PipelineError('Local generative model release failed; Gemini request was not sent.') from None

    def generate(self,prompt,schema,images,folder,validator,segment_id='health',image_limit=None,request_estimates=None):
        self.preflight();folder=Path(folder);folder.mkdir(parents=True,exist_ok=True)
        limit=2 if image_limit is None else image_limit
        if not 1<=limit<=self.config.max_images_per_request:raise PipelineError('Invalid joint request image limit')
        if len(images)>limit:raise PipelineError('Gemini allows at most two keyframes per segment, within the joint global image budget.')
        blobs=[image_bytes(p,self.config) for p in images]
        fingerprint=hashlib.sha256(json.dumps(dict(model=self.config.model,prompt=prompt,schema=schema,
            images=[hashlib.sha256(b).hexdigest() for b in blobs],max_output_tokens=self.config.max_output_tokens),sort_keys=True).encode()).hexdigest()
        manifest=folder/'request_metadata.json'
        if manifest.exists():
            if read(manifest)['request_sha256']!=fingerprint:raise PipelineError('Cached Gemini request differs from current evidence/model; refusing reuse.')
            if (folder/'parsed.json').exists():
                cached=read(folder/'parsed.json')
                if validator(cached):raise PipelineError('Cached Gemini output no longer passes validation.')
                return cached
        else:
            save(manifest,dict(model=self.config.model,segment_id=segment_id,image_count=len(blobs),request_sha256=fingerprint,
                prompt_utf8_bytes=len(prompt.encode()),response_mime_type='application/json',schema=schema,automatic_retries=2,request_estimates=request_estimates))
        attempt=folder/'attempts'/str(len(list((folder/'attempts').glob('*')))+1)
        attempt.mkdir(parents=True,exist_ok=False)
        metadata=dict(model=self.config.model,segment_id=segment_id,image_count=len(blobs),request_sha256=fingerprint,
            prompt_tokens=None,candidate_tokens=None,total_tokens=None,thoughts_tokens=None,duration_seconds=0.,
            api_request_sent=False,validation_success=False,api_attempt_count=0,retry_count=0,final_error=None,request_estimates=request_estimates)
        started=time.perf_counter()
        try:
            from google.genai import types
            parts=[types.Part.from_text(text=prompt)]+[types.Part.from_bytes(data=b,mime_type='image/jpeg') for b in blobs]
            if self.sdk is None:self.sdk=self.sdk_factory(self.config)
            metadata['api_request_sent']=True
            response=self.request_with_retry(metadata,dict(model=self.config.model,contents=[types.Content(role='user',parts=parts)],
                config=types.GenerateContentConfig(response_mime_type='application/json',response_json_schema=schema,
                    max_output_tokens=self.config.max_output_tokens,temperature=0,
                    thinking_config=types.ThinkingConfig(thinking_level='low'),
                    automatic_function_calling=types.AutomaticFunctionCallingConfig(disable=True))))
            usage=getattr(response,'usage_metadata',None)
            for key,field in (('prompt_tokens','prompt_token_count'),('candidate_tokens','candidates_token_count'),
                              ('total_tokens','total_token_count'),('thoughts_tokens','thoughts_token_count')):
                metadata[key]=getattr(usage,field,None)
            raw=response.text or ''
            secret=os.environ.get('GEMINI_API_KEY','')
            if secret and secret in raw:raise PipelineError('Gemini output rejected by secret-persistence guard.')
            (attempt/'raw.txt').write_text(raw,encoding='utf-8')
            candidates=getattr(response,'candidates',None) or []
            finish=getattr(candidates[0],'finish_reason',None) if candidates else None
            metadata['finish_reason']=getattr(finish,'value',finish)
            try:data=strict_json(raw)
            except (ValueError,TypeError):
                metadata['validation_errors']=['Invalid structured JSON']
                raise PipelineError('Gemini returned invalid structured JSON; no fallback or automatic retry.') from None
            errors=validator(data)
            if metadata['finish_reason']!='STOP':errors=list(errors)+['Output incomplete or blocked']
            metadata['validation_errors']=errors
            if errors:raise PipelineError('Gemini output failed deterministic validation; see saved validation audit.')
            metadata['validation_success']=True
            save(attempt/'parsed.json',data);save(folder/'parsed.json',data)
            return data
        finally:
            metadata['duration_seconds']=time.perf_counter()-started
            if not metadata['validation_success'] and metadata.get('final_error') is None:
                metadata['final_error']='Gemini request/output was not accepted; see non-secret validation metadata.'
            save(attempt/'inference_metadata.json',metadata)

    def request_with_retry(self,metadata,request):
        # SDK retries remain disabled: this loop is the sole retry owner.
        metadata.update(api_attempts=[],api_attempt_count=0,retry_count=0,final_error=None)
        for number in range(1,4):
            started=time.perf_counter()
            try:
                response=self.sdk.models.generate_content(**request)
            except Exception as error:
                code,category,retryable=api_failure(error)
                retry=retryable and number<3
                delay=random.uniform(0.,2.**(number-1)) if retry else None
                metadata['api_attempts'].append(dict(attempt=number,duration_seconds=time.perf_counter()-started,
                    http_status=code,error_category=category,retryable=retryable,will_retry=retry,backoff_seconds=delay))
                metadata.update(api_attempt_count=number,retry_count=number-1,error_category=category,http_status=code)
                if retry:
                    time.sleep(delay)
                    continue
                message='Gemini '+category+' failure after '+str(number)+' API attempt(s); completed local stages remain saved. No fallback.'
                metadata['final_error']=message
                raise PipelineError(message) from None
            else:
                metadata['api_attempts'].append(dict(attempt=number,duration_seconds=time.perf_counter()-started,
                    http_status=200,success=True,will_retry=False))
                metadata.update(api_attempt_count=number,retry_count=number-1,final_error=None)
                metadata.pop('error_category',None);metadata.pop('http_status',None)
                return response

    def close(self):
        if self.sdk is not None:
            try:self.sdk.close()
            finally:self.sdk=None
