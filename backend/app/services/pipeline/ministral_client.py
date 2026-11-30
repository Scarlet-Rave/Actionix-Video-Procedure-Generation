"""One request per segment, pinned local model, durable errors; no legacy LLMs."""
import base64
import hashlib
import io
import json
import math
import time
from pathlib import Path
import requests
from PIL import Image
from .common import PipelineError,save
from .ministral_config import MODEL,MODEL_DIGEST,settings

SYSTEM='Return one complete JSON object matching the schema. Use only supplied visual and machine evidence. Preserve uncertainty. Do not infer hidden intent, tool identity, tightening, loosening or installation. Instructions must describe only the selected canonical motion, in English and Malay. No extra prose.'

def strict_json(raw):
    def pairs(items):
        out={}
        for k,v in items:
            if k in out:raise ValueError('Duplicate JSON key')
            out[k]=v
        return out
    return json.loads(raw,object_pairs_hook=pairs,parse_constant=lambda _:(_ for _ in ()).throw(ValueError('Nonfinite JSON')))

def image_bytes(path,config):
    with Image.open(path) as image:
        image=image.convert('RGB');image.thumbnail((config.image_max_side,config.image_max_side))
        stream=io.BytesIO();image.save(stream,format='JPEG',quality=85)
        return stream.getvalue()

def build_request(prompt,schema,images,config=None):
    config=config or settings()
    if not 1<=len(images)<=config.keyframes_per_segment:raise PipelineError('Invalid key-frame count')
    content=prompt+'\nJSON schema:'+json.dumps(schema,separators=(',',':'))
    text_bytes=len((SYSTEM+content).encode('utf-8'))
    if text_bytes>config.max_text_bytes:raise PipelineError('Compact Ministral text budget exceeded; no request sent.')
    # Conservative planning estimate, not an exact multimodal token counter.
    budget=math.ceil(text_bytes/2)+len(images)*config.estimated_vision_tokens_per_image+config.num_predict
    if budget>config.num_ctx:raise PipelineError('Estimated Ministral input/output budget exceeds configured context; no request sent.')
    payload=dict(model=MODEL,messages=[dict(role='system',content=SYSTEM),dict(role='user',content=content,
        images=[base64.b64encode(image_bytes(p,config)).decode('ascii') for p in images])],format=schema,stream=False,
        keep_alive='10m',options=dict(temperature=0,seed=42,num_ctx=config.num_ctx,num_predict=config.num_predict))
    return payload,dict(text_utf8_bytes=text_bytes,estimated_total_tokens_including_output=budget,
        estimate_is_not_exact=True,image_count=len(images),image_max_side=config.image_max_side)

class Ministral:
    def __init__(self,url='http://127.0.0.1:11434',config=None):
        self.url=url.rstrip('/');self.config=config or settings();self.session=requests.Session();self.session.trust_env=False

    def preflight(self):
        r=self.session.get(self.url+'/api/tags',timeout=15);r.raise_for_status()
        found=next((m for m in r.json()['models'] if m['name']==MODEL),None)
        if not found or found['digest']!=MODEL_DIGEST:raise PipelineError('Pinned Ministral model is missing or digest changed.')

    def release(self):
        r=self.session.post(self.url+'/api/generate',json={'model':MODEL,'stream':False,'keep_alive':0},timeout=60);r.raise_for_status()

    def generate(self,prompt,schema,images,folder,validator):
        folder=Path(folder);folder.mkdir(parents=True,exist_ok=True)
        payload,budget=build_request(prompt,schema,images,self.config)
        encoded=json.dumps(payload,sort_keys=True,separators=(',',':')).encode()
        fingerprint=hashlib.sha256(encoded).hexdigest()
        if (folder/'validated.json').exists():
            prior=strict_json((folder/'request-audit.json').read_text())
            if prior['request_sha256']!=fingerprint:raise PipelineError('Cached segment input changed; refusing semantic replay.')
            data=strict_json((folder/'validated.json').read_text());errors=validator(data)
            if errors:raise PipelineError('Cached Ministral segment failed validation.')
            return data
        if (folder/'request-audit.json').exists():
            raise PipelineError('Segment already attempted; explicit technical recovery is required, not automatic semantic replay.')
        save(folder/'request-audit.json',dict(model=MODEL,model_digest=MODEL_DIGEST,request_sha256=fingerprint,
            prompt=prompt,schema=schema,images=[str(p) for p in images],options=payload['options'],budget=budget))
        start=time.perf_counter()
        try:
            r=self.session.post(self.url+'/api/chat',json=payload,timeout=(15,600))
            save(folder/'http-response.json',dict(status_code=r.status_code,body=r.text))
            r.raise_for_status();response=r.json()
            save(folder/'response.json',response)
            raw=response.get('message',{}).get('content','');(folder/'raw.txt').write_text(raw,encoding='utf-8')
            data=strict_json(raw);errors=validator(data)
            if response.get('done_reason')!='stop':errors.append('Output incomplete')
            save(folder/'validation.json',dict(errors=errors,success=not errors))
            if errors:raise PipelineError('Ministral output failed deterministic validation: '+'; '.join(errors))
            save(folder/'validated.json',data)
            return data
        except requests.RequestException as error:
            raise PipelineError('Local Ministral request failed; original HTTP details preserved in job artifacts.') from error
        except (ValueError,TypeError,KeyError) as error:
            raise PipelineError('Ministral response was not a complete strict JSON object.') from error
        finally:save(folder/'timing.json',dict(elapsed_seconds=time.perf_counter()-start,model=MODEL))

    def close(self):
        try:self.release()
        finally:self.session.close()
