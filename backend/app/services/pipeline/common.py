import base64
import gc
import hashlib
import importlib
import json
import math
import sys
import time
from dataclasses import dataclass, field
from pathlib import Path
from ..project_paths import resolve_project_path

import requests

PROJECT = Path(__file__).resolve().parents[4]
EXPERIMENTS = PROJECT / 'experiments'
EXPERIMENT_PYTHON = EXPERIMENTS / 'Python'
QWEN = 'qwen3-vl:8b'
DEEPSEEK = 'deepseek-r1:14b'


class PipelineError(RuntimeError):
    """Message is intentionally suitable for the public job API."""


def research(name):
    sys.dont_write_bytecode = True
    if str(EXPERIMENT_PYTHON) not in sys.path:
        sys.path.insert(0, str(EXPERIMENT_PYTHON))
    return importlib.import_module(name)


def research_available(*names):
    """The research scripts are not part of the public repository."""
    return all((EXPERIMENT_PYTHON / f'{name}.py').is_file() for name in names)


def save(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, indent=2, ensure_ascii=False, allow_nan=False), encoding='utf-8')
    return path


def preflight_dependencies():
    names=('torch','groundingdino','mediapipe','cv2','PIL','matplotlib','docx','reportlab','pypdf')
    missing=[name for name in names if importlib.util.find_spec(name) is None]
    if missing:
        raise PipelineError('Pipeline dependencies are missing: '+', '.join(missing))
    assets=(PROJECT/'models/mediapipe/hand_landmarker.task',
        PROJECT/'GroundingDINO/groundingdino/config/GroundingDINO_SwinT_OGC.py',
        PROJECT/'GroundingDINO/groundingdino/models/GroundingDINO/weights/groundingdino_swint_ogc.pth')
    if any(not path.is_file() for path in assets):
        raise PipelineError('Required local detector configuration or model files are missing.')


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def metadata(video):
    import cv2
    cap = cv2.VideoCapture(str(video))
    try:
        if not cap.isOpened():
            raise PipelineError('Uploaded file cannot be decoded as video.')
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        fps = cap.get(cv2.CAP_PROP_FPS)
        width, height = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        if total < 1 or not math.isfinite(fps) or fps <= 0 or min(width, height) <= 0:
            raise PipelineError('Uploaded video has invalid metadata.')
        return dict(video=str(video), total_frames=total, fps=fps, width=width, height=height, duration_seconds=total/fps)
    finally:
        cap.release()


class Ollama:
    def __init__(self, url='http://127.0.0.1:11434'):
        self.url = url.rstrip('/')
        self.session = requests.Session()
        self.session.trust_env = False
        self.active = None

    def preflight(self):
        try:
            response = self.session.get(self.url+'/api/tags', timeout=15)
            response.raise_for_status()
            names = {m['name'] for m in response.json()['models']}
        except requests.RequestException as error:
            raise PipelineError('Local Ollama is unavailable.') from error
        missing = {QWEN, DEEPSEEK}-names
        if missing:
            raise PipelineError('Required Ollama models are missing: '+', '.join(sorted(missing)))

    def release(self):
        # Release only the two models this application owns, never download or
        # unload unrelated models. Required before switching to the detector.
        for name in (QWEN, DEEPSEEK):
            response = self.session.post(self.url+'/api/generate', json={
                'model': name, 'stream': False, 'keep_alive': 0}, timeout=60)
            response.raise_for_status()
        self.active = None

    def runtime_limits(self,model,tokens,attempt):
        return 8192,tokens if attempt==1 else max(tokens,8192)

    def check_request_budget(self,model,messages,folder,attempt):
        pass

    def interpret(self, model, prompt, schema, validator, folder, images=(), tokens=8192, normalizer=None):
        folder = Path(folder)
        folder.mkdir(parents=True, exist_ok=True)
        if self.active and self.active != model:
            self.release()
        messages = [{'role':'system','content':
            'You are a conservative evidence analyst. Use only supplied evidence, preserve uncertainty, '
            'keep reasoning concise, and return complete JSON only matching the required schema.'},
            {'role': 'user', 'content': prompt+'\nRequired JSON schema: '+json.dumps(schema)}]
        if images:
            messages[1]['images'] = [base64.b64encode(resolve_project_path(p).read_bytes()).decode('ascii') for p in images]
        save(folder/'request_metadata.json', {'model': model, 'prompt': prompt, 'schema': schema,
            'images': [str(p) for p in images], 'temperature': 0, 'keep_alive': '10m',
            'initial_token_budget':self.runtime_limits(model,tokens,1)[1],
            'corrective_token_budget':self.runtime_limits(model,tokens,2)[1]})
        attempts = []
        for attempt in (1, 2):
            num_ctx,num_predict=self.runtime_limits(model,tokens,attempt)
            self.check_request_budget(model,messages,folder,attempt)
            started = time.perf_counter()
            response = self.session.post(self.url+'/api/chat', json={
                'model': model, 'messages': messages, 'format': schema, 'stream': False,
                'think': model == DEEPSEEK, 'keep_alive': '10m',
                'options': {'temperature': 0, 'seed': 42, 'num_ctx': num_ctx,
                    'num_predict':num_predict}}, timeout=(15, 1800))
            response.raise_for_status()
            response = response.json()
            self.active = model
            raw = response.get('message', {}).get('content', '')
            (folder/f'attempt_{attempt}_raw.txt').write_bytes(raw.encode('utf-8'))
            save(folder/f'attempt_{attempt}_response.json', response)
            parsed, parse_error = research('build_vlm_segment_interpretations').strict_parse(raw)
            normalization=None
            if parse_error is None and normalizer is not None:
                parsed,normalization=normalizer(parsed)
            errors = validator(parsed) if parse_error is None else ['Invalid JSON']
            if response.get('done_reason') != 'stop':
                errors = list(errors)+['Output incomplete']
            if normalization is not None:
                save(folder/f'attempt_{attempt}_normalization.json',dict(normalization,
                    source_raw_file=f'attempt_{attempt}_raw.txt',
                    source_raw_sha256=hashlib.sha256(raw.encode('utf-8')).hexdigest(),
                    validation_errors=errors,validation_success=not errors))
                if normalization['repair_applied']:
                    save(folder/f'attempt_{attempt}_normalized.json',parsed)
            attempts.append(dict(inference_seconds=time.perf_counter()-started, parsing_success=parse_error is None,
                validation_errors=errors, load_seconds=response.get('load_duration', 0)/1e9,
                done_reason=response.get('done_reason'),eval_count=response.get('eval_count'),
                prompt_eval_count=response.get('prompt_eval_count')))
            if normalization is not None:
                attempts[-1].update(deterministic_repair_applied=normalization['repair_applied'],
                    normalization_audit=f'attempt_{attempt}_normalization.json')
            save(folder/'inference_metadata.json', {'model': model, 'attempts': attempts,
                'inference_time_seconds': sum(a['inference_seconds'] for a in attempts), 'corrective_retries': attempt-1})
            if not errors:
                save(folder/'parsed.json', parsed)
                return parsed
            messages += [{'role': 'assistant', 'content': raw}, {'role': 'user', 'content':
                'Return complete valid JSON only. Correct these errors without inventing semantic content: '+json.dumps(errors)}]
        raise PipelineError('Model output failed validation after one corrective retry.')

    def close(self):
        try:
            self.release()
        finally:
            self.session.close()


@dataclass
class Context:
    video: Path
    workspace: Path
    client: Ollama
    data: dict = field(default_factory=dict)
    detector: object = None

    def folder(self, stage):
        path = self.workspace / stage
        path.mkdir(parents=True, exist_ok=True)
        return path

    def release_detector(self):
        self.detector = None
        gc.collect()
        if 'torch' in sys.modules:
            sys.modules['torch'].cuda.empty_cache()

    def close(self):
        self.release_detector()
        self.client.close()
