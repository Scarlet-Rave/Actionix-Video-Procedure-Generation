"""Offline token preflight for the installed development DeepSeek model.

Vocabulary-only native loading: no Ollama requests, tensor allocation, inference
context, downloads or generated tokens. Fail closed if the verified ABI/model or
effective Ollama chat template changes; never substitute a character estimate.
"""
import atexit
import ctypes
import hashlib
import json
import os
import threading
from functools import lru_cache
from pathlib import Path
from .common import PipelineError

NUM_CTX=12288
NUM_PREDICT=2048
MODEL_BLOB='6e9f90f02bb3b39b59e81916e8cfce9deb45aeaeb9a54a5be4414486b907dc1e'
TEMPLATE_BLOB='c5ad996bda6eed4df6e3b605a9869647624851ac248209d22fd5e2c0cc1121d3'
DLL_SHA256='67e303346361b69a88b63b8c3812bbb3574879e46d01a13d246b55c7e0dccae0'
LOCK=threading.RLock()

def render_messages(messages):
    # Exact supported conversation shape of common.Ollama.interpret (think=true).
    # BOS is added explicitly, as in the GGUF template; native add_special=False.
    if not messages or messages[0].get('role')!='system' or messages[-1].get('role')!='user':
        raise ValueError('Unsupported DeepSeek conversation shape')
    parts=['<｜begin▁of▁sentence｜>']
    for index,message in enumerate(messages):
        if set(message)!={'role','content'} or not isinstance(message['content'],str):
            raise ValueError('Unsupported DeepSeek message fields')
        role=message['role'];content=message['content']
        if role=='system' and index==0:parts.append(content)
        elif role=='user':parts.extend(('<｜User｜>',content))
        elif role=='assistant':parts.extend(('<｜Assistant｜>',content,'<｜end▁of▁sentence｜>'))
        else:raise ValueError('Unsupported DeepSeek message role')
    parts.append('<｜Assistant｜>')
    return ''.join(parts)

@lru_cache(maxsize=1)
def _native_counter():
    root=Path(os.environ.get('OLLAMA_MODELS',str(Path.home()/'.ollama/models')))
    manifest=json.loads((root/'manifests/registry.ollama.ai/library/deepseek-r1/14b').read_text())
    layers={entry['mediaType']:entry['digest'] for entry in manifest['layers']}
    if layers.get('application/vnd.ollama.image.model')!='sha256:'+MODEL_BLOB or layers.get('application/vnd.ollama.image.template')!='sha256:'+TEMPLATE_BLOB:
        raise ValueError('Installed DeepSeek tokenizer/template changed')
    template=root/'blobs'/('sha256-'+TEMPLATE_BLOB)
    if hashlib.sha256(template.read_bytes()).hexdigest()!=TEMPLATE_BLOB:
        raise ValueError('Installed DeepSeek chat template integrity mismatch')
    # Sandboxed processes can receive a redirected LOCALAPPDATA; the per-user
    # Ollama installation remains under the real profile's AppData directory.
    candidates=[Path.home()/'AppData/Local/Programs/Ollama/lib/ollama',
        Path(os.environ.get('LOCALAPPDATA',str(Path.home()/'AppData/Local')))/'Programs/Ollama/lib/ollama']
    directory=next((p for p in candidates if (p/'libllama.dll').is_file()),candidates[0])
    dll=directory/'libllama.dll'
    if hashlib.sha256(dll.read_bytes()).hexdigest()!=DLL_SHA256:
        raise ValueError('Offline tokenizer ABI changed; re-verification required')
    search=os.add_dll_directory(str(directory));lib=ctypes.CDLL(str(dll))
    class Params(ctypes.Structure):_fields_=[('raw',ctypes.c_ubyte*256)]
    lib.llama_model_default_params.restype=Params;params=lib.llama_model_default_params()
    if (params.raw[72],params.raw[73],params.raw[74])!=(0,0,1):
        raise ValueError('Unexpected native vocabulary-only parameter layout')
    params.raw[72]=params.raw[73]=1 # vocab_only and no_alloc; never create a context
    lib.llama_model_load_from_file.argtypes=[ctypes.c_char_p,Params];lib.llama_model_load_from_file.restype=ctypes.c_void_p
    model=lib.llama_model_load_from_file(os.fsencode(root/'blobs'/('sha256-'+MODEL_BLOB)),params)
    if not model:raise ValueError('Vocabulary-only tokenizer could not load')
    lib.llama_model_free.argtypes=[ctypes.c_void_p]
    atexit.register(lib.llama_model_free,model)
    lib.llama_model_get_vocab.argtypes=[ctypes.c_void_p];lib.llama_model_get_vocab.restype=ctypes.c_void_p
    vocab=lib.llama_model_get_vocab(model)
    lib.llama_tokenize.argtypes=[ctypes.c_void_p,ctypes.c_char_p,ctypes.c_int32,ctypes.POINTER(ctypes.c_int32),ctypes.c_int32,ctypes.c_bool,ctypes.c_bool]
    lib.llama_tokenize.restype=ctypes.c_int32
    def count(text):
        data=text.encode('utf-8');tokens=(ctypes.c_int32*(len(data)+32))()
        n=lib.llama_tokenize(vocab,data,len(data),tokens,len(tokens),False,True)
        if n<0:raise ValueError('Offline tokenization failed')
        return n
    # Keep the DLL search handle alive together with the vocabulary.
    return count,search

def count_input_tokens(messages):
    try:
        rendered=render_messages(messages)
        with LOCK:return _native_counter()[0](rendered)
    except Exception as error:
        raise PipelineError('DeepSeek token preflight unavailable; request not sent: '+str(error)) from error

def budget(messages,num_ctx=NUM_CTX,num_predict=NUM_PREDICT):
    tokens=count_input_tokens(messages)
    return dict(input_tokens=tokens,num_ctx=num_ctx,num_predict=num_predict,
        required_tokens=tokens+num_predict,remaining_tokens=num_ctx-tokens-num_predict,
        fits=tokens+num_predict<=num_ctx,
        method='Installed pinned GGUF/native tokenizer and verified chat template; schema is already in user text.')
