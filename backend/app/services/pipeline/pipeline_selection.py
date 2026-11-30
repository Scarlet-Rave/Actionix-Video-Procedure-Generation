"""Explicit development mode selection; never silently falls back."""
import os
from ...config import get_settings
from .common import PipelineError

def selected_mode():return os.environ.get('FYP_DEVELOPMENT_PIPELINE',get_settings().development_pipeline_mode)

def runner_class():
    mode=selected_mode()
    if mode in ('qwen_only','dev2'):
        from .dev2_pipeline import Dev2Runner
        return Dev2Runner
    if mode=='qwen_baseline':
        from .qwen_only_pipeline import QwenOnlyRunner
        return QwenOnlyRunner
    if mode=='gemma12b':
        from .gemma12_pipeline import Gemma12Runner
        return Gemma12Runner
    if mode=='gemma4b':
        from .gemma_pipeline import GemmaRunner
        return GemmaRunner
    if mode=='ministral':
        from .ministral_pipeline import MinistralRunner
        return MinistralRunner
    if mode=='hybrid_gemini':
        from .gemini_pipeline import GeminiRunner
        return GeminiRunner
    if mode=='qwen_deepseek':
        from .qwen_deepseek_pipeline import QwenDeepSeekRunner
        return QwenDeepSeekRunner
    raise PipelineError('Unknown FYP_DEVELOPMENT_PIPELINE; choose qwen_only, gemma12b, hybrid_gemini, qwen_deepseek, gemma4b or ministral.')

def generation():return runner_class().pipeline_generation
