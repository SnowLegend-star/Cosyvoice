"""Lightweight SGLang wrapper for CosyVoice exported Qwen2 checkpoints."""

try:
    from sglang.srt.models.qwen2 import Qwen2ForCausalLM as SGLangQwen2ForCausalLM
except ImportError:
    SGLangQwen2ForCausalLM = None


if SGLangQwen2ForCausalLM is not None:
    class CosyVoice2ForCausalLM(SGLangQwen2ForCausalLM):
        """Reuse SGLang native Qwen2 implementation with a custom architecture name."""

        pass
else:
    class CosyVoice2ForCausalLM:
        """Placeholder used when SGLang is not installed."""

        def __init__(self, *args, **kwargs):
            raise ImportError('SGLang is required to use CosyVoice2ForCausalLM')

