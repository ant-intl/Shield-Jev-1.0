"""LLM API clients for synthesis and Blind LLM/VLM Judge."""


from __future__ import annotations
from .openai_compatible import (
    DEFAULT_LLM_BASE_URL,
    DEFAULT_LLM_MODEL,
    LLMClientConfig,
    OpenAICompatibleClient,
    encode_image_data_uri,
    extract_json_block,
    make_multimodal_message,
    make_text_message,
)

__all__ = [
    'OpenAICompatibleClient',
    'LLMClientConfig',
    'DEFAULT_LLM_BASE_URL',
    'DEFAULT_LLM_MODEL',
    'encode_image_data_uri',
    'extract_json_block',
    'make_multimodal_message',
    'make_text_message',
]
