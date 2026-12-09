"""LLM API clients for synthesis and Blind LLM/VLM Judge."""


from __future__ import annotations
from .antchat import (
    DEFAULT_ANTCHAT_BASE_URL,
    DEFAULT_ANTCHAT_MODEL,
    AntChatClient,
    AntChatConfig,
    encode_image_data_uri,
    extract_json_block,
    make_multimodal_message,
    make_text_message,
)

__all__ = [
    'AntChatClient',
    'AntChatConfig',
    'DEFAULT_ANTCHAT_BASE_URL',
    'DEFAULT_ANTCHAT_MODEL',
    'encode_image_data_uri',
    'extract_json_block',
    'make_multimodal_message',
    'make_text_message',
]
