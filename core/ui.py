"""Message language: Russian for the scripts, English for the llm-probes command, which sets
LLM_PROBES_UI=en before start; probe processes inherit it.
"""
import os


def t(ru: str, en: str) -> str:
    return en if os.environ.get("LLM_PROBES_UI") == "en" else ru
