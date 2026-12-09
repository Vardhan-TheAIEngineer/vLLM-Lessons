"""The evolving engine. Each lesson merges its working pieces in here.

State after Lesson 1: the naive loop (no cache, one request at a time). Lesson folders keep
their own frozen copy of the code they teach; this folder is always the current best version.
"""
from engine.llm_engine import LLM  # noqa: F401
from common.sampling import SamplingParams  # noqa: F401
