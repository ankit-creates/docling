# SPDX-FileCopyrightText: The Docling Contributors
# SPDX-License-Identifier: MIT

"""A missing optional engine tells the user how to install it, on every Python.

openai-whisper and vllm both install on Python 3.14 and later, so the hint must not
say they are unavailable there.
"""

import builtins
import sys
import types

import pytest

from docling.datamodel.accelerator_options import AcceleratorOptions
from docling.datamodel.pipeline_options_asr_model import InlineAsrNativeWhisperOptions
from docling.datamodel.pipeline_options_vlm_model import (
    InferenceFramework,
    InlineVlmOptions,
    ResponseFormat,
)

_real_import = builtins.__import__


def _block(module: str):
    def fake_import(name, *args, **kwargs):
        if name == module or name.startswith(f"{module}."):
            raise ImportError(f"No module named '{module}'")
        return _real_import(name, *args, **kwargs)

    return fake_import


def test_missing_whisper_points_to_the_install_command(monkeypatch):
    from docling.pipeline.asr_transcriber import _NativeWhisperModel

    monkeypatch.setattr(builtins, "__import__", _block("whisper"))
    with pytest.raises(ImportError) as excinfo:
        _NativeWhisperModel(
            enabled=True,
            artifacts_path=None,
            accelerator_options=AcceleratorOptions(),
            asr_options=InlineAsrNativeWhisperOptions(repo_id="tiny"),
        )

    message = str(excinfo.value)
    assert "pip install openai-whisper" in message
    assert "not yet available" not in message


def test_missing_vllm_points_to_the_install_command(monkeypatch):
    from docling.models.vlm_pipeline_models.vllm_model import VllmVlmModel

    # The model imports transformers before vllm; a stub is enough to get there.
    transformers = types.ModuleType("transformers")
    transformers.AutoProcessor = object  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "transformers", transformers)
    monkeypatch.setattr(builtins, "__import__", _block("vllm"))
    options = InlineVlmOptions(
        repo_id="ibm-granite/granite-docling-258M",
        prompt="Convert this page to docling.",
        response_format=ResponseFormat.DOCTAGS,
        inference_framework=InferenceFramework.VLLM,
    )
    with pytest.raises(ImportError) as excinfo:
        VllmVlmModel(
            enabled=True,
            artifacts_path=None,
            accelerator_options=AcceleratorOptions(),
            vlm_options=options,
        )

    message = str(excinfo.value)
    assert "pip install vllm" in message
    assert "not yet available" not in message
