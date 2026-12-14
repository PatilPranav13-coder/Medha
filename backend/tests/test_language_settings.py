"""Deployment checks independent of the optional model runtime."""
from dataclasses import replace

import pytest

from app.core.config import settings


@pytest.mark.parametrize("digest", ["", "0"*63, "z"*64, "a"*65, "A"*64])
def test_native_adapter_requires_trusted_digest(digest):
    with pytest.raises(ValueError, match="MEDHA_NATIVE_ADAPTER_SHA256"):
        replace(settings, native_format="qwen_adapter", native_adapter_sha256=digest)


def test_native_adapter_is_explicit():
    assert replace(settings, native_format="qwen_adapter", native_adapter_sha256="a"*64).native_format == "qwen_adapter"
    assert replace(settings, native_format="decoder", native_adapter_sha256="").native_format == "decoder"
