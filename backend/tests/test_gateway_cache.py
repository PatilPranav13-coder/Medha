"""Explicit cache hints remain provider-specific and cannot underreserve cost."""
from decimal import Decimal

import pytest

from app.gateway.adapters import _request
from app.gateway.types import GatewayRequest, ProviderError, ProviderProfile
from .test_gateway_routing import environment as _environment, _add, _complete, _entries, ScriptedAdapter

environment = _environment  # Register the shared pytest fixture in this module.


@pytest.mark.parametrize("provider", ["anthropic_messages", "openai_compat", "openai_responses"])
@pytest.mark.parametrize("enabled", [False, True])
def test_cache_hint_uses_documented_five_minute_anthropic_contract_only(provider, enabled):
    profile = ProviderProfile("fixture", provider, "https://fixture.invalid", "fixture")
    request = GatewayRequest([{"role": "user", "content": "A stable prefix."}], cache_prefix=enabled)
    _, payload = _request(profile, request)
    if enabled and provider == "anthropic_messages":
        assert payload["cache_control"] == {"type": "ephemeral", "ttl": "5m"}
    else:
        assert "cache_control" not in payload


def test_cache_hint_requires_a_boolean():
    with pytest.raises(ProviderError, match="invalid_gateway_request"):
        _request(ProviderProfile("fixture", "openai_compat", "https://fixture.invalid", "fixture"),
                 GatewayRequest([{"role": "user", "content": "x"}], cache_prefix="yes"))


def test_cache_cost_is_conservatively_charged_and_counted_in_reservations(environment):
    db, owner = environment
    _add(db, "cached", provider="anthropic_messages", input_price_per_million=Decimal("1000"))
    request = GatewayRequest([{"role": "user", "content": "A stable prefix."}], max_output_tokens=16, cache_prefix=True)
    adapter = ScriptedAdapter()
    result = _complete(db, owner, adapter, request=request, run_cost_limit=Decimal("10"))
    assert "error" not in result
    row = _entries(db, owner)[0]
    assert row.estimated_cost_usd == Decimal("0.005")  # Four input tokens at 1.25 x $1000 / million.
    assert adapter.requests[0].cache_prefix is True
    assert row.reserved_cost_usd > Decimal("0.1")


def test_cache_write_premium_cannot_cross_the_run_cost_limit(environment):
    from app.gateway.service import estimate_input_tokens
    db, owner = environment
    _add(db, "cached", provider="anthropic_messages", input_price_per_million=Decimal("1000"))
    request = GatewayRequest([{"role": "user", "content": "A stable prefix."}], max_output_tokens=16, cache_prefix=True)
    base_cost = Decimal(estimate_input_tokens(request)) / Decimal(1000)
    adapter = ScriptedAdapter()
    result = _complete(db, owner, adapter, request=request, run_cost_limit=base_cost)
    assert result["error"]["code"] == "budget_exhausted"
    assert adapter.calls == []
