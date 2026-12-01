from __future__ import annotations

import pytest

from arktor_bench.harness.errors import classify


@pytest.mark.parametrize(("text", "kind"), [
    ("API Error: 500 Internal server error", "server_error"),
    ("API Error: Overloaded", "overloaded"),                     # not the generic API error
    ('API Error: 401 {"type":"authentication_error"} Invalid API key', "auth_failed"),  # ends last
    ("Failed to authenticate. API Error: 401 Authentication Fails, Your api key: ****ummy is "
     "invalid", "auth_failed"),                                 # a relay's wording
    ("Error code: 401 - {'error': {'message': 'Invalid token'}}", "auth_failed"),  # Python SDKs
    ('litellm.BadRequestError: DeepseekException - {"error":{"message":"Authentication Fails, '
     'Your api key: ****ummy is invalid"}}', "auth_failed"),    # not litellm's AuthenticationError
    ("rate limit, retrying... API Error: Connection to the API was lost", "connection_error"),
    ('{"type": "turn.failed", "error": {"message": "workspace routing discovery failed"}}',
     "connection_error"),                                       # codex, its retries spent
    ("prompt is too long: 210000 tokens > 200000 maximum", "context_exceeded"),
    ("NOT LOGGED IN · Please run /login", "auth_failed"),        # in any case
    ("litellm.NotFoundError: no such model", "model_not_found"),
    ("all good", None),
])
def test_classify(text: str, kind: str | None) -> None:
    assert classify(text) == kind
