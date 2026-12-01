"""Name the kind of failure a harness reported, from the message it gave.

Classify only the harness's own error report: model text and tool output often quote errors.
"""

from __future__ import annotations

import re

# What agents and model services print, matched case-insensitively. A generic "API Error" counts
# as a server error unless a more specific phrase ends later in the text.
_PATTERNS = [(re.compile(pattern, re.IGNORECASE), kind) for pattern, kind in [
    # the model service
    (r"rate.?limit", "rate_limited"),
    (r"too many requests", "rate_limited"),
    (r"specified API usage limits", "usage_limited"),
    (r"You've hit your usage limit", "usage_limited"),
    (r"You have an unpaid invoice", "usage_limited"),
    (r"Quota exceeded\.", "usage_limited"),
    (r"You have no credits remaining", "usage_limited"),
    (r"Your credit balance is too low", "usage_limited"),
    (r"Free tier users do not have access|Upgrade to paid credits", "usage_limited"),
    (r"Budget has been exceeded![\s\S]{0,300}?Max\s+budget:", "usage_limited"),
    (r"API Error", "server_error"),
    (r"API Error: 500 Internal server error", "server_error"),
    (r"API Error: Server error mid-response", "server_error"),
    (r"RetriableError: \[internal\] Error", "server_error"),
    (r'"turn\.failed"[^\n]{0,60}?unexpected status 500\b', "server_error"),
    (r"API Error: Overloaded", "overloaded"),
    (r"ServiceUnavailableError", "overloaded"),
    (r"Selected model is at capacity\. Please try a different model\.", "overloaded"),
    (r'"turn\.failed"[^\n]{0,60}?unexpected status 50[234]\b', "overloaded"),
    (r"API Error: (?:Connection closed|Connection lost) mid-response", "connection_error"),
    (r"API Error: Connection to the API was lost", "connection_error"),
    (r"API Error: stream closed before completion", "connection_error"),
    (r"API Error: (?:Response stalled mid-stream|Stream idle timeout)", "connection_error"),
    (r"SSL_ERROR_SYSCALL|SSL_connect", "connection_error"),
    (r"Could not resolve host|No route to host", "connection_error"),
    (r"Connection refused|Connection timed out|Request timed out", "connection_error"),
    (r"workspace routing discovery failed", "connection_error"),   # codex, after reconnecting
    # the agent
    (r"response exceeded .+ output token maximum", "output_exceeded"),
    (r"input token count exceeds the maximum number of tokens", "context_exceeded"),
    (r"prompt is too long: \d+ tokens > \d+ maximum", "context_exceeded"),
    (r"safety measures that flagged|Cyber Verification Program", "refused"),
    (r"flagged for possible cybersecurity risk", "refused"),
    # the configuration, which stops the run
    (r"Not logged in", "auth_failed"),
    (r"\binvalid_api_key\b|Invalid API key\b|API key is invalid\b", "auth_failed"),
    (r"Incorrect API key provided\b|unexpected status 401 Unauthorized\b", "auth_failed"),
    (r"API Error: 401\b|Error code: 401\b|Authentication Fails\b", "auth_failed"),
    (r"Invalid proxy server token passed|\btoken_not_found_in_db\b", "auth_failed"),
    (r'"turn\.failed"[^\n]{0,60}?unexpected status 403\b', "auth_failed"),
    (r"\blitellm\.AuthenticationError\b", "auth_failed"),
    (r"Cannot use this model", "model_not_found"),
    (r"\blitellm\.NotFoundError\b", "model_not_found"),
]]


def classify(text: str) -> str | None:
    """The kind of failure the text reports, or None. When several phrases match, the one ending
    furthest into the text wins: an error report ends with its cause."""
    found: tuple[int, str] | None = None
    for pattern, kind in _PATTERNS:
        for match in pattern.finditer(text):
            if found is None or match.end() > found[0]:
                found = (match.end(), kind)
    return found[1] if found else None
