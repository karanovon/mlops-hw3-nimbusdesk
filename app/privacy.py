import re

KEY_PATTERN = re.compile(r"\bsk-[A-Za-z0-9_-]{16,}\b")
BEARER_PATTERN = re.compile(r"(?i)(bearer\s+)[A-Za-z0-9._~+/-]+")


def redact(value, secrets=()):
    if isinstance(value, str):
        for secret in secrets:
            if secret:
                value = value.replace(secret, "[REDACTED]")
        value = KEY_PATTERN.sub("[REDACTED]", value)
        return BEARER_PATTERN.sub(r"\1[REDACTED]", value)
    if isinstance(value, dict):
        return {
            redact(key, secrets): redact(item, secrets)
            for key, item in value.items()
        }
    if isinstance(value, list):
        return [redact(item, secrets) for item in value]
    return value
