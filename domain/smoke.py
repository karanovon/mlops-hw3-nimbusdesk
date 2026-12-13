import json
import os
from urllib.error import HTTPError
from urllib.request import Request, urlopen


def check(path, user, expected):
    headers = {}
    if user:
        headers["Authorization"] = f"Bearer {os.environ[f'TOKEN_{user.upper()}']}"
    request = Request(f"http://localhost:8000{path}", headers=headers)
    try:
        with urlopen(request, timeout=10) as response:
            status = response.status
            body = response.read()
    except HTTPError as error:
        status = error.code
        body = error.read()

    if status != expected:
        raise AssertionError(
            f"{user or 'anonymous'} {path}: expected {expected}, got {status}"
        )
    print(f"PASS {user or 'anonymous'} {path}: {status}")
    return json.loads(body)


def main():
    check("/account", None, 401)

    identity = check("/me", "alice", 200)
    assert identity == {
        "user_id": "alice", "tenant_id": "aurora", "role": "user"
    }

    account = check("/account", "alice", 200)
    assert account["tenant_id"] == "aurora"
    assert account["plan"] == "Team"

    status = check("/services/upload/status", "alice", 200)
    assert status["region"] == "eu"
    assert status["incident_id"] == "INC-17"

    check("/services/unknown/status", "alice", 422)
    check("/tickets/T100", "alice", 200)
    check("/tickets/T101", "alice", 404)
    check("/tickets/T200", "alice", 404)
    check("/tickets/T101", "olga", 200)
    check("/tickets/T200", "olga", 404)
    check("/tickets/T200", "boris", 200)
    print("All domain smoke checks passed.")


if __name__ == "__main__":
    main()
