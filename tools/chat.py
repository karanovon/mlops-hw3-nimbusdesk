import argparse
import json
import os
import sys
from http.client import IncompleteRead, RemoteDisconnected
from pathlib import Path
from time import perf_counter
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen
from uuid import UUID, uuid4

ROOT = Path(__file__).resolve().parents[1]
BASE_URL = "http://127.0.0.1:8000"


def user_token(user):
    key = f"TOKEN_{user.upper()}"
    value = os.environ.get(key)
    if value:
        return value
    for line in (ROOT / ".env").read_text(encoding="utf-8").splitlines():
        if line.strip().startswith(key + "="):
            value = line.split("=", 1)[1].strip()
            if len(value) >= 2 and value[0] == value[-1] and value[0] in "'\"":
                value = value[1:-1]
            if value:
                return value
    raise SystemExit(f"{key} is missing")


def create_dialogue(token, title):
    request = Request(
        BASE_URL + "/dialogues",
        data=json.dumps({"title": title}).encode("utf-8"),
        headers={"Authorization": f"Bearer {token}", "Content-Type": "application/json"},
        method="POST",
    )
    with urlopen(request, timeout=15) as response:
        return json.load(response)["dialogue_id"]


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--user", choices=["alice", "anton", "olga", "boris"], default="alice")
    parser.add_argument("--question", required=True)
    parser.add_argument("--dialogue", type=UUID)
    parser.add_argument("--idempotency-key")
    args = parser.parse_args()
    question = args.question.strip()
    if not 1 <= len(question) <= 3000:
        raise SystemExit("Question must contain 1 to 3000 characters")
    token = user_token(args.user)
    completed = False
    try:
        dialogue_id = str(args.dialogue) if args.dialogue else create_dialogue(token, question[:80])
        key = args.idempotency_key or str(uuid4())
        print(f"dialogue_id={dialogue_id}", file=sys.stderr, flush=True)
        print(f"idempotency_key={key}", file=sys.stderr, flush=True)
        request = Request(
            BASE_URL + "/chat/stream",
            data=json.dumps({"dialogue_id": dialogue_id, "question": question}).encode("utf-8"),
            headers={
                "Authorization": f"Bearer {token}", "Content-Type": "application/json",
                "Accept": "text/event-stream", "Idempotency-Key": key,
            },
            method="POST",
        )
        started = perf_counter()
        first_text_ms = None
        with urlopen(request, timeout=90) as response:
            for raw in response:
                line = raw.decode("utf-8").strip()
                if not line.startswith("data:"):
                    continue
                event = json.loads(line[5:].strip())
                kind = event["type"]
                if kind == "request_started":
                    print(f"request_id={event['request_id']} replayed={event.get('replayed', False)}", file=sys.stderr)
                elif kind == "tool_started":
                    print(f"[tool] {event['name']}", file=sys.stderr)
                elif kind == "text_delta":
                    if event["text"].strip() and first_text_ms is None:
                        first_text_ms = (perf_counter() - started) * 1000
                    print(event["text"], end="", flush=True)
                elif kind == "proposal":
                    print("\n[proposal] " + json.dumps(event, ensure_ascii=False), file=sys.stderr)
                elif kind == "completed":
                    print(flush=True)
                    print(json.dumps({
                        "replayed": event.get("replayed", False),
                        "stats": event["stats"],
                        "server_first_text_ms": event.get("first_text_ms"),
                        "server_duration_ms": event.get("duration_ms"),
                        "observed_first_text_ms": first_text_ms,
                        "observed_duration_ms": (perf_counter() - started) * 1000,
                    }, ensure_ascii=False), file=sys.stderr)
                    completed = True
                elif kind == "error":
                    print(f"\nОшибка: {event['message']} ({event['code']})", file=sys.stderr)
                    raise SystemExit(1)
    except HTTPError as error:
        request_id = error.headers.get("X-Request-ID")
        suffix = f", request_id={request_id}" if request_id else ""
        raise SystemExit(f"Agent API returned HTTP {error.code}{suffix}") from None
    except (URLError, TimeoutError, ConnectionError, IncompleteRead, RemoteDisconnected):
        raise SystemExit("Agent connection error or timeout; reuse the printed dialogue ID and key to check the original request") from None
    if not completed:
        raise SystemExit("Stream ended without completion")


if __name__ == "__main__":
    main()
