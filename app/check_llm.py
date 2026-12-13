import json
import os
from pathlib import Path
from time import perf_counter

import httpx

ROOT = Path(__file__).resolve().parents[1]


def main():
    config = json.loads(
        (ROOT / "configs/baseline.json").read_text(encoding="utf-8")
    )
    key = os.environ.get("OPENAI_API_KEY", "").strip()
    if not key:
        raise SystemExit("OPENAI_API_KEY is empty")

    payload = {
        "model": config["model"],
        "reasoning_effort": config["reasoning_effort"],
        "max_completion_tokens": min(64, config["max_completion_tokens"]),
        "messages": [{
            "role": "user",
            "content": "Ответь ровно одним словом: Готово",
        }],
        "stream": True,
        "stream_options": {"include_usage": True},
        "store": False,
    }

    started = perf_counter()
    first_text_ms = None
    usage = None
    finish_reason = None
    completed = False

    try:
        with httpx.Client(timeout=config["llm_timeout_seconds"]) as client:
            with client.stream(
                "POST",
                "https://api.openai.com/v1/chat/completions",
                headers={"Authorization": f"Bearer {key}"},
                json=payload,
            ) as response:
                if response.status_code != 200:
                    response.read()
                    code = None
                    try:
                        code = response.json().get("error", {}).get("code")
                    except (ValueError, AttributeError):
                        pass
                    raise SystemExit(
                        f"OpenAI failed: HTTP {response.status_code}, code={code}"
                    )

                request_id = response.headers.get("x-request-id")

                for line in response.iter_lines():
                    if not line.startswith("data:"):
                        continue
                    data = line[5:].strip()
                    if data == "[DONE]":
                        completed = True
                        break

                    chunk = json.loads(data)
                    if "error" in chunk:
                        raise SystemExit("OpenAI returned a streaming error")

                    if chunk.get("usage") is not None:
                        usage = chunk["usage"]

                    for choice in chunk.get("choices", []):
                        text = choice.get("delta", {}).get("content")
                        if text:
                            if first_text_ms is None:
                                first_text_ms = (perf_counter() - started) * 1000
                            print(text, end="", flush=True)
                        if choice.get("finish_reason") is not None:
                            finish_reason = choice["finish_reason"]

    except httpx.TimeoutException:
        raise SystemExit("OpenAI request timed out") from None
    except httpx.RequestError:
        raise SystemExit("OpenAI network error") from None
    except (ValueError, TypeError, AttributeError):
        raise SystemExit("Invalid OpenAI streaming response") from None

    print()
    if not completed or finish_reason != "stop" or first_text_ms is None:
        raise SystemExit(
            f"Incomplete model response: finish_reason={finish_reason}"
        )

    print("LLM OK")
    print(json.dumps({
        "model": config["model"],
        "request_id": request_id,
        "first_text_ms": round(first_text_ms, 1),
        "duration_ms": round((perf_counter() - started) * 1000, 1),
        "usage": usage,
    }, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
