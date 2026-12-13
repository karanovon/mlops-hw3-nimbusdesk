import json
import os
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen


def main():
    key = os.environ.get("OPENAI_API_KEY", "").strip()
    if not key:
        raise SystemExit("OPENAI_API_KEY is empty")

    model = "text-embedding-3-small"
    payload = {
        "model": model,
        "input": ["Проверка поиска по документации NimbusDesk."],
        "dimensions": 1536,
        "encoding_format": "float",
    }
    request = Request(
        "https://api.openai.com/v1/embeddings",
        data=json.dumps(payload).encode("utf-8"),
        headers={
            "Authorization": f"Bearer {key}",
            "Content-Type": "application/json",
        },
        method="POST",
    )

    try:
        with urlopen(request, timeout=20) as response:
            result = json.load(response)
    except HTTPError as error:
        code = None
        try:
            body = json.loads(error.read())
            code = body.get("error", {}).get("code")
        except (ValueError, AttributeError):
            pass
        raise SystemExit(
            f"OpenAI request failed: HTTP {error.code}, code={code}"
        ) from None
    except (URLError, TimeoutError):
        raise SystemExit("OpenAI network error or timeout") from None

    vector = result["data"][0]["embedding"]
    if len(vector) != 1536:
        raise SystemExit(f"Unexpected embedding dimensions: {len(vector)}")

    print(
        f"Embedding OK: model={result['model']}, "
        f"dimensions={len(vector)}, "
        f"input_tokens={result['usage']['prompt_tokens']}"
    )


if __name__ == "__main__":
    main()
