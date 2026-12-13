import argparse
import json
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen
from uuid import UUID

from chat import user_token


def main():
    parser = argparse.ArgumentParser(description='Explicit confirmation of a reviewed ticket proposal')
    parser.add_argument('--user', choices=['alice', 'anton', 'olga', 'boris'], default='alice')
    parser.add_argument('--proposal', required=True, type=UUID)
    parser.add_argument('--version', required=True, type=int)
    parser.add_argument('--content-hash', required=True)
    parser.add_argument('--idempotency-key', required=True)
    args = parser.parse_args()
    request = Request(
        f'http://127.0.0.1:8001/ticket-proposals/{args.proposal}/confirm',
        data=json.dumps({'version': args.version, 'content_hash': args.content_hash}).encode(),
        headers={'Authorization': f'Bearer {user_token(args.user)}',
                 'Content-Type': 'application/json', 'Idempotency-Key': args.idempotency_key},
        method='POST',
    )
    try:
        with urlopen(request, timeout=30) as response:
            print(json.dumps(json.load(response), ensure_ascii=False, indent=2))
    except HTTPError as error:
        raise SystemExit(f'Confirmation HTTP {error.code}; check proposal/version/key') from None
    except (URLError, TimeoutError, ConnectionError):
        raise SystemExit('Confirmation result unknown; retry the SAME proposal, version, hash and key') from None


if __name__ == '__main__':
    main()
