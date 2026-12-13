"""Explicit authenticated memory operations; never print authorization tokens."""
import argparse
import json
from urllib.error import HTTPError, URLError
from urllib.request import Request, urlopen
from uuid import UUID

from chat import BASE_URL, user_token


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--user', choices=['alice', 'anton', 'olga', 'boris'], default='alice')
    commands = parser.add_subparsers(dest='operation', required=True)
    commands.add_parser('list')
    remember = commands.add_parser('remember')
    remember.add_argument('--key', required=True)
    remember.add_argument('--value', required=True)
    update = commands.add_parser('update')
    update.add_argument('--id', required=True, type=UUID)
    update.add_argument('--version', required=True, type=int)
    update.add_argument('--value', required=True)
    delete = commands.add_parser('delete')
    delete.add_argument('--id', required=True, type=UUID)
    delete.add_argument('--version', required=True, type=int)
    search = commands.add_parser('search')
    search.add_argument('--query', required=True)
    args = parser.parse_args()
    token = user_token(args.user)
    path, method, body = '/memories', 'GET', None
    if args.operation == 'remember':
        method, body = 'POST', {'key': args.key, 'value': args.value}
    elif args.operation == 'update':
        path, method = f'/memories/{args.id}', 'PUT'
        body = {'version': args.version, 'value': args.value}
    elif args.operation == 'delete':
        path, method = f'/memories/{args.id}?version={args.version}', 'DELETE'
    elif args.operation == 'search':
        path, method, body = '/memories/search', 'POST', {'query': args.query}
    request = Request(
        BASE_URL + path, method=method,
        data=None if body is None else json.dumps(body).encode(),
        headers={'Authorization': f'Bearer {token}', 'Content-Type': 'application/json'},
    )
    try:
        with urlopen(request, timeout=60) as response:
            print(json.dumps(json.load(response), ensure_ascii=False, indent=2))
    except HTTPError as error:
        raise SystemExit(f'Memory API returned HTTP {error.code}; check the key and version via list') from None
    except (URLError, TimeoutError, ConnectionError):
        raise SystemExit('Memory API connection error or timeout; check list before retrying a write') from None


if __name__ == '__main__':
    main()
