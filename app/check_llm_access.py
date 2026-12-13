import json
import os

import httpx

from app.llm import load_config


def main():
    config = load_config(os.environ.get('AGENT_CONFIG', 'baseline'))
    key = os.environ.get('OPENAI_API_KEY', '').strip()
    status = {'model': config['model'], 'check': 'credentials_and_model_visibility; no generation'}
    if not key:
        status.update(status='unavailable', reason='key_missing')
    else:
        try:
            response = httpx.get('https://api.openai.com/v1/models/' + config['model'],
                                 headers={'Authorization': f'Bearer {key}'}, timeout=10)
            status.update(status='ok' if response.status_code == 200 else 'unavailable', http_status=response.status_code)
        except httpx.RequestError:
            status.update(status='unavailable', reason='provider_network_error')
    print(json.dumps(status))
    if status['status'] != 'ok':
        raise SystemExit(1)


if __name__ == '__main__':
    main()
