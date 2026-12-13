# Fault injection exists only in this separately launched benchmark process.
import os

from domain.main import app as domain_app


class LostWriteResponse:
    def __init__(self, app):
        self.app = app
        self.dropped = False

    async def __call__(self, scope, receive, send):
        eligible = (not self.dropped and scope['type'] == 'http'
                    and scope['method'] == 'POST' and scope['path'].endswith('/confirm'))
        if not eligible:
            return await self.app(scope, receive, send)
        messages = []

        async def capture(message):
            messages.append(message)

        await self.app(scope, receive, capture)
        start = next(m for m in messages if m['type'] == 'http.response.start')
        if start['status'] == 200:
            self.dropped = True
            # The handler has returned, its transaction is committed.
            # Send headers, then force an incomplete HTTP body/connection close.
            await send(start)
            raise ConnectionResetError('benchmark: response lost after commit')
        for message in messages:
            await send(message)


app = LostWriteResponse(domain_app) if os.environ.get('BENCH_FAULT') == 'lost_write_response_once' else domain_app
