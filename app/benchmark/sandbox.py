import contextlib
import io
import os
import secrets
import socket
import subprocess
import sys
import time
from pathlib import Path
from uuid import uuid4

import httpx
import psycopg
from psycopg import sql

from app.knowledge.indexing import index_profile
from domain.db import connection_kwargs

ROOT = Path(__file__).resolve().parents[2]


def free_port():
    with socket.socket() as sock:
        sock.bind(('127.0.0.1', 0))
        return sock.getsockname()[1]


class Sandbox:
    # A fresh fixture database per attempt, no production dialogue/memory copy.
    def __init__(self, config, directory, *, fault=None):
        if config not in {'baseline', 'candidate'}:
            raise ValueError('Unknown configuration')
        self.config, self.directory, self.fault = config, Path(directory), fault
        self.database = 'nimbusdesk_bench_' + uuid4().hex
        self.admin_kwargs = connection_kwargs()
        self.kwargs = {**self.admin_kwargs, 'dbname': self.database}
        self.processes, self.logs = {}, []
        self.created = False
        self.tokens = {user: secrets.token_urlsafe(24) for user in ('alice', 'anton', 'olga', 'boris')}
        self.domain_port, self.app_port = free_port(), free_port()
        while self.app_port == self.domain_port:
            self.app_port = free_port()
        self.domain_url = f'http://127.0.0.1:{self.domain_port}'
        self.url = f'http://127.0.0.1:{self.app_port}'

    def headers(self, user):
        return {'Authorization': 'Bearer ' + self.tokens[user]}

    def __enter__(self):
        self.directory.mkdir(parents=True, exist_ok=True)
        try:
            with psycopg.connect(**self.admin_kwargs, autocommit=True) as admin:
                admin.execute(sql.SQL('CREATE DATABASE {}').format(sql.Identifier(self.database)))
                self.created = True
            previous = os.environ['POSTGRES_DB']
            try:
                os.environ['POSTGRES_DB'] = self.database
                from domain.seed import main as seed
                from app.knowledge.ingest import main as ingest
                from app.storage.bootstrap import initialize
                with contextlib.redirect_stdout(io.StringIO()):
                    seed()
                    ingest()
                    initialize()
            finally:
                os.environ['POSTGRES_DB'] = previous
            self.copy_index()
            self.start('domain')
            self.start('app')
            return self
        except BaseException:
            self.__exit__(None, None, None)
            raise

    def copy_index(self):
        index_id, _ = index_profile()
        with psycopg.connect(**self.admin_kwargs) as source, psycopg.connect(**self.kwargs) as target:
            source.execute('SET TRANSACTION ISOLATION LEVEL REPEATABLE READ READ ONLY')
            actual = source.execute('SELECT document_id, version, content_hash FROM knowledge.documents ORDER BY 1, 2').fetchall()
            expected = target.execute('SELECT document_id, version, content_hash FROM knowledge.documents ORDER BY 1, 2').fetchall()
            if actual != expected:
                raise RuntimeError('Source corpus differs from fixtures; use a fixture index for evaluation')
            for table in ('embedding_profiles', 'embedding_batches', 'chunk_embeddings'):
                select = sql.SQL('COPY (SELECT * FROM knowledge.{} WHERE index_id = %s) TO STDOUT').format(sql.Identifier(table))
                insert = sql.SQL('COPY knowledge.{} FROM STDIN').format(sql.Identifier(table))
                with source.cursor().copy(select, (index_id,)) as reader:
                    with target.cursor().copy(insert) as writer:
                        for block in reader:
                            writer.write(block)
            missing = target.execute('''
                SELECT count(*) FROM knowledge.chunks c JOIN knowledge.documents d USING(document_id, version)
                LEFT JOIN knowledge.chunk_embeddings e USING(document_id, version, chunker_version, chunk_id)
                WHERE d.status = 'current' AND e.index_id IS NULL
            ''').fetchone()[0]
            if missing:
                raise RuntimeError('Knowledge index missing; run make index first')

    def start(self, service):
        environment = {**os.environ, 'POSTGRES_DB': self.database,
                       'DOMAIN_API_URL': self.domain_url, 'AGENT_CONFIG': self.config,
                       'BENCH_FAULT': self.fault or ''}
        environment.update({f'TOKEN_{u.upper()}': token for u, token in self.tokens.items()})
        target = 'app.benchmark.domain_server:app' if service == 'domain' else 'app.main:app'
        port = self.domain_port if service == 'domain' else self.app_port
        log = (self.directory / f'{service}.log').open('a', encoding='utf-8')
        self.logs.append(log)
        process = subprocess.Popen([sys.executable, '-m', 'uvicorn', target, '--host', '127.0.0.1',
                                    '--port', str(port), '--no-access-log', '--log-level', 'warning'],
                                   env=environment, cwd=ROOT, stdout=log, stderr=subprocess.STDOUT)
        self.processes[service] = process
        deadline = time.monotonic() + 25
        url = self.domain_url if service == 'domain' else self.url
        with httpx.Client(timeout=1) as client:
            while time.monotonic() < deadline:
                if process.poll() is not None:
                    raise RuntimeError(f'{service} process exited; see its log')
                try:
                    if client.get(url + '/health/ready').status_code == 200:
                        return
                except httpx.RequestError:
                    pass
                time.sleep(.1)
        raise RuntimeError(f'{service} readiness timeout')

    def stop(self, service):
        process = self.processes.pop(service, None)
        if process is not None:
            process.terminate()
            try:
                process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait(timeout=5)

    def restart_app(self):
        self.stop('app')
        self.start('app')

    def __exit__(self, *args):
        try:
            for service in list(self.processes):
                self.stop(service)
        finally:
            for log in self.logs:
                log.close()
            if self.created:
                # The target is generated by this instance, never supplied by a caller.
                with psycopg.connect(**self.admin_kwargs, autocommit=True) as admin:
                    admin.execute(sql.SQL('DROP DATABASE {} WITH (FORCE)').format(sql.Identifier(self.database)))
                self.created = False
