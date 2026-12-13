import argparse
import hashlib
import json
import platform
from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]


def command(arguments, *, required=False):
    try:
        result = subprocess.run(arguments, cwd=ROOT, capture_output=True, text=True, timeout=60)
    except (OSError, subprocess.SubprocessError):
        if required:
            raise SystemExit('Required command failed: ' + ' '.join(arguments[:3])) from None
        return None
    if result.returncode:
        if required:
            raise SystemExit('Required command failed: ' + ' '.join(arguments[:3]))
        return None
    return result.stdout.strip()


def main():
    argparse.ArgumentParser(description='Capture installed dependencies and machine metadata from the existing image').parse_args()
    frozen = command(['docker', 'compose', 'run', '--rm', '--no-deps', 'app', 'python', '-m', 'pip', 'freeze'], required=True)
    packages = sorted(line for line in frozen.splitlines() if line.strip())
    if len(packages) < 10 or any('==' not in line for line in packages):
        raise SystemExit('Unexpected pip freeze output; lock was not written')
    locked = '\n'.join(packages) + '\n'
    (ROOT / 'requirements.lock').write_text(locked, encoding='utf-8')
    record = {
        'host_system': platform.system(), 'host_os_version': platform.mac_ver()[0] or platform.release(),
        'host_architecture': platform.machine(), 'host_python': sys.version.split()[0],
        'host_cpu': command(['sysctl', '-n', 'machdep.cpu.brand_string']) or platform.processor(),
        'host_ram_bytes': command(['sysctl', '-n', 'hw.memsize']),
        'docker_client': command(['docker', '--version']),
        'docker_compose': command(['docker', 'compose', 'version']),
        'docker_server': command(['docker', 'info', '--format', '{{.ServerVersion}}']),
        'docker_architecture': command(['docker', 'info', '--format', '{{.Architecture}}']),
        'docker_cpus': command(['docker', 'info', '--format', '{{.NCPU}}']),
        'docker_memory_bytes': command(['docker', 'info', '--format', '{{.MemTotal}}']),
        'postgres': command(['docker', 'compose', 'exec', '-T', 'postgres', 'postgres', '--version']),
        'measured_app_image_id': command(['docker', 'image', 'inspect', 'mlops-hw3-nimbusdesk-app', '--format', '{{.Id}}']),
        'postgres_image_id': command(['docker', 'image', 'inspect', 'pgvector/pgvector:0.8.0-pg16', '--format', '{{.Id}}']),
        'requirements_lock_sha256': hashlib.sha256(locked.encode()).hexdigest(),
        'packages': packages,
        'note': 'Captured from the existing evaluation/load image before packaging rebuild. No credentials recorded.',
    }
    destination = ROOT / 'reports/release'
    destination.mkdir(parents=True, exist_ok=True)
    (destination / 'environment.json').write_text(json.dumps(record, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    print('Saved requirements.lock and reports/release/environment.json')


if __name__ == '__main__':
    main()
