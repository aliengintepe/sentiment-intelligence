"""Launch a small local service group and wait for actual readiness.

Run in the user's regular Windows terminal; Ctrl+C stops only children started
by this launcher. MLflow starts on demand to conserve memory.
"""
import argparse
import os
import socket
import subprocess
import sys
import time
from pathlib import Path

import requests


ROOT = Path(__file__).resolve().parents[1]


def service_specs(args):
    services = []
    if args.mode in ('app', 'all'):
        services.extend([
            ('api', args.api_port, '/health', ['-m', 'uvicorn', 'sentiment.api:app', '--host', '127.0.0.1', '--port', str(args.api_port)]),
            ('dashboard', args.dashboard_port, '/_stcore/health', ['-m', 'streamlit', 'run', 'dashboard.py', '--server.address', '127.0.0.1', '--server.port', str(args.dashboard_port), '--server.headless', 'true', '--browser.gatherUsageStats', 'false']),
        ])
    if args.mode in ('mlflow', 'all'):
        services.append(('mlflow', args.mlflow_port, '/health', ['-m', 'mlflow', 'ui', '--backend-store-uri', 'sqlite:///mlflow.db', '--host', '127.0.0.1', '--port', str(args.mlflow_port), '--workers', '1']))
    return services


def assert_ports_available(specs):
    ports = [spec[1] for spec in specs]
    if len(ports) != len(set(ports)):
        raise ValueError('Service ports must be distinct.')
    for port in ports:
        with socket.socket() as probe:
            if os.name == 'nt':
                probe.setsockopt(socket.SOL_SOCKET, socket.SO_EXCLUSIVEADDRUSE, 1)
            try:
                probe.bind(('127.0.0.1', port))
            except OSError as exc:
                raise RuntimeError(f'Port {port} is already occupied or unavailable. No processes were started.') from exc


def wait_ready(name, process, port, path, seconds=90):
    deadline = time.monotonic() + seconds
    url = f'http://127.0.0.1:{port}{path}'
    with requests.Session() as session:
        session.trust_env = False  # localhost service checks never use an HTTP proxy
        while time.monotonic() < deadline:
            if process.poll() is not None:
                raise RuntimeError(f'{name} exited with status {process.returncode}; see logs/{name}.log')
            try:
                response = session.get(url, timeout=2)
                if response.status_code == 200:
                    return
            except requests.RequestException:
                pass
            time.sleep(0.5)
    raise RuntimeError(f'{name} did not become ready: {url}. See logs/{name}.log')


def launch(args):
    specs = service_specs(args)
    assert_ports_available(specs)
    logs = ROOT / 'logs'
    logs.mkdir(exist_ok=True)
    env = dict(os.environ, SENTIMENT_THREADS='2', OMP_NUM_THREADS='2', MKL_NUM_THREADS='2',
               API_URL=f'http://127.0.0.1:{args.api_port}', MLFLOW_DISABLE_AGENT_HINT='1',
               NO_PROXY='127.0.0.1,localhost')
    children = []
    try:
        for name, port, health_path, command in specs:
            print(f'Starting {name}...', flush=True)
            with (logs / f'{name}.log').open('w', encoding='utf-8') as log:
                options = {'creationflags': subprocess.CREATE_NO_WINDOW} if os.name == 'nt' else {}
                process = subprocess.Popen([sys.executable, *command], cwd=ROOT, env=env, stdout=log,
                                           stderr=subprocess.STDOUT, **options)
            children.append(process)
            wait_ready(name, process, port, health_path, seconds=args.startup_timeout)
            suffix = '/docs' if name == 'api' else ''
            print(f'{name}: ready at http://127.0.0.1:{port}{suffix}', flush=True)
        print('Keep this window open. Press Ctrl+C to stop these services.', flush=True)
        while True:
            if any(process.poll() is not None for process in children):
                raise RuntimeError('A service stopped unexpectedly. Check logs/.')
            time.sleep(1)
    except KeyboardInterrupt:
        print('Stopping local services...', flush=True)
    finally:
        for process in reversed(children):
            if process.poll() is None:
                process.terminate()
        for process in children:
            try:
                process.wait(timeout=5)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait()


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--mode', choices=['app', 'mlflow', 'all'], default='app')
    parser.add_argument('--api-port', type=int, default=8000)
    parser.add_argument('--dashboard-port', type=int, default=8501)
    parser.add_argument('--mlflow-port', type=int, default=5000)
    parser.add_argument('--startup-timeout', type=int, default=90)
    launch(parser.parse_args())
