"""Run a member's script in an isolated Vercel Sandbox microVM.

Isolation, per run:
  * a fresh microVM restored from a base snapshot (Python 3.13 + the allowed packages), so nothing
    from another run or from this API function is inside it;
  * network policy deny-all from the moment it starts: data is copied in through the Sandbox file
    API by this function, never fetched by the VM;
  * an empty environment: no API secrets, tokens or database URLs exist inside the VM;
  * 2 vCPUs, 4 GB of VM memory with a 2 GB address-space limit on the script process, a hard
    wall-clock kill, and a VM lifetime cap.

The API authenticates to the Sandbox service with this function's Vercel OIDC token.
"""
import base64
import json
import os
import time
from pathlib import Path
from studio import db

IMAGE = 'quant-py313-v1'
PACKAGES = ['numpy==2.5.5', 'pandas==3.1.2', 'scipy==1.18.1', 'statsmodels==0.15.0', 'scikit-learn==1.9.1']
VCPUS = 2
VM_MEMORY_MB = 4096
SCRIPT_MEMORY_MB = 2048
WALL_SECONDS = int(os.getenv('RUN_WALL_SECONDS', '120'))
RUNNER = Path(__file__).resolve().parents[1] / 'runner' / 'run.py'


class SandboxUnavailable(RuntimeError):
    pass


def _claims(token):
    try:
        part = token.split('.')[1]
        return json.loads(base64.urlsafe_b64decode(part + '=' * (-len(part) % 4)))
    except Exception:  # noqa: BLE001
        return {}


def client(oidc=None):
    from vercel.sandbox import SandboxCredentials
    from vercel.sandbox.sync import SandboxServiceOptions, SyncSandboxClient
    token = oidc or os.getenv('VERCEL_OIDC_TOKEN')
    if not token:
        raise SandboxUnavailable('The sandbox service needs this deployment\'s Vercel OIDC token')
    claims = _claims(token)
    team = os.getenv('VERCEL_TEAM_ID') or claims.get('owner_id')
    project = os.getenv('VERCEL_PROJECT_ID') or claims.get('project_id')
    if not (team and project):
        raise SandboxUnavailable('The OIDC token does not name a Vercel team and project')
    creds = SandboxCredentials(token=token, team_id=team, project_id=project)
    return SyncSandboxClient.create(options=SandboxServiceOptions(credentials_factory=lambda: creds))


def build_image(cl):
    """Build the base snapshot once: a VM with network on, packages installed, then frozen."""
    from vercel.sandbox import NetworkPolicy, SandboxResources
    box = cl.create_sandbox(resources=SandboxResources(vcpus=2, memory=4096), execution_time_limit=600,
                            network_policy=NetworkPolicy.allow_all(), tags={'kind': 'quant-image'}, destroy=False)
    script = ('set -e; sudo mkdir -p /opt/q && sudo chown "$(id -u)" /opt/q; uv venv -q --python 3.13 /opt/q; '
              f'uv pip install -q --python /opt/q/bin/python {" ".join(PACKAGES)}; '
              "/opt/q/bin/python -c 'import numpy, pandas, scipy, statsmodels, sklearn'")
    r = box.run_command('bash', ['-lc', script], capture_output=True)
    if r.returncode != 0:
        try:
            box.stop()
        except Exception:  # noqa: BLE001
            pass
        raise SandboxUnavailable(f'Could not build the sandbox image: {(r.stderr or b"").decode()[-400:]}')
    snap = box.snapshot(expiration=0)
    db.run("""insert into sandbox_images (name, snapshot_id) values (%s, %s)
              on conflict (name) do update set snapshot_id = excluded.snapshot_id, created_at = now()""",
           (IMAGE, snap.id))
    return snap.id


def image(cl, rebuild=False):
    row = None if rebuild else db.one('select snapshot_id from sandbox_images where name = %s', (IMAGE,))
    return row['snapshot_id'] if row else build_image(cl)


def run(job, script, frames, oidc=None, wall=None):
    """Run one backtest. frames maps file name -> gzipped CSV bytes. Returns (result dict, sandbox info).

    wall shortens the wall-clock limit (a dry run); it never lengthens it."""
    from vercel.sandbox import NetworkPolicy, SandboxResources, SnapshotSource
    WALL_SECONDS = min(int(wall), globals()['WALL_SECONDS']) if wall else globals()['WALL_SECONDS']  # noqa: N806
    cl = client(oidc)
    info = {'vcpus': VCPUS, 'memory_mb': VM_MEMORY_MB, 'wall_seconds': WALL_SECONDS, 'network': 'deny-all'}
    started = time.time()
    job = {**job, 'memory_mb': SCRIPT_MEMORY_MB, 'wall_seconds': WALL_SECONDS - 10, 'cpu_seconds': WALL_SECONDS * VCPUS}
    try:
        for attempt in range(2):
            snap = image(cl, rebuild=attempt > 0)
            try:
                managed = cl.create_sandbox(source=SnapshotSource(snapshot_id=snap),
                                            resources=SandboxResources(vcpus=VCPUS, memory=VM_MEMORY_MB),
                                            execution_time_limit=WALL_SECONDS + 90,
                                            network_policy=NetworkPolicy.deny_all(), env={},
                                            tags={'kind': 'backtest', 'run': str(job.get('run_id', ''))[:60]})
                break
            except Exception as e:  # noqa: BLE001 - a missing or expired snapshot is rebuilt once
                if attempt:
                    raise SandboxUnavailable(f'Could not start a sandbox: {str(e)[:300]}')
        with managed as box:
            info['sandbox'] = getattr(box, 'name', None)
            info['boot_ms'] = int((time.time() - started) * 1000)
            box.run_command('mkdir', ['-p', '/work/data'])
            box.fs.write_bytes('/work/run.py', RUNNER.read_bytes())
            box.fs.write_bytes('/work/script.py', script.encode())
            box.fs.write_bytes('/work/job.json', json.dumps(job).encode())
            for name, raw in frames.items():
                box.fs.write_bytes(f'/work/data/{name}', raw)
            t = time.time()
            r = box.run_command('timeout', ['-s', 'KILL', str(WALL_SECONDS), '/opt/q/bin/python', '-I',
                                            '/work/run.py', '/work'], capture_output=True, env={})
            info['run_ms'] = int((time.time() - t) * 1000)
            info['exit_code'] = r.returncode
            try:
                result = json.loads(box.fs.read_bytes('/work/result.json') or b'{}')
            except Exception:  # noqa: BLE001
                result = {}
            if not result:
                killed = r.returncode in (137, -9) or info['run_ms'] >= WALL_SECONDS * 1000 - 500
                result = {'ok': False, 'stage': 'limits',
                          'error': f'The script ran longer than {WALL_SECONDS} seconds' if killed
                          else 'The script stopped without a result (memory limit or crash)',
                          'detail': (r.stderr or b'').decode(errors='replace')[-1500:]}
    except SandboxUnavailable:
        raise
    except Exception as e:  # noqa: BLE001
        raise SandboxUnavailable(f'Sandbox error: {str(e)[:300]}')
    finally:
        try:
            cl.close()
        except Exception:  # noqa: BLE001
            pass
    info['total_ms'] = int((time.time() - started) * 1000)
    return result, info
