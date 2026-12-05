#!/usr/bin/env python3
"""Start, watch and stop the training on Runpod. Standard library only; see runpod/README.md.

Everything lives on one Runpod *global volume* (mounts in any data center), so a pod can be placed
wherever a suitable GPU is free and a new pod picks up where the last one stopped:

    rp.py setup                    # once: global volume, wandb secret, SSH key
    rp.py launch                   # up + push --data + start pipeline
    rp.py status | logs -f | ssh   # watch it
    rp.py down                     # stop the job cleanly and delete the pod (the volume stays)

The API key is read from RUNPOD_API_KEY or ~/.runpod/config.toml (written by `runpodctl doctor`).
"""
import argparse
import getpass
import json
import os
import re
import shlex
import subprocess
import sys
import time
import urllib.error
import urllib.request

API = os.getenv('RUNPOD_API_URL', 'https://api.runpod.io/v2')
REPO = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

VOLUME_NAME = os.getenv('TOUHOU_VOLUME_NAME', 'touhou-ai')   # the global volume
DEFAULT_POD = 'touhou-ai'
VOLUME_PATH = '/workspace'                               # where the global volume is mounted
VOL = f'{VOLUME_PATH}/touhou-ai'                         # our directory on it (runpod/pod/common.sh)
IMAGE = 'runpod/base:2.1.1-ubuntu2404'                   # Ubuntu 24.04, Python 3.12, sshd; torch comes from pip
WANDB_SECRET = 'touhou_ai_wandb_key'  # names are case-insensitive; WANDB_API_KEY may be taken
STREAM_SECRET = 'touhou_ai_twitch_stream_key'  # optional; with it the eval env is streamed (runpod/train.env STREAM)

# GPUs worth renting for this job, tried cheapest first. The policy is small: any of these finishes a
# PPO update quickly, so what matters is price and enough vCPUs for the env processes.
GPUS = [
    'NVIDIA GeForce RTX 4090', 'NVIDIA GeForce RTX 5090', 'NVIDIA GeForce RTX 3090', 'NVIDIA RTX A5000',
    'NVIDIA RTX A6000', 'NVIDIA A40', 'NVIDIA L40', 'NVIDIA L40S', 'NVIDIA RTX 6000 Ada Generation',
    'NVIDIA RTX 5000 Ada Generation', 'NVIDIA RTX PRO 4500 Blackwell', 'NVIDIA RTX PRO 4500 Blackwell Server Edition',
    'NVIDIA RTX PRO 5000 Blackwell', 'NVIDIA RTX PRO 6000 Blackwell Server Edition',
]


def configure(name):
    """Set the pod this invocation works on. A pod other than the default one is a separate run on the
    same volume: its code, job state, checkpoints and logs live under runs/<name>/, only data/ is shared."""
    global NAME, RUN, START_CMD
    if not re.match(r'^[a-z0-9][a-z0-9-]*$', name):
        die(f'bad pod name {name!r}: lower-case letters, digits and dashes')
    NAME = name
    RUN = VOL if name == DEFAULT_POD else f'{VOL}/runs/{name}'
    # Container start command: unpack the code from the volume, start the job if one is set, then hand
    # over to the image's own start script (sshd, keeps the container alive).
    START_CMD = (
        f'mkdir -p /opt/touhou-ai /root/touhou/logs; '
        f'if [ -f {RUN}/code.tar.gz ]; then tar -xzf {RUN}/code.tar.gz -C /opt/touhou-ai '
        f'&& bash /opt/touhou-ai/runpod/pod/entry.sh >> /root/touhou/logs/entry.log 2>&1; fi; '
        f'exec /start.sh'
    )


def die(msg):
    print(f'error: {msg}', file=sys.stderr)
    sys.exit(1)


def api_key():
    key = os.getenv('RUNPOD_API_KEY')
    if key:
        return key
    path = os.path.expanduser('~/.runpod/config.toml')
    if os.path.exists(path):
        m = re.search(r'''(?im)^\s*apikey\s*=\s*["']([^"']+)["']''', open(path).read())
        if m:
            return m.group(1)
    die('no Runpod API key: set RUNPOD_API_KEY or run `runpodctl doctor`')


def api(method, path, body=None, ok=(200, 201, 204)):
    req = urllib.request.Request(API + path, method=method,
                                 data=json.dumps(body).encode() if body is not None else None,
                                 headers={'Authorization': f'Bearer {api_key()}', 'Content-Type': 'application/json',
                                          'User-Agent': 'touhou-ai-rp/1'})
    for attempt in range(5):
        try:
            with urllib.request.urlopen(req, timeout=60) as r:
                data = r.read()
                return json.loads(data) if data else None
        except urllib.error.HTTPError as e:
            data = e.read().decode(errors='replace')
            if e.code == 429 or e.code >= 500:
                time.sleep(int(e.headers.get('Retry-After') or 2 ** attempt))
                continue
            raise ApiError(e.code, data) from None
    raise ApiError(0, f'{method} {path}: gave up after retries')


class ApiError(Exception):
    def __init__(self, status, body):
        super().__init__(f'{status}: {body}')
        self.status, self.body = status, body


def paged(path, key):
    items, cursor = [], None
    while True:
        r = api('GET', path + (f'{"&" if "?" in path else "?"}cursor={cursor}' if cursor else ''))
        items += r.get(key, [])
        page = r.get('pagination') or {}
        if not page.get('hasNextPage'):
            return items
        cursor = page['nextCursor']


def find_volume():
    vols = [v for v in paged('/global-volumes', 'globalVolumes') if v.get('name') == VOLUME_NAME]
    return vols[0] if vols else None


def find_pod(required=True):
    pods = [p for p in paged('/pods', 'pods') if p.get('name') == NAME]
    if not pods:
        if required:
            die(f'no pod named {NAME}; start one with `rp.py up`')
        return None
    return api('GET', f'/pods/{pods[0]["id"]}')


# ---------------------------------------------------------------------------------------------- ssh

def ssh_identity():
    for path in [os.getenv('RUNPOD_SSH_KEY'), '~/.runpod/ssh/runpodctl-ssh-key', '~/.ssh/id_ed25519', '~/.ssh/id_rsa',
                 '~/.ssh/id_ed25519_master']:
        if path and os.path.exists(os.path.expanduser(path)):
            return os.path.expanduser(path)
    return None


def ssh_base(pod):
    direct = (pod.get('ssh') or {}).get('direct')
    if pod.get('status') != 'RUNNING' or not direct:
        die(f'pod {pod["id"]} is {pod.get("status")} without direct SSH yet; try again in a minute')
    cmd = ['ssh', '-p', str(direct['port']), '-o', 'StrictHostKeyChecking=no', '-o', 'UserKnownHostsFile=/dev/null',
           '-o', 'LogLevel=ERROR', '-o', 'ServerAliveInterval=30', '-o', 'ConnectTimeout=20']
    ident = ssh_identity()
    if ident:
        cmd += ['-i', ident, '-o', 'IdentitiesOnly=yes']
    return cmd + [f'{direct["username"]}@{direct["host"]}']


def remote(pod, script, stdin=None, check=True, capture=False, tty=False):
    cmd = ssh_base(pod) + (['-t'] if tty else []) + ['bash', '-c', shlex.quote(script)]
    r = subprocess.run(cmd, input=stdin, stdout=subprocess.PIPE if capture else None)
    if check and r.returncode != 0:
        die(f'remote command failed (exit {r.returncode})')
    return r.stdout.decode() if capture else r.returncode


# ------------------------------------------------------------------------------------------- setup

def cmd_setup(args):
    vol = find_volume()
    if vol:
        print(f'global volume {VOLUME_NAME}: {vol["id"]} (exists)')
    else:
        vol = api('POST', '/global-volumes', {'name': VOLUME_NAME})
        print(f'global volume {VOLUME_NAME}: {vol["id"]} (created)')

    secrets = {s['name'].lower(): s for s in paged('/account/secrets', 'secrets')}
    for name, env, label, required, replace in [(WANDB_SECRET, 'WANDB_API_KEY', 'wandb API key', True, args.wandb),
                                                (STREAM_SECRET, 'STREAM_KEY', 'Twitch stream key (empty: no streaming)', False, args.stream_key)]:
        existing = secrets.get(name.lower())
        if existing and not replace:
            print(f'secret {name}: exists')
            continue
        value = os.getenv(env) or (getpass.getpass(f'{label}: ').strip() if sys.stdin.isatty() else '')
        if not value:
            if required:
                die(f'no {label} given (set {env})')
            print(f'secret {name}: skipped')
            continue
        if existing:
            api('PATCH', f'/account/secrets/{existing["id"]}', {'value': value})
            print(f'secret {name}: replaced')
        else:
            api('POST', '/account/secrets', {'name': name, 'value': value, 'description': f'{label} for touhou-ai pods'})
            print(f'secret {name}: created')

    pubs = [p for p in [args.ssh_key, (ssh_identity() or '') + '.pub'] if p and os.path.exists(os.path.expanduser(p))]
    if pubs:
        keys = api('GET', '/account/ssh-keys').get('keys', [])
        have = {k.split()[1] for k in keys if len(k.split()) > 1}
        new = [open(os.path.expanduser(p)).read().strip() for p in pubs]
        new = [k for k in new if k.split()[1] not in have]
        if new:
            api('PUT', '/account/ssh-keys', {'keys': keys + new})
            print(f'ssh keys: added {len(new)}')
        else:
            print('ssh keys: already registered')


# --------------------------------------------------------------------------------------------- pods

def candidates(args):
    gpus = api('GET', '/catalog/gpus?include=AVAILABILITY&product=POD')['gpus']
    by_id = {g['id']: g for g in gpus}
    wanted = args.gpu or GPUS
    clouds = ['SECURE', 'COMMUNITY'] if args.cloud == 'ALL' else [args.cloud]
    out = []
    for gid in wanted:
        g = by_id.get(gid)
        if not g:
            print(f'  unknown GPU type {gid!r}', file=sys.stderr)
            continue
        for cloud in clouds:
            price = (g.get('price') or {}).get(cloud.lower())
            if not price or not g.get(cloud.lower()) or price > args.max_price:
                continue
            if g.get('availability') == 'NONE' and not args.gpu:
                continue
            out.append((price, gid, cloud, g.get('availability')))
    return sorted(out)


def cmd_gpus(args):
    for price, gid, cloud, avail in candidates(args):
        print(f'  ${price:.2f}/h  {cloud:9} {avail or "?":6}  {gid}')


def pod_body(args, gpu, cloud, vol):
    body = {
        'name': NAME,
        'image': args.image,
        'cloud': cloud,
        'gpu': {'id': gpu, 'count': 1, 'minVcpuCountPerGpu': args.min_vcpu, 'minRamPerGpu': args.min_ram,
                'minCudaVersion': '12.8'},
        'disk': args.disk,
        'ports': ['22/tcp'],
        'startSsh': True,
        'mounts': {'global': [{'volumeId': vol['id'], 'path': VOLUME_PATH}]},
        'env': {'WANDB_API_KEY': '{{ RUNPOD_SECRET_%s }}' % WANDB_SECRET,
                'STREAM_KEY': '{{ RUNPOD_SECRET_%s }}' % STREAM_SECRET,
                **({} if NAME == DEFAULT_POD else {'TOUHOU_RUN': NAME})},
        'entrypoint': ['bash', '-c'],
        'cmd': [START_CMD],
    }
    if args.datacenter:
        body['dataCenterIds'] = args.datacenter
    return body


def container_errors(pod_id):
    """'error creating container' lines from the pod's system log (the API still says RUNNING)."""
    try:
        req = urllib.request.Request(f'{API}/pods/{pod_id}/logs', headers={'Authorization': f'Bearer {api_key()}'})
        with urllib.request.urlopen(req, timeout=15) as r:
            text = r.read(200_000).decode(errors='replace')
    except Exception:
        return []
    return re.findall(r'error creating container: ([^"]+)', text)


def wait_running(pod_id, timeout=900):
    """Wait for SSH; returns the pod, or None after terminating a pod whose container cannot start."""
    t0, last = time.time(), None
    while time.time() - t0 < timeout:
        pod = api('GET', f'/pods/{pod_id}')
        status = pod.get('status')
        if status != last:
            print(f'  {status}')
            last = status
        if status == 'RUNNING' and (pod.get('ssh') or {}).get('direct'):
            return pod
        if status in ('EXITED', 'ERROR', 'TERMINATED'):
            die(f'pod went {status}')
        errors = container_errors(pod_id) if time.time() - t0 > 60 else []
        if len(errors) >= 3:
            print(f'  container cannot start: {errors[-1]}; terminating the pod')
            api('POST', f'/pods/{pod_id}/action', {'action': 'terminate'})
            return None
        time.sleep(10)
    die('pod did not come up in time')


def describe(pod):
    gpu = pod.get('gpu') or {}
    direct = (pod.get('ssh') or {}).get('direct') or {}
    return (f'{pod["id"]} {pod.get("status")} in {pod.get("dataCenterId")} ({pod.get("cloud")}): '
            f'{gpu.get("count", 1)}x {gpu.get("id")}, {gpu.get("vcpuCount", "?")} vCPU, {gpu.get("memory", "?")} GB RAM, '
            f'${pod.get("cost", 0):.3f}/h'
            + (f'\n  ssh root@{direct.get("host")} -p {direct.get("port")}' if direct else ''))


def cmd_up(args):
    existing = find_pod(required=False)
    if existing:
        print(f'pod already exists: {describe(existing)}')
        if existing.get('status') == 'EXITED':
            print('starting it')
            api('POST', f'/pods/{existing["id"]}/action', {'action': 'start'})
        return wait_running(existing['id'])
    vol = find_volume() or die('no global volume; run `rp.py setup` first')
    cands = candidates(args)
    if not cands:
        die('no GPU type matches; see `rp.py gpus`, --max-price, --cloud')
    for price, gpu, cloud, avail in cands:
        print(f'trying {gpu} ({cloud}, ${price:.2f}/h, availability {avail})', flush=True)
        try:
            pod = api('POST', '/pods', pod_body(args, gpu, cloud, vol))
        except ApiError as e:
            if e.status in (400, 403, 409):
                detail = e.body
                try:
                    detail = json.loads(e.body).get('detail') or e.body
                except ValueError:
                    pass
                print(f'  not placed: {str(detail)[:200]}')
                continue
            if e.status == 402:
                die('insufficient balance')
            raise
        print(f'created pod {pod["id"]}', flush=True)
        pod = wait_running(pod['id'])
        if pod is None:
            continue
        print(describe(pod))
        return pod
    die('no candidate could be placed (every one returned an error, see above)')


def cmd_status(args):
    pod = find_pod(required=False)
    if not pod:
        print(f'no pod named {NAME}')
        return
    print(describe(pod))
    rt = pod.get('runtime') or {}
    if rt:
        print(f'  uptime {rt.get("uptimeInSeconds", 0) // 60} min')
    if pod.get('status') == 'RUNNING' and (pod.get('ssh') or {}).get('direct'):
        remote(pod, f'''
cd {RUN}/state 2>/dev/null || exit 0
for f in job running finished failed paused n_envs overrides.env; do [ -f $f ] && echo "  $f: $(tr '\\n' ' ' < $f)"; done
grep -h 'stages in sync' replay_check.txt 2>/dev/null | sed 's/^/  replay check: /'
echo "  newest checkpoint: $(find /root/touhou/train/checkpoints {RUN}/train/checkpoints -name '*_steps.zip' 2>/dev/null | sed 's/.*touhou-ai_//' | sort -n | tail -1)"
nvidia-smi --query-gpu=utilization.gpu,memory.used --format=csv,noheader 2>/dev/null | sed 's/^/  gpu: /'
echo "  load: $(cut -d' ' -f1-3 /proc/loadavg)"
tail -n {args.lines} /root/touhou/logs/current 2>/dev/null | sed 's/^/  | /'
''', check=False)


def cmd_down(args):
    pod = find_pod()
    if pod.get('status') == 'RUNNING' and (pod.get('ssh') or {}).get('direct') and not args.force:
        stop_job(pod)
    if args.stop:
        api('POST', f'/pods/{pod["id"]}/action', {'action': 'stop'})
        print(f'stopped pod {pod["id"]} (rp.py up starts it again on the same machine)')
    else:
        api('POST', f'/pods/{pod["id"]}/action', {'action': 'terminate'})
        print(f'terminated pod {pod["id"]}; the volume {VOLUME_NAME} keeps the data')


# ---------------------------------------------------------------------------------------- transfer

def code_archive():
    """The committed tree plus uncommitted changes to tracked files, as a .tar.gz."""
    tree = subprocess.run(['git', 'stash', 'create'], cwd=REPO, capture_output=True, text=True).stdout.strip() or 'HEAD'
    desc = subprocess.run(['git', 'describe', '--always', '--dirty'], cwd=REPO, capture_output=True, text=True).stdout.strip()
    data = subprocess.run(['git', 'archive', '--format=tar.gz', tree], cwd=REPO, capture_output=True, check=True).stdout
    untracked = subprocess.run(['git', 'ls-files', '--others', '--exclude-standard', 'src', 'runpod', 'lib'],
                               cwd=REPO, capture_output=True, text=True).stdout.split()
    if untracked:
        print(f'  note: untracked files are not uploaded: {" ".join(untracked[:5])}{" ..." if len(untracked) > 5 else ""}')
    return data, desc


def cmd_push(args, pod=None):
    pod = pod or find_pod()
    data, desc = code_archive()
    print(f'uploading code {desc} ({len(data) / 1e6:.1f} MB)')
    remote(pod, f'''set -e
mkdir -p {RUN}/state /opt/touhou-ai
cat > /tmp/code.tar.gz
cp /tmp/code.tar.gz {RUN}/code.tar.gz
echo {shlex.quote(desc)} > {RUN}/state/code-version
if flock -n /tmp/touhou-supervisor.lock true; then
    tar -xzf /tmp/code.tar.gz -C /opt/touhou-ai
    echo "  unpacked to /opt/touhou-ai"
else
    echo "  a job is running: the new code is used from its next start (rp.py restart)"
fi''', stdin=data)

    if args.data:
        game = os.path.join(REPO, 'res', 'game')
        if not any(f.upper().endswith('.DAT') for f in (os.listdir(game) if os.path.isdir(game) else [])):
            die(f'no .DAT files in {game}')
        upload_dir(pod, os.path.join(REPO, 'res'), 'game', 'game')
        if os.path.isdir(os.path.join(REPO, 'res', 'replays', 'th06')):
            upload_dir(pod, os.path.join(REPO, 'res'), 'replays/th06', 'replays')
        else:
            print('  no res/replays/th06: the replay check and demo conversion need it')
    if args.demos:
        if not os.path.isdir(os.path.join(REPO, 'demos', 'replays')):
            die('no demos/replays')
        upload_dir(pod, os.path.join(REPO, 'demos'), 'replays', 'demos')


def upload_dir(pod, parent, name, dest):
    """Stream parent/name to $VOL/data/dest/<basename of name> over ssh with tar (no compression)."""
    size = sum(os.path.getsize(os.path.join(d, f)) for d, _, fs in os.walk(os.path.join(parent, name)) for f in fs)
    print(f'uploading {name} ({size / 1e6:.1f} MB) to {VOL}/data/{dest}', flush=True)
    base = os.path.basename(name)
    # unpack on local disk, then copy: the volume cannot set permission bits or rename
    script = f"""set -e
rm -rf /tmp/upload && mkdir -p /tmp/upload {VOL}/data/{dest}
tar -xf - -C /tmp/upload --no-same-owner
cp -r /tmp/upload/{base}/. {VOL}/data/{dest}/{base if dest != base else ''}
rm -rf /tmp/upload
echo "  $(find {VOL}/data/{dest} -type f | wc -l) files in {VOL}/data/{dest}" """
    tar = subprocess.Popen(['tar', '-cf', '-', '-C', os.path.dirname(os.path.join(parent, name)), base], stdout=subprocess.PIPE)
    rc = subprocess.run(ssh_base(pod) + ['bash', '-c', shlex.quote(script)], stdin=tar.stdout).returncode
    tar.stdout.close()
    if tar.wait() != 0 or rc != 0:
        die(f'upload of {name} failed')


def cmd_start(args, pod=None):
    pod = pod or find_pod()
    sets = ''
    for kv in args.set or []:
        if not re.match(r'^[A-Z_][A-Z0-9_]*=', kv):
            die(f'--set takes KEY=VALUE, got {kv!r}')
        key, value = kv.split('=', 1)
        # rewrite the file whole: the volume has no rename, which sed -i needs
        sets += (f'kept=$(grep -v "^{key}=" {RUN}/state/overrides.env 2>/dev/null || true)\n'
                 f'{{ [ -z "$kept" ] || printf "%s\\n" "$kept"; echo {shlex.quote(key + "=" + shlex.quote(value))}; }} > {RUN}/state/overrides.env\n')
    job = args.job or ''
    remote(pod, f'''set -e
mkdir -p {RUN}/state
[ -f /opt/touhou-ai/runpod/pod/entry.sh ] || {{ echo "no code on the pod; run rp.py push first"; exit 1; }}
{f"echo {shlex.quote(job)} > {RUN}/state/job" if job else ""}
rm -f {RUN}/state/paused {RUN}/state/finished
{sets}
bash /opt/touhou-ai/runpod/pod/entry.sh''')
    print('started; follow it with: rp.py logs -f')


def stop_job(pod):
    print('stopping the job (checkpoints are synced to the volume first)')
    remote(pod, f'''
touch {RUN}/state/paused {RUN}/state/stop-requested
free() {{ flock -n /tmp/touhou-supervisor.lock true; }}
# [s]rc: the pattern must not match this shell's own command line
pkill -INT -f '[s]rc/(main|replay_demos|replay_check).py' || true
for i in $(seq 60); do free && break; sleep 2; done
free || {{ echo "  still running after 2 min, killing"; pkill -KILL -f '[s]rc/(main|replay_demos|replay_check).py' || true; }}
# the supervisor copies the checkpoints to the volume before it lets go of the lock
for i in $(seq 150); do free && break; sleep 2; done
free || echo "  the supervisor is still running"
echo "  stopped"''', check=False)


def cmd_stop_job(args):
    stop_job(find_pod())


def cmd_restart(args):
    pod = find_pod()
    stop_job(pod)
    cmd_push(argparse.Namespace(data=False, demos=False), pod)
    cmd_start(argparse.Namespace(job=None, set=args.set), pod)


def cmd_launch(args):
    pod = cmd_up(args)
    cmd_push(args, pod)
    cmd_start(args, pod)


def cmd_logs(args):
    pod = find_pod()
    what = {'job': '/root/touhou/logs/current', 'supervisor': '/root/touhou/logs/supervisor.log',
            'entry': '/root/touhou/logs/entry.log'}[args.which]
    remote(pod, f'tail -n {args.lines} {"-F" if args.follow else ""} {what}', check=False)


def cmd_ssh(args):
    pod = find_pod()
    if args.command:
        sys.exit(remote(pod, ' '.join(args.command), check=False))
    os.execvp('ssh', ssh_base(pod))


def cmd_pull(args):
    pod = find_pod()
    base = ssh_base(pod)
    dest = os.path.join(REPO, 'train', 'runpod')
    os.makedirs(dest, exist_ok=True)
    rsh = ' '.join(shlex.quote(a) for a in base[:-1])
    src = f'{base[-1]}:{RUN}/train/{args.what}'
    print(f'{src} -> {dest}')
    sys.exit(subprocess.run(['rsync', '-av', '-e', rsh, src, dest]).returncode)


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('--name', default=os.getenv('TOUHOU_POD_NAME', DEFAULT_POD),
                   help='pod to work on (default touhou-ai); another name is a separate run on the same volume')
    sub = p.add_subparsers(dest='command', required=True)

    s = sub.add_parser('setup', help='create the global volume, the wandb secret, register the SSH key')
    s.add_argument('--wandb', action='store_true', help='replace the wandb secret (reads WANDB_API_KEY or prompts)')
    s.add_argument('--stream-key', action='store_true', help='set or replace the Twitch stream key secret (reads STREAM_KEY or prompts)')
    s.add_argument('--ssh-key', help='public key to register (default: the key rp.py connects with)')
    s.set_defaults(fn=cmd_setup)

    def placement(sp):
        sp.add_argument('--gpu', action='append', help='GPU type id to try (repeatable; default: the GPUS list)')
        # community hosts accept a global volume at create time but cannot mount it
        # ("failed to mount volumes: not available on this machine"), so secure only by default
        sp.add_argument('--cloud', default='SECURE', choices=['ALL', 'SECURE', 'COMMUNITY'])
        sp.add_argument('--max-price', type=float, default=float(os.getenv('RP_MAX_PRICE', '1.2')), help='USD per hour')
        sp.add_argument('--min-vcpu', type=int, default=int(os.getenv('RP_MIN_VCPU', '16')), help='vCPUs (env processes)')
        sp.add_argument('--min-ram', type=int, default=int(os.getenv('RP_MIN_RAM', '60')), help='GB of system RAM')
        sp.add_argument('--datacenter', action='append', help='restrict to these data centers (default: any)')
        sp.add_argument('--disk', type=int, default=60, help='container disk, GB')
        sp.add_argument('--image', default=IMAGE)

    s = sub.add_parser('gpus', help='GPU types that `up` would try, cheapest first')
    placement(s)
    s.set_defaults(fn=cmd_gpus)

    s = sub.add_parser('up', help='create the pod (or start the stopped one)')
    placement(s)
    s.set_defaults(fn=cmd_up)

    s = sub.add_parser('push', help='upload the code (git HEAD + tracked changes), and with --data the game data')
    s.add_argument('--data', action='store_true', help='also upload res/game/*.DAT and res/replays/th06')
    s.add_argument('--demos', action='store_true', help='also upload demos/replays (929 MB; the pod can regenerate them)')
    s.set_defaults(fn=cmd_push)

    s = sub.add_parser('start', help='start a job: pipeline (default), check, demos, pretrain, train, bench')
    s.add_argument('job', nargs='?', help='job to run (default: the last one set)')
    s.add_argument('--set', action='append', metavar='KEY=VALUE', help='override a runpod/train.env setting on this volume')
    s.set_defaults(fn=cmd_start)

    s = sub.add_parser('launch', help='up + push --data + start pipeline')
    placement(s)
    s.add_argument('--demos', action='store_true')
    s.add_argument('--set', action='append', metavar='KEY=VALUE')
    s.add_argument('--job', default='pipeline')
    s.set_defaults(fn=cmd_launch, data=True)

    s = sub.add_parser('status', help='pod, job state, newest checkpoint, log tail')
    s.add_argument('-n', '--lines', type=int, default=5)
    s.set_defaults(fn=cmd_status)

    s = sub.add_parser('logs', help='tail the job log')
    s.add_argument('which', nargs='?', default='job', choices=['job', 'supervisor', 'entry'])
    s.add_argument('-f', '--follow', action='store_true')
    s.add_argument('-n', '--lines', type=int, default=50)
    s.set_defaults(fn=cmd_logs)

    s = sub.add_parser('stop-job', help='stop the job cleanly (keeps the pod running)')
    s.set_defaults(fn=cmd_stop_job)

    s = sub.add_parser('restart', help='stop the job, push the code, start it again (resumes from the newest checkpoint)')
    s.add_argument('--set', action='append', metavar='KEY=VALUE', help='override a setting of runpod/train.env on the volume')
    s.set_defaults(fn=cmd_restart)

    s = sub.add_parser('down', help='stop the job and delete the pod (the volume stays)')
    s.add_argument('--stop', action='store_true', help='stop the pod instead of deleting it')
    s.add_argument('--force', action='store_true', help='do not stop the job cleanly first')
    s.set_defaults(fn=cmd_down)

    s = sub.add_parser('ssh', help='open a shell on the pod, or run a command there')
    s.add_argument('command', nargs=argparse.REMAINDER)
    s.set_defaults(fn=cmd_ssh)

    s = sub.add_parser('pull', help='download from the volume into train/runpod/ (default: best/ and pretrained/)')
    s.add_argument('what', nargs='?', default='{best,pretrained}')
    s.set_defaults(fn=cmd_pull)

    args = p.parse_args()
    configure(args.name)
    args.fn(args)


if __name__ == '__main__':
    main()
