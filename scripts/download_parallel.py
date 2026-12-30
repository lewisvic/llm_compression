import os, sys, time, json, hashlib, threading, concurrent.futures, subprocess

repo = sys.argv[1]
local_dir = sys.argv[2]
files = sys.argv[3:]
os.makedirs(local_dir, exist_ok=True)
token = open('/root/.hf_token').read().strip()
CHUNK = 16 * 1024 * 1024
WORKERS = 24
manifest_path = os.path.join(local_dir, '.download_manifest.json')
manifest = json.load(open(manifest_path)) if os.path.exists(manifest_path) else {}
lock = threading.Lock()

def save_manifest():
    with lock:
        tmp = manifest_path + '.tmp'
        with open(tmp, 'w') as f:
            json.dump(manifest, f)
        os.replace(tmp, manifest_path)

def fetch_chunk(url, start, end, retries=10):
    err = None
    for attempt in range(retries):
        try:
            cmd = ['curl','-sS','-L','--fail','--connect-timeout','30','--max-time','240',
                   '-H', f'Authorization: Bearer {token}', '-r', f'{start}-{end}', url]
            p = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE)
            if p.returncode != 0:
                raise RuntimeError(f'curl rc={p.returncode} {p.stderr[:200]!r}')
            if len(p.stdout) != end - start + 1:
                raise RuntimeError(f'short read {len(p.stdout)} != {end-start+1}')
            return p.stdout
        except Exception as e:
            err = e
            time.sleep(min(2 ** attempt, 15))
    raise err

def download_one(spec):
    name, size_s, sha = spec.split(':')
    size = int(size_s)
    url = f'https://huggingface.co/{repo}/resolve/main/{name}'
    dest = os.path.join(local_dir, name)
    known = manifest.get(name, {})
    if os.path.exists(dest) and os.path.getsize(dest) == size and known.get('verified'):
        print('already complete (manifest verified)', name, flush=True)
        return
    nchunks = (size + CHUNK - 1) // CHUNK
    done = set(manifest.get(name, {}).get('done', []))
    if not os.path.exists(dest) or os.path.getsize(dest) != size:
        with open(dest, 'wb') as f:
            f.truncate(size)
        done = set()
        manifest[name] = {'done': []}
        save_manifest()
    print(f'downloading {name}: {size/1e9:.2f} GB, {len(done)}/{nchunks} chunks done', flush=True)
    fd = os.open(dest, os.O_RDWR)
    pending = [i for i in range(nchunks) if i not in done]
    t0 = time.time()
    def work(i):
        start = i * CHUNK
        end = min(size - 1, start + CHUNK - 1)
        data = fetch_chunk(url, start, end)
        os.pwrite(fd, data, start)
        with lock:
            done.add(i)
            manifest.setdefault(name, {'done': []})['done'] = sorted(done)
            if len(done) % 2 == 0 or len(done) == nchunks:
                tmp = manifest_path + '.tmp'
                with open(tmp, 'w') as f:
                    json.dump(manifest, f)
                os.replace(tmp, manifest_path)
        return len(data)
    total = sum(min(CHUNK, size - i * CHUNK) for i in pending)
    got = 0
    last = time.time()
    with concurrent.futures.ThreadPoolExecutor(max_workers=WORKERS) as ex:
        for fut in concurrent.futures.as_completed([ex.submit(work, i) for i in pending]):
            got += fut.result()
            if time.time() - last > 10:
                el = time.time() - t0
                print(f'{name}: {got/1e9:.2f}/{total/1e9:.2f} GB this run, {got/el/1e6:.1f} MB/s', flush=True)
                last = time.time()
    os.close(fd)
    assert os.path.getsize(dest) == size
    print('verifying sha256', name, flush=True)
    h = hashlib.sha256()
    with open(dest, 'rb') as f:
        for b in iter(lambda: f.read(8*1024*1024), b''):
            h.update(b)
    if h.hexdigest() != sha:
        raise RuntimeError(f'sha mismatch {name}: {h.hexdigest()} != {sha}')
    manifest.setdefault(name, {})['verified'] = True
    save_manifest()
    print('completed', name, flush=True)

if __name__ == '__main__':
    for spec in files:
        download_one(spec)
