import concurrent.futures, hashlib, pathlib, re, sys, time, urllib.request
url, destination = sys.argv[1:3]
import urllib.parse
p = pathlib.Path(destination)
req = urllib.request.Request(url, headers={'Range': 'bytes=0-0'})
with urllib.request.urlopen(req, timeout=60) as r:
    if r.status != 206:
        raise RuntimeError('Server does not support byte ranges')
    total = int(r.headers['Content-Range'].split('/')[-1])
start = p.stat().st_size if p.exists() else 0
print(f'Resuming {start}/{total}', flush=True)
chunk = 16 * 1024 * 1024

def fetch(bounds):
    a,b = bounds
    for attempt in range(8):
        try:
            req = urllib.request.Request(url, headers={'Range': f'bytes={a}-{b}'})
            with urllib.request.urlopen(req, timeout=90) as r:
                if r.status != 206 or not r.headers['Content-Range'].startswith(f'bytes {a}-{b}/'):
                    raise RuntimeError('Unexpected range response')
                data = r.read()
            if len(data) != b-a+1:
                raise RuntimeError('Incomplete chunk')
            with p.open('r+b') as f:
                f.seek(a)
                f.write(data)
            return len(data)
        except Exception:
            if attempt == 7:
                raise
            time.sleep(min(2 ** attempt, 20))

p.touch(exist_ok=True)
done = start
with concurrent.futures.ThreadPoolExecutor(max_workers=8) as pool:
    tasks = [pool.submit(fetch,(a,min(a+chunk,total)-1)) for a in range(start,total,chunk)]
    for future in concurrent.futures.as_completed(tasks):
        done += future.result()
        print(f'{done/total:.1%} ({done//1048576} MiB)', flush=True)
# Compare against the publisher's package index hash when available.
index = sys.argv[3] if len(sys.argv) > 3 else url.rsplit('/',1)[0] + '/'
with urllib.request.urlopen(index, timeout=60) as r:
    html = urllib.parse.unquote(r.read().decode())
match = re.search(re.escape(p.name) + r'#sha256=([a-f0-9]{64})', html)
if not match:
    raise RuntimeError('Publisher SHA256 missing; do not install before verifying')
h = hashlib.sha256()
with p.open('rb') as f:
    for block in iter(lambda:f.read(8*1024*1024), b''):
        h.update(block)
if h.hexdigest() != match[1]:
    raise RuntimeError('SHA256 mismatch')
print('VERIFIED_SHA256', h.hexdigest(), flush=True)
