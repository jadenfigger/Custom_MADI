"""List / selectively extract members of Zenodo 20527091 archives using HTTP range requests.

usage: remote_zip.py list ARCHIVE
       remote_zip.py get ARCHIVE REGEX OUTDIR
Member CRC32s are checked by zipfile on extraction.
"""
import io, os, re, sys, time, zipfile, urllib.request
from concurrent.futures import ThreadPoolExecutor
BASE = "https://zenodo.org/api/records/20527091/files/%s/content"

class HTTPFile(io.RawIOBase):
    def __init__(s, url):
        s.url, s.pos, s.cache = url, 0, (0, b"")
        r = s._req(0, 0)
        s.size = int(r.headers["Content-Range"].split("/")[1])
    def _req(s, a, b):
        for k in range(8):
            try:
                return urllib.request.urlopen(urllib.request.Request(
                    s.url, headers={"Range": f"bytes={a}-{b}", "User-Agent": "python-urllib"}), timeout=120)
            except Exception as e:
                err = e; time.sleep(2 * (k + 1))
        raise err
    def seekable(s): return True
    def readable(s): return True
    def tell(s): return s.pos
    def seek(s, o, w=0):
        s.pos = o if w == 0 else (s.pos + o if w == 1 else s.size + o); return s.pos
    def read(s, n=-1):
        if n is None or n < 0: n = s.size - s.pos
        n = min(n, s.size - s.pos)
        out = b""
        while len(out) < n:
            a, buf = s.cache
            if a <= s.pos < a + len(buf):
                c = buf[s.pos - a: s.pos - a + n - len(out)]
                out += c; s.pos += len(c); continue
            end = min(s.size, s.pos + max(n - len(out), 8 << 20)) - 1
            data = None
            for k in range(40):
                try:
                    r = s._req(s.pos, end)
                    if r.status != 206: raise IOError(f"status {r.status}")
                    data = r.read()
                    if len(data) != end - s.pos + 1: raise IOError("short read")
                    break
                except Exception: data = None; time.sleep(min(60, 3 * (k + 1)))
            if data is None: raise IOError("range read failed")
            s.cache = (s.pos, data)
        return out
    def readinto(s, b):
        d = s.read(len(b)); b[:len(d)] = d; return len(d)

def main():
    cmd, arc = sys.argv[1:3]
    z = zipfile.ZipFile(HTTPFile(BASE % arc))
    if cmd == "list":
        for i in z.infolist():
            if not i.is_dir(): print(i.file_size, i.compress_size, i.filename)
        return
    rx, out = re.compile(sys.argv[3]), os.path.abspath(sys.argv[4])
    todo = []
    for i in z.infolist():
        if i.is_dir() or not rx.search(i.filename): continue
        p = os.path.abspath(os.path.join(out, i.filename))
        assert p.startswith(out + os.sep)
        if os.path.exists(p) and os.path.getsize(p) == i.file_size: continue
        todo.append((i, p))
    nw = int(sys.argv[5]) if len(sys.argv) > 5 else 8
    import threading
    loc = threading.local()
    def one(t):
        i, p = t
        if not hasattr(loc, "z"): loc.z = zipfile.ZipFile(HTTPFile(BASE % arc))
        os.makedirs(os.path.dirname(p), exist_ok=True)
        with loc.z.open(i) as f, open(p + ".part", "wb") as g:
            while (b := f.read(1 << 22)): g.write(b)
        os.replace(p + ".part", p)
    with ThreadPoolExecutor(nw) as ex: list(ex.map(one, todo))
    print("done", len(todo))
if __name__ == "__main__": main()
