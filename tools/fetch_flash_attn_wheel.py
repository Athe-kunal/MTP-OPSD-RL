"""Fetch the official flash-attn 2.8.3 wheel into wheels/ under a filename that matches its metadata.

Upstream names the wheel `flash_attn-2.8.3+cu12torch2.8cxx11abiTRUE-...whl`, but its METADATA and dist-info say
version `2.8.3`. uv compares the two and reinstalls flash-attn on every `uv run` / `uv sync`. Saving the same bytes
as `flash_attn-2.8.3-...whl` removes the mismatch. The sha256 is checked against the upstream wheel; nothing inside
the wheel is modified. Build: CUDA 12, torch 2.8, C++11 ABI, CPython 3.13, linux x86_64.

Run once before `uv sync` (stdlib only):  python3 tools/fetch_flash_attn_wheel.py
"""
import hashlib
import pathlib
import shutil
import urllib.request

URL = ("https://github.com/Dao-AILab/flash-attention/releases/download/v2.8.3/"
       "flash_attn-2.8.3+cu12torch2.8cxx11abiTRUE-cp313-cp313-linux_x86_64.whl")
SHA256 = "7dd8c64a414130c82d83a472f5498c1b899fba37a30e2a793a7a4dc5dd61a062"
DEST = pathlib.Path(__file__).resolve().parents[1] / "wheels" / "flash_attn-2.8.3-cp313-cp313-linux_x86_64.whl"


def sha256(path):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def main():
    if DEST.exists() and sha256(DEST) == SHA256:
        print(f"ok: {DEST} (sha256 verified)")
        return
    DEST.parent.mkdir(exist_ok=True)
    tmp = DEST.with_suffix(".part")
    print(f"downloading {URL}")
    with urllib.request.urlopen(URL) as r, open(tmp, "wb") as f:
        shutil.copyfileobj(r, f)
    got = sha256(tmp)
    if got != SHA256:
        tmp.unlink()
        raise SystemExit(f"sha256 mismatch: got {got}, expected {SHA256}")
    tmp.rename(DEST)
    print(f"ok: {DEST} (sha256 verified)")


if __name__ == "__main__":
    main()
