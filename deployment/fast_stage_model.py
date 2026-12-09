"""Parallel multi-stream model stager for cross-region NFS -> local NVMe."""
import argparse
import concurrent.futures
import os
import shutil
import time
from pathlib import Path

CHUNK = 16 * 1024 * 1024


def copy_large_file(src: Path, dst: Path, threads: int = 16):
    size = src.stat().st_size
    if dst.is_file() and dst.stat().st_size == size:
        print(f"stage: already complete {dst} ({size} bytes)", flush=True)
        return
    tmp = dst.with_name(f".{dst.name}.part.{os.getpid()}")
    with tmp.open("wb") as f:
        f.truncate(size)
    offsets = list(range(0, size, CHUNK))
    t0 = time.monotonic()

    def copy_range(off: int) -> int:
        n = min(CHUNK, size - off)
        with open(src, "rb") as rf:
            rf.seek(off)
            buf = rf.read(n)
        if len(buf) != n:
            raise IOError(f"short read at {off}: {len(buf)} != {n}")
        fd = os.open(tmp, os.O_WRONLY)
        try:
            written = 0
            while written < n:
                written += os.pwrite(fd, buf[written:], off + written)
        finally:
            os.close(fd)
        return n

    done = 0
    next_log = 0.20
    with concurrent.futures.ThreadPoolExecutor(max_workers=threads) as ex:
        for n in ex.map(copy_range, offsets):
            done += n
            frac = done / size
            if frac >= next_log:
                dt = max(time.monotonic() - t0, 1e-3)
                print(f"stage: {dst.name} {frac*100:.0f}% ({done/1e9:.2f}/{size/1e9:.2f} GB, {done/1e6/dt:.1f} MB/s)", flush=True)
                next_log += 0.20
    if tmp.stat().st_size != size:
        tmp.unlink(missing_ok=True)
        raise IOError(f"size mismatch after copy: {tmp.stat().st_size} != {size}")
    tmp.replace(dst)
    dt = max(time.monotonic() - t0, 1e-3)
    print(f"stage: DONE {dst.name} ({size/1e9:.2f} GB in {dt:.1f}s = {size/1e6/dt:.1f} MB/s)", flush=True)


def stage_dir(src_dir: Path, dst_dir: Path, threads: int = 16):
    dst_dir.mkdir(parents=True, exist_ok=True)
    for item in sorted(src_dir.iterdir()):
        dst = dst_dir / item.name
        if item.is_dir():
            if dst.exists():
                shutil.rmtree(dst)
            shutil.copytree(item, dst)
        elif item.stat().st_size >= 64 * 1024 * 1024:
            copy_large_file(item, dst, threads=threads)
        else:
            if not dst.is_file() or dst.stat().st_size != item.stat().st_size:
                shutil.copy2(item, dst)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("src_pos", nargs="?", type=Path)
    p.add_argument("dst_pos", nargs="?", type=Path)
    p.add_argument("--src", dest="src_opt", type=Path)
    p.add_argument("--dst", dest="dst_opt", type=Path)
    p.add_argument("--threads", type=int, default=16)
    p.add_argument("--workers", type=int, default=None)
    args = p.parse_args()
    src = args.src_opt or args.src_pos
    dst = args.dst_opt or args.dst_pos
    threads = args.workers if args.workers is not None else args.threads
    if src is None or dst is None:
        p.error("Both src and dst paths are required")
    stage_dir(src, dst, threads=threads)
