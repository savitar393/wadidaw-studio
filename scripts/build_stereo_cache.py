"""Build the Stage 3 stereo cache. Run with python -m scripts.build_stereo_cache."""
import argparse
import os
import tempfile
import zipfile
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.signal import resample_poly

from scripts.train_production_ast import ensure_prompts_full_manifests, load_manifest_records
from wadidaw.data.musdb import MUSDB_ROOT, ROOT, load_excerpt_stems_44k, load_split_manifest
from wadidaw.data.prompts import STEM_NAMES

CACHE = ROOT / "data/cache/waveform16k_stereo"


@dataclass(frozen=True)
class Excerpt:
    split: str
    song_dir: Path
    name: str
    start: float


def excerpt_jobs():
    manifest = load_split_manifest()["splits"]
    paths = ensure_prompts_full_manifests()
    jobs = {}
    for split, members in manifest.items():
        songs = {m["song"]: m for m in members}
        key = "test_synthetic" if split == "test" else split
        for row in load_manifest_records(paths[key]):
            path = Path(row["audio_path"])
            if row["split"] != split or path.parent.name != split or row["duration_sec"] != 8:
                raise ValueError(f"Inconsistent split or duration for {path}")
            song = songs[row["song"]]
            start = round(row["excerpt_start_sec"] * 44100)
            last = song["frames"] - 352800
            # The source manifest rounds to four decimals (up to 2 frames at EOF).
            if start < 0 or start > last + 2:
                raise ValueError(f"Excerpt beyond track: {path}")
            job = Excerpt(split, MUSDB_ROOT / song["relative_dir"], path.stem, min(start, last) / 44100)
            if jobs.setdefault((split, path.stem), job) != job:
                raise ValueError(f"Conflicting metadata for {path}")
    return list(jobs.values())


def build_stereo_cache(out_dir=CACHE, *, workers=4, max_songs=None, zip_out=None):
    jobs = excerpt_jobs()
    if max_songs is not None:
        if max_songs < 1:
            raise ValueError("max_songs must be positive")
        selected = set(list(dict.fromkeys(j.song_dir for j in jobs))[:max_songs])
        jobs = [j for j in jobs if j.song_dir in selected]
    out_dir = Path(out_dir)
    for split in {j.split for j in jobs}:
        (out_dir / split).mkdir(parents=True, exist_ok=True)

    def extract(job):
        path = out_dir / job.split / (job.name + ".npy")
        stems = load_excerpt_stems_44k(job.song_dir, job.start, 8)
        block = np.empty((4, 2, 128000), dtype=np.float16)
        for i, stem in enumerate(STEM_NAMES):
            audio = stems[stem]
            if audio.shape != (352800, 2):
                raise ValueError(f"Incomplete stereo excerpt {job.name}/{stem}: {audio.shape}")
            block[i] = resample_poly(audio, 160, 441, axis=0).T
        if not np.isfinite(block).all():
            raise ValueError(f"Nonfinite samples in {job.name}")
        with tempfile.NamedTemporaryFile(dir=path.parent, delete=False) as tmp:
            np.save(tmp, block, allow_pickle=False)
        os.replace(tmp.name, path)
        return path

    with ThreadPoolExecutor(max_workers=workers) as pool:
        paths = list(pool.map(extract, jobs))
    if zip_out is not None:
        archive = Path(zip_out)
        archive.parent.mkdir(parents=True, exist_ok=True)
        with tempfile.NamedTemporaryFile(dir=archive.parent, delete=False) as tmp:
            tmp_path = Path(tmp.name)
        try:
            with zipfile.ZipFile(tmp_path, "w", zipfile.ZIP_DEFLATED, compresslevel=1) as z:
                for path in paths:
                    z.write(path, Path(CACHE.name) / path.relative_to(out_dir))
            with zipfile.ZipFile(tmp_path) as z:
                if z.testzip() or len(z.namelist()) != len(paths):
                    raise OSError("Stereo archive failed CRC or entry-count validation")
            os.replace(tmp_path, archive)
        finally:
            tmp_path.unlink(missing_ok=True)
    return paths


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out-dir", type=Path, default=CACHE)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--max-songs", type=int)
    parser.add_argument("--zip-out", type=Path)
    args = parser.parse_args()
    paths = build_stereo_cache(**vars(args))
    print(f"{len(paths)} excerpts in {args.out_dir}; archive: {args.zip_out}", flush=True)
