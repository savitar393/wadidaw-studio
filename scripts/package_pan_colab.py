"""Package the matching source and prompt manifests for notebooks/4_train_panning.ipynb."""
import argparse
import os
import tempfile
import zipfile
from pathlib import Path

from wadidaw.data.musdb import ROOT


def package_colab(output):
    output = Path(output)
    output.parent.mkdir(parents=True, exist_ok=True)
    files = [ROOT / "requirements.txt", ROOT / "data/splits/musdb18hq_v1.json",
             ROOT / "data/prompts/test_curated_pan.jsonl"]
    files.extend((ROOT / "wadidaw").glob("*.py"))
    for folder in ("data", "models", "training"):
        files.extend((ROOT / "wadidaw" / folder).glob("*.py"))
    for name in ("build_stereo_cache", "train_pan_model", "train_production_ast"):
        files.append(ROOT / "scripts" / (name + ".py"))
    for source in (ROOT / "data/prompts", ROOT / "data/prompts/v2"):
        for split in ("train", "validation", "test_synthetic"):
            files.append(source / (split + "_samples.json"))
    with tempfile.NamedTemporaryFile(dir=output.parent, delete=False) as tmp:
        temporary = Path(tmp.name)
    try:
        with zipfile.ZipFile(temporary, "w", zipfile.ZIP_DEFLATED) as archive:
            for item in sorted(files):
                archive.write(item, item.relative_to(ROOT))
        with zipfile.ZipFile(temporary) as archive:
            if archive.testzip():
                raise OSError("Source bundle CRC validation failed")
        os.replace(temporary, output)
    finally:
        temporary.unlink(missing_ok=True)
    return output


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=ROOT / "data/cache/stage3a_source.zip")
    print(package_colab(parser.parse_args().out))
