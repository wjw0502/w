"""Download and extract the official public Fish4Knowledge recognition data."""
import argparse
import shutil
import subprocess
from pathlib import Path

DATA_URL = (
    "https://homepages.inf.ed.ac.uk/rbf/Fish4Knowledge/"
    "GROUNDTRUTH/RECOG/Archive/fishRecognition_GT.tar"
)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", default="data/Fish4Knowledge")
    args = parser.parse_args()
    output = Path(args.output)
    output.mkdir(parents=True, exist_ok=True)
    archive = output / "fishRecognition_GT.tar"
    print("Downloading official Fish4Knowledge recognition data (about 511 MB)")
    if shutil.which("aria2c"):
        subprocess.run([
            "aria2c", "-x", "16", "-s", "16", "-k", "1M", "-c",
            "-d", str(output), "-o", archive.name, DATA_URL,
        ], check=True)
    else:
        raise RuntimeError("Install aria2c first; it provides safe resume support for this 511 MB download.")
    extracted = output / "extracted"
    extracted.mkdir(exist_ok=True)
    subprocess.run(["tar", "-xf", str(archive), "-C", str(extracted)], check=True)
    # The official bundle may contain one fish_XX.tar file per class. Extract
    # only the image archives, not the paired mask archives, into class folders.
    for class_tar in sorted(extracted.rglob("fish_*.tar")):
        class_dir = class_tar.with_suffix("")
        class_dir.mkdir(exist_ok=True)
        subprocess.run(["tar", "-xf", str(class_tar), "-C", str(class_dir)], check=True)
    print("Extracted to", extracted)


if __name__ == "__main__":
    main()
