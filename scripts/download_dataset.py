"""Fetch the pinned public airline sentiment CSV; validate before publishing."""
import argparse
import hashlib
from pathlib import Path
from urllib.request import urlopen

URL = "https://huggingface.co/datasets/osanseviero/twitter-airline-sentiment/resolve/main/Tweets.csv"
SHA256 = "ea94b23f41892b290dec3330bb8cf9cb6b8bc669eaae5f3a84c40f7b0de8f15e"


def download(destination):
    destination = Path(destination)
    if destination.exists():
        if hashlib.sha256(destination.read_bytes()).hexdigest() != SHA256:
            raise ValueError(f"Existing {destination} differs from the pinned dataset; refusing to overwrite.")
        print(f"Verified existing dataset: {destination}")
        return destination
    with urlopen(URL, timeout=60) as response:
        content = response.read(10 * 1024 * 1024 + 1)
    actual = hashlib.sha256(content).hexdigest()
    if actual != SHA256:
        raise ValueError(f"Dataset checksum mismatch: {actual}")
    destination.parent.mkdir(parents=True, exist_ok=True)
    temp = destination.with_suffix(".tmp")
    temp.write_bytes(content)
    temp.replace(destination)
    print(f"Downloaded and verified {destination} ({len(content):,} bytes)")
    return destination


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", default="data/Tweets.csv")
    download(parser.parse_args().output)
