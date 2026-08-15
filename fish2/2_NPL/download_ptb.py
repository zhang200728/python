"""
Penn Treebank (PTB) dataset downloader for language modeling.
Source: Tomas Mikolov's word2vec repo (GitHub)
"""
import os
import sys
import urllib.request

# Force UTF-8 output on Windows
if sys.platform == "win32":
    import io
    sys.stdout = io.TextIOWrapper(sys.stdout.buffer, encoding="utf-8")

DATA_DIR = os.path.dirname(os.path.abspath(__file__))

BASE_URL = "https://raw.githubusercontent.com/tomsercu/lstm/master/data/"
FILES = ["ptb.train.txt", "ptb.valid.txt", "ptb.test.txt"]

FALLBACK_BASE = "https://raw.githubusercontent.com/wojzaremba/lstm/master/data/"


def download_ptb():
    print(f"Target dir: {DATA_DIR}")

    for fname in FILES:
        dest = os.path.join(DATA_DIR, fname)
        if os.path.exists(dest):
            print(f"[OK] {fname} already exists, skipping")
            continue

        url = BASE_URL + fname
        print(f"Downloading {url} ...")
        try:
            urllib.request.urlretrieve(url, dest)
            print(f"[OK] {fname} downloaded")
        except Exception as e:
            print(f"[WARN] Primary source failed: {e}")
            print(f"       Trying fallback ...")
            fallback_url = FALLBACK_BASE + fname
            try:
                urllib.request.urlretrieve(fallback_url, dest)
                print(f"[OK] {fname} downloaded (fallback)")
            except Exception as e2:
                print(f"[FAIL] Fallback also failed: {e2}")
                print(f"       Please manually download to {DATA_DIR}")

    # Stats
    for fname in FILES:
        dest = os.path.join(DATA_DIR, fname)
        if os.path.exists(dest):
            with open(dest, "r", encoding="utf-8") as f:
                text = f.read()
                words = text.split()
                lines = text.count("\n")
                print(f"  {fname}: {len(words):,} words, {lines} lines")


if __name__ == "__main__":
    download_ptb()
