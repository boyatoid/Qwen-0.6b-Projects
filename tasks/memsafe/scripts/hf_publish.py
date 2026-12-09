#!/usr/bin/env python3
"""Keep a record of every Kaggle job in a PRIVATE Hugging Face model repo.

Each downloaded job folder (kaggle_run.py output --dest <dir>) goes to jobs/<name>/ in the repo,
unchanged: per-run folders (model/ or adapter/, token_head.pt, metrics.json, score .npy files),
run logs, comparisons and summary.md, plus the job's kernel.log. The repo is created private if
it does not exist; an existing repo's visibility is never changed.

Before anything is uploaded, every text file (.log, .json, .md, .txt, .py, .ipynb, .csv) is
scanned for strings that look like credentials (Hugging Face, Kaggle, GitHub, AWS, OpenAI-style
keys, Authorization headers); any hit stops the upload and names the file.

  python3 tasks/memsafe/scripts/hf_publish.py --repo boyatoid/memsafe-runs --readme <card.md>
  python3 tasks/memsafe/scripts/hf_publish.py --repo boyatoid/memsafe-runs \
      --job encoder-mixed=<dl>/mixed-v1 [--job ...] [--dry-run]

The token comes from the usual huggingface_hub sources (HF_TOKEN, the cached login, or a proxy
that adds the Authorization header).
"""
import argparse
import os
import re
import sys

SECRET = re.compile(
    r"hf_[A-Za-z0-9]{30,}|KGAT_[A-Za-z0-9]{20,}|ghp_[A-Za-z0-9]{30,}|github_pat_[A-Za-z0-9_]{30,}"
    r"|gho_[A-Za-z0-9]{30,}|AKIA[0-9A-Z]{16}|sk-[A-Za-z0-9_-]{30,}|xox[abp]-[A-Za-z0-9-]{20,}"
    r"|(?i:authorization:\s*(bearer|basic)\s+\S{12,})|(?i:\"key\"\s*:\s*\"[0-9a-f]{32}\")")
TEXT = (".log", ".json", ".md", ".txt", ".py", ".ipynb", ".csv", ".yaml", ".yml", ".cfg")


def scan(root):
    hits = []
    for d, _, fs in os.walk(root):
        for f in fs:
            p = os.path.join(d, f)
            if f.endswith(TEXT) and os.path.getsize(p) < 200 * 2**20:
                with open(p, encoding="utf-8", errors="replace") as fh:
                    for i, line in enumerate(fh, 1):
                        if SECRET.search(line):
                            hits.append(f"{os.path.relpath(p, root)}:{i}")
    return hits


def size(root):
    return sum(os.path.getsize(os.path.join(d, f)) for d, _, fs in os.walk(root) for f in fs)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--repo", required=True)
    ap.add_argument("--job", action="append", default=[], metavar="NAME=DIR",
                    help="a downloaded job folder (holding outputs/ and/or kernel.log) -> jobs/NAME/")
    ap.add_argument("--readme", default=None, help="upload this file as the repo's README.md")
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args()

    jobs = []
    for j in a.job:
        name, _, d = j.partition("=")
        if not name or not os.path.isdir(d):
            sys.exit(f"--job {j}: need NAME=DIR with an existing DIR")
        hits = scan(d)
        if hits:
            sys.exit(f"{name}: possible credentials, nothing uploaded:\n  " + "\n  ".join(hits[:20]))
        jobs.append((name, d))
        print(f"{name}: {d}, {size(d) / 2**30:.2f} GiB, no credential-like strings")
    if a.readme and SECRET.search(open(a.readme, encoding="utf-8").read()):
        sys.exit("README looks like it contains a credential")
    if a.dry_run:
        return

    from huggingface_hub import HfApi
    api = HfApi()
    if not api.repo_exists(a.repo, repo_type="model"):
        api.create_repo(a.repo, repo_type="model", private=True)
        print(f"created PRIVATE repo {a.repo}")
    info = api.model_info(a.repo)
    print(f"{a.repo}: private={info.private}")
    if a.readme:
        api.upload_file(path_or_fileobj=a.readme, path_in_repo="README.md", repo_id=a.repo,
                        commit_message="README: what is here and where the results are")
    for name, d in jobs:
        api.upload_folder(folder_path=d, path_in_repo=f"jobs/{name}", repo_id=a.repo,
                          commit_message=f"job {name}", ignore_patterns=["*.part*.npy", "__pycache__/*"])
        print(f"uploaded {name} -> {a.repo}/jobs/{name}")


if __name__ == "__main__":
    main()
