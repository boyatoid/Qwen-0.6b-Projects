# Qwen-0.6b-Spam-Or-Ham

Finetuning `Qwen/Qwen3-0.6B` to classify SMS messages as **spam** or **ham**, framed as
an AI-security exercise: the model is a security control, and both its training data and
its inputs are treated as attack surfaces.

**See [PLAN.md](PLAN.md) for the full project plan.**

## Status
- [x] Phase 1 — data forensics (`scripts/audit_data.py`)
- [x] Design decisions — data sufficiency & output format (PLAN.md §5–6)
- [x] Phase 2 — cleaning & splits (`prepare_data.py`, `verify_splits.py`)
- [ ] Phase 3 — TF-IDF / Naive Bayes baselines
- [ ] Phase 4 — Qwen3-0.6B LoRA finetune
- [ ] Phase 5 — poisoning, backdoor, evasion & injection experiments
- [ ] Phase 6 — evaluation & writeup

## Quick start
```bash
# place the lab dataset (not tracked in git by default)
cp /path/to/lab9data.csv data/raw/lab9data.csv

pip install pandas
python3 scripts/audit_data.py    data/raw/lab9data.csv
python3 scripts/prepare_data.py  data/raw/lab9data.csv
python3 scripts/verify_splits.py
```

Splits land in `data/processed/` as four variants — `clean/` (train on this),
`dirty/`, `leaky/`, `asis/` — see [reports/data_audit.md](reports/data_audit.md).
The `.jsonl` files are gitignored (same messages as the lab data); `MANIFEST.json`
carries their hashes so a regenerated dataset can be verified.

## Key finding from Phase 1
The provided `lab9data.csv` is a **corrupted** variant of the UCI SMS Spam Collection:
a bogus third label `ram` on 1,090 rows (5 unique messages × 218 copies each), 1,556
duplicate rows, 41 rows with missing fields, and 486 mojibake control characters.
Cleaning recovers 5,171 usable messages (4,518 ham / 653 spam). Details in PLAN.md §0.
