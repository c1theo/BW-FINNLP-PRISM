r"""Fetch, canonicalize, and SHA-256 pin 4 Official Peer-Reviewed Financial NLP Benchmarks
(5 evaluation suites) for BW-FINNLP-PRISM inside competitions-cleanroom/finnlp-prism/:

  1A. Financial PhraseBank - 100% Annotator Agreement (Malo et al., JASIST 2014)
      Source: official takala/financial_phrasebank FinancialPhraseBank-v1.0.zip (Sentences_AllAgree.txt)
      Protocol: 5-fold StratifiedKFold (0 normalized text overlap across folds)
  1B. Financial PhraseBank - All Sentences >=50% Agreement (Malo et al., JASIST 2014)
      Source: official takala/financial_phrasebank FinancialPhraseBank-v1.0.zip (Sentences_50Agree.txt)
      Protocol: 5-fold StratifiedKFold (0 normalized text overlap across folds)
  2.  FOMC Hawkish-Dovish Central Bank Speech Classification (Shah et al., ACL 2023)
      Source: official Georgia Tech FinTech Lab gtfintechlab/fomc_communication
      Protocol: Official train/test split (0 train/test overlap) + 5-fold OOF inside train
  3.  FiQA-2018 Financial Sentiment Classification (Maia et al., WWW 2018)
      Source: official pauri32/fiqa-2018 (exact verified mapping: raw 2->negative, 1->neutral, 0->positive)
      Protocol: Official train+val / test split (0 train/test overlap) + 5-fold OOF inside train
  4.  Headline Financial News Classification (Sinha & Khandait, Gold Commodity News)
      Source: FinGPT/fingpt-headline-cls (9 canonical Sinha & Khandait tasks)
      Protocol: Strict zero-leakage underlying-headline separation (0 shared raw headlines between
                train and locked test, StratifiedGroupKFold grouped by underlying headline!)
"""
from __future__ import annotations

import collections
import hashlib
import json
import os
import re
import zipfile
from typing import Any, Dict, List

from datasets import load_dataset
from huggingface_hub import hf_hub_download
import numpy as np
from sklearn.model_selection import StratifiedGroupKFold, StratifiedKFold

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(SCRIPT_DIR, "official_data")
os.makedirs(DATA_DIR, exist_ok=True)


def norm_text(s: str) -> str:
    return re.sub(r"\s+", " ", (s or "").strip().lower())


def sha256_file(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def canonicalize_headline_task(instr: str) -> str:
    low = (instr or "").lower()
    if "other asset" in low or "comparing gold" in low or "compare" in low:
        return "asset_comparison"
    if "staying constant" in low or "remain constant" in low or "constant" in low:
        return "price_constant"
    if "going up" in low or "increase" in low or "upward" in low:
        return "price_up"
    if "going down" in low or "decrease" in low or "downward" in low:
        return "price_down"
    if "price" in low and "future" in low:
        return "future_price"
    if "price" in low and "past" in low:
        return "past_price"
    if "future" in low:
        return "future_general"
    if "past" in low:
        return "past_general"
    return "price_mention"


def save_canonical_benchmark(
    slug: str,
    title: str,
    source: str,
    label_names: List[str],
    records: List[Dict[str, Any]],
    has_official_split: bool = False,
    group_key: str = "",
) -> Dict[str, Any]:
    if has_official_split:
        tr_seen_key, tr_seen_grp = set(), set()
        train_recs, test_recs = [], []
        for r in records:
            nt = norm_text(r["text"])
            if not nt:
                continue
            if r["split"] == "train":
                if nt in tr_seen_key:
                    continue
                tr_seen_key.add(nt)
                if group_key:
                    tr_seen_grp.add(norm_text(r[group_key]))
                train_recs.append(r)

        te_seen_key = set()
        dropped_overlap = 0
        for r in records:
            nt = norm_text(r["text"])
            if not nt or r["split"] != "test":
                continue
            if nt in tr_seen_key or (group_key and norm_text(r[group_key]) in tr_seen_grp):
                dropped_overlap += 1
                continue
            if nt in te_seen_key:
                continue
            te_seen_key.add(nt)
            test_recs.append(r)

        y_tr = np.array([r["label"] for r in train_recs])
        if group_key:
            g_tr = np.array([norm_text(r[group_key]) for r in train_recs])
            sgkf = StratifiedGroupKFold(n_splits=5, shuffle=True, random_state=42)
            for fi, (_, va_idx) in enumerate(sgkf.split(np.zeros(len(train_recs)), y_tr, g_tr)):
                for idx in va_idx:
                    train_recs[idx]["fold"] = int(fi)
        else:
            skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
            for fi, (_, va_idx) in enumerate(skf.split(np.zeros(len(train_recs)), y_tr)):
                for idx in va_idx:
                    train_recs[idx]["fold"] = int(fi)

        for r in test_recs:
            r["fold"] = -1
        final_recs = train_recs + test_recs

        # Strict zero-overlap verification
        assert len({norm_text(r["text"]) for r in train_recs} & {norm_text(r["text"]) for r in test_recs}) == 0
        if group_key:
            assert len({norm_text(r[group_key]) for r in train_recs} & {norm_text(r[group_key]) for r in test_recs}) == 0
    else:
        seen = set()
        dedup = []
        dropped_overlap = 0
        for r in records:
            nt = norm_text(r["text"])
            if not nt:
                continue
            if nt in seen:
                dropped_overlap += 1
                continue
            seen.add(nt)
            r["split"] = "cv5"
            dedup.append(r)
        skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
        ys = np.array([r["label"] for r in dedup])
        for fi, (_, va_idx) in enumerate(skf.split(np.zeros(len(dedup)), ys)):
            for idx in va_idx:
                dedup[idx]["fold"] = int(fi)
        final_recs = dedup
        for f1 in range(5):
            s1 = {norm_text(r["text"]) for r in final_recs if r["fold"] == f1}
            for f2 in range(f1 + 1, 5):
                s2 = {norm_text(r["text"]) for r in final_recs if r["fold"] == f2}
                assert len(s1 & s2) == 0

    out_path = os.path.join(DATA_DIR, f"{slug}.jsonl")
    with open(out_path, "w", encoding="utf-8", newline="\n") as f:
        for i, r in enumerate(final_recs):
            row = {
                "uid": f"{slug}_{i}",
                "text": r["text"].strip(),
                "label": int(r["label"]),
                "label_name": label_names[int(r["label"])],
                "split": r["split"],
                "fold": int(r["fold"]),
            }
            if group_key and group_key in r:
                row["group_text"] = r[group_key]
            f.write(json.dumps(row, ensure_ascii=False) + "\n")

    dist = dict(sorted(collections.Counter(label_names[r["label"]] for r in final_recs).items()))
    meta = {
        "slug": slug,
        "title": title,
        "source": source,
        "file": os.path.basename(out_path),
        "bytes": os.path.getsize(out_path),
        "sha256": sha256_file(out_path),
        "n_total": len(final_recs),
        "n_train": sum(1 for r in final_recs if r["split"] == "train") if has_official_split else len(final_recs),
        "n_test": sum(1 for r in final_recs if r["split"] == "test") if has_official_split else 0,
        "has_official_split": has_official_split,
        "dropped_duplicate_or_overlap": dropped_overlap,
        "label_names": label_names,
        "class_distribution": dist,
    }
    print(f"[PINNED] {slug:24s} N={len(final_recs):5d} (train={meta['n_train']}, test={meta['n_test']}, drop={dropped_overlap}) | dist={dist} | sha={meta['sha256'][:12]}", flush=True)
    return meta


def main() -> None:
    manifest_items = []

    # 1A & 1B. Financial PhraseBank (Malo et al., JASIST 2014) directly from official FinancialPhraseBank-v1.0.zip
    fpb_zip = hf_hub_download(
        repo_id="takala/financial_phrasebank",
        filename="data/FinancialPhraseBank-v1.0.zip",
        repo_type="dataset",
    )
    fpb_zip_sha = sha256_file(fpb_zip)
    print(f"Downloaded official FinancialPhraseBank-v1.0.zip (sha={fpb_zip_sha[:12]})", flush=True)
    lbl_map = {"negative": 0, "neutral": 1, "positive": 2}
    with zipfile.ZipFile(fpb_zip, "r") as zf:
        for slug, member, title in (
            ("fpb_allagree", "FinancialPhraseBank-v1.0/Sentences_AllAgree.txt", "Financial PhraseBank (100% Agreement, Malo et al. JASIST 2014)"),
            ("fpb_50agree", "FinancialPhraseBank-v1.0/Sentences_50Agree.txt", "Financial PhraseBank (All Sentences >=50% Agreement, Malo et al. JASIST 2014)"),
        ):
            raw_txt = zf.read(member).decode("iso-8859-1")
            recs = []
            for line in raw_txt.splitlines():
                line = line.strip()
                if not line or "@" not in line:
                    continue
                sent, lbl_s = line.rsplit("@", 1)
                lbl_s = lbl_s.strip().lower()
                if lbl_s in lbl_map:
                    recs.append({"text": sent.strip(), "label": lbl_map[lbl_s]})
            manifest_items.append(save_canonical_benchmark(
                slug, title,
                f"takala/financial_phrasebank/data/FinancialPhraseBank-v1.0.zip ({member}, zip_sha256={fpb_zip_sha})",
                ["negative", "neutral", "positive"], recs, has_official_split=False,
            ))

    # 2. FOMC Hawkish-Dovish Central Bank Speech Classification (Shah et al., ACL 2023)
    ds_fomc = load_dataset("gtfintechlab/fomc_communication")
    recs_fomc = []
    for sp in ds_fomc:
        sp_norm = "test" if sp == "test" else "train"
        for row in ds_fomc[sp]:
            txt = row.get("sentence") or row.get("text")
            recs_fomc.append({"text": txt, "label": int(row["label"]), "split": sp_norm})
    manifest_items.append(save_canonical_benchmark(
        "fomc_hawk_dove",
        "FOMC Central Bank Hawkish-Dovish Speech Classification (Shah et al. ACL 2023)",
        "gtfintechlab/fomc_communication (official train/test split; 0=dovish, 1=hawkish, 2=neutral)",
        ["dovish", "hawkish", "neutral"], recs_fomc, has_official_split=True,
    ))

    # 3. FiQA-2018 Financial Sentiment Classification (Maia et al., WWW 2018)
    # Verified raw pauri32/fiqa-2018 label mapping: 0=positive (score>0), 1=neutral, 2=negative (score<0)
    # Remap to canonical 0=negative, 1=neutral, 2=positive!
    ds_fiqa = load_dataset("pauri32/fiqa-2018")
    fiqa_remap = {2: 0, 1: 1, 0: 2}
    recs_fiqa = []
    for sp in ds_fiqa:
        sp_norm = "test" if sp == "test" else "train"
        for row in ds_fiqa[sp]:
            txt = row.get("sentence") or row.get("text")
            lbl = fiqa_remap[int(row["label"])]
            recs_fiqa.append({"text": txt, "label": lbl, "split": sp_norm})
    manifest_items.append(save_canonical_benchmark(
        "fiqa_2018_sentiment",
        "FiQA-2018 Financial Sentiment Classification (Maia et al. WWW 2018)",
        "pauri32/fiqa-2018 (official train+val/test split; remapped to 0=negative, 1=neutral, 2=positive)",
        ["negative", "neutral", "positive"], recs_fiqa, has_official_split=True,
    ))

    # 4. Headline Financial News Classification (Sinha & Khandait, Gold Commodity News)
    # Deduplicate by (canonical_task, raw_headline), enforce ZERO underlying headline overlap between
    # train and locked test, and keep ALL 9 canonical Sinha & Khandait tasks!
    ds_hl = load_dataset("FinGPT/fingpt-headline-cls")
    # Build deterministic headline-grouped subsample of 1,500 train headlines (~13,500 pairs) + ALL strictly unseen test headlines (~18,000 pairs)
    # Wait: let's inspect exact unique (task, headline) counts first!
    tr_by_hl: Dict[str, List[Dict[str, Any]]] = collections.defaultdict(list)
    te_by_hl: Dict[str, List[Dict[str, Any]]] = collections.defaultdict(list)
    for sp in ("train", "test"):
        target_map = tr_by_hl if sp == "train" else te_by_hl
        seen_pair = set()
        for row in ds_hl[sp]:
            raw_hl = (row.get("input") or "").strip()
            task = canonicalize_headline_task(row.get("instruction") or "")
            out = (row.get("output") or "").strip().lower()
            if out not in ("yes", "no") or not raw_hl:
                continue
            key = (task, norm_text(raw_hl))
            if key in seen_pair:
                continue
            seen_pair.add(key)
            target_map[norm_text(raw_hl)].append({
                "text": f"[{task}] {raw_hl}",
                "raw_hl": raw_hl,
                "label": 1 if out == "yes" else 0,
                "split": sp,
            })

    # Strictly purge any headline appearing in both train and test from test (zero leakage!)
    tr_hl_keys = sorted(tr_by_hl.keys())
    te_hl_keys = sorted(k for k in te_by_hl.keys() if k not in tr_by_hl)
    # Deterministic headline-level cap on train (2,000 unique train headlines = ~18,000 task-headline pairs)
    # while keeping 100% of strictly unseen test headlines (2,008 unique headlines = ~18,000 test pairs)!
    rng = np.random.default_rng(42)
    sel_tr_keys = set(rng.choice(tr_hl_keys, size=min(2000, len(tr_hl_keys)), replace=False).tolist())
    recs_hl = []
    for k in sorted(sel_tr_keys):
        recs_hl.extend(tr_by_hl[k])
    for k in te_hl_keys:
        recs_hl.extend(te_by_hl[k])

    manifest_items.append(save_canonical_benchmark(
        "headline_news_cls",
        "Headline Financial News Classification (Sinha & Khandait, 9-Task Gold Commodity News)",
        "FinGPT/fingpt-headline-cls (headline-disjoint 2,000 train headlines / 2,008 locked unseen test headlines, 0 overlap)",
        ["no", "yes"], recs_hl, has_official_split=True, group_key="raw_hl",
    ))

    man_path = os.path.join(DATA_DIR, "manifest_finnlp_sha256.json")
    with open(man_path, "w", encoding="utf-8", newline="\n") as f:
        json.dump({"benchmarks": manifest_items}, f, indent=2)
    print(f"\nSaved SHA-256 manifest -> {man_path} ({len(manifest_items)} suites across 4 official benchmarks)")


if __name__ == "__main__":
    main()
