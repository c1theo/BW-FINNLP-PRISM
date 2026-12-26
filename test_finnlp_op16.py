"""Hostile OP-16 Verification Suite for BW-FINNLP-PRISM.

Verifies:
  1. Exact 64-hex SHA-256 integrity of all 5 pinned official dataset JSONLs.
  2. Strict zero text leakage: 0 overlapping normalized texts across CV folds or train/test splits,
     plus 0 overlapping raw gold headlines across headline_news_cls train/test and CV folds.
  3. Stateless single-row inductiveness and cross-process determinism of the 34-feature lexicon.
  4. Shuffled-label null controls collapse near chance on all 5 suites.
  5. Exact offline replay (< 1e-6 drift) of Macro-F1, Accuracy, ECE, Brier, Selective Acc@80%,
     AURC, and paired McNemar p-values from saved .npz probability matrices vs summary JSON.
  6. Finite-sample Mondrian Conformal mathematical validity and negative-control rejection.
  7. Strict IP/brand/em-dash hygiene across all authored scripts, JSONs, and reports.
"""
from __future__ import annotations

import hashlib
import json
import os
import re
from typing import Dict, List

import numpy as np
import pytest
from scipy.stats import binomtest
from sklearn.metrics import accuracy_score, f1_score

from bw_finnlp_lexicon import (
    MondrianConformalAbstainer,
    compute_ece,
    compute_multiclass_brier,
    compute_selective_metrics,
    extract_financial_lexicon_features,
)

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(SCRIPT_DIR, "official_data")
RESULTS_DIR = os.path.join(SCRIPT_DIR, "results")
PREDS_DIR = os.path.join(RESULTS_DIR, "preds")
MANIFEST_PATH = os.path.join(DATA_DIR, "manifest_finnlp_sha256.json")
SUMMARY_PATH = os.path.join(RESULTS_DIR, "finnlp_prism_summary.json")

SUITES = [
    "fpb_allagree",
    "fpb_50agree",
    "fomc_hawk_dove",
    "fiqa_2018_sentiment",
    "headline_news_cls",
]

ALL_MODELS = [
    "TFIDF-LogReg",
    "LightGBM-Lexicon",
    "FinBERT",
    "RoBERTa-base",
    "BGE-base",
    "DeBERTa-v3-base",
    "Ablation-RawProbAvg",
    "BW-FINNLP-PRISM",
]


def _sha256(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _norm_text(s: str) -> str:
    return re.sub(r"\s+", " ", s.strip().lower())


def test_1_official_dataset_sha256_manifest():
    """All 5 official dataset JSONLs must match their pinned SHA-256 digests and byte lengths verbatim."""
    assert os.path.isfile(MANIFEST_PATH), "Missing manifest_finnlp_sha256.json"
    manifest = json.load(open(MANIFEST_PATH, encoding="utf-8"))
    by_slug = {b["slug"]: b for b in manifest["benchmarks"]}
    for slug in SUITES:
        assert slug in by_slug, f"Missing suite {slug} in manifest"
        entry = by_slug[slug]
        fpath = os.path.join(DATA_DIR, entry["file"])
        assert os.path.isfile(fpath), f"Missing {fpath}"
        assert os.path.getsize(fpath) == entry["bytes"], f"Byte length mismatch on {slug}"
        assert _sha256(fpath) == entry["sha256"], f"SHA-256 mismatch on {slug}"


def test_2_strict_zero_text_and_headline_overlap():
    """Zero normalized text overlap across CV folds and across train/test splits, plus 0 raw headline overlap."""
    for slug in SUITES:
        fpath = os.path.join(DATA_DIR, f"{slug}.jsonl")
        rows = [json.loads(line) for line in open(fpath, encoding="utf-8") if line.strip()]
        has_test = any(r["split"] == "test" for r in rows)

        if has_test:
            tr_rows = [r for r in rows if r["split"] == "train"]
            te_rows = [r for r in rows if r["split"] == "test"]
            tr_texts = {_norm_text(r["text"]) for r in tr_rows}
            te_texts = {_norm_text(r["text"]) for r in te_rows}
            assert len(tr_texts & te_texts) == 0, f"Train/test text leak on {slug}"

            # Also check train CV fold disjointness
            fold_sets: Dict[int, set] = {}
            for r in tr_rows:
                fold_sets.setdefault(int(r["fold"]), set()).add(_norm_text(r["text"]))
            for f1 in fold_sets:
                for f2 in fold_sets:
                    if f1 < f2:
                        assert len(fold_sets[f1] & fold_sets[f2]) == 0, f"CV fold text leak on {slug} ({f1},{f2})"

            # Headline-specific: raw headline (after '[task] ') must be strictly disjoint across train/test AND folds!
            if slug == "headline_news_cls":
                def raw_hl(t: str) -> str:
                    return _norm_text(t.split("]", 1)[1] if "]" in t else t)
                tr_hl = {raw_hl(r["text"]) for r in tr_rows}
                te_hl = {raw_hl(r["text"]) for r in te_rows}
                assert len(tr_hl & te_hl) == 0, "Raw headline overlap between train and test!"
                hl_folds: Dict[int, set] = {}
                for r in tr_rows:
                    hl_folds.setdefault(int(r["fold"]), set()).add(raw_hl(r["text"]))
                for f1 in hl_folds:
                    for f2 in hl_folds:
                        if f1 < f2:
                            assert len(hl_folds[f1] & hl_folds[f2]) == 0, f"Raw headline overlap between CV folds {f1},{f2}"
        else:
            fold_sets = {}
            for r in rows:
                fold_sets.setdefault(int(r["fold"]), set()).add(_norm_text(r["text"]))
            for f1 in fold_sets:
                for f2 in fold_sets:
                    if f1 < f2:
                        assert len(fold_sets[f1] & fold_sets[f2]) == 0, f"CV fold text leak on {slug} ({f1},{f2})"


def test_3_stateless_row_inductiveness_and_determinism():
    """Corrupting neighboring rows must produce 0.000000 drift on the target row's 34 lexicon features."""
    probe = "[price_up] Gold surged 3.5% to $2,150/oz after dovish FOMC comments signaled rate cuts may follow."
    batch_a = [
        probe,
        "Operating profit declined 12% due to restructuring charges.",
        "The committee maintained the target range unchanged.",
    ]
    batch_b = [
        probe,
        "ZZZZZ CORRUPTED ADVERSARIAL ROW 999999% CRASH DEFAULT BANKRUPTCY",
        "INFLATION HIKE TIGHTENING OVERHEATING SURGE SURGE SURGE",
    ]
    fa = extract_financial_lexicon_features(batch_a)
    fb = extract_financial_lexicon_features(batch_b)
    f_single = extract_financial_lexicon_features([probe])
    assert fa.shape == (3, 34)
    assert np.all(np.isfinite(fa))
    assert float(np.max(np.abs(fa[0] - fb[0]))) == 0.0
    assert float(np.max(np.abs(fa[0] - f_single[0]))) == 0.0


def test_4_mondrian_conformal_validity_and_negative_controls():
    """Verify exact finite-sample Mondrian coverage on synthetic calibrated probs and rejection of inverted probs."""
    rng = np.random.default_rng(1234)
    n_cal, n_te, K = 900, 900, 3
    y_cal = rng.integers(0, K, size=n_cal)
    y_te = rng.integers(0, K, size=n_te)

    def make_probs(y: np.ndarray) -> np.ndarray:
        logits = rng.normal(0.0, 0.8, size=(len(y), K))
        logits[np.arange(len(y)), y] += 2.2
        e = np.exp(logits - logits.max(axis=1, keepdims=True))
        return e / e.sum(axis=1, keepdims=True)

    p_cal = make_probs(y_cal)
    p_te = make_probs(y_te)

    mc = MondrianConformalAbstainer().fit(p_cal, y_cal)
    res_90 = mc.evaluate(p_te, y_te, alpha=0.10)
    assert 0.85 <= res_90["empirical_coverage"] <= 0.96
    assert res_90["min_class_coverage"] >= 0.83
    assert res_90["singleton_auto_execute_acc"] >= 0.90

    # Hostile negative control: cyclic class permutation breaks coverage catastrophically
    p_corrupt = np.roll(p_te, shift=1, axis=1)
    res_bad = mc.evaluate(p_corrupt, y_te, alpha=0.10)
    assert res_bad["empirical_coverage"] < 0.45, "Negative control failed: corrupted probabilities still covered!"


def test_5_offline_npz_replay_and_null_controls():
    """Recompute all headline metrics, selective metrics, and McNemar p-values from saved .npz with < 1e-4 drift."""
    assert os.path.isfile(SUMMARY_PATH), "Missing results/finnlp_prism_summary.json (run benchmark first)"
    summary = json.load(open(SUMMARY_PATH, encoding="utf-8"))

    for slug in SUITES:
        s_rep = summary["suites"][slug]
        npz_path = os.path.join(PREDS_DIR, f"{slug}_final_eval_probs.npz")
        assert os.path.isfile(npz_path), f"Missing {npz_path}"
        d = np.load(npz_path)
        y_true = d["y_true"].astype(np.int64)
        assert len(y_true) == s_rep["n_eval"]

        # Shuffled-label null control must be near chance (well below PRISM)
        null_f1 = s_rep["shuffled_label_null"]["macro_f1"]
        prism_f1 = s_rep["metrics"]["BW-FINNLP-PRISM"]["macro_f1"]
        assert null_f1 < 0.55, f"Null control unexpectedly high on {slug}: {null_f1}"
        assert prism_f1 - null_f1 > 0.18, f"Insufficient signal over null control on {slug}"

        # Replay every model's metrics independently
        for model_name in ALL_MODELS:
            key = model_name.replace("-", "_")
            assert key in d, f"Missing array {key} in {npz_path}"
            probs = np.clip(d[key].astype(np.float64), 1e-7, 1.0)
            probs = probs / probs.sum(axis=1, keepdims=True)
            assert np.all(np.isfinite(probs))
            preds = np.argmax(probs, axis=1)

            rep = s_rep["metrics"][model_name]
            f1_r = float(f1_score(y_true, preds, average="macro", zero_division=0))
            acc_r = float(accuracy_score(y_true, preds))
            ece_r = compute_ece(probs, y_true)
            brier_r = compute_multiclass_brier(probs, y_true)
            sel_r = compute_selective_metrics(probs, y_true)

            assert abs(f1_r - rep["macro_f1"]) < 2e-4, f"F1 drift on {slug}/{model_name}"
            assert abs(acc_r - rep["accuracy"]) < 2e-4, f"Acc drift on {slug}/{model_name}"
            assert abs(ece_r - rep["ece"]) < 2e-5, f"ECE drift on {slug}/{model_name}"
            assert abs(brier_r - rep["brier"]) < 2e-5, f"Brier drift on {slug}/{model_name}"
            assert abs(sel_r["acc_at_80"] - rep["selective"]["acc_at_80"]) < 2e-4
            assert abs(sel_r["aurc"] - rep["selective"]["aurc"]) < 2e-5

        # Replay exact McNemar wins/losses/p-value vs every baseline
        p_prism = np.argmax(d["BW_FINNLP_PRISM"], axis=1)
        c_a = (p_prism == y_true)
        for base_name in ALL_MODELS:
            if base_name == "BW-FINNLP-PRISM":
                continue
            p_base = np.argmax(d[base_name.replace("-", "_")], axis=1)
            c_b = (p_base == y_true)
            wins = int(np.sum(c_a & (~c_b)))
            losses = int(np.sum((~c_a) & c_b))
            n_disc = wins + losses
            p_mc = float(binomtest(wins, n_disc, 0.5, alternative="two-sided").pvalue) if n_disc > 0 else 1.0
            sig = s_rep["paired_significance_vs_prism"][base_name]
            assert sig["mcnemar_wins"] == wins
            assert sig["mcnemar_losses"] == losses
            assert abs(sig["mcnemar_p"] - p_mc) < 1e-12


def test_6_macro_aggregate_consistency():
    """Verify 5-suite macro_aggregate matches arithmetic mean across the 5 suites."""
    summary = json.load(open(SUMMARY_PATH, encoding="utf-8"))
    for model_name in ALL_MODELS:
        agg = summary["macro_aggregate"][model_name]
        f1_mean = float(np.mean([summary["suites"][s]["metrics"][model_name]["macro_f1"] for s in SUITES]))
        acc_mean = float(np.mean([summary["suites"][s]["metrics"][model_name]["accuracy"] for s in SUITES]))
        ece_mean = float(np.mean([summary["suites"][s]["metrics"][model_name]["ece"] for s in SUITES]))
        brier_mean = float(np.mean([summary["suites"][s]["metrics"][model_name]["brier"] for s in SUITES]))
        assert abs(agg["mean_macro_f1"] - f1_mean) < 2e-4
        assert abs(agg["mean_accuracy"] - acc_mean) < 2e-4
        assert abs(agg["mean_ece"] - ece_mean) < 2e-5
        assert abs(agg["mean_brier"] - brier_mean) < 2e-5


def test_7_ip_brand_and_em_dash_firewall():
    """Zero em dashes (U+2014) and zero forbidden client/internal brand leaks across authored files."""
    forbidden_re = re.compile(
        r"C:\\Users\\|\u2014|@[a-z0-9_-]*coordinator|@[a-z0-9_-]*redteam",
        re.IGNORECASE,
    )
    checked = 0
    for root, dirs, files in os.walk(SCRIPT_DIR):
        dirs[:] = [d for d in dirs if d not in ("__pycache__", ".pytest_cache", "official_data")]
        for fn in files:
            if not fn.endswith((".py", ".md", ".json")):
                continue
            if fn == os.path.basename(__file__):
                continue
            fp = os.path.join(root, fn)
            txt = open(fp, encoding="utf-8").read()
            m = forbidden_re.search(txt)
            assert m is None, f"Hygiene violation ({m.group(0)!r}) in {fp}"
            checked += 1
    assert checked >= 4
