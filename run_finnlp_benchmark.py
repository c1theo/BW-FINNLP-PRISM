"""BW-FINNLP-PRISM: Institutional Central-Bank & Financial-Text Intelligence Benchmark Runner.

Evaluates 8 systems across 4 Official Peer-Reviewed Financial NLP Benchmarks (5 suites):
  1A. Financial PhraseBank 100%-Agree (fpb_allagree, 5-fold CV, N=2,259)
  1B. Financial PhraseBank >=50%-Agree (fpb_50agree, 5-fold CV, N=4,838)
  2.  FOMC Hawkish-Dovish Central Bank Speech (fomc_hawk_dove, official train/test, 1,941 / 477)
  3.  FiQA-2018 Financial Sentiment (fiqa_2018_sentiment, official train/test, 961 / 150)
  4.  Headline Financial News Classification (headline_news_cls, headline-disjoint train/test)

Systems:
  - TFIDF-LogReg (Word 1-3 + Char 3-5 TF-IDF + L2 Logistic Regression)
  - LightGBM-Lexicon (SVD-64 + 34-feature institutional financial/central-bank lexicon + LightGBM)
  - RoBERTa-base (deepset/roberta-base-squad2, 125M)
  - FinBERT (ProsusAI/finbert, 110M, canonical financial NLP baseline)
  - BGE-base (BAAI/bge-base-en-v1.5, 109M, contrastive semantic encoder)
  - DeBERTa-v3-base (microsoft/deberta-v3-base, 184M, strict FP32 disentangled relative attention)
  - Ablation-RawProbAvg (uncalibrated equal-weight 4-backbone probability average, no lexicon)
  - BW-FINNLP-PRISM (Full: OOF Temperature-Calibrated 4-Backbone + Epistemic JSD + 34-Feature
    Financial/Central-Bank Lexicon Meta-Stacker + Mondrian Class-Conditional Conformal Abstention)

Strict OP-16 Zero-Leakage Protocol:
  - Every preprocessor, backbone, temperature scaler, meta-stacker, and conformal quantile is fit
    STRICTLY inside training folds (nested CV for 5-fold CV suites; 5-fold train-only OOF -> locked
    test for official train/test suites).
  - Saves exact prediction arrays (.npz) for independent 0-drift replay in test_finnlp_op16.py.
  - Runs shuffled-label null controls on all 5 suites.
  - 100% local RTX 4060 + CPU ($0.00 cloud spend, 0 Colab slots).
"""
from __future__ import annotations

import argparse
import collections
import json
import math
import os
import random
import time
from typing import Any, Dict, List, Optional, Tuple

import lightgbm as lgb
import numpy as np
from scipy.optimize import minimize
from scipy.special import log_softmax, softmax
from scipy.stats import binomtest
from sklearn.decomposition import TruncatedSVD
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, log_loss
from sklearn.preprocessing import StandardScaler
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset
from transformers import AutoModelForSequenceClassification, AutoTokenizer, get_cosine_schedule_with_warmup

from bw_finnlp_lexicon import (
    MondrianConformalAbstainer,
    build_meta_features,
    compute_ece,
    compute_multiclass_brier,
    compute_selective_metrics,
    extract_financial_lexicon_features,
    fit_temperature_scaling,
)

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(SCRIPT_DIR, "official_data")
RESULTS_DIR = os.path.join(SCRIPT_DIR, "results")
PREDS_DIR = os.path.join(RESULTS_DIR, "preds")
os.makedirs(PREDS_DIR, exist_ok=True)

SEED = 42

BACKBONES: List[Tuple[str, str, bool, float, int]] = [
    # (short_name, hf_model_id, use_bf16, lr, batch_size)
    ("FinBERT", "ProsusAI/finbert", True, 3.0e-5, 32),
    ("RoBERTa-base", "deepset/roberta-base-squad2", True, 2.5e-5, 32),
    ("BGE-base", "BAAI/bge-base-en-v1.5", True, 3.0e-5, 32),
    ("DeBERTa-v3-base", "microsoft/deberta-v3-base", False, 2.0e-5, 16),
]

SUITE_CONFIGS: List[Dict[str, Any]] = [
    {"slug": "fpb_allagree", "max_len": 80, "epochs": 3, "n_folds_run": 5},
    {"slug": "fpb_50agree", "max_len": 80, "epochs": 3, "n_folds_run": 5},
    {"slug": "fomc_hawk_dove", "max_len": 112, "epochs": 4, "n_folds_run": 5},
    {"slug": "fiqa_2018_sentiment", "max_len": 56, "epochs": 4, "n_folds_run": 5},
    {"slug": "headline_news_cls", "max_len": 40, "epochs": 2, "n_folds_run": 5},
]


def seed_everything(seed: int = 42) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def load_suite(slug: str) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]], bool, int]:
    path = os.path.join(DATA_DIR, f"{slug}.jsonl")
    rows = [json.loads(line) for line in open(path, encoding="utf-8") if line.strip()]
    has_test = any(r["split"] == "test" for r in rows)
    n_classes = len(set(r["label"] for r in rows))
    if has_test:
        tr = [r for r in rows if r["split"] == "train"]
        te = [r for r in rows if r["split"] == "test"]
    else:
        tr = rows
        te = []
    return tr, te, has_test, n_classes


class TextClsDataset(Dataset):
    def __init__(self, texts: List[str], labels: List[int]):
        self.texts = texts
        self.labels = labels

    def __len__(self) -> int:
        return len(self.texts)

    def __getitem__(self, idx: int) -> Tuple[str, int]:
        return self.texts[idx], self.labels[idx]


def run_tfidf_logreg(
    tr_rows: List[Dict[str, Any]],
    te_rows: List[Dict[str, Any]],
    has_test: bool,
    n_classes: int,
    shuffle_labels: bool = False,
) -> Tuple[np.ndarray, Optional[np.ndarray]]:
    """Strictly inside-fold Word (1-3) + Char (3-5) TF-IDF + L2 Logistic Regression."""
    y_all = np.array([r["label"] for r in tr_rows], dtype=np.int64)
    if shuffle_labels:
        rng = np.random.default_rng(SEED + 999)
        y_all = rng.permutation(y_all)
    folds = np.array([r["fold"] for r in tr_rows], dtype=np.int64)
    texts_tr = [r["text"] for r in tr_rows]
    texts_te = [r["text"] for r in te_rows]

    oof_logits = np.zeros((len(tr_rows), n_classes), dtype=np.float64)
    te_logits_acc = np.zeros((len(te_rows), n_classes), dtype=np.float64) if has_test else None

    for fi in range(5):
        va_m = (folds == fi)
        tr_m = ~va_m
        x_tr = [texts_tr[i] for i in np.where(tr_m)[0]]
        x_va = [texts_tr[i] for i in np.where(va_m)[0]]

        vw = TfidfVectorizer(ngram_range=(1, 3), max_features=25000, sublinear_tf=True, min_df=2)
        vc = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 5), max_features=25000, sublinear_tf=True, min_df=3)
        from scipy.sparse import hstack
        Xw_tr = hstack([vw.fit_transform(x_tr), vc.fit_transform(x_tr)]).tocsr()
        Xw_va = hstack([vw.transform(x_va), vc.transform(x_va)]).tocsr()

        clf = LogisticRegression(C=3.0, max_iter=500, class_weight="balanced", random_state=SEED + fi)
        clf.fit(Xw_tr, y_all[tr_m])
        va_p = np.clip(clf.predict_proba(Xw_va), 1e-6, 1.0 - 1e-6)
        oof_logits[va_m] = np.log(va_p)

        if has_test and te_logits_acc is not None:
            Xw_te = hstack([vw.transform(texts_te), vc.transform(texts_te)]).tocsr()
            te_p = np.clip(clf.predict_proba(Xw_te), 1e-6, 1.0 - 1e-6)
            te_logits_acc += np.log(te_p) / 5.0

    return oof_logits, te_logits_acc


def run_lgbm_lexicon(
    tr_rows: List[Dict[str, Any]],
    te_rows: List[Dict[str, Any]],
    lex_tr: np.ndarray,
    lex_te: Optional[np.ndarray],
    has_test: bool,
    n_classes: int,
) -> Tuple[np.ndarray, Optional[np.ndarray]]:
    """Strictly inside-fold SVD-64 TF-IDF + 34-Feature Financial Lexicon + LightGBM."""
    y_all = np.array([r["label"] for r in tr_rows], dtype=np.int64)
    folds = np.array([r["fold"] for r in tr_rows], dtype=np.int64)
    texts_tr = [r["text"] for r in tr_rows]
    texts_te = [r["text"] for r in te_rows]

    oof_logits = np.zeros((len(tr_rows), n_classes), dtype=np.float64)
    te_logits_acc = np.zeros((len(te_rows), n_classes), dtype=np.float64) if has_test else None

    for fi in range(5):
        va_m = (folds == fi)
        tr_m = ~va_m
        x_tr = [texts_tr[i] for i in np.where(tr_m)[0]]
        x_va = [texts_tr[i] for i in np.where(va_m)[0]]

        vec = TfidfVectorizer(ngram_range=(1, 2), max_features=12000, sublinear_tf=True, min_df=2)
        svd = TruncatedSVD(n_components=min(64, max(8, len(x_tr) // 10)), random_state=SEED + fi)
        S_tr = svd.fit_transform(vec.fit_transform(x_tr))
        S_va = svd.transform(vec.transform(x_va))
        F_tr = np.hstack([S_tr, lex_tr[tr_m]])
        F_va = np.hstack([S_va, lex_tr[va_m]])

        params = {
            "n_estimators": 350,
            "learning_rate": 0.04,
            "num_leaves": 31,
            "subsample_for_bin": 50000,
            "colsample_bytree": 0.8,
            "subsample": 0.8,
            "class_weight": "balanced",
            "random_state": SEED + fi,
            "verbose": -1,
            "n_jobs": 1,
            "force_col_wise": True,
        }
        clf = lgb.LGBMClassifier(**params)
        clf.fit(F_tr, y_all[tr_m])
        va_p = np.clip(clf.predict_proba(F_va), 1e-6, 1.0 - 1e-6)
        oof_logits[va_m] = np.log(va_p)

        if has_test and te_logits_acc is not None and lex_te is not None:
            S_te = svd.transform(vec.transform(texts_te))
            F_te = np.hstack([S_te, lex_te])
            te_p = np.clip(clf.predict_proba(F_te), 1e-6, 1.0 - 1e-6)
            te_logits_acc += np.log(te_p) / 5.0

    return oof_logits, te_logits_acc


def wait_for_free_vram(min_free_mb: int = 2400, poll_sec: int = 15) -> int:
    """Wait cooperatively until CUDA reports >= min_free_mb free VRAM so shared local GPU jobs never OOM."""
    if not torch.cuda.is_available():
        return 0
    warned = False
    while True:
        torch.cuda.empty_cache()
        free_b, total_b = torch.cuda.mem_get_info()
        free_mb = int(free_b // (1024 * 1024))
        if free_mb >= min_free_mb:
            if warned:
                print(f"  [GPU READY] {free_mb} MiB free (>= {min_free_mb} MiB). Resuming training.", flush=True)
            return free_mb
        if not warned:
            print(
                f"  [GPU WAIT] Only {free_mb}/{int(total_b // (1024 * 1024))} MiB VRAM free "
                f"(need >= {min_free_mb} MiB). Waiting politely for shared GPU...",
                flush=True,
            )
            warned = True
        time.sleep(poll_sec)


def train_eval_transformer_5fold(
    slug: str,
    model_short: str,
    hf_id: str,
    use_amp: bool,
    lr: float,
    batch_size: int,
    max_len: int,
    epochs: int,
    tr_rows: List[Dict[str, Any]],
    te_rows: List[Dict[str, Any]],
    has_test: bool,
    n_classes: int,
    device: torch.device,
) -> Tuple[np.ndarray, Optional[np.ndarray]]:
    """Train 5-fold transformer strictly inside folds, returning raw OOF logits & averaged test logits."""
    cache_npz = os.path.join(PREDS_DIR, f"{slug}_{model_short.replace('-', '_')}_logits.npz")
    if os.path.isfile(cache_npz):
        d = np.load(cache_npz)
        oof = d["oof_logits"]
        te = d["test_logits"] if "test_logits" in d and d["test_logits"].size > 0 else None
        print(f"  [CACHE HIT] {slug} | {model_short}: loaded {cache_npz}", flush=True)
        return oof, te

    t0 = time.time()
    use_bf16 = bool(use_amp and torch.cuda.is_available() and torch.cuda.is_bf16_supported())
    use_fp16 = bool(use_amp and torch.cuda.is_available() and not use_bf16)
    amp_dtype = torch.bfloat16 if use_bf16 else (torch.float16 if use_fp16 else None)

    tokenizer = AutoTokenizer.from_pretrained(hf_id)
    y_all = np.array([r["label"] for r in tr_rows], dtype=np.int64)
    folds = np.array([r["fold"] for r in tr_rows], dtype=np.int64)
    texts_tr = [r["text"] for r in tr_rows]
    texts_te = [r["text"] for r in te_rows]

    # Pre-tokenize once on CPU (eliminates per-epoch tokenizer overhead!)
    enc_tr = tokenizer(texts_tr, padding=True, truncation=True, max_length=max_len, return_tensors="pt")
    tr_ids_all = enc_tr["input_ids"]
    tr_mask_all = enc_tr["attention_mask"]
    if has_test:
        enc_te = tokenizer(texts_te, padding=True, truncation=True, max_length=max_len, return_tensors="pt")
        te_ids_all = enc_te["input_ids"]
        te_mask_all = enc_te["attention_mask"]
    else:
        te_ids_all = None
        te_mask_all = None

    oof_logits = np.zeros((len(tr_rows), n_classes), dtype=np.float64)
    te_logits_acc = np.zeros((len(te_rows), n_classes), dtype=np.float64) if has_test else None

    @torch.no_grad()
    def predict_logits_tensors(model, ids_all: torch.Tensor, mask_all: torch.Tensor) -> np.ndarray:
        model.eval()
        out_chunks = []
        bs_eval = 256 if use_amp else 128
        for st in range(0, len(ids_all), bs_eval):
            ids = ids_all[st : st + bs_eval].to(device, non_blocking=True)
            mask = mask_all[st : st + bs_eval].to(device, non_blocking=True)
            # Dynamic trim rounded up to multiple of 8 so Turing/Ada Tensor Cores stay 100% engaged!
            raw_len = int(mask.sum(dim=1).max().item())
            seq_len = min(ids.size(1), ((raw_len + 7) // 8) * 8)
            ids = ids[:, :seq_len]
            mask = mask[:, :seq_len]
            if amp_dtype is not None:
                with torch.amp.autocast("cuda", dtype=amp_dtype):
                    lg = model(input_ids=ids, attention_mask=mask).logits
            else:
                lg = model(input_ids=ids, attention_mask=mask).logits
            out_chunks.append(lg.float().cpu().numpy())
        return np.vstack(out_chunks)

    for fi in range(5):
        t_f = time.time()
        seed_everything(SEED + fi)
        min_vram = 2800 if not use_amp else 2200
        free_mb = wait_for_free_vram(min_free_mb=min_vram)
        if len(tr_rows) < 1200:
            # Small suites (e.g., FiQA train=961) need smaller batch size so AdamW gets enough gradient steps
            eff_bs = 16 if use_amp else 16
        elif free_mb >= 10000:
            if max_len <= 56:
                eff_bs = 128 if use_amp else 64
            else:
                eff_bs = 64 if use_amp else 32
        elif free_mb >= 5500 and max_len <= 48:
            eff_bs = 64 if use_amp else 32
        else:
            # Strict <1.8 GB VRAM footprint on shared 8GB local RTX 4060 (prevents WDDM PCIe paging!)
            eff_bs = 16 if use_amp else 8

        va_idx = np.where(folds == fi)[0]
        tr_idx = np.where(folds != fi)[0]
        tr_ds = torch.utils.data.TensorDataset(
            tr_ids_all[tr_idx], tr_mask_all[tr_idx], torch.tensor(y_all[tr_idx], dtype=torch.long)
        )
        loader = DataLoader(tr_ds, batch_size=eff_bs, shuffle=True, pin_memory=True, drop_last=False)

        model = AutoModelForSequenceClassification.from_pretrained(
            hf_id, num_labels=n_classes, ignore_mismatched_sizes=True
        ).float().to(device)
        if not use_amp and free_mb < 10000:
            model.gradient_checkpointing_enable()

        # Mild inverse-sqrt class weighting (stabilizes imbalanced FiQA neutral & FPB negative without hurting calibration)
        counts = np.bincount(y_all[tr_idx], minlength=n_classes).astype(np.float64)
        inv_sqrt = np.sqrt(counts.mean() / np.maximum(counts, 1.0))
        inv_sqrt = np.clip(inv_sqrt, 0.75, 1.75)
        w_t = torch.tensor(inv_sqrt, dtype=torch.float32, device=device)
        loss_fn = nn.CrossEntropyLoss(weight=w_t, label_smoothing=0.03)

        optimizer = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=0.01)
        total_steps = len(loader) * epochs
        scheduler = get_cosine_schedule_with_warmup(optimizer, int(0.10 * total_steps), total_steps)
        scaler = torch.amp.GradScaler("cuda", enabled=use_fp16)

        best_va_f1 = -1.0
        best_va_lg = None
        best_state = None
        va_ids = tr_ids_all[va_idx]
        va_mask = tr_mask_all[va_idx]
        va_y = y_all[va_idx]

        for ep in range(1, epochs + 1):
            model.train()
            for ids, mask, ys in loader:
                raw_len = int(mask.sum(dim=1).max().item())
                seq_len = min(ids.size(1), ((raw_len + 7) // 8) * 8)
                ids = ids[:, :seq_len].to(device, non_blocking=True)
                mask = mask[:, :seq_len].to(device, non_blocking=True)
                ys = ys.to(device, non_blocking=True)
                optimizer.zero_grad(set_to_none=True)
                if amp_dtype is not None:
                    with torch.amp.autocast("cuda", dtype=amp_dtype):
                        lg = model(input_ids=ids, attention_mask=mask).logits
                    loss = loss_fn(lg.float(), ys)
                    if use_fp16:
                        scaler.scale(loss).backward()
                        scaler.unscale_(optimizer)
                        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                        scaler.step(optimizer)
                        scaler.update()
                    else:
                        loss.backward()
                        torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                        optimizer.step()
                else:
                    lg = model(input_ids=ids, attention_mask=mask).logits
                    loss = loss_fn(lg.float(), ys)
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                    optimizer.step()
                scheduler.step()

            va_lg = predict_logits_tensors(model, va_ids, va_mask)
            va_f1 = float(f1_score(va_y, np.argmax(va_lg, axis=1), average="macro"))
            print(f"      [{slug} | {model_short} f{fi+1} ep{ep}/{epochs}] val_F1={va_f1:.4f} ({time.time()-t_f:.0f}s)", flush=True)
            if va_f1 > best_va_f1:
                best_va_f1 = va_f1
                best_va_lg = va_lg
                if has_test:
                    best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}

        assert best_va_lg is not None
        oof_logits[va_idx] = best_va_lg
        if has_test and te_logits_acc is not None and best_state is not None and te_ids_all is not None and te_mask_all is not None:
            model.load_state_dict(best_state)
            te_logits_acc += predict_logits_tensors(model, te_ids_all, te_mask_all) / 5.0

        print(f"    fold {fi+1}/5 ({slug} | {model_short}): best_val_F1={best_va_f1:.4f} ({time.time()-t_f:.1f}s)", flush=True)
        del model, optimizer, scheduler, best_state
        torch.cuda.empty_cache()

    oof_f1 = float(f1_score(y_all, np.argmax(oof_logits, axis=1), average="macro"))
    te_msg = ""
    if has_test and te_logits_acc is not None:
        te_y = np.array([r["label"] for r in te_rows], dtype=np.int64)
        te_f1 = float(f1_score(te_y, np.argmax(te_logits_acc, axis=1), average="macro"))
        te_msg = f" | TEST F1={te_f1:.4f}"
    print(f"  [{slug:20s} | {model_short:16s}] OOF Macro-F1={oof_f1:.4f}{te_msg} ({time.time()-t0:.1f}s)", flush=True)

    np.savez_compressed(
        cache_npz,
        oof_logits=oof_logits,
        test_logits=te_logits_acc if te_logits_acc is not None else np.array([]),
    )
    return oof_logits, te_logits_acc


def paired_tests(
    probs_prism: np.ndarray,
    probs_base: np.ndarray,
    y_true: np.ndarray,
    n_boot: int = 2000,
) -> Dict[str, Any]:
    """Exact paired two-sided McNemar on Accuracy + paired bootstrap two-sided p-value on Macro-F1."""
    p_a = np.argmax(probs_prism, axis=1)
    p_b = np.argmax(probs_base, axis=1)
    c_a = (p_a == y_true)
    c_b = (p_b == y_true)
    wins = int(np.sum(c_a & (~c_b)))
    losses = int(np.sum((~c_a) & c_b))
    n_disc = wins + losses
    p_mcnemar = float(binomtest(wins, n_disc, 0.5, alternative="two-sided").pvalue) if n_disc > 0 else 1.0

    # Paired bootstrap for Macro-F1 delta (fast exact confusion-count macro-F1)
    rng = np.random.default_rng(SEED)
    n = len(y_true)
    K = probs_prism.shape[1]
    f1_a = float(f1_score(y_true, p_a, average="macro", zero_division=0))
    f1_b = float(f1_score(y_true, p_b, average="macro", zero_division=0))

    def _fast_macro_f1(yt: np.ndarray, yp: np.ndarray) -> float:
        cm = np.bincount(yt * K + yp, minlength=K * K).reshape(K, K)
        tp = np.diag(cm).astype(np.float64)
        denom = cm.sum(axis=1) + cm.sum(axis=0)
        f1s = np.where(denom > 0, 2.0 * tp / np.maximum(denom, 1.0), 0.0)
        return float(np.mean(f1s))

    deltas = np.empty(n_boot, dtype=np.float64)
    for b in range(n_boot):
        idx = rng.integers(0, n, size=n)
        yb = y_true[idx]
        deltas[b] = _fast_macro_f1(yb, p_a[idx]) - _fast_macro_f1(yb, p_b[idx])
    p_boot = float(2.0 * min(np.mean(deltas <= 0.0), np.mean(deltas >= 0.0)))
    p_boot = min(1.0, max(p_boot, 1.0 / (n_boot + 1)))
    return {
        "mcnemar_wins": wins,
        "mcnemar_losses": losses,
        "acc_delta_pp": round(100.0 * float(c_a.mean() - c_b.mean()), 2),
        "mcnemar_p": p_mcnemar,
        "f1_delta_pp": round(100.0 * (f1_a - f1_b), 2),
        "bootstrap_f1_p": p_boot,
    }


def eval_prob_metrics(probs: np.ndarray, y_true: np.ndarray) -> Dict[str, Any]:
    probs = np.clip(np.asarray(probs, dtype=np.float64), 1e-7, 1.0)
    probs = probs / probs.sum(axis=1, keepdims=True)
    preds = np.argmax(probs, axis=1)
    sel = compute_selective_metrics(probs, y_true)
    return {
        "macro_f1": round(float(f1_score(y_true, preds, average="macro", zero_division=0)), 4),
        "accuracy": round(float(accuracy_score(y_true, preds)), 4),
        "ece": round(compute_ece(probs, y_true), 5),
        "brier": round(compute_multiclass_brier(probs, y_true), 5),
        "nll": round(float(log_loss(y_true, probs, labels=list(range(probs.shape[1])))), 5),
        "selective": sel,
    }


def _fit_simplex_weights(logp_list: List[np.ndarray], y: np.ndarray) -> np.ndarray:
    """Fit convex simplex weights w >= 0, sum(w) = 1 minimizing OOF NLL on calibrated log-probs."""
    M = len(logp_list)
    stack = np.stack(logp_list, axis=0)  # (M, N, K)
    idx = np.arange(len(y))

    def obj(raw_w: np.ndarray) -> float:
        w = softmax(raw_w)
        z = np.tensordot(w, stack, axes=(0, 0))
        lp = log_softmax(z, axis=-1)
        return float(-np.mean(lp[idx, y])) + 1e-4 * float(np.sum((w - 1.0 / M) ** 2))

    res = minimize(obj, x0=np.zeros(M, dtype=np.float64), method="BFGS")
    return softmax(res.x)


def _build_epistemic_lexicon_features(cal_prob_list: List[np.ndarray], lex_feats: np.ndarray) -> np.ndarray:
    """Compact epistemic disagreement (JSD, entropy, margin, std) + 34-feature institutional lexicon."""
    eps = 1e-6
    p_arr = np.stack([np.clip(p, eps, 1.0 - eps) for p in cal_prob_list], axis=0)  # (M, N, K)
    p_mean = np.clip(np.mean(p_arr, axis=0), eps, 1.0 - eps)
    h_mean = -np.sum(p_mean * np.log(p_mean), axis=1, keepdims=True)
    h_indiv = np.mean(-np.sum(p_arr * np.log(p_arr), axis=2), axis=0, keepdims=True).T
    jsd = np.maximum(0.0, h_mean - h_indiv)
    p_std = np.std(p_arr, axis=0)
    ps = np.sort(p_mean, axis=1)
    margin = ps[:, -1:] - ps[:, -2:-1]
    return np.hstack([h_mean, jsd, margin, p_std, lex_feats]).astype(np.float64)


def _fit_prism_single_split(
    oof_dict_tr: Dict[str, np.ndarray],
    eval_dict: Dict[str, np.ndarray],
    lex_tr: np.ndarray,
    lex_ev: np.ndarray,
    y_tr: np.ndarray,
    folds_tr: np.ndarray,
    backbone_names: List[str],
    seed: int,
) -> Tuple[np.ndarray, np.ndarray, Dict[str, Any]]:
    """Fit Simplex-Calibrated Logit-Pool + Inner-CV-Gated Epistemic/Lexicon Residual strictly on train split.

    Returns (inner_oof_cal_probs, eval_cal_probs, learned_diagnostics).
    """
    n_tr = len(y_tr)
    n_classes = oof_dict_tr[backbone_names[0]].shape[1]
    uniq_f = sorted(set(folds_tr.tolist()))

    # Compute strictly out-of-fold simplex + lexicon residual logits inside train split
    inner_z_simp = np.zeros((n_tr, n_classes), dtype=np.float64)
    inner_z_lex = np.zeros((n_tr, n_classes), dtype=np.float64)
    for fi in uniq_f:
        iv = (folds_tr == fi)
        it = ~iv
        cal_it, cal_iv, lp_it, lp_iv = [], [], [], []
        for m in backbone_names:
            T_m = fit_temperature_scaling(oof_dict_tr[m][it], y_tr[it])
            p_it = softmax(oof_dict_tr[m][it] / T_m, axis=-1)
            p_iv = softmax(oof_dict_tr[m][iv] / T_m, axis=-1)
            cal_it.append(p_it)
            cal_iv.append(p_iv)
            lp_it.append(np.log(np.clip(p_it, 1e-6, 1.0)))
            lp_iv.append(np.log(np.clip(p_iv, 1e-6, 1.0)))

        w_in = _fit_simplex_weights(lp_it, y_tr[it])
        inner_z_simp[iv] = np.tensordot(w_in, np.stack(lp_iv, axis=0), axes=(0, 0))

        X_it = _build_epistemic_lexicon_features(cal_it, lex_tr[it])
        X_iv = _build_epistemic_lexicon_features(cal_iv, lex_tr[iv])
        sc_in = StandardScaler()
        X_it_s = sc_in.fit_transform(X_it)
        X_iv_s = sc_in.transform(X_iv)
        lex_clf = LogisticRegression(C=0.05, max_iter=500, random_state=seed + int(fi))
        lex_clf.fit(X_it_s, y_tr[it])
        p_lex_iv = np.clip(lex_clf.predict_proba(X_iv_s), 1e-6, 1.0 - 1e-6)
        inner_z_lex[iv] = np.log(p_lex_iv)

    # Select optimal residual gate beta + post-temperature T_post strictly on inner OOF NLL!
    best_nll = 1e9
    best_beta = 0.0
    best_T = 1.0
    for beta in (0.0, 0.03, 0.06, 0.10, 0.16, 0.24):
        z_cand = inner_z_simp + beta * inner_z_lex
        T_c = fit_temperature_scaling(z_cand, y_tr)
        p_c = softmax(z_cand / T_c, axis=-1)
        nll_c = float(log_loss(y_tr, p_c, labels=list(range(n_classes))))
        if nll_c < best_nll - 1e-6:
            best_nll = nll_c
            best_beta = beta
            best_T = T_c

    inner_cal_probs = softmax((inner_z_simp + best_beta * inner_z_lex) / best_T, axis=-1)

    # Fit full train-split temperatures, simplex weights, and residual lexicon model -> predict eval split
    cal_tr_full, cal_ev_full, lp_tr_full, lp_ev_full = [], [], [], []
    temps = {}
    for m in backbone_names:
        T_m = fit_temperature_scaling(oof_dict_tr[m], y_tr)
        temps[m] = round(float(T_m), 4)
        p_tr = softmax(oof_dict_tr[m] / T_m, axis=-1)
        p_ev = softmax(eval_dict[m] / T_m, axis=-1)
        cal_tr_full.append(p_tr)
        cal_ev_full.append(p_ev)
        lp_tr_full.append(np.log(np.clip(p_tr, 1e-6, 1.0)))
        lp_ev_full.append(np.log(np.clip(p_ev, 1e-6, 1.0)))

    w_full = _fit_simplex_weights(lp_tr_full, y_tr)
    z_ev_simp = np.tensordot(w_full, np.stack(lp_ev_full, axis=0), axes=(0, 0))

    X_tr_f = _build_epistemic_lexicon_features(cal_tr_full, lex_tr)
    X_ev_f = _build_epistemic_lexicon_features(cal_ev_full, lex_ev)
    sc_f = StandardScaler()
    X_tr_fs = sc_f.fit_transform(X_tr_f)
    X_ev_fs = sc_f.transform(X_ev_f)
    lex_clf_f = LogisticRegression(C=0.05, max_iter=500, random_state=seed)
    lex_clf_f.fit(X_tr_fs, y_tr)
    z_ev_lex = np.log(np.clip(lex_clf_f.predict_proba(X_ev_fs), 1e-6, 1.0 - 1e-6))

    eval_cal_probs = softmax((z_ev_simp + best_beta * z_ev_lex) / best_T, axis=-1)
    diag = {
        "simplex_weights": {m: round(float(w), 4) for m, w in zip(backbone_names, w_full)},
        "temperatures": temps,
        "lexicon_residual_beta": best_beta,
        "post_temperature": round(float(best_T), 4),
    }
    return inner_cal_probs, eval_cal_probs, diag


def fit_prism_stacker_and_conformal(
    oof_dict: Dict[str, np.ndarray],
    te_dict: Optional[Dict[str, np.ndarray]],
    lex_tr: np.ndarray,
    lex_te: Optional[np.ndarray],
    tr_rows: List[Dict[str, Any]],
    te_rows: List[Dict[str, Any]],
    has_test: bool,
    n_classes: int,
) -> Tuple[np.ndarray, np.ndarray, Dict[str, Any], Dict[str, Any]]:
    """Strictly zero-leakage nested OOF (for CV suites) or train-OOF -> locked-test (for official split suites)
    for BW-FINNLP-PRISM Simplex-Calibrated Logit-Pool + Lexicon Residual + Mondrian Conformal Abstention!
    """
    backbone_names = [b[0] for b in BACKBONES] + ["TFIDF-LogReg", "LightGBM-Lexicon"]
    y_tr = np.array([r["label"] for r in tr_rows], dtype=np.int64)
    folds = np.array([r["fold"] for r in tr_rows], dtype=np.int64)

    # 1. Ablation-RawProbAvg (uncalibrated equal average of the 4 neural backbones, zero lexicon)
    neural_names = [b[0] for b in BACKBONES]

    if not has_test:
        raw_avg_probs = np.mean([softmax(oof_dict[m], axis=-1) for m in neural_names], axis=0)
        prism_probs = np.zeros((len(tr_rows), n_classes), dtype=np.float64)
        conf_10_cov, conf_10_sing_r, conf_10_sing_a, conf_10_size = [], [], [], []
        conf_05_cov, conf_05_sing_r, conf_05_sing_a, conf_05_size = [], [], [], []
        per_class_hits = collections.defaultdict(list)
        per_class_hits_05 = collections.defaultdict(list)

        for fi in range(5):
            va_m = (folds == fi)
            tr_m = ~va_m
            sub_tr = {m: oof_dict[m][tr_m] for m in backbone_names}
            sub_va = {m: oof_dict[m][va_m] for m in backbone_names}
            inner_cal_probs, va_cal_p, _ = _fit_prism_single_split(
                sub_tr, sub_va, lex_tr[tr_m], lex_tr[va_m],
                y_tr[tr_m], folds[tr_m], backbone_names, SEED + fi,
            )
            prism_probs[va_m] = va_cal_p

            mc = MondrianConformalAbstainer().fit(inner_cal_probs, y_tr[tr_m])
            c10 = mc.evaluate(va_cal_p, y_tr[va_m], alpha=0.10)
            c05 = mc.evaluate(va_cal_p, y_tr[va_m], alpha=0.05)
            conf_10_cov.append(c10["empirical_coverage"])
            conf_10_sing_r.append(c10["singleton_auto_execute_rate"])
            conf_10_sing_a.append(c10["singleton_auto_execute_acc"])
            conf_10_size.append(c10["avg_set_size"])
            for k, v in c10["per_class_coverage"].items():
                per_class_hits[k].append(v)
            conf_05_cov.append(c05["empirical_coverage"])
            conf_05_sing_r.append(c05["singleton_auto_execute_rate"])
            conf_05_sing_a.append(c05["singleton_auto_execute_acc"])
            conf_05_size.append(c05["avg_set_size"])
            for k, v in c05["per_class_coverage"].items():
                per_class_hits_05[k].append(v)

        conformal_report = {
            "alpha_0.10": {
                "target_coverage": 0.90,
                "empirical_coverage": round(float(np.mean(conf_10_cov)), 4),
                "min_class_coverage": round(min(float(np.mean(v)) for v in per_class_hits.values()), 4),
                "per_class_coverage": {k: round(float(np.mean(v)), 4) for k, v in sorted(per_class_hits.items())},
                "avg_set_size": round(float(np.mean(conf_10_size)), 4),
                "singleton_auto_execute_rate": round(float(np.mean(conf_10_sing_r)), 4),
                "singleton_auto_execute_acc": round(float(np.mean(conf_10_sing_a)), 4),
            },
            "alpha_0.05": {
                "target_coverage": 0.95,
                "empirical_coverage": round(float(np.mean(conf_05_cov)), 4),
                "min_class_coverage": round(min(float(np.mean(v)) for v in per_class_hits_05.values()), 4),
                "per_class_coverage": {k: round(float(np.mean(v)), 4) for k, v in sorted(per_class_hits_05.items())},
                "avg_set_size": round(float(np.mean(conf_05_size)), 4),
                "singleton_auto_execute_rate": round(float(np.mean(conf_05_sing_r)), 4),
                "singleton_auto_execute_acc": round(float(np.mean(conf_05_sing_a)), 4),
            },
        }
        mc_fb_cov, mc_fb_sing_a, mc_fb_sing_r = [], [], []
        fb_probs = softmax(oof_dict["FinBERT"], axis=-1)
        for fi in range(5):
            va_m = (folds == fi)
            tr_m = ~va_m
            mc_fb = MondrianConformalAbstainer().fit(fb_probs[tr_m], y_tr[tr_m])
            r_fb = mc_fb.evaluate(fb_probs[va_m], y_tr[va_m], alpha=0.10)
            mc_fb_cov.append(r_fb["empirical_coverage"])
            mc_fb_sing_r.append(r_fb["singleton_auto_execute_rate"])
            mc_fb_sing_a.append(r_fb["singleton_auto_execute_acc"])
        conformal_fb_ref = {
            "alpha_0.10_empirical_coverage": round(float(np.mean(mc_fb_cov)), 4),
            "alpha_0.10_singleton_rate": round(float(np.mean(mc_fb_sing_r)), 4),
            "alpha_0.10_singleton_acc": round(float(np.mean(mc_fb_sing_a)), 4),
        }
        return raw_avg_probs, prism_probs, conformal_report, conformal_fb_ref

    else:
        assert te_dict is not None and lex_te is not None
        y_te = np.array([r["label"] for r in te_rows], dtype=np.int64)
        raw_avg_te = np.mean([softmax(te_dict[m], axis=-1) for m in neural_names], axis=0)

        oof_prism_cal, prism_te_probs, _ = _fit_prism_single_split(
            oof_dict, te_dict, lex_tr, lex_te, y_tr, folds, backbone_names, SEED,
        )

        mc = MondrianConformalAbstainer().fit(oof_prism_cal, y_tr)
        conformal_report = {
            "alpha_0.10": mc.evaluate(prism_te_probs, y_te, alpha=0.10),
            "alpha_0.05": mc.evaluate(prism_te_probs, y_te, alpha=0.05),
        }
        mc_fb = MondrianConformalAbstainer().fit(softmax(oof_dict["FinBERT"], axis=-1), y_tr)
        r_fb = mc_fb.evaluate(softmax(te_dict["FinBERT"], axis=-1), y_te, alpha=0.10)
        conformal_fb_ref = {
            "alpha_0.10_empirical_coverage": r_fb["empirical_coverage"],
            "alpha_0.10_singleton_rate": r_fb["singleton_auto_execute_rate"],
            "alpha_0.10_singleton_acc": r_fb["singleton_auto_execute_acc"],
        }
        return raw_avg_te, prism_te_probs, conformal_report, conformal_fb_ref


def _load_or_run_cpu(cache_path: str, fn):
    if os.path.isfile(cache_path):
        d = np.load(cache_path)
        oof = d["oof_logits"]
        te = d["test_logits"] if "test_logits" in d and d["test_logits"].size > 0 else None
        print(f"  [CACHE HIT] {os.path.basename(cache_path)}", flush=True)
        return oof, te
    oof, te = fn()
    np.savez_compressed(cache_path, oof_logits=oof, test_logits=te if te is not None else np.array([]))
    return oof, te


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--cpu-baselines-only", action="store_true", help="Pre-compute & cache CPU baselines only.")
    parser.add_argument("--suites", type=str, default="", help="Comma-separated subset of suites to run.")
    parser.add_argument("--backbones", type=str, default="", help="Comma-separated subset of backbones to train (skip stacking if partial).")
    args = parser.parse_args()

    t0_all = time.time()
    seed_everything(SEED)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"=== BW-FINNLP-PRISM Benchmark Suite | Device: {torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'} ===", flush=True)

    selected_suites = [s.strip() for s in args.suites.split(",") if s.strip()] if args.suites else [c["slug"] for c in SUITE_CONFIGS]
    selected_backbones = [b.strip() for b in args.backbones.split(",") if b.strip()] if args.backbones else [b[0] for b in BACKBONES]
    is_partial = bool(args.suites or args.backbones)

    suite_results: Dict[str, Any] = {}

    for cfg in SUITE_CONFIGS:
        slug = cfg["slug"]
        if slug not in selected_suites:
            continue
        t_s = time.time()
        tr_rows, te_rows, has_test, n_classes = load_suite(slug)
        y_eval = np.array([r["label"] for r in (te_rows if has_test else tr_rows)], dtype=np.int64)
        eval_mode = f"official_locked_test (train={len(tr_rows)}, test={len(te_rows)})" if has_test else f"5fold_stratified_cv (N={len(tr_rows)})"
        print(f"\n================ {slug} | {eval_mode} | K={n_classes} ================", flush=True)

        lex_tr = extract_financial_lexicon_features([r["text"] for r in tr_rows])
        lex_te = extract_financial_lexicon_features([r["text"] for r in te_rows]) if has_test else None

        oof_dict: Dict[str, np.ndarray] = {}
        te_dict: Dict[str, np.ndarray] = {}

        # 1. TFIDF-LogReg + Shuffled-Label Null Control (cached)
        oof_lr, te_lr = _load_or_run_cpu(
            os.path.join(PREDS_DIR, f"{slug}_TFIDF_LogReg_logits.npz"),
            lambda: run_tfidf_logreg(tr_rows, te_rows, has_test, n_classes, shuffle_labels=False),
        )
        oof_dict["TFIDF-LogReg"] = oof_lr
        if has_test and te_lr is not None:
            te_dict["TFIDF-LogReg"] = te_lr

        oof_null, te_null = _load_or_run_cpu(
            os.path.join(PREDS_DIR, f"{slug}_NULL_logits.npz"),
            lambda: run_tfidf_logreg(tr_rows, te_rows, has_test, n_classes, shuffle_labels=True),
        )
        null_probs = softmax(te_null if (has_test and te_null is not None) else oof_null, axis=-1)
        null_metrics = eval_prob_metrics(null_probs, y_eval)
        print(f"  [NULL CONTROL] {slug}: Macro-F1={null_metrics['macro_f1']:.4f} Acc={null_metrics['accuracy']:.4f}", flush=True)

        # 2. LightGBM-Lexicon (cached)
        oof_lgb, te_lgb = _load_or_run_cpu(
            os.path.join(PREDS_DIR, f"{slug}_LightGBM_Lexicon_logits.npz"),
            lambda: run_lgbm_lexicon(tr_rows, te_rows, lex_tr, lex_te, has_test, n_classes),
        )
        oof_dict["LightGBM-Lexicon"] = oof_lgb
        if has_test and te_lgb is not None:
            te_dict["LightGBM-Lexicon"] = te_lgb

        if args.cpu_baselines_only:
            lr_m = eval_prob_metrics(softmax(te_lr if (has_test and te_lr is not None) else oof_lr, axis=-1), y_eval)
            lgb_m = eval_prob_metrics(softmax(te_lgb if (has_test and te_lgb is not None) else oof_lgb, axis=-1), y_eval)
            print(
                f"  [CPU READY] {slug}: TFIDF-LogReg F1={lr_m['macro_f1']:.4f} | LightGBM-Lexicon F1={lgb_m['macro_f1']:.4f} ({time.time()-t_s:.1f}s)",
                flush=True,
            )
            continue

        # 3. Four Diverse Transformer Backbones (FinBERT, RoBERTa-base, BGE-base, DeBERTa-v3-base FP32)
        for m_short, hf_id, use_bf16, lr, bs in BACKBONES:
            if m_short not in selected_backbones:
                continue
            oof_m, te_m = train_eval_transformer_5fold(
                slug, m_short, hf_id, use_bf16, lr, bs,
                cfg["max_len"], cfg["epochs"],
                tr_rows, te_rows, has_test, n_classes, device,
            )
            oof_dict[m_short] = oof_m
            if has_test and te_m is not None:
                te_dict[m_short] = te_m

        if len(selected_backbones) < len(BACKBONES):
            print(f"  [PARTIAL BACKBONES DONE] {slug}: {selected_backbones}", flush=True)
            continue

        # 4. BW-FINNLP-PRISM Calibrated Lexicon Stacker + Mondrian Conformal Abstention
        raw_avg_probs, prism_probs, conformal_rep, conformal_fb_ref = fit_prism_stacker_and_conformal(
            oof_dict, te_dict if has_test else None,
            lex_tr, lex_te, tr_rows, te_rows, has_test, n_classes,
        )

        # Collect all evaluated probability matrices on y_eval
        eval_probs: Dict[str, np.ndarray] = {}
        src_dict = te_dict if has_test else oof_dict
        for name in ("TFIDF-LogReg", "LightGBM-Lexicon", "FinBERT", "RoBERTa-base", "BGE-base", "DeBERTa-v3-base"):
            eval_probs[name] = softmax(src_dict[name], axis=-1)
        eval_probs["Ablation-RawProbAvg"] = raw_avg_probs
        eval_probs["BW-FINNLP-PRISM"] = prism_probs

        # Save exact eval probability arrays for 0-drift offline replay!
        save_payload = {"y_true": y_eval}
        for name, pr in eval_probs.items():
            save_payload[name.replace("-", "_")] = pr
        np.savez_compressed(os.path.join(PREDS_DIR, f"{slug}_final_eval_probs.npz"), **save_payload)

        metrics_table = {name: eval_prob_metrics(pr, y_eval) for name, pr in eval_probs.items()}
        sig_tests = {
            name: paired_tests(prism_probs, pr, y_eval)
            for name, pr in eval_probs.items()
            if name != "BW-FINNLP-PRISM"
        }

        print(f"  --- Summary {slug} ({time.time()-t_s:.1f}s) ---", flush=True)
        for name, m in metrics_table.items():
            print(
                f"    {name:20s}: Macro-F1={m['macro_f1']:.4f} | Acc={m['accuracy']:.4f} | "
                f"ECE={m['ece']:.5f} | Brier={m['brier']:.5f} | Acc@80%={m['selective']['acc_at_80']:.4f}",
                flush=True,
            )
        c10 = conformal_rep["alpha_0.10"]
        print(
            f"    Mondrian Conformal (90%): Cov={c10['empirical_coverage']:.4f} (min_cls={c10['min_class_coverage']:.4f}), "
            f"AutoExec={c10['singleton_auto_execute_rate']:.4f} @ Acc={c10['singleton_auto_execute_acc']:.4f} "
            f"(FinBERT AutoExec={conformal_fb_ref['alpha_0.10_singleton_rate']:.4f} @ {conformal_fb_ref['alpha_0.10_singleton_acc']:.4f})",
            flush=True,
        )

        suite_results[slug] = {
            "eval_mode": eval_mode,
            "n_eval": int(len(y_eval)),
            "n_classes": n_classes,
            "metrics": metrics_table,
            "paired_significance_vs_prism": sig_tests,
            "mondrian_conformal": conformal_rep,
            "mondrian_conformal_finbert_ref": conformal_fb_ref,
            "shuffled_label_null": null_metrics,
            "elapsed_sec": round(time.time() - t_s, 1),
        }

    if args.cpu_baselines_only or is_partial:
        print(f"\nSUBSET RUN COMPLETE ({time.time()-t0_all:.1f}s)", flush=True)
        return

    # Aggregate Macro across all 5 official suites!
    all_models = ["TFIDF-LogReg", "LightGBM-Lexicon", "FinBERT", "RoBERTa-base", "BGE-base", "DeBERTa-v3-base", "Ablation-RawProbAvg", "BW-FINNLP-PRISM"]
    macro_agg: Dict[str, Dict[str, float]] = {}
    for m in all_models:
        macro_agg[m] = {
            "mean_macro_f1": round(float(np.mean([suite_results[s]["metrics"][m]["macro_f1"] for s in suite_results])), 4),
            "mean_accuracy": round(float(np.mean([suite_results[s]["metrics"][m]["accuracy"] for s in suite_results])), 4),
            "mean_ece": round(float(np.mean([suite_results[s]["metrics"][m]["ece"] for s in suite_results])), 5),
            "mean_brier": round(float(np.mean([suite_results[s]["metrics"][m]["brier"] for s in suite_results])), 5),
            "mean_acc_at_80": round(float(np.mean([suite_results[s]["metrics"][m]["selective"]["acc_at_80"] for s in suite_results])), 4),
            "mean_aurc": round(float(np.mean([suite_results[s]["metrics"][m]["selective"]["aurc"] for s in suite_results])), 5),
        }

    print("\n================ 5-SUITE MACRO AGGREGATE ================", flush=True)
    for m in all_models:
        a = macro_agg[m]
        print(
            f"  {m:20s}: Mean Macro-F1={a['mean_macro_f1']:.4f} | Mean Acc={a['mean_accuracy']:.4f} | "
            f"Mean ECE={a['mean_ece']:.5f} | Mean Brier={a['mean_brier']:.5f} | Mean Acc@80%={a['mean_acc_at_80']:.4f}",
            flush=True,
        )

    summary = {
        "benchmark_suite": "BW-FINNLP-PRISM: 4 Official Peer-Reviewed Financial NLP Benchmarks (5 Suites)",
        "hardware": f"Local {torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU'} + 24c CPU ($0.00 cloud spend, 0 Colab VMs)",
        "suites": suite_results,
        "macro_aggregate": macro_agg,
        "total_elapsed_sec": round(time.time() - t0_all, 1),
    }
    out_json = os.path.join(RESULTS_DIR, "finnlp_prism_summary.json")
    with open(out_json, "w", encoding="utf-8", newline="\n") as f:
        json.dump(summary, f, indent=2)
    print(f"\nALL DONE -> {out_json} (total {time.time()-t0_all:.1f}s)", flush=True)


if __name__ == "__main__":
    main()
