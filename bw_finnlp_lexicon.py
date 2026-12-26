"""BW-FINNLP-PRISM Core Primitives:
  1. Domain Financial Polarity, Central-Bank Hawk-Dove & Modality Lexicon Extractor (34 features)
  2. Out-of-Fold Temperature Scaling, Regularized Logit-Stacking & Epistemic Uncertainty Fusion
  3. Exact Finite-Sample Mondrian Class-Conditional Conformal Predictor & Selective Risk-Coverage Evaluator

100% deterministic, stateless row-level feature extraction (0.0 cross-row leakage).
"""
from __future__ import annotations

import math
import re
import zlib
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np
from scipy.optimize import minimize
from scipy.special import log_softmax, softmax
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, f1_score, log_loss

# Curated institutional financial & central-bank lexicons (zero external downloads required)
POS_WORDS = {
    "increase", "increased", "increases", "increasing", "rise", "rose", "risen", "rising",
    "growth", "grew", "grow", "growing", "profit", "profits", "profitable", "gain", "gains",
    "gained", "strong", "stronger", "strongest", "improve", "improved", "improvement", "improving",
    "higher", "high", "record", "surge", "surged", "surging", "jump", "jumped", "boost", "boosted",
    "beat", "beats", "exceeded", "outperform", "outperformed", "up", "upward", "bullish", "rally",
    "rallied", "recover", "recovered", "recovery", "expand", "expanded", "expansion", "positive",
    "optimistic", "dividend", "upgrade", "upgraded", "win", "won", "awarded", "agreement", "signed",
    "partnership", "launch", "launched", "accelerated", "robust", "solid", "favorable", "climb", "climbed",
}

NEG_WORDS = {
    "decrease", "decreased", "decreases", "decreasing", "fall", "fell", "fallen", "falling",
    "drop", "dropped", "dropping", "decline", "declined", "declining", "loss", "losses", "lost",
    "weak", "weaker", "weakest", "weakness", "lower", "low", "slump", "slumped", "plunge", "plunged",
    "tumble", "tumbled", "miss", "missed", "below", "down", "downward", "bearish", "selloff", "crash",
    "cut", "cuts", "cutting", "layoff", "layoffs", "restructuring", "impairment", "writedown",
    "downgrade", "downgraded", "negative", "warning", "warned", "risk", "risks", "deficit", "debt",
    "default", "bankruptcy", "lawsuit", "fine", "fined", "penalty", "delay", "delayed", "suspend",
    "suspended", "cancel", "canceled", "cancelled", "shrink", "shrank", "contraction", "recession",
    "short", "bear", "raid", "sank", "sink", "slip", "slipped", "retreat", "retreated", "pressure",
}

HAWKISH_WORDS = {
    "inflation", "inflationary", "tighten", "tightening", "tight", "hike", "hikes", "hiking",
    "raise", "raising", "raised", "overheating", "upside", "elevated", "persistent", "above",
    "restrictive", "taper", "tapering", "normalize", "normalization", "hawkish", "vigilant",
    "pressures", "price", "prices", "wage", "wages", "robust", "strong", "solid", "firm",
    "further", "additional", "sooner", "faster", "reduce", "balance", "sheet", "runoff",
    "higher", "longer", "anchored", "unanchored", "expectations", "core", "pce", "cpi",
}

DOVISH_WORDS = {
    "accommodative", "accommodation", "ease", "easing", "cut", "cuts", "cutting", "lower",
    "lowering", "support", "supportive", "patient", "gradual", "cautious", "caution", "dovish",
    "downside", "subdued", "muted", "soft", "softening", "slow", "slowing", "slowdown", "slack",
    "unemployment", "weak", "weakness", "stimulus", "purchases", "asset", "qe", "quantitative",
    "pause", "paused", "hold", "unchanged", "maintain", "maintained", "flexibility", "uncertain",
    "uncertainty", "headwinds", "turmoil", "recession", "downturn", "fragile", "below", "target",
}

UNCERTAINTY_MODAL_WORDS = {
    "may", "might", "could", "would", "should", "possibly", "perhaps", "uncertain", "uncertainty",
    "risk", "risks", "volatile", "volatility", "depends", "depending", "projected", "forecast",
    "expects", "expected", "expecting", "anticipate", "anticipated", "estimate", "estimated",
    "likely", "unlikely", "potential", "potentially", "guidance", "outlook", "will", "future",
}

PAST_TENSE_MARKERS = {
    "was", "were", "had", "did", "rose", "fell", "grew", "dropped", "declined", "increased",
    "decreased", "gained", "lost", "settled", "closed", "ended", "reported", "posted", "last",
    "previous", "prior", "yesterday", "earlier", "ago", "compared", "year", "quarter",
}

FUTURE_TENSE_MARKERS = {
    "will", "shall", "would", "could", "may", "might", "expect", "expects", "expected", "forecast",
    "forecasts", "outlook", "guidance", "target", "targets", "next", "upcoming", "future", "ahead",
    "seen", "poised", "likely", "projected", "estimates", "by", "2020", "2021", "2022", "2023",
}

CONST_FLAT_WORDS = {
    "unchanged", "flat", "steady", "stable", "constant", "held", "holds", "hold", "little",
    "changed", "near", "around", "hover", "hovered", "hovering", "sideways", "paused", "rangebound",
}

ASSET_COMP_WORDS = {
    "silver", "platinum", "palladium", "copper", "oil", "crude", "dollar", "usd", "euro", "eur",
    "yen", "stocks", "equities", "bonds", "treasury", "treasuries", "yield", "yields", "bitcoin",
    "sp500", "dow", "nasdaq", "commodities", "metal", "metals", "versus", "vs", "against", "outperform",
}

NEGATION_WORDS = {"not", "no", "never", "neither", "nor", "without", "hardly", "barely", "less", "unlike", "despite"}

_WORD_RE = re.compile(r"[a-zA-Z0-9%\$']+")
_PCT_RE = re.compile(r"\b\d+(?:\.\d+)?\s*(?:%|percent|pct|bps|basis\s+points)\b", re.I)
_CURR_RE = re.compile(r"(?:\$|eur|usd|gbp|oz|/oz)\s*\d|\d[\d,]*(?:\.\d+)?\s*(?:million|billion|thousand|mn|bn|cents|dollars)", re.I)
_NUM_RE = re.compile(r"\b\d[\d,]*(?:\.\d+)?\b")
_TICKER_RE = re.compile(r"\$[A-Z]{1,5}\b")


def extract_financial_lexicon_features(texts: Sequence[str]) -> np.ndarray:
    """Stateless row-level 34-feature institutional financial & central-bank lexicon extractor."""
    feats = np.zeros((len(texts), 34), dtype=np.float32)
    for i, raw in enumerate(texts):
        s = raw or ""
        low = s.lower()
        toks = [t.strip("'") for t in _WORD_RE.findall(low)]
        n_tok = max(1, len(toks))

        pos_c = neg_c = hawk_c = dove_c = unc_c = past_c = fut_c = flat_c = asset_c = negat_c = 0
        # Negation-flipped polarity within a 3-token window
        pos_adj = neg_adj = 0.0
        for idx, t in enumerate(toks):
            prev3 = set(toks[max(0, idx - 3) : idx])
            is_negated = bool(prev3 & NEGATION_WORDS)
            if t in POS_WORDS:
                pos_c += 1
                if is_negated:
                    neg_adj += 1.0
                else:
                    pos_adj += 1.0
            if t in NEG_WORDS:
                neg_c += 1
                if is_negated:
                    pos_adj += 0.5
                else:
                    neg_adj += 1.0
            if t in HAWKISH_WORDS:
                hawk_c += 1
            if t in DOVISH_WORDS:
                dove_c += 1
            if t in UNCERTAINTY_MODAL_WORDS:
                unc_c += 1
            if t in PAST_TENSE_MARKERS:
                past_c += 1
            if t in FUTURE_TENSE_MARKERS:
                fut_c += 1
            if t in CONST_FLAT_WORDS:
                flat_c += 1
            if t in ASSET_COMP_WORDS:
                asset_c += 1
            if t in NEGATION_WORDS:
                negat_c += 1

        n_pct = len(_PCT_RE.findall(s))
        n_curr = len(_CURR_RE.findall(s))
        n_num = len(_NUM_RE.findall(s))
        n_tick = len(_TICKER_RE.findall(s))
        n_upper = sum(1 for w in s.split() if len(w) >= 2 and w.isupper())

        # Extract optional [task] tag indicator for multi-task headline classification (deterministic CRC32)
        has_task_tag = 1.0 if s.startswith("[") and "]" in s[:30] else 0.0
        task_hash = (zlib.crc32(s.split("]", 1)[0].encode("utf-8")) % 17) / 17.0 if has_task_tag else 0.0

        feats[i] = [
            float(pos_c), float(neg_c), float(pos_c - neg_c),
            pos_c / n_tok, neg_c / n_tok, (pos_c - neg_c) / n_tok,
            pos_adj, neg_adj, (pos_adj - neg_adj) / n_tok,
            float(hawk_c), float(dove_c), float(hawk_c - dove_c),
            hawk_c / n_tok, dove_c / n_tok, (hawk_c - dove_c) / n_tok,
            float(unc_c), unc_c / n_tok,
            float(past_c), float(fut_c), (fut_c - past_c) / n_tok,
            float(flat_c), flat_c / n_tok,
            float(asset_c), asset_c / n_tok,
            float(negat_c), negat_c / n_tok,
            float(n_pct), float(n_curr), float(n_num), float(n_tick),
            math.log1p(len(s)), math.log1p(n_tok),
            float(n_upper) / n_tok,
            1.0 if ("?" in s or "!" in s) else task_hash,
        ]
    return feats


def fit_temperature_scaling(logits: np.ndarray, y_true: np.ndarray) -> float:
    """Fit non-sharpening scalar temperature T >= 1.0 strictly on training OOF logits minimizing NLL (Guo et al. ICML 2017)."""
    logits = np.asarray(logits, dtype=np.float64)
    y_true = np.asarray(y_true, dtype=np.int64)

    def _nll(log_t: np.ndarray) -> float:
        T = float(np.exp(np.clip(log_t[0], 0.0, 2.5)))
        lp = log_softmax(logits / T, axis=-1)
        return float(-np.mean(lp[np.arange(len(y_true)), y_true]))

    res = minimize(_nll, x0=np.array([0.0]), method="L-BFGS-B", bounds=[(0.0, 2.5)])
    return float(np.exp(np.clip(res.x[0], 0.0, 2.5)))


def compute_ece(probs: np.ndarray, y_true: np.ndarray, n_bins: int = 15) -> float:
    """Expected Calibration Error (ECE) over equal-width confidence bins."""
    probs = np.asarray(probs, dtype=np.float64)
    y_true = np.asarray(y_true, dtype=np.int64)
    conf = np.max(probs, axis=-1)
    preds = np.argmax(probs, axis=-1)
    acc = (preds == y_true).astype(np.float64)
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    n = len(y_true)
    for b in range(n_bins):
        lo, hi = bins[b], bins[b + 1]
        mask = (conf >= lo) & (conf <= hi) if b == 0 else (conf > lo) & (conf <= hi)
        cnt = int(mask.sum())
        if cnt > 0:
            ece += (cnt / n) * abs(float(acc[mask].mean()) - float(conf[mask].mean()))
    return float(ece)


def compute_multiclass_brier(probs: np.ndarray, y_true: np.ndarray) -> float:
    probs = np.asarray(probs, dtype=np.float64)
    y_true = np.asarray(y_true, dtype=np.int64)
    K = probs.shape[1]
    onehot = np.zeros_like(probs)
    onehot[np.arange(len(y_true)), y_true] = 1.0
    return float(np.mean(np.sum((probs - onehot) ** 2, axis=1)))


def build_meta_features(
    cal_prob_list: List[np.ndarray],
    lex_feats: np.ndarray,
    use_lexicon: bool = True,
) -> np.ndarray:
    """Build rich meta-stacking features from calibrated backbone probabilities + epistemic disagreement + lexicon."""
    eps = 1e-6
    blocks = []
    logp_stack = []
    for p in cal_prob_list:
        pc = np.clip(p, eps, 1.0 - eps)
        lp = np.log(pc)
        logp_stack.append(lp)
        blocks.append(lp)
        # Per-model Shannon entropy
        ent = -np.sum(pc * lp, axis=1, keepdims=True)
        blocks.append(ent)

    # Inter-backbone epistemic disagreement (Jensen-Shannon divergence & std across models)
    p_arr = np.stack(cal_prob_list, axis=0)  # (M, N, K)
    p_mean = np.clip(np.mean(p_arr, axis=0), eps, 1.0 - eps)
    h_mean = -np.sum(p_mean * np.log(p_mean), axis=1, keepdims=True)
    h_indiv = np.mean(-np.sum(np.clip(p_arr, eps, 1.0) * np.log(np.clip(p_arr, eps, 1.0)), axis=2), axis=0, keepdims=True).T
    jsd = np.maximum(0.0, h_mean - h_indiv)
    p_std = np.std(p_arr, axis=0)
    top_margin = np.sort(p_mean, axis=1)[:, -1:] - np.sort(p_mean, axis=1)[:, -2:-1]
    blocks.extend([p_mean, jsd, p_std, top_margin])

    if use_lexicon:
        blocks.append(lex_feats)
    return np.hstack(blocks).astype(np.float64)


class MondrianConformalAbstainer:
    """Exact Finite-Sample Mondrian (Class-Conditional) Conformal Predictor for Institutional Triage.

    For each class k, computes nonconformity score s_i = 1 - p_hat(y_i | x_i) on calibration samples
    with y_i = k, and sets exact finite-sample quantile q_k(alpha) = Quantile_{ceil((n_k+1)(1-alpha))/n_k}.
    At inference, prediction set C_alpha(x) = {k : 1 - p_hat(k | x) <= q_k(alpha)}:
      - |C_alpha(x)| == 1 -> High-Confidence AUTO-EXECUTE (exact singleton!)
      - |C_alpha(x)| != 1 -> ABSTAIN / ESCALATE TO HUMAN ANALYST (ambiguous or out-of-distribution!)
    """

    def __init__(self) -> None:
        self.class_scores: Dict[int, np.ndarray] = {}
        self.n_classes: int = 0

    def fit(self, probs_cal: np.ndarray, y_cal: np.ndarray) -> "MondrianConformalAbstainer":
        probs_cal = np.asarray(probs_cal, dtype=np.float64)
        y_cal = np.asarray(y_cal, dtype=np.int64)
        self.n_classes = probs_cal.shape[1]
        self.class_scores = {}
        for k in range(self.n_classes):
            mask = (y_cal == k)
            if mask.sum() > 0:
                self.class_scores[k] = np.sort(1.0 - probs_cal[mask, k])
            else:
                self.class_scores[k] = np.array([1.0], dtype=np.float64)
        return self

    def quantiles(self, alpha: float) -> np.ndarray:
        qs = np.ones(self.n_classes, dtype=np.float64)
        for k in range(self.n_classes):
            sc = self.class_scores[k]
            nk = len(sc)
            level = min(1.0, math.ceil((nk + 1) * (1.0 - alpha)) / nk)
            idx = min(nk - 1, max(0, int(math.ceil(level * nk)) - 1))
            qs[k] = float(sc[idx])
        return qs

    def evaluate(self, probs_test: np.ndarray, y_test: np.ndarray, alpha: float = 0.10) -> Dict[str, Any]:
        probs_test = np.asarray(probs_test, dtype=np.float64)
        y_test = np.asarray(y_test, dtype=np.int64)
        qs = self.quantiles(alpha)
        nonconf = 1.0 - probs_test  # (N, K)
        in_set = nonconf <= qs[None, :]  # (N, K)
        set_sizes = in_set.sum(axis=1)
        covered = in_set[np.arange(len(y_test)), y_test]

        per_class_cov = {}
        for k in range(self.n_classes):
            mk = (y_test == k)
            if mk.sum() > 0:
                per_class_cov[str(k)] = round(float(covered[mk].mean()), 4)

        singleton = (set_sizes == 1)
        if singleton.sum() > 0:
            sing_preds = np.argmax(in_set[singleton], axis=1)
            sing_acc = float(np.mean(sing_preds == y_test[singleton]))
            sing_cov = float(singleton.mean())
        else:
            sing_acc = 0.0
            sing_cov = 0.0

        return {
            "alpha": alpha,
            "target_coverage": round(1.0 - alpha, 4),
            "empirical_coverage": round(float(covered.mean()), 4),
            "min_class_coverage": round(min(per_class_cov.values()), 4) if per_class_cov else 0.0,
            "per_class_coverage": per_class_cov,
            "avg_set_size": round(float(set_sizes.mean()), 4),
            "singleton_auto_execute_rate": round(sing_cov, 4),
            "singleton_auto_execute_acc": round(sing_acc, 4),
        }


def compute_selective_metrics(probs: np.ndarray, y_true: np.ndarray) -> Dict[str, Any]:
    """Compute Risk-Coverage AURC and Selective Accuracy / Macro-F1 at key institutional coverages."""
    probs = np.asarray(probs, dtype=np.float64)
    y_true = np.asarray(y_true, dtype=np.int64)
    conf = np.max(probs, axis=1)
    preds = np.argmax(probs, axis=1)
    correct = (preds == y_true).astype(np.float64)

    order = np.argsort(-conf)
    sorted_corr = correct[order]
    n = len(y_true)
    cum_corr = np.cumsum(sorted_corr)
    coverages = np.arange(1, n + 1) / n
    risks = 1.0 - (cum_corr / np.arange(1, n + 1))
    aurc = float(np.mean(risks))

    out: Dict[str, Any] = {"aurc": round(aurc, 5)}
    for cov in (0.70, 0.80, 0.90, 0.95):
        k = max(1, int(round(cov * n)))
        idx = order[:k]
        out[f"acc_at_{int(cov*100)}"] = round(float(accuracy_score(y_true[idx], preds[idx])), 4)
        out[f"f1_at_{int(cov*100)}"] = round(float(f1_score(y_true[idx], preds[idx], average="macro", zero_division=0)), 4)
    return out
