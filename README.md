# BW-FINNLP-PRISM

**Multi-Backbone Financial Language Intelligence, Non-Sharpening Temperature-Calibrated Logit Pooling, and Mondrian Conformal Abstention Across Four Official Peer-Reviewed Benchmarks (`5` Suites, `21,780` OOS Evaluations)**

- **Authors:** Deen Aslam, Theo Coleman ([BespokeWorks AI Ltd](https://bespokeworks.ai))
- **Preprint:** Included as [`PREPRINT.pdf`](PREPRINT.pdf) (CC-BY-4.0)
- **Compute Budget:** `$0.00` cloud spend (local RTX 4060 / 24c CPU, `100` fine-tuned transformers)
- **Automated Verification:** `pytest -v test_finnlp_op16.py` (`7/7` PASS, exact offline `.npz` replay across all `21,780` OOS evaluations)

---

## Executive Summary

Standalone domain encoders such as `FinBERT` suffer from overconfident softmax calibration, elevated selective risk on ambiguous central-bank policy prose, and brittle failure under label-prior shift. **BW-FINNLP-PRISM** fuses four orthogonal compact neural encoders (`ProsusAI/finbert` 110M, `roberta-base` 125M, `BAAI/bge-base-en-v1.5` 109M, and strict-FP32 `microsoft/deberta-v3-base` 184M) with stateless 34-feature financial-lexicon GBDT and sparse n-gram linear models via strictly inside-fold non-sharpening Guo temperature calibration ($T \ge 1.0$), convex NLL simplex logit pooling, and finite-sample Mondrian class-conditional conformal abstention.

![BW-FINNLP-PRISM Dashboard](results/finnlp_prism_dashboard.png)

## 5-Suite Macro Leaderboard (`21,780` Strictly OOS Evaluations)

| System | Mean Macro-F1 | Mean Acc | 4-Suite In-Dist ECE | 5-Suite ECE | Mean Brier | Mean Acc@80% | Mean AURC |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **BW-FINNLP-PRISM (Ours)** | **0.7863** | **0.8180** | **0.02395** | 0.06760 | 0.26666 | **0.8693** | **0.08768** |
| `Ablation-RawProbAvg` | 0.7841 | 0.8164 | 0.04848 | 0.05413 | **0.26371** | 0.8688 | 0.09427 |
| `BGE-base` (109M) | 0.7734 | 0.8044 | 0.03913 | **0.04714** | 0.28672 | 0.8443 | 0.11182 |
| `FinBERT` (110M) | 0.7608 | 0.7923 | 0.06144 | 0.09764 | 0.29814 | 0.8347 | 0.11359 |
| `RoBERTa-base` (125M) | 0.7573 | 0.7941 | 0.03815 | 0.08713 | 0.29311 | 0.8463 | 0.10303 |
| `DeBERTa-v3-base` (184M) | 0.7137 | 0.7591 | 0.04612 | 0.08052 | 0.31944 | 0.8040 | 0.18079 |
| `LightGBM-Lexicon` | 0.6918 | 0.7377 | 0.08767 | 0.15890 | 0.42405 | 0.7827 | 0.17036 |
| `TFIDF-LogReg` | 0.6848 | 0.7301 | 0.03787 | 0.07234 | 0.36865 | 0.7916 | 0.14699 |

- **`#1/8` Mean Macro-F1 (`0.7863`, `+2.55 pp` vs `FinBERT`)** and **`#1/8` Mean Accuracy (`0.8180`, `+2.57 pp` vs `FinBERT`)**.
- **`#1/8` Selective Acc@80% (`0.8693`, `+3.46 pp` vs `FinBERT`)** and **`#1/8` Mean AURC (`0.08768`, `-22.8%` risk cut vs `FinBERT`)**.
- **`#1/8` 4-Suite In-Distribution ECE (`0.02395`, `2.57x` tighter than `FinBERT` `0.06144` and `2.02x` tighter than `RawProbAvg` `0.04848`)**.
- **Mondrian Conformal Governance (`5/5` Suites $\ge 90\%$ and $\ge 95\%$ Coverage):** Auto-executes `90.97% @ 99.46%` on `FPB-AllAgree`, `94.38% @ 89.64%` on `FPB-50Agree`, `39.41% @ 86.70%` on `FOMC` (vs `FinBERT` `30.82%`), `10.00% @ 93.33%` on `FiQA-2018` (vs `FinBERT` `0.00%`), and `91.71% @ 98.51%` on `Headline News`.

## Per-Suite Results & Paired Exact Significance vs `FinBERT`

| Suite ($N_{\text{eval}}$) | PRISM F1 / Acc | FinBERT F1 / Acc | Paired McNemar vs FinBERT | Mondrian 90% Cov (Min Cls) | Auto-Exec @ Acc |
| :--- | :---: | :---: | :---: | :---: | :---: |
| **FPB-AllAgree** (`2,259`) | `0.9727 / 0.9796` | `0.9571 / 0.9695` | `35W-12L` (`p=1.09e-03`) | `90.48%` (`90.00%`) | `90.97% @ 99.46%` |
| **FPB-50Agree** (`4,838`) | **`0.8698 / 0.8799`** | `0.8477 / 0.8654` | `191W-121L` (`p=8.80e-05`) | `90.14%` (`90.07%`) | `94.38% @ 89.64%` |
| **FOMC Hawk-Dove** (`477`) | `0.6628 / 0.6792` | `0.5814 / 0.6101` | `71W-38L` (`p=2.03e-03`) | `90.36%` (`84.40%`) | `39.41% @ 86.70%` |
| **FiQA-2018** (`150`) | `0.4716 / 0.5867` | `0.4817 / 0.5667` | `10W-7L` (`p=0.629`, NS) | `92.00%` (`84.00%`) | `10.00% @ 93.33%` |
| **Headline News** (`14,056`) | `0.9546 / 0.9644` | `0.9362 / 0.9500` | `310W-107L` (`p=5.42e-24`) | `90.35%` (`89.90%`) | `91.71% @ 98.51%` |

## Quick Verification & Reproduction

```bash
pip install -r requirements.txt

# 1. Fetch official public datasets & verify SHA-256 manifest + zero overlap
python fetch_finnlp_datasets.py

# 2. Verify all saved 21,780-row OOS predictions, McNemar p-values, conformal bounds & controls
pytest -v test_finnlp_op16.py

# 3. Full end-to-end re-training (100 transformers + lexicon/TF-IDF models + calibration)
python run_finnlp_benchmark.py
python plot_finnlp_dashboard.py
```

## Honest Scope & Limitations

- `pauri32/fiqa-2018` has a `65/29/6` train prior versus an exact `33/33/33` balanced test set (`N=150`), which elevates 5-suite ECE (`0.06760`) and Brier (`0.26666`) relative to our `#1` 4-suite in-distribution ECE (`0.02395`). Mondrian conformal abstention cleanly escalates 90% of FiQA items while sustaining `93.33%` accuracy on the 10% auto-executed.
- On `Headline News` (`14,056`), standalone `DeBERTa-v3-base` edges PRISM on raw accuracy (`96.64%` vs `96.44%`, `p=0.0369`), whereas PRISM leads on NLL, ECE, and AURC while avoiding `DeBERTa-v3`'s collapse on small `FiQA-2018` (`0.1667` F1).
- Scope targets compact self-hostable encoders (`109M-184M`) rather than 100B+ proprietary API LLMs.

## License

- Source code: MIT License (`LICENSE`)
- Preprint (`PREPRINT.pdf`, `FINNLP_PRISM_REPORT.md`): CC-BY-4.0
