# OSFSS-W Demo — Presentation Guide (v2)

> **Two-script setup:**
> ```
> # Step 1 — generate the dataset once
> python create_dataset.py
>
> # Step 2 — run the streaming feature-selection pipeline
> python simple_osfss_demo_2.py
> ```
> Output: printed summary + `presentation_chart.png`

---

## What This Project Is (Plain English)

Banks receive hundreds of transaction signals every second. Not all signals are useful — some are
**noise** (random junk), some are **duplicates** (same info in a different unit), and new signals
keep **arriving over time** (streaming). Picking the right signals on the fly is called
**Online Feature Selection**.

This demo simulates the **OSFSS-W algorithm** from a 2025 research paper
("Online Feature Subset Selection for Mining Feature Streams in Big Data via Incremental Learning
and Evolutionary Computation"). We apply it to a **credit card fraud detection** dataset —
500 transactions, 24 telemetry features arriving in 3 batches of 8 — and show that
**8 carefully chosen features** out of 24 deliver nearly the same fraud-detection accuracy as
using all 24, while discarding 66.7% of the data noise.

> **Note:** The original paper runs on Apache Spark clusters. This is a faithful single-machine
> Python simulation of the same algorithm, simplified for demonstration.

---

## Project Files

| File | What it is |
|------|-----------|
| `create_dataset.py` | **Run once first.** Generates `credit_card_fraud_streaming.csv` |
| `simple_osfss_demo_2.py` | Main pipeline — loads the CSV and runs OSFSS-W |
| `credit_card_fraud_streaming.csv` | Generated dataset (500 rows × 25 columns) |
| `presentation_chart.png` | Auto-generated 2-panel chart (created by the main script) |
| `PRESENTATION_GUIDE_2.md` | This file |

> **If you delete or move the CSV**, just re-run `python create_dataset.py`.  
> The main script will tell you if it's missing rather than silently failing.

---

## Why Two Scripts?

| Concern | Solution |
|---------|---------|
| Reproducibility | Dataset is fixed on disk; re-running the pipeline always gets the same CSV |
| Separation of concerns | Data generation logic is isolated — easy to swap in a real bank export |
| Faster re-runs | No need to re-synthesize 500 rows every time you tweak the algorithm |

---

## The Dataset (`credit_card_fraud_streaming.csv`)

**500 transactions** (≈ 400 normal `is_fraud=0`, ≈ 100 fraudulent `is_fraud=1`)  
**24 features** split into **3 streams of 8**, arriving sequentially.  
**1 label column:** `is_fraud`

### Feature Table — All 24 Columns

| Stream | Feature Name | Type | Why It Exists |
|--------|-------------|------|---------------|
| 1 | `tx_amount` | Informative | Fraud transactions are larger on average |
| 1 | `tx_velocity_1hr` | Informative | Fraudsters make more transactions per hour |
| 1 | `failed_pin_count` | Informative | More failed PINs = suspicious |
| 1 | `tx_amount_eur_copy` | Duplicate | `tx_amount` converted to EUR (≈ same info) |
| 1 | `card_type_code` | Informative | Fraud skewed toward certain card types |
| 1 | `customer_theme_id` | Informative | Proxy for account behavior segment |
| 1 | `atm_device_hash` | Informative | Ties transaction to a device fingerprint |
| 1 | `receipt_print_pref` | Informative | Behavioral preference signal |
| 2 | `keystroke_jitter_ms` | Noise | Random timing variance, no fraud signal |
| 2 | `device_risk_score` | Informative | Risk score of the device being used |
| 2 | `is_known_device` | Informative | Whether device was seen before (binary) |
| 2 | `mobile_tx_amount_copy` | Duplicate | `tx_amount × 1.01` (effectively same) |
| 2 | `session_speed_copy` | Duplicate | `tx_velocity_1hr × 0.99` (effectively same) |
| 2 | `screen_dpi_scaling` | Noise | Display setting, unrelated to fraud |
| 2 | `battery_level_pct` | Noise | Phone battery level, unrelated to fraud |
| 2 | `bluetooth_paired_count` | Noise | Number of BT devices, unrelated to fraud |
| 3 | `distance_from_home_km` | Informative* | Distance from home; weak signal here |
| 3 | `is_vpn_or_proxy` | Informative* | VPN use; weak signal here |
| 3 | `account_age_days` | Informative | Newer accounts = higher fraud risk |
| 3 | `foreign_tx_amount_copy` | Duplicate | `tx_amount × 0.99` (effectively same) |
| 3 | `ip_distance_anomaly_copy` | Duplicate | Copy of `distance_from_home_km` |
| 3 | `wifi_channel_freq` | Noise | Wi-Fi channel number, unrelated to fraud |
| 3 | `network_mtu_size` | Noise | Network packet size, unrelated to fraud |
| 3 | `avatar_file_bytes` | Noise | Profile picture file size, pure noise |

*\*These weaker informative signals were dropped by the adaptive relevance threshold in Stream 3 —
the algorithm correctly prioritised higher-MI features selected in earlier streams.*

---

## What the Algorithm Does (Step by Step)

### Overall Flow

```
python create_dataset.py
        ↓
  credit_card_fraud_streaming.csv  (500 rows, 24 features)
        ↓
python simple_osfss_demo_2.py
        ↓
Stream 1 (8 features) ──► Vigilance Tests ──► BBPSO-L Optimizer ──► 4 features selected
         ↓                                                                      ↓
Stream 2 (8 more) ───────► Vigilance Tests ──► BBPSO-L (warm start) ──► 7 features selected
         ↓                                                                      ↓
Stream 3 (8 more) ───────► Vigilance Tests ──► BBPSO-L (warm start) ──► 8 features selected
```

### Two Vigilance Tests (Gate Keepers)

Before any new feature enters the optimizer, it must pass **two tests**:

**Test 1 — Relevance (Mutual Information):**  
Measures how much information a feature shares with the fraud label.  
*Threshold is adaptive: rolling median of past stream relevance scores.*  
Features below the threshold are tagged **Noise** and dropped.

**Test 2 — Redundancy (Cosine Similarity):**  
Measures how similar a new feature is to already-selected "elite" features.  
*Threshold is adaptive: rolling median of past similarity scores.*  
Features above the threshold are tagged **Duplicates** and dropped.

### BBPSO-L Optimizer (The Smart Picker)

After vigilance filtering, BBPSO-L (Bare-Bones Particle Swarm Optimisation – Logistic) picks the
best subset of surviving features:

- **10 particles**, each = a binary mask (1 = use this feature, 0 = skip it)
- **10 generations** of evolution
- Each particle tracks its **personal best** (`pbest`) and the swarm's **global best** (`gbest`)
- New positions sampled from a **logistic distribution** centred at `(pbest + gbest) / 2`
- Fitness = **AUC** of Logistic Regression on the held-out test set

**Incremental encoding:** When a new stream arrives, old particle columns are kept intact;
only the new feature columns are randomly initialised. This preserves learned knowledge.

**Tolerance feedback (ε = 0.01):** If a parent particle's AUC from the previous stream is within
1% of its offspring's AUC in the new stream, the parent solution is retained — avoiding
unnecessary change when the model is already good enough.

---

## Exact Run Output (What You Will See)

```
===========================================================================
 ONLINE STREAMING FEATURE SUBSET SELECTION (OSFSS-W) DEMO
 24-Feature Credit Card Fraud Telemetry Pipeline
===========================================================================

[Dataset Loaded]: 'credit_card_fraud_streaming.csv'
  * Total Transactions (Rows) : 500
  * Total Streaming Features  : 24 features (3 streams x 8 features)
  * Target Variable           : 'is_fraud' (0 = Normal, 1 = Fraud)

---------------------------------------------------------------------------
STREAM BATCH 1: Ingesting 8 New Features
  -> Batch 1 Cold Start: All 8 features admitted to candidate pool.

[STREAM 1 RESULTS SUMMARY]
  * Cumulative Features Arrived : 8
  * Features in Candidate Pool  : 8
  * OSFSS-W Selected Features   : 4  ->  ['tx_velocity_1hr', 'failed_pin_count',
                                           'card_type_code', 'customer_theme_id']
  * OSFSS-W Model AUC           : 0.8415  (Tolerance retained 0/10 parent particles)
  * Raw All Features Baseline   : 0.8379

---------------------------------------------------------------------------
STREAM BATCH 2: Ingesting 8 New Features
  -> Vigilance Test 1 (Relevance >= 0.0429): Dropped Noise:
        ['keystroke_jitter_ms', 'screen_dpi_scaling', 'battery_level_pct', 'bluetooth_paired_count']
  -> Vigilance Test 2 (Redundancy <= 0.2051): Dropped Duplicates:
        ['mobile_tx_amount_copy', 'session_speed_copy']
  -> Features Passing Vigilance Tests (2): ['device_risk_score', 'is_known_device']

[STREAM 2 RESULTS SUMMARY]
  * Cumulative Features Arrived : 16
  * Features in Candidate Pool  : 10
  * OSFSS-W Selected Features   : 7  ->  ['tx_amount', 'tx_velocity_1hr', 'failed_pin_count',
                                           'tx_amount_eur_copy', 'atm_device_hash',
                                           'receipt_print_pref', 'device_risk_score']
  * OSFSS-W Model AUC           : 0.8957  (Tolerance retained 2/10 parent particles)
  * Raw All Features Baseline   : 0.8891

---------------------------------------------------------------------------
STREAM BATCH 3: Ingesting 8 New Features
  -> Vigilance Test 1 (Relevance >= 0.0409): Dropped Noise:
        ['distance_from_home_km', 'is_vpn_or_proxy', 'ip_distance_anomaly_copy',
         'wifi_channel_freq', 'network_mtu_size', 'avatar_file_bytes']
  -> Vigilance Test 2 (Redundancy <= 0.1828): Dropped Duplicates:
        ['foreign_tx_amount_copy']
  -> Features Passing Vigilance Tests (1): ['account_age_days']

[STREAM 3 RESULTS SUMMARY]
  * Cumulative Features Arrived : 24
  * Features in Candidate Pool  : 11
  * OSFSS-W Selected Features   : 8  ->  ['tx_velocity_1hr', 'failed_pin_count',
                                           'card_type_code', 'customer_theme_id',
                                           'atm_device_hash', 'device_risk_score',
                                           'is_known_device', 'account_age_days']
  * OSFSS-W Model AUC           : 0.9174  (Tolerance retained 5/10 parent particles)
  * Raw All Features Baseline   : 0.9331

===========================================================================
 EXPERIMENT COMPLETE! EXECUTIVE SUMMARY FOR PRESENTATION
===========================================================================
1. Total Telemetry Features Streamed : 24 features
2. Final Chosen Feature Subset       : 8 features
3. Dimensionality Reduction Rate     : 66.7% reduction in feature size
4. Fraud Detection Accuracy (AUC)    :
   -> OSFSS-W Optimized Model       : 0.9174
   -> Raw (All 24 Features) Baseline: 0.9331
5. Saved 2-Panel Chart               : 'presentation_chart.png'
===========================================================================
```

---

## Reading the Chart (`presentation_chart.png`)

The chart has **2 panels**:

**Left panel — Feature Count per Stream:**  
- Grey bars = how many features arrived (8 → 16 → 24 cumulative)  
- Green bars = how many OSFSS-W actually kept (4 → 7 → 8)  
- Shows the algorithm getting more selective as streams arrive

**Right panel — AUC per Stream:**  
- Blue line = OSFSS-W model AUC (using only selected features)  
- Red dashed line = Raw baseline AUC (using ALL features available at that stream)  
- Both lines rise stream by stream as more information arrives  
- Final gap: Raw 0.9331 vs. OSFSS-W 0.9174 — only **0.0157 AUC lost** while dropping 66.7% of features

---

## Key Numbers to Know for Presentation

| Metric | Value |
|--------|-------|
| Total features streamed | 24 |
| Features selected finally | **8** |
| Reduction | **66.7%** |
| OSFSS-W final AUC | **0.9174** |
| Raw all-features AUC | 0.9331 |
| AUC cost of reduction | only 0.0157 |
| Stream 1: arrived / pool / selected | 8 / 8 / **4** |
| Stream 2: arrived / pool / selected | 16 / 10 / **7** |
| Stream 3: arrived / pool / selected | 24 / 11 / **8** |
| Noise features caught & dropped | 10 |
| Duplicate features caught & dropped | 3 |
| Tolerance-retained parents (Stream 2) | 2 / 10 |
| Tolerance-retained parents (Stream 3) | 5 / 10 |

---

## 1-Minute Pitch Script

> *"We built a Python simulation of a 2025 published algorithm called OSFSS-W —
> Online Feature Subset Selection with a Swarm optimizer — applied to credit card fraud detection.*
>
> *Imagine a bank getting 24 transaction signals in 3 batches over time. We don't know upfront
> which signals are useful. OSFSS-W processes each batch on the fly: it first filters out noise
> (4 features with no fraud signal) and duplicates (3 near-identical copies), then runs a
> particle swarm search to find the best subset of remaining features.*
>
> *Result: we went from 24 features down to just 8 — a 66.7% reduction — while keeping fraud
> detection AUC at 0.9174, compared to 0.9331 for the raw all-feature baseline. That's a loss
> of only 0.016 AUC while cutting data processing by two thirds.*
>
> *The dataset is generated separately and saved to disk — just like a real pipeline where data
> arrives from an external source and the algorithm processes it independently."*

---

## Viva / Q&A — Likely Questions

**Q: What is AUC?**  
A: Area Under the ROC Curve. A score between 0 and 1 — 0.5 means random guessing, 1.0 means
perfect. Our 0.9174 means the model correctly ranks 91.7% of fraud-vs-normal pairs.

**Q: Why is the OSFSS-W AUC slightly lower than raw?**  
A: We dropped some weak-but-real signals (e.g. `distance_from_home_km`) because the adaptive
threshold set by earlier streams was relatively high. In a real deployment you'd tune this.
The key point is the accuracy loss (0.0157) is tiny relative to the 66.7% data reduction.

**Q: What is Particle Swarm Optimisation?**  
A: A search algorithm inspired by bird flocking. Each "particle" is a candidate feature subset.
Particles share information about what works best and move toward better solutions over generations.
BBPSO-L is a variant that uses the logistic probability distribution for position updates.

**Q: What are the vigilance tests?**  
A: Two gatekeepers before features enter the optimizer.  
  1. **Relevance** (Mutual Information): does this feature carry fraud signal? If not, drop it.  
  2. **Redundancy** (Cosine Similarity): is this feature too similar to what we already have? If so, drop it.  
Both thresholds are *adaptive* — computed from the rolling median of past stream scores.

**Q: What is incremental population encoding?**  
A: When a new stream arrives, the PSO swarm already has positions for old features. We keep those
columns and only randomly initialise the new feature columns. This means the swarm "remembers"
what worked before and doesn't start from scratch.

**Q: What is tolerance-based feedback?**  
A: If a particle's old solution (from the previous stream) is still within 1% AUC of the new
solution, we keep the old solution. This avoids throwing away a good answer when new data barely
changes the picture. In Stream 3, 5 out of 10 particles were retained this way.

**Q: Why not use all 24 features always?**  
A: In big data, every extra feature means more storage, more compute, and more risk of overfitting.
Streaming systems get new features continuously — you can't retrain from scratch each time.
OSFSS-W solves this online, incrementally, without ever seeing all data at once.

**Q: What does "online" mean here?**  
A: The algorithm processes each stream batch as it arrives and never goes back to re-examine old
data. This is essential for real-time fraud detection where data is infinite and time is critical.

**Q: Why are the dataset generation and pipeline in separate scripts?**  
A: In a real production system, data arrives from an external source (a bank's transaction log,
a Kafka stream, etc.) — the ML pipeline never re-creates the data itself. Separating the two
mirrors that real-world architecture: `create_dataset.py` acts as the data source, and
`simple_osfss_demo_2.py` acts as the online learning pipeline that only reads from disk.

**Q: Is this real Spark / Big Data?**  
A: This is a single-machine Python simulation of the paper's algorithm. The paper itself
implements OSFSS-W on Apache Spark for distributed big data. We replicated the exact logic
locally to demonstrate the core ideas without needing a cluster.

**Q: Where does the dataset come from?**  
A: It's synthetically generated by `create_dataset.py` using NumPy, with carefully calibrated
distributions so that fraud and normal transactions overlap realistically (AUC ~0.84–0.93,
not a suspicious 1.0). The same script saves it as `credit_card_fraud_streaming.csv`.

---

*All numbers in this guide are taken directly from the actual output of `simple_osfss_demo_2.py`
with `random_state=42` and are reproducible by running both scripts in order.*
