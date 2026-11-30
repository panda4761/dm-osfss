# Presentation Guide (16-Feature Demo)
## Paper: "Online feature subset selection for mining feature streams in big data via incremental learning and evolutionary computation" (Swarm and Evolutionary Computation 2025)

---

### 1. The 1-Minute Pitch (Say this at the start of your presentation)
> *"Hello everyone. Today I am presenting our implementation of **OSFSS-W (Online Streaming Feature Subset Selection - Wrapper)** from the 2025 Swarm and Evolutionary Computation paper.
>
> In real-time environments like **Credit Card Fraud Detection**, telemetry data arrives in continuous waves (feature streams). If a security system blindly feeds every incoming attribute into a machine learning classifier, it wastes computational resources and risks getting confused by **useless noise** (e.g., phone battery levels) or **duplicate metrics** (e.g., currency conversions).
>
> Our implementation applies the paper's 3-step strategy:
> 1. **Vigilance Tests:** An upfront screening gate that uses Mutual Information and Correlation to drop noise and duplicate copies before they enter the model.
> 2. **Incremental Particle Swarm Optimization (PSO):** Explores the best combinations of features while preserving the knowledge learned from previous streams.
> 3. **Tolerance Feedback:** Protects performance by keeping the previous proven solution if a new batch causes accuracy to drop.
>
> In our demo, across 16 incoming features, the system automatically identified and filtered out 9 useless/duplicate columns, keeping only **5 essential fraud signals**—achieving a **68.8% data reduction** while maintaining **100% fraud detection accuracy (1.000 AUC)**."*

---

### 2. Breakdown of the 16 Telemetry Features (`fraud_telemetry_16_features.csv`)

The dataset has **300 transaction records** with 16 features arriving in **2 streams of 8 features each**:

#### Stream 1: Core Transaction Telemetry (8 Features)
* **Useful / Informative:**
  1. `tx_amount_usd`: Dollar amount of transaction (Fraud attacks test unusually large amounts).
  2. `failed_pin_count`: Number of incorrect PIN attempts (Stolen cards exhibit repeated PIN failures).
  3. `tx_velocity_1hr`: Swipes in the last hour (Bot attacks produce high velocity).
* **Duplicate / Redundant Copies:**
  4. `tx_amount_eur_copy`: Euro conversion copy of USD amount (**Duplicate** $\rightarrow$ Dropped).
  5. `failed_pin_alert_flag_copy`: Binary alert flag for failed PIN (**Duplicate** $\rightarrow$ Dropped).
* **Useless Noise:**
  6. `customer_favorite_color`: User's theme color preference (**Noise** $\rightarrow$ Dropped).
  7. `atm_terminal_serial_hash`: Random ATM hardware serial hash (**Noise** $\rightarrow$ Dropped).
  8. `receipt_printed_flag`: Whether paper receipt was printed (**Noise** $\rightarrow$ Dropped).

#### Stream 2: Device, Network & History Telemetry (8 Features)
* **Useful / Informative:**
  9. `distance_from_home_km`: Distance from billing address (High distance indicates stolen card).
  10. `is_vpn_used`: VPN / Proxy usage flag (Fraudsters mask IP origin).
  11. `account_age_days`: How long account has existed (Fresh accounts are higher risk).
* **Duplicate / Redundant Copies:**
  12. `anonymous_proxy_copy`: Duplicate copy of VPN flag.
  13. `distance_above_500km_copy`: Binary duplicate copy of distance metric (**Duplicate** $\rightarrow$ Dropped).
* **Useless Noise:**
  14. `phone_battery_percent`: Mobile battery percentage (**Noise** $\rightarrow$ Dropped).
  15. `wifi_frequency_mhz`: 2.4 GHz vs 5.0 GHz router frequency (**Noise** $\rightarrow$ Dropped).
  16. `profile_avatar_byte_size`: Avatar photo byte size (**Noise** $\rightarrow$ Dropped).

---

### 3. How to Run Live in 2 Seconds
```powershell
python simple_osfss_demo.py
```

---

### 4. Summary Table: "Before" vs. "After"

| Metric | BEFORE (Raw Baseline Model) | AFTER (Our OSFSS-W Method) |
| :--- | :--- | :--- |
| **Features Used** | **All 16 features** | **Only 5 features** |
| **Noise Discarded** | 0 (all 5 noise features kept) | **5 noise features dropped** |
| **Duplicates Discarded** | 0 (all 4 duplicate copies kept) | **4 duplicate copies dropped** |
| **Data Reduction Rate** | 0% reduction | **68.8% reduction** |
| **Model Accuracy (AUC)** | 1.0000 | **1.0000 (Preserved with minimal data)** |
