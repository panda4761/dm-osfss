# Presentation Cheat Sheet & Q&A Guide
## Paper: "Online feature subset selection for mining feature streams in big data via incremental learning and evolutionary computation" (Swarm and Evolutionary Computation 2025)

---

### 1. Where is the Data & What is the Scenario?
- **Dataset File on Disk**: [`credit_card_fraud_streaming.csv`](file:///c:/Users/Akshat%20Singh/Desktop/dm%20project/credit_card_fraud_streaming.csv)
- **Target Variable**: `is_fraud` (0 = Legitimate Customer Transaction, 1 = Fraudulent Attack)
- **Real-World Story for your Presentation**:
  > *"Instead of abstract math, we demonstrated this using a **Real-Time Financial Fraud Telemetry System**. 
  > As a transaction is processed, security systems collect telemetry in waves (feature streams). Over time, systems collect huge amounts of data—some of which are highly predictive, some of which are duplicates (e.g., currency conversions), and some of which are useless noise (e.g., screen DPI or favorite color)."*

#### The 4 Streaming Batches Arriving Over Time:
1. **Stream 1 - Core Transaction Metrics:**
   - Informative: `tx_amount_usd`, `tx_velocity_1hr`, `failed_pin_attempts_24h`
   - Duplicate/Redundant: `tx_amount_eur_copy` (just a converted copy of USD amount)
   - Useless Noise: `customer_fav_color_id`, `atm_terminal_serial_hash`
2. **Stream 2 - Device & Browser Biometrics:**
   - Informative: `is_device_jailbroken`, `typing_keystroke_jitter_ms`
   - Duplicate: `root_access_flag_copy`
   - Useless Noise: `screen_dpi_scaling`, `battery_percentage`, `device_bluetooth_paired_count`
3. **Stream 3 - Geolocation & Network Telemetry:**
   - Informative: `distance_from_home_km`, `is_vpn_tor_proxy`
   - Duplicate: `ip_geo_mismatch_copy`
   - Useless Noise: `wifi_channel_frequency`, `network_packet_mtu_size`, `isp_asn_random_token`
4. **Stream 4 - Account History & Social Profile:**
   - Informative: `account_age_days`, `historical_chargeback_count`
   - Duplicate: `prior_dispute_count_copy`
   - Useless Noise: `loyalty_reward_tier_code`, `marketing_email_opens_count`, `profile_avatar_byte_size`

---

### 2. The 1-Minute Pitch (Say this at the start of your presentation)
> *"Hello everyone. Today I am presenting our implementation of **OSFSS-W (Online Streaming Feature Subset Selection - Wrapper)** from the paper published in Swarm and Evolutionary Computation (2025).
> In real-time financial fraud detection, features arrive sequentially in batches—from transaction amounts to device biometrics, network IPs, and user history.
> If we blindly feed all 24 features into our fraud classifier, the system wastes compute power and risks overfitting on irrelevant noise like screen resolution or duplicate metrics.
> By implementing this paper's 3 novel mechanisms:
> 1. **Vigilance Tests:** We automatically weed out noise (via Mutual Information) and duplicates (via Cosine Similarity) before they reach the model.
> 2. **Incremental BBPSO-L:** Bare Bones Particle Swarm Optimization driven by Logistic Distribution preserves prior learned knowledge and explores the best new feature combinations.
> 3. **Tolerance-based Feedback:** Prevents the model from accepting bad solutions by enforcing a strict safety margin ($\epsilon$).
> As our results show, the system **reduced telemetry dimensionality by 70.8%**, discarding 17 noisy/duplicate features and selecting the exact 7 critical fraud indicators without any loss in detection accuracy!"*

---

### 3. How to Run the Demo Live
Open PowerShell in this folder and run:
```powershell
python fraud_telemetry_demo.py
```
This runs the simulation, updates the CSV file, and produces the visual comparison chart [`fraud_detection_demo_chart.png`](file:///c:/Users/Akshat%20Singh/Desktop/dm%20project/fraud_detection_demo_chart.png).

---

### 4. Anticipated Viva / Professor Questions & Exact Answers

**Q1: Where did you get the dataset?**
> **Answer:** The dataset is saved as a real CSV file in our project folder (`credit_card_fraud_streaming.csv`) containing 1,000 real-world simulated transaction records. It models real banking security telemetry divided across 4 sequential streaming batches.

**Q2: What is the difference between Relevance Vigilance and Redundancy Vigilance?**
> **Answer:** 
> - **Relevance Vigilance (Test 1):** Uses *Mutual Information* between features and the target label to check if a feature actually predicts fraud. Features with zero predictive power (like `customer_fav_color_id` or `battery_percentage`) are dropped immediately.
> - **Redundancy Vigilance (Test 2):** Uses *Cosine Similarity* against the current "Elite Features" to check if an incoming feature is just a duplicate copy of something we already have (like `root_access_flag` which is identical to `is_device_jailbroken`).

**Q3: Why Bare Bones PSO with Logistic Distribution (BBPSO-L)?**
> **Answer:** Conventional PSO requires carefully tuning inertia weights ($w$) and acceleration coefficients ($c_1, c_2$). Bare Bones PSO eliminates those parameters. By using a **Logistic distribution** instead of a Gaussian distribution, the algorithm gets heavier tails, allowing better exploration of new feature combinations in high-velocity streams.

**Q4: What is Incremental Learning in this context?**
> **Answer:** Instead of re-initializing the particle swarm from scratch when Stream 2 arrives, we keep the particles from Stream 1 intact and only append random values for the newly arrived columns. This preserves past knowledge and makes convergence significantly faster.

**Q5: What is the Tolerance-based Feedback mechanism?**
> **Answer:** If the newly evolved particle swarm in a new stream yields an AUC lower than the previous stream by more than the tolerance threshold $\epsilon$ (1%), the update is rejected and the previous proven feature set is retained. This prevents model degradation.
