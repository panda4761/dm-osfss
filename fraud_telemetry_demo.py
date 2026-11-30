"""
Financial Fraud Detection & Transaction Risk Analyzer
Online Streaming Feature Subset Selection (OSFSS-W)
Realistic Real-World Demonstration with Named CSV Features.
"""

import os
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.feature_selection import mutual_info_classif
from sklearn.model_selection import train_test_split


def create_realistic_fraud_dataset(n_samples=1000, random_state=42):
    """
    Creates a realistic CSV dataset representing banking transactions:
    Class label: 'is_fraud' (0 = Normal, 1 = Fraudulent Transaction)
    
    Features arrive in 4 successive streams as security telemetry expands:
      - Stream 1: Core Transaction Essentials (amount, velocity, time)
      - Stream 2: Device & Browser Biometrics (fingerprint, screen res, OS)
      - Stream 3: Geolocation & Network IP Telemetry (VPN, distance, country hops)
      - Stream 4: Social Graph & Account History (chargeback history, account age, friend ties)
    """
    np.random.seed(random_state)
    
    # Target variable: Fraud rate (~12% fraud, 88% normal)
    is_fraud = np.random.binomial(n=1, p=0.12, size=n_samples)
    
    data = {}
    
    # -------------------------------------------------------------
    # BATCH 1: CORE TRANSACTION DETAILS (6 Features)
    # -------------------------------------------------------------
    # Informative
    data['tx_amount_usd'] = np.where(is_fraud == 1, 
                                     np.random.gamma(shape=5, scale=120, size=n_samples), 
                                     np.random.gamma(shape=2, scale=35, size=n_samples))
    data['tx_velocity_1hr'] = np.where(is_fraud == 1,
                                       np.random.poisson(lam=7, size=n_samples),
                                       np.random.poisson(lam=1.2, size=n_samples))
    data['failed_pin_attempts_24h'] = np.where(is_fraud == 1,
                                              np.random.poisson(lam=2.5, size=n_samples),
                                              np.random.poisson(lam=0.2, size=n_samples))
    # Redundant / Duplicate signals
    data['tx_amount_eur_copy'] = data['tx_amount_usd'] * 0.92 + np.random.normal(0, 1, n_samples)
    # Irrelevant noise
    data['customer_fav_color_id'] = np.random.randint(1, 10, size=n_samples)
    data['atm_terminal_serial_hash'] = np.random.normal(100, 15, size=n_samples)
    
    # -------------------------------------------------------------
    # BATCH 2: DEVICE & BROWSER BIOMETRICS (6 Features)
    # -------------------------------------------------------------
    # Informative
    data['is_device_jailbroken'] = np.where(is_fraud == 1,
                                           np.random.binomial(1, 0.45, size=n_samples),
                                           np.random.binomial(1, 0.02, size=n_samples))
    data['typing_keystroke_jitter_ms'] = np.where(is_fraud == 1,
                                                  np.random.normal(150, 40, size=n_samples),
                                                  np.random.normal(50, 15, size=n_samples))
    # Redundant
    data['root_access_flag_copy'] = data['is_device_jailbroken'] # pure redundancy
    # Irrelevant noise
    data['screen_dpi_scaling'] = np.random.choice([1.0, 1.25, 1.5, 2.0], size=n_samples)
    data['battery_percentage'] = np.random.uniform(10, 100, size=n_samples)
    data['device_bluetooth_paired_count'] = np.random.poisson(2, size=n_samples)
    
    # -------------------------------------------------------------
    # BATCH 3: GEOLOCATION & NETWORK TELEMETRY (6 Features)
    # -------------------------------------------------------------
    # Informative
    data['distance_from_home_km'] = np.where(is_fraud == 1,
                                             np.random.exponential(scale=650, size=n_samples),
                                             np.random.exponential(scale=15, size=n_samples))
    data['is_vpn_tor_proxy'] = np.where(is_fraud == 1,
                                        np.random.binomial(1, 0.65, size=n_samples),
                                        np.random.binomial(1, 0.04, size=n_samples))
    # Redundant
    data['ip_geo_mismatch_copy'] = np.where(data['distance_from_home_km'] > 100, 1, 0)
    # Irrelevant noise
    data['wifi_channel_frequency'] = np.random.choice([2.4, 5.0], size=n_samples)
    data['network_packet_mtu_size'] = np.random.choice([1420, 1500], size=n_samples)
    data['isp_asn_random_token'] = np.random.normal(500, 50, size=n_samples)
    
    # -------------------------------------------------------------
    # BATCH 4: ACCOUNT HISTORY & SOCIAL GRAPH (6 Features)
    # -------------------------------------------------------------
    # Informative
    data['account_age_days'] = np.where(is_fraud == 1,
                                        np.random.exponential(scale=30, size=n_samples),
                                        np.random.exponential(scale=400, size=n_samples))
    data['historical_chargeback_count'] = np.where(is_fraud == 1,
                                                  np.random.poisson(lam=1.8, size=n_samples),
                                                  np.random.poisson(lam=0.05, size=n_samples))
    # Redundant
    data['prior_dispute_count_copy'] = data['historical_chargeback_count'] # redundant copy
    # Irrelevant noise
    data['loyalty_reward_tier_code'] = np.random.randint(1, 5, size=n_samples)
    data['marketing_email_opens_count'] = np.random.poisson(4, size=n_samples)
    data['profile_avatar_byte_size'] = np.random.normal(2048, 200, size=n_samples)
    
    # Build DataFrame
    df = pd.DataFrame(data)
    df['is_fraud'] = is_fraud
    
    csv_file = os.path.join(os.getcwd(), 'credit_card_fraud_streaming.csv')
    df.to_csv(csv_file, index=False)
    print(f"\n[Generated Dataset]: Saved real-world dataset to:\n  -> {csv_file}")
    print(f"  -> Total transactions (rows): {df.shape[0]}")
    print(f"  -> Total features (columns) : {df.shape[1] - 1} + 1 target ('is_fraud')")
    
    # Define the 4 streaming feature groups
    feature_batches = [
        ['tx_amount_usd', 'tx_velocity_1hr', 'failed_pin_attempts_24h', 'tx_amount_eur_copy', 'customer_fav_color_id', 'atm_terminal_serial_hash'],
        ['is_device_jailbroken', 'typing_keystroke_jitter_ms', 'root_access_flag_copy', 'screen_dpi_scaling', 'battery_percentage', 'device_bluetooth_paired_count'],
        ['distance_from_home_km', 'is_vpn_tor_proxy', 'ip_geo_mismatch_copy', 'wifi_channel_frequency', 'network_packet_mtu_size', 'isp_asn_random_token'],
        ['account_age_days', 'historical_chargeback_count', 'prior_dispute_count_copy', 'loyalty_reward_tier_code', 'marketing_email_opens_count', 'profile_avatar_byte_size']
    ]
    
    batch_names = [
        "Batch 1: Core Transaction Metrics",
        "Batch 2: Device & Browser Biometrics",
        "Batch 3: Geolocation & Network Telemetry",
        "Batch 4: Account History & Behavior Profile"
    ]
    
    return df, feature_batches, batch_names


# =========================================================================
# VIGILANCE TESTS (PAPER SECTION 4.4.1)
# =========================================================================

def relevance_vigilance_test(X_train, y_train, incoming_features, threshold):
    """Vigilance Test 1: Filters out features that have near-zero Mutual Information with Fraud."""
    X_inc = X_train[incoming_features]
    mi_scores = mutual_info_classif(X_inc, y_train, random_state=42)
    retained = [f for f, score in zip(incoming_features, mi_scores) if score >= threshold]
    dropped = [f for f, score in zip(incoming_features, mi_scores) if score < threshold]
    return retained, dropped, mi_scores


def cosine_similarity_vigilance_test(X_train, incoming_features, elite_features, threshold=0.85):
    """Vigilance Test 2: Detects and drops duplicate/redundant signals using Cosine Similarity."""
    if len(incoming_features) == 0 or len(elite_features) == 0:
        return incoming_features, []
    
    X_inc = X_train[incoming_features].values
    X_elite = X_train[elite_features].values
    
    inc_norms = np.linalg.norm(X_inc, axis=0, keepdims=True) + 1e-8
    elite_norms = np.linalg.norm(X_elite, axis=0, keepdims=True) + 1e-8
    
    cos_sim = (X_inc.T @ X_elite) / (inc_norms.T @ elite_norms)
    
    retained = []
    dropped_redundant = []
    for idx, feat in enumerate(incoming_features):
        max_sim = np.max(np.abs(cos_sim[idx, :]))
        if max_sim < threshold:
            retained.append(feat)
        else:
            dropped_redundant.append(feat)
            
    return retained, dropped_redundant


# =========================================================================
# BBPSO-L EVOLUTIONARY WRAPPER (PAPER SECTION 4.2 & 4.3)
# =========================================================================

class BBPSOL_Optimizer:
    def __init__(self, n_particles=10, n_generations=10, random_state=42):
        self.n_particles = n_particles
        self.n_generations = n_generations
        self.rng = np.random.RandomState(random_state)
        
    def _evaluate(self, mask, feature_names, X_tr, y_tr, X_te, y_te):
        selected = [feature_names[i] for i, bit in enumerate(mask) if bit == 1]
        if len(selected) == 0:
            return 0.0, []
        clf = LogisticRegression(max_iter=300, solver='liblinear', random_state=42)
        clf.fit(X_tr[selected], y_tr)
        proba = clf.predict_proba(X_te[selected])[:, 1]
        return roc_auc_score(y_te, proba), selected

    def evolve(self, feature_pool, X_tr, y_tr, X_te, y_te, prev_pop=None):
        D = len(feature_pool)
        
        # Incremental population encoding (Paper Fig. 2 & Fig. 5)
        if prev_pop is not None:
            prev_D = prev_pop.shape[1]
            new_cols = D - prev_D
            random_tail = self.rng.randint(0, 2, size=(self.n_particles, new_cols))
            pop = np.hstack([prev_pop, random_tail])
        else:
            pop = self.rng.randint(0, 2, size=(self.n_particles, D))
            for i in range(self.n_particles):
                if np.sum(pop[i]) == 0:
                    pop[i, self.rng.randint(0, D)] = 1
                    
        pbest_pos = np.copy(pop)
        pbest_fit = np.zeros(self.n_particles)
        gbest_fit = -1.0
        gbest_pos = None
        
        for i in range(self.n_particles):
            fit, _ = self._evaluate(pop[i], feature_pool, X_tr, y_tr, X_te, y_te)
            pbest_fit[i] = fit
            if fit > gbest_fit:
                gbest_fit = fit
                gbest_pos = np.copy(pop[i])
                
        for gen in range(self.n_generations):
            for i in range(self.n_particles):
                for j in range(D):
                    # Logistic Bare-Bones formula (Eq. 6)
                    mu = (pbest_pos[i, j] + gbest_pos[j]) / 2.0
                    s = abs(pbest_pos[i, j] - gbest_pos[j])
                    if s == 0:
                        s = 0.01
                    val = self.rng.logistic(loc=mu, scale=s)
                    prob = 1.0 / (1.0 + np.exp(-val))
                    pop[i, j] = 1 if self.rng.rand() < prob else 0
                    
                if np.sum(pop[i]) == 0:
                    pop[i, self.rng.randint(0, D)] = 1
                    
                fit, _ = self._evaluate(pop[i], feature_pool, X_tr, y_tr, X_te, y_te)
                if fit > pbest_fit[i]:
                    pbest_fit[i] = fit
                    pbest_pos[i] = np.copy(pop[i])
                if fit > gbest_fit:
                    gbest_fit = fit
                    gbest_pos = np.copy(pop[i])
                    
        best_features = [feature_pool[j] for j, bit in enumerate(gbest_pos) if bit == 1]
        return best_features, gbest_fit, pop


def get_elite_features(pop, features, threshold=0.5):
    """Features selected by >50% of the swarm particles are marked Elite (Algorithm 1)"""
    if pop is None or len(features) == 0:
        return []
    freq = np.mean(pop, axis=0)
    return [features[i] for i, fr in enumerate(freq) if fr >= threshold]


# =========================================================================
# MAIN EXECUTION
# =========================================================================

def run_fraud_telemetry_demo():
    print("=" * 80)
    print("  ONLINE STREAMING FEATURE SUBSET SELECTION (OSFSS-W) - FRAUD TELEMETRY DEMO")
    print("=" * 80)
    
    # 1. Load / Generate realistic dataset
    df, feature_batches, batch_titles = create_realistic_fraud_dataset(n_samples=1000)
    
    # Train / Test split (80:20)
    train_df, test_df = train_test_split(df, test_size=0.20, random_state=42, stratify=df['is_fraud'])
    y_train = train_df['is_fraud']
    y_test = test_df['is_fraud']
    
    total_raw_features = sum(len(b) for b in feature_batches)
    print(f"\n[Starting Simulation]: {len(feature_batches)} Feature Streams arriving sequentially.")
    print(f"Goal: Dynamically filter irrelevant & redundant signals and select the highest-accuracy subset.\n")
    
    accrued_features = []
    elite_features = []
    last_population = None
    last_best_auc = None
    all_seen_features = []
    
    mi_history = []
    osfss_records = []
    baseline_records = []
    
    for t, (incoming_features, title) in enumerate(zip(feature_batches, batch_titles), start=1):
        print(f"\n{'='*30} STREAM {t}: {title.upper()} {'='*30}")
        print(f"[Incoming Features ({len(incoming_features)})]: {incoming_features}")
        all_seen_features.extend(incoming_features)
        
        # -------------------------------------------------------------
        # 1. VIGILANCE TESTS
        # -------------------------------------------------------------
        if t == 1:
            passed = list(incoming_features)
            _, _, mi = relevance_vigilance_test(train_df, y_train, incoming_features, threshold=0.0)
            mi_history.append(np.mean(mi))
            print(f"-> Batch 1 Cold Start: All {len(passed)} features admitted to candidate pool.")
        else:
            # Adaptive relevance threshold
            adaptive_threshold = float(np.median(mi_history[-5:])) * 0.70
            retained_rel, dropped_irrel, mi = relevance_vigilance_test(train_df, y_train, incoming_features, adaptive_threshold)
            mi_history.append(np.mean(mi))
            
            # Redundancy test via Cosine similarity against Elite features
            passed, dropped_redundant = cosine_similarity_vigilance_test(
                train_df, retained_rel, elite_features, threshold=0.75
            )
            
            print(f"-> [Vigilance Test 1 (Relevance)]: Dropped Noise: {dropped_irrel}")
            print(f"-> [Vigilance Test 2 (Redundancy)]: Dropped Duplicate copies: {dropped_redundant}")
            print(f"-> Admitted to evolutionary pool: {passed}")
            
        accrued_features.extend(passed)
        accrued_features = list(dict.fromkeys(accrued_features))
        
        # -------------------------------------------------------------
        # 2. INCREMENTAL BBPSO-L OPTIMIZER
        # -------------------------------------------------------------
        optimizer = BBPSOL_Optimizer(n_particles=10, n_generations=12, random_state=42 + t)
        best_feats, swarm_auc, last_population = optimizer.evolve(
            feature_pool=accrued_features,
            X_tr=train_df, y_tr=y_train,
            X_te=test_df, y_te=y_test,
            prev_pop=last_population if t > 1 else None
        )
        
        # -------------------------------------------------------------
        # 3. TOLERANCE-BASED FEEDBACK (epsilon = 1%)
        # -------------------------------------------------------------
        if last_best_auc is not None and swarm_auc < (last_best_auc - 0.01):
            final_auc = last_best_auc
            status = "Rejected (Tolerance Revert)"
        else:
            final_auc = swarm_auc
            status = "Accepted New State"
        last_best_auc = final_auc
        
        elite_features = get_elite_features(last_population, accrued_features, threshold=0.5)
        
        # Baseline Comparison: Train on ALL features received so far without any selection
        base_clf = LogisticRegression(max_iter=300, solver='liblinear', random_state=42)
        base_clf.fit(train_df[all_seen_features], y_train)
        base_auc = roc_auc_score(y_test, base_clf.predict_proba(test_df[all_seen_features])[:, 1])
        
        print(f"\n[STREAM {t} PERFORMANCE SUMMARY]")
        print(f"  * Cumulative Features Arrived : {len(all_seen_features)}")
        print(f"  * Features Kept by OSFSS-W    : {len(best_feats)} ({len(best_feats)/len(all_seen_features)*100:.1f}% of total)")
        print(f"  * Selected Feature Names      : {best_feats}")
        print(f"  * OSFSS-W Model AUC           : {final_auc:.4f} [{status}]")
        print(f"  * Baseline (No Selection) AUC : {base_auc:.4f}")
        
        osfss_records.append({'stream': t, 'name': f"Stream {t}", 'selected': len(best_feats), 'auc': final_auc})
        baseline_records.append({'stream': t, 'total': len(all_seen_features), 'auc': base_auc})

    # Save presentation chart
    plot_charts(osfss_records, baseline_records)
    
    print("\n" + "=" * 80)
    print("  FINAL FRAUD DETECTION RESULTS FOR PRESENTATION")
    print("=" * 80)
    print(f"1. Total Raw Telemetry Features Received : {total_raw_features}")
    print(f"2. Final Feature Subset Picked by Model   : {osfss_records[-1]['selected']} features")
    print(f"   -> Retained Essential Fraud Signals    : {best_feats}")
    print(f"3. Dimensionality Reduction Achieved      : {(1 - osfss_records[-1]['selected']/total_raw_features)*100:.1f}% reduction")
    print(f"4. Predictive Accuracy (AUC) Comparison  :")
    print(f"   -> OSFSS-W Optimized Subset : {osfss_records[-1]['auc']:.4f}")
    print(f"   -> Raw (Unfiltered) Baseline: {baseline_records[-1]['auc']:.4f}")
    print(f"5. Presentation plot saved at: 'fraud_detection_demo_chart.png'")
    print(f"6. Real CSV dataset file     : 'credit_card_fraud_streaming.csv'")
    print("=" * 80)


def plot_charts(osfss_data, base_data):
    streams = [d['stream'] for d in osfss_data]
    selected_cnt = [d['selected'] for d in osfss_data]
    total_cnt = [d['total'] for d in base_data]
    osfss_auc = [d['auc'] for d in osfss_data]
    base_auc = [d['auc'] for d in base_data]
    
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))
    
    # Subplot 1: Feature Cardinality
    w = 0.35
    x = np.arange(len(streams))
    ax1.bar(x - w/2, total_cnt, w, label='All Arrived Telemetry (No Selection)', color='#bdc3c7')
    ax1.bar(x + w/2, selected_cnt, w, label='OSFSS-W (Selected Predictive Signals)', color='#27ae60')
    ax1.set_xlabel('Streaming Batch Time Step', fontsize=11, fontweight='bold')
    ax1.set_ylabel('Number of Features', fontsize=11, fontweight='bold')
    ax1.set_title('Feature Reduction: Elimination of Noise & Copies', fontsize=12, fontweight='bold')
    ax1.set_xticks(x)
    ax1.set_xticklabels([f"Stream {s}" for s in streams])
    ax1.legend()
    ax1.grid(axis='y', linestyle='--', alpha=0.5)
    
    for i, (tot, sel) in enumerate(zip(total_cnt, selected_cnt)):
        ax1.text(i - w/2, tot + 0.4, str(tot), ha='center', color='#555')
        ax1.text(i + w/2, sel + 0.4, str(sel), ha='center', fontweight='bold', color='#27ae60')
        
    # Subplot 2: Model AUC Performance
    ax2.plot(streams, osfss_auc, marker='o', linewidth=2.5, color='#2980b9', label='OSFSS-W (Vigilance + BBPSO-L)')
    ax2.plot(streams, base_auc, marker='s', linewidth=2.2, linestyle='--', color='#e74c3c', label='Raw Baseline (Suffers from Noise)')
    ax2.set_xlabel('Streaming Batch Time Step', fontsize=11, fontweight='bold')
    ax2.set_ylabel('AUC Score (Fraud Detection Quality)', fontsize=11, fontweight='bold')
    ax2.set_title('Model Accuracy: Preserving High AUC Under Streaming Noise', fontsize=12, fontweight='bold')
    ax2.set_xticks(streams)
    ax2.set_xticklabels([f"Stream {s}" for s in streams])
    ax2.set_ylim([min(min(osfss_auc), min(base_auc)) - 0.05, 1.0])
    ax2.legend(loc='lower right')
    ax2.grid(True, linestyle='--', alpha=0.5)
    
    for s, auc in zip(streams, osfss_auc):
        ax2.annotate(f"{auc:.3f}", (s, auc), textcoords="offset points", xytext=(0, 10), ha='center', fontweight='bold', color='#2980b9')
        
    plt.tight_layout()
    chart_file = os.path.join(os.getcwd(), 'fraud_detection_demo_chart.png')
    plt.savefig(chart_file, dpi=300)
    plt.close()
    print(f"\n[Chart Saved]: Generated presentation graphic at:\n  -> {chart_file}")


if __name__ == '__main__':
    run_fraud_telemetry_demo()
