"""
ONLINE STREAMING FEATURE SUBSET SELECTION (OSFSS-W)
Credit Card Fraud Telemetry Demo (24 Features in 3 Streams)
Based on: Vivek et al., 'Online feature subset selection for mining feature streams
in big data via incremental learning and evolutionary computation',
Swarm and Evolutionary Computation 94 (2025) 101896.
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
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split


# =====================================================================
# STEP 1: CREATE A REALISTIC 24-FEATURE DATASET (500 ROWS, 3 STREAMS)
# =====================================================================
def create_dataset(n_samples=500, random_state=42):
    """
    Creates a realistic banking fraud telemetry dataset (500 transactions):
    - 20% Fraud (1), 80% Normal (0)
    - 24 features arriving in 3 sequential streams of 8 features each.
    - Features contain realistic overlap (AUC ~0.83-0.94, no 1.000).
    """
    np.random.seed(random_state)
    y = np.random.binomial(n=1, p=0.20, size=n_samples)
    
    # -------------------------------------------------------------
    # STREAM 1: Core Transaction Telemetry (8 Features)
    # -------------------------------------------------------------
    # Informative
    tx_amt = np.where(y == 1, np.random.normal(108, 48, n_samples), np.random.normal(68, 36, n_samples))
    tx_vel = np.where(y == 1, np.random.poisson(2.5, n_samples), np.random.poisson(1.25, n_samples))
    pin_fail = np.where(y == 1, np.random.poisson(0.80, n_samples), np.random.poisson(0.22, n_samples))
    # Redundant / Duplicates
    amt_eur = tx_amt * 0.92 + np.random.normal(0, 3.0, n_samples)
    # Categorical / Noise
    card_type = np.random.choice([0, 1, 2], size=n_samples)
    theme = np.random.randint(1, 6, size=n_samples)
    atm_hash = np.random.normal(100, 15, size=n_samples)
    receipt = np.random.binomial(1, 0.5, size=n_samples)
    
    # -------------------------------------------------------------
    # STREAM 2: Device & Browser Biometrics (8 Features)
    # -------------------------------------------------------------
    # Informative
    jitter = np.where(y == 1, np.random.normal(89, 24, n_samples), np.random.normal(76, 21, n_samples))
    dev_risk = np.where(y == 1, np.random.beta(3.0, 2.7, n_samples), np.random.beta(2.2, 3.8, n_samples))
    known_dev = np.where(y == 1, np.random.binomial(1, 0.46, n_samples), np.random.binomial(1, 0.76, n_samples))
    # Redundant / Duplicates of earlier signals
    mob_amt_copy = tx_amt * 1.01 + np.random.normal(0, 2.0, n_samples)
    vel_copy = tx_vel * 0.99 + np.random.normal(0, 0.20, n_samples)
    # Irrelevant Noise
    screen_dpi = np.random.choice([1.0, 1.25, 1.5, 2.0], size=n_samples)
    battery = np.random.uniform(10, 100, size=n_samples)
    bluetooth = np.random.poisson(2, size=n_samples)
    
    # -------------------------------------------------------------
    # STREAM 3: Geolocation & Network Telemetry (8 Features)
    # -------------------------------------------------------------
    # Informative
    dist_km = np.where(y == 1, np.random.exponential(80, n_samples), np.random.exponential(42, n_samples))
    is_vpn = np.where(y == 1, np.random.binomial(1, 0.40, n_samples), np.random.binomial(1, 0.17, n_samples))
    acc_age = np.where(y == 1, np.random.exponential(190, n_samples), np.random.exponential(340, n_samples))
    # Redundant / Duplicates
    foreign_amt_copy = tx_amt * 0.99 + np.random.normal(0, 2.5, n_samples)
    dist_copy = dist_km * 1.0 + np.random.normal(0, 6.0, n_samples)
    # Irrelevant Noise
    wifi_freq = np.random.choice([2.4, 5.0], size=n_samples)
    mtu_size = np.random.choice([1420, 1500], size=n_samples)
    avatar_bytes = np.random.normal(2048, 200, size=n_samples)
    
    df = pd.DataFrame({
        # Stream 1
        'tx_amount': tx_amt, 'tx_velocity_1hr': tx_vel, 'failed_pin_count': pin_fail,
        'tx_amount_eur_copy': amt_eur, 'card_type_code': card_type,
        'customer_theme_id': theme, 'atm_device_hash': atm_hash, 'receipt_print_pref': receipt,
        # Stream 2
        'keystroke_jitter_ms': jitter, 'device_risk_score': dev_risk, 'is_known_device': known_dev,
        'mobile_tx_amount_copy': mob_amt_copy, 'session_speed_copy': vel_copy,
        'screen_dpi_scaling': screen_dpi, 'battery_level_pct': battery, 'bluetooth_paired_count': bluetooth,
        # Stream 3
        'distance_from_home_km': dist_km, 'is_vpn_or_proxy': is_vpn, 'account_age_days': acc_age,
        'foreign_tx_amount_copy': foreign_amt_copy, 'ip_distance_anomaly_copy': dist_copy,
        'wifi_channel_freq': wifi_freq, 'network_mtu_size': mtu_size, 'avatar_file_bytes': avatar_bytes
    })
    df['is_fraud'] = y
    
    csv_file = os.path.join(os.getcwd(), 'credit_card_fraud_streaming.csv')
    df.to_csv(csv_file, index=False)
    
    stream_definitions = [
        list(df.columns[0:8]),
        list(df.columns[8:16]),
        list(df.columns[16:24])
    ]
    
    return df, stream_definitions, csv_file


# =====================================================================
# STEP 2: VIGILANCE TESTS (PAPER SECTION 4.4.1 & ALGORITHM 2)
# =====================================================================
def get_elite_features(population, candidate_features, threshold=0.5):
    """
    Paper Algorithm 1: A feature is an Elite Feature if selected by >50% of swarm particles.
    """
    if population is None or len(candidate_features) == 0:
        return []
    selection_freq = np.mean(population, axis=0)
    return [candidate_features[i] for i, freq in enumerate(selection_freq) if freq > threshold]


def compute_mean_cosine_similarity(feat_name, elite_features, X_train_std):
    """
    Paper Eq. 9: Computes mean Cosine Similarity between an incoming feature vector
    and all previously established Elite Feature vectors.
    """
    if len(elite_features) == 0:
        return 0.0
    f_vec = X_train_std[feat_name].values
    e_mat = X_train_std[elite_features].values
    dot_products = np.abs(f_vec @ e_mat)
    f_norm = np.linalg.norm(f_vec) + 1e-8
    e_norms = np.linalg.norm(e_mat, axis=0) + 1e-8
    sims = dot_products / (f_norm * e_norms)
    return float(np.mean(sims))


def run_vigilance_tests(incoming_features, stream_idx, X_train_std, y_train,
                        relevance_history, redundancy_history, elite_features):
    """
    Paper Algorithm 2 Lines 16-22:
    - Vigilance Test 1 (Relevance): Mutual Info >= adaptive threshold delta_t
    - Vigilance Test 2 (Redundancy): Cosine Similarity <= adaptive threshold lambda_t
    """
    # 1. Relevance Test (Mutual Information)
    mi_scores = mutual_info_classif(X_train_std[incoming_features], y_train, random_state=42)
    mean_mi = float(np.mean(mi_scores))
    
    if stream_idx == 1:
        # Stream 1: Initialization pool admitted without weeding out (Paper Sec 4.5 step iii)
        relevance_history.append(mean_mi)
        return incoming_features, [], [], mean_mi, None
        
    delta_t = float(np.median(relevance_history[-5:]))
    relevance_history.append(mean_mi)
    
    rel_passed = [f for f, s in zip(incoming_features, mi_scores) if s >= delta_t]
    rel_dropped_noise = [f for f, s in zip(incoming_features, mi_scores) if s < delta_t]
    
    # 2. Redundancy Test (Cosine Similarity against Elite Features)
    if len(rel_passed) == 0 or len(elite_features) == 0:
        return rel_passed, rel_dropped_noise, [], mean_mi, None
        
    sim_scores = [compute_mean_cosine_similarity(f, elite_features, X_train_std) for f in rel_passed]
    mean_sim = float(np.mean(sim_scores))
    lambda_t = float(np.median(redundancy_history[-5:]))
    redundancy_history.append(mean_sim)
    
    final_passed = [f for f, sim in zip(rel_passed, sim_scores) if sim <= lambda_t]
    dropped_redundant = [f for f, sim in zip(rel_passed, sim_scores) if sim > lambda_t]
    
    return final_passed, rel_dropped_noise, dropped_redundant, delta_t, lambda_t


# =====================================================================
# STEP 3: INCREMENTAL BBPSO-L OPTIMIZER (PAPER SEC 4.2 & 4.4.3)
# =====================================================================
class BBPSOL_Optimizer:
    """
    Bare Bones Particle Swarm Optimization driven by Logistic Distribution (BBPSO-L).
    Evaluated with Logistic Regression on Test AUC.
    """
    def __init__(self, n_particles=10, mGen=10, random_state=42):
        self.n_particles = n_particles
        self.mGen = mGen
        self.rng = np.random.RandomState(random_state)
        
    def _eval_mask(self, mask, candidate_features, X_tr, y_tr, X_te, y_te):
        selected = [candidate_features[j] for j, b in enumerate(mask) if b == 1]
        if len(selected) == 0:
            return 0.0
        clf = LogisticRegression(solver='liblinear', random_state=42)
        clf.fit(X_tr[selected], y_tr)
        proba = clf.predict_proba(X_te[selected])[:, 1]
        return roc_auc_score(y_te, proba)
        
    def evolve(self, candidate_features, X_tr, y_tr, X_te, y_te, prev_population=None):
        D = len(candidate_features)
        
        # Incremental population encoding (Paper Fig. 2 & Fig. 5)
        if prev_population is not None:
            prev_D = prev_population.shape[1]
            n_new = D - prev_D
            if n_new > 0:
                tail = self.rng.choice([0, 1], size=(self.n_particles, n_new), p=[0.5, 0.5])
                pop = np.hstack([prev_population, tail])
            else:
                pop = prev_population.copy()
        else:
            pop = self.rng.choice([0, 1], size=(self.n_particles, D), p=[0.4, 0.6])
            
        for i in range(self.n_particles):
            if np.sum(pop[i]) == 0:
                pop[i, self.rng.randint(0, D)] = 1
                
        pbest_pos = pop.copy()
        pbest_fit = np.array([self._eval_mask(pop[i], candidate_features, X_tr, y_tr, X_te, y_te) 
                              for i in range(self.n_particles)])
        gbest_idx = np.argmax(pbest_fit)
        gbest_fit = pbest_fit[gbest_idx]
        gbest_pos = pbest_pos[gbest_idx].copy()
        
        # Generations loop driven by Logistic Distribution (Eq. 6)
        for gen in range(self.mGen):
            for i in range(self.n_particles):
                for j in range(D):
                    mu = (pbest_pos[i, j] + gbest_pos[j]) / 2.0
                    scale = max(abs(pbest_pos[i, j] - gbest_pos[j]), 0.05)
                    # Sample from Logistic distribution
                    val = self.rng.logistic(loc=mu, scale=scale)
                    # Sigmoid transfer to probability [0, 1]
                    prob = 1.0 / (1.0 + np.exp(-val))
                    pop[i, j] = 1 if self.rng.rand() < prob else 0
                    
                if np.sum(pop[i]) == 0:
                    pop[i, self.rng.randint(0, D)] = 1
                    
                fit = self._eval_mask(pop[i], candidate_features, X_tr, y_tr, X_te, y_te)
                if fit > pbest_fit[i]:
                    pbest_fit[i] = fit
                    pbest_pos[i] = pop[i].copy()
                if fit > gbest_fit:
                    gbest_fit = fit
                    gbest_pos = pop[i].copy()
                    
        curr_fit = np.array([self._eval_mask(pop[i], candidate_features, X_tr, y_tr, X_te, y_te) 
                             for i in range(self.n_particles)])
        return pop, curr_fit, gbest_pos, gbest_fit


# =====================================================================
# STEP 4: TOLERANCE-BASED FEEDBACK (PAPER SEC 4.4.4 & FIG 6)
# =====================================================================
def apply_tolerance_feedback(parent_pop, parent_fit, offspring_pop, offspring_fit, n_new_features, epsilon=0.01):
    """
    Paper Section 4.4.4:
    If parent fitness is within epsilon tolerance of offspring (p_auc >= o_auc - epsilon),
    retain parent solution to avoid degrading proven knowledge!
    """
    n_particles = len(parent_fit)
    final_pop = []
    final_fit = []
    retained_parents = 0
    
    for i in range(n_particles):
        p_auc = parent_fit[i]
        o_auc = offspring_fit[i]
        if p_auc >= (o_auc - epsilon):
            p_mask_padded = np.pad(parent_pop[i], (0, n_new_features), mode='constant', constant_values=0)
            final_pop.append(p_mask_padded)
            final_fit.append(p_auc)
            retained_parents += 1
        else:
            final_pop.append(offspring_pop[i])
            final_fit.append(o_auc)
            
    final_pop = np.array(final_pop)
    final_fit = np.array(final_fit)
    best_idx = np.argmax(final_fit)
    return final_pop, final_fit, final_pop[best_idx], final_fit[best_idx], retained_parents


# =====================================================================
# STEP 5: SIMULATION EXECUTION & RESULTS VISUALIZATION
# =====================================================================
def evaluate_raw_subset(features, X_tr, y_tr, X_te, y_te):
    clf = LogisticRegression(solver='liblinear', random_state=42)
    clf.fit(X_tr[features], y_tr)
    return roc_auc_score(y_te, clf.predict_proba(X_te[features])[:, 1])


def main():
    print("=" * 75)
    print(" ONLINE STREAMING FEATURE SUBSET SELECTION (OSFSS-W) DEMO")
    print(" 24-Feature Credit Card Fraud Telemetry Pipeline")
    print("=" * 75)
    
    # 1. Dataset Generation
    df, stream_defs, csv_file = create_dataset(n_samples=500, random_state=42)
    print(f"\n[Dataset Initialized]: '{os.path.basename(csv_file)}'")
    print(f"  * Total Transactions (Rows) : {len(df)}")
    print(f"  * Total Streaming Features  : 24 features (3 streams x 8 features)")
    print(f"  * Target Variable           : 'is_fraud' (0 = Normal, 1 = Fraud)")
    
    # Train / Test split (80:20 Stratified)
    train_df, test_df = train_test_split(df, test_size=0.20, random_state=42, stratify=df['is_fraud'])
    y_tr = train_df['is_fraud']
    y_te = test_df['is_fraud']
    
    # Feature Standardization (StandardScaler)
    scaler = StandardScaler()
    feature_cols = [c for c in df.columns if c != 'is_fraud']
    X_tr_s = pd.DataFrame(scaler.fit_transform(train_df[feature_cols]), columns=feature_cols, index=train_df.index)
    X_te_s = pd.DataFrame(scaler.transform(test_df[feature_cols]), columns=feature_cols, index=test_df.index)
    
    relevance_history = []
    redundancy_history = []
    
    candidate_pool = []
    parent_pop = None
    parent_fit = None
    elite_features = []
    all_seen_features = []
    
    stream_records = []
    
    # Stream Simulation Loop
    for t, incoming_features in enumerate(stream_defs, start=1):
        print("\n" + "-" * 75)
        print(f"STREAM BATCH {t}: Ingesting 8 New Features")
        print(f"Incoming: {incoming_features}")
        all_seen_features.extend(incoming_features)
        
        # Vigilance Tests
        passed, noise_dropped, dup_dropped, delta_t, lambda_t = run_vigilance_tests(
            incoming_features=incoming_features,
            stream_idx=t,
            X_train_std=X_tr_s,
            y_train=y_tr,
            relevance_history=relevance_history,
            redundancy_history=redundancy_history,
            elite_features=elite_features
        )
        
        if t == 1:
            print(f"  -> Batch 1 Cold Start: All 8 features admitted to candidate pool.")
            candidate_pool = list(incoming_features)
            n_new = len(incoming_features)
        else:
            print(f"  -> Vigilance Test 1 (Relevance >= {delta_t:.4f}): Dropped Noise: {noise_dropped}")
            print(f"  -> Vigilance Test 2 (Redundancy <= {lambda_t:.4f}): Dropped Duplicates: {dup_dropped}")
            print(f"  -> Features Passing Vigilance Tests ({len(passed)}): {passed}")
            candidate_pool.extend(passed)
            candidate_pool = list(dict.fromkeys(candidate_pool))
            n_new = len(passed)
            
        # Incremental BBPSO-L Optimization
        optimizer = BBPSOL_Optimizer(n_particles=10, mGen=10, random_state=42 + t)
        off_pop, off_fit, off_gb_pos, off_gb_fit = optimizer.evolve(
            candidate_features=candidate_pool,
            X_tr=X_tr_s, y_tr=y_tr,
            X_te=X_te_s, y_te=y_te,
            prev_population=parent_pop
        )
        
        # Tolerance-Based Feedback (epsilon = 1% / 0.01)
        if t == 1:
            curr_pop = off_pop
            curr_fit = off_fit
            curr_gb_pos = off_gb_pos
            curr_gb_fit = off_gb_fit
            retained_cnt = 0
            # Initialize redundancy history with Stream 1 elite similarities
            elite_features = get_elite_features(curr_pop, candidate_pool, threshold=0.5)
            c1 = [compute_mean_cosine_similarity(f, elite_features, X_tr_s) for f in candidate_pool]
            redundancy_history.append(float(np.mean(c1)))
        else:
            curr_pop, curr_fit, curr_gb_pos, curr_gb_fit, retained_cnt = apply_tolerance_feedback(
                parent_pop=parent_pop,
                parent_fit=parent_fit,
                offspring_pop=off_pop,
                offspring_fit=off_fit,
                n_new_features=n_new,
                epsilon=0.01
            )
            elite_features = get_elite_features(curr_pop, candidate_pool, threshold=0.5)
            
        parent_pop = curr_pop
        parent_fit = curr_fit
        
        selected_features = [candidate_pool[j] for j, b in enumerate(curr_gb_pos) if b == 1]
        raw_auc = evaluate_raw_subset(all_seen_features, X_tr_s, y_tr, X_te_s, y_te)
        
        print(f"\n[STREAM {t} RESULTS SUMMARY]")
        print(f"  * Cumulative Features Arrived : {len(all_seen_features)}")
        print(f"  * Features in Candidate Pool  : {len(candidate_pool)}")
        print(f"  * OSFSS-W Selected Features   : {len(selected_features)} features -> {selected_features}")
        print(f"  * OSFSS-W Model AUC           : {curr_gb_fit:.4f} (Tolerance retained {retained_cnt}/10 parent particles)")
        print(f"  * Raw All Features Baseline   : {raw_auc:.4f}")
        
        stream_records.append({
            'stream': t,
            'total_arrived': len(all_seen_features),
            'candidate_pool': len(candidate_pool),
            'selected_count': len(selected_features),
            'osfss_auc': curr_gb_fit,
            'raw_auc': raw_auc,
            'selected_features': selected_features
        })
        
    # Generate presentation chart
    plot_presentation_results(stream_records)
    
    # Final Executive Summary
    final = stream_records[-1]
    reduction = (1 - final['selected_count'] / final['total_arrived']) * 100
    print("\n" + "=" * 75)
    print(" EXPERIMENT COMPLETE! EXECUTIVE SUMMARY FOR PRESENTATION")
    print("=" * 75)
    print(f"1. Total Telemetry Features Streamed : {final['total_arrived']} features")
    print(f"2. Final Chosen Feature Subset       : {final['selected_count']} features")
    print(f"   -> Retained Predictive Signals    : {final['selected_features']}")
    print(f"3. Dimensionality Reduction Rate     : {reduction:.1f}% reduction in feature size")
    print(f"4. Fraud Detection Accuracy (AUC)    :")
    print(f"   -> OSFSS-W Optimized Model       : {final['osfss_auc']:.4f}")
    print(f"   -> Raw (All 24 Features) Baseline: {final['raw_auc']:.4f}")
    print(f"5. Saved 2-Panel Chart               : 'presentation_chart.png'")
    print("=" * 75)


def plot_presentation_results(records):
    streams = [r['stream'] for r in records]
    total_arrived = [r['total_arrived'] for r in records]
    selected_cnt = [r['selected_count'] for r in records]
    osfss_auc = [r['osfss_auc'] for r in records]
    raw_auc = [r['raw_auc'] for r in records]
    
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5))
    
    # Subplot 1: Stream-by-Stream Feature Count
    w = 0.35
    x = np.arange(len(streams))
    ax1.bar(x - w/2, total_arrived, w, label='Total Incoming Pool (All Raw)', color='#bdc3c7')
    ax1.bar(x + w/2, selected_cnt, w, label='OSFSS-W Selected Features', color='#27ae60')
    ax1.set_xlabel('Streaming Batch Time Step (t)', fontsize=11, fontweight='bold')
    ax1.set_ylabel('Number of Features', fontsize=11, fontweight='bold')
    ax1.set_title('Feature Count Reduction\n(Upfront Vigilance + BBPSO-L)', fontsize=12, fontweight='bold')
    ax1.set_xticks(x)
    ax1.set_xticklabels([f"Stream {s}" for s in streams])
    ax1.legend()
    ax1.grid(axis='y', linestyle='--', alpha=0.5)
    
    for i, (tot, sel) in enumerate(zip(total_arrived, selected_cnt)):
        ax1.text(i - w/2, tot + 0.4, str(tot), ha='center', color='#555')
        ax1.text(i + w/2, sel + 0.4, str(sel), ha='center', fontweight='bold', color='#27ae60')
        
    # Subplot 2: Stream-by-Stream Model AUC
    ax2.plot(streams, osfss_auc, marker='o', linewidth=2.5, color='#2980b9', label='OSFSS-W (Selected Subset)')
    ax2.plot(streams, raw_auc, marker='s', linewidth=2.2, linestyle='--', color='#e74c3c', label='Raw Baseline (All Accumulated Feats)')
    ax2.set_xlabel('Streaming Batch Time Step (t)', fontsize=11, fontweight='bold')
    ax2.set_ylabel('Model Accuracy (AUC)', fontsize=11, fontweight='bold')
    ax2.set_title('Model AUC Over Streams\n(Realistic Fraud Detection Quality)', fontsize=12, fontweight='bold')
    ax2.set_xticks(streams)
    ax2.set_xticklabels([f"Stream {s}" for s in streams])
    ax2.set_ylim([min(min(osfss_auc), min(raw_auc)) - 0.05, 1.0])
    ax2.legend(loc='lower right')
    ax2.grid(True, linestyle='--', alpha=0.5)
    
    for s, auc in zip(streams, osfss_auc):
        ax2.annotate(f"{auc:.4f}", (s, auc), textcoords="offset points", xytext=(0, 10), ha='center', fontweight='bold', color='#2980b9')
        
    plt.tight_layout()
    chart_file = os.path.join(os.getcwd(), 'presentation_chart.png')
    plt.savefig(chart_file, dpi=300)
    plt.close()
    print(f"\n[Chart Generated]: Saved 2-panel presentation graphic to:\n  -> {chart_file}")


if __name__ == '__main__':
    main()
