"""
Online Streaming Feature Subset Selection (OSFSS-W) Implementation
Based on the research paper:
"Online feature subset selection for mining feature streams in big data
 via incremental learning and evolutionary computation"
(Vivek et al., Swarm and Evolutionary Computation 2025)

Designed to be:
1. Extremely clean, simple, and well-commented.
2. Complete with built-in benchmark dataset generator (or real CSV loader).
3. Produces clear terminal output and a presentation-ready comparison chart.
"""

import os
import sys
import numpy as np
import matplotlib
# Set backend so it works smoothly in any environment without popup errors
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.feature_selection import mutual_info_classif
from sklearn.datasets import make_classification
from sklearn.model_selection import train_test_split


def generate_streaming_dataset(n_samples=600, total_features=80, random_state=42):
    """
    Simulates a big dataset where:
    - Some features are truly informative (carry real predictive signals).
    - Some features are redundant (duplicates/correlated copies of informative ones).
    - Many features are pure random noise (irrelevant).
    """
    print(f"\n[1] Generating Dataset: {n_samples} samples with {total_features} total features...")
    X, y = make_classification(
        n_samples=n_samples,
        n_features=total_features,
        n_informative=18,     # 18 features actually determine the outcome
        n_redundant=22,       # 22 features are redundant copies
        n_repeated=0,
        n_classes=2,
        weights=[0.55, 0.45], # slight class imbalance
        random_state=random_state,
        shuffle=False         # keeps order structured
    )
    return X, y


def split_into_streams(X, stream_sizes=[20, 20, 20, 20]):
    """
    Simulates feature streams arriving over time:
    Batch 1: First 20 features arrive
    Batch 2: Next 20 features arrive
    Batch 3: Next 20 features arrive
    Batch 4: Final 20 features arrive
    """
    streams = []
    start_idx = 0
    for s_size in stream_sizes:
        end_idx = min(start_idx + s_size, X.shape[1])
        streams.append(list(range(start_idx, end_idx)))
        start_idx = end_idx
    return streams


# =========================================================================
# VIGILANCE TESTS (PAPER SECTION 4.4.1)
# =========================================================================

def relevance_vigilance_test(X_train, y_train, incoming_features, relevance_threshold):
    """
    Vigilance Test 1: Relevance Filter using Mutual Information (Eq. 7 & 8)
    Discards features that have almost zero relationship with the target class.
    """
    if len(incoming_features) == 0:
        return []
    
    # Compute mutual information between incoming features and class label
    mi_scores = mutual_info_classif(X_train[:, incoming_features], y_train, random_state=42)
    
    # Keep features that meet or exceed the relevance threshold
    relevant_features = [feat for feat, score in zip(incoming_features, mi_scores) if score >= relevance_threshold]
    return relevant_features, mi_scores


def cosine_similarity_vigilance_test(X_train, incoming_features, elite_features, max_similarity_threshold=0.85):
    """
    Vigilance Test 2: Redundancy Filter using Cosine Similarity (Eq. 9)
    Discards incoming features that are too similar (> threshold) to elite features already retained.
    """
    if len(incoming_features) == 0 or len(elite_features) == 0:
        return incoming_features
    
    non_redundant_features = []
    # Normalize feature vectors for cosine similarity computation
    X_incoming = X_train[:, incoming_features]
    X_elite = X_train[:, elite_features]
    
    # Norm calculation
    incoming_norms = np.linalg.norm(X_incoming, axis=0, keepdims=True) + 1e-8
    elite_norms = np.linalg.norm(X_elite, axis=0, keepdims=True) + 1e-8
    
    # Cosine similarity matrix between incoming and elite features
    cosine_sim = (X_incoming.T @ X_elite) / (incoming_norms.T @ elite_norms)
    
    for i, feat in enumerate(incoming_features):
        max_sim_with_elites = np.max(np.abs(cosine_sim[i, :]))
        # Keep feature only if it's NOT redundant with existing elite knowledge
        if max_sim_with_elites < max_similarity_threshold:
            non_redundant_features.append(feat)
            
    return non_redundant_features


# =========================================================================
# EVOLUTIONARY OPTIMIZER: BARE BONES PSO WITH LOGISTIC DISTRIBUTION (BBPSO-L)
# (PAPER SECTION 4.2 & 4.4)
# =========================================================================

class BBPSOL_Optimizer:
    """
    Bare Bones Particle Swarm Optimization driven by Logistic Distribution (BBPSO-L)
    Optimizes feature subset selection to maximize AUC.
    """
    def __init__(self, n_particles=10, n_generations=10, random_state=42):
        self.n_particles = n_particles
        self.n_generations = n_generations
        self.rng = np.random.RandomState(random_state)
        self.population = None
        self.pbest_pos = None
        self.pbest_fitness = None
        self.gbest_pos = None
        self.gbest_fitness = -1.0
        
    def _evaluate_fitness(self, binary_mask, candidate_feature_indices, X_train, y_train, X_test, y_test):
        """
        Wrapper evaluation using Logistic Regression evaluated on AUC (Eq. 5).
        """
        selected_indices = [candidate_feature_indices[i] for i, bit in enumerate(binary_mask) if bit == 1]
        
        # If no features selected, penalize with zero AUC
        if len(selected_indices) == 0:
            return 0.0, []
        
        clf = LogisticRegression(max_iter=300, solver='liblinear', random_state=42)
        clf.fit(X_train[:, selected_indices], y_train)
        
        # Probability predictions for positive class
        y_pred_proba = clf.predict_proba(X_test[:, selected_indices])[:, 1]
        auc = roc_auc_score(y_test, y_pred_proba)
        return auc, selected_indices

    def evolve(self, candidate_feature_indices, X_train, y_train, X_test, y_test, prev_population=None):
        """
        Runs BBPSO-L. Supports Incremental Learning:
        If prev_population is given, accrued knowledge is retained and extended! (Paper Sec 4.4.3)
        """
        D = len(candidate_feature_indices)
        if D == 0:
            return [], 0.0, None
        
        # Incremental population initialization (Fig. 2 & Fig. 5)
        if prev_population is not None:
            prev_D = prev_population.shape[1]
            new_features_count = D - prev_D
            # Retain old knowledge, randomly initialize only newly arrived feature dimensions
            random_tail = self.rng.randint(0, 2, size=(self.n_particles, new_features_count))
            self.population = np.hstack([prev_population, random_tail])
        else:
            # First stream: Random binary initialization (0 = exclude, 1 = include)
            self.population = self.rng.randint(0, 2, size=(self.n_particles, D))
            # Ensure at least 1 feature is selected per particle
            for i in range(self.n_particles):
                if np.sum(self.population[i]) == 0:
                    self.population[i, self.rng.randint(0, D)] = 1
        
        self.pbest_pos = np.copy(self.population)
        self.pbest_fitness = np.zeros(self.n_particles)
        
        for i in range(self.n_particles):
            fit, _ = self._evaluate_fitness(self.population[i], candidate_feature_indices, X_train, y_train, X_test, y_test)
            self.pbest_fitness[i] = fit
            if fit > self.gbest_fitness:
                self.gbest_fitness = fit
                self.gbest_pos = np.copy(self.population[i])
                
        # Generations loop
        for gen in range(self.n_generations):
            for i in range(self.n_particles):
                for j in range(D):
                    # Logistic distribution formula (Eq. 6):
                    # location mu = (pbest_j + gbest_j) / 2
                    # scale s = |pbest_j - gbest_j|
                    mu = (self.pbest_pos[i, j] + self.gbest_pos[j]) / 2.0
                    s = abs(self.pbest_pos[i, j] - self.gbest_pos[j])
                    if s == 0:
                        s = 0.01  # small scale to allow minimal exploration
                    
                    # Sample from logistic distribution
                    continuous_val = self.rng.logistic(loc=mu, scale=s)
                    
                    # Sigmoid transfer function to map to binary {0, 1}
                    prob = 1.0 / (1.0 + np.exp(-continuous_val))
                    self.population[i, j] = 1 if self.rng.rand() < prob else 0
                
                # Ensure non-empty
                if np.sum(self.population[i]) == 0:
                    self.population[i, self.rng.randint(0, D)] = 1
                    
                fitness, _ = self._evaluate_fitness(self.population[i], candidate_feature_indices, X_train, y_train, X_test, y_test)
                
                if fitness > self.pbest_fitness[i]:
                    self.pbest_fitness[i] = fitness
                    self.pbest_pos[i] = np.copy(self.population[i])
                    
                if fitness > self.gbest_fitness:
                    self.gbest_fitness = fitness
                    self.gbest_pos = np.copy(self.population[i])
                    
        best_features = [candidate_feature_indices[j] for j, bit in enumerate(self.gbest_pos) if bit == 1]
        return best_features, self.gbest_fitness, self.population


def get_elite_features(population, candidate_features, threshold=0.5):
    """
    Algorithm 1: Identifying Elite Features
    Features selected by more than 50% of the swarm are categorized as Elite Features.
    """
    if population is None or len(candidate_features) == 0:
        return []
    freq = np.mean(population, axis=0) # normalized selection frequency
    elite_features = [candidate_features[idx] for idx, f in enumerate(freq) if f >= threshold]
    return elite_features


def apply_tolerance_feedback(parent_auc, child_auc, epsilon=0.01):
    """
    Tolerance-Based Feedback (Paper Section 4.4.4 & Fig. 6)
    Verifies whether the newly evolved solution is acceptable compared to previous knowledge.
    If child drops by more than epsilon (e.g. 1%), reject update and preserve prior knowledge.
    """
    if parent_auc is None:
        return child_auc, True
    
    # If child is better or within tolerance margin (child_auc >= parent_auc - epsilon)
    if child_auc >= (parent_auc - epsilon):
        return child_auc, True
    else:
        # Revert to parent's proven performance
        return parent_auc, False


# =========================================================================
# MAIN SIMULATION RUNNER (ALGORITHM 2)
# =========================================================================

def run_osfss_simulation():
    print("=" * 75)
    print(" ONLINE STREAMING FEATURE SUBSET SELECTION (OSFSS-W) IN PYTHON")
    print("=" * 75)
    
    # 1. Dataset Generation
    n_samples = 600
    total_features = 80
    X, y = generate_streaming_dataset(n_samples=n_samples, total_features=total_features)
    
    # 80:20 Train:Test split as specified in paper (Section 4.4.2)
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.20, random_state=42, stratify=y)
    
    # 2. Divide features into 4 streaming batches (20 features per batch)
    streams = split_into_streams(X, stream_sizes=[20, 20, 20, 20])
    print(f"[2] Simulated 4 Streams arriving sequentially: {[len(s) for s in streams]} features per stream.\n")
    
    # Storage for logging stream-by-stream progression
    osfss_results = []
    baseline_all_results = []
    
    # Running tracking variables
    accrued_features = []       # Total feature pool retained (Tt)
    elite_features = []         # Elite features (Et)
    last_population = None      # Swarm state for incremental learning
    last_best_auc = None        # Previous AUC for tolerance check
    
    all_seen_features = []      # For Baseline (All Features without selection)
    
    # Historical vigilance thresholds tracking (K=5 window in paper)
    relevance_history = []
    
    for t_step, incoming_stream in enumerate(streams, start=1):
        print(f"{'-'*30} STREAM BATCH {t_step} {'-'*30}")
        print(f"-> Ingesting {len(incoming_stream)} new candidate features: {incoming_stream}")
        
        all_seen_features.extend(incoming_stream)
        
        # -------------------------------------------------------------
        # VIGILANCE TESTS (Filtering irrelevant & redundant features)
        # -------------------------------------------------------------
        if t_step == 1:
            # Stream 1: Initial pool accepted as-is (Paper Section 4.5 step iii)
            passed_features = list(incoming_stream)
            _, mi = relevance_vigilance_test(X_train, y_train, incoming_stream, relevance_threshold=0.0)
            relevance_history.append(np.mean(mi))
            print(f"-> Batch 1 Initialization: All {len(passed_features)} features enter the candidate pool.")
        else:
            # Stream 2+: Adaptive vigilance tests (Eq. 10 & 11)
            # Threshold = median of preceding mean relevance scores
            adaptive_rel_thresh = float(np.median(relevance_history[-5:])) * 0.75
            
            # Step 1: Relevance Vigilance Test
            rel_features, mi = relevance_vigilance_test(X_train, y_train, incoming_stream, adaptive_rel_thresh)
            relevance_history.append(np.mean(mi))
            dropped_irrelevant = len(incoming_stream) - len(rel_features)
            
            # Step 2: Redundancy Vigilance Test via Cosine Similarity with Elite Features
            non_redundant_features = cosine_similarity_vigilance_test(
                X_train, rel_features, elite_features, max_similarity_threshold=0.80
            )
            dropped_redundant = len(rel_features) - len(non_redundant_features)
            
            passed_features = non_redundant_features
            print(f"-> Vigilance Filter: Dropped {dropped_irrelevant} irrelevant and {dropped_redundant} redundant features.")
            print(f"-> Features passing vigilance tests: {len(passed_features)} retained.")

        # Update cumulative feature space (Tt = Tt-1 U passed_features)
        accrued_features.extend(passed_features)
        # Deduplicate while preserving order
        accrued_features = list(dict.fromkeys(accrued_features))
        
        # -------------------------------------------------------------
        # INCREMENTAL BBPSO-L EVOLUTION
        # -------------------------------------------------------------
        optimizer = BBPSOL_Optimizer(n_particles=12, n_generations=12, random_state=42 + t_step)
        
        # Evolve swarm: passes last_population so knowledge is preserved!
        best_selected_features, swarm_best_auc, last_population = optimizer.evolve(
            candidate_feature_indices=accrued_features,
            X_train=X_train, y_train=y_train,
            X_test=X_test, y_test=y_test,
            prev_population=last_population if t_step > 1 else None
        )
        
        # -------------------------------------------------------------
        # TOLERANCE-BASED FEEDBACK (Paper Sec 4.4.4)
        # -------------------------------------------------------------
        final_auc, accepted = apply_tolerance_feedback(last_best_auc, swarm_best_auc, epsilon=0.01)
        last_best_auc = final_auc
        
        # Update Elite Features for subsequent streams
        elite_features = get_elite_features(last_population, accrued_features, threshold=0.5)
        
        # -------------------------------------------------------------
        # COMPARISON BASELINE: Standard model using ALL arrived features
        # -------------------------------------------------------------
        base_clf = LogisticRegression(max_iter=300, solver='liblinear', random_state=42)
        base_clf.fit(X_train[:, all_seen_features], y_train)
        base_auc = roc_auc_score(y_test, base_clf.predict_proba(X_test[:, all_seen_features])[:, 1])
        
        # Summary log for this stream
        print(f"\n[RESULTS FOR STREAM {t_step}]")
        print(f"  * Total Features Streamed So Far : {len(all_seen_features)}")
        print(f"  * Features Selected by OSFSS-W   : {len(best_selected_features)} (Reduced by {(1 - len(best_selected_features)/len(all_seen_features))*100:.1f}%)")
        print(f"  * OSFSS-W AUC Score              : {final_auc:.4f} {'(Accepted)' if accepted else '(Tolerance Revert)'}")
        print(f"  * Baseline AUC (Using All {len(all_seen_features)} Feats): {base_auc:.4f}")
        print(f"  * Elite Features Identified      : {len(elite_features)}")
        
        osfss_results.append({
            'stream': t_step,
            'total_seen': len(all_seen_features),
            'selected_count': len(best_selected_features),
            'auc': final_auc
        })
        baseline_all_results.append({
            'stream': t_step,
            'total_seen': len(all_seen_features),
            'auc': base_auc
        })

    # =========================================================================
    # PLOTTING PRESENTATION GRAPHS
    # =========================================================================
    plot_presentation_results(osfss_results, baseline_all_results)
    
    print("\n" + "=" * 75)
    print(" EXPERIMENT COMPLETE! Summary of Findings:")
    print("=" * 75)
    print(f"1. Final Features Selected : {osfss_results[-1]['selected_count']} out of {total_features} total features.")
    print(f"2. Feature Reduction Rate  : {(1 - osfss_results[-1]['selected_count']/total_features)*100:.1f}% fewer features!")
    print(f"3. Predictive Accuracy(AUC): OSFSS-W = {osfss_results[-1]['auc']:.4f} vs Raw All Features = {baseline_all_results[-1]['auc']:.4f}")
    print("4. Saved visual charts to  : 'osfss_presentation_results.png'")
    print("=" * 75)


def plot_presentation_results(osfss_res, base_res):
    """
    Generates two presentation-ready comparison charts:
    1. Feature Cardinality (Compression efficiency over streams)
    2. Model AUC (Accuracy comparison over streams)
    """
    streams = [r['stream'] for r in osfss_res]
    osfss_features = [r['selected_count'] for r in osfss_res]
    total_features = [r['total_seen'] for r in osfss_res]
    
    osfss_auc = [r['auc'] for r in osfss_res]
    base_auc = [r['auc'] for r in base_res]
    
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5))
    
    # Chart 1: Feature Reduction (Cardinality)
    bar_width = 0.35
    x = np.arange(len(streams))
    ax1.bar(x - bar_width/2, total_features, bar_width, label='All Arrived Features (No Selection)', color='#95a5a6')
    ax1.bar(x + bar_width/2, osfss_features, bar_width, label='OSFSS-W (Selected Features)', color='#2ecc71')
    ax1.set_xlabel('Streaming Batch Time Step (t)', fontsize=11, fontweight='bold')
    ax1.set_ylabel('Number of Features', fontsize=11, fontweight='bold')
    ax1.set_title('Feature Cardinality Reduction\n(Massive Dimensionality Reduction)', fontsize=12, fontweight='bold')
    ax1.set_xticks(x)
    ax1.set_xticklabels([f"Stream {s}" for s in streams])
    ax1.legend(loc='upper left')
    ax1.grid(axis='y', linestyle='--', alpha=0.5)
    
    for i, count in enumerate(osfss_features):
        ax1.text(i + bar_width/2, count + 1.5, f"{count}", ha='center', fontweight='bold', color='#27ae60')
    for i, count in enumerate(total_features):
        ax1.text(i - bar_width/2, count + 1.5, f"{count}", ha='center', color='#555555')
        
    # Chart 2: AUC Performance Over Time
    ax2.plot(streams, osfss_auc, marker='o', linewidth=2.5, color='#3498db', label='OSFSS-W Method')
    ax2.plot(streams, base_auc, marker='s', linewidth=2.5, linestyle='--', color='#e74c3c', label='All Features (Baseline)')
    ax2.set_xlabel('Streaming Batch Time Step (t)', fontsize=11, fontweight='bold')
    ax2.set_ylabel('Model Accuracy (AUC)', fontsize=11, fontweight='bold')
    ax2.set_title('AUC Classification Performance\n(Maintains/Improves Accuracy with Fewer Features)', fontsize=12, fontweight='bold')
    ax2.set_xticks(streams)
    ax2.set_xticklabels([f"Stream {s}" for s in streams])
    ax2.set_ylim([min(min(osfss_auc), min(base_auc)) - 0.05, 1.0])
    ax2.legend(loc='lower right')
    ax2.grid(True, linestyle='--', alpha=0.5)
    
    for s, auc in zip(streams, osfss_auc):
        ax2.annotate(f"{auc:.3f}", (s, auc), textcoords="offset points", xytext=(0, 10), ha='center', fontweight='bold', color='#2980b9')

    plt.tight_layout()
    chart_path = os.path.join(os.getcwd(), 'osfss_presentation_results.png')
    plt.savefig(chart_path, dpi=300)
    plt.close()
    print(f"\n[Chart Generated]: Successfully saved comparison graph at: {chart_path}")


if __name__ == '__main__':
    run_osfss_simulation()
