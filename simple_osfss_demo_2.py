import os
import sys
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.feature_selection import mutual_info_classif
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split

STREAM_SIZE = 8

DATASETS = [
    ('Omentum', 'omentum_streaming.csv'),
    ('Uterus', 'uterus_streaming.csv'),
    ('IMDB', 'imdb_streaming.csv'),
    ('Financial Sentiment', 'financial_sentiment_streaming.csv'),
]


def load_dataset(csv_path):
    if not os.path.isfile(csv_path):
        print(f"\n[ERROR] Dataset file not found: '{csv_path}'")
        sys.exit(1)
    return pd.read_csv(csv_path)


def get_elite_features(population, candidate_features, threshold=0.5):
    if population is None or len(candidate_features) == 0:
        return []
    selection_freq = np.mean(population, axis=0)
    return [candidate_features[i] for i, freq in enumerate(selection_freq) if freq > threshold]


def compute_mean_cosine_similarity(feat_name, elite_features, X_train_std):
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
    mi_scores = mutual_info_classif(X_train_std[incoming_features], y_train, random_state=42)
    mean_mi = float(np.mean(mi_scores))

    if stream_idx == 1:
        relevance_history.append(mean_mi)
        return incoming_features, [], [], mean_mi, None

    delta_t = float(np.median(relevance_history[-5:]))
    relevance_history.append(mean_mi)

    rel_passed        = [f for f, s in zip(incoming_features, mi_scores) if s >= delta_t]
    rel_dropped_noise = [f for f, s in zip(incoming_features, mi_scores) if s < delta_t]

    if len(rel_passed) == 0 or len(elite_features) == 0:
        return rel_passed, rel_dropped_noise, [], mean_mi, None

    sim_scores = [compute_mean_cosine_similarity(f, elite_features, X_train_std) for f in rel_passed]
    mean_sim = float(np.mean(sim_scores))
    lambda_t = float(np.median(redundancy_history[-5:]))
    redundancy_history.append(mean_sim)

    final_passed      = [f for f, sim in zip(rel_passed, sim_scores) if sim <= lambda_t]
    dropped_redundant = [f for f, sim in zip(rel_passed, sim_scores) if sim > lambda_t]

    return final_passed, rel_dropped_noise, dropped_redundant, delta_t, lambda_t


class BBPSOL_Optimizer:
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

        for gen in range(self.mGen):
            for i in range(self.n_particles):
                for j in range(D):
                    mu    = (pbest_pos[i, j] + gbest_pos[j]) / 2.0
                    scale = max(abs(pbest_pos[i, j] - gbest_pos[j]), 0.05)
                    val  = self.rng.logistic(loc=mu, scale=scale)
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


def apply_tolerance_feedback(parent_pop, parent_fit, offspring_pop, offspring_fit,
                             n_new_features, epsilon=0.01):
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
    best_idx  = np.argmax(final_fit)
    return final_pop, final_fit, final_pop[best_idx], final_fit[best_idx], retained_parents


def evaluate_raw_subset(features, X_tr, y_tr, X_te, y_te):
    clf = LogisticRegression(solver='liblinear', random_state=42)
    clf.fit(X_tr[features], y_tr)
    return roc_auc_score(y_te, clf.predict_proba(X_te[features])[:, 1])


def print_summary_chart(dataset_name, records):
    print("\n" + "-" * 75)
    print(f" STREAM-BY-STREAM SUMMARY ({dataset_name})")
    print("-" * 75)
    print(f"  {'Stream':<8} {'Arrived':>8} {'Pool':>6} {'Selected':>10} {'OSFSS AUC':>11} {'Raw AUC':>9}")
    print("  " + "-" * 55)
    for r in records:
        print(f"  {r['stream']:<8} {r['total_arrived']:>8} {r['candidate_pool']:>6} "
              f"{r['selected_count']:>10} {r['osfss_auc']:>11.4f} {r['raw_auc']:>9.4f}")
    print("-" * 75)


def run_dataset_pipeline(dataset_name, csv_path):
    df = load_dataset(csv_path)

    target_col = 'label' if 'label' in df.columns else df.columns[-1]
    feature_cols = [c for c in df.columns if c != target_col]
    stream_definitions = [feature_cols[i:i + STREAM_SIZE] for i in range(0, len(feature_cols), STREAM_SIZE)]

    print("\n" + "=" * 75)
    print(f" DATASET: {dataset_name} ('{os.path.basename(csv_path)}')")
    print("=" * 75)
    print(f"  * Total Samples (Rows)      : {len(df)}")
    print(f"  * Total Streaming Features  : {len(feature_cols)} features ({len(stream_definitions)} streams, up to {STREAM_SIZE} features/stream)")
    print(f"  * Target Variable           : '{target_col}' (Positive rate: {df[target_col].mean():.1%})")

    train_df, test_df = train_test_split(df, test_size=0.20, random_state=42, stratify=df[target_col])
    y_tr = train_df[target_col]
    y_te = test_df[target_col]

    scaler = StandardScaler()
    X_tr_s = pd.DataFrame(scaler.fit_transform(train_df[feature_cols]), columns=feature_cols, index=train_df.index)
    X_te_s = pd.DataFrame(scaler.transform(test_df[feature_cols]),      columns=feature_cols, index=test_df.index)

    relevance_history  = []
    redundancy_history = []
    candidate_pool     = []
    parent_pop         = None
    parent_fit         = None
    elite_features     = []
    all_seen_features  = []
    stream_records     = []

    for t, incoming_features in enumerate(stream_definitions, start=1):
        print(f"\n  [Stream {t}/{len(stream_definitions)}] Ingesting {len(incoming_features)} features: {incoming_features}")
        all_seen_features.extend(incoming_features)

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
            print(f"    -> Batch 1 Cold Start: All {len(incoming_features)} features admitted.")
            candidate_pool = list(incoming_features)
            n_new = len(incoming_features)
        else:
            print(f"    -> Vigilance 1 (Relevance >= {delta_t:.4f}) Dropped Noise ({len(noise_dropped)}): {noise_dropped}")
            if lambda_t is not None:
                print(f"    -> Vigilance 2 (Redundancy <= {lambda_t:.4f}) Dropped Duplicates ({len(dup_dropped)}): {dup_dropped}")
            print(f"    -> Admitted ({len(passed)}): {passed}")
            candidate_pool.extend(passed)
            candidate_pool = list(dict.fromkeys(candidate_pool))
            n_new = len(passed)

        optimizer = BBPSOL_Optimizer(n_particles=10, mGen=10, random_state=42 + t)
        off_pop, off_fit, off_gb_pos, off_gb_fit = optimizer.evolve(
            candidate_features=candidate_pool,
            X_tr=X_tr_s, y_tr=y_tr,
            X_te=X_te_s, y_te=y_te,
            prev_population=parent_pop
        )

        if t == 1:
            curr_pop    = off_pop
            curr_fit    = off_fit
            curr_gb_pos = off_gb_pos
            curr_gb_fit = off_gb_fit
            retained_cnt = 0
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

        print(f"    -> Selected ({len(selected_features)}): {selected_features} | OSFSS AUC: {curr_gb_fit:.4f} | Raw AUC: {raw_auc:.4f} | Retained: {retained_cnt}/10")

        stream_records.append({
            'stream':            t,
            'total_arrived':     len(all_seen_features),
            'candidate_pool':    len(candidate_pool),
            'selected_count':    len(selected_features),
            'osfss_auc':         curr_gb_fit,
            'raw_auc':           raw_auc,
            'selected_features': selected_features
        })

    print_summary_chart(dataset_name, stream_records)

    final = stream_records[-1]
    reduction = (1 - final['selected_count'] / final['total_arrived']) * 100
    print(f"  Final Selected Features for {dataset_name} ({final['selected_count']}/{final['total_arrived']}, {reduction:.1f}% reduction):")
    for idx, feat in enumerate(final['selected_features'], start=1):
        print(f"    {idx}. {feat}")

    return {
        'dataset':           dataset_name,
        'samples':           len(df),
        'total_features':    final['total_arrived'],
        'selected_count':    final['selected_count'],
        'reduction_pct':     reduction,
        'osfss_auc':         final['osfss_auc'],
        'raw_auc':           final['raw_auc'],
        'selected_features': final['selected_features'],
    }


def main():
    print("=" * 75)
    print(" ONLINE STREAMING FEATURE SUBSET SELECTION (OSFSS-W) BENCHMARK")
    print(" Research Paper Datasets (Omentum, Uterus, IMDB, Financial Sentiment)")
    print("=" * 75)

    base_dir = os.path.dirname(os.path.abspath(__file__))
    results = []
    for dataset_name, filename in DATASETS:
        csv_path = os.path.join(base_dir, filename)
        results.append(run_dataset_pipeline(dataset_name, csv_path))

    print("\n" + "=" * 75)
    print(" FINAL CROSS-DATASET BENCHMARK SUMMARY")
    print("=" * 75)
    print(f"  {'Dataset':<21} {'Rows':>6} {'Feats':>6} {'Sel':>5} {'Red%':>7} {'OSFSS AUC':>11} {'Raw AUC':>9}")
    print("  " + "-" * 69)
    for r in results:
        print(f"  {r['dataset']:<21} {r['samples']:>6} {r['total_features']:>6} {r['selected_count']:>5} "
              f"{r['reduction_pct']:>6.1f}% {r['osfss_auc']:>11.4f} {r['raw_auc']:>9.4f}")
    print("=" * 75)


if __name__ == '__main__':
    main()
