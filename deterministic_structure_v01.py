import os
import json
import pickle
import random
import shutil
from datetime import datetime

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score, adjusted_rand_score
from sklearn.metrics import pairwise_distances_argmin_min

# ============================================================
# 1. GLOBAL DETERMINISM
# ============================================================

SEED = 42
np.random.seed(SEED)
random.seed(SEED)

K_FIXED = 3
STABILITY_N_TRIALS = 10
STABILITY_REMOVAL_COUNT = 2  # fixed 2-3 docs removed per trial

SEPARATION_THRESHOLD = 0.25
STABILITY_THRESHOLD = 0.80
SEMANTIC_MIN_TOP_TERMS = 3

RUN_ID = "run_002"
ARTIFACT_PATH = f"artifacts/{RUN_ID}"
os.makedirs(ARTIFACT_PATH, exist_ok=True)

import logging

LOG_PATH = f"logs/{RUN_ID}.log"
os.makedirs("logs", exist_ok=True)

logging.basicConfig(
    filename=LOG_PATH,
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(message)s"
)


# ============================================================
# 2. SYNTHETIC CONTROLLED CORPUS
# ============================================================

def build_synthetic_corpus():
    cluster_1 = [
        "apple banana mango fruit",
        "banana apple orange fruit",
        "mango fruit apple banana",
        "orange mango banana fruit",
        "apple fruit banana mango",
    ]

    cluster_2 = [
        "car truck bus vehicle",
        "truck car vehicle road",
        "bus vehicle transport car",
        "road car truck vehicle",
        "vehicle bus truck car",
    ]

    cluster_3 = [
        "python java code programming",
        "java python software code",
        "programming code python java",
        "software engineering code python",
        "java programming python software",
    ]

    noise = [
        "random words without meaning",
        "text noise unrelated topic",
        "weak incoherent fragment",
    ]

    corpus = cluster_1 + cluster_2 + cluster_3 + noise
    return corpus


# ============================================================
# 3. VECTORIZE (DETERMINISTIC)
# ============================================================

def vectorize(corpus):
    vectorizer = TfidfVectorizer(
        lowercase=True,
        token_pattern=r"(?u)\b\w+\b",
    )
    X = vectorizer.fit_transform(corpus)

    with open(f"{ARTIFACT_PATH}/vectorizer.pkl", "wb") as f:
        pickle.dump(vectorizer, f)

    return X, vectorizer


# ============================================================
# 4. CLUSTER (FIXED K)
# ============================================================

def cluster_documents(X):
    kmeans = KMeans(
        n_clusters=K_FIXED,
        random_state=SEED,
        n_init=10,
    )
    labels = kmeans.fit_predict(X)

    with open(f"{ARTIFACT_PATH}/cluster_assignments.pkl", "wb") as f:
        pickle.dump(labels, f)

    with open(f"{ARTIFACT_PATH}/kmeans_model.pkl", "wb") as f:
        pickle.dump(kmeans, f)

    return labels, kmeans


# ============================================================
# 5. DOCUMENT-LEVEL PRUNING
# ============================================================

def document_pruning(X, kmeans, corpus):
    closest, distances = pairwise_distances_argmin_min(
        X, kmeans.cluster_centers_
    )

    threshold = np.percentile(distances, 85)
    keep_mask = distances <= threshold

    pruned_indices = np.where(~keep_mask)[0].tolist()
    kept_indices = np.where(keep_mask)[0].tolist()

    pruning_info = {
        "threshold": float(threshold),
        "removed_doc_indices": pruned_indices,
        "kept_doc_indices": kept_indices,
    }

    with open(f"{ARTIFACT_PATH}/pruning_log.json", "w") as f:
        json.dump(pruning_info, f, indent=2)

    return keep_mask


# ============================================================
# 6. SEPARATION METRIC
# ============================================================

def compute_separation(X, labels):
    score = silhouette_score(X, labels)
    return float(score)


# ============================================================
# 7. STABILITY TEST (CONTROLLED REMOVAL + ARI)
# ============================================================

def compute_stability(corpus, vectorizer, original_labels):
    n_docs = len(corpus)
    all_indices = list(range(n_docs))
    rng = random.Random(SEED)

    trials = []

    for trial in range(STABILITY_N_TRIALS):
        # Deterministic per-trial removal: seed + trial index
        trial_rng = random.Random(SEED + trial)
        removed_indices = sorted(trial_rng.sample(all_indices, STABILITY_REMOVAL_COUNT))

        removed_set = set(removed_indices)
        reduced_corpus = [doc for i, doc in enumerate(corpus) if i not in removed_set]

        X_reduced = vectorizer.transform(reduced_corpus)

        kmeans_reduced = KMeans(
            n_clusters=K_FIXED,
            random_state=SEED,
            n_init=10,
        )
        reduced_labels = kmeans_reduced.fit_predict(X_reduced)

        original_trimmed = [
            label for i, label in enumerate(original_labels)
            if i not in removed_set
        ]

        ari = float(adjusted_rand_score(original_trimmed, reduced_labels))

        trials.append({
            "trial": trial,
            "removed_indices": removed_indices,
            "ari": ari,
        })

    ari_values = [t["ari"] for t in trials]
    mean_ari = float(np.mean(ari_values))
    std_ari = float(np.std(ari_values))
    min_ari = float(np.min(ari_values))

    stability_info = {
        "n_trials": STABILITY_N_TRIALS,
        "removal_count_per_trial": STABILITY_REMOVAL_COUNT,
        "mean_ari": mean_ari,
        "std_ari": std_ari,
        "min_ari": min_ari,
        "trials": trials,
    }

    with open(f"{ARTIFACT_PATH}/stability_log.json", "w") as f:
        json.dump(stability_info, f, indent=2)

    return mean_ari


# ============================================================
# 8. SEMANTIC INTERPRETABILITY
# ============================================================

def compute_semantic_interpretability(X, labels, vectorizer):
    terms = vectorizer.get_feature_names_out()
    top_terms = {}

    for cluster_id in range(K_FIXED):
        cluster_indices = np.where(labels == cluster_id)[0]
        cluster_matrix = X[cluster_indices]
        centroid = cluster_matrix.mean(axis=0)

        sorted_indices = np.argsort(centroid.A1)[::-1]
        top = [terms[i] for i in sorted_indices[:5]]

        top_terms[int(cluster_id)] = top

    with open(f"{ARTIFACT_PATH}/cluster_summaries.json", "w") as f:
        json.dump(top_terms, f, indent=2)

    semantic_pass = all(
        len(terms) >= SEMANTIC_MIN_TOP_TERMS
        for terms in top_terms.values()
    )

    return semantic_pass, top_terms


# ============================================================
# 9. RULE-BASED GATE
# ============================================================

def rule_gate(separation, stability, semantic_pass):
    pass_sep = separation >= SEPARATION_THRESHOLD
    pass_stab = stability >= STABILITY_THRESHOLD
    pass_sem = semantic_pass

    final_pass = pass_sep and pass_stab and pass_sem

    margins = {
        "separation_margin": separation - SEPARATION_THRESHOLD,
        "stability_margin": stability - STABILITY_THRESHOLD,
    }

    return final_pass, pass_sep, pass_stab, pass_sem, margins


# ============================================================
# 10. MAIN PIPELINE
# ============================================================

def main():
    corpus = build_synthetic_corpus()

    X, vectorizer = vectorize(corpus)
    labels, kmeans = cluster_documents(X)

    keep_mask = document_pruning(X, kmeans, corpus)

    separation = compute_separation(X, labels)
    stability = compute_stability(corpus, vectorizer, labels)
    semantic_pass, top_terms = compute_semantic_interpretability(
        X, labels, vectorizer
    )

    final_pass, pass_sep, pass_stab, pass_sem, margins = rule_gate(
        separation, stability, semantic_pass
    )

    metrics_log = {
        "separation_score": separation,
        "stability_score": stability,
        "semantic_pass": pass_sem,
        "separation_pass": pass_sep,
        "stability_pass": pass_stab,
        "final_pass": final_pass,
        "margins": margins,
    }

    logging.info(f"Run ID: {RUN_ID}")
    logging.info(f"Seed: {SEED}")
    logging.info(f"K fixed: {K_FIXED}")

    logging.info(f"Separation Score: {separation}")
    logging.info(f"Stability Score: {stability}")
    logging.info(f"Semantic Pass: {pass_sem}")

    logging.info(f"Separation Pass: {pass_sep}")
    logging.info(f"Stability Pass: {pass_stab}")
    logging.info(f"Final Gate Pass: {final_pass}")

    logging.info(f"Margins: {margins}")

    with open(f"{ARTIFACT_PATH}/metrics_log.json", "w") as f:
        json.dump(metrics_log, f, indent=2)

    print("\n=== RUN COMPLETE ===")
    print(json.dumps(metrics_log, indent=2))


if __name__ == "__main__":
    main()