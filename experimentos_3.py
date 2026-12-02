import json
import hashlib
import os
import random
import re
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Dict, List, Sequence, Tuple, Optional

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

os.environ.setdefault("TF_DETERMINISTIC_OPS", "1")

from deepface import DeepFace
from deepface.modules.exceptions import FaceNotDetected
from scipy.spatial.distance import cosine
from sklearn.decomposition import PCA
from sklearn.manifold import TSNE
from sklearn.metrics import (
    accuracy_score,
    auc,
    confusion_matrix,
    precision_recall_fscore_support,
    roc_curve,
)
from tqdm import tqdm


# -----------------------------------------------------------------------------
# CONFIGURATION
# -----------------------------------------------------------------------------

DATASET_PATH = os.environ.get("EXP3_DATASET_PATH", r"FaceDataset\dataset")
OUTPUT_DIR = os.environ.get("EXP3_OUTPUT_DIR", "resultados_exp3_grande")
MODEL_NAME = "Facenet"
DETECTOR_BACKEND = os.environ.get("EXP3_DETECTOR_BACKEND", "opencv")
ENFORCE_DETECTION = True
DETECTION_FAILURE_POLICY = "exclude"  # "error" or "exclude"

# Comparación opcional con RetinaFace (mantener comentado para conservar
# la ejecución original con OpenCV). Para activarla, descomentar ambas líneas:
DETECTOR_BACKEND = "retinaface"
OUTPUT_DIR = "resultados_exp3_grande_retinaface"

# Valores de N para analizar convergencia y saturación
N_VALUES = [1, 2, 3, 4, 6, 8, 10, 12]
REPETITIONS = 30
BASE_SEED = 42

# Ablation matemática: métricas y agregadores
DISTANCE_METRICS = ["cosine", "euclidean"]
GALLERY_AGGREGATORS = ["mean", "min", "median"]

EMBEDDINGS_CACHE_FILE = os.path.join(OUTPUT_DIR, "embeddings_facenet_cache.json")
METRICS_CSV_FILE = os.path.join(OUTPUT_DIR, "experimento3_metrics_por_repeticion.csv")
SUMMARY_JSON_FILE = os.path.join(OUTPUT_DIR, "experimento3_resumen.json")
SEPARABILITY_CSV_FILE = os.path.join(OUTPUT_DIR, "experimento3_separabilidad.csv")
CONVERGENCE_CSV_FILE = os.path.join(OUTPUT_DIR, "experimento3_convergencia.csv")
DETECTION_FAILURES_FILE = os.path.join(OUTPUT_DIR, "experimento3_detection_failures.json")


# -----------------------------------------------------------------------------
# DATA CLASSES
# -----------------------------------------------------------------------------


@dataclass
class ImageEmbedding:
    person: str
    image_path: str
    embedding: np.ndarray


@dataclass
class SplitData:
    gallery: Dict[str, List[ImageEmbedding]]
    query: List[ImageEmbedding]


# -----------------------------------------------------------------------------
# UTILITIES
# -----------------------------------------------------------------------------


def ensure_output_dir() -> None:
    os.makedirs(OUTPUT_DIR, exist_ok=True)


def write_detection_failures(failures: List[Dict[str, str]]) -> None:
    with open(DETECTION_FAILURES_FILE, "w", encoding="utf-8") as f:
        json.dump(
            {
                "policy": DETECTION_FAILURE_POLICY,
                "enforce_detection": ENFORCE_DETECTION,
                "count": len(failures),
                "failures": failures,
            },
            f,
            indent=2,
        )


def l2_normalize(vector: np.ndarray) -> np.ndarray:
    norm = np.linalg.norm(vector)
    if norm == 0.0:
        return vector
    return vector / norm


def compute_distance(v1: np.ndarray, v2: np.ndarray, metric: str) -> float:
    if metric == "cosine":
        return float(cosine(v1, v2))
    if metric == "euclidean":
        return float(np.linalg.norm(v1 - v2))
    raise ValueError(f"Unsupported distance metric: {metric}")


def _person_from_flat_filename(filename: str) -> str:
    """Infiere persona desde 'Alison1.jpg' -> 'Alison', 'JuanDavid12.jpg' -> 'JuanDavid'."""
    stem = os.path.splitext(os.path.basename(filename))[0]
    # Quita dígitos finales: Nombre123 -> Nombre
    person = re.sub(r"\d+$", "", stem).strip(" _-")
    return person if person else stem


def list_images_by_person(dataset_path: str) -> Dict[str, List[str]]:
    people_images: Dict[str, List[str]] = {}

    if not os.path.isdir(dataset_path):
        raise FileNotFoundError(f"Dataset folder not found: {dataset_path}")

    entries = sorted(os.listdir(dataset_path))

    # 1) Formato jerárquico: dataset/persona/*.jpg
    has_subdirs = any(
        os.path.isdir(os.path.join(dataset_path, e)) for e in entries
    )

    if has_subdirs:
        for person in entries:
            person_path = os.path.join(dataset_path, person)
            if not os.path.isdir(person_path):
                continue

            image_files = [
                os.path.join(person_path, filename)
                for filename in sorted(os.listdir(person_path))
                if filename.lower().endswith((".jpg", ".jpeg", ".png"))
            ]

            if image_files:
                people_images[person] = image_files

        # Si además hay imágenes sueltas en la raíz, también se agrupan por nombre
        loose = [
            os.path.join(dataset_path, f) for f in entries
            if os.path.isfile(os.path.join(dataset_path, f))
            and f.lower().endswith((".jpg", ".jpeg", ".png"))
        ]
        for fp in loose:
            person = _person_from_flat_filename(fp)
            people_images.setdefault(person, []).append(fp)

        for person in people_images:
            people_images[person] = sorted(people_images[person])

        return people_images

    # 2) Formato plano: dataset/Alison1.jpg, dataset/JuanDavid2.jpg, ...
    for filename in entries:
        fp = os.path.join(dataset_path, filename)
        if not os.path.isfile(fp):
            continue
        if not filename.lower().endswith((".jpg", ".jpeg", ".png")):
            continue
        person = _person_from_flat_filename(filename)
        people_images.setdefault(person, []).append(fp)

    for person in people_images:
        people_images[person] = sorted(people_images[person])

    return people_images


def validate_dataset(people_images: Dict[str, List[str]], required_per_person: int = 2) -> Dict[str, List[str]]:
    """Valida y filtra personas con muy pocas imágenes. Retorna el dict filtrado."""
    if len(people_images) == 0:
        raise ValueError(
            "No people with images were found in dataset. "
            "Verifica que DATASET_PATH contenga subcarpetas por persona "
            "o archivos .jpg/.png (ej: FacesDataSet/Alison1.jpg)."
        )

    counts = {p: len(v) for p, v in people_images.items()}
    print("Conteo por persona:", dict(sorted(counts.items())))

    filtered = {p: v for p, v in people_images.items() if len(v) >= required_per_person}
    removed = {p: c for p, c in counts.items() if c < required_per_person}
    if removed:
        print(f"Advertencia: se excluyen personas con < {required_per_person} imagenes: {removed}")

    if len(filtered) == 0:
        raise ValueError(
            f"Ninguna persona tiene >= {required_per_person} imagenes. "
            f"Conteos: {dict(sorted(counts.items()))}"
        )
    return filtered


def extract_embedding(image_path: str) -> np.ndarray:
    result = DeepFace.represent(
        img_path=image_path,
        model_name=MODEL_NAME,
        detector_backend=DETECTOR_BACKEND,
        enforce_detection=ENFORCE_DETECTION,
        align=True,
    )
    vector = np.array(result[0]["embedding"], dtype=np.float64)
    return l2_normalize(vector)


def build_or_load_embeddings(
    people_images: Dict[str, List[str]],
    cache_file: str,
    detection_failures: List[Dict[str, str]],
) -> Dict[str, List[ImageEmbedding]]:
    if os.path.exists(cache_file):
        try:
            with open(cache_file, "r", encoding="utf-8") as f:
                cache = json.load(f)
            cached_path = cache.get("metadata", {}).get("dataset_path", "")
            cached_metadata = cache.get("metadata", {})
            cached_detection = cached_metadata.get("enforce_detection")
            cached_failure_policy = cached_metadata.get("detection_failure_policy")
            cached_model = cached_metadata.get("model_name")
            cached_backend = cached_metadata.get("detector_backend")
            # Invalida caché si es de otro dataset (piloto vs grande)
            if cached_path and os.path.abspath(cached_path) != os.path.abspath(DATASET_PATH):
                print(f"Caché de otro dataset ({cached_path}) vs actual ({DATASET_PATH}). Se recalcula.")
            elif cached_detection != ENFORCE_DETECTION:
                print("Caché generado con una política de detección distinta. Se recalcula.")
            elif cached_failure_policy != DETECTION_FAILURE_POLICY:
                print("Caché generado con una política de fallos distinta. Se recalcula.")
            elif cached_model != MODEL_NAME or cached_backend != DETECTOR_BACKEND:
                print("Caché generado con un modelo o detector distinto. Se recalcula.")
            else:
                data = cache.get("data", {})
                # Verifica que el caché cubra las personas actuales
                cached_paths = {
                    person: sorted(item["image_path"] for item in items)
                    for person, items in data.items()
                }
                cached_failure_paths = {
                    failure["image_path"]
                    for failure in cached_metadata.get("detection_failures", [])
                }
                current_paths = {
                    person: sorted(
                        path for path in paths if path not in cached_failure_paths
                    )
                    for person, paths in people_images.items()
                }
                if (
                    set(data.keys()) == set(people_images.keys())
                    and cached_paths == current_paths
                ):
                    detection_failures.extend(
                        cache.get("metadata", {}).get("detection_failures", [])
                    )
                    parsed: Dict[str, List[ImageEmbedding]] = {}
                    for person, items in data.items():
                        parsed[person] = [
                            ImageEmbedding(
                                person=person,
                                image_path=item["image_path"],
                                embedding=np.array(item["embedding"], dtype=np.float64),
                            )
                            for item in items
                        ]
                    print(f"Caché cargado: {len(parsed)} personas desde {cache_file}")
                    return parsed
                print("Caché incompleto (personas distintas). Se recalcula.")
        except Exception as e:
            print(f"Caché inválido ({e}). Se recalcula.")

    parsed: Dict[str, List[ImageEmbedding]] = {}
    for person in tqdm(sorted(people_images.keys()), desc="Extrayendo embeddings"):
        parsed[person] = []
        for image_path in people_images[person]:
            try:
                emb = extract_embedding(image_path)
            except FaceNotDetected as exc:
                failure = {
                    "person": person,
                    "image_path": image_path,
                    "error_type": type(exc).__name__,
                    "error": str(exc),
                }
                detection_failures.append(failure)
                if DETECTION_FAILURE_POLICY == "error":
                    raise RuntimeError(
                        "Face detection failed. See the failure record: "
                        f"{failure}"
                    ) from exc
                if DETECTION_FAILURE_POLICY != "exclude":
                    raise ValueError(
                        "DETECTION_FAILURE_POLICY must be 'error' or 'exclude'."
                    ) from exc
                print(f"Advertencia: imagen excluida por detección: {image_path}")
                continue
            parsed[person].append(
                ImageEmbedding(person=person, image_path=image_path, embedding=emb)
            )

    serializable = {
        "metadata": {
            "created_at": datetime.now(timezone.utc).isoformat(),
            "model_name": MODEL_NAME,
            "detector_backend": DETECTOR_BACKEND,
            "enforce_detection": ENFORCE_DETECTION,
            "detection_failure_policy": DETECTION_FAILURE_POLICY,
            "detection_failures": detection_failures,
            "dataset_path": DATASET_PATH,
        },
        "data": {
            person: [
                {
                    "image_path": item.image_path,
                    "embedding": item.embedding.tolist(),
                }
                for item in items
            ]
            for person, items in parsed.items()
        },
    }

    with open(cache_file, "w", encoding="utf-8") as f:
        json.dump(serializable, f, indent=2)

    return parsed


def split_gallery_query(
    person_embeddings: Dict[str, List[ImageEmbedding]],
    n_gallery: int,
    rng: np.random.Generator,
) -> SplitData:
    gallery: Dict[str, List[ImageEmbedding]] = {}
    query: List[ImageEmbedding] = []

    for person, items in person_embeddings.items():
        if len(items) < n_gallery + 1:
            raise ValueError(
                f"Person '{person}' does not have enough images for n_gallery={n_gallery}. "
                f"Found {len(items)}"
            )

        indices = np.arange(len(items))
        gallery_indices = set(rng.choice(indices, size=n_gallery, replace=False).tolist())

        gallery[person] = [items[idx] for idx in sorted(gallery_indices)]
        for idx, item in enumerate(items):
            if idx not in gallery_indices:
                query.append(item)

    return SplitData(gallery=gallery, query=query)


def predict_identity(
    query_emb: np.ndarray,
    gallery: Dict[str, List[ImageEmbedding]],
    distance_metric: str,
    aggregation: str,
) -> str:
    best_person = None
    best_score = np.inf

    for person, refs in gallery.items():
        distances = [compute_distance(query_emb, ref.embedding, metric=distance_metric) for ref in refs]
        if aggregation == "mean":
            score = float(np.mean(distances))
        elif aggregation == "min":
            score = float(np.min(distances))
        elif aggregation == "median":
            score = float(np.median(distances))
        else:
            raise ValueError(f"Unsupported aggregation method: {aggregation}")

        if score < best_score:
            best_score = score
            best_person = person

    if best_person is None:
        raise RuntimeError("Prediction failed: no gallery references available.")
    return best_person


def compute_multiclass_metrics(
    y_true: Sequence[str],
    y_pred: Sequence[str],
    labels: Sequence[str],
) -> Dict[str, float]:
    acc = accuracy_score(y_true, y_pred)
    p_macro, r_macro, f1_macro, _ = precision_recall_fscore_support(
        y_true, y_pred, average="macro", zero_division=0
    )
    p_weighted, r_weighted, f1_weighted, _ = precision_recall_fscore_support(
        y_true, y_pred, average="weighted", zero_division=0
    )

    cm = confusion_matrix(y_true, y_pred, labels=labels)

    return {
        "accuracy": float(acc),
        "precision_macro": float(p_macro),
        "recall_macro": float(r_macro),
        "f1_macro": float(f1_macro),
        "precision_weighted": float(p_weighted),
        "recall_weighted": float(r_weighted),
        "f1_weighted": float(f1_weighted),
        "confusion_matrix": cm,
    }


def centroid_distances_for_split(
    split: SplitData,
    metric: str,
) -> Tuple[
    List[float],
    List[float],
    Dict[str, np.ndarray],
    Dict[str, List[float]],
    Dict[str, List[float]],
]:
    centroids: Dict[str, np.ndarray] = {}
    for person, refs in split.gallery.items():
        centroid = np.mean([r.embedding for r in refs], axis=0)
        centroids[person] = l2_normalize(centroid)

    intra: List[float] = []
    inter: List[float] = []
    intra_by_person: Dict[str, List[float]] = {person: [] for person in centroids}
    inter_by_person: Dict[str, List[float]] = {person: [] for person in centroids}

    for item in split.query:
        same_centroid = centroids[item.person]
        intra_distance = compute_distance(item.embedding, same_centroid, metric=metric)
        intra.append(intra_distance)
        intra_by_person[item.person].append(intra_distance)

        for person, centroid in centroids.items():
            if person == item.person:
                continue
            inter_distance = compute_distance(item.embedding, centroid, metric=metric)
            inter.append(inter_distance)
            inter_by_person[item.person].append(inter_distance)

    return intra, inter, centroids, intra_by_person, inter_by_person


def build_verification_scores(
    split: SplitData,
    metric: str,
    rng: Optional[np.random.Generator] = None,
    negative_ratio: Optional[int] = None,
) -> Tuple[np.ndarray, np.ndarray]:
    labels: List[int] = []
    scores: List[float] = []

    people = sorted(split.gallery.keys())

    for item in split.query:
        positives = split.gallery[item.person]
        for ref in positives:
            distance = compute_distance(item.embedding, ref.embedding, metric=metric)
            score = 1.0 - distance
            labels.append(1)
            scores.append(score)

        negative_candidates: List[ImageEmbedding] = []
        for person in people:
            if person == item.person:
                continue
            negative_candidates.extend(split.gallery[person])

        if not negative_candidates:
            continue

        if negative_ratio is None:
            selected_negatives = negative_candidates
        else:
            if rng is None:
                raise ValueError("rng is required when negative_ratio is specified.")
            n_negatives = min(len(negative_candidates), max(1, len(positives) * negative_ratio))
            idx = rng.choice(len(negative_candidates), size=n_negatives, replace=False)
            selected_negatives = [negative_candidates[int(i)] for i in idx]

        for ref in selected_negatives:
            distance = compute_distance(item.embedding, ref.embedding, metric=metric)
            score = 1.0 - distance
            labels.append(0)
            scores.append(score)

    return np.array(labels), np.array(scores)


def compute_roc_stats(
    y_calibration: np.ndarray,
    score_calibration: np.ndarray,
    y_test: np.ndarray,
    score_test: np.ndarray,
) -> Dict[str, object]:
    fpr, tpr, thresholds = roc_curve(y_test, score_test)
    roc_auc = auc(fpr, tpr)

    calibration_fpr, calibration_tpr, calibration_thresholds = roc_curve(
        y_calibration, score_calibration
    )

    # Youden J maximizes TPR - FPR
    calibration_youden_idx = int(
        np.argmax(calibration_tpr - calibration_fpr)
    )
    best_score_threshold = float(calibration_thresholds[calibration_youden_idx])
    best_distance_threshold = float(1.0 - best_score_threshold)

    y_pred = (score_test >= best_score_threshold).astype(int)
    verif_acc = float(np.mean(y_pred == y_test))

    # EER: point where FPR = 1 - TPR (FNR)
    eer_idx = int(np.argmin(np.abs(fpr - (1 - tpr))))
    eer = float(fpr[eer_idx])
    eer_threshold = float(thresholds[eer_idx])
    eer_distance_threshold = float(1.0 - eer_threshold)

    return {
        "fpr": fpr,
        "tpr": tpr,
        "thresholds": thresholds,
        "auc": float(roc_auc),
        "youden_index_calibration": float(
            calibration_tpr[calibration_youden_idx]
            - calibration_fpr[calibration_youden_idx]
        ),
        "best_score_threshold": best_score_threshold,
        "best_distance_threshold": best_distance_threshold,
        "tpr_at_best_test": float(
            np.mean(score_test[y_test == 1] >= best_score_threshold)
        ),
        "fpr_at_best_test": float(
            np.mean(score_test[y_test == 0] >= best_score_threshold)
        ),
        "verification_accuracy_at_best": verif_acc,
        "eer": eer,
        "eer_threshold": eer_threshold,
        "eer_distance_threshold": eer_distance_threshold,
        "tpr_at_eer": float(tpr[eer_idx]),
        "fpr_at_eer": float(fpr[eer_idx]),
    }


def aggregate_roc_curves(curves: List[Dict[str, np.ndarray]]) -> Dict[str, np.ndarray]:
    grid = np.linspace(0.0, 1.0, 200)
    interp_tprs = []
    aucs = []

    for curve in curves:
        interp = np.interp(grid, curve["fpr"], curve["tpr"])
        interp[0] = 0.0
        interp_tprs.append(interp)
        aucs.append(curve["auc"])

    tpr_mean = np.mean(np.array(interp_tprs), axis=0)
    tpr_std = np.std(np.array(interp_tprs), axis=0)

    return {
        "fpr_grid": grid,
        "tpr_mean": tpr_mean,
        "tpr_std": tpr_std,
        "auc_mean": float(np.mean(aucs)),
        "auc_std": float(np.std(aucs)),
    }


def statistical_test_intra_inter(
    repetition_margins: List[float],
    seed: int,
    n_bootstrap: int = 5000,
) -> Dict[str, float]:
    """Cluster-aware paired sign-flip test over independent repetitions."""
    margins = np.asarray(repetition_margins, dtype=float)
    margins = margins[np.isfinite(margins)]
    if len(margins) < 2:
        raise ValueError("At least two repetition-level margins are required.")

    observed = float(np.mean(margins))
    rng = np.random.default_rng(seed)
    signs = rng.choice(np.array([-1.0, 1.0]), size=(n_bootstrap, len(margins)))
    null_means = np.mean(signs * margins, axis=1)
    p_value = float((np.sum(null_means >= observed) + 1) / (n_bootstrap + 1))

    bootstrap_indices = rng.integers(0, len(margins), size=(n_bootstrap, len(margins)))
    bootstrap_means = np.mean(margins[bootstrap_indices], axis=1)
    ci_lower, ci_upper = np.percentile(bootstrap_means, [2.5, 97.5])

    return {
        "mean_margin": observed,
        "p_value": float(p_value),
        "margin_ci_lower": float(ci_lower),
        "margin_ci_upper": float(ci_upper),
        "significant_at_05": p_value < 0.05,
        "significant_at_01": p_value < 0.01,
        "significant_at_001": p_value < 0.001,
    }


def stable_seed(*parts: object) -> int:
    """Create a process-independent seed from the declared experiment inputs."""
    payload = "|".join(str(part) for part in (BASE_SEED, *parts)).encode("utf-8")
    digest = hashlib.sha256(payload).digest()
    return int.from_bytes(digest[:8], byteorder="big") % (2**32 - 1)


def split_verification_data(
    split: SplitData,
    rng: np.random.Generator,
) -> Tuple[List[ImageEmbedding], List[ImageEmbedding]]:
    """Split queries into disjoint calibration and test sets."""
    if len(split.query) < 2:
        raise ValueError("At least two query images are required for calibration/test.")
    indices = rng.permutation(len(split.query))
    n_calibration = max(1, min(len(split.query) - 1, len(split.query) // 2))
    calibration_indices = set(indices[:n_calibration].tolist())
    calibration = [
        item for index, item in enumerate(split.query) if index in calibration_indices
    ]
    test = [
        item for index, item in enumerate(split.query) if index not in calibration_indices
    ]
    return calibration, test


def split_with_queries(split: SplitData, queries: List[ImageEmbedding]) -> SplitData:
    """Return the same gallery with a selected query subset."""
    return SplitData(gallery=split.gallery, query=queries)


def adjust_bh_fdr(
    rows: List[Dict],
    p_key: str = "p_value",
    group_keys: Tuple[str, ...] = (),
) -> None:
    """Add Benjamini-Hochberg adjusted p-values across planned tests."""
    representatives: Dict[Tuple[object, ...], int] = {}
    for index, row in enumerate(rows):
        key = tuple(row[field] for field in group_keys) if group_keys else (index,)
        representatives.setdefault(key, index)

    valid = [
        (index, float(rows[index][p_key]))
        for index in representatives.values()
        if np.isfinite(float(rows[index][p_key]))
    ]
    valid.sort(key=lambda item: item[1])
    m = len(valid)
    adjusted = [1.0] * len(rows)
    running = 1.0
    for rank in range(m, 0, -1):
        index, p_value = valid[rank - 1]
        running = min(running, p_value * m / rank)
        adjusted[index] = running
    for index in representatives.values():
        rows[index]["p_value_bh_fdr"] = adjusted[index]
        rows[index]["significant_bh_fdr_05"] = adjusted[index] < 0.05
    for index, row in enumerate(rows):
        key = tuple(row[field] for field in group_keys) if group_keys else (index,)
        representative = representatives[key]
        row["p_value_bh_fdr"] = rows[representative]["p_value_bh_fdr"]
        row["significant_bh_fdr_05"] = rows[representative]["significant_bh_fdr_05"]


def bootstrap_ci(data: List[float], n_bootstrap: int = 1000, ci: float = 0.95) -> Tuple[float, float]:
    """Bootstrap confidence interval for mean"""
    if len(data) == 0:
        return np.nan, np.nan
    data = np.array(data)
    boot_means = []
    for _ in range(n_bootstrap):
        sample = np.random.choice(data, size=len(data), replace=True)
        boot_means.append(np.mean(sample))
    alpha = (1 - ci) / 2
    lower = float(np.percentile(boot_means, alpha * 100))
    upper = float(np.percentile(boot_means, (1 - alpha) * 100))
    return lower, upper


# -----------------------------------------------------------------------------
# VISUALIZATION
# -----------------------------------------------------------------------------


def save_confusion_heatmap(cm: np.ndarray, labels: Sequence[str], n_value: int, metric: str, agg: str) -> None:
    plt.figure(figsize=(10, 8))
    sns.heatmap(
        cm,
        cmap="Blues",
        xticklabels=labels,
        yticklabels=labels,
        annot=False,
        cbar=True,
    )
    plt.title(f"Matriz de confusion promedio - N={n_value} | {metric}/{agg}")
    plt.xlabel("Prediccion")
    plt.ylabel("Real")
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, f"exp3_confusion_N{n_value}_{metric}_{agg}.png"), dpi=200)
    plt.close()


def save_accuracy_vs_n(summary_rows: List[Dict], metric: str, agg: str) -> None:
    df = pd.DataFrame([r for r in summary_rows if r["metric"] == metric and r["aggregator"] == agg]).sort_values("N")
    plt.figure(figsize=(8, 5))
    plt.errorbar(df["N"], df["accuracy_mean"], yerr=df["accuracy_std"], marker="o", capsize=4, label="Accuracy")
    plt.errorbar(df["N"], df["f1_macro_mean"], yerr=df["f1_macro_std"], marker="s", capsize=4, label="F1-macro")
    plt.title(f"Accuracy & F1-macro vs N | {metric}/{agg}")
    plt.xlabel("N (imagenes por persona en galeria)")
    plt.ylabel("Score")
    plt.ylim(0, 1)
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, f"exp3_accuracy_vs_n_{metric}_{agg}.png"), dpi=200)
    plt.close()


def save_eer_vs_n(summary_rows: List[Dict], metric: str, agg: str) -> None:
    df = pd.DataFrame([r for r in summary_rows if r["metric"] == metric and r["aggregator"] == agg]).sort_values("N")
    plt.figure(figsize=(8, 5))
    plt.errorbar(df["N"], df["eer_mean"], yerr=df["eer_std"], marker="o", capsize=4, color="red")
    plt.title(f"EER vs N | {metric}/{agg}")
    plt.xlabel("N")
    plt.ylabel("Equal Error Rate")
    plt.ylim(0, max(0.5, df["eer_mean"].max() * 1.5) if len(df) > 0 else 0.5)
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, f"exp3_eer_vs_n_{metric}_{agg}.png"), dpi=200)
    plt.close()


def save_margin_vs_n(separability_rows: List[Dict], metric: str, agg: str) -> None:
    df_raw = pd.DataFrame([r for r in separability_rows if r["metric"] == metric and r["aggregator"] == agg])
    if len(df_raw) == 0:
        return
    # Agrega por N: media ± std del margen (inter - intra) a través de repeticiones
    df = df_raw.groupby("N")["margin_inter_minus_intra"].agg(["mean", "std"]).reset_index().sort_values("N")
    plt.figure(figsize=(8, 5))
    plt.errorbar(df["N"], df["mean"], yerr=df["std"], marker="o", capsize=4, label="Margin (inter - intra)")
    plt.title(f"Margen separabilidad vs N | {metric}/{agg}")
    plt.xlabel("N")
    plt.ylabel("Distancia")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, f"exp3_margin_vs_n_{metric}_{agg}.png"), dpi=200)
    plt.close()


def save_intra_distribution_evolution(separability_rows: List[Dict], metric: str, agg: str) -> None:
    df = pd.DataFrame([r for r in separability_rows if r["metric"] == metric and r["aggregator"] == agg])
    if len(df) == 0:
        return
    
    plt.figure(figsize=(10, 6))
    # Violin plot of intra distances by N
    data_by_n = [df[df["N"] == n]["intra_mean"].values for n in sorted(df["N"].unique())]
    positions = sorted(df["N"].unique())
    plt.violinplot(data_by_n, positions=positions, widths=0.6, showmeans=True, showmedians=True)
    plt.title(f"Distribucion de distancias intra-clase por N | {metric}/{agg}")
    plt.xlabel("N")
    plt.ylabel("Distancia intra-clase (media por split)")
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, f"exp3_intra_violin_{metric}_{agg}.png"), dpi=200)
    plt.close()


def save_roc_plot(roc_aggregated_by_n: Dict[int, Dict[str, np.ndarray]], metric: str, agg: str) -> None:
    plt.figure(figsize=(8, 6))
    for n_value in sorted(roc_aggregated_by_n.keys()):
        data = roc_aggregated_by_n[n_value]
        label = f"N={n_value} | AUC={data['auc_mean']:.3f} +/- {data['auc_std']:.3f}"
        plt.plot(data["fpr_grid"], data["tpr_mean"], label=label)
    plt.plot([0, 1], [0, 1], "k--", alpha=0.7)
    plt.xlabel("FPR")
    plt.ylabel("TPR")
    plt.title(f"Curvas ROC promedio por N | {metric}/{agg}")
    plt.legend(loc="lower right")
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, f"exp3_roc_por_n_{metric}_{agg}.png"), dpi=200)
    plt.close()


def save_heatmap_aggregator_metric(summary_rows: List[Dict]) -> None:
    """Heatmap: agregador x metrica para cada N, mostrando accuracy y EER"""
    df = pd.DataFrame(summary_rows)
    for n_val in sorted(df["N"].unique()):
        for metric_name, title, filename in [
            ("accuracy_mean", "Accuracy", "accuracy"),
            ("eer_mean", "EER", "eer"),
        ]:
            pivot = df[df["N"] == n_val].pivot(index="aggregator", columns="metric", values=metric_name)
            if pivot.empty:
                continue
            plt.figure(figsize=(6, 4))
            sns.heatmap(pivot, annot=True, fmt=".3f", cmap="RdYlGn_r" if metric_name == "eer_mean" else "RdYlGn")
            plt.title(f"{title} por agregador x metrica | N={n_val}")
            plt.tight_layout()
            plt.savefig(os.path.join(OUTPUT_DIR, f"exp3_heatmap_{filename}_N{n_val}.png"), dpi=200)
            plt.close()


def save_convergence_plot(convergence_rows: List[Dict]) -> None:
    """Convergencia del centroide: intra_std vs N"""
    df = pd.DataFrame(convergence_rows)
    if len(df) == 0:
        return
    
    for metric in df["metric"].unique():
        for agg in df["aggregator"].unique():
            sub = df[(df["metric"] == metric) & (df["aggregator"] == agg)].sort_values("N")
            if len(sub) == 0:
                continue
            plt.figure(figsize=(8, 5))
            plt.errorbar(sub["N"], sub["centroid_intra_std_mean"], yerr=sub["centroid_intra_std_std"], marker="o", capsize=4)
            plt.title(f"Convergencia centroide: intra_std vs N | {metric}/{agg}")
            plt.xlabel("N")
            plt.ylabel("Std intra-clase (centroide)")
            plt.grid(alpha=0.3)
            plt.tight_layout()
            plt.savefig(os.path.join(OUTPUT_DIR, f"exp3_convergencia_centroide_{metric}_{agg}.png"), dpi=200)
            plt.close()


def save_embedding_projection(
    person_embeddings: Dict[str, List[ImageEmbedding]], method: str = "pca"
) -> None:
    vectors = []
    labels = []
    for person, items in sorted(person_embeddings.items()):
        for item in items:
            vectors.append(item.embedding)
            labels.append(person)

    X = np.array(vectors)
    if len(X) == 0:
        return

    if method == "pca":
        reducer = PCA(n_components=2)
        coords = reducer.fit_transform(X)
        axis_labels = [
            f"PC1 ({reducer.explained_variance_ratio_[0] * 100:.1f} % var.)",
            f"PC2 ({reducer.explained_variance_ratio_[1] * 100:.1f} % var.)",
        ]
    elif method == "tsne":
        perplexity = min(30.0, max(5.0, (len(X) - 1) / 3.0))
        reducer = TSNE(
            n_components=2,
            perplexity=perplexity,
            init="pca",
            random_state=BASE_SEED,
        )
        coords = reducer.fit_transform(X)
        axis_labels = ["t-SNE 1", "t-SNE 2"]
    else:
        raise ValueError("Projection method must be 'pca' or 'tsne'.")

    unique_labels = sorted(set(labels))
    label_ids = {person: f"I{index:02d}" for index, person in enumerate(unique_labels, 1)}
    palette = sns.color_palette("husl", n_colors=len(unique_labels))
    color_by_person = dict(zip(unique_labels, palette))

    coordinate_rows = []
    for person, coord in zip(labels, coords):
        coordinate_rows.append(
            {
                "identity_id": label_ids[person],
                "person": person,
                "x": float(coord[0]),
                "y": float(coord[1]),
            }
        )
    pd.DataFrame(coordinate_rows).to_csv(
        os.path.join(OUTPUT_DIR, f"exp3_{method}_coordinates.csv"),
        index=False,
    )
    pd.DataFrame(
        [{"identity_id": label_ids[person], "person": person} for person in unique_labels]
    ).to_csv(
        os.path.join(OUTPUT_DIR, f"exp3_{method}_identity_labels.csv"),
        index=False,
    )

    plt.figure(figsize=(15, 11))
    for person in unique_labels:
        idx = [i for i, x in enumerate(labels) if x == person]
        plt.scatter(
            coords[idx, 0],
            coords[idx, 1],
            color=color_by_person[person],
            s=18,
            alpha=0.35,
            edgecolors="none",
        )

        centroid = np.mean(coords[idx], axis=0)
        plt.scatter(
            centroid[0],
            centroid[1],
            color=color_by_person[person],
            s=75,
            edgecolors="black",
            linewidths=0.6,
            zorder=3,
        )
        plt.annotate(
            label_ids[person],
            (centroid[0], centroid[1]),
            xytext=(4, 4),
            textcoords="offset points",
            fontsize=7,
            fontweight="bold",
            bbox={
                "boxstyle": "round,pad=0.15",
                "facecolor": "white",
                "edgecolor": color_by_person[person],
                "alpha": 0.85,
            },
            zorder=4,
        )

    plt.title(
        f"Embeddings 2D ({method.upper()}) - {MODEL_NAME}\n"
        "Puntos: imágenes; etiquetas: centroide de cada identidad"
    )
    plt.xlabel(axis_labels[0])
    plt.ylabel(axis_labels[1])
    plt.grid(alpha=0.2)
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, f"exp3_{method}.png"), dpi=200)
    plt.close()


def save_outlier_sensitivity(separability_rows: List[Dict], metric: str, agg: str) -> None:
    """Outlier sensitivity: max_intra / median_intra per split"""
    df = pd.DataFrame([r for r in separability_rows if r["metric"] == metric and r["aggregator"] == agg])
    if len(df) == 0:
        return
    
    plt.figure(figsize=(8, 5))
    sns.boxplot(data=df, x="N", y="outlier_sensitivity")
    plt.title(f"Sensibilidad a outliers (max/median intra) vs N | {metric}/{agg}")
    plt.xlabel("N")
    plt.ylabel("Ratio max/median")
    plt.grid(alpha=0.3)
    plt.tight_layout()
    plt.savefig(os.path.join(OUTPUT_DIR, f"exp3_outlier_sensitivity_{metric}_{agg}.png"), dpi=200)
    plt.close()


# -----------------------------------------------------------------------------
# MAIN EXPERIMENT
# -----------------------------------------------------------------------------


def run_experiment() -> None:
    ensure_output_dir()
    if DETECTION_FAILURE_POLICY not in {"error", "exclude"}:
        raise ValueError("DETECTION_FAILURE_POLICY must be 'error' or 'exclude'.")
    random.seed(BASE_SEED)
    np.random.seed(BASE_SEED)

    print("=" * 60)
    print("EXPERIMENTO 3: Geometria estadistica del espacio FaceNet")
    print("=" * 60)

    people_images = list_images_by_person(DATASET_PATH)
    # Filtra personas con al menos 2 imágenes (mínimo para split gallery/query)
    people_images = validate_dataset(people_images, required_per_person=2)
    detection_failures: List[Dict[str, str]] = []
    person_embeddings = build_or_load_embeddings(
        people_images,
        EMBEDDINGS_CACHE_FILE,
        detection_failures,
    )

    write_detection_failures(detection_failures)
    insufficient_embeddings = {
        person: len(items)
        for person, items in person_embeddings.items()
        if len(items) < 2
    }
    if insufficient_embeddings:
        raise ValueError(
            "After face-detection filtering, these identities have fewer than "
            f"2 usable images: {insufficient_embeddings}. "
            f"Review {DETECTION_FAILURES_FILE}."
        )
    person_embeddings = {
        person: items for person, items in person_embeddings.items() if items
    }

    labels = sorted(person_embeddings.keys())
    min_images_per_person = min(len(items) for items in person_embeddings.values())

    # Auto-ajusta N_VALUES a lo factible: N <= min_por_persona - 1 (para dejar query)
    global N_VALUES
    feasible_n = sorted({n for n in N_VALUES if n <= min_images_per_person - 1})
    if not feasible_n:
        raise ValueError(
            f"Dataset insuficiente: min imagenes/persona={min_images_per_person}. "
            f"Se necesitan al menos 2 por persona."
        )
    if len(feasible_n) != len(N_VALUES):
        dropped = sorted(set(N_VALUES) - set(feasible_n))
        print(f"\nAdvertencia: N_VALUES ajustado de {N_VALUES} a {feasible_n} "
              f"(descartados {dropped} por falta de imagenes; min/persona={min_images_per_person})")
        N_VALUES = feasible_n

    print(f"\nDataset: {len(person_embeddings)} personas, {min_images_per_person} imagenes/min por persona")
    print(f"N_VALUES (factible): {N_VALUES}")
    print(f"REPETITIONS: {REPETITIONS}")
    print(f"METRICS: {DISTANCE_METRICS}")
    print(f"AGGREGATORS: {GALLERY_AGGREGATORS}")

    # Resultados agregados
    metrics_rows: List[Dict] = []
    separability_rows: List[Dict] = []
    convergence_rows: List[Dict] = []
    summary_rows: List[Dict] = []
    roc_aggregated_by_config: Dict[Tuple[str, str], Dict[int, Dict]] = {}

    # Iterar sobre combinaciones de metrica x agregador
    for metric in DISTANCE_METRICS:
        for agg in GALLERY_AGGREGATORS:
            print(f"\n{'='*60}")
            print(f"CONFIGURACION: metric={metric}, aggregator={agg}")
            print(f"{'='*60}")
            
            config_key = (metric, agg)
            roc_aggregated_by_config[config_key] = {}
            
            config_metrics_rows = []
            config_separability_rows = []
            config_convergence_rows = []
            config_summary_rows = []

            for n_value in N_VALUES:
                n_effective = min(n_value, min_images_per_person - 1)
                if n_effective < 1:
                    raise ValueError(
                        "Dataset must contain at least 2 images per person to build non-overlapping gallery/query splits."
                    )

                if n_effective != n_value:
                    print(f"\nProcesando N={n_value} (ajustado a N efectivo={n_effective})...")
                else:
                    print(f"\nProcesando N={n_value}...")

                cms: List[np.ndarray] = []
                roc_curves_for_n: List[Dict[str, np.ndarray]] = []
                thresholds_dist: List[float] = []
                eer_values: List[float] = []
                tprs_best: List[float] = []
                fprs_best: List[float] = []
                verif_accs_best: List[float] = []

                intra_all_reps: List[float] = []
                inter_all_reps: List[float] = []
                centroid_intra_stds: List[float] = []
                repetition_margins: List[float] = []

                for rep in tqdm(range(REPETITIONS), desc=f"N={n_value}"):
                    rng = np.random.default_rng(stable_seed("gallery", metric, n_value, rep))
                    split = split_gallery_query(person_embeddings, n_gallery=n_effective, rng=rng)

                    # --- Clasificacion multiclase ---
                    y_true: List[str] = []
                    y_pred: List[str] = []

                    for item in split.query:
                        pred = predict_identity(
                            query_emb=item.embedding,
                            gallery=split.gallery,
                            distance_metric=metric,
                            aggregation=agg,
                        )
                        y_true.append(item.person)
                        y_pred.append(pred)

                    metric_data = compute_multiclass_metrics(y_true, y_pred, labels=labels)
                    cm = metric_data.pop("confusion_matrix")
                    cms.append(cm)

                    config_metrics_rows.append(
                        {
                            "metric": metric,
                            "aggregator": agg,
                            "N": n_value,
                            "repetition": rep,
                            **metric_data,
                        }
                    )

                    # --- Separabilidad intra/inter (centroides) ---
                    (
                        intra,
                        inter,
                        _,
                        intra_by_person,
                        inter_by_person,
                    ) = centroid_distances_for_split(split, metric=metric)
                    intra_all_reps.extend(intra)
                    inter_all_reps.extend(inter)

                    person_margins = [
                        float(np.mean(inter_by_person[person]) - np.mean(intra_by_person[person]))
                        for person in labels
                        if intra_by_person[person] and inter_by_person[person]
                    ]
                    repetition_margins.append(float(np.mean(person_margins)))

                    # Convergencia del centroide: std de distancias intra por persona
                    centroid_intra_stds.append(float(np.std(intra)) if intra else np.nan)

                    config_separability_rows.append(
                        {
                            "metric": metric,
                            "aggregator": agg,
                            "aggregator_applied": False,
                            "separability_method": "mean_normalized_centroid",
                            "N": n_value,
                            "repetition": rep,
                            "intra_mean": float(np.mean(intra)) if intra else np.nan,
                            "intra_std": float(np.std(intra)) if intra else np.nan,
                            "intra_median": float(np.median(intra)) if intra else np.nan,
                            "intra_max": float(np.max(intra)) if intra else np.nan,
                            "inter_mean": float(np.mean(inter)) if inter else np.nan,
                            "inter_std": float(np.std(inter)) if inter else np.nan,
                            "margin_inter_minus_intra": float(np.mean(inter) - np.mean(intra)) if intra and inter else np.nan,
                            "outlier_sensitivity": float(np.max(intra) / np.median(intra)) if intra and np.median(intra) > 0 else np.nan,
                        }
                    )

                    # --- Verificacion (ROC/EER) ---
                    calibration_queries, test_queries = split_verification_data(
                        split,
                        rng=np.random.default_rng(
                            stable_seed("verification_split", metric, n_value, rep)
                        ),
                    )
                    y_calibration, score_calibration = build_verification_scores(
                        split_with_queries(split, calibration_queries),
                        metric=metric,
                    )
                    y_test, score_test = build_verification_scores(
                        split_with_queries(split, test_queries),
                        metric=metric,
                    )
                    roc_stats = compute_roc_stats(
                        y_calibration,
                        score_calibration,
                        y_test,
                        score_test,
                    )
                    roc_curves_for_n.append(
                        {
                            "fpr": roc_stats["fpr"],
                            "tpr": roc_stats["tpr"],
                            "auc": roc_stats["auc"],
                        }
                    )
                    thresholds_dist.append(float(roc_stats["best_distance_threshold"]))
                    eer_values.append(float(roc_stats["eer"]))
                    tprs_best.append(float(roc_stats["tpr_at_best_test"]))
                    fprs_best.append(float(roc_stats["fpr_at_best_test"]))
                    verif_accs_best.append(float(roc_stats["verification_accuracy_at_best"]))

                # Agregacion por N
                cm_mean = np.mean(np.array(cms), axis=0)
                save_confusion_heatmap(cm_mean, labels=labels, n_value=n_value, metric=metric, agg=agg)

                roc_agg = aggregate_roc_curves(roc_curves_for_n)
                roc_aggregated_by_config[config_key][n_value] = roc_agg

                df_n = pd.DataFrame([row for row in config_metrics_rows if row["N"] == n_value])
                
                # Bootstrap CI para accuracy y EER
                acc_ci_lower, acc_ci_upper = bootstrap_ci(df_n["accuracy"].values.tolist())
                eer_ci_lower, eer_ci_upper = bootstrap_ci(eer_values)

                summary_row = {
                    "metric": metric,
                    "aggregator": agg,
                    "N": n_value,
                    "N_effective": n_effective,
                    "accuracy_mean": float(df_n["accuracy"].mean()),
                    "accuracy_std": float(df_n["accuracy"].std()),
                    "accuracy_ci_lower": acc_ci_lower,
                    "accuracy_ci_upper": acc_ci_upper,
                    "precision_macro_mean": float(df_n["precision_macro"].mean()),
                    "recall_macro_mean": float(df_n["recall_macro"].mean()),
                    "f1_macro_mean": float(df_n["f1_macro"].mean()),
                    "f1_macro_std": float(df_n["f1_macro"].std()),
                    "auc_mean": float(roc_agg["auc_mean"]),
                    "auc_std": float(roc_agg["auc_std"]),
                    "eer_mean": float(np.mean(eer_values)),
                    "eer_std": float(np.std(eer_values)),
                    "eer_ci_lower": eer_ci_lower,
                    "eer_ci_upper": eer_ci_upper,
                    "youden_distance_threshold_mean": float(np.mean(thresholds_dist)),
                    "youden_distance_threshold_std": float(np.std(thresholds_dist)),
                    "tpr_best_mean": float(np.mean(tprs_best)),
                    "fpr_best_mean": float(np.mean(fprs_best)),
                    "verification_accuracy_best_mean": float(np.mean(verif_accs_best)),
                }
                config_summary_rows.append(summary_row)
                summary_rows.append(summary_row)

                # Test agrupado por repetición; no trata cada par como independiente.
                stat_test = statistical_test_intra_inter(
                    repetition_margins,
                    seed=stable_seed("separability_test", metric, n_value),
                )

                # Convergencia centroide
                config_convergence_rows.append({
                    "metric": metric,
                    "aggregator": agg,
                    "aggregator_applied": False,
                    "separability_method": "mean_normalized_centroid",
                    "N": n_value,
                    "centroid_intra_std_mean": float(np.nanmean(centroid_intra_stds)),
                    "centroid_intra_std_std": float(np.nanstd(centroid_intra_stds)),
                    "mean_margin": stat_test["mean_margin"],
                    "margin_ci_lower": stat_test["margin_ci_lower"],
                    "margin_ci_upper": stat_test["margin_ci_upper"],
                    "p_value": stat_test["p_value"],
                    "p_value_bh_fdr": np.nan,
                    "significant_05": stat_test["significant_at_05"],
                    "significant_01": stat_test["significant_at_01"],
                    "significant_001": stat_test["significant_at_001"],
                    "significant_bh_fdr_05": False,
                })

            # Guardar ROC plot por configuracion
            save_roc_plot(roc_aggregated_by_config[config_key], metric, agg)

            # Extender listas globales
            metrics_rows.extend(config_metrics_rows)
            separability_rows.extend(config_separability_rows)
            convergence_rows.extend(config_convergence_rows)

    # ============================================================
    # GUARDAR RESULTADOS Y GENERAR VISUALIZACIONES GLOBALES
    # ============================================================

    adjust_bh_fdr(convergence_rows, group_keys=("metric", "N"))

    # CSV detallado por repeticion
    metrics_df = pd.DataFrame(metrics_rows)
    metrics_df.to_csv(METRICS_CSV_FILE, index=False)

    separability_df = pd.DataFrame(separability_rows)
    separability_df.to_csv(SEPARABILITY_CSV_FILE, index=False)

    convergence_df = pd.DataFrame(convergence_rows)
    convergence_df.to_csv(CONVERGENCE_CSV_FILE, index=False)

    # Visualizaciones por configuracion
    for metric in DISTANCE_METRICS:
        for agg in GALLERY_AGGREGATORS:
            save_accuracy_vs_n(summary_rows, metric, agg)
            save_eer_vs_n(summary_rows, metric, agg)
            save_margin_vs_n(separability_rows, metric, agg)
            save_intra_distribution_evolution(separability_rows, metric, agg)
            save_outlier_sensitivity(separability_rows, metric, agg)

    # Heatmaps agregador x metrica
    save_heatmap_aggregator_metric(summary_rows)

    # Convergencia centroide
    save_convergence_plot(convergence_rows)

    # Proyecciones globales
    save_embedding_projection(person_embeddings, method="pca")
    save_embedding_projection(person_embeddings, method="tsne")

    # Resumen JSON completo
    summary_payload = {
        "metadata": {
            "created_at": datetime.now(timezone.utc).isoformat(),
            "dataset_path": DATASET_PATH,
            "model_name": MODEL_NAME,
            "detector_backend": DETECTOR_BACKEND,
            "enforce_detection": ENFORCE_DETECTION,
            "n_values": N_VALUES,
            "repetitions": REPETITIONS,
            "base_seed": BASE_SEED,
            "distance_metrics": DISTANCE_METRICS,
            "gallery_aggregators": GALLERY_AGGREGATORS,
            "verification_negative_pairs": "all_gallery_references",
            "verification_threshold_selection": "calibration_queries",
            "verification_evaluation": "test_queries",
            "separability_statistical_unit": "repetition_level_identity_averages",
            "separability_test": "paired_sign_flip",
            "multiple_testing_correction": "benjamini_hochberg_fdr",
            "num_people": len(person_embeddings),
            "images_per_person": {person: len(items) for person, items in person_embeddings.items()},
            "images_embedded": int(
                sum(len(items) for items in person_embeddings.values())
            ),
            "detection_failure_policy": DETECTION_FAILURE_POLICY,
            "detection_failures": detection_failures,
        },
        "summary_by_config": {},
    }

    for metric in DISTANCE_METRICS:
        for agg in GALLERY_AGGREGATORS:
            config_key = f"{metric}_{agg}"
            config_rows = [r for r in summary_rows if r["metric"] == metric and r["aggregator"] == agg]
            summary_payload["summary_by_config"][config_key] = [
                {k: v for k, v in row.items() if k not in ["metric", "aggregator"]}
                for row in config_rows
            ]

    with open(SUMMARY_JSON_FILE, "w", encoding="utf-8") as f:
        json.dump(summary_payload, f, indent=2)

    print("\n" + "=" * 60)
    print("EXPERIMENTO 3 COMPLETADO")
    print("=" * 60)
    print(f"CSV metricas: {METRICS_CSV_FILE}")
    print(f"CSV separabilidad: {SEPARABILITY_CSV_FILE}")
    print(f"CSV convergencia: {CONVERGENCE_CSV_FILE}")
    print(f"JSON resumen: {SUMMARY_JSON_FILE}")
    print(f"Graficos en: {OUTPUT_DIR}/")


if __name__ == "__main__":
    run_experiment()