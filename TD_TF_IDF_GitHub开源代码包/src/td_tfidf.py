from __future__ import annotations

import argparse
import csv
import math
import re
import time
from collections import Counter
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Iterable, List, Tuple

import jieba
import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix, hstack
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression, PassiveAggressiveClassifier, RidgeClassifier
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
from sklearn.svm import LinearSVC


LABELS = ["地层", "构造", "岩浆岩", "矿床"]
RATIOS = ["1-9", "2-8", "3-7", "4-6", "5-5", "6-4", "7-3", "8-2", "9-1"]
SEED = 20260704

HERE = Path(__file__).resolve().parent
PROJECT_ROOT = HERE.parent
DEFAULT_DATA_ROOT = PROJECT_ROOT / "data" / "splits"
DEFAULT_OUT_DIR = PROJECT_ROOT / "outputs"

TOKEN_RE = re.compile(r"[\u4e00-\u9fffA-Za-z]+")
PUNCT_RE = re.compile(r"^[\W_]+$", re.UNICODE)
STOPWORDS = {
    "进行", "主要", "具有", "比较", "发育", "分布", "矿区", "本区", "该区", "工作区",
    "根据", "其中", "以及", "一般", "可能", "左右", "以上", "以下", "之间", "由于",
    "通过", "形成", "特征", "情况", "说明", "如下", "见表", "见图",
}


@dataclass(frozen=True)
class Sample:
    label: str
    text: str
    group: str


@dataclass(frozen=True)
class Mode:
    name: str
    score_append: float = 0.0
    prob_append: float = 0.0
    meta_append: float = 0.0
    term_append: float = 0.0
    term_global_append: float = 0.0


@dataclass
class JiebaPack:
    x_train_tfidf: csr_matrix
    x_test_tfidf: csr_matrix
    x_train_density: csr_matrix
    x_test_density: csr_matrix
    x_train_class_scores: csr_matrix
    x_test_class_scores: csr_matrix
    x_train_class_probs: csr_matrix
    x_test_class_probs: csr_matrix
    x_train_score_meta: csr_matrix
    x_test_score_meta: csr_matrix
    vocab_size: int
    jieba_term_size: int
    top_k_per_class: int
    weight_formula: str


MODES = [
    Mode("TFIDF"),
    Mode("JIEBA_score010", score_append=0.10),
    Mode("JIEBA_score020", score_append=0.20),
    Mode("JIEBA_score030", score_append=0.30),
    Mode("JIEBA_score050", score_append=0.50),
    Mode("JIEBA_score080", score_append=0.80),
    Mode("JIEBA_score100", score_append=1.00),
    Mode("JIEBA_score150", score_append=1.50),
    Mode("JIEBA_prob030", prob_append=0.30),
    Mode("JIEBA_prob050", prob_append=0.50),
    Mode("JIEBA_meta030", meta_append=0.30),
    Mode("JIEBA_score020_prob030", score_append=0.20, prob_append=0.30),
    Mode("JIEBA_score030_prob030", score_append=0.30, prob_append=0.30),
    Mode("JIEBA_score030_prob050", score_append=0.30, prob_append=0.50),
    Mode("JIEBA_score030_meta030", score_append=0.30, meta_append=0.30),
    Mode("JIEBA_score030_prob030_meta030", score_append=0.30, prob_append=0.30, meta_append=0.30),
    Mode("JIEBA_term020", term_append=0.20),
    Mode("JIEBA_term040", term_append=0.40),
    Mode("JIEBA_term060", term_append=0.60),
    Mode("JIEBA_global020", term_global_append=0.20),
    Mode("JIEBA_both_s020_t040", score_append=0.20, term_append=0.40),
    Mode("JIEBA_both_s050_t040", score_append=0.50, term_append=0.40),
    Mode("JIEBA_all_s020_t040_g020", score_append=0.20, term_append=0.40, term_global_append=0.20),
]


def norm_text(value) -> str:
    if value is None:
        return ""
    text = str(value)
    if text.lower() == "nan":
        return ""
    return " ".join(text.replace("\r", " ").replace("\n", " ").split())


def read_csv_smart(path: Path) -> List[Sample]:
    rows: List[Sample] = []
    with path.open("r", encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        fieldnames = reader.fieldnames or []
        text_col = next((c for c in ["paragraph_text", "text", "text_preview", "sec_text", "content"] if c in fieldnames), None)
        if not text_col or "label" not in fieldnames:
            raise ValueError(f"{path} missing text/label columns: {fieldnames}")
        for r in reader:
            label = norm_text(r.get("label"))
            text = norm_text(r.get(text_col))
            if label not in LABELS or not text:
                continue
            group = norm_text(r.get("section_uid") or r.get("db_name") or r.get("filename") or r.get("paragraph_uid"))
            rows.append(Sample(label=label, text=text, group=group or str(len(rows))))
    return rows


def ratio_files(data_root: Path, ratio: str) -> Tuple[Path, Path]:
    folder = data_root / ratio
    train = folder / f"{ratio}_训练段落.csv"
    test = folder / f"{ratio}_测试段落.csv"
    if train.exists() and test.exists():
        return train, test
    train_hits = [p for p in folder.glob("*.csv") if "训练" in p.name]
    test_hits = [p for p in folder.glob("*.csv") if "测试" in p.name]
    if not train_hits or not test_hits:
        raise FileNotFoundError(f"{folder} missing train/test csv")
    return train_hits[0], test_hits[0]


def build_vectorizer() -> TfidfVectorizer:
    return TfidfVectorizer(
        analyzer="char",
        ngram_range=(2, 4),
        min_df=2,
        max_df=0.95,
        max_features=220000,
        sublinear_tf=True,
        dtype=np.float32,
    )


def make_classifier(name: str):
    m = re.fullmatch(r"PA_c(\d+)_avg", name)
    if m:
        c_value = int(m.group(1)) / 100.0
        return PassiveAggressiveClassifier(
            C=c_value,
            average=True,
            class_weight="balanced",
            random_state=SEED,
            max_iter=2400,
            tol=1e-4,
        )
    m = re.fullmatch(r"LinearSVM_c(\d+)", name)
    if m:
        c_value = int(m.group(1)) / 100.0
        return LinearSVC(C=c_value, random_state=42, max_iter=10000)
    m = re.fullmatch(r"LR_c(\d+)", name)
    if m:
        c_value = int(m.group(1)) / 100.0
        return LogisticRegression(C=c_value, max_iter=2000, random_state=SEED, class_weight="balanced")
    m = re.fullmatch(r"Ridge_a(\d+)", name)
    if m:
        alpha = int(m.group(1)) / 100.0
        return RidgeClassifier(alpha=alpha, class_weight="balanced")
    if name == "PA_c125_avg":
        return PassiveAggressiveClassifier(
            C=1.25,
            average=True,
            class_weight="balanced",
            random_state=SEED,
            max_iter=2400,
            tol=1e-4,
        )
    if name == "LinearSVM_c075":
        return LinearSVC(C=0.75, random_state=42, max_iter=10000)
    if name == "LR_c400":
        return LogisticRegression(C=4.0, max_iter=2000, random_state=SEED, class_weight="balanced")
    if name == "RidgeClassifier":
        return RidgeClassifier(alpha=1.0, class_weight="balanced")
    raise ValueError(name)


def tokenize(text: str) -> List[str]:
    out: List[str] = []
    for raw in jieba.lcut(text, cut_all=False):
        token = raw.strip()
        if not token or token in STOPWORDS:
            continue
        if len(token) < 2 or len(token) > 12:
            continue
        if token.isdigit() or PUNCT_RE.match(token):
            continue
        if not TOKEN_RE.search(token):
            continue
        out.append(token)
    return out


def normalize_vector(values: np.ndarray) -> np.ndarray:
    values = np.nan_to_num(values.astype(np.float64), nan=0.0, posinf=0.0, neginf=0.0)
    positive = values[values > 0]
    if positive.size == 0:
        return values.astype(np.float32, copy=False)
    cap = float(np.percentile(positive, 95))
    if cap <= 0:
        cap = float(positive.max())
    if cap > 0:
        values = np.clip(values / cap, 0.0, 1.0)
    return values.astype(np.float32, copy=False)


def calc_term_weight(formula: str, cnt: int, dens: float, other_dens: float, logratio: float, coverage: float) -> float:
    gain = max(0.0, logratio)
    if gain <= 0:
        return 0.0
    if formula == "sqrt_cov":
        return gain * math.sqrt(max(dens, 0.0)) * math.sqrt(max(coverage, 1e-12))
    if formula == "sqrt_nocov":
        return gain * math.sqrt(max(dens, 0.0))
    if formula == "density_cov":
        return gain * max(dens, 0.0) * math.sqrt(max(coverage, 1e-12))
    if formula == "density_nocov":
        return gain * max(dens, 0.0)
    if formula == "logtf_cov":
        return gain * math.log1p(max(cnt, 0)) * math.sqrt(max(coverage, 1e-12))
    if formula == "odds_cov":
        odds = (dens + 1e-12) / (dens + other_dens + 1e-12)
        return gain * odds * math.sqrt(max(coverage, 1e-12))
    raise ValueError(f"unknown weight formula: {formula}")


def learn_jieba_density(
    train: List[Sample],
    top_k_per_class: int,
    min_df: int,
    weight_formula: str,
) -> Tuple[Dict[str, int], Dict[str, np.ndarray], np.ndarray]:
    class_tf = {label: Counter() for label in LABELS}
    class_df = {label: Counter() for label in LABELS}
    class_chars = Counter()
    class_docs = Counter()

    for s in train:
        terms = tokenize(s.text)
        if not terms:
            continue
        counts = Counter(terms)
        class_tf[s.label].update(counts)
        class_df[s.label].update(counts.keys())
        class_chars[s.label] += max(len(s.text), 1)
        class_docs[s.label] += 1

    total_tf = Counter()
    total_df = Counter()
    total_chars = sum(class_chars.values())
    for label in LABELS:
        total_tf.update(class_tf[label])
        total_df.update(class_df[label])

    eps = 1e-12
    selected_terms = set()
    label_term_weights: Dict[str, Dict[str, float]] = {label: {} for label in LABELS}
    for label in LABELS:
        scored = []
        for term, cnt in class_tf[label].items():
            if total_df[term] < min_df:
                continue
            flen = len(term)
            dens = cnt * flen / max(class_chars[label], 1)
            other_cnt = total_tf[term] - cnt
            other_chars = max(total_chars - class_chars[label], 1)
            other_dens = other_cnt * flen / other_chars
            logratio = math.log((dens + eps) / (other_dens + eps))
            coverage = class_df[label][term] / max(class_docs[label], 1)
            weight = calc_term_weight(weight_formula, cnt, dens, other_dens, logratio, coverage)
            if weight > 0:
                scored.append((weight, term))
        scored.sort(reverse=True)
        for weight, term in scored[:top_k_per_class]:
            selected_terms.add(term)
            label_term_weights[label][term] = weight

    vocab = {term: i for i, term in enumerate(sorted(selected_terms))}
    class_weights = {label: np.zeros(len(vocab), dtype=np.float64) for label in LABELS}
    global_weights = np.zeros(len(vocab), dtype=np.float64)
    for label in LABELS:
        for term, weight in label_term_weights[label].items():
            col = vocab.get(term)
            if col is None:
                continue
            class_weights[label][col] = weight
            global_weights[col] = max(global_weights[col], weight)

    class_weights = {label: normalize_vector(values) for label, values in class_weights.items()}
    global_weights = normalize_vector(global_weights)
    return vocab, class_weights, global_weights


def build_density_matrix(samples: List[Sample], vocab: Dict[str, int]) -> csr_matrix:
    data = []
    rows = []
    cols = []
    for row, s in enumerate(samples):
        counts = Counter(t for t in tokenize(s.text) if t in vocab)
        denom = max(len(s.text), 1)
        for term, cnt in counts.items():
            rows.append(row)
            cols.append(vocab[term])
            data.append(cnt * len(term) / denom)
    return csr_matrix((data, (rows, cols)), shape=(len(samples), len(vocab)), dtype=np.float32)


def build_class_score_matrix(x_density: csr_matrix, class_weights: Dict[str, np.ndarray]) -> csr_matrix:
    if x_density.shape[1] == 0:
        return csr_matrix((x_density.shape[0], len(LABELS)), dtype=np.float32)
    cols = []
    for label in LABELS:
        score = x_density.multiply(class_weights[label]).sum(axis=1)
        cols.append(csr_matrix(np.asarray(score, dtype=np.float32)))
    return hstack(cols, format="csr")


def build_score_derivative_matrices(score_matrix: csr_matrix) -> Tuple[csr_matrix, csr_matrix]:
    """Build normalized class evidence and compact confidence features.

    The raw class score is useful but its absolute scale changes by paragraph
    length and available tokens. These derivative features preserve the same
    density evidence while making the class boundary easier for a linear model.
    """
    scores = score_matrix.toarray().astype(np.float64)
    if scores.size == 0:
        return (
            csr_matrix((score_matrix.shape[0], len(LABELS)), dtype=np.float32),
            csr_matrix((score_matrix.shape[0], 4), dtype=np.float32),
        )
    row_sum = scores.sum(axis=1, keepdims=True)
    probs = np.divide(scores, row_sum + 1e-12, out=np.zeros_like(scores), where=row_sum > 0)

    sorted_scores = np.sort(scores, axis=1)
    max_score = sorted_scores[:, -1]
    second_score = sorted_scores[:, -2] if scores.shape[1] >= 2 else np.zeros(scores.shape[0])
    margin = max_score - second_score
    coverage = (scores > 0).sum(axis=1) / max(scores.shape[1], 1)
    entropy = -(probs * np.log(probs + 1e-12)).sum(axis=1) / math.log(max(scores.shape[1], 2))
    meta = np.vstack([max_score, margin, coverage, entropy]).T

    # Column-wise robust scaling keeps these small side-channel features from
    # overwhelming the high-dimensional TF-IDF space.
    for col in range(meta.shape[1]):
        positive = meta[:, col][meta[:, col] > 0]
        if positive.size:
            cap = float(np.percentile(positive, 95))
            if cap > 0:
                meta[:, col] = np.clip(meta[:, col] / cap, 0.0, 1.0)
    return csr_matrix(probs.astype(np.float32)), csr_matrix(meta.astype(np.float32))


def prepare_pack(train: List[Sample], test: List[Sample], top_k_per_class: int, min_df: int, weight_formula: str) -> JiebaPack:
    vectorizer = build_vectorizer()
    x_train_tfidf = vectorizer.fit_transform([s.text for s in train])
    x_test_tfidf = vectorizer.transform([s.text for s in test])

    vocab, class_weights, global_weights = learn_jieba_density(train, top_k_per_class, min_df, weight_formula)
    x_train_density = build_density_matrix(train, vocab)
    x_test_density = build_density_matrix(test, vocab)

    weighted_train_parts = []
    weighted_test_parts = []
    if len(vocab) > 0:
        weighted_train_parts.append(x_train_density.multiply(global_weights))
        weighted_test_parts.append(x_test_density.multiply(global_weights))
        for label in LABELS:
            weighted_train_parts.append(x_train_density.multiply(class_weights[label]))
            weighted_test_parts.append(x_test_density.multiply(class_weights[label]))
    if weighted_train_parts:
        x_train_weighted_density = hstack(weighted_train_parts, format="csr")
        x_test_weighted_density = hstack(weighted_test_parts, format="csr")
    else:
        x_train_weighted_density = csr_matrix((len(train), 0), dtype=np.float32)
        x_test_weighted_density = csr_matrix((len(test), 0), dtype=np.float32)

    x_train_class_scores = build_class_score_matrix(x_train_density, class_weights)
    x_test_class_scores = build_class_score_matrix(x_test_density, class_weights)
    x_train_class_probs, x_train_score_meta = build_score_derivative_matrices(x_train_class_scores)
    x_test_class_probs, x_test_score_meta = build_score_derivative_matrices(x_test_class_scores)
    return JiebaPack(
        x_train_tfidf=x_train_tfidf,
        x_test_tfidf=x_test_tfidf,
        x_train_density=x_train_weighted_density,
        x_test_density=x_test_weighted_density,
        x_train_class_scores=x_train_class_scores,
        x_test_class_scores=x_test_class_scores,
        x_train_class_probs=x_train_class_probs,
        x_test_class_probs=x_test_class_probs,
        x_train_score_meta=x_train_score_meta,
        x_test_score_meta=x_test_score_meta,
        vocab_size=len(vectorizer.vocabulary_),
        jieba_term_size=len(vocab),
        top_k_per_class=top_k_per_class,
        weight_formula=weight_formula,
    )


def matrices_from_pack(pack: JiebaPack, mode: Mode) -> Tuple[csr_matrix, csr_matrix]:
    train_parts = [pack.x_train_tfidf]
    test_parts = [pack.x_test_tfidf]
    if mode.term_append > 0 and pack.x_train_density.shape[1] > 0:
        train_parts.append(pack.x_train_density.multiply(mode.term_append))
        test_parts.append(pack.x_test_density.multiply(mode.term_append))
    if mode.term_global_append > 0 and pack.x_train_density.shape[1] > 0:
        # The first block in x_density is global evidence. Keep it as an independent channel.
        n_terms = pack.jieba_term_size
        train_parts.append(pack.x_train_density[:, :n_terms].multiply(mode.term_global_append))
        test_parts.append(pack.x_test_density[:, :n_terms].multiply(mode.term_global_append))
    if mode.score_append > 0:
        train_parts.append(pack.x_train_class_scores.multiply(mode.score_append))
        test_parts.append(pack.x_test_class_scores.multiply(mode.score_append))
    if mode.prob_append > 0:
        train_parts.append(pack.x_train_class_probs.multiply(mode.prob_append))
        test_parts.append(pack.x_test_class_probs.multiply(mode.prob_append))
    if mode.meta_append > 0:
        train_parts.append(pack.x_train_score_meta.multiply(mode.meta_append))
        test_parts.append(pack.x_test_score_meta.multiply(mode.meta_append))
    return hstack(train_parts, format="csr"), hstack(test_parts, format="csr")


def metric_row(y_true: List[str], y_pred: List[str]) -> dict:
    out = {
        "accuracy": accuracy_score(y_true, y_pred),
        "macro_precision": precision_score(y_true, y_pred, labels=LABELS, average="macro", zero_division=0),
        "macro_recall": recall_score(y_true, y_pred, labels=LABELS, average="macro", zero_division=0),
        "macro_f1": f1_score(y_true, y_pred, labels=LABELS, average="macro", zero_division=0),
        "weighted_f1": f1_score(y_true, y_pred, labels=LABELS, average="weighted", zero_division=0),
    }
    for label, value in zip(LABELS, f1_score(y_true, y_pred, labels=LABELS, average=None, zero_division=0)):
        out[f"{label}_f1"] = float(value)
    return out


def fit_eval(pack: JiebaPack, y_train: List[str], y_test: List[str], clf_name: str, mode: Mode) -> Tuple[dict, float]:
    start = time.perf_counter()
    x_train, x_test = matrices_from_pack(pack, mode)
    clf = make_classifier(clf_name)
    clf.fit(x_train, y_train)
    pred = clf.predict(x_test)
    return metric_row(y_test, list(pred)), time.perf_counter() - start


def run_one(data_root: Path, ratio: str, clf_name: str, modes: List[Mode], top_k_per_class: int, min_df: int, weight_formula: str) -> List[dict]:
    train_path, test_path = ratio_files(data_root, ratio)
    train = read_csv_smart(train_path)
    test = read_csv_smart(test_path)
    y_train = [s.label for s in train]
    y_test = [s.label for s in test]
    start_pack = time.perf_counter()
    pack = prepare_pack(train, test, top_k_per_class, min_df, weight_formula)
    pack_seconds = time.perf_counter() - start_pack
    rows = []
    base_metrics = None
    for mode in modes:
        metrics, seconds = fit_eval(pack, y_train, y_test, clf_name, mode)
        if mode.name == "TFIDF":
            base_metrics = metrics
        row = {
            "ratio": ratio,
            "classifier": clf_name,
            "mode": mode.name,
            "train_n": len(train),
            "test_n": len(test),
            "tfidf_ngram": "2-4",
            "tfidf_max_features": 220000,
            "tfidf_vocab_size": pack.vocab_size,
            "jieba_top_k_per_class": top_k_per_class,
            "jieba_min_df": min_df,
            "jieba_weight_formula": weight_formula,
            "jieba_term_size": pack.jieba_term_size,
            "feature_prepare_seconds": pack_seconds,
            "fit_predict_seconds": seconds,
            "total_seconds": pack_seconds + seconds,
            **metrics,
        }
        rows.append(row)
    if base_metrics:
        for row in rows:
            for key in ["accuracy", "macro_precision", "macro_recall", "macro_f1", "weighted_f1"] + [f"{x}_f1" for x in LABELS]:
                row[f"delta_{key}"] = row[key] - base_metrics[key]
    return rows


def write_outputs(rows: List[dict], out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    df = pd.DataFrame(rows)
    df.to_csv(out_dir / "td_tfidf_by_ratio.csv", index=False, encoding="utf-8-sig")
    avg = df.groupby(["classifier", "mode"], as_index=False).mean(numeric_only=True)
    avg.to_csv(out_dir / "td_tfidf_average_summary.csv", index=False, encoding="utf-8-sig")
    best = avg.sort_values(["classifier", "macro_f1", "accuracy"], ascending=[True, False, False]).groupby("classifier").head(3)
    best.to_csv(out_dir / "td_tfidf_top3_by_classifier.csv", index=False, encoding="utf-8-sig")
    pivot = df.pivot_table(index=["classifier", "mode"], columns="ratio", values="macro_f1", aggfunc="first")
    pivot = pivot[[r for r in RATIOS if r in pivot.columns]]
    means = df.groupby(["classifier", "mode"])[["accuracy", "macro_precision", "macro_recall", "macro_f1", "weighted_f1", "total_seconds"]].mean()
    pivot = pivot.join(means.rename(columns={
        "accuracy": "平均Accuracy",
        "macro_precision": "平均Macro-Precision",
        "macro_recall": "平均Macro-Recall",
        "macro_f1": "平均Macro-F1",
        "weighted_f1": "平均Weighted-F1",
        "total_seconds": "平均耗时s",
    }))
    pivot.reset_index().to_csv(out_dir / "td_tfidf_macro_f1_wide_table.csv", index=False, encoding="utf-8-sig")
    try:
        with pd.ExcelWriter(out_dir / "td_tfidf_experiment_tables.xlsx", engine="openpyxl") as writer:
            df.to_excel(writer, sheet_name="by_ratio", index=False)
            avg.to_excel(writer, sheet_name="average_summary", index=False)
            best.to_excel(writer, sheet_name="top3_by_classifier", index=False)
            pivot.reset_index().to_excel(writer, sheet_name="wide_table", index=False)
    except Exception as exc:
        print(f"[WARN] Excel export skipped: {exc}", flush=True)


def parse_csv_arg(value: str, default: Iterable[str]) -> List[str]:
    if not value:
        return list(default)
    return [x.strip() for x in value.split(",") if x.strip()]


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--data-root", default=str(DEFAULT_DATA_ROOT), help="Root directory containing ratio folders such as 1-9, 2-8, ...")
    parser.add_argument("--ratios", default=",".join(RATIOS))
    parser.add_argument("--classifiers", default="PA_c075_avg,LinearSVM_c075,Ridge_a100,LR_c100")
    parser.add_argument("--mode-names", default="TFIDF,JIEBA_score030")
    parser.add_argument("--top-k-per-class", type=int, default=1200)
    parser.add_argument("--min-df", type=int, default=2)
    parser.add_argument(
        "--weight-formula",
        default="logtf_cov",
        choices=["sqrt_cov", "sqrt_nocov", "density_cov", "density_nocov", "logtf_cov", "odds_cov"],
    )
    parser.add_argument("--out-dir", default=str(DEFAULT_OUT_DIR))
    args = parser.parse_args()

    data_root = Path(args.data_root)
    ratios = parse_csv_arg(args.ratios, RATIOS)
    classifiers = parse_csv_arg(args.classifiers, [])
    mode_names = set(parse_csv_arg(args.mode_names, [m.name for m in MODES]))
    modes = [m for m in MODES if m.name in mode_names]
    out_dir = Path(args.out_dir)

    rows: List[dict] = []
    total = len(ratios) * len(classifiers)
    done = 0
    for ratio in ratios:
        for clf_name in classifiers:
            done += 1
            print(f"[{done}/{total}] ratio={ratio} classifier={clf_name}", flush=True)
            rows.extend(run_one(data_root, ratio, clf_name, modes, args.top_k_per_class, args.min_df, args.weight_formula))
            write_outputs(rows, out_dir)
    print(f"done: {out_dir}", flush=True)


if __name__ == "__main__":
    main()
