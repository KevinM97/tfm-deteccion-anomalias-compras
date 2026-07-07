"""
TFM Kevin Mina - Capítulo 5
Comparativa de detección de anomalías en compras/facturación con dataset real de procurement.

Dataset principal:
- Kaggle: shahriarkabir/procurement-kpi-analysis-dataset
- Archivo esperado: Procurement KPI Analysis Dataset.csv

Uso:
1) Instalar dependencias:
   pip install pandas numpy scikit-learn tensorflow matplotlib kagglehub openpyxl

2) Ejecutar descarga automática desde Kaggle:
   python run_tfm_comparativa_real.py

3) O ejecutar con CSV descargado manualmente:
   python run_tfm_comparativa_real.py --csv "Procurement KPI Analysis Dataset.csv"

Salidas:
- resultados_modelos.csv
- recall_topk.csv
- top_anomalias_<modelo>.csv
- figuras PNG para el capítulo 5
"""

import argparse
import os
import re
import time
import warnings
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.compose import ColumnTransformer
from sklearn.ensemble import IsolationForest
from sklearn.impute import SimpleImputer
from sklearn.metrics import average_precision_score, f1_score, precision_score, recall_score, roc_auc_score, precision_recall_curve, roc_curve
from sklearn.model_selection import train_test_split
from sklearn.neighbors import LocalOutlierFactor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, RobustScaler
from sklearn.svm import OneClassSVM

warnings.filterwarnings("ignore")

RANDOM_STATE = 42
np.random.seed(RANDOM_STATE)


def clean_col(name):
    name = str(name).strip().lower()
    name = re.sub(r"[^a-z0-9]+", "_", name)
    return name.strip("_")


def find_or_download_dataset(csv_arg=None, dataset_slug="shahriarkabir/procurement-kpi-analysis-dataset"):
    if csv_arg:
        csv_path = Path(csv_arg)
        if not csv_path.exists():
            raise FileNotFoundError(f"No se encontró el archivo indicado: {csv_path}")
        return csv_path

    try:
        import kagglehub
    except ImportError as exc:
        raise ImportError(
            "No está instalado kagglehub. Ejecuta: pip install kagglehub\n"
            "También puedes descargar el CSV manualmente desde Kaggle y ejecutar con --csv ruta/al/archivo.csv"
        ) from exc

    dataset_dir = Path(kagglehub.dataset_download(dataset_slug))
    csv_files = list(dataset_dir.rglob("*.csv"))
    excel_files = list(dataset_dir.rglob("*.xlsx")) + list(dataset_dir.rglob("*.xls"))

    if csv_files:
        preferred = [f for f in csv_files if "procurement" in f.name.lower()]
        return preferred[0] if preferred else csv_files[0]

    if excel_files:
        return excel_files[0]

    raise FileNotFoundError(f"No se encontraron archivos CSV/Excel en {dataset_dir}")


def load_dataset(path):
    path = Path(path)
    if path.suffix.lower() == ".csv":
        df = pd.read_csv(path)
    elif path.suffix.lower() in [".xlsx", ".xls"]:
        df = pd.read_excel(path)
    else:
        raise ValueError(f"Formato no soportado: {path.suffix}")

    df.columns = [clean_col(c) for c in df.columns]
    return df


def enrich_features(df):
    df = df.copy()

    # Fechas: se conservan como variables derivadas y luego se eliminan las columnas crudas.
    date_cols = [c for c in df.columns if "date" in c or "fecha" in c]
    parsed_date_cols = []
    for col in date_cols:
        parsed = pd.to_datetime(df[col], errors="coerce")
        if parsed.notna().mean() > 0.5:
            df[col] = parsed
            df[f"{col}_year"] = parsed.dt.year
            df[f"{col}_month"] = parsed.dt.month
            df[f"{col}_dayofweek"] = parsed.dt.dayofweek
            parsed_date_cols.append(col)

    # Diferencia entre fecha de pedido y fecha de entrega, si existen.
    order_candidates = [c for c in parsed_date_cols if "order" in c or "pedido" in c]
    delivery_candidates = [c for c in parsed_date_cols if "delivery" in c or "entrega" in c]
    if order_candidates and delivery_candidates:
        order_col = order_candidates[0]
        delivery_col = delivery_candidates[0]
        df["delivery_days"] = (df[delivery_col] - df[order_col]).dt.days

    # Variables derivadas de compras/facturación.
    quantity_cols = [c for c in df.columns if c in ["quantity", "cantidad"] or "quantity" in c or "cantidad" in c]
    unit_price_cols = [c for c in df.columns if "unit_price" in c or "precio_unitario" in c or "unit" in c and "price" in c]
    negotiated_price_cols = [c for c in df.columns if "negotiated" in c or "negociado" in c]
    defective_cols = [c for c in df.columns if "defective" in c or "defect" in c or "defectuoso" in c]

    if quantity_cols and unit_price_cols:
        q = quantity_cols[0]
        up = unit_price_cols[0]
        df["gross_amount"] = pd.to_numeric(df[q], errors="coerce") * pd.to_numeric(df[up], errors="coerce")

    if quantity_cols and negotiated_price_cols:
        q = quantity_cols[0]
        np_col = negotiated_price_cols[0]
        df["negotiated_amount"] = pd.to_numeric(df[q], errors="coerce") * pd.to_numeric(df[np_col], errors="coerce")

    if "gross_amount" in df.columns and "negotiated_amount" in df.columns:
        df["saving_amount"] = df["gross_amount"] - df["negotiated_amount"]
        df["saving_pct"] = df["saving_amount"] / df["gross_amount"].replace(0, np.nan)

    if quantity_cols and defective_cols:
        q = quantity_cols[0]
        d = defective_cols[0]
        df["defect_rate"] = pd.to_numeric(df[d], errors="coerce") / pd.to_numeric(df[q], errors="coerce").replace(0, np.nan)

    # Eliminar columnas de fecha crudas porque el preprocesador trabajará con numéricas/categóricas.
    for col in parsed_date_cols:
        df.drop(columns=col, inplace=True)

    return df


def inject_controlled_anomalies(df, anomaly_ratio=0.15):
    """Crea anomalías controladas a partir de registros reales.
    La base original se mantiene como comportamiento normal y las copias modificadas se usan como anomalías de referencia.
    """
    rng = np.random.default_rng(RANDOM_STATE)
    base = df.copy()
    base["tfm_label_anomalia"] = 0
    base["tfm_tipo_anomalia"] = "normal"

    n_anom = max(30, int(len(base) * anomaly_ratio))
    anomalies = base.sample(n=n_anom, replace=True, random_state=RANDOM_STATE).copy()
    anomalies["tfm_label_anomalia"] = 1

    numeric_cols = anomalies.select_dtypes(include=[np.number]).columns.tolist()
    numeric_cols = [c for c in numeric_cols if c not in ["tfm_label_anomalia"]]

    amount_like = [c for c in numeric_cols if any(k in c for k in ["amount", "price", "cost", "spend", "value", "precio", "importe"])]
    quantity_like = [c for c in numeric_cols if any(k in c for k in ["quantity", "cantidad"])]
    delay_like = [c for c in numeric_cols if any(k in c for k in ["delivery_days", "delay", "dias"])]
    defect_like = [c for c in numeric_cols if any(k in c for k in ["defect", "defective", "defect_rate"])]
    compliance_cols = [c for c in anomalies.columns if "compliance" in c or "cumplimiento" in c]

    anomaly_types = rng.choice(
        ["importe_atipico", "cantidad_atipica", "retraso_entrega", "defectos_atipicos", "incumplimiento_alto_valor"],
        size=len(anomalies),
        replace=True,
    )
    anomalies["tfm_tipo_anomalia"] = anomaly_types

    for idx, row_type in zip(anomalies.index, anomaly_types):
        if row_type == "importe_atipico" and amount_like:
            factor = rng.uniform(3.0, 8.0)
            for col in amount_like:
                anomalies.loc[idx, col] = anomalies.loc[idx, col] * factor

        elif row_type == "cantidad_atipica" and quantity_like:
            factor = rng.uniform(4.0, 10.0)
            for col in quantity_like:
                anomalies.loc[idx, col] = anomalies.loc[idx, col] * factor

        elif row_type == "retraso_entrega" and delay_like:
            for col in delay_like:
                anomalies.loc[idx, col] = anomalies.loc[idx, col] + rng.integers(30, 91)

        elif row_type == "defectos_atipicos" and defect_like:
            for col in defect_like:
                if "rate" in col:
                    anomalies.loc[idx, col] = rng.uniform(0.30, 0.80)
                else:
                    current = anomalies.loc[idx, col]
                    anomalies.loc[idx, col] = current * rng.uniform(3.0, 6.0) if pd.notna(current) else rng.integers(50, 200)

        elif row_type == "incumplimiento_alto_valor":
            if amount_like:
                for col in amount_like:
                    anomalies.loc[idx, col] = anomalies.loc[idx, col] * rng.uniform(2.0, 5.0)
            for col in compliance_cols:
                anomalies.loc[idx, col] = "No"

    full = pd.concat([base, anomalies], ignore_index=True)
    return full


def prepare_train_test(df_labeled):
    # Entrenamiento: solo registros reales normales.
    normal = df_labeled[df_labeled["tfm_label_anomalia"] == 0].copy()
    normal_train, normal_test = train_test_split(normal, test_size=0.30, random_state=RANDOM_STATE)
    anomalies = df_labeled[df_labeled["tfm_label_anomalia"] == 1].copy()
    test = pd.concat([normal_test, anomalies], ignore_index=True)
    test = test.sample(frac=1, random_state=RANDOM_STATE).reset_index(drop=True)
    return normal_train.reset_index(drop=True), test


def build_preprocessor(X_train):
    # Eliminar identificadores puros.
    id_like = [c for c in X_train.columns if c.endswith("_id") or c in ["id", "po_id", "invoice_id", "document_id"]]
    X_train = X_train.drop(columns=id_like, errors="ignore")

    numeric_cols = X_train.select_dtypes(include=[np.number]).columns.tolist()
    categorical_cols = [c for c in X_train.columns if c not in numeric_cols]

    numeric_pipe = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="median")),
        ("scaler", RobustScaler())
    ])

    # Compatibilidad con versiones nuevas y antiguas de scikit-learn.
    try:
        encoder = OneHotEncoder(handle_unknown="ignore", sparse_output=False, max_categories=25)
    except TypeError:
        encoder = OneHotEncoder(handle_unknown="ignore", sparse=False)

    categorical_pipe = Pipeline(steps=[
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", encoder)
    ])

    preprocessor = ColumnTransformer(
        transformers=[
            ("num", numeric_pipe, numeric_cols),
            ("cat", categorical_pipe, categorical_cols),
        ],
        remainder="drop",
        verbose_feature_names_out=False,
    )
    return preprocessor, id_like


def get_scores_sklearn(model, X_train, X_test, model_name):
    start = time.time()
    model.fit(X_train)
    train_time = time.time() - start

    start = time.time()
    if hasattr(model, "decision_function"):
        raw = model.decision_function(X_test)
        scores = -raw
    elif hasattr(model, "score_samples"):
        scores = -model.score_samples(X_test)
    else:
        raise ValueError(f"El modelo {model_name} no tiene método de puntuación compatible")
    pred_time = time.time() - start
    return scores, train_time, pred_time


def get_scores_autoencoder(X_train, X_test, epochs=100, batch_size=32):
    try:
        import tensorflow as tf
        from tensorflow.keras import layers, models, callbacks
    except ImportError as exc:
        raise ImportError("TensorFlow no está instalado. Ejecuta: pip install tensorflow") from exc

    tf.keras.utils.set_random_seed(RANDOM_STATE)
    input_dim = X_train.shape[1]
    h1 = max(8, min(64, input_dim // 2 if input_dim >= 2 else 8))
    h2 = max(4, min(32, input_dim // 4 if input_dim >= 4 else 4))
    latent = max(2, min(16, input_dim // 8 if input_dim >= 8 else 2))

    model = models.Sequential([
        layers.Input(shape=(input_dim,)),
        layers.Dense(h1, activation="relu"),
        layers.Dense(h2, activation="relu"),
        layers.Dense(latent, activation="relu"),
        layers.Dense(h2, activation="relu"),
        layers.Dense(h1, activation="relu"),
        layers.Dense(input_dim, activation="linear"),
    ])
    model.compile(optimizer="adam", loss="mse")

    early_stop = callbacks.EarlyStopping(monitor="val_loss", patience=10, restore_best_weights=True)

    start = time.time()
    model.fit(
        X_train,
        X_train,
        validation_split=0.20,
        epochs=epochs,
        batch_size=batch_size,
        verbose=0,
        callbacks=[early_stop],
    )
    train_time = time.time() - start

    start = time.time()
    recon = model.predict(X_test, verbose=0)
    scores = np.mean(np.square(X_test - recon), axis=1)
    pred_time = time.time() - start
    return scores, train_time, pred_time


def evaluate_scores(y_true, scores, model_name, train_time, pred_time):
    y_true = np.asarray(y_true).astype(int)
    scores = np.asarray(scores)
    n_expected = max(1, int(y_true.sum()))
    threshold = np.sort(scores)[-n_expected]
    y_pred = (scores >= threshold).astype(int)

    return {
        "modelo": model_name,
        "precision": precision_score(y_true, y_pred, zero_division=0),
        "recall": recall_score(y_true, y_pred, zero_division=0),
        "f1_score": f1_score(y_true, y_pred, zero_division=0),
        "roc_auc": roc_auc_score(y_true, scores),
        "pr_auc": average_precision_score(y_true, scores),
        "tiempo_entrenamiento_seg": train_time,
        "tiempo_prediccion_seg": pred_time,
        "umbral_top_n": threshold,
        "n_anomalias_top_n": n_expected,
    }, y_pred


def recall_at_k(y_true, scores, k):
    y_true = np.asarray(y_true).astype(int)
    k = min(k, len(y_true))
    idx = np.argsort(scores)[::-1][:k]
    total = max(1, y_true.sum())
    return y_true[idx].sum() / total


def plot_class_distribution(df_labeled, out_dir):
    counts = df_labeled["tfm_label_anomalia"].value_counts().sort_index()
    labels = ["Normal", "Anomalía controlada"]
    plt.figure(figsize=(7, 4))
    plt.bar(labels, counts.values)
    plt.title("Distribución de registros normales y anomalías controladas")
    plt.ylabel("Número de registros")
    plt.tight_layout()
    path = out_dir / "figura_1_distribucion_clases.png"
    plt.savefig(path, dpi=150)
    plt.close()
    return path


def plot_metric_comparison(results_df, out_dir):
    metrics = ["precision", "recall", "f1_score", "roc_auc", "pr_auc"]
    x = np.arange(len(results_df["modelo"]))
    width = 0.15
    plt.figure(figsize=(10, 5))
    for i, metric in enumerate(metrics):
        plt.bar(x + i * width, results_df[metric], width, label=metric)
    plt.xticks(x + width * 2, results_df["modelo"], rotation=20, ha="right")
    plt.ylim(0, 1.05)
    plt.ylabel("Valor de la métrica")
    plt.title("Comparación de métricas por modelo")
    plt.legend()
    plt.tight_layout()
    path = out_dir / "figura_2_comparacion_metricas.png"
    plt.savefig(path, dpi=150)
    plt.close()
    return path


def plot_curves(y_true, score_dict, out_dir):
    plt.figure(figsize=(7, 5))
    for name, scores in score_dict.items():
        fpr, tpr, _ = roc_curve(y_true, scores)
        plt.plot(fpr, tpr, label=name)
    plt.plot([0, 1], [0, 1], linestyle="--")
    plt.xlabel("Falsos positivos")
    plt.ylabel("Verdaderos positivos")
    plt.title("Curvas ROC")
    plt.legend()
    plt.tight_layout()
    roc_path = out_dir / "figura_3_curvas_roc.png"
    plt.savefig(roc_path, dpi=150)
    plt.close()

    plt.figure(figsize=(7, 5))
    for name, scores in score_dict.items():
        precision, recall, _ = precision_recall_curve(y_true, scores)
        plt.plot(recall, precision, label=name)
    plt.xlabel("Recall")
    plt.ylabel("Precision")
    plt.title("Curvas Precision-Recall")
    plt.legend()
    plt.tight_layout()
    pr_path = out_dir / "figura_4_curvas_precision_recall.png"
    plt.savefig(pr_path, dpi=150)
    plt.close()
    return roc_path, pr_path


def plot_anomaly_types(df_labeled, out_dir):
    anom = df_labeled[df_labeled["tfm_label_anomalia"] == 1]
    counts = anom["tfm_tipo_anomalia"].value_counts()
    plt.figure(figsize=(9, 4))
    plt.bar(counts.index, counts.values)
    plt.xticks(rotation=25, ha="right")
    plt.ylabel("Número de registros")
    plt.title("Tipos de anomalías controladas utilizadas para evaluación")
    plt.tight_layout()
    path = out_dir / "figura_5_tipos_anomalias.png"
    plt.savefig(path, dpi=150)
    plt.close()
    return path


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv", type=str, default=None, help="Ruta al CSV descargado manualmente")
    parser.add_argument("--output-dir", type=str, default="tfm_resultados_comparativa", help="Carpeta de salida")
    parser.add_argument("--dataset", type=str, default="shahriarkabir/procurement-kpi-analysis-dataset", help="Slug de Kaggle")
    parser.add_argument("--anomaly-ratio", type=float, default=0.15, help="Proporción de anomalías controladas")
    args = parser.parse_args()

    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    dataset_path = find_or_download_dataset(args.csv, args.dataset)
    print(f"Dataset utilizado: {dataset_path}")

    raw_df = load_dataset(dataset_path)
    raw_df.to_csv(out_dir / "dataset_original_cargado.csv", index=False)

    df_features = enrich_features(raw_df)
    df_labeled = inject_controlled_anomalies(df_features, anomaly_ratio=args.anomaly_ratio)
    df_labeled.to_csv(out_dir / "dataset_con_anomalias_controladas.csv", index=False)

    train_df, test_df = prepare_train_test(df_labeled)
    y_test = test_df["tfm_label_anomalia"].astype(int).values

    X_train_raw = train_df.drop(columns=["tfm_label_anomalia", "tfm_tipo_anomalia"], errors="ignore")
    X_test_raw = test_df.drop(columns=["tfm_label_anomalia", "tfm_tipo_anomalia"], errors="ignore")

    preprocessor, id_like = build_preprocessor(X_train_raw)
    X_train_raw = X_train_raw.drop(columns=id_like, errors="ignore")
    X_test_raw = X_test_raw.drop(columns=id_like, errors="ignore")

    X_train = preprocessor.fit_transform(X_train_raw)
    X_test = preprocessor.transform(X_test_raw)
    X_train = np.asarray(X_train, dtype=np.float32)
    X_test = np.asarray(X_test, dtype=np.float32)

    contamination = float(np.clip(y_test.mean(), 0.01, 0.25))
    print(f"Registros originales: {len(raw_df)}")
    print(f"Train normales: {len(X_train)}")
    print(f"Test total: {len(X_test)} | anomalías test: {int(y_test.sum())} | contamination usada: {contamination:.3f}")

    models = {
        "Isolation Forest": IsolationForest(n_estimators=300, contamination=contamination, random_state=RANDOM_STATE, n_jobs=-1),
        "LOF": LocalOutlierFactor(n_neighbors=min(20, max(2, len(X_train)-1)), contamination=contamination, novelty=True),
        "One-Class SVM": OneClassSVM(kernel="rbf", gamma="scale", nu=contamination),
    }

    results = []
    recall_rows = []
    score_dict = {}

    for name, model in models.items():
        scores, train_time, pred_time = get_scores_sklearn(model, X_train, X_test, name)
        score_dict[name] = scores
        row, y_pred = evaluate_scores(y_test, scores, name, train_time, pred_time)
        results.append(row)
        for k in [20, 50, 100, 200]:
            recall_rows.append({"modelo": name, "k": k, "recall_at_k": recall_at_k(y_test, scores, k)})

        top_idx = np.argsort(scores)[::-1][:25]
        top = test_df.iloc[top_idx].copy()
        top[f"score_{clean_col(name)}"] = scores[top_idx]
        top.to_csv(out_dir / f"top_anomalias_{clean_col(name)}.csv", index=False)

    # Autoencoder
    scores, train_time, pred_time = get_scores_autoencoder(X_train, X_test)
    score_dict["Autoencoder"] = scores
    row, y_pred = evaluate_scores(y_test, scores, "Autoencoder", train_time, pred_time)
    results.append(row)
    for k in [20, 50, 100, 200]:
        recall_rows.append({"modelo": "Autoencoder", "k": k, "recall_at_k": recall_at_k(y_test, scores, k)})
    top_idx = np.argsort(scores)[::-1][:25]
    top = test_df.iloc[top_idx].copy()
    top["score_autoencoder"] = scores[top_idx]
    top.to_csv(out_dir / "top_anomalias_autoencoder.csv", index=False)

    results_df = pd.DataFrame(results).sort_values("pr_auc", ascending=False)
    recall_df = pd.DataFrame(recall_rows)
    results_df.to_csv(out_dir / "resultados_modelos.csv", index=False)
    recall_df.to_csv(out_dir / "recall_topk.csv", index=False)

    # Resumen del dataset y variables.
    summary = pd.DataFrame({
        "indicador": [
            "archivo_dataset",
            "registros_originales",
            "variables_originales",
            "registros_entrenamiento_normales",
            "registros_prueba_total",
            "anomalias_controladas_prueba",
            "dimension_matriz_modelado",
            "columnas_identificador_excluidas",
        ],
        "valor": [
            str(dataset_path),
            len(raw_df),
            raw_df.shape[1],
            len(X_train),
            len(X_test),
            int(y_test.sum()),
            X_train.shape[1],
            ", ".join(id_like) if id_like else "Ninguna",
        ]
    })
    summary.to_csv(out_dir / "resumen_dataset_experimento.csv", index=False)

    plot_class_distribution(df_labeled, out_dir)
    plot_metric_comparison(results_df, out_dir)
    plot_curves(y_test, score_dict, out_dir)
    plot_anomaly_types(df_labeled, out_dir)

    # Texto de apoyo para pegar en el capítulo 5 después de ejecutar.
    best = results_df.iloc[0]
    report_text = f"""
Resumen automático de resultados para el capítulo 5
--------------------------------------------------
Dataset: {dataset_path}
Registros originales: {len(raw_df)}
Registros de entrenamiento normales: {len(X_train)}
Registros de prueba: {len(X_test)}
Anomalías controladas en prueba: {int(y_test.sum())}
Dimensión final de modelado: {X_train.shape[1]} variables transformadas

Mejor modelo según PR-AUC: {best['modelo']}
PR-AUC: {best['pr_auc']:.4f}
ROC-AUC: {best['roc_auc']:.4f}
Precision: {best['precision']:.4f}
Recall: {best['recall']:.4f}
F1-score: {best['f1_score']:.4f}

Los modelos fueron entrenados sin utilizar la etiqueta de anomalía. La etiqueta se empleó únicamente en la fase de evaluación para comparar la capacidad de priorización de casos sospechosos.
"""
    (out_dir / "texto_resultados_para_capitulo_5.txt").write_text(report_text, encoding="utf-8")

    print("\nResultados guardados en:", out_dir.resolve())
    print("\nTabla de resultados:")
    print(results_df.to_string(index=False))


if __name__ == "__main__":
    main()
