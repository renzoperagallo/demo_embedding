import time
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier
import warnings
warnings.filterwarnings("ignore")


def load_data(n_samples=1000):
    df_emb = pd.read_parquet("data/embeddings_output.parquet")
    df_labels = pd.read_excel(
        "data/glosas_clasificadas_llm_gemini_base_1.xlsx", usecols=["id", "grupo_principal"]
    )
    df = df_emb.merge(df_labels, on="id", how="inner")
    df = df[df["grupo_principal"] != "inclasificable"].reset_index(drop=True)

    if n_samples and n_samples < len(df):
        from sklearn.model_selection import train_test_split
        df, _ = train_test_split(df, train_size=n_samples, random_state=42, stratify=df["grupo_principal"])
        df = df.reset_index(drop=True)

    X = np.array(df["embedding"].tolist())
    le = LabelEncoder()
    y = le.fit_transform(df["grupo_principal"])
    return X, y, le.classes_


def evaluate(name, model, X_train, X_test, y_train, y_test):
    start = time.perf_counter()
    model.fit(X_train, y_train)
    train_time = time.perf_counter() - start

    start = time.perf_counter()
    y_pred = model.predict(X_test)
    pred_time = time.perf_counter() - start

    return {
        "model": name,
        "accuracy": round(accuracy_score(y_test, y_pred), 4),
        "precision_macro": round(precision_score(y_test, y_pred, average="macro", zero_division=0), 4),
        "recall_macro": round(recall_score(y_test, y_pred, average="macro", zero_division=0), 4),
        "f1_macro": round(f1_score(y_test, y_pred, average="macro", zero_division=0), 4),
        "f1_weighted": round(f1_score(y_test, y_pred, average="weighted", zero_division=0), 4),
        "train_time_s": round(train_time, 2),
        "predict_time_s": round(pred_time, 4),
    }


def main():
    N = 1000
    print(f"Cargando {N} muestras...")
    X, y, classes = load_data(N)
    print(f"Registros: {len(X)} | Clases: {len(classes)}")

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42, stratify=y)
    print(f"Train: {len(X_train)} | Test: {len(X_test)}")

    import torch
    gpu = torch.cuda.is_available()
    print(f"GPU: {gpu} {'(' + torch.cuda.get_device_name(0) + ')' if gpu else ''}")

    models = {
        "XGBoost (CPU, n_jobs=-1)": XGBClassifier(
            n_estimators=200, max_depth=6, learning_rate=0.1,
            tree_method="hist", device="cpu", n_jobs=-1,
            eval_metric="mlogloss", random_state=42
        ),
        "LightGBM (CPU, n_jobs=-1)": LGBMClassifier(
            n_estimators=200, learning_rate=0.1,
            device="cpu", n_jobs=-1, random_state=42, verbose=-1
        ),
    }
    if gpu:
        models["XGBoost (GPU)"] = XGBClassifier(
            n_estimators=200, max_depth=6, learning_rate=0.1,
            tree_method="hist", device="cuda",
            eval_metric="mlogloss", random_state=42
        )
        models["LightGBM (GPU)"] = LGBMClassifier(
            n_estimators=200, learning_rate=0.1,
            device="gpu", random_state=42, verbose=-1
        )

    results = []
    for name, model in models.items():
        print(f"\nEntrenando: {name}...")
        r = evaluate(name, model, X_train, X_test, y_train, y_test)
        results.append(r)
        print(f"  Acc={r['accuracy']}  F1w={r['f1_weighted']}  train={r['train_time_s']}s  pred={r['predict_time_s']}s")

    df = pd.DataFrame(results).sort_values("f1_weighted", ascending=False)
    df.to_csv("ml_model_results.csv", index=False)
    print(f"\nGuardado en ml_model_results.csv")
    print(df[["model", "accuracy", "f1_weighted", "train_time_s"]].to_string(index=False))


if __name__ == "__main__":
    main()
