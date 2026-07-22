import numpy as np
import pandas as pd
import optuna
from sklearn.model_selection import train_test_split, StratifiedKFold
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import roc_auc_score, accuracy_score, f1_score, classification_report
from xgboost import XGBClassifier
import warnings
warnings.filterwarnings("ignore")
optuna.logging.set_verbosity(optuna.logging.WARNING)


def load_data():
    df_emb = pd.read_parquet("data/embeddings_output.parquet")
    df_labels = pd.read_excel(
        "data/glosas_clasificadas_llm_gemini_base_1.xlsx", usecols=["id", "grupo_principal"]
    )
    df = df_emb.merge(df_labels, on="id", how="inner")
    df = df[df["grupo_principal"] != "inclasificable"].reset_index(drop=True)

    X = np.array(df["embedding"].tolist())
    le = LabelEncoder()
    y = le.fit_transform(df["grupo_principal"])
    return X, y, le.classes_


def objective(trial, X_train, y_train, n_classes):
    params = {
        "n_estimators": trial.suggest_int("n_estimators", 100, 400),
        "max_depth": trial.suggest_int("max_depth", 3, 10),
        "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.3, log=True),
        "subsample": trial.suggest_float("subsample", 0.6, 1.0),
        "colsample_bytree": trial.suggest_float("colsample_bytree", 0.6, 1.0),
        "reg_alpha": trial.suggest_float("reg_alpha", 1e-8, 10.0, log=True),
        "reg_lambda": trial.suggest_float("reg_lambda", 1e-8, 10.0, log=True),
        "min_child_weight": trial.suggest_int("min_child_weight", 1, 10),
        "gamma": trial.suggest_float("gamma", 0.0, 5.0),
        "tree_method": "hist",
        "device": "cuda",
        "eval_metric": "mlogloss",
        "random_state": 42,
    }

    cv = StratifiedKFold(n_splits=3, shuffle=True, random_state=42)
    auc_scores = []

    for train_idx, val_idx in cv.split(X_train, y_train):
        X_tr, X_val = X_train[train_idx], X_train[val_idx]
        y_tr, y_val = y_train[train_idx], y_train[val_idx]

        model = XGBClassifier(**params)
        model.fit(X_tr, y_tr, eval_set=[(X_val, y_val)], verbose=False)

        y_proba = model.predict_proba(X_val)
        auc = roc_auc_score(y_val, y_proba, multi_class="ovr", average="weighted")
        auc_scores.append(auc)

    return np.mean(auc_scores)


def main():
    N_TRIALS = 15
    print("Cargando datos...")
    X, y, class_names = load_data()
    print(f"Registros: {len(X)} | Clases: {len(class_names)}")

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )
    print(f"Train: {len(X_train)} | Test: {len(X_test)}")

    print(f"\nOptimizando hiperparámetros ({N_TRIALS} trials, 3-fold CV, AUC weighted)...")
    study = optuna.create_study(direction="maximize")
    study.optimize(
        lambda trial: objective(trial, X_train, y_train, len(class_names)),
        n_trials=N_TRIALS,
    )

    print(f"\nMejor AUC (CV): {study.best_value:.4f}")
    print(f"Mejores hiperparámetros:")
    for k, v in study.best_params.items():
        print(f"  {k}: {v}")

    # Entrenar modelo final con mejores parámetros
    best_params = study.best_params
    best_params.update({"tree_method": "hist", "device": "cuda", "eval_metric": "mlogloss", "random_state": 42})

    print("\nEntrenando modelo final con mejores parámetros...")
    model = XGBClassifier(**best_params)
    model.fit(X_train, y_train, eval_set=[(X_test, y_test)], verbose=False)

    y_pred = model.predict(X_test)
    y_proba = model.predict_proba(X_test)

    acc = accuracy_score(y_test, y_pred)
    f1_w = f1_score(y_test, y_pred, average="weighted")
    f1_m = f1_score(y_test, y_pred, average="macro")
    auc_w = roc_auc_score(y_test, y_proba, multi_class="ovr", average="weighted")
    auc_m = roc_auc_score(y_test, y_proba, multi_class="ovr", average="macro")

    print(f"\n=== Resultados en Test ===")
    print(f"Accuracy:        {acc:.4f}")
    print(f"F1 Weighted:     {f1_w:.4f}")
    print(f"F1 Macro:        {f1_m:.4f}")
    print(f"AUC Weighted:    {auc_w:.4f}")
    print(f"AUC Macro:       {auc_m:.4f}")

    print(f"\n=== Classification Report ===")
    print(classification_report(y_test, y_pred, target_names=[str(c) for c in class_names]))

    # Guardar resultados
    results = {
        "metric": ["accuracy", "f1_weighted", "f1_macro", "auc_weighted", "auc_macro"],
        "value": [acc, f1_w, f1_m, auc_w, auc_m],
    }
    df_results = pd.DataFrame(results)
    df_results.to_csv("xgboost_tuned_results.csv", index=False)

    # Guardar mejores parámetros
    df_params = pd.DataFrame([study.best_params])
    df_params["best_auc_cv"] = study.best_value
    df_params.to_csv("xgboost_best_params.csv", index=False)

    # Guardar predicciones
    df_labels = pd.read_excel(
        "data/glosas_clasificadas_llm_gemini_base_1.xlsx", usecols=["id", "funciones", "grupo_principal"]
    )
    df_emb = pd.read_parquet("data/embeddings_output.parquet")
    df_full = df_emb.merge(df_labels, on="id", how="inner")
    df_full = df_full[df_full["grupo_principal"] != "inclasificable"].reset_index(drop=True)

    _, _, _, _, idx_train, idx_test = train_test_split(
        X, y, df_full.index, test_size=0.2, random_state=42, stratify=y
    )
    le = LabelEncoder().fit(df_full["grupo_principal"])
    df_pred = df_full.iloc[idx_test][["id", "funciones", "grupo_principal"]].copy()
    df_pred.columns = ["id", "funcion", "grupo_original"]
    df_pred["grupo_predicho"] = le.inverse_transform(y_pred)
    df_pred["prob_max"] = np.max(y_proba, axis=1).round(4)
    df_pred = df_pred.sort_values("id").reset_index(drop=True)
    df_pred.to_csv("predicciones_xgboost_tuned.csv", index=False)

    print(f"\nArchivos guardados:")
    print(f"  xgboost_tuned_results.csv")
    print(f"  xgboost_best_params.csv")
    print(f"  predicciones_xgboost_tuned.csv")


if __name__ == "__main__":
    main()
