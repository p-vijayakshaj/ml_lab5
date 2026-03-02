import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.cluster import KMeans
from sklearn.metrics import (
    mean_squared_error,
    mean_absolute_percentage_error,
    r2_score,
    silhouette_score,
    calinski_harabasz_score,
    davies_bouldin_score
)
from sklearn.preprocessing import StandardScaler


# ---------------------------------------------------
# LOAD DATASET
# ---------------------------------------------------

def load_dataset():
    """
    Loads merged_dataset.csv.
    Robust NaN handling:
      1. Drop columns where ALL values are NaN
      2. Drop rows where target (last col) is NaN
      3. Drop columns where >50% values are NaN
      4. Fill remaining NaNs with column mean
    """
    df = pd.read_csv("merged_dataset.csv")

    # Select only numeric columns
    numeric_df = df.select_dtypes(include=[np.number]).copy()

    # Step 1: Drop columns where ALL values are NaN
    numeric_df = numeric_df.dropna(axis=1, how="all")

    # Step 2: Drop rows where target column (last col) is NaN
    numeric_df = numeric_df.dropna(subset=[numeric_df.columns[-1]])

    # Step 3: Drop columns where more than 50% values are NaN
    threshold = 0.5 * len(numeric_df)
    numeric_df = numeric_df.dropna(axis=1, thresh=int(threshold))

    # Step 4: Fill remaining NaNs with column mean
    numeric_df = numeric_df.fillna(numeric_df.mean())

    X = numeric_df.iloc[:, :-1].values
    y = numeric_df.iloc[:, -1].values

    print(f"Dataset loaded : {X.shape[0]} samples, {X.shape[1]} features")
    print(f"Target column  : '{numeric_df.columns[-1]}'")
    print(f"Remaining NaNs : {np.isnan(X).sum()}")

    return X, y


# ---------------------------------------------------
# A1 - LINEAR REGRESSION (Single Feature)
# ---------------------------------------------------

def linear_regression_single_feature(X, y):
    """
    Train linear regression using first feature only.
    """
    X_single = X[:, 0].reshape(-1, 1)

    X_train, X_test, y_train, y_test = train_test_split(
        X_single, y, test_size=0.3, random_state=42
    )

    model = LinearRegression()
    model.fit(X_train, y_train)

    return model, X_train, X_test, y_train, y_test


# ---------------------------------------------------
# A2 - REGRESSION METRICS
# ---------------------------------------------------

def calculate_regression_metrics(y_true, y_pred):
    """
    Computes MSE, RMSE, MAPE (safe), R2.
    Safe MAPE ignores samples where y_true is near zero
    to avoid division-by-zero blowup.
    """
    mse  = mean_squared_error(y_true, y_pred)
    rmse = np.sqrt(mse)
    r2   = r2_score(y_true, y_pred)

    # Safe MAPE: skip samples where y_true ~ 0
    mask = np.abs(y_true) > 1e-6
    if mask.sum() > 0:
        mape = np.mean(np.abs((y_true[mask] - y_pred[mask]) / y_true[mask])) * 100
    else:
        mape = float("nan")

    return mse, rmse, mape, r2


# ---------------------------------------------------
# A3 - MULTI-FEATURE REGRESSION
# ---------------------------------------------------

def linear_regression_all_features(X, y):
    """
    Train linear regression using all features.
    """
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.3, random_state=42
    )

    model = LinearRegression()
    model.fit(X_train, y_train)

    return model, X_train, X_test, y_train, y_test


# ---------------------------------------------------
# A4 - KMEANS CLUSTERING
# ---------------------------------------------------

def perform_kmeans(X, k):
    """
    Performs KMeans clustering.
    """
    scaler   = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    kmeans = KMeans(n_clusters=k, random_state=42, n_init="auto")
    kmeans.fit(X_scaled)

    return kmeans, X_scaled


# ---------------------------------------------------
# A5 - CLUSTER METRICS
# ---------------------------------------------------

def clustering_evaluation(X_scaled, labels):
    """
    Computes Silhouette, CH, DB scores.
    """
    sil = silhouette_score(X_scaled, labels)
    ch  = calinski_harabasz_score(X_scaled, labels)
    db  = davies_bouldin_score(X_scaled, labels)

    return sil, ch, db


# ---------------------------------------------------
# A6 - DIFFERENT K VALUES
# ---------------------------------------------------

def evaluate_multiple_k(X, k_range):
    """
    Evaluate clustering scores for multiple k values.
    """
    scaler   = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    sil_scores = []
    ch_scores  = []
    db_scores  = []

    for k in k_range:
        model = KMeans(n_clusters=k, random_state=42, n_init="auto")
        model.fit(X_scaled)

        sil, ch, db = clustering_evaluation(X_scaled, model.labels_)

        sil_scores.append(sil)
        ch_scores.append(ch)
        db_scores.append(db)

    return sil_scores, ch_scores, db_scores


# ---------------------------------------------------
# A7 - ELBOW METHOD
# ---------------------------------------------------

def elbow_analysis(X, k_range):
    """
    Calculates distortion (inertia) for elbow method.
    """
    scaler   = StandardScaler()
    X_scaled = scaler.fit_transform(X)

    distortions = []

    for k in k_range:
        model = KMeans(n_clusters=k, random_state=42, n_init="auto")
        model.fit(X_scaled)
        distortions.append(model.inertia_)

    return distortions


# ---------------------------------------------------
# PLOT HELPERS
# ---------------------------------------------------

def plot_regression(X_test, y_test, y_pred, title="Regression: Actual vs Predicted"):
    plt.figure(figsize=(7, 5))
    plt.scatter(X_test, y_test,  color="steelblue", label="Actual",    alpha=0.7)
    plt.scatter(X_test, y_pred,  color="tomato",    label="Predicted", alpha=0.7)
    plt.title(title)
    plt.xlabel("Feature value")
    plt.ylabel("Target")
    plt.legend()
    plt.tight_layout()
    plt.show()


def plot_cluster_scores(k_values, sil_scores, ch_scores, db_scores):
    fig, axes = plt.subplots(1, 3, figsize=(15, 4))

    axes[0].plot(k_values, sil_scores, marker="o", color="steelblue")
    axes[0].set_title("Silhouette Score")
    axes[0].set_xlabel("k")
    axes[0].grid(True)

    axes[1].plot(k_values, ch_scores, marker="o", color="seagreen")
    axes[1].set_title("Calinski-Harabasz Score")
    axes[1].set_xlabel("k")
    axes[1].grid(True)

    axes[2].plot(k_values, db_scores, marker="o", color="tomato")
    axes[2].set_title("Davies-Bouldin Index")
    axes[2].set_xlabel("k")
    axes[2].grid(True)

    plt.suptitle("Clustering Evaluation Scores vs k")
    plt.tight_layout()
    plt.show()


def plot_elbow(k_range, distortions):
    plt.figure(figsize=(7, 4))
    plt.plot(list(k_range), distortions, marker="o", color="tomato")
    plt.title("Elbow Plot")
    plt.xlabel("Number of Clusters (k)")
    plt.ylabel("Distortion (Inertia)")
    plt.grid(True)
    plt.tight_layout()
    plt.show()


# ---------------------------------------------------
# MAIN PROGRAM
# ---------------------------------------------------

if __name__ == "__main__":

    X, y = load_dataset()

    # ===== A1 & A2: Single Feature Regression =====
    print("\n" + "="*50)
    print("A1 & A2: Single Feature Linear Regression")
    print("="*50)

    model1, X_train1, X_test1, y_train1, y_test1 = linear_regression_single_feature(X, y)

    y_train_pred1 = model1.predict(X_train1)
    y_test_pred1  = model1.predict(X_test1)

    mse, rmse, mape, r2 = calculate_regression_metrics(y_train1, y_train_pred1)
    print(f"\nTrain Metrics:")
    print(f"  MSE   : {mse:.4f}")
    print(f"  RMSE  : {rmse:.4f}")
    print(f"  MAPE  : {mape:.4f} %")
    print(f"  R²    : {r2:.4f}")

    mse, rmse, mape, r2 = calculate_regression_metrics(y_test1, y_test_pred1)
    print(f"\nTest Metrics:")
    print(f"  MSE   : {mse:.4f}")
    print(f"  RMSE  : {rmse:.4f}")
    print(f"  MAPE  : {mape:.4f} %")
    print(f"  R²    : {r2:.4f}")

    plot_regression(X_test1, y_test1, y_test_pred1,
                    title="Single Feature Regression: Actual vs Predicted")


    # ===== A3: Multi-Feature Regression =====
    print("\n" + "="*50)
    print("A3: Multi-Feature Linear Regression")
    print("="*50)

    model2, X_train2, X_test2, y_train2, y_test2 = linear_regression_all_features(X, y)

    y_train_pred2 = model2.predict(X_train2)
    y_test_pred2  = model2.predict(X_test2)

    mse, rmse, mape, r2 = calculate_regression_metrics(y_train2, y_train_pred2)
    print(f"\nTrain Metrics:")
    print(f"  MSE   : {mse:.4f}")
    print(f"  RMSE  : {rmse:.4f}")
    print(f"  MAPE  : {mape:.4f} %")
    print(f"  R²    : {r2:.4f}")

    mse, rmse, mape, r2 = calculate_regression_metrics(y_test2, y_test_pred2)
    print(f"\nTest Metrics:")
    print(f"  MSE   : {mse:.4f}")
    print(f"  RMSE  : {rmse:.4f}")
    print(f"  MAPE  : {mape:.4f} %")
    print(f"  R²    : {r2:.4f}")


    # ===== A4 & A5: Clustering with k=2 =====
    print("\n" + "="*50)
    print("A4 & A5: KMeans Clustering (k=2)")
    print("="*50)

    kmeans, X_scaled = perform_kmeans(X, k=2)

    print("\nCluster Centers (scaled):\n", kmeans.cluster_centers_)

    sil, ch, db = clustering_evaluation(X_scaled, kmeans.labels_)

    print(f"\nClustering Scores (k=2):")
    print(f"  Silhouette Score        : {sil:.4f}")
    print(f"  Calinski-Harabasz Score : {ch:.4f}")
    print(f"  Davies-Bouldin Index    : {db:.4f}")


    # ===== A6: Evaluate different k values =====
    print("\n" + "="*50)
    print("A6: Clustering Scores for k = 2 to 9")
    print("="*50)

    k_values = list(range(2, 10))
    sil_scores, ch_scores, db_scores = evaluate_multiple_k(X, k_values)

    print(f"\n{'k':>4} | {'Silhouette':>12} | {'CH Score':>12} | {'DB Index':>12}")
    print("-" * 48)
    for k, s, c, d in zip(k_values, sil_scores, ch_scores, db_scores):
        print(f"{k:>4} | {s:>12.4f} | {c:>12.4f} | {d:>12.4f}")

    plot_cluster_scores(k_values, sil_scores, ch_scores, db_scores)


    # ===== A7: Elbow Method =====
    print("\n" + "="*50)
    print("A7: Elbow Method (k = 2 to 14)")
    print("="*50)

    k_range     = range(2, 15)
    distortions = elbow_analysis(X, k_range)

    print(f"\n{'k':>4} | {'Distortion':>14}")
    print("-" * 22)
    for k, d in zip(k_range, distortions):
        print(f"{k:>4} | {d:>14.2f}")

    plot_elbow(k_range, distortions)
