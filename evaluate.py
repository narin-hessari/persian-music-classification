"""Evaluate the random forest on random and artist-grouped splits."""
from pathlib import Path

import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score, f1_score
from sklearn.model_selection import GroupShuffleSplit, train_test_split

HERE = Path(__file__).parent
SEED = 42
FEATURES = [
    "acousticness", "danceability", "energy", "speechiness", "instrumentalness", "liveness",
    "valence", "tempo", "duration_ms", "loudness", "explicit", "time_signature",
]
TRADITIONAL_ARTISTS = [
    "Salar Aghili", "Mohammadreza Shajarian", "Hesameddin Seraj", "Mohammad Esfahani",
    "Abdolhosein Mokhtabad", "Hossein Alizadeh", "Kayhan Kalhor", "Alireza Eftekhari",
    "Iraj Bastami", "Alireza Ghorbani", "Parviz Meshkatian", "Mohammad Reza Lotfi",
    "Ali Zand Vakili", "Kaveh Deylami", "Hatam Asgari", "Homayoun Shajarian", "Shahram Nazeri",
]


def score(x_train, x_test, y_train, y_test):
    model = RandomForestClassifier(n_estimators=100, random_state=SEED).fit(x_train, y_train)
    pred = model.predict(x_test)
    return accuracy_score(y_test, pred), f1_score(y_test, pred)


def main():
    df = pd.read_csv(HERE / "Spotfiy_Persian_Artists.csv")
    x = df[FEATURES].astype(float).to_numpy()
    y = df["artist_name"].isin(TRADITIONAL_ARTISTS).astype(int).to_numpy()

    print(f"Majority baseline: accuracy {max(y.mean(), 1 - y.mean()):.3f}")
    acc, f1 = score(*train_test_split(x, y, test_size=0.3, random_state=SEED))
    print(f"Random split:      accuracy {acc:.3f}, F1 {f1:.3f}")

    splits = GroupShuffleSplit(n_splits=10, test_size=0.3, random_state=SEED)
    results = np.array([score(x[a], x[b], y[a], y[b]) for a, b in splits.split(x, y, df["artist_name"])])
    (acc, f1), (acc_sd, f1_sd) = results.mean(axis=0), results.std(axis=0)
    print(f"Unseen artists:    accuracy {acc:.3f} ± {acc_sd:.3f}, F1 {f1:.3f} ± {f1_sd:.3f}")


if __name__ == "__main__":
    main()
