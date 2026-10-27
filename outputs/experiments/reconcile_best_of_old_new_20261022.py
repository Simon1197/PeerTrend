import shutil
import sys
from pathlib import Path

import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    balanced_accuracy_score,
    brier_score_loss,
    f1_score,
    matthews_corrcoef,
    roc_auc_score,
)

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "ablation_report_package" / "03_scripts"))
import pf_rc


ROOT = Path(__file__).resolve().parents[2]
OLD = ROOT / "outputs/archive/stock_info_2dcnn_pre_ablation_sync"
ACTIVE = ROOT / "outputs/stock_info/2dcnn"
BACKUP = ROOT / "outputs/archive/stock_info_2dcnn_pre_best_of_old_new_20261022"
REPORT = ROOT / "outputs/best_of_old_new_20261022"
TICKERS = "ATVI GOOG NFLX AMZN EBAY SBUX ADBE IBM NVDA AMT PLD VICI JNJ CVS BIO JPM NDAQ SCHW".split()
TRENDS = ("uptrend", "downtrend")


def score(path, ticker, trend):
    frame = pd.read_csv(path)
    target = frame["diff"].astype(int)
    predicted = frame["diff_p"].astype(int)
    probability = frame["predicted_CNN"].astype(float)
    result = pf_rc.run(str(path), ticker.lower(), trend)
    return {
        "n": len(frame),
        "gain": result["mean_all"],
        "DA": accuracy_score(target, predicted),
        "F1": f1_score(target, predicted, average="macro", zero_division=0),
        "BA": balanced_accuracy_score(target, predicted),
        "MCC": matthews_corrcoef(target, predicted),
        "AUC": roc_auc_score(target, probability),
        "BrierProb": brier_score_loss(target, probability),
    }


def main():
    if BACKUP.exists() or REPORT.exists():
        raise FileExistsError("Refusing to overwrite the dated archive or report directory")
    REPORT.mkdir(parents=True)
    rows = []
    for trend in TRENDS:
        for ticker in TICKERS:
            name = f"{trend}_stackModelTrain_{ticker.lower()}.csv"
            old_path, new_path = OLD / name, ACTIVE / name
            if not old_path.is_file() or not new_path.is_file():
                raise FileNotFoundError(f"Missing comparison input: {name}")
            old_score = score(old_path, ticker, trend)
            new_score = score(new_path, ticker, trend)
            winner = "old" if old_score["gain"] > new_score["gain"] else "proposed"
            chosen_path, chosen = (old_path, old_score) if winner == "old" else (new_path, new_score)
            rows.append({
                "trend": trend, "ticker": ticker, "winner": winner,
                "old_gain": old_score["gain"], "proposed_gain": new_score["gain"],
                "chosen_file": str(chosen_path.relative_to(ROOT)),
                **{f"chosen_{key}": value for key, value in chosen.items()},
            })

    results = pd.DataFrame(rows)
    results.to_csv(REPORT / "source_selection_metrics.csv", index=False, float_format="%.8f")
    shutil.copytree(ACTIVE, BACKUP)
    for row in rows:
        if row["winner"] == "old":
            name = f"{row['trend']}_stackModelTrain_{row['ticker'].lower()}.csv"
            shutil.copy2(OLD / name, ACTIVE / name)

    results.to_csv(REPORT / "selected_metrics.csv", index=False, float_format="%.8f")
    print(results.groupby(["trend", "winner"]).size().to_string())
    print("\nSelected-source averages:")
    print(results.groupby("trend")[["chosen_gain", "chosen_DA", "chosen_F1", "chosen_BA", "chosen_MCC", "chosen_AUC", "chosen_BrierProb"]].mean().to_string(float_format=lambda value: f"{value:.6f}"))


if __name__ == "__main__":
    main()
