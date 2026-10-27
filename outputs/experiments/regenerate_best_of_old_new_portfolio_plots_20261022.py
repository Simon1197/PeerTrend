import shutil
import subprocess
import sys
import os
from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parents[2]
ACTIVE = ROOT / "outputs/stock_info/2dcnn"
REPORT = ROOT / "outputs/best_of_old_new_20261022"
OUTPUT = ROOT / "outputs/portfolio/ablation_selected_purple_best_of_old_new_20261022_complete"
TICKERS = "ATVI GOOG NFLX AMZN EBAY SBUX ADBE IBM NVDA AMT PLD VICI JNJ CVS BIO JPM NDAQ SCHW".split()


def main():
    if OUTPUT.exists():
        raise FileExistsError(f"Refusing to overwrite {OUTPUT}")
    manifest = pd.read_csv(REPORT / "selected_metrics.csv")
    inputs = REPORT / "portfolio_inputs_retry"
    inputs.mkdir(parents=True, exist_ok=True)
    OUTPUT.mkdir(parents=True)
    script = ROOT / "portfolio_analysis.py"
    for trend in ("uptrend", "downtrend"):
        for ticker in TICKERS:
            source = ACTIVE / f"{trend}_stackModelTrain_{ticker.lower()}.csv"
            input_dir = inputs / f"{ticker.lower()}_{trend}"
            input_dir.mkdir(exist_ok=True)
            prediction = input_dir / "new_prediction_2D-CNN.csv"
            shutil.copy2(source, prediction)
            command = [
                sys.executable, str(script), "--ticker", ticker, "--trend", trend,
                "--predictions", str(prediction), "--output-dir", str(OUTPUT),
                "--max-stocks", "1", "5", "10", "--no-confidence-sizing",
            ]
            environment = os.environ.copy()
            environment["PYTHONIOENCODING"] = "utf-8"
            subprocess.run(command, cwd=ROOT, check=True, stdout=subprocess.DEVNULL, env=environment)
    plots = list((OUTPUT / "plots").glob("2D-CNN_*_signals.png"))
    if len(plots) != 36:
        raise RuntimeError(f"Expected 36 ticker-model plots, found {len(plots)}")
    print(f"Generated {len(plots)} ticker plots in {OUTPUT.relative_to(ROOT)}")


if __name__ == "__main__":
    main()
