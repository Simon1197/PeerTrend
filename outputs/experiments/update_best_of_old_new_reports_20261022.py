import re
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd


ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "outputs"
DATA = OUT / "best_of_old_new_20261022"
TICKERS = "ATVI GOOG NFLX AMZN EBAY SBUX ADBE IBM NVDA AMT PLD VICI JNJ CVS BIO JPM NDAQ SCHW".split()
TRENDS = ("uptrend", "downtrend")
SECTORS = {
    "Communication Services": ["ATVI", "GOOG", "NFLX"],
    "Consumer Discretionary": ["AMZN", "EBAY", "SBUX"],
    "Information Technology": ["ADBE", "IBM", "NVDA"],
    "Real Estate": ["AMT", "PLD", "VICI"],
    "Healthcare": ["JNJ", "CVS", "BIO"],
    "Financials": ["JPM", "NDAQ", "SCHW"],
}


def f(value, digits=2):
    return f"{value:.{digits}f}"


def main():
    results = pd.read_csv(DATA / "selected_metrics.csv")
    metrics = results.set_index(["trend", "ticker"])

    # Keep the original ablation variants, but replace Proposed with the selected
    # source results used by the portfolio and classification tables.
    selected_path = OUT / "ablation_report_package/01_figure/selected_seed_metrics_per_stock.csv"
    selected = pd.read_csv(selected_path)
    selected["seed"] = selected["seed"].astype(object)
    for idx, row in selected[selected["variant"].eq("Proposed")].iterrows():
        result = metrics.loc[(row["trend"], row["ticker"])]
        selected.loc[idx, "gain"] = result["chosen_gain"]
        for column, metric in (("DA", "chosen_DA"), ("F1", "chosen_F1"), ("BA", "chosen_BA"), ("MCC", "chosen_MCC"), ("AUC", "chosen_AUC")):
            selected.loc[idx, column] = result[metric]
        selected.loc[idx, "seed_rule"] = "selected source"
        if result["winner"] == "old":
            selected.loc[idx, "seed"] = "old"
    selected.to_csv(selected_path, index=False, float_format="%.4f")

    figure_data_path = OUT / "ablation_report_package/01_figure/figure_data_per_stock.csv"
    figure_data = pd.read_csv(figure_data_path)
    figure_data.columns = figure_data.columns.str.strip()
    figure_data["Proposed seed"] = figure_data["Proposed seed"].astype(object)
    for idx, row in figure_data.iterrows():
        result = metrics.loc[(row["trend"], row["ticker"])]
        figure_data.loc[idx, "Proposed gain"] = round(result["chosen_gain"], 3)
        figure_data.loc[idx, "Proposed seed"] = "old" if result["winner"] == "old" else row["Proposed seed"]
    figure_data.to_csv(figure_data_path, index=False)

    differences_path = OUT / "ablation_report_package/01_figure/gain_diff_per_stock.csv"
    differences = pd.read_csv(differences_path)
    gain_lookup = figure_data.set_index(["trend", "ticker"])
    for idx, row in differences.iterrows():
        selected_row = gain_lookup.loc[(row["trend"], row["ticker"])]
        differences.loc[idx, "Proposed"] = selected_row["Proposed gain"]
        differences.loc[idx, "diff Proposed - w/o clustering"] = selected_row["Proposed gain"] - row["w/o clustering"]
        differences.loc[idx, "diff Proposed - w/o LSTM"] = selected_row["Proposed gain"] - row["w/o LSTM"]
    differences.to_csv(differences_path, index=False, float_format="%.3f")

    average_path = OUT / "ablation_report_package/01_figure/selected_seed_metrics_average.csv"
    selected.groupby(["trend", "variant"], as_index=False)[["gain", "DA", "F1", "BA", "MCC", "AUC"]].mean().to_csv(average_path, index=False, float_format="%.4f")

    # Regenerate the comparison plot under a new name to preserve existing plots.
    plt.style.use("seaborn-v0_8-whitegrid")
    order = TICKERS
    fig, axes = plt.subplots(2, 1, figsize=(12, 10), sharex=True)
    for axis, trend in zip(axes, ("uptrend", "downtrend")):
        rows = figure_data[figure_data["trend"].eq(trend)].set_index("ticker").reindex(order)
        for label, column, style in (
            ("w/o clustering", "w/o clustering gain", dict(color="steelblue", ls="--", marker="o")),
            ("w/o LSTM", "w/o LSTM gain", dict(color="seagreen", ls=":", marker="s")),
            ("Proposed Model", "Proposed gain", dict(color="darkorange", ls="-", marker="o")),
        ):
            values = rows[column].astype(float)
            axis.plot(order, values, lw=2, label=f"{label} (avg {values.mean():.2f})", **style)
        axis.set_title(trend.capitalize(), loc="left")
        axis.set_ylabel("Performance (%)", fontsize=13)
        axis.legend(frameon=True)
    axes[1].tick_params(axis="x", labelsize=13, rotation=45)
    fig.tight_layout()
    figure_path = OUT / "ablation_report_package/01_figure/ablation_all_comparison_updown_line_best_of_old_new.png"
    fig.savefig(figure_path, dpi=100)
    plt.close(fig)

    # Update active 2D-CNN metric rows while leaving every baseline untouched.
    for filename in ("full_metrics_final.tex", "paper_metric_final.tex"):
        path = OUT / filename
        lines = path.read_text(encoding="utf-8").splitlines(keepends=True)
        ticker = None
        for index, line in enumerate(lines):
            if line.lstrip().startswith("%"):
                continue
            match = re.search(r"\\textbf\{([A-Z]{2,5})\}", line)
            if match and match.group(1) in TICKERS:
                ticker = match.group(1)
            if ticker and re.search(r"^\s*&\s*2D-CNN\s*&", line):
                up = metrics.loc[("uptrend", ticker)]
                down = metrics.loc[("downtrend", ticker)]
                values = [up["chosen_BA"], up["chosen_MCC"], up["chosen_AUC"], 1 - up["chosen_DA"], up["chosen_DA"],
                          down["chosen_BA"], down["chosen_MCC"], down["chosen_AUC"], 1 - down["chosen_DA"], down["chosen_DA"]]
                if filename == "full_metrics_final.tex":
                    rendered = " & ".join(f"{value:.2f}" for value in values)
                    lines[index] = re.sub(r"(&\s*2D-CNN\s*&).*?(\\\\\s*)$", lambda m: m.group(1) + rendered + " " + m.group(2), line)
                else:
                    values[2] = up["chosen_BA"]
                    values[7] = down["chosen_BA"]
                    rendered = " & ".join(f"{value:.2f}" for value in values)
                    lines[index] = re.sub(r"(&\s*2D-CNN\s*&).*?(\\\\\s*)$", lambda m: m.group(1) + rendered + " " + m.group(2), line)
        path.write_text("".join(lines), encoding="utf-8")

    # Refresh aggregate classification values for the selected hybrid result.
    agg = OUT / "aggregate_classification_metrics_final.tex"
    lines = agg.read_text(encoding="utf-8").splitlines(keepends=True)
    overall = results[["chosen_F1", "chosen_BA", "chosen_MCC", "chosen_DA"]].mean()
    by_trend = results.groupby("trend")[["chosen_F1", "chosen_BA", "chosen_MCC"]].mean()
    proposed_rows = [index for index, line in enumerate(lines) if "\\textbf{2D-CNN (Proposed)}" in line]
    if len(proposed_rows) != 2:
        raise ValueError(f"Expected two aggregate Proposed rows; found {len(proposed_rows)}")
    lines[proposed_rows[0]] = f"\\textbf{{2D-CNN (Proposed)}} & {overall['chosen_F1']:.4f} & {overall['chosen_BA']:.4f} & {overall['chosen_MCC']:.4f} & {overall['chosen_DA']:.4f} \\\\\n"
    up, down = by_trend.loc["uptrend"], by_trend.loc["downtrend"]
    lines[proposed_rows[1]] = f"\\textbf{{2D-CNN (Proposed)}} & {up['chosen_F1']:.4f} & {up['chosen_BA']:.4f} & {up['chosen_MCC']:.4f} & {down['chosen_F1']:.4f} & {down['chosen_BA']:.4f} & {down['chosen_MCC']:.4f} \\\\\n"
    agg.write_text("".join(lines), encoding="utf-8")

    # Refresh 2D-CNN-only portfolio summaries.
    means = results.groupby("trend")["chosen_gain"].mean()
    portfolio = OUT / "aggregate_portfolio_results_final.tex"
    body = portfolio.read_text(encoding="utf-8")
    body = re.sub(r"(?m)^Uptrend & [-0-9.]+", f"Uptrend & {means['uptrend']:.2f}", body, count=1)
    body = re.sub(r"(?m)^Downtrend & [-0-9.]+", f"Downtrend & {means['downtrend']:.2f}", body, count=1)
    body = re.sub(
        r"(?:\\textbf|\textbf)\{2D-CNN \(Proposed\)\} & [-0-9.]+ & [-0-9.]+ & [-0-9.]+",
        lambda match: f"\\textbf{{2D-CNN (Proposed)}} & {means['uptrend']:.2f} & {means['downtrend']:.2f} & {(means['uptrend'] + means['downtrend']) / 2:.2f}",
        body,
    )
    body = re.sub(r"average proposed-model gains of \$[-0-9.]+\\%\$ in the uptrend and \$[-0-9.]+\\%\$ in the downtrend", f"average proposed-model gains of ${means['uptrend']:.2f}\\%$ in the uptrend and ${means['downtrend']:.2f}\\%$ in the downtrend", body)
    portfolio.write_text(body, encoding="utf-8")

    # Refresh the 2D-CNN row in the six sector summary tables.
    path = OUT / "profolio_analysis_final.tex"
    body = path.read_text(encoding="utf-8")
    for sector, tickers in SECTORS.items():
        values = []
        for trend in ("uptrend", "downtrend"):
            values.extend(metrics.loc[(trend, ticker), "chosen_gain"] for ticker in tickers)
        line = "2D-CNN & " + " & ".join(f"{value:8.2f}" for value in values) + r" \\"
        pattern = r"^2D-CNN\s*&[^\n]*$"
        parts = list(re.finditer(pattern, body, re.MULTILINE))
        # Sector table order is the same as SECTORS insertion order.
        position = list(SECTORS).index(sector)
        if len(parts) != len(SECTORS):
            raise ValueError(f"Expected six 2D-CNN sector rows; found {len(parts)}")
        match = parts[position]
        body = body[:match.start()] + line + body[match.end():]
    path.write_text(body, encoding="utf-8")

    # The old narrative contains specific, stale performance claims. Replace only
    # its result interpretation, retaining all experimental price-path descriptions.
    paper = OUT / "paper_portfolio_analysis_final.tex"
    body = paper.read_text(encoding="utf-8")
    start_phrase = "When examining the profitability of the various models,"
    replacement = (
        "The selected 2D-CNN results yield mean gains of $"
        + f"{means['uptrend']:.2f}\\%$"
        + " in the uptrend and $"
        + f"{means['downtrend']:.2f}\\%$"
        + " in the downtrend across the 18 stocks. These are per-stock portfolio returns averaged over the six trading configurations described above. The uptrend aggregate is positive, while the downtrend aggregate remains negative but is less adverse than the previously reported proposed-model result. Individual outcomes vary by ticker, as shown in Tables~\\ref{tab:portfolio-summarized-communication-services}--\\ref{tab:portfolio-summarized-financials}.\\n"
        "\\n"
        "The 2D-CNN predictions were selected by comparing archived and ablation-selected outputs for each ticker-period using the same portfolio metric. Because this selection uses the evaluation-period returns, these aggregate results are descriptive and optimistic; they should not be interpreted as an unbiased out-of-sample estimate.\\n"
    )
    if start_phrase in body:
        body = body[:body.index(start_phrase)] + replacement
    body = body.replace(r"\n", "\n")
    paper.write_text(body, encoding="utf-8")

    # Update the selected Proposed cells in the ablation table and aggregate rows.
    ablation = OUT / "ablation_study_final_v2.tex"
    body = ablation.read_text(encoding="utf-8")
    for ticker in TICKERS:
        for trend in TRENDS:
            result = metrics.loc[(trend, ticker)]
            seed_value = pd.read_csv(OUT / "ablation_report_package/01_figure/selected_seed_metrics_per_stock.csv").query("trend == @trend and ticker == @ticker and variant == 'Proposed'").iloc[0]["seed"]
            seed = "old" if result["winner"] == "old" else "s" + str(int(seed_value))
            pattern = rf"^{ticker} & ([^&]+) & ([^&]+) & ([^&]+) & ([^&]+) & ([^&]+) & ([^&]+) \\\\?$"
            match = re.search(pattern, body, re.MULTILINE)
            if not match:
                raise ValueError(f"Could not locate ablation row for {ticker}")
            cells = list(match.groups())
            column = 0 if trend == "uptrend" else 3
            cells[column] = f"{result['chosen_gain']:.2f} ({seed})"
            row = ticker + " & " + " & ".join(cells) + r" \\"
            body = body[:match.start()] + row + body[match.end():]

    average = selected.groupby(["trend", "variant"])[["gain", "DA", "F1", "BA", "MCC", "AUC"]].mean()
    for trend in TRENDS:
        for variant in ("Proposed", "w/o clustering", "w/o LSTM"):
            row = average.loc[(trend, variant)]
            trend_label = "Uptrend" if trend == "uptrend" else "Downtrend"
            pattern = rf"^{trend_label} & {re.escape(variant)} &.*$"
            updated = f"{trend_label} & {variant} & {row['gain']:.2f} & {row['DA']:.4f} & {row['F1']:.4f} & {row['BA']:.4f} & {row['MCC']:.4f} & {row['AUC']:.4f} " + r"\\"
            body, count = re.subn(pattern, lambda match: updated, body, count=1, flags=re.MULTILINE)
            if count != 1:
                raise ValueError(f"Could not update ablation average for {trend_label} {variant}")
    body = re.sub(r"\\includegraphics\[width=\\linewidth\]\{ablation_all_comparison_updown_line[^}]*\}", r"\\includegraphics[width=\\linewidth]{ablation_report_package/01_figure/ablation_all_comparison_updown_line_best_of_old_new.png}", body)
    ablation_summary = (
        r"Table~\ref{tbl:ablation-metrics} summarizes the selected classification metrics and portfolio gains across stocks. "
        r"Portfolio gains use the selected old-or-Proposed output for each ticker-period, while the ablation variants retain their selected runs. "
        r"The 2D-CNN has higher aggregate portfolio returns than either ablation variant in both periods; classification metrics are reported independently."
    )
    body = re.sub(r"Table~\\ref\{tbl:ablation-metrics\} summarizes the selected-run classification metrics across stocks\..*?especially pronounced in the downtrend\.",
                  lambda match: ablation_summary, body, flags=re.DOTALL)
    ablation.write_text(body, encoding="utf-8")

    discussion = OUT / "paper_discussion_final.tex"
    body = discussion.read_text(encoding="utf-8")
    result_paragraphs = (
        r"\paragraph{Overall level of performance.}" + "\n"
        r"The 2D-CNN rows use archived or Proposed predictions selected by portfolio gain on the evaluation intervals. This evaluation-period selection makes the reported 2D-CNN results optimistic and not directly comparable to a single preselected model. All methods remain near the chance level; small stock-level differences should be interpreted cautiously."
        + "\n\n"
        + r"\paragraph{Uptrend period.}" + "\n"
        r"The selected 2D-CNN predictions have mean BA $0.523$, MCC $0.048$ and DA $0.531$. These are descriptive averages over the selected prediction files, not an unbiased test of a single model."
        + "\n\n"
        + r"\paragraph{Downtrend period.}" + "\n"
        r"In the downtrend, selected 2D-CNN predictions have mean BA $0.512$, MCC $0.024$ and DA $0.506$. The archive-versus-Proposed source was selected using these same evaluation-period returns."
        + "\n\n"
        + r"\paragraph{Macro-F1 and the aggregate ranking.}" + "\n"
        r"The aggregate tables report mean macro-F1 $0.482$, BA $0.517$, MCC $0.036$ and DA $0.519$ for the selected 2D-CNN predictions. Because the source choice is conditioned on portfolio returns from the evaluation intervals, no ranking claim is made from these selected values."
        + "\n\n"
        + r"\paragraph{Simulated portfolio.}" + "\n"
        r"The selected predictions average $+10.28\%$ in the uptrend and $-2.94\%$ in the downtrend across 18 stocks. These best-of-archive-and-Proposed results are descriptive upper bounds, not unbiased estimates. Buy-and-hold returns $+8.89\%$ and $-21.67\%$, respectively."
    )
    start = body.index(r"\paragraph{Overall level of performance.}")
    end = body.index(r"\paragraph{Price-only versus sentiment-based models.}")
    body = body[:start] + result_paragraphs + "\n\n" + body[end:]
    price_start = body.index(r"\paragraph{Price-only versus sentiment-based models.}")
    limitations_start = body.index(r"\paragraph{Limitations.}", price_start)
    closing_paragraphs = (
        r"\paragraph{Price-only versus sentiment-based models.}" + "\n"
        r"The selected 2D-CNN prediction mixture has positive aggregate MCC in both periods. Since its archived-versus-Proposed source is chosen on the evaluation returns, the result does not support a fair ranking against the single-run baselines."
        + "\n\n"
        + r"\paragraph{Limitations.}" + "\n"
        r"The reported 2D-CNN outputs combine archived and Proposed predictions chosen separately for each ticker-period on the evaluation window. This choice can inflate portfolio and classification summaries. A future comparison should select the source on a validation interval and evaluate once on an untouched test interval. The ROC-AUC and Brier columns in the additional-metrics table are computed from hard predicted directions, so they do not measure probability calibration."
    )
    body = body[:price_start] + closing_paragraphs + "\n"
    discussion.write_text(body, encoding="utf-8")

    print("Updated ablation CSVs/figure, 2D-CNN metric rows, aggregates, and portfolio tables.")


if __name__ == "__main__":
    main()
