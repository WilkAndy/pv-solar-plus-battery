"""Plot daily SEMS+ PV power profiles with seasonal colours."""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import Normalize
from matplotlib.cm import ScalarMappable


def seasonal_position(date):
    """Return 0 at the June solstice and 1 at the December solstice.

    Uses a smooth annual cycle, so the same calendar day has the same
    colour in every year. Solstice dates are approximate (21 June/December).
    """
    day = date.day_of_year
    year_length = 366 if date.is_leap_year else 365
    december_21 = pd.Timestamp(
        year=date.year, month=12, day=21
    ).day_of_year

    return (1 + np.cos(2 * np.pi * (day - december_21) / year_length)) / 2


def plot_pv(csv_file, output=Path("pv_power.png"), show=False, running_mean=6):
    if running_mean < 1:
        raise ValueError("--running_mean must be a positive integer")
    df = pd.read_csv(csv_file, parse_dates=["Date"])
    pv = df.loc[df["Indicator"] == "PV Power(kW)"].sort_values("Date")
    if pv.empty:
        raise ValueError("No PV Power(kW) rows found")

    times = [f"{hour:02d}:{minute:02d}" for hour in range(24) for minute in range(0, 60, 5)]
    missing = set(times) - set(pv.columns)
    if missing:
        raise ValueError(f"Missing time columns: {sorted(missing)}")

    hours = np.arange(len(times)) / 12
    fig, ax = plt.subplots()
    cmap = plt.get_cmap("coolwarm")
    alpha = 0.75 if len(pv) <= 20 else 0.12
    linewidth = 1.2 if len(pv) <= 20 else 0.6

    for _, row in pv.iterrows():
        values = pd.to_numeric(row[times], errors="coerce").to_numpy(dtype=float)
        values = pd.Series(values).rolling(window=running_mean, min_periods=1, center=True).mean().to_numpy()
        colour = cmap(seasonal_position(row["Date"]))
        ax.plot(hours, values, color=colour, alpha=alpha, linewidth=linewidth,
                label=row["Date"].strftime("%Y-%m-%d"))

    ax.set(xlabel="Time of day", ylabel="PV power (kW)",
           title="Daily PV power profiles", xlim=(4, 20), ylim=(0, 8.55))
    ax.set_xticks(np.arange(4, 21, 2))
    ax.set_xticklabels([f"{h:02d}:00" for h in range(4, 21, 2)])
    ax.grid(True, alpha=0.25)

    colourbar = fig.colorbar(ScalarMappable(norm=Normalize(0, 1), cmap=cmap),
                             ax=ax, pad=0.02)
    colourbar.set_ticks([0, 0.5, 1])
    colourbar.set_ticklabels(["21 Jun", "Equinox", "21 Dec"])
    fig.tight_layout()

    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(output, dpi=160)
    print(f"Saved plot to {output}")
    if show:
        plt.show()
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(
        description="Plot daily PV power profiles coloured by season.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--input", type=Path, default=Path("data.csv"),
                        help="Input CSV")
    parser.add_argument("--output", type=Path, default=Path("pv_power.png"),
                        help="Output image filename")
    parser.add_argument("--show", action="store_true", help="Display the plot as well as saving it")
    parser.add_argument("--running_mean", type=int, default=6,
                        help="Centred running-mean window in five-minute samples")
    args = parser.parse_args()
    if args.running_mean < 1:
        parser.error("--running_mean must be a positive integer")
    plot_pv(args.input, args.output, args.show, args.running_mean)


if __name__ == "__main__":
    main()
