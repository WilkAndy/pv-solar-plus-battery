"""Plot daily PV power profiles and daily PV energy by calendar date."""
import argparse
from pathlib import Path
import calendar

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.cm import ScalarMappable
from matplotlib.colors import Normalize
from matplotlib.collections import LineCollection

TIMES = [f"{h:02d}:{m:02d}" for h in range(24) for m in range(0, 60, 5)]
CMAP = plt.get_cmap("coolwarm")


def seasonal_position(date):
    """Blue near 21 June; red near 21 December (approximate solstices)."""
    day = date.day_of_year
    year_length = 366 if date.is_leap_year else 365
    december_21 = pd.Timestamp(year=date.year, month=12, day=21).day_of_year
    return (1 + np.cos(2 * np.pi * (day - december_21) / year_length)) / 2


def read_indicator(df, indicator):
    pv = df.loc[df["Indicator"] == indicator].sort_values("Date")
    if pv.empty:
        raise ValueError(f"No {indicator} rows found")
    missing = set(TIMES) - set(pv.columns)
    if missing:
        raise ValueError(f"Missing time columns: {sorted(missing)}")
    return pv


def add_colourbar(fig, ax):
    cb = fig.colorbar(ScalarMappable(norm=Normalize(0, 1), cmap=CMAP), ax=ax, pad=0.02)
    cb.set_ticks([0, 0.5, 1], labels=["21 Jun", "Equinox", "21 Dec"])


def finish(fig, output, show):
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(output, dpi=160)
    print(f"Saved plot to {output}")
    if show:
        plt.show()
    plt.close(fig)


def plot_pv(pv, output, show=False, running_mean=6):
    hours = np.arange(len(TIMES)) / 12
    fig, ax = plt.subplots()
    alpha = 0.75 if len(pv) <= 20 else 0.12
    width = 1.2 if len(pv) <= 20 else 0.6
    for _, row in pv.iterrows():
        values = pd.to_numeric(row[TIMES], errors="coerce").to_numpy(dtype=float)
        values = pd.Series(values).rolling(running_mean, min_periods=1, center=True).median()
        ax.plot(hours, values, color=CMAP(seasonal_position(row["Date"])),
                alpha=alpha, linewidth=width)
    ax.set(xlabel="Time of day", ylabel="PV power (kW)",
           title="Daily PV power profiles", xlim=(4, 20), ylim=(0, 8.55))
    ax.set_xticks(np.arange(4, 21, 2), [f"{h:02d}:00" for h in range(4, 21, 2)])
    ax.grid(True, alpha=0.25)
    add_colourbar(fig, ax)
    finish(fig, output, show)


def plot_battery_soc(soc, output, show=False, running_mean=1):
    """Plot daily battery state-of-charge profiles with seasonal colours."""
    hours = np.arange(len(TIMES)) / 12
    fig, ax = plt.subplots()
    alpha = 0.75 if len(soc) <= 20 else 0.12
    width = 1.2 if len(soc) <= 20 else 0.6
    for _, row in soc.iterrows():
        values = pd.to_numeric(row[TIMES], errors="coerce").to_numpy(dtype=float)
        values = pd.Series(values).rolling(running_mean, min_periods=1, center=True).mean()
        ax.plot(hours, values, color=CMAP(seasonal_position(row["Date"])),
                alpha=alpha, linewidth=width)
    ax.set(xlabel="Time of day", ylabel="Battery SOC (%)",
           title="Daily battery state of charge", xlim=(0, 24), ylim=(0, 100))
    ax.set_xticks(np.arange(0, 25, 4), [f"{h:02d}:00" for h in range(0, 25, 4)])
    ax.grid(True, alpha=0.25)
    add_colourbar(fig, ax)
    finish(fig, output, show)


def plot_daily_energy(pv, output, show=False):
    """Plot kWh per day, aligned by month/day, with one series per year."""
    dates = pv["Date"]
    values = pv[TIMES].apply(pd.to_numeric, errors="coerce")
    # A missing reading means daily energy is unknown, not zero.
    energy = values.sum(axis=1, min_count=len(TIMES)) / 12.0
    daily = pd.DataFrame({"Date": dates, "Energy": energy})
    if daily["Date"].duplicated().any():
        raise ValueError("Duplicate PV dates: resolve duplicate daily reports before plotting energy")

    fig, ax = plt.subplots()
    for year, group in daily.groupby(daily["Date"].dt.year):
        group = group.sort_values("Date")
        # A leap-year February 29 maps naturally between February 28 and March 1.
        x = np.array([(d - pd.Timestamp(d.year, 1, 1)).days + 1
                      + (0 if calendar.isleap(d.year) or d.month <= 2 else 1)
                      for d in group["Date"]], dtype=float)
        y = group["Energy"].to_numpy(dtype=float)
        colours = np.array([seasonal_position(d) for d in group["Date"]])
        if False:
            ax.scatter(x, y, c=colours, cmap=CMAP, vmin=0, vmax=1,
                       s=12, zorder=3, label=str(year))
        # Connect only consecutive dates; don't imply measurements in gaps.
        for i in range(len(x) - 1):
            if x[i + 1] - x[i] != 1 or not np.isfinite(y[i:i+2]).all():
                continue
            segment = np.array([[[x[i], y[i]], [x[i+1], y[i+1]]]])
            lc = LineCollection(segment, cmap=CMAP, norm=Normalize(0, 1), linewidths=1.5)
            lc.set_array(np.array([(colours[i] + colours[i+1]) / 2]))
            ax.add_collection(lc)

    month_starts = [pd.Timestamp(2024, m, 1).day_of_year for m in range(1, 13)]
    ax.set_xticks(month_starts, [f"1 {calendar.month_abbr[m]}" for m in range(1, 13)])
    plt.setp(ax.get_xticklabels(), rotation=45, ha="right", rotation_mode="anchor")
    ax.set(xlim=(1, 366), ylabel="Energy generated (kWh)", title="Daily PV energy generation")
    ax.autoscale(axis="y")
    ax.set_ylim([30,55])
    ax.grid(True, alpha=0.25)
    #ax.legend(title="Year")
    add_colourbar(fig, ax)
    finish(fig, output, show)


def main():
    parser = argparse.ArgumentParser(
        description="Plot PV power profiles and daily PV energy.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument("--input", type=Path, default=Path("data.csv"), help="Input CSV")
    parser.add_argument("--output", type=Path, default=Path("pv_power.png"),
                        help="Output filename for the power plot")
    parser.add_argument("--energy_output", type=Path, default=Path("pv_energy.png"),
                        help="Output filename for the daily energy plot")
    parser.add_argument("--soc_output", type=Path, default=Path("battery_soc.png"),
                        help="Output filename for the battery SOC plot")
    parser.add_argument("--soc_running_mean", type=int, default=1,
                        help="Centred smoothing window for battery SOC in five-minute samples")
    parser.add_argument("--show", action="store_true", help="Display plots as well as saving")
    parser.add_argument("--running_mean", type=int, default=12,
                        help="Centred smoothing window in five-minute samples (power plot only)")
    args = parser.parse_args()
    if args.running_mean < 1:
        parser.error("--running_mean must be a positive integer")
    if args.soc_running_mean < 1:
        parser.error("--soc_running_mean must be a positive integer")
    data = pd.read_csv(args.input, parse_dates=["Date"])
    pv = read_indicator(data, "PV Power(kW)")
    plot_pv(pv, args.output, args.show, args.running_mean)
    plot_daily_energy(pv, args.energy_output, args.show)
    soc = read_indicator(data, "Battery SOC(%)")
    plot_battery_soc(soc, args.soc_output, args.show, args.soc_running_mean)


if __name__ == "__main__":
    main()
