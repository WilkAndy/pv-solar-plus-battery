import re
import pandas as pd
import numpy as np
from pathlib import Path
import warnings
import argparse
import os
import tempfile

RAW_DIR = Path("raw_data")
INDICATORS = [
    "Battery Power(kW)",
    "Battery SOC(%)",
    "Grid Power(kW)",
    "Load Power(kW)",
    "PV Power(kW)",
]
TIMES = [f"{hour:02d}:{minute:02d}" for hour in range(24) for minute in range(0, 60, 5)]
COLUMNS = ["Date", "Indicator", *TIMES, "Notes"]


warnings.filterwarnings(
    "ignore",
    message="Workbook contains no default style",
    category=UserWarning,
    module="openpyxl"
)

def file_list(directory):
    '''Returns a list of Paths, which are the data files to be parsed, which have been downloaded from SEMS+ and put into the directory'''
    files = sorted(directory.glob("Station Operation Report*.xlsx"))
    all_files = list(directory.glob("*"))

    if set(files) != set(all_files):
        raise ValueError(f"Unknown file type in {directory}.  You must remove files not of the form 'Station Operation Report*.xlsx'")
    return files

def parse_excel_and_deidentify(fn):
    '''Get relevant data from the raw excel file that has been downloaded from SEMS+'''
    date = pd.read_excel(fn, header=None, usecols="A", skiprows=1, nrows=1).iloc[0, 0]
    date = pd.to_datetime(date.split(":")[-1].strip(), format="%d-%m-%Y")
    # Row 3 is the header; rows 4-8 contain the five indicators.
    # Column A, which contains identifying information, is never imported here.
    df = pd.read_excel(fn, header=2, usecols="B:KD", nrows=5).copy()
    # shove in date
    df.insert(0, "Date", date)
    return df

def normalise_time_columns(df):
    df = df.copy()
    df.columns = [
        re.sub(r"^(\d{2}:\d{2})\.\d+$", r"\1", col)
        if isinstance(col, str) else col
        for col in df.columns
    ]
    return df

def check_date(df, date):
    if not (df["Date"] == date).all():
        raise ValueError(f"Date mismatch: expected {date}")

def add_notes(df):
    df = df.copy()
    df["Notes"] = "Data from SEMS+"
    return df

def add_note(note, message):
    """Append a message without duplicating an existing message."""
    parts = [part.strip() for part in str(note).split("; ") if part.strip() and part != "nan"]
    if message not in parts:
        parts.append(message)
    return "; ".join(parts)


def check_times(df):
    """Validate time columns, merging duplicates and filling missing times."""
    if df.empty:
        return df.reindex(columns=COLUMNS)  # an empty df with correct columns

    df = df.copy()
    time_columns = [col for col in df.columns if col not in ("Date", "Indicator", "Notes")]

    # Remove unexpected time columns
    unexpected = set(time_columns) - set(TIMES)
    if unexpected:
        df = df.drop(columns=list(unexpected))
        message = f"{len(unexpected)} unexpected time column(s) removed"
        df["Notes"] = df["Notes"].map(
            lambda note: add_note(note, message)
        )

    # Merge duplicate time columns
    for time in TIMES: # go through TIMES, one-by-one

        if time not in df.columns:
            # for now, skip times that are not present (missing columns are handled later)
            continue

        duplicates = df.loc[:, df.columns == time] # all columns that match the current time

        if duplicates.shape[1] <= 1:
            # shape[1] gives the number of columns.  if there is only one, then that's great, and we'll go immediately to looking at the next time
            continue

        # Count conflicting values separately for each row
        conflicts = duplicates.nunique(axis=1, dropna=True) > 1 # nunique(axis=1) conts distinct values across columns, and dropna=True excludes missing values from that ocount, and >1 identifies rows containing more than one distinct non-null measurement.  So, the result is a Boolean Series, eg {0: True, 1: False, 2: False}

        # Retain the first non-NaN value in each row
        merged = duplicates.bfill(axis=1).iloc[:, 0] # bfill(axis=1) fills missing values horizontally, using the next non-null value to the right, then iloc gets the first column

        # Remove all occurrences, then insert the merged column
        df = df.drop(columns=time)
        df[time] = merged # now there's exactly one column for this time

        message = f"{duplicates.shape[1] - 1} duplicate {time} column(s) merged"
        df["Notes"] = df["Notes"].map(
            lambda note: add_note(note, message)
        )

        df.loc[conflicts, "Notes"] = df.loc[conflicts, "Notes"].map(
            lambda note: add_note(note, f"Conflicting measurements at {time}")
        )

    # Insert missing time columns
    missing = set(TIMES) - set(df.columns)

    if missing:
        df = df.reindex(columns=COLUMNS)

        message = "Partially filled with NaNs due to missing SEMS+ data"
        df["Notes"] = df["Notes"].map(
            lambda note: add_note(note, message)
        )

    return df[COLUMNS] # return columns in correct order


def check_indicators(df):
    """Remove unknown indicators, merge duplicates, and fill missing indicator rows."""
    if df.empty:
        return df.reindex(columns=COLUMNS).copy() # an empty df with correct columns

    df = df.copy()
    # Treat blank indicator labels as unexpected, too.
    valid = df["Indicator"].isin(INDICATORS)
    removed = int((~valid).sum()) # number of unexpected indicators
    df = df.loc[valid].copy() # just the rows with expected indicators
    if df.empty:
        return df.reindex(columns=COLUMNS)

    if removed:
        # add a message to the remaining (valid) rows if rows were removed
        message = f"{removed} unexpected indicator row(s) removed from SEMS+ data"
        df["Notes"] = df["Notes"].map(lambda note: add_note(note, message))

    rows = []
    for indicator in INDICATORS: # build rows one-by-one
        group = df.loc[df["Indicator"] == indicator] # get all the rows (usually just 1) corresponding to this indicator
        if group.empty:
            # build an appropriate NaN row if the indicator does not appear in the df
            row = {col: np.nan for col in TIMES}
            row.update({
                "Date": df["Date"].iloc[0],
                "Indicator": indicator,
                "Notes": "Filled with NaNs due to missing SEMS+ data",
            })
            if removed:
                row["Notes"] = add_note(row["Notes"], message)
            rows.append(row)
            continue

        # we might have duplicate rows for this indicator
        first = group.iloc[0] # default to using the first occurance
        row = {"Date": first["Date"], "Indicator": indicator}
        # First non-null value for each time, even if it comes from a later row.
        row.update(group[TIMES].bfill().iloc[0].to_dict()) # get the data for the 288 times, then bfill replaces missing values with the next available non-NaN value within the same column, then iloc[0] gets the first row, then to_dict() and update() adds the measurements to the output row
        notes = list(dict.fromkeys(group["Notes"].dropna().astype(str)))
        note = "; ".join(notes)
        if len(group) > 1:
            note = add_note(note, f"{len(group) - 1} duplicate indicator row(s) merged")
            conflicts = sum(group[col].dropna().nunique() > 1 for col in TIMES) # counts columns containing conflicting non-NaN measurements: dropna removes missing measurement, nunique conts distinct remaining values.  Eg [1.1, NaN, 1.4] is a conflict, whereas [1.1, NaN, 1.2] is not
            if conflicts:
                note = add_note(note, f"{conflicts} conflicting measurements")
        row["Notes"] = note
        rows.append(row)

    return pd.DataFrame(rows, columns=COLUMNS)

def update_csv(new_data, input_file, output_file, mode):
    """Combine new data with existing CSV data and save atomically."""

    if input_file.exists():
        existing = pd.read_csv(input_file, parse_dates=["Date"])
    else:
        existing = pd.DataFrame(columns=COLUMNS)

    if list(existing.columns) != COLUMNS:
        raise ValueError(f"Unexpected CSV structure in {input_file}")

    if mode == "overwrite":
        # Remove existing rows for dates present in the new data.
        new_dates = new_data["Date"].unique()

        existing = existing.loc[~existing["Date"].isin(new_dates)]

    combined = pd.concat([existing, new_data], ignore_index=True)
    combined = combined.sort_values(by=["Date", "Indicator"], ignore_index=True)

    # Write to a temporary file in the output directory, just in case writing doesn't work, so avoid partial writing due to write-failure, and hence losing data
    output_file.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.NamedTemporaryFile(
        mode="w",
        suffix=".csv",
        dir=output_file.parent,
        delete=False,
    ) as tmp:
        temp_path = Path(tmp.name)

    try:
        combined.to_csv(temp_path, index=False)
        os.replace(temp_path, output_file)  # -> good, the writing worked!
    finally:
        temp_path.unlink(missing_ok=True)

    print(f"Saved {len(combined)} rows to {output_file}")
    
def parse_args():
    parser = argparse.ArgumentParser(
        description="Process SEMS+ Excel reports and update a CSV.",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )

    parser.add_argument(
        "--input",
        type=Path,
        default=Path("data.csv"),
        help="Existing CSV file to read",
    )

    parser.add_argument(
        "--output",
        type=Path,
        default=Path("data.csv"),
        help="CSV file to write",
    )

    parser.add_argument(
        "--mode",
        choices=["overwrite", "append"],
        default="overwrite",
        help="Replace existing dates or append all new data",
    )

    return parser.parse_args()

def main():
    args = parse_args()
    frames = []
    processed_dates = set()
    for fn in file_list(RAW_DIR):
        match = re.search(r"\((\d{8})\)", fn.name)
        if match is None:
            raise ValueError(f"Cannot extract date from filename: {fn.name}")
        timestamp = pd.to_datetime(match.group(1), format="%Y%m%d")
        df = parse_excel_and_deidentify(fn)
        check_date(df, timestamp)
        df = add_notes(df)
        df = normalise_time_columns(df)
        df = check_times(df)
        df = check_indicators(df)
        if not df.empty:
            if args.mode == "overwrite" and timestamp in processed_dates:
                raise ValueError(f"Multiple reports contain data for {timestamp:%Y-%m-%d}")
            processed_dates.add(timestamp)
            frames.append(df)

    if not frames:
        print("No usable data found; CSV not changed.")
        return

    new_data = pd.concat(frames, ignore_index=True)
    update_csv(new_data, input_file=args.input, output_file=args.output, mode=args.mode,)


if __name__ == "__main__":
    main()
