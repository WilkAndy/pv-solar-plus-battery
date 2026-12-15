import pandas as pd

# Create a DataFrame with duplicate column names
df = pd.DataFrame(
    [[1, 2, 3]],
    columns=["00:00", "00:05", "00:05"]
)

df.to_excel("test.xlsx", index=False)

# Read it back
df2 = pd.read_excel("test.xlsx")

print(df2.columns.tolist())
