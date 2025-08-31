import pandas as pd

df = pd.read_csv("data/IMDB.csv")  # <-- change to your file
# try common column names: 'label', 'sentiment'
label_col = "label" if "label" in df.columns else "sentiment"

map_to_int = {
    "positive": 1, "pos": 1, "Positive": 1, "POS": 1,
    "negative": 0, "neg": 0, "Negative": 0, "NEG": 0,
    1: 1, 0: 0
}
df["label"] = df[label_col].map(map_to_int)
assert df["label"].isin([0,1]).all(), "Found labels not in {0,1}"
# pick a text column (common: 'review', 'text')
text_col = "review" if "review" in df.columns else "text"
df = df[[text_col, "label"]].rename(columns={text_col: "text"})
df.to_csv("data/imdb.csv", index=False)
print(df.head())