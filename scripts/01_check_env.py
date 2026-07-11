from pathlib import Path
import pandas as pd
import torch
import pickle

ROOT = Path.cwd()
DATA = ROOT
MODELS = ROOT / "models"
SUBS = ROOT / "submissions"
WORK = ROOT / "work"

print("ROOT =", ROOT)

files = [
    DATA / "Train.csv",
    DATA / "Val.csv",
    DATA / "Test.csv",
    DATA / "SampleSubmission.csv",
    MODELS / "FINAL_global_models.pkl",
    MODELS / "lgb_subset_models_avg.pkl",
    MODELS / "feature_metadata_v2.pkl",
    SUBS / "submission_ltr_metric_specific.csv",
]

print("\n=== FILE CHECK ===")
for f in files:
    print(f.name, "OK" if f.exists() else "MISSING", f"{f.stat().st_size/1024/1024:.2f} MB" if f.exists() else "")

print("\n=== GPU CHECK ===")
print("CUDA available:", torch.cuda.is_available())
if torch.cuda.is_available():
    print("GPU:", torch.cuda.get_device_name(0))
    print("VRAM GB:", round(torch.cuda.get_device_properties(0).total_memory / 1024**3, 2))

print("\n=== DATA CHECK ===")
train = pd.read_csv(DATA / "Train.csv")
val = pd.read_csv(DATA / "Val.csv")
test = pd.read_csv(DATA / "Test.csv")
sub = pd.read_csv(DATA / "SampleSubmission.csv")

print("Train:", train.shape, train.columns.tolist())
print("Val:", val.shape, val.columns.tolist())
print("Test:", test.shape, test.columns.tolist())
print("SampleSubmission:", sub.shape, sub.columns.tolist())
print("Train subsets:", train["subset"].value_counts().to_dict())
print("Val subsets:", val["subset"].value_counts().to_dict())
print("Test subsets:", test["subset"].value_counts().to_dict())

print("\n=== MODEL CHECK ===")
for f in [
    MODELS / "FINAL_global_models.pkl",
    MODELS / "lgb_subset_models_avg.pkl",
    MODELS / "feature_metadata_v2.pkl",
]:
    with open(f, "rb") as fp:
        obj = pickle.load(fp)
    print(f.name, type(obj))

champ = pd.read_csv(SUBS / "submission_ltr_metric_specific.csv")
print("\nChampion submission:", champ.shape)
print("Nulls:", champ.isna().sum().to_dict())

print("\nREADY.")