import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
import mlflow.sklearn
import shutil
import os

# Nama folder output
output_path = "model_output"

# Bersihkan folder lama jika ada
if os.path.exists(output_path):
    shutil.rmtree(output_path)

# Load Data
# Pastikan train_pca.csv ada di repo GitHub Anda nanti!
try:
    data = pd.read_csv("train_pca.csv")
except FileNotFoundError:
    print("Dataset tidak ditemukan!")
    exit(1)

X = data.drop("Credit_Score", axis=1)
y = data["Credit_Score"]
X_train, X_test, y_train, y_test = train_test_split(X, y, random_state=42, test_size=0.2)
input_example = X_train.iloc[0:5]

print("🚀 Memulai Training di GitHub Actions...")
model = RandomForestClassifier(n_estimators=100, max_depth=10) # Parameter serius
model.fit(X_train, y_train)

# SIMPAN MODEL (Tanpa server MLflow, langsung ke folder lokal)
print(f"💾 Menyimpan model ke {output_path}...")
mlflow.sklearn.save_model(
    sk_model=model,
    path=output_path,
    input_example=input_example
)
print("✅ Selesai.")