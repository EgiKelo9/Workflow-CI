import os
import shutil
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
import mlflow
import mlflow.sklearn

def main():
    print("1. Memuat Dataset...")
    df = pd.read_csv("pinhomedataset_preprocessing.csv")

    columns_to_drop = ['price_in_rp', 'district', 'city', 'certificate', 'furnishing']
    columns_to_drop = [c for c in columns_to_drop if c in df.columns]
    
    X = df.drop(columns=columns_to_drop)
    y = df['price_in_rp']

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=df['city_encoded']
    )

    print("2. Melatih Model (CI Pipeline)...")
    model = RandomForestRegressor(
        max_depth=30,
        max_features='sqrt',
        min_samples_leaf=2,
        min_samples_split=5,
        n_estimators=300,
        random_state=42,
        n_jobs=-1
    )
    model.fit(X_train, y_train)
    
    score = model.score(X_test, y_test)
    print(f"R2 Score: {score:.4f}")

    print("3. Menyimpan Model untuk Docker Build...")
    model_path = "model_artifact"
    
    if os.path.exists(model_path):
        shutil.rmtree(model_path)
        
    mlflow.sklearn.save_model(model, model_path)
    print(f"Model berhasil disimpan di direktori: {model_path}/")

if __name__ == "__main__":
    main()