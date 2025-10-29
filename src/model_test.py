import sys
import pathlib
import joblib
import numpy as np
import pandas as pd

from train import feature_engineer, INPUT_FILE, MODEL_FILE

def test_model_performance():
    # Use explicit paths for the data and model (do not use INPUT_FILE or MODEL_FILE)
    project_root = pathlib.Path(__file__).resolve().parent.parent
    data_path = project_root / "data" / "synthetic_transactions_test.csv"
    model_path = project_root / "models" / "fraud_model.joblib"

 
    if not data_path.exists():
        print(f"Error: data file not found at {data_path}")
        sys.exit(1)
    if not model_path.exists():
        print(f"Error: model file not found at {model_path}")
        sys.exit(1)

    print(f"Loading data from {data_path}...")
    df = pd.read_csv(data_path)
    print("Applying feature engineering...")
    df = feature_engineer(df)

    if 'Is_Suspicious' not in df.columns:
        print("Error: target column 'Is_Suspicious' not found in dataset")
        sys.exit(1)

    print(f"Loading model from {model_path}...")
    model = joblib.load(model_path)

    # Predict probabilities (assume classifier supports predict_proba)
    try:
        # if model is a pipeline that expects specific feature columns, pass the full engineered df
        probs = model.predict_proba(df)
    except Exception as e:
        print(f"Error calling predict_proba on model: {e}")
        sys.exit(1)

    # probability of class 1 (suspicious)
    all_predictions = np.asarray(probs)[:, 1]
    is_fraud_labels = df['Is_Suspicious'].astype(int).to_numpy()

    print(f"\n[DEBUG] Predictions - min: {all_predictions.min():.4f}, max: {all_predictions.max():.4f}, mean: {all_predictions.mean():.4f}")

    # Separate
    fraud_mask = is_fraud_labels == 1
    legit_mask = is_fraud_labels == 0

    fraud_preds = all_predictions[fraud_mask]
    legit_preds = all_predictions[legit_mask]

    print(f"\n📊 Dataset Distribution:")
    print(f"   - Total: {len(all_predictions)}")
    print(f"   - Fraudulent: {fraud_mask.sum()} ({fraud_mask.sum()/len(all_predictions)*100:.2f}%)")
    print(f"   - Legitimate: {legit_mask.sum()} ({legit_mask.sum()/len(all_predictions)*100:.2f}%)")

    # Test frauds
    n_fraud_sample = min(20, len(fraud_preds))
    print(f"\n[Test 1] {n_fraud_sample} FRAUDULENT transactions:")
    print("-" * 60)

    if n_fraud_sample == 0:
        print("   No fraudulent examples in dataset to evaluate.")
    else:
        fraud_sample = fraud_preds[:n_fraud_sample]
        detected = int((fraud_sample > 0.5).sum())
        for idx, prob in enumerate(fraud_sample):
            status = "✅ DETECTED" if prob > 0.5 else "❌ MISSED"
            print(f"   {idx+1}. {status} ({prob:.4f})")

        print(f"\n   Summary: {detected}/{len(fraud_sample)} detected ({detected/len(fraud_sample)*100:.1f}%)")

    # Test legitimate
    n_legit_sample = min(20, len(legit_preds))
    print(f"\n[Test 2] {n_legit_sample} LEGITIMATE transactions:")
    print("-" * 60)

    if n_legit_sample == 0:
        print("   No legitimate examples in dataset to evaluate.")
    else:
        legit_sample = legit_preds[:n_legit_sample]
        correct = int((legit_sample <= 0.5).sum())
        for idx, prob in enumerate(legit_sample):
            status = "✅ CORRECT" if prob <= 0.5 else "❌ FALSE ALARM"
            print(f"   {idx+1}. {status} ({prob:.4f})")

        print(f"\n   Summary: {correct}/{len(legit_sample)} correct ({correct/len(legit_sample)*100:.1f}%)")

    # Full analysis (guard against empty groups)
    print(f"\n[Test 3] Full Distribution:")
    print("-" * 60)

    if len(fraud_preds) == 0 or len(legit_preds) == 0:
        print("   Skipping full distribution metrics because one of the groups is empty.")
    else:
        fraud_detected_pct = (fraud_preds > 0.5).sum() / len(fraud_preds) * 100
        legit_correct_pct = (legit_preds <= 0.5).sum() / len(legit_preds) * 100

        print(f"   Fraud Detection Rate: {fraud_detected_pct:.2f}% ({(fraud_preds > 0.5).sum()}/{len(fraud_preds)})")
        print(f"   Legitimate Accuracy: {legit_correct_pct:.2f}% ({(legit_preds <= 0.5).sum()}/{len(legit_preds)})")

        print(f"\n   Fraud Probs: min={fraud_preds.min():.4f}, max={fraud_preds.max():.4f}, mean={fraud_preds.mean():.4f}")
        print(f"   Legit Probs: min={legit_preds.min():.4f}, max={legit_preds.max():.4f}, mean={legit_preds.mean():.4f}")

    # Histogram
    print(f"\n[Test 4] Probability Distribution:")
    print("-" * 60)

    bins = [0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]
    fraud_hist, _ = np.histogram(fraud_preds, bins=bins) if len(fraud_preds) > 0 else (np.zeros(len(bins)-1, dtype=int), None)
    legit_hist, _ = np.histogram(legit_preds, bins=bins) if len(legit_preds) > 0 else (np.zeros(len(bins)-1, dtype=int), None)

    print(f"   {'Range':<12} {'Fraud':<10} {'Legit':<10}")
    for i in range(len(bins)-1):
        print(f"   {bins[i]:.1f}-{bins[i+1]:.1f}     {fraud_hist[i]:<10} {legit_hist[i]:<10}")

    print("\n" + "="*60)
    print("✅ TESTING COMPLETE")
    print("="*60 + "\n")

if __name__ == "__main__":
    test_model_performance()
