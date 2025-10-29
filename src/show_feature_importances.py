import pathlib
import joblib
import numpy as np
import sys

def resolve_model_path():
    base = pathlib.Path(__file__).resolve().parent
    candidates = [
        base / "models" / "fraud_model.joblib",   # expected when running from src
        base.parent / "models" / "fraud_model.joblib"  # fallback (project root)
    ]
    for p in candidates:
        if p.exists():
            return p
    print("Model file not found. Checked:\n  " + "\n  ".join(str(p) for p in candidates))
    sys.exit(1)

def extract_classifier(pipe):
    # If pipeline with named_steps
    if hasattr(pipe, "named_steps"):
        # Try common names
        for name in ("classifier", "model", "clf"):
            if name in pipe.named_steps:
                return pipe.named_steps[name]
        # fallback: last step
        last = list(pipe.named_steps.items())[-1][1]
        return last
    return pipe

def get_feature_names_from_preprocessor(preprocessor):
    # Try get_feature_names_out (sklearn >=1.0)
    try:
        names = preprocessor.get_feature_names_out()
        return list(names)
    except Exception:
        pass

    # Fallback: inspect transformers_
    names = []
    try:
        for name, transformer, cols in preprocessor.transformers_:
            if transformer is None or name == "remainder":
                continue
            # If transformer is a Pipeline, get the final estimator
            t = transformer
            if hasattr(transformer, "named_steps"):
                # find OneHotEncoder or passthrough inside pipeline
                try:
                    t = transformer.named_steps[list(transformer.named_steps.keys())[-1]]
                except Exception:
                    t = transformer
            # If OneHotEncoder
            if hasattr(t, "get_feature_names_out"):
                try:
                    out = t.get_feature_names_out(cols)
                    names.extend(list(out))
                    continue
                except Exception:
                    pass
            # If encoder has categories_ (classic OneHotEncoder)
            if hasattr(t, "categories_"):
                for col, cats in zip(cols, t.categories_):
                    for cat in cats:
                        names.append(f"{col}__{cat}")
                continue
            # numeric passthrough or unknown: append cols as-is
            if isinstance(cols, (list, tuple, np.ndarray)):
                names.extend(list(cols))
            else:
                names.append(str(cols))
    except Exception:
        pass

    return names

def main():
    model_path = resolve_model_path()
    print(f"Loading model from {model_path}...")
    pipe = joblib.load(model_path)

    clf = extract_classifier(pipe)
    if not hasattr(clf, "feature_importances_"):
        print("Classifier does not expose feature_importances_. It may not be a tree-based model.")
        sys.exit(1)

    importances = np.asarray(clf.feature_importances_)
    # Attempt to get feature names
    feature_names = None
    if hasattr(pipe, "named_steps") and "preprocessor" in pipe.named_steps:
        pre = pipe.named_steps["preprocessor"]
        feature_names = get_feature_names_from_preprocessor(pre)

    if feature_names is None or len(feature_names) != len(importances):
        # best-effort fallback: index-based names
        feature_names = [f"f{i}" for i in range(len(importances))]
        print("Warning: could not reliably extract feature names from preprocessor. Using generic names.")

    # Sort by importance desc
    idx = np.argsort(importances)[::-1]
    print("\nTop features by importance:")
    top_n = min(30, len(importances))
    for rank in range(top_n):
        i = idx[rank]
        print(f"{rank+1:2d}. {feature_names[i]:40s} {importances[i]:.6f}")

    # Print full summary
    print("\nFull feature importance summary (descending):")
    for i in idx:
        print(f"{feature_names[i]:40s} {importances[i]:.6f}")

if __name__ == "__main__":
    main()