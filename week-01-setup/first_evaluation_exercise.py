"""Week 1 exercise: the evaluation mindset in ML form.

Train a simple classifier on scikit-learn's digits dataset (8x8 images),
then evaluate it properly: held-out test set, confusion matrix, per-class
metrics, and a look at the failures. This is the same discipline as a
V&V test report, applied to a model.

Run:  python first_evaluation_exercise.py
"""

from sklearn.datasets import load_digits
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import classification_report, confusion_matrix
from sklearn.model_selection import train_test_split


def main() -> None:
    digits = load_digits()
    X, y = digits.data, digits.target

    # Held-out test set: never train on data you evaluate on.
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.25, random_state=42, stratify=y
    )

    model = LogisticRegression(max_iter=1000)
    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)

    print(f"Test accuracy: {model.score(X_test, y_test):.3f}\n")
    print("Confusion matrix (rows = true, cols = predicted):")
    print(confusion_matrix(y_test, y_pred))
    print("\nPer-class report:")
    print(classification_report(y_test, y_pred))

    # Failure analysis: which samples did it get wrong, and how confident was it?
    probs = model.predict_proba(X_test)
    wrong = [i for i in range(len(y_test)) if y_pred[i] != y_test[i]]
    print(f"{len(wrong)} errors out of {len(y_test)} test samples.")
    for i in wrong[:5]:
        print(
            f"  true={y_test[i]} predicted={y_pred[i]} "
            f"confidence={probs[i].max():.2f}"
        )


if __name__ == "__main__":
    main()
