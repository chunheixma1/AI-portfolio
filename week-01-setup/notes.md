# Week 1 — first evaluation exercise

Logistic regression on scikit-learn digits (8x8 images), 75/25 train/test split.

- Test accuracy: 0.962 (17 errors / 450 held-out samples)
- Weakest class: 8 (precision 0.86, recall 0.86), mostly confused with 1
- Some errors were high-confidence (true 8 predicted as 5 at 0.93),
  so model confidence is not a reliability guarantee.
- Lesson: headline accuracy hides per-class failure modes;
  confusion matrix + per-class metrics are the real test report.