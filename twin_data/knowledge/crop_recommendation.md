# Crop recommendation (AgriVision)

- Model: a calibrated Random Forest classifier.
- Task: recommend the best crop among 22 crop types, using about 2,200 samples.
- Features: soil nutrients N, P, K, temperature, humidity, pH, and rainfall.
- Calibration: so the predicted probabilities are closer to how often the model is actually right.
- Explainability: feature importance, so I can tell the user which factors pushed the model toward a crop.

Why Random Forest: the data is tabular, it works well without heavy preprocessing, it handles non-linear relationships, and it gives feature importance.

Known limitation: the dataset is small and fairly clean. It does not capture everything about real farms, like local market prices or water availability, so the recommendation is decision support, not a final decision.
