| Dataset | Type | Rows | Model | Metric | Baseline (mean ± std) | Strong Baseline (mean ± std) | RAG-Guided (mean ± std) | Delta vs Baseline | Delta vs Strong |
| :--- | :--- | ---: | :--- | :--- | :---: | :---: | :---: | :---: | :---: |
| **Breast Cancer** | binary_classification | 569 | Decision Tree | `balanced_accuracy` | `0.9355 ± 0.0171` | `0.9349 ± 0.0242` | `0.9359 ± 0.0198` | `+0.0004` | `+0.0010` |
| **Wine** | multiclass_classification | 178 | Decision Tree | `balanced_accuracy` | `0.9254 ± 0.0154` | `0.9443 ± 0.0377` | `0.9273 ± 0.0268` | `+0.0019` | `-0.0170` |
| **Iris** | multiclass_classification | 150 | Decision Tree | `balanced_accuracy` | `0.9467 ± 0.0298` | `0.9400 ± 0.0279` | `0.9400 ± 0.0279` | `-0.0067` | `+0.0000` |
| **Digits** | multiclass_classification | 1,797 | Logistic Regression | `balanced_accuracy` | `0.9682 ± 0.0050` | `0.9688 ± 0.0056` | `0.9682 ± 0.0050` | `+0.0000` | `-0.0006` |
| **Diabetes** | regression | 442 | Decision Tree Regressor | `rmse` | `65.8137 ± 5.4619` | `65.6262 ± 5.9384` | `65.6262 ± 5.9384` | `-0.1875` | `+0.0000` |
| **California Housing** | regression | 3,000 | Decision Tree Regressor | `rmse` | `0.7306 ± 0.0318` | `0.7078 ± 0.0217` | `0.7078 ± 0.0217` | `-0.0227` | `+0.0000` |
| **German Credit** | binary_classification | 1,000 | Decision Tree | `balanced_accuracy` | `0.6274 ± 0.0438` | `0.6181 ± 0.0359` | `0.6326 ± 0.0292` | `+0.0052` | `+0.0145` |
| **Pima Diabetes** | binary_classification | 768 | Decision Tree | `balanced_accuracy` | `0.7136 ± 0.0637` | `0.7185 ± 0.0736` | `0.7170 ± 0.0673` | `+0.0034` | `-0.0015` |
| **Titanic** | binary_classification | 887 | Decision Tree | `balanced_accuracy` | `0.7954 ± 0.0282` | `0.7799 ± 0.0469` | `0.7799 ± 0.0469` | `-0.0155` | `+0.0000` |
| **Adult Census** | binary_classification | 32,561 | Decision Tree | `balanced_accuracy` | `0.7658 ± 0.0090` | `0.7698 ± 0.0148` | `0.7698 ± 0.0148` | `+0.0040` | `+0.0000` |
| **Bank Marketing** | binary_classification | 45,211 | Decision Tree | `balanced_accuracy` | `0.6874 ± 0.0188` | `0.8339 ± 0.0041` | `0.8339 ± 0.0041` | `+0.1465` | `+0.0000` |
