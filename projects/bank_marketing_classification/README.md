# Bank Marketing Classification with PyTorch

## Project Overview

This project focuses on predicting whether a bank client will subscribe to a term deposit using a neural network implemented in PyTorch.

The project explores binary classification, data preprocessing, neural network training, and regularization techniques.

## Dataset

Bank Marketing Dataset

Source: [Bank Marketing Dataset](https://raw.githubusercontent.com/j-rchd/Kaggle_Bank_Marketing/master/bank-full.csv)

## Technologies

- Python
- PyTorch
- Pandas
- NumPy
- Matplotlib
- Scikit-learn

## Workflow

1. Exploratory Data Analysis (EDA)
2. Data preprocessing and categorical encoding
3. Train, validation, and test splitting
4. Feature scaling using MinMaxScaler
5. Neural network implementation with PyTorch
6. Model training with Early Stopping
7. Regularization experiments:
   - Baseline
   - L1 Regularization
   - Weight Decay
8. Model evaluation and comparison

## Model Performance

| Metric | Baseline | L1 | Weight Decay |
|---|---:|---:|---:|
| Accuracy | 0.9018 | 0.9073 | 0.9072 |
| Precision | 0.6146 | 0.6253 | 0.6377 |
| Recall | 0.4310 | 0.5189 | 0.4792 |
| F1 Score | 0.5067 | 0.5671 | 0.5472 |
| ROC-AUC | 0.9221 | 0.9251 | 0.9230 |

## Conclusion

Among the three experiments, L1 Regularization achieved the highest F1 Score, Recall, and ROC-AUC on the test set.

Weight Decay achieved the highest Precision.

These results suggest that regularization improved the model's generalization compared with the baseline experiment.

## Future Improvements

- Evaluate the impact of removing the `duration` feature.
- Experiment with different neural network architectures.
- Tune hyperparameters.
- Investigate class imbalance and decision threshold optimization.
