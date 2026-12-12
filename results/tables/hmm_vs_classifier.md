| Data | Decoder | Classifier-only accuracy | Viterbi accuracy | Change (pp) [95% CI] | Trips better / worse | Continuity clf / Viterbi | Route F1 clf / reconstructed | Edit similarity clf / reconstructed |
|---|---|---|---|---|---|---|---|---|
| train, out-of-fold | start config | 87.45% | 92.58% | +5.13 [+3.37, +6.98] | 76 / 1 | 89.9% / 98.5% | 0.857 / 0.954 | 0.593 / 0.859 |
| student_test (final model) | start config | 88.24% | 92.74% | +4.50 [+3.04, +5.82] | 10 / 0 | 92.1% / 98.5% | 0.874 / 0.970 | 0.592 / 0.884 |
| train, out-of-fold | tuned | 87.45% | 92.74% | +5.29 [+3.44, +7.18] | 75 / 3 | 89.9% / 98.6% | 0.857 / 0.955 | 0.593 / 0.863 |
| student_test (final model) | tuned | 88.24% | 92.49% | +4.24 [+3.17, +5.17] | 10 / 0 | 92.1% / 98.6% | 0.874 / 0.972 | 0.592 / 0.889 |
