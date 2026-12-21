# Prediction horizon and meaning of risk

The proof-of-concept churn model predicts whether a customer churns 31 to 60 days after the observation date.

A high-risk flag indicates elevated predicted risk. It is not a guarantee: a flagged customer will not definitely leave, and an unflagged customer may still leave.

Scores are used to rank customers. They are not calibrated probabilities of leaving in the real customer base, because the training sample contained about half churners.
