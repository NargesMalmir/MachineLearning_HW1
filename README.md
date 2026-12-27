# Machine Learning — Assignment 1

This repository contains the analytical report and Python implementations for **Machine Learning Homework 1**, covering Bayesian decision theory, Maximum Likelihood Estimation (MLE), Naive Bayes spam filtering, and RGB-based sky image classification.

## Topics Covered

### 1. Theoretical & Analytical Foundations (Questions 1–7)
* **Bayesian Decision Theory:** Comparing Bayes decision rule with randomized decision rules, and deriving decision boundaries for Gaussian classes.
* **Effect of Priors & Covariance:** Analyzing how class priors and covariance matrices shift optimal decision boundaries.
* **Maximum Likelihood Estimation (MLE):** Parameter estimation for Bernoulli Naive Bayes and Poisson distributions, plus deriving the Least Squares (MSE) loss from MLE under Gaussian noise.

### 2. Practical Implementations
* **Spam Classification with Naive Bayes (Question 8):**
  * Trained a Naive Bayes classifier on **9,000 emails** (5,163 spam, 3,837 ham) using log-probabilities to prevent numerical underflow.
  * Applied **m-estimate smoothing** and analyzed test accuracy across different smoothing factors ($m = |V| \times \{1, 10, 100, 1000, 10000\}$).
  * **Results:** **90.20%** overall accuracy (**96.55%** on spam, **81.43%** on ham), peaking at **90.40%** for moderate $m$.
* **Sky Image Classification — Sunny vs. Cloudy (Question 9):**
  * Classified **80 sky images** (40 clear, 40 cloudy) resized to $200 \times 200$ RGB using color-based features (yellowness, brightness, color variation, blue dominance).
  * **Baseline Model (Full Image, `yellowness > 15`):** **83.8%** accuracy (Precision: **0.84**, Recall: **0.80**).
  * **Improved Model (Top Half / Sky Region, `yellowness > 25`):** **85.0%** accuracy (Precision: **0.87**, Recall: **0.82**).

## Repository Structure
* `HW1_ML.pdf` — Complete analytical solutions, derivations, figures, and confusion matrices.
* `Q8_NaiveBayes_Spam.ipynb` — Naive Bayes spam classifier, top-word analysis, and m-estimate smoothing evaluation.
* `Q9_Sky_Classifier_v1.ipynb` — Baseline RGB-based sky image classifier (full image) with confusion matrix evaluation.
* `Q9_Sky_Classifier_v2.ipynb` — Improved sky image classifier (top-half sky cropping & threshold tuning) with confusion matrix evaluation.

## Tools & Libraries
* **Language & Environment:** Python 3, Jupyter Notebook
* **Libraries:** `NumPy`, `Pillow (PIL)`, `scikit-learn`, `Matplotlib`, `Seaborn`
