# 🧬 NIPT Trisomy 21 & 18 Automated Detection (WPS + Machine Learning)

> **Non-Invasive Prenatal Testing (NIPT) bioinformatics pipeline & desktop GUI** combining **Gradient Boosting Regression (GBR)** on Windowed Protection Score (WPS) genomic profiles with **per-chromosome Z-score anomaly detection** to flag Trisomy 21 and Trisomy 18 risk.

[![Python](https://img.shields.io/badge/Python-3.10+-3776AB?style=flat-square&logo=python&logoColor=white)]()
[![Scikit-learn](https://img.shields.io/badge/ML-Gradient_Boosting_Regressor-F7931E?style=flat-square&logo=scikit-learn&logoColor=white)]()
[![Domain](https://img.shields.io/badge/Domain-Bioinformatics_%2F_NIPT-0d6e6e?style=flat-square)]()
[![Portfolio](https://img.shields.io/badge/Portfolio-tawba12.github.io-0f4c81?style=flat-square)](https://tawba12.github.io)

---

## 📊 Visual Results / Résultats Visuels

### Per-Chromosome Trisomy Risk Prediction (Sample Trisomy 21 Patient — 95.1% Risk on Chr 21)
![Trisomy Probability Chart](assets/nipt_probability.png)

### Residual Z-Score Anomaly Detection across Chromosomes 1–22 (Chr 21: Z = +4.08)
![Z-Score Anomaly Chart](assets/nipt_zscore.png)

---

## 🔬 Scientific Methodology

1. **Control Baseline Modeling (`train_anomaly_model.py`)**:
   - Trained a **Gradient Boosting Regressor (GBR)** on **2,195 control genomic windows** ($R^2 = 0.7941$, $\text{MSE} = 13.66$).
   - Captures expected chromosomal WPS signal behavior in euploid (healthy) pregnancies.
2. **Residual Z-Score Anomaly Detection**:
   - Evaluates patient samples against the learned baseline and computes per-chromosome residual Z-scores across chromosomes 1–22.
   - Threshold $|Z| > 2.0$ flags chromosomal dosage anomalies — clearly isolating **Chromosome 21 ($Z = +4.08$)** in positive Trisomy 21 test cases.
3. **Interactive Risk Assessment GUI (`trisomy_gui.py`)**:
   - Load patient CSV files (`sample_data/`), run instant inference with the pre-trained model (`trisomy_detection_model.joblib`), and export risk probability & anomaly charts.

---

## 📁 Project Structure

```text
nipt-trisomy-detection/
├── train_anomaly_model.py         # GBR baseline training & Z-score anomaly detection
├── analyze_trisomy.py             # Statistical WPS comparison & visualization script
├── trisomy_gui.py                 # Interactive desktop GUI for patient screening
├── trisomy_detection_model.joblib # Pre-trained Gradient Boosting Regressor model
├── sample_data/                   # Sample patient CSVs (Normal, Trisomy 18, Trisomy 21)
├── assets/                        # Result plots (Probability, Z-score, Violin & Boxplots)
└── requirements.txt               # Python dependencies
```

---

## 🚀 Quick Start

```bash
pip install -r requirements.txt

# Launch the interactive GUI and load a file from sample_data/
python trisomy_gui.py
```

---

## 👤 Author
**Tawba Gaidi** — Biomedical Engineering Student @ INTeK  
🌐 Portfolio: [tawba12.github.io](https://tawba12.github.io) • 💼 LinkedIn: [tawba-gaidi](https://www.linkedin.com/in/tawba-gaidi)
