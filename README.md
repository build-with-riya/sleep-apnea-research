## Multi-Modal Sleep Apnea Detection: Gated Cross-Attention TCN

This repository contains a research-grade framework for the automated detection of Sleep Apnea-Hypopnea Syndrome (SAHS) using multi-modal physiological signals. It introduces a novel Gated Cross-Attention Temporal Convolutional Network (GCA-TCN) that dynamically fuses SpO2 (Oxygen Saturation) and HRV (Heart Rate Variability) data.

## 🔬 Research Overview

Sleep apnea is characterized by repeated interruptions in breathing. While SpO2 is a primary indicator, its physiological manifestation is often delayed. This research utilizes HRV as a complementary stream, using Cross-Attention to capture the temporal correlation between cardiac stress and oxygen desaturation.

Key Contributions:

TCN Backbone: Utilizes Dilated Causal Convolutions to provide a larger receptive field than standard CNNs without the vanishing gradient issues of LSTMs.

Gated Fusion Mechanism: A sigmoid-based gating layer that learns to weigh the importance of SpO2 vs. HRV signals per epoch.

Dual-Stream Explainability: Integrates Grad-CAM and SHAP to visualize which signal segments (e.g., desaturation dips or bradycardia events) drive the model's decision.

## 📊 Dataset

The research utilizes the Apnea-ECG Database provided by PhysioNet.

Source: PhysioNet Apnea-ECG Database

Signals Used: Continuous ECG (for HRV extraction) and SpO2.

Labels: Minute-by-minute annotations (Apnea 'A' vs. Normal 'N').

## 🛠️ Installation & Requirements

Bash



# Clone the repository

git clone https://github.com/build-with-riya/sleep-apnea-research Install dependencies

pip install numpy tensorflow wfdb scipy scikit-learn matplotlib seaborn shap pandas

## 🚀 Usage Pipeline

1. Data Preparation

The script automatically handles the extraction of RR-intervals from ECG and synchronization with SpO2:

Python



# The RECORDS list defines which PhysioNet records to process

RECORDS = ['a01', 'a02', 'a03', 'a04', 'b01', 'c01', 'c02', 'c03']

2. Execution

Run the full ablation study and XAI pipeline:

Bash



python main_research_script.py

3. Output Analysis

All results are stored in the results_gca_tcn/ directory:

Learning Curves: Analysis of loss and accuracy convergence.

Ablation Study: Performance comparison between SpO2-only, HRV-only, and Fusion models.

XAI Heatmaps: Grad-CAM visualizations showing the specific time-steps where oxygen saturation drops.


The model utilizes SHAP (SHapley Additive exPlanations) to quantify the global contribution of each sensor and Grad-CAM for local interpretability. This allows clinicians to verify that the model is looking at clinically relevant desaturation events rather than noise.

Disclaimer: This tool is for research purposes only and is not intended for clinical diagnosis.

