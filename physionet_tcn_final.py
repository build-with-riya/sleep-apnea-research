import os
import numpy as np
import wfdb
import wfdb.processing
import tensorflow as tf
from tensorflow.keras import layers, models, callbacks
from scipy.interpolate import interp1d
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix, roc_curve, auc, accuracy_score, f1_score
from sklearn.utils import class_weight
import matplotlib.pyplot as plt
import seaborn as sns
import shap
import pandas as pd

# ==========================================
# 1. CONFIGURATION & DIRECTORIES
# ==========================================
DATA_PATH = 'apnea_ecg_full/' 
RECORDS = ['a01', 'a02', 'a03', 'a04', 'b01', 'c01', 'c02', 'c03']

FS_RESAMPLE = 4  
WINDOW_SECONDS = 60  
EPOCH_LEN = FS_RESAMPLE * WINDOW_SECONDS
OUTPUT_DIR = 'results_gca_tcn'

if not os.path.exists(OUTPUT_DIR):
    os.makedirs(OUTPUT_DIR)

# ==========================================
# 2. DATA PREPROCESSING (Preserved)
# ==========================================
def get_merged_data(record_base):
    print(f"Loading Record: {record_base}...")
    try:
        p_ecg = os.path.join(DATA_PATH, record_base)
        p_resp = os.path.join(DATA_PATH, record_base + 'r')
        
        sig_ecg, f_e = wfdb.rdsamp(p_ecg)
        sig_resp, f_r = wfdb.rdsamp(p_resp)
        raw_ecg, fs_ecg = sig_ecg[:, 0], f_e['fs']
        
        spo2_idx = next((i for i, n in enumerate(f_r['sig_name']) if 'spo2' in n.lower() or 'sao2' in n.lower()), None)
        if spo2_idx is None:
            raise ValueError(f"SpO2/SaO2 channel not found in {record_base}r.")
            
        raw_spo2, fs_resp = sig_resp[:, spo2_idx], f_r['fs']
        ann = wfdb.rdann(p_ecg, 'apn')

        duration = min(len(raw_ecg)/fs_ecg, len(raw_spo2)/fs_resp)
        num_min = min(len(ann.symbol), int(duration // 60))
        
        t_common = np.linspace(0, num_min * WINDOW_SECONDS, num_min * EPOCH_LEN, endpoint=False)

        try:
            qrs_ann = wfdb.rdann(p_ecg, 'qrs')
            qrs = qrs_ann.sample
        except Exception:
            qrs = wfdb.processing.xqrs_detect(sig=raw_ecg, fs=fs_ecg, verbose=False)

        qrs = np.unique(qrs)
        rr = np.diff(qrs) / fs_ecg
        rr_t = qrs[1:] / fs_ecg
        
        valid_mask = (rr > 0.2) & (rr < 3.0)
        rr, rr_t = rr[valid_mask], rr_t[valid_mask]

        f_hrv = interp1d(rr_t, rr, kind='cubic', fill_value="extrapolate")
        hrv_norm = (f_hrv(t_common) - np.mean(f_hrv(t_common))) / (np.std(f_hrv(t_common)) + 1e-6)

        f_s = interp1d(np.arange(len(raw_spo2))/fs_resp, raw_spo2, kind='linear', fill_value="extrapolate")
        spo2_norm = (np.clip(f_s(t_common), 50, 100) - 90) / 10.0

        y = np.array([1 if c == 'A' else 0 for c in ann.symbol[:num_min]])
        
        Xs = spo2_norm.reshape(num_min, EPOCH_LEN, 1)
        Xh = hrv_norm.reshape(num_min, EPOCH_LEN, 1)
        return Xs, Xh, y
        
    except Exception as e:
        print(f"Error loading {record_base}: {e}")
        return None, None, None

all_s, all_h, all_y = [], [], []
for r in RECORDS:
    s, h, y = get_merged_data(r)
    if s is not None: 
        all_s.append(s); all_h.append(h); all_y.append(y)

Xs = np.concatenate(all_s)
Xh = np.concatenate(all_h)
Y = np.concatenate(all_y)

Xs_tr, Xs_te, Xh_tr, Xh_te, y_tr, y_te = train_test_split(Xs, Xh, Y, test_size=0.2, stratify=Y, random_state=42)
weights = class_weight.compute_class_weight('balanced', classes=np.unique(y_tr), y=y_tr)
class_weights_dict = {int(i): weights[i] for i in range(len(weights))}

# ==========================================
# 3. BASELINE ARCHITECTURES (Preserved)
# ==========================================
def build_baseline_stream_block(name):
    inputs = layers.Input(shape=(EPOCH_LEN, 1), name=f'{name}_input')
    x = layers.Conv1D(64, 7, activation='relu', padding='same')(inputs)
    x = layers.BatchNormalization()(x)
    x = layers.MaxPooling1D(2)(x)
    x = layers.Conv1D(128, 5, activation='relu', padding='same', name=f'{name}_last_conv')(x)
    x = layers.BatchNormalization()(x)
    x = layers.MaxPooling1D(2)(x)
    x = layers.Bidirectional(layers.LSTM(64, return_sequences=False))(x)
    x = layers.Dropout(0.3)(x)
    return inputs, x

def get_spo2_only_model():
    in_s, feat_s = build_baseline_stream_block('spo2_only')
    out_s = layers.Dense(1, activation='sigmoid')(feat_s)
    return models.Model(in_s, out_s)

def get_hrv_only_model():
    in_h, feat_h = build_baseline_stream_block('hrv_only')
    out_h = layers.Dense(1, activation='sigmoid')(feat_h)
    return models.Model(in_h, out_h)

def get_dual_stream_baseline_model():
    in_ds_s, f_ds_s = build_baseline_stream_block('spo2_base')
    in_ds_h, f_ds_h = build_baseline_stream_block('hrv_base')
    fused = layers.concatenate([f_ds_s, f_ds_h])
    x = layers.Dense(64, activation='relu')(fused)
    x = layers.Dropout(0.4)(x)
    out_ds = layers.Dense(1, activation='sigmoid', name='output')(x)
    return models.Model(inputs=[in_ds_s, in_ds_h], outputs=out_ds)

# ==========================================
# 4. NOVEL ARCHITECTURE: GATED CROSS-ATTENTION TCN
# ==========================================
def build_tcn_block(name):
    """Temporal Convolutional Network backbone with dilated causal convolutions."""
    inputs = layers.Input(shape=(EPOCH_LEN, 1), name=f'{name}_input')
    
    # Layer 1: Dilation rate 1
    x1 = layers.Conv1D(64, 5, padding='same', dilation_rate=1, activation='relu')(inputs)
    x1 = layers.BatchNormalization()(x1)
    
    # Layer 2: Dilation rate 2 (Expanding receptive field)
    x2 = layers.Conv1D(64, 5, padding='same', dilation_rate=2, activation='relu')(x1)
    x2 = layers.BatchNormalization()(x2)
    
    # Layer 3: Dilation rate 4
    x3 = layers.Conv1D(64, 5, padding='same', dilation_rate=4, activation='relu', name=f'{name}_last_conv')(x2)
    x3 = layers.BatchNormalization()(x3)
    
    # Residual Connection
    res = layers.Conv1D(64, 1, padding='same')(inputs)
    out = layers.Add()([res, x3])
    out = layers.Activation('relu')(out)
    return inputs, out

def get_gated_cross_attention_tcn_model():
    # 1. TCN Feature Extraction
    in_s, feat_s = build_tcn_block('spo2_gca')
    in_h, feat_h = build_tcn_block('hrv_gca')
    
    # 2. Bidirectional Cross-Attention
    attn_s2h = layers.MultiHeadAttention(num_heads=4, key_dim=64)(query=feat_s, value=feat_h, key=feat_h)
    attn_h2s = layers.MultiHeadAttention(num_heads=4, key_dim=64)(query=feat_h, value=feat_s, key=feat_s)
    
    out_s = layers.LayerNormalization()(feat_s + attn_s2h)
    out_h = layers.LayerNormalization()(feat_h + attn_h2s)
    
    # 3. Novel Gated Fusion Mechanism (GMF)
    # Concatenate to learn the gate
    concat_for_gate = layers.concatenate([out_s, out_h])
    # Gate outputs a value between 0 and 1 for each timestep and feature
    gate = layers.Dense(64, activation='sigmoid', name='modality_gate')(concat_for_gate)
    
    # Inverse gate for the other modality (1 - gate)
    inverse_gate = layers.Lambda(lambda x: 1.0 - x)(gate)
    
    # Dynamically weigh the features
    gated_s = layers.Multiply()([out_s, gate])
    gated_h = layers.Multiply()([out_h, inverse_gate])
    
    # Combine gated features
    fused_temporal = layers.Add()([gated_s, gated_h])
    
    # 4. Temporal Pooling & Final Classification
    pool_fused = layers.GlobalAveragePooling1D()(fused_temporal)
    
    x = layers.Dense(128, activation='relu')(pool_fused)
    x = layers.Dropout(0.4)(x)
    x = layers.Dense(64, activation='relu')(x)
    out = layers.Dense(1, activation='sigmoid', name='output')(x)
    
    return models.Model(inputs=[in_s, in_h], outputs=out)

# ==========================================
# 5. ABLATION STUDY & FINAL TRAINING
# ==========================================
ablation_results = []
confusion_matrices = {}

models_to_run = [
    ("SpO2-Only (CNN-LSTM)", get_spo2_only_model, Xs_tr, Xs_te, 'spo2_only_last_conv', 'spo2_only_last_conv'),
    ("HRV-Only (CNN-LSTM)", get_hrv_only_model, Xh_tr, Xh_te, 'hrv_only_last_conv', 'hrv_only_last_conv'),
    ("Dual Late-Fusion (CNN-LSTM)", get_dual_stream_baseline_model, [Xs_tr, Xh_tr], [Xs_te, Xh_te], 'spo2_base_last_conv', 'hrv_base_last_conv'),
    ("Gated Cross-Attention TCN (Proposed)", get_gated_cross_attention_tcn_model, [Xs_tr, Xh_tr], [Xs_te, Xh_te], 'spo2_gca_last_conv', 'hrv_gca_last_conv')
]

# Trackers for the specific models we want to analyze comparatively
target_models_for_analysis = ["Dual Late-Fusion (CNN-LSTM)", "Gated Cross-Attention TCN (Proposed)"]
saved_models = {}
saved_histories = {}
saved_conv_s = {}
saved_conv_h = {}

best_f1 = 0
best_model_name = ""
best_model_ref = None # Used to keep your original print statement alive

for name, model_func, train_data, test_data, conv_s, conv_h in models_to_run:
    print(f"\n--- Training {name} ---")
    m = model_func()
    m.compile(optimizer=tf.keras.optimizers.Adam(learning_rate=0.0005), 
              loss='binary_crossentropy', metrics=['accuracy'])
    
    stop_cb = callbacks.EarlyStopping(monitor='val_loss', patience=6, restore_best_weights=True)
    reduce_lr = callbacks.ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=3, min_lr=1e-6)
    
    hist = m.fit(train_data, y_tr, 
                 validation_split=0.1, 
                 epochs=40, 
                 batch_size=32, 
                 class_weight=class_weights_dict,
                 callbacks=[stop_cb, reduce_lr], 
                 verbose=1)
        
    p_prob = m.predict(test_data).ravel()
    p_class = (p_prob > 0.5).astype(int)
    
    acc = accuracy_score(y_te, p_class)
    f1 = f1_score(y_te, p_class)
    fpr, tpr, _ = roc_curve(y_te, p_prob)
    cm = confusion_matrix(y_te, p_class)
    
    ablation_results.append({
        'Model': name, 'Accuracy': acc, 'F1': f1, 
        'FPR': fpr, 'TPR': tpr, 'AUC': auc(fpr, tpr)
    })
    confusion_matrices[name] = cm

    # Save details for the two specific models to compare
    if name in target_models_for_analysis:
        saved_models[name] = m
        saved_histories[name] = hist
        saved_conv_s[name] = conv_s
        saved_conv_h[name] = conv_h
    
    # Original tracking for prints
    if "Proposed" in name or ("Dual" in name and best_model_ref is None):
        if f1 > best_f1:
            best_f1 = f1
            best_model_name = name
            best_model_ref = m

print(f"\nBest Model Selected for XAI: {best_model_name} (F1: {best_f1:.4f})")

df_ablation = pd.DataFrame(ablation_results).drop(columns=['FPR', 'TPR'])
df_ablation.to_csv(f'{OUTPUT_DIR}/ablation_results.csv', index=False)
print("\nAblation Results:\n", df_ablation)

# ==========================================
# 6. RESEARCH VISUALIZATIONS (UPDATED FOR BOTH MODELS)
# ==========================================
print("\nGenerating Research Figures...")

plt.figure(figsize=(14, 10))
for i, m_name in enumerate(target_models_for_analysis):
    hist = saved_histories[m_name]
    
    # Accuracy Plot
    plt.subplot(2, 2, i*2 + 1)
    plt.plot(hist.history['accuracy'], label='Train Acc', color='blue')
    plt.plot(hist.history['val_accuracy'], label='Val Acc', color='orange')
    plt.title(f'{m_name} Accuracy')
    plt.legend(); plt.grid(True)
    
    # Loss Plot
    plt.subplot(2, 2, i*2 + 2)
    plt.plot(hist.history['loss'], label='Train Loss', color='blue')
    plt.plot(hist.history['val_loss'], label='Val Loss', color='orange')
    plt.title(f'{m_name} Loss')
    plt.legend(); plt.grid(True)

plt.tight_layout(); plt.savefig(f'{OUTPUT_DIR}/Fig1_Learning_Curves.png', dpi=300)

fig, axes = plt.subplots(2, 2, figsize=(10, 8))
axes = axes.flatten()
for ax, (m_name, m_cm) in zip(axes, confusion_matrices.items()):
    sns.heatmap(m_cm, annot=True, fmt='d', cmap='Blues', cbar=False,
                xticklabels=['Norm', 'Apnea'], yticklabels=['Norm', 'Apnea'], ax=ax)
    ax.set_title(m_name, fontsize=10)
plt.tight_layout()
plt.savefig(f'{OUTPUT_DIR}/Fig2_All_Confusion_Matrices.png', dpi=300)

plt.figure(figsize=(8, 6))
for res in ablation_results:
    plt.plot(res['FPR'], res['TPR'], label=f"{res['Model']} (AUC={res['AUC']:.2f})")
plt.plot([0, 1], [0, 1], '--', color='gray'); plt.legend(); plt.title('Ablation Study ROC Comparison')
plt.grid(True); plt.savefig(f'{OUTPUT_DIR}/Fig3_Ablation_ROC.png', dpi=300)

# ==========================================
# 7. IMPROVED GRAD-CAM EXPLAINABILITY (UPDATED FOR BOTH MODELS)
# ==========================================
def get_gradcam_heatmap(model, data, last_conv_layer_name):
    grad_model = models.Model(inputs=model.inputs, 
                              outputs=[model.get_layer(last_conv_layer_name).output, model.output])
    with tf.GradientTape() as tape:
        conv_outputs, predictions = grad_model(data)
        loss = predictions[:, 0]
    grads = tape.gradient(loss, conv_outputs)
    pooled_grads = tf.reduce_mean(grads, axis=(0, 1))
    conv_outputs = conv_outputs[0]
    heatmap = conv_outputs @ pooled_grads[..., tf.newaxis]
    heatmap = tf.squeeze(heatmap)
    heatmap = tf.maximum(heatmap, 0)
    heatmap = heatmap / (tf.math.reduce_max(heatmap) + 1e-10)
    
    x_orig = np.linspace(0, 1, len(heatmap))
    x_new = np.linspace(0, 1, EPOCH_LEN)
    return np.interp(x_new, x_orig, heatmap)

# Grab the first true Apnea sample to evaluate exactly the same event across both models
apnea_indices = np.where(y_te == 1)[0]
idx_to_plot = apnea_indices[0] if len(apnea_indices) > 0 else 0

sample_s = Xs_te[idx_to_plot:idx_to_plot+1]
sample_h = Xh_te[idx_to_plot:idx_to_plot+1]

fig, axes = plt.subplots(4, 1, figsize=(14, 16), sharex=True)
time_axis = np.linspace(0, WINDOW_SECONDS, EPOCH_LEN)

for i, m_name in enumerate(target_models_for_analysis):
    model = saved_models[m_name]
    c_s = saved_conv_s[m_name]
    c_h = saved_conv_h[m_name]
    
    hm_s = get_gradcam_heatmap(model, [sample_s, sample_h], c_s)
    hm_h = get_gradcam_heatmap(model, [sample_s, sample_h], c_h)
    
    # SpO2 Subplot
    ax_s = axes[i*2]
    ax_s.plot(time_axis, sample_s[0].ravel(), color='blue', lw=2, label='SpO2 Signal')
    ax_s.fill_between(time_axis, sample_s[0].min(), sample_s[0].max(), 
                     where=(hm_s > 0.15), color='red', alpha=0.3, label='SpO2 Model Focus')
    ax_s.set_title(f"Grad-CAM ({m_name}): SpO2 Channel", fontsize=14)
    ax_s.set_ylabel("Normalized SpO2"); ax_s.legend(loc='upper right'); ax_s.grid(alpha=0.3)
    
    # HRV Subplot
    ax_h = axes[i*2 + 1]
    ax_h.plot(time_axis, sample_h[0].ravel(), color='darkgreen', lw=1.5, label='HRV (RR Interval)')
    ax_h.fill_between(time_axis, sample_h[0].min(), sample_h[0].max(), 
                     where=(hm_h > 0.05), color='orange', alpha=0.4, label='HRV Model Focus')
    ax_h.set_title(f"Grad-CAM ({m_name}): HRV Channel", fontsize=14)
    ax_h.set_ylabel("Normalized HRV"); ax_h.legend(loc='upper right'); ax_h.grid(alpha=0.3)
    if i == 1:
        ax_h.set_xlabel("Time (Seconds)")

plt.tight_layout()
plt.savefig(f'{OUTPUT_DIR}/Fig4_GradCAM_Event_Comparison.png', dpi=300)

# ==========================================
# 8. QUANTITATIVE XAI (UPDATED FOR BOTH MODELS)
# ==========================================
print("\nCalculating SHAP Importance for both models...")
plt.figure(figsize=(10, 6))
bar_width = 0.35
x_pos = np.arange(2) 

for i, m_name in enumerate(target_models_for_analysis):
    model = saved_models[m_name]
    background = [Xs_tr[:30], Xh_tr[:30]]
    explainer = shap.GradientExplainer(model, background)
    shap_v = explainer.shap_values([Xs_te[:50], Xh_te[:50]])
    
    spo2_imp = np.abs(shap_v[0]).mean()
    hrv_imp = np.abs(shap_v[1]).mean()
    
    offset = -bar_width/2 if i == 0 else bar_width/2
    color = 'skyblue' if i == 0 else 'salmon'
    plt.bar(x_pos + offset, [spo2_imp, hrv_imp], width=bar_width, label=m_name)

plt.ylabel('Mean Absolute SHAP Value')
plt.title('Feature Importance Comparison')
plt.xticks(x_pos, ['SpO2 Stream', 'HRV Stream'])
plt.legend()
plt.tight_layout()
plt.savefig(f'{OUTPUT_DIR}/Fig5_XAI_Importance_Comparison.png', dpi=300)

print(f"\nSuccess! All results saved in '{OUTPUT_DIR}/'")

print(f"\nBest Model Classification Report ({best_model_name}):")
y_pred_prob_best = best_model_ref.predict([Xs_te, Xh_te]).ravel()
y_pred_best = (y_pred_prob_best > 0.5).astype(int)
print(classification_report(y_te, y_pred_best, target_names=['Normal', 'Apnea']))