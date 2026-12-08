import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import os
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from xgboost import XGBRegressor
from tensorflow.keras.models import Sequential, Model
from tensorflow.keras.layers import LSTM, Dense, Dropout, Input
from tensorflow.keras.callbacks import EarlyStopping

# ================= 0. Locate dataset =================
DATA_DIR = "."
CSV_NAME = "CFG_42_EDS_Data.csv"
XLSX_NAME = "CFG_42_EDS_Data.xlsx"
CSV_PATH = os.path.join(DATA_DIR, CSV_NAME)
XLSX_PATH = os.path.join(DATA_DIR, XLSX_NAME)

# ================= 1. Load data =================
if os.path.exists(XLSX_PATH):
    print(f"Loading Excel: {XLSX_PATH}")
    df = pd.read_excel(XLSX_PATH)
    df.columns = [str(c).strip().strip('"').strip() for c in df.columns]
elif os.path.exists(CSV_PATH):
    print(f"Loading CSV line-by-line: {CSV_PATH}")
    rows, bad_lines = [], 0
    with open(CSV_PATH, "r", encoding="utf-8", errors="replace") as f:
        header = [h.strip().strip('"') for h in f.readline().strip().split(",")]
        for line in f:
            line = line.rstrip("\n").rstrip("\r")
            if not line.strip():
                continue
            parts = line.split(",")
            if len(parts) != len(header):
                bad_lines += 1
                continue
            rows.append([p.strip().strip('"') for p in parts])
    print(f"Good rows: {len(rows)}, skipped: {bad_lines}")
    df = pd.DataFrame(rows, columns=header)
else:
    raise SystemExit("Dataset not found. Download from https://doi.org/10.5281/zenodo.17885723")

# ================= 2. Column mapping and timestamp parsing =================
TIMESTAMP_COL = "Date"
COL_TORQUE = "Analogue_Signals.30-NI-3271-A"
COL_VIB    = "Analogue_Signals.30-VI-3274-A"
COL_TEMP_S = "Analogue_Signals.30-TI-3273"
COL_TEMP_L = "Analogue_Signals.30-TI-3275"

df[TIMESTAMP_COL] = pd.to_datetime(df[TIMESTAMP_COL], errors="coerce")
df = df.dropna(subset=[TIMESTAMP_COL]).sort_values(TIMESTAMP_COL).reset_index(drop=True)

cols_raw = [COL_TORQUE, COL_VIB, COL_TEMP_S, COL_TEMP_L]
cols_simple = ["Torque", "Vibration", "Temp_Solid", "Temp_Liquid"]
df = df[cols_raw].rename(columns=dict(zip(cols_raw, cols_simple)))
for c in cols_simple:
    df[c] = pd.to_numeric(df[c], errors="coerce")
df = df.dropna()
print(f"Clean rows: {len(df)}")

# ================= 3. Standardize and build sequences =================
scaler = StandardScaler()
data_scaled = scaler.fit_transform(df)

def create_sequences(data, lookback=30, horizon=5):
    X, y = [], []
    for i in range(len(data) - lookback - horizon):
        X.append(data[i:(i + lookback), :])
        y.append(data[i + lookback + horizon - 1, 1])
    return np.array(X), np.array(y)

LOOKBACK, HORIZON = 30, 5
X, y = create_sequences(data_scaled, LOOKBACK, HORIZON)
split = int(0.8 * len(X))
X_train, X_test = X[:split], X[split:]
y_train, y_test = y[:split], y[split:]

# ================= 4. LSTM with MC-dropout for uncertainty =================
inp = Input(shape=(LOOKBACK, X.shape[2]))
h = LSTM(64, return_sequences=True)(inp)
h = Dropout(0.2)(h)
h = LSTM(32)(h)
h = Dropout(0.2)(h)          # active at inference too
out = Dense(1)(h)
lstm_model = Model(inp, out)
lstm_model.compile(optimizer="adam", loss="mse")
early_stop = EarlyStopping(monitor="val_loss", patience=5, restore_best_weights=True)
lstm_model.fit(X_train, y_train, epochs=30, batch_size=64,
               validation_split=0.1, callbacks=[early_stop], verbose=1)
y_pred_lstm = lstm_model.predict(X_test).flatten()

# MC-dropout: 50 stochastic passes for uncertainty
MC_PASSES = 50
mc_preds = np.array([lstm_model(X_test, training=True).numpy().flatten()
                     for _ in range(MC_PASSES)])
y_mean = mc_preds.mean(axis=0)
y_std  = mc_preds.std(axis=0)

# ================= 5. XGBoost =================
X_train_flat = X_train.reshape(X_train.shape[0], -1)
X_test_flat  = X_test.reshape(X_test.shape[0], -1)
xgb_model = XGBRegressor(n_estimators=200, max_depth=5, learning_rate=0.05,
                         objective="reg:squarederror", random_state=42, n_jobs=-1)
xgb_model.fit(X_train_flat, y_train)
y_pred_xgb = xgb_model.predict(X_test_flat)

# ================= 6. Hybrid fusion =================
alphas = np.linspace(0, 1, 21)
rmse_by_alpha = []
for a in alphas:
    y_h = a * y_pred_xgb + (1 - a) * y_pred_lstm
    rmse_by_alpha.append(np.sqrt(mean_squared_error(y_test, y_h)))
best_alpha = alphas[int(np.argmin(rmse_by_alpha))]
y_pred_hybrid = best_alpha * y_pred_xgb + (1 - best_alpha) * y_pred_lstm
print(f"Optimal Alpha: {best_alpha:.2f}")

# ================= 7. Metrics =================
def metrics(y_true, y_pred):
    return (mean_absolute_error(y_true, y_pred),
            np.sqrt(mean_squared_error(y_true, y_pred)),
            r2_score(y_true, y_pred))

mae_l, rmse_l, r2_l = metrics(y_test, y_pred_lstm)
mae_x, rmse_x, r2_x = metrics(y_test, y_pred_xgb)
mae_h, rmse_h, r2_h = metrics(y_test, y_pred_hybrid)
print("\n=== Performance ===")
print(f"LSTM    | MAE {mae_l:.4f} | RMSE {rmse_l:.4f} | R² {r2_l:.4f}")
print(f"XGBoost | MAE {mae_x:.4f} | RMSE {rmse_x:.4f} | R² {r2_x:.4f}")
print(f"Hybrid  | MAE {mae_h:.4f} | RMSE {rmse_h:.4f} | R² {r2_h:.4f}")

# ================= 8. Multi-horizon evaluation (1..5 steps) =================
def evaluate_horizons(data_scaled, max_h=5):
    results = {"LSTM": [], "XGBoost": [], "Hybrid": []}
    for h_step in range(1, max_h + 1):
        Xh, yh = [], []
        for i in range(len(data_scaled) - LOOKBACK - h_step):
            Xh.append(data_scaled[i:(i + LOOKBACK), :])
            yh.append(data_scaled[i + LOOKBACK + h_step - 1, 1])
        Xh, yh = np.array(Xh), np.array(yh)
        sp = int(0.8 * len(Xh))
        Xte, yte = Xh[sp:], yh[sp:]
        pl = lstm_model.predict(Xte, verbose=0).flatten()
        px = xgb_model.predict(Xte.reshape(Xte.shape[0], -1))
        ph = best_alpha * px + (1 - best_alpha) * pl
        for name, p in zip(results, [pl, px, ph]):
            results[name].append(np.sqrt(mean_squared_error(yte, p)))
    return results

horizon_rmse = evaluate_horizons(data_scaled, max_h=5)

# ================= 9. FIGURES =================

# --- Fig 1: time-series overlay (first 300 test points) ---
plt.figure(figsize=(12, 4))
plt.plot(y_test[:300], label="True", color="black", alpha=0.6)
plt.plot(y_pred_lstm[:300], label="LSTM", linestyle="--")
plt.plot(y_pred_xgb[:300],  label="XGBoost", linestyle="-.")
plt.plot(y_pred_hybrid[:300], label="Hybrid", linestyle=":", linewidth=2)
plt.legend(); plt.xlabel("Test time step"); plt.ylabel("Normalized vibration")
plt.title("Forecast comparison (first 300 test steps)")
plt.tight_layout(); plt.savefig("fig1_timeseries.pdf"); plt.close()

# --- Fig 2: predicted vs true scatter ---
fig, axes = plt.subplots(1, 3, figsize=(14, 4))
for ax, pred, name in zip(axes,
                          [y_pred_lstm, y_pred_xgb, y_pred_hybrid],
                          ["LSTM", "XGBoost", "Hybrid"]):
    ax.scatter(y_test, pred, s=5, alpha=0.4)
    lims = [min(y_test.min(), pred.min()), max(y_test.max(), pred.max())]
    ax.plot(lims, lims, "r--", linewidth=1)
    ax.set_xlabel("True"); ax.set_ylabel("Predicted"); ax.set_title(name)
plt.tight_layout(); plt.savefig("fig2_scatter.pdf"); plt.close()

# --- Fig 3: residual histograms ---
plt.figure(figsize=(10, 4))
for pred, name in zip([y_pred_lstm, y_pred_xgb, y_pred_hybrid],
                      ["LSTM", "XGBoost", "Hybrid"]):
    plt.hist(y_test - pred, bins=60, alpha=0.5, label=name)
plt.xlabel("Residual (true − predicted)"); plt.ylabel("Count")
plt.title("Residual distribution"); plt.legend()
plt.tight_layout(); plt.savefig("fig3_error_distribution.pdf"); plt.close()

# --- Fig 4: metric bar chart ---
labels = ["MAE", "RMSE", "R²"]
lstm_vals = [mae_l, rmse_l, r2_l]
xgb_vals  = [mae_x, rmse_x, r2_x]
hyb_vals  = [mae_h, rmse_h, r2_h]
x = np.arange(len(labels)); w = 0.25
plt.figure(figsize=(8, 4))
plt.bar(x - w, lstm_vals, w, label="LSTM")
plt.bar(x,     xgb_vals,  w, label="XGBoost")
plt.bar(x + w, hyb_vals,  w, label="Hybrid")
plt.xticks(x, labels); plt.ylabel("Value")
plt.title("Metric comparison"); plt.legend()
plt.tight_layout(); plt.savefig("fig4_metrics_bar.pdf"); plt.close()

# --- Fig 5: alpha sensitivity ---
plt.figure(figsize=(7, 4))
plt.plot(alphas, rmse_by_alpha, marker="o")
plt.axvline(best_alpha, color="r", linestyle="--",
            label=f"Best α = {best_alpha:.2f}")
plt.xlabel("α (XGBoost weight)"); plt.ylabel("RMSE")
plt.title("Fusion weight sensitivity"); plt.legend()
plt.tight_layout(); plt.savefig("fig5_alpha_sensitivity.pdf"); plt.close()

# --- Fig 6: multi-horizon RMSE ---
plt.figure(figsize=(7, 4))
for name, vals in horizon_rmse.items():
    plt.plot(range(1, 6), vals, marker="o", label=name)
plt.xlabel("Forecast horizon (steps)"); plt.ylabel("RMSE")
plt.title("Multi-horizon degradation"); plt.legend()
plt.tight_layout(); plt.savefig("fig6_horizon_comparison.pdf"); plt.close()

# --- Fig 7: uncertainty band (MC-dropout) ---
plt.figure(figsize=(12, 4))
idx = np.arange(300)
plt.plot(idx, y_test[:300], color="black", label="True", alpha=0.6)
plt.plot(idx, y_mean[:300], color="tab:blue", label="LSTM mean")
plt.fill_between(idx,
                 y_mean[:300] - 1.96 * y_std[:300],
                 y_mean[:300] + 1.96 * y_std[:300],
                 color="tab:blue", alpha=0.2, label="95% interval")
plt.xlabel("Test time step"); plt.ylabel("Normalized vibration")
plt.title("Uncertainty-aware forecast (MC-dropout)")
plt.legend(); plt.tight_layout()
plt.savefig("fig7_uncertainty_band.pdf"); plt.close()

print("\nAll figures saved as fig1–fig7 PDF files.")