# -*- coding: utf-8 -*-
"""
1.4 交叉验证 —— 复用 1.3 已确定的 GAM 结构
"""
import joblib, pandas as pd, numpy as np
from pygam import LinearGAM
from sklearn.model_selection import KFold
from sklearn.metrics import r2_score, mean_squared_error

# ---------- 0. 载入 1.3 保存的 GAM 结构 ----------
model_info = joblib.load("1_res/1.4_gam_terms.pkl")
terms         = model_info["terms"]
feature_names = model_info["feature_names"]
print("将使用特征:", feature_names)

# ---------- 1. 读数 & 清洗 ----------
fn = "data/1_man.xlsx"
df = pd.read_excel(fn)

rename_map = {"年龄":"age","检测天数":"detection_days",
              "孕妇BMI":"BMI","Y染色体浓度":"Y_conc",
              "怀孕次数":"preg_times","生产次数":"birth_times",
              "GC含量":"GC_content","胎儿是否健康":"fetal_health"}
df = df.rename(columns=rename_map)

# 只保留交叉验证需要的列
df = df[feature_names + ["Y_conc"]].dropna()

X = df[feature_names].values
y = df["Y_conc"].values

# ---------- 2. K 折交叉验证 ----------
kf = KFold(n_splits=5, shuffle=True, random_state=42)
r2_list, mse_list = [], []

# NOTE: 每折里要用同一 terms 重新 new 一个 LinearGAM
for tr_idx, te_idx in kf.split(X):
    X_tr, X_te = X[tr_idx], X[te_idx]
    y_tr, y_te = y[tr_idx], y[te_idx]

    gam_cv = LinearGAM(terms).fit(X_tr, y_tr)
    y_pred = gam_cv.predict(X_te)

    r2_list.append(r2_score(y_te, y_pred))
    mse_list.append(mean_squared_error(y_te, y_pred))

print("===== GAM（沿用 1.4 结构）交叉验证结果 =====")
print(f"平均 R2 : {np.mean(r2_list):.4f} ± {np.std(r2_list):.4f}")
print(f"平均 MSE: {np.mean(mse_list):.4f} ± {np.std(mse_list):.4f}")

# ---------- 3. 保存 ---------
with open("1_res/1.4_GAM_CV_results.txt","w",encoding="utf-8") as f:
    f.write("===== GAM（沿用 1.4 结构）交叉验证结果 =====\n")
    f.write(f"平均 R2 : {np.mean(r2_list):.4f} ± {np.std(r2_list):.4f}\n")
    f.write(f"平均 MSE: {np.mean(mse_list):.4f} ± {np.std(mse_list):.4f}\n")
print("交叉验证结果已写入 1_res/1.5_GAM_CV_results.txt")
