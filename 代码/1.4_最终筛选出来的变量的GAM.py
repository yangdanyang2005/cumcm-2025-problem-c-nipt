# -*- coding: utf-8 -*-

import warnings
warnings.filterwarnings("ignore")

import pandas as pd
import numpy as np

# plotting
import matplotlib.pyplot as plt
import seaborn as sns

# statsmodels for spline OLS and tests
import statsmodels.api as sm
import patsy

# pygam for GAM
from pygam import LinearGAM, s, f, te

# sklearn for RF and permutation importance
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.inspection import permutation_importance, PartialDependenceDisplay

import io
from contextlib import redirect_stdout

import joblib

# ---------------------------
# 获取OLS模型表达式
# ---------------------------
def get_ols_expression(model):
    """从一个训练好的statsmodels OLS模型中提取其数学表达式。"""
    intercept = model.params.get('Intercept', 0)
    expression = f"{model.model.endog_names} = {intercept:.4f}"
    
    # 遍历除了截距项以外的所有系数
    for var, coef in model.params.drop('Intercept', errors='ignore').items():
        # 清理变量名，使其更美观
        var_display = var.replace("'", "").replace(" ", "")
        if coef >= 0:
            expression += f" + {coef:.4f} * {var_display}"
        else:
            expression += f" - {abs(coef):.4f} * {var_display}"
            
    return expression

# ---------------------------
# 1. 读入数据与简单清洗
# ---------------------------
fn = "data/1_man.xlsx"
df = pd.read_excel(fn)

# 如果列名不是下面这些, 在这里做重命名。例如：
df = df.rename(columns={"年龄":"age", "检测天数":"detection_days", "孕妇BMI":"BMI",
                        "怀孕次数":"preg_times", "生产次数":"birth_times",
                        "胎儿是否健康":"fetal_health", "Y染色体浓度":"Y_conc",
                        "GC含量": "GC_content"})

# 检查列
print("columns:", df.columns.tolist())
# 取所需列
cols_needed = ["age","detection_days","BMI","Y_conc"]
missing = [c for c in cols_needed if c not in df.columns]
if missing:
    raise ValueError(f"Data missing expected columns: {missing}. 请先重命名或检查列名。")

# 转换类型
df = df[cols_needed].copy()
df["age"] = pd.to_numeric(df["age"], errors="coerce")
df["detection_days"] = pd.to_numeric(df["detection_days"], errors="coerce")
df["BMI"] = pd.to_numeric(df["BMI"], errors="coerce")
df["Y_conc"] = pd.to_numeric(df["Y_conc"], errors="coerce")

# 丢弃关键缺失行
df = df.dropna(subset=["Y_conc","detection_days","BMI","age"])

print("n after dropna:", len(df))
print(df.describe())

# 快速可视化（散点图矩阵，观察非线性趋势）
sns.pairplot(df[["Y_conc","age","detection_days","BMI"]], diag_kind="kde", plot_kws={"alpha":0.5, "s":20})
plt.suptitle("Y_conc 与连续变量的散点矩阵", y=1.02)
plt.show()

# ---------------------------
# 2. 主模型：GAM（LinearGAM）
#    - 对所有连续变量使用平滑项 s(...)
# ---------------------------
X = df[["age","detection_days","BMI"]].copy()
y = df["Y_conc"].values

# 创建GAM模型：对三个连续变量使用平滑项
# s(0) -> age, s(1) -> detection_days, s(2) -> BMI
gam = LinearGAM(
    s(0, n_splines=20) +        # age
    s(1, n_splines=25) +        # detection_days
    s(2, n_splines=20)          # BMI
).gridsearch(X.values, y, progress=False)

# 输出GAM概要
print(gam.summary())

# 可视化各个平滑项
fig, axs = plt.subplots(1, 3, figsize=(15,5))
axs = axs.ravel()
feature_names = ["age","detection_days","BMI"]
for i, ax in enumerate(axs):
    try:
        XX = gam.generate_X_grid(term=i)
        pdep, confi = gam.partial_dependence(term=i, X=XX, width=0.95)
        ax.plot(XX[:, i], pdep)
        ax.fill_between(XX[:, i], confi[0], confi[1], alpha=0.3)
        ax.set_title(f"GAM term for {feature_names[i]}")
    except Exception:
        ax.text(0.1,0.5,"not plottable", fontsize=12)
plt.tight_layout()
plt.show()

# GAM 的 deviance explained (类似 R^2)
print("GAM pseudo R2:", gam.statistics_['pseudo_r2'])

# 通过置换检验（Permutation test）来估计整体或单项显著性
def perm_test_gam(gam_model, X, y, n_perms=500, random_state=0):
    rng = np.random.RandomState(random_state)
    
    base = gam_model.statistics_['pseudo_r2']['explained_deviance']
    
    perms = []
    for i in range(n_perms):
        y_perm = rng.permutation(y)
        gm = LinearGAM(gam_model.terms).fit(X, y_perm)  # 用相同terms快速fit
        
        perms.append(gm.statistics_['pseudo_r2']['explained_deviance'])
        
    perms = np.array(perms)
    pval = (np.sum(perms >= base) + 1) / (n_perms + 1)
    return base, pval, perms

base_dev, pval_dev, perms = perm_test_gam(gam, X.values, y, n_perms=200, random_state=42)
print(f"GAM deviance explained = {base_dev:.4f}, permutation p-value = {pval_dev:.4f}")

# ---------------------------
# 3. 用样条基 + OLS 做“可解释的显著性检验”
# ---------------------------

# 构造样条基公式
spline_formula = (
    "Y_conc ~ bs(age, df=6, degree=3) + bs(detection_days, df=8, degree=3) + bs(BMI, df=6, degree=3)"
)
y_design, X_design = patsy.dmatrices(spline_formula, data=df, return_type="dataframe")
model_ols = sm.OLS(y_design, X_design).fit()
print(model_ols.summary())

# ---- 获取并打印模型表达式 ----
ols_expression = get_ols_expression(model_ols)
print("\n--- OLS Spline Model Expression (GAM Approximation) ---")
print(ols_expression)
print("-" * 50)

# 联合显著性检验示例
det_cols = [c for c in X_design.columns if "detection_days" in c]
R = np.zeros((len(det_cols), X_design.shape[1]))
for i, col in enumerate(det_cols):
    idx = list(X_design.columns).index(col)
    R[i, idx] = 1.0
f_test = model_ols.f_test(R)
print("\nJoint F-test for detection_days splines:")
print(f_test)

bmi_cols = [c for c in X_design.columns if "BMI" in c]
R2 = np.zeros((len(bmi_cols), X_design.shape[1]))
for i, col in enumerate(bmi_cols):
    idx = list(X_design.columns).index(col)
    R2[i, idx] = 1.0
print("Joint F-test for BMI splines:")
print(model_ols.f_test(R2))

# ---------------------------
# 4. 随机森林作为非参数参考
# ---------------------------
X_rf = df[["age","detection_days","BMI"]].astype(float)
X_train, X_test, y_train, y_test = train_test_split(X_rf, y, test_size=0.2, random_state=42)
rf = RandomForestRegressor(n_estimators=500, random_state=42)
rf.fit(X_train, y_train)
print("RF R2 on test:", rf.score(X_test, y_test))

# 置换重要性
perm_imp = permutation_importance(rf, X_test, y_test, n_repeats=50, random_state=42)
imp_df = pd.DataFrame({"feature": X_rf.columns, "importance_mean": perm_imp.importances_mean,
                       "importance_std": perm_imp.importances_std}).sort_values("importance_mean", ascending=False)
print(imp_df)

# 部分依赖图（PDP）示例
features_for_pdp = ["detection_days", "BMI"]
fig, ax = plt.subplots(1,2, figsize=(12,4))
PartialDependenceDisplay.from_estimator(rf, X_test, features_for_pdp, ax=ax)
plt.suptitle("Random Forest Partial Dependence (detection_days, BMI)")
plt.show()

# ---------------------------
# 5. 输出建议与保存结果
# ---------------------------
imp_df.to_csv("1_res/1.4_rf_permutation_importance.csv", index=False)

with open("1_res/1.4_model_summary.txt", "w", encoding="utf-8") as f:
    f.write("GAM summary:\n")
    buffer = io.StringIO()
    with redirect_stdout(buffer):
        gam.summary()
    gam_summary_str = buffer.getvalue()
    f.write(gam_summary_str)

    f.write("\n\nOLS with splines summary:\n")
    f.write(model_ols.summary().as_text())
    
    # ---- 将模型表达式写入文件 ----
    f.write("\n\n\n--- OLS Spline Model Expression (GAM Approximation) ---\n")
    f.write("Note: This expression is a linear approximation of the GAM model.\n")
    f.write("The terms like 'bs(age, df=6, degree=3)[0]' represent the basis spline functions.\n\n")
    f.write(ols_expression)


print("\n结果与中间文件已保存：1_res/1.4_rf_permutation_importance.csv, 1_res/1.4_model_summary.txt")

model_dump = {
    "terms": gam.terms,
    "feature_names": X.columns.tolist()
}
joblib.dump(model_dump, "1_res/1.4_gam_terms.pkl")
print("GAM 结构已保存至 1_res/1.4_gam_terms.pkl")