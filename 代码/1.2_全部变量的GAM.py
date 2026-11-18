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
try:
    from pygam import LinearGAM, s, f
except ImportError:
    print("错误: pygam 库未安装。请在终端运行 'pip install pygam' 进行安装。")
    # 如果库不存在，退出脚本以避免更多错误
    exit()

# sklearn for RF and permutation importance
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.inspection import permutation_importance, PartialDependenceDisplay

import io
from contextlib import redirect_stdout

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
try:
    fn = "data/1_man.xlsx"
    df = pd.read_excel(fn)
    print(f"成功从 '{fn}' 文件中读取数据。")
except FileNotFoundError:
    print(f"错误: 未找到文件 '{fn}'。")
    # 创建一个示例DataFrame以允许代码的其余部分运行
    print("正在创建一个包含'GC含量'的示例DataFrame以供演示。")
    data = {
        '年龄': np.random.randint(20, 40, 150),
        '检测天数': np.random.uniform(40, 80, 150),
        '孕妇BMI': np.random.uniform(20, 30, 150),
        '怀孕次数': np.random.randint(1, 5, 150),
        '生产次数': np.random.randint(0, 3, 150),
        '胎儿是否健康': np.random.randint(0, 2, 150),
        'Y染色体浓度': np.random.uniform(5, 15, 150),
        'GC含量': np.random.uniform(40, 60, 150)
    }
    df = pd.DataFrame(data)

df = df.rename(columns={"年龄":"age", "检测天数":"detection_days", "孕妇BMI":"BMI",
                        "怀孕次数":"preg_times", "生产次数":"birth_times",
                        "胎儿是否健康":"fetal_health", "Y染色体浓度":"Y_conc",
                        "GC含量": "GC_content"})

cols_needed = ["age","detection_days","BMI","preg_times","birth_times","fetal_health","GC_content","Y_conc"]

missing = [c for c in cols_needed if c not in df.columns]
if missing:
    raise ValueError(f"数据缺失以下列: {missing}. 请检查您的Excel文件。")

df = df[cols_needed].copy()
for col in ["age", "detection_days", "BMI", "preg_times", "birth_times", "GC_content", "Y_conc"]:
    df[col] = pd.to_numeric(df[col], errors='coerce')

df["fetal_health"] = df["fetal_health"].map({1:1,0:0}).astype("Int64")

initial_rows = len(df)
df = df.dropna(subset=["Y_conc","detection_days","BMI","age", "GC_content"])
print(f"数据清洗完成，移除了 {initial_rows - len(df)} 行含有缺失值的记录。剩余 {len(df)} 行。")

print("正在生成变量关系散点图...")
sns.pairplot(df[["Y_conc","age","detection_days","BMI", "GC_content"]], diag_kind="kde", plot_kws={"alpha":0.5, "s":20})
plt.suptitle("Y_conc 与连续变量的散点矩阵", y=1.02)
plt.savefig("1_res/1.2_pairplot_with_gc_content.png")
plt.close()

# ---------------------------
# 2. 主模型：GAM（LinearGAM）
# ---------------------------
print("正在构建并训练GAM模型...")
X = df[["age","detection_days","BMI","preg_times","birth_times","GC_content","fetal_health"]].copy()
y = df["Y_conc"].values

X["fetal_health"] = X["fetal_health"].astype(float).fillna(0.0)

gam = LinearGAM(
    s(0, n_splines=20) + s(1, n_splines=25) + s(2, n_splines=20) +
    s(3, n_splines=10) + s(4, n_splines=10) + s(5, n_splines=20) + f(6)
).gridsearch(X.values, y, progress=False)

print("正在生成GAM模型偏依赖图...")
fig, axs = plt.subplots(3, 3, figsize=(15, 12))
axs = axs.ravel()
feature_names = X.columns.tolist()
for i, (ax, feat) in enumerate(zip(axs, feature_names)):
    try:
        XX = gam.generate_X_grid(term=i)
        pdep, confi = gam.partial_dependence(term=i, X=XX, width=0.95)
        ax.plot(XX[:, i], pdep)
        ax.fill_between(XX[:, i], confi[0], confi[1], alpha=0.3)
        ax.set_title(f"GAM term for {feat}")
    except Exception:
        ax.text(0.1, 0.5, "Categorical or not plottable", fontsize=12)

# 隐藏多余的子图
for i in range(len(feature_names), len(axs)):
    axs[i].set_visible(False)

plt.tight_layout()
plt.savefig("1_res/1.2_gam_partial_dependence.png")
plt.close()

# ---------------------------
# 3. 用样条基 + OLS 做“可解释的显著性检验”
# ---------------------------
print("正在构建并训练OLS样条回归模型...")
df['fetal_health'] = df['fetal_health'].fillna(0).astype(int)

spline_formula = (
    "Y_conc ~ bs(age, df=6, degree=3) + bs(detection_days, df=8, degree=3) + "
    "bs(BMI, df=6, degree=3) + bs(preg_times, df=4, degree=3) + bs(birth_times, df=4, degree=3) + "
    "bs(GC_content, df=6, degree=3) + C(fetal_health)"
)

y_design, X_design = patsy.dmatrices(spline_formula, data=df, return_type="dataframe")
model_ols = sm.OLS(y_design, X_design).fit()

# ---- 获取并打印模型表达式 ----
ols_expression = get_ols_expression(model_ols)
print("\n--- OLS Spline Model Expression (GAM Approximation) ---")
# 为了防止表达式过长，只打印前300个字符作为预览
print(ols_expression[:300] + "...")
print("-" * 50)


# ---------------------------
# 4. 随机森林作为非参数参考
# ---------------------------
print("正在构建并训练随机森林模型...")
X_rf = df[["age","detection_days","BMI","preg_times","birth_times","GC_content","fetal_health"]].astype(float)
X_train, X_test, y_train, y_test = train_test_split(X_rf, y, test_size=0.2, random_state=42)
rf = RandomForestRegressor(n_estimators=500, random_state=42, n_jobs=-1)
rf.fit(X_train, y_train)

print("正在计算随机森林变量重要性...")
perm_imp = permutation_importance(rf, X_test, y_test, n_repeats=30, random_state=42, n_jobs=-1)
imp_df = pd.DataFrame({
    "feature": X_rf.columns,
    "importance_mean": perm_imp.importances_mean,
    "importance_std": perm_imp.importances_std
}).sort_values("importance_mean", ascending=False)

print("正在生成随机森林偏依赖图...")
features_for_pdp = ["detection_days", "BMI", "GC_content"]
fig, ax = plt.subplots(1, 3, figsize=(18, 4))
PartialDependenceDisplay.from_estimator(rf, X_test, features_for_pdp, ax=ax)
plt.suptitle("Random Forest Partial Dependence")
plt.tight_layout()
plt.savefig("1_res/1.2_rf_partial_dependence.png")
plt.close()

# ---------------------------
# 5. 输出建议与保存结果
# ---------------------------
print("正在保存所有结果...")
imp_df.to_csv("1_res/1.2_rf_permutation_importance.csv", index=False)

with open("1_res/1.2_model_summary.txt", "w", encoding="utf-8") as f:
    f.write("--- GAM Summary ---\n")
    buffer = io.StringIO()
    with redirect_stdout(buffer):
        gam.summary()
    gam_summary_str = buffer.getvalue()
    f.write(gam_summary_str)

    f.write(f"\nGAM pseudo R2: {gam.statistics_['pseudo_r2']}\n")

    f.write("\n\n--- OLS with Splines Summary ---\n")
    f.write(model_ols.summary().as_text())

    f.write("\n\n--- Random Forest Permutation Importance ---\n")
    f.write(f"RF R2 on test set: {rf.score(X_test, y_test):.4f}\n")
    f.write(imp_df.to_string())

    # ---- 将模型表达式写入文件 ----
    f.write("\n\n\n--- OLS Spline Model Expression (GAM Approximation) ---\n")
    f.write("Note: This expression is a linear approximation of the GAM model.\n")
    f.write("The terms like 'bs(age, df=6, degree=3)[0]' represent the basis spline functions.\n\n")
    f.write(ols_expression)


print("\n分析完成！")
print("结果文件: 1_res/1.2_rf_permutation_importance.csv, 1_res/1.2_model_summary.txt")
print("诊断图: 1_res/1.2_pairplot_with_gc_content.png, 1_res/1.2_gam_partial_dependence.png, 1_res/1.2_rf_partial_dependence.png")