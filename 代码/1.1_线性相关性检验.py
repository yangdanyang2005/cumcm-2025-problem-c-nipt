import os
import pandas as pd
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt
from scipy import stats
import statsmodels.api as sm

# ======================
# 1. 读取数据
# ======================
file_path = r"data/1_man.xlsx"
df = pd.read_excel(file_path)

print("列名：", df.columns.tolist())
print(df.head())

# ======================
# 2. 基础清洗
# ======================
df = df.dropna(how='all')

key_cols = ["Y染色体浓度", "年龄", "检测天数", "孕妇BMI", "GC含量", "怀孕次数", "生产次数", "胎儿是否健康"]

missing = df[key_cols].isna().sum()
print("关键列缺失情况：\n", missing)

df = df.dropna(subset=key_cols)
df = df.drop_duplicates()

# 参与相关分析的特征
target_col = "Y染色体浓度"
feature_cols = ["年龄", "检测天数", "孕妇BMI", "GC含量", "怀孕次数", "生产次数", "胎儿是否健康"]

# 确保为数值
df[feature_cols + [target_col]] = df[feature_cols + [target_col]].apply(pd.to_numeric, errors='coerce')
df = df.dropna(subset=feature_cols + [target_col])

print("清洗后数据量：", df.shape)

# ======================
# 3. 皮尔逊相关（逐列）
# ======================
corr_results = []
def signif(p):
    if p < 0.001: return '***'
    elif p < 0.01: return '**'
    elif p < 0.05: return '*'
    else: return ''

for col in feature_cols:
    r, p = stats.pearsonr(df[target_col], df[col])
    corr_results.append({
        "自变量": col,
        "与Y染色体浓度的相关系数(r)": r,
        "p值": p,
        "显著性": signif(p)
    })

corr_df = pd.DataFrame(corr_results)
print("\nY染色体浓度与各变量皮尔逊相关：\n", corr_df)

# ======================
# 4. 散点图 + 回归线
# ======================
sns.set(style="whitegrid", font="SimHei", rc={"axes.unicode_minus": False})
output_dir = "1_res/1.1_figures_y_corr"
os.makedirs(output_dir, exist_ok=True)

for col in feature_cols:
    plt.figure(figsize=(5,4), dpi=130)
    sns.regplot(
        data=df,
        x=col,
        y=target_col,
        scatter_kws={'alpha':0.6, 's':18},
        line_kws={'color':'red'}
    )
    plt.title(f"Y染色体浓度 vs {col}")
    plt.tight_layout()
    plt.savefig(os.path.join(output_dir, f"scatter_{col}.png"), dpi=150)
    plt.close()

print(f"\n散点图已保存到: {os.path.abspath(output_dir)}")

# 分类变量（胎儿是否健康）箱线 + 点
plt.figure(figsize=(5,4), dpi=130)
sns.boxplot(data=df, x="胎儿是否健康", y=target_col)
sns.stripplot(data=df, x="胎儿是否健康", y=target_col,
              color='0.3', alpha=0.4)
plt.xticks([0,1], ["否","是"])
plt.title("Y染色体浓度 vs 胎儿是否健康")
plt.tight_layout()
plt.savefig(os.path.join(output_dir, "1_box_胎儿是否健康.png"), dpi=150)
plt.close()

# ======================
# 5. 相关矩阵热力图
# ======================
corr_matrix = df[[target_col] + feature_cols].corr(method='pearson')
plt.figure(figsize=(8,6), dpi=130)
sns.heatmap(corr_matrix, annot=True, fmt=".3f", cmap="coolwarm", square=True,
            cbar_kws={"shrink": .8})
plt.title("相关系数热力图 (Pearson)")
plt.tight_layout()
plt.savefig(os.path.join(output_dir, "heatmap_corr.png"), dpi=150)
plt.close()

# ======================
# 6. 结果导出
# ======================
corr_df.to_excel("1_res/1_Y相关系数结果.xlsx", index=False)
print("相关系数结果已导出: 1_res/1_Y相关系数结果.xlsx")

# ======================
# 7. 多元线性回归
#    注意：忽略同一受试者的重复测量依赖性
# ======================
try:
    X = df[feature_cols]
    X = sm.add_constant(X)
    y = df[target_col]
    model = sm.OLS(y, X).fit()
    print("\n多元线性回归结果（忽略重复测量）:")
    print(model.summary())
    with open("1_res/1.1_OLS_summary.txt","w",encoding="utf-8") as f:
        f.write(model.summary().as_text())
except Exception as e:
    print("回归执行失败：", e)

print("\n脚本完成。")
