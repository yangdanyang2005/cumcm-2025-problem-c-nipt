# -*- coding: utf-8 -*-
"""
模型构建与显著性检验脚本 (基于 AIC 的后向剔除法自动筛选变量)
依赖包: pandas, numpy, matplotlib, seaborn, sklearn, statsmodels, pygam
"""
import warnings
warnings.filterwarnings("ignore")

import pandas as pd
import numpy as np

# plotting
import matplotlib.pyplot as plt
import seaborn as sns

# --- 中文显示设置 ---
# 确保图表中的中文和负号可以正常显示
plt.rcParams['font.sans-serif'] = ['SimHei']  # 'SimHei' 是黑体
plt.rcParams['axes.unicode_minus'] = False

# statsmodels for spline OLS and tests
import statsmodels.api as sm
import patsy

# pygam for GAM
try:
    from pygam import LinearGAM, s, f
except ImportError:
    print("错误: pygam 库未安装。请在终端运行 'pip install pygam' 进行安装。")
    exit()

# sklearn for RF and permutation importance
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.inspection import permutation_importance, PartialDependenceDisplay

import io
from contextlib import redirect_stdout
import os

# ---------------------------
# 辅助函数：获取OLS模型表达式
# ---------------------------
def get_ols_expression(model):
    """从一个训练好的statsmodels OLS模型中提取其数学表达式。"""
    intercept = model.params.get('Intercept', 0)
    expression = f"{model.model.endog_names} = {intercept:.4f}"
    
    # 遍历除了截距项以外的所有系数
    for var, coef in model.params.drop('Intercept', errors='ignore').items():
        var_display = var.replace("'", "").replace(" ", "")
        if coef >= 0:
            expression += f" + {coef:.4f} * {var_display}"
        else:
            expression += f" - {abs(coef):.4f} * {var_display}"
            
    return expression

# ---------------------------
# 1. 读入数据与简单清洗
# ---------------------------
output_dir = "1_res/1.3_auto_aic"
os.makedirs(output_dir, exist_ok=True)

try:
    fn = "data/1_man.xlsx"
    df = pd.read_excel(fn)
    print(f"成功从 '{fn}' 文件中读取数据。")
except FileNotFoundError:
    print(f"错误: 未找到文件 '{fn}'。请确保文件路径正确。")
    # 为了能让代码继续运行，创建一个模拟的DataFrame
    print("正在创建一个模拟DataFrame以继续运行示例...")
    data = {
        '年龄': np.random.randint(20, 40, 100),
        '检测天数': np.random.randint(50, 150, 100),
        '孕妇BMI': np.random.uniform(18, 35, 100),
        '怀孕次数': np.random.randint(1, 5, 100),
        '生产次数': np.random.randint(0, 4, 100),
        '胎儿是否健康': np.random.randint(0, 2, 100),
        'Y染色体浓度': np.random.uniform(5, 20, 100),
        'GC含量': np.random.uniform(40, 60, 100)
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

# 确保fetal_health是整数类型，并处理可能的缺失值
df["fetal_health"] = df["fetal_health"].map({1:1,0:0}).fillna(0).astype(int) # 将缺失值也视为0，并转换为标准int类型

initial_rows = len(df)
df = df.dropna(subset=["Y_conc","detection_days","BMI","age", "GC_content"]) # 移除这些核心连续变量的缺失
print(f"数据清洗完成，移除了 {initial_rows - len(df)} 行含有缺失值的记录。剩余 {len(df)} 行。")

# ----------------------------------------------------
# 2. 基于 AIC 的后向剔除法选择变量 (使用 statsmodels OLS 近似 GAM 的样条回归)
# ----------------------------------------------------
print("\n--- 正在进行基于 AIC 的后向剔除法变量选择 ---")

# 定义所有可能的自变量和目标变量
target_var = "Y_conc"
all_features = ["age","detection_days","BMI","preg_times","birth_times","GC_content","fetal_health"]

# 将分类变量 'fetal_health' 转换为 statsmodels/patsy 可以处理的类别形式
# patsy 中的 C() 会自动处理哑变量编码
categorical_features = ['fetal_health']
continuous_features = [f for f in all_features if f not in categorical_features]

# 定义样条基的自由度 (df) 和次数 (degree)
# 这些参数可以根据数据特性进行调整
spline_dfs = {
    "age": 6,
    "detection_days": 8,
    "BMI": 6,
    "preg_times": 4,
    "birth_times": 4,
    "GC_content": 6,
}
spline_degree = 3 # 默认三次样条

def build_formula(features_list):
    """根据给定的特征列表构建 patsy 样条公式"""
    terms = []
    for feat in features_list:
        if feat in categorical_features:
            terms.append(f"C({feat})")
        elif feat in continuous_features:
            terms.append(f"bs({feat}, df={spline_dfs.get(feat, 5)}, degree={spline_degree})")
    return f"{target_var} ~ " + " + ".join(terms) if terms else f"{target_var} ~ 1"

current_features = list(all_features)
best_aic = np.inf
best_formula = ""
final_features_selected = []

iteration_results = []
aic_history_for_plot = [] # 用于存储绘图数据
stop_reason = ""

# 计算初始模型的AIC
initial_formula = build_formula(current_features)
y_design_init, X_design_init = patsy.dmatrices(initial_formula, data=df, return_type="dataframe")
initial_model = sm.OLS(y_design_init, X_design_init).fit()
initial_aic = initial_model.aic
aic_history_for_plot.append({'step': 0, 'aic': initial_aic, 'action': '初始模型'})


while True:
    print(f"\n当前模型特征: {current_features}")
    current_formula = build_formula(current_features)
    
    if not current_features:
        print("模型中没有特征，停止剔除。")
        stop_reason = "模型中已无特征"
        break

    try:
        y_design, X_design = patsy.dmatrices(current_formula, data=df, return_type="dataframe")
        model = sm.OLS(y_design, X_design).fit()
        current_aic = model.aic
    except (patsy.PatsyError, ValueError) as e:
        print(f"构建模型公式失败: {current_formula}. 错误: {e}")
        stop_reason = f"模型构建失败: {e}"
        break
    
    print(f"当前模型的 AIC: {current_aic:.4f}")

    if current_aic < best_aic:
        best_aic = current_aic
        final_features_selected = list(current_features)
        print(f"更新最优 AIC 为 {best_aic:.4f}，最优特征组合: {final_features_selected}")

    aic_after_removal = {}
    for feature_to_remove in current_features:
        temp_features = [f for f in current_features if f != feature_to_remove]
        
        if not temp_features:
             aic_after_removal[feature_to_remove] = sm.OLS(df[target_var], sm.add_constant(np.ones(len(df)))).fit().aic
             continue

        temp_formula = build_formula(temp_features)
        try:
            temp_y_design, temp_X_design = patsy.dmatrices(temp_formula, data=df, return_type="dataframe")
            temp_model = sm.OLS(temp_y_design, temp_X_design).fit()
            aic_after_removal[feature_to_remove] = temp_model.aic
        except (patsy.PatsyError, ValueError):
            aic_after_removal[feature_to_remove] = np.inf
            
    if not aic_after_removal:
        print("没有更多变量可以尝试移除。")
        stop_reason = "已无更多可移除的特征"
        break

    best_feature_to_drop = min(aic_after_removal, key=aic_after_removal.get)
    min_aic_after_drop = aic_after_removal[best_feature_to_drop]

    print(f"尝试移除 '{best_feature_to_drop}'，AIC 将变为: {min_aic_after_drop:.4f}")
    
    # AIC显著下降的阈值可以调整，这里用-1表示至少要降低1
    if min_aic_after_drop < current_aic - 1:
        current_features.remove(best_feature_to_drop)
        print(f"----> 移除变量: '{best_feature_to_drop}'。继续迭代。")
        iteration_results.append({
            "Iteration": len(iteration_results) + 1,
            "Removed Feature": best_feature_to_drop,
            "Previous AIC": current_aic,
            "New AIC": min_aic_after_drop,
            "Remaining Features": list(current_features)
        })
        aic_history_for_plot.append({'step': len(iteration_results), 'aic': min_aic_after_drop, 'action': f'移除 {best_feature_to_drop}'})
    else:
        print(f"移除 '{best_feature_to_drop}' 无法使 AIC 显著下降或反而上升。停止变量选择。")
        stop_reason = f"移除 '{best_feature_to_drop}' 未能改善AIC"
        break

final_features_selected = list(current_features)
print(f"\n--- AIC 后向剔除法最终选定的变量: {final_features_selected} ---")

# ------------------------------------
# 绘制 AIC 下降趋势图
# ------------------------------------
print("\n--- 正在生成 AIC 后向剔除过程趋势图 ---")
if len(aic_history_for_plot) > 1:
    plot_df = pd.DataFrame(aic_history_for_plot)
    
    fig, ax = plt.subplots(figsize=(12, 7))
    
    ax.plot(plot_df['step'], plot_df['aic'], marker='o', linestyle='-', color='b', label='AIC值')
    
    # 在每个点上添加注释
    for i, row in plot_df.iterrows():
        ax.text(row['step'] + 0.1, row['aic'], row['action'], fontsize=9, verticalalignment='center')

    ax.set_xticks(plot_df['step'])
    ax.set_xlabel("步骤")
    ax.set_ylabel("AIC值")
    
    title_text = "后向剔除法过程中的AIC趋势\n"
    title_text += f"停止原因: {stop_reason}\n"
    title_text += f"最终入选特征: {final_features_selected}"
    ax.set_title(title_text, fontsize=12)
    
    ax.grid(True, which='both', linestyle='--', linewidth=0.5)
    plt.legend()
    plt.tight_layout()
    
    plot_path = os.path.join(output_dir, "1.3_aic_backward_elimination_trend.png")
    plt.savefig(plot_path)
    plt.close()
    print(f"AIC趋势图已保存到: {plot_path}")
else:
    print("没有足够的步骤来生成AIC趋势图。")


# ---------------------------
# 3. 基于最终选定变量构建并训练 LinearGAM 模型
# ---------------------------
print("\n--- 正在构建并训练最终的 LinearGAM 模型 ---")

if not final_features_selected:
    raise ValueError("没有选择任何特征，无法构建GAM模型。请检查数据或剔除逻辑。")

X_gam = df[final_features_selected].copy()
y_gam = df[target_var].values

# 1. 初始化 gam_terms 对象
first_feature = final_features_selected[0]
first_feature_index = 0
if first_feature in categorical_features:
    X_gam[first_feature] = X_gam[first_feature].astype(float)
    gam_terms = f(first_feature_index)
else: # 连续变量
    gam_terms = s(first_feature_index, n_splines=spline_dfs.get(first_feature, 5))

# 2. 循环添加剩余的特征项
for i, feat in enumerate(final_features_selected[1:], start=1):
    if feat in categorical_features:
        X_gam[feat] = X_gam[feat].astype(float)
        gam_terms += f(i) # 使用 += 连接
    elif feat in continuous_features:
        gam_terms += s(i, n_splines=spline_dfs.get(feat, 5)) # 使用 += 连接
    else:
        raise ValueError(f"特征 '{feat}' 未知类型。")

# 3. 使用连接好的单个 gam_terms 对象来构建模型
gam_final = LinearGAM(gam_terms).gridsearch(X_gam.values, y_gam, progress=False)

print("\n--- 最终 LinearGAM 模型概要 ---")
print(gam_final.summary())

print("GAM pseudo R2:", gam_final.statistics_['pseudo_r2'])

print("\n正在生成最终 GAM 模型偏依赖图...")
fig, axs = plt.subplots(int(np.ceil(len(final_features_selected)/3)), 3, figsize=(15, 5 * int(np.ceil(len(final_features_selected)/3))))
axs = axs.ravel() if len(final_features_selected) > 1 else [axs]

for i, feat in enumerate(final_features_selected):
    ax = axs[i]
    if feat in continuous_features:
        XX = gam_final.generate_X_grid(term=i)
        pdep, confi = gam_final.partial_dependence(term=i, X=XX, width=0.95)
        ax.plot(XX[:, i], pdep)
        ax.fill_between(XX[:, i], confi[:, 0], confi[:, 1], alpha=0.3)
        ax.set_title(f"GAM项: {feat}")
    elif feat in categorical_features:
        sns.boxplot(x=X_gam[feat], y=y_gam, ax=ax)
        ax.set_title(f"GAM项: {feat}")
    else:
        ax.text(0.1, 0.5, f"无法绘制: {feat}", fontsize=12)

for i in range(len(final_features_selected), len(axs)):
    axs[i].set_visible(False)

plt.tight_layout()
plt.savefig(os.path.join(output_dir, "1.3_final_gam_partial_dependence.png"))
plt.close()
print(f"最终GAM模型偏依赖图已保存到: {os.path.join(output_dir, '1.3_final_gam_partial_dependence.png')}")

# ---------------------------
# 4. 用样条基 + OLS 做“可解释的显著性检验” (基于最终选定变量)
# ---------------------------
print("\n--- 正在构建并训练最终的 OLS 样条回归模型 ---")
final_spline_formula = build_formula(final_features_selected)

y_design_final, X_design_final = patsy.dmatrices(final_spline_formula, data=df, return_type="dataframe")
model_ols_final = sm.OLS(y_design_final, X_design_final).fit()
print(model_ols_final.summary())

ols_expression_final = get_ols_expression(model_ols_final)
print("\n--- 最终 OLS Spline Model Expression (GAM Approximation) ---")
print(ols_expression_final[:500] + ("..." if len(ols_expression_final) > 500 else ""))
print("-" * 50)

# ---------------------------
# 5. 随机森林作为非参数参考 (基于最终选定变量)
# ---------------------------
print("\n--- 正在构建并训练随机森林模型 (基于最终选定变量) ---")
X_rf_final = df[final_features_selected].astype(float)
X_train_rf, X_test_rf, y_train_rf, y_test_rf = train_test_split(X_rf_final, y_gam, test_size=0.2, random_state=42)
rf_final = RandomForestRegressor(n_estimators=500, random_state=42, n_jobs=-1)
rf_final.fit(X_train_rf, y_train_rf)

print("正在计算随机森林变量重要性...")
perm_imp_final = permutation_importance(rf_final, X_test_rf, y_test_rf, n_repeats=30, random_state=42, n_jobs=-1)
imp_df_final = pd.DataFrame({
    "feature": X_rf_final.columns,
    "importance_mean": perm_imp_final.importances_mean,
    "importance_std": perm_imp_final.importances_std
}).sort_values("importance_mean", ascending=False)
print(imp_df_final)

print("正在生成随机森林特征重要性图...")
plt.figure(figsize=(10, 8))
sns.barplot(x="importance_mean", y="feature", data=imp_df_final, palette="viridis")
plt.title("随机森林特征重要性 (置换法)")
plt.xlabel("平均重要性")
plt.ylabel("特征")
plt.tight_layout()
plt.savefig(os.path.join(output_dir, "1.3_final_rf_feature_importance.png"))
plt.close()
print(f"随机森林特征重要性图已保存到: {os.path.join(output_dir, '1.3_final_rf_feature_importance.png')}")

if len(final_features_selected) > 0:
    print("正在生成随机森林偏依赖图...")
    pdp_features_cont = [f for f in final_features_selected if f in continuous_features]
    if len(pdp_features_cont) > 0:
        # 只选择重要性最高的3个连续变量进行绘制
        top_cont_features = imp_df_final[imp_df_final['feature'].isin(pdp_features_cont)]['feature'].head(3).tolist()
        if top_cont_features:
            n_plots = len(top_cont_features)
            fig, ax = plt.subplots(1, n_plots, figsize=(6 * n_plots, 4), squeeze=False)
            PartialDependenceDisplay.from_estimator(rf_final, X_test_rf, top_cont_features, ax=ax[0])
            plt.suptitle("随机森林偏依赖图 (最重要的几个连续特征)")
            plt.tight_layout()
            plt.savefig(os.path.join(output_dir, "1.3_final_rf_partial_dependence.png"))
            plt.close()
            print(f"随机森林偏依赖图已保存到: {os.path.join(output_dir, '1.3_final_rf_partial_dependence.png')}")
        else:
            print("最终选择的特征中没有足够的连续变量来绘制偏依赖图。")
    else:
        print("没有连续变量来绘制随机森林偏依赖图。")


# ---------------------------
# 6. 输出建议与保存结果
# ---------------------------
print("\n正在保存所有结果...")
imp_df_final.to_csv(os.path.join(output_dir, "1.3_final_rf_permutation_importance.csv"), index=False)

with open(os.path.join(output_dir, "1.3_final_model_summary.txt"), "w", encoding="utf-8") as f:
    f.write(f"--- AIC 后向剔除法变量选择过程 ---\n")
    for res in iteration_results:
        f.write(f"迭代 {res['Iteration']}: 移除 '{res['Removed Feature']}', 旧AIC={res['Previous AIC']:.4f}, 新AIC={res['New AIC']:.4f}, 剩余特征={res['Remaining Features']}\n")
    f.write(f"\n--- 最终选定变量: {final_features_selected} ---\n")

    f.write("\n\n--- 最终 LinearGAM 模型概要 ---\n")
    buffer = io.StringIO()
    with redirect_stdout(buffer):
        gam_final.summary()
    gam_summary_str = buffer.getvalue()
    f.write(gam_summary_str)
    f.write(f"\nGAM pseudo R2: {gam_final.statistics_['pseudo_r2']}\n")

    f.write("\n\n--- 最终 OLS with Splines Summary ---\n")
    f.write(model_ols_final.summary().as_text())
    f.write("\n\n\n--- 最终 OLS Spline Model Expression (GAM Approximation) ---\n")
    f.write("Note: This expression is a linear approximation of the GAM model.\n")
    f.write("The terms like 'bs(age, df=6, degree=3)[0]' represent the basis spline functions.\n\n")
    f.write(ols_expression_final)

    f.write("\n\n--- 最终 Random Forest Permutation Importance ---\n")
    f.write(f"RF R2 on test set: {rf_final.score(X_test_rf, y_test_rf):.4f}\n")
    f.write(imp_df_final.to_string())

print("\n分析完成！")

# ---------------------------
# 7. 基于随机森林重要性给出最终建模建议 (动态寻找拐点法)
# ---------------------------
print("\n--- 基于随机森林重要性的最终建模建议 ---")

sorted_imp = imp_df_final.sort_values(by="importance_mean", ascending=False).reset_index(drop=True)

conclusion = ""
significant_features_df = pd.DataFrame()

if len(sorted_imp) > 1:
    gaps = -sorted_imp['importance_mean'].diff()
    
    if not gaps.iloc[1:].empty:
        elbow_index = gaps.iloc[1:].idxmax()
        significant_features_df = sorted_imp.iloc[:elbow_index]
    
if not significant_features_df.empty:
    feature_names = significant_features_df['feature'].tolist()
    last_feature = significant_features_df.iloc[-1]
    
    conclusion = f"通过寻找特征重要性的最大“拐点”，动态识别出以下核心指标: {', '.join(feature_names)}。\n"
    conclusion += f"说明: 最后一个核心指标 '{last_feature['feature']}' 的重要性为 {last_feature['importance_mean']:.4f}。"
    
    if len(sorted_imp) > len(significant_features_df):
        next_feature = sorted_imp.iloc[len(significant_features_df)]
        conclusion += f" 在此之后，下一个特征 '{next_feature['feature']}' 的重要性骤降至 {next_feature['importance_mean']:.4f}。\n"
    
    conclusion += "因此，在构建最终预测模型时，建议优先考虑使用这些核心指标。"

else:
    if not sorted_imp.empty:
        top_feature = sorted_imp.iloc[0]
        conclusion = f"特征数量过少或未发现明显拐点，无法进行动态分组。\n"
        conclusion += f"根据排序，最重要的特征是 '{top_feature['feature']}' (重要性: {top_feature['importance_mean']:.4f})。"
    else:
        conclusion = "未能计算特征重要性。"

print(conclusion)

with open(os.path.join(output_dir, "1.3_final_model_summary.txt"), "a", encoding="utf-8") as f:
    f.write("\n\n--- 基于随机森林重要性的最终建模建议 ---\n")
    f.write(conclusion)

print(f"结果文件已保存到: {os.path.abspath(output_dir)}")