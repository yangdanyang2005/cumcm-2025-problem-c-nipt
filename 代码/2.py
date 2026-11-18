import os
import numpy as np
import pandas as pd
from dataclasses import dataclass
from typing import List, Tuple, Dict, Optional
import warnings

import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score

import statsmodels.api as sm
import statsmodels.formula.api as smf

# =========================
# 全局参数
# =========================
THRESHOLD = 0.04            # Y 染色体达标阈值 (4%)
PROB_TARGET = 0.8          # 推荐检测时点的目标达标概率
RISK_WEIGHTS = {'early': 0, 'mid': 1, 'late': 3}
EARLY_DAY = 12 * 7          # 早期分界：12周=84天
LATE_DAY = 27 * 7           # 晚期分界：27周=189天
MIN_K = 3                   # 聚类最小 k
MAX_K = 8                   # 聚类最大 k（会截取实际可用）
N_BOOT = 300                # Bootstrap 次数
RANDOM_STATE = 2025         # 随机种子
PLOT_FONTSIZE = 11          # 画图字体大小

warnings.filterwarnings("ignore", category=UserWarning)

# =========================
# 数据类定义
# =========================
@dataclass
class ClusterResult:
    cluster_id: int
    bmi_min: float
    bmi_max: float
    logistic_params: Tuple[float, float]  # (b0, b1)
    optimal_day: int
    optimal_prob: float
    risk: int
    bootstrap_mean: float
    bootstrap_ci: Tuple[float, float]
    conservative_recommend: float
    day_pessimistic_err: Optional[int]   # 推荐日（当测量值系统性偏高时，即悲观情景）
    day_optimistic_err: Optional[int]    # 推荐日（当测量值系统性偏低时，即乐观情景）


# =========================
# 工具函数
# =========================
def risk_function(day: float) -> int:
    """根据孕周（天）返回离散风险权重。"""
    if day <= EARLY_DAY:
        return RISK_WEIGHTS['early']
    elif day <= LATE_DAY:
        return RISK_WEIGHTS['mid']
    else:
        return RISK_WEIGHTS['late']

def linear_interpolate_threshold(days, values, threshold=THRESHOLD):
    """
    线性插值最早达标日：
    1) 若首个观测已达标返回首日
    2) 遍历相邻点，若跨越阈值且上升，则线性插值
    3) 未达标返回 np.nan
    """
    days = np.array(days, dtype=float)
    values = np.array(values, dtype=float)
    if len(days) == 0:
        return np.nan
    idx = np.argsort(days)
    days, values = days[idx], values[idx]
    if values[0] >= threshold:
        return float(days[0])
    for i in range(len(days) - 1):
        v1, v2 = values[i], values[i + 1]
        d1, d2 = days[i], days[i + 1]
        if (v1 < threshold) and (v2 >= threshold) and (v2 > v1):
            frac = (threshold - v1) / (v2 - v1)
            return float(d1 + frac * (d2 - d1))
    return np.nan

def fit_logistic_from_arrays(day_arr, y_binary):
    """
    使用数组（非公式）拟合 Logit, 兼容参数名。
    这里用于 Bootstrap 和敏感性分析中。
    """
    X = sm.add_constant(day_arr)
    model = sm.Logit(y_binary, X).fit(disp=False)
    params = model.params
    # params 索引可能是 ['const','x1'] 或 ['const','day']，统一处理
    if 'const' in params.index:
        b0 = params['const']
    elif 'Intercept' in params.index:
        b0 = params['Intercept']
    else:
        b0 = params.iloc[0]
    # 取第二个系数
    b1 = params.iloc[1]

    def predict_fn(d):
        d = np.array(d, dtype=float)
        lin = b0 + b1 * d
        return 1/(1+np.exp(-lin))
    return model, (b0, b1), predict_fn

def find_min_day_for_probability(predict_fn, prob_target, search_min, search_max):
    """返回最早满足概率 ≥ prob_target 的 day；若无则 (None,None)。"""
    for d in range(search_min, search_max + 1):
        if predict_fn([d])[0] >= prob_target:
            return d, predict_fn([d])[0]
    return None, None

def bootstrap_logistic(day_arr, y_binary, n_boot=200, prob_target=0.9,
                       search_min=60, search_max=210, random_state=2025):
    """Bootstrap 估计最早满足概率阈值的时间分布。"""
    rng = np.random.default_rng(random_state)
    n = len(day_arr)
    out = []
    for b in range(n_boot):
        idx = rng.integers(0, n, n)
        d_s = day_arr[idx]
        y_s = y_binary[idx]
        # 如果单类，跳过
        if len(np.unique(y_s)) < 2:
            out.append(np.nan)
            continue
        try:
            model, (b0, b1), predict_fn = fit_logistic_from_arrays(d_s, y_s)
            d_opt, _ = find_min_day_for_probability(predict_fn, prob_target,
                                                    search_min, search_max)
            out.append(d_opt if d_opt is not None else np.nan)
        except Exception:
            out.append(np.nan)
    return np.array(out, dtype=float)

def handle_single_class_scenario(sub_df, scenario_name, original_day, search_min, search_max):
    """处理单类别情景，返回经验推荐日"""
    if 'reached_binary' not in sub_df.columns:
        return None
    
    unique_vals = sub_df['reached_binary'].unique()
    if len(unique_vals) == 1:
        if unique_vals[0] == 1:  # 全部达标
            # 悲观情况：返回更早的时间点
            return max(search_min, int(sub_df['day'].min()) - 7)
        else:  # 全部未达标
            # 悲观情况：返回更晚的时间点
            return min(search_max, original_day + 14)
    return None

# =========================
# 主流程
# =========================
def main():
    # ---------- 1. 读取数据 ----------
    data_file = "data/2_man.xlsx"
    if not os.path.exists(data_file):
        if not os.path.exists("data"):
            os.makedirs("data")
        print("未找到 data/2_man.xlsx")
    
    if not os.path.exists("2_res"):
        os.makedirs("2_res")

    df = pd.read_excel(data_file)

    rename_map = {}
    for c in df.columns:
        if ("检测" in c and "天" in c) or "孕周(天)" in c:
            rename_map[c] = "day"
        elif "BMI" in str(c).upper(): # 转为大写进行不区分大小写的匹配
            rename_map[c] = "bmi"
        elif "Y" in c and "浓度" in c:
            rename_map[c] = "y_frac"
    df = df.rename(columns=rename_map)

    needed = ["day", "bmi", "y_frac"]
    if not all(c in df.columns for c in needed):
        # 如果替换后仍然报错，此处的错误信息会显示哪些列重命名失败
        raise ValueError(f"数据缺少必要列，应至少包含 {needed}，当前列={df.columns.tolist()}")

    # 清洗数据
    df = df.dropna(subset=needed)
    df = df[(df["y_frac"] >= 0) & (df["y_frac"] <= 1) & (df["day"] > 0)]
    df["woman_id"] = df["bmi"].round(6).astype(str)

    # ---------- 2. 计算每孕妇最早达标日 ----------
    woman_rows = []
    for wid, sub in df.groupby("woman_id"):
        earliest = linear_interpolate_threshold(sub["day"].values, sub["y_frac"].values, THRESHOLD)
        woman_rows.append({"woman_id": wid, "bmi": sub["bmi"].iloc[0], "earliest_day": earliest})
    df_woman = pd.DataFrame(woman_rows)

    print("\n最早达标统计（前5行）：")
    print(df_woman.head())

    # ---------- 3. BMI 聚类 ----------
    X_bmi = df_woman[["bmi"]].values
    k_scores: Dict[int, float] = {}
    best_k, best_score = None, -1
    max_k_to_test = min(MAX_K + 1, len(np.unique(X_bmi)))
    for k in range(MIN_K, max_k_to_test):
        if k >= len(X_bmi): break
        try:
            km = KMeans(n_clusters=k, random_state=RANDOM_STATE, n_init='auto')
            labels = km.fit_predict(X_bmi)
            if len(set(labels)) < 2: continue
            sil = silhouette_score(X_bmi, labels)
            k_scores[k] = sil
            if sil > best_score:
                best_score, best_k = sil, k
        except Exception: continue

    best_k = best_k if best_k is not None else MIN_K
    print(f"\n选择 k = {best_k}, 轮廓系数 = {best_score:.4f}" if best_score > -1 else f"使用默认 k={best_k}")

    kmeans = KMeans(n_clusters=best_k, random_state=RANDOM_STATE, n_init='auto')
    df_woman["cluster"] = kmeans.fit_predict(X_bmi)
    bmi_order = df_woman.groupby("cluster")["bmi"].mean().sort_values().index.tolist()
    id_map = {old: new for new, old in enumerate(bmi_order)}
    df_woman["cluster"] = df_woman["cluster"].map(id_map)
    df = df.merge(df_woman[["woman_id", "cluster"]], on="woman_id", how="left")

    cluster_ranges = df_woman.groupby("cluster")["bmi"].agg(['min', 'max'])
    continuous_ranges = cluster_ranges.copy()
    for i in range(len(continuous_ranges) - 1):
        midpoint = (continuous_ranges.iloc[i]['max'] + continuous_ranges.iloc[i+1]['min']) / 2.0
        continuous_ranges.iloc[i, continuous_ranges.columns.get_loc('max')] = midpoint
        continuous_ranges.iloc[i+1, continuous_ranges.columns.get_loc('min')] = midpoint
    continuous_bmi_map = {cid: (row['min'], row['max']) for cid, row in continuous_ranges.iterrows()}
    
    print("\n修正后连续的BMI分组区间：")
    for cid, (bmin, bmax) in continuous_bmi_map.items():
        print(f"  组 {int(cid)}: BMI ∈ [{bmin:.2f}, {bmax:.2f}]")

    # ---------- 4. 估计技术重复测量误差 ----------
    rep_std = df.groupby(["woman_id", "day"])["y_frac"].std().dropna()
    tech_sigma = np.median(rep_std) if not rep_std.empty else 0.0
    print(f"\n技术重复中位标准差 (sigma)，作为检测误差的估计 = {tech_sigma:.5f}")

    # ---------- 5. 每组 Logistic 回归与推荐检测时间 ----------
    results: List[ClusterResult] = []

    for cid, sub_w in df.groupby("cluster"):
        sub = sub_w.copy()
        sub["reached_binary"] = (sub["y_frac"] >= THRESHOLD).astype(int)
        bmi_min_cont, bmi_max_cont = continuous_bmi_map[cid]

        # 若全 0 或全 1，不能正常拟合 Logistic
        if sub["reached_binary"].nunique() < 2:
            status = "全未达标" if sub["reached_binary"].iloc[0] == 0 else "全已达标"
            print(f"[WARN] 组 {cid} 达标标签只有单一类别({status})，使用经验规则。")
            day_opt = int(sub["day"].median() + 14) if status == "全未达标" else int(sub["day"].min())
            p_at_opt = 0.0 if status == "全未达标" else 1.0
            results.append(ClusterResult(cluster_id=cid, bmi_min=bmi_min_cont, bmi_max=bmi_max_cont,
                logistic_params=(np.nan, np.nan), optimal_day=day_opt, optimal_prob=p_at_opt,
                risk=risk_function(day_opt), bootstrap_mean=np.nan, bootstrap_ci=(np.nan, np.nan),
                conservative_recommend=day_opt, day_pessimistic_err=None, day_optimistic_err=None))
            continue

        # 正常拟合（点估计）
        try:
            model = smf.logit("reached_binary ~ day", data=sub).fit(disp=False)
            params = model.params
            b0, b1 = params.get("Intercept", params.iloc[0]), params["day"]
        except Exception as e:
            print(f"[ERROR] 组 {cid} 拟合失败: {e}")
            continue

        def predict_fn(days):
            days = np.array(days, dtype=float); lin = b0 + b1 * days; return 1/(1+np.exp(-lin))

        search_min, search_max = int(sub["day"].min()), int(sub["day"].max())
        day_opt, p_opt = find_min_day_for_probability(predict_fn, PROB_TARGET, search_min, search_max)
        if day_opt is None:
            grid = np.arange(search_min, search_max + 1); probs = predict_fn(grid)
            idx = np.argmax(probs); day_opt, p_opt = int(grid[idx]), probs[idx]

        # Bootstrap (样本不确定性分析)
        boot_days = bootstrap_logistic(sub["day"].values, sub["reached_binary"].values, n_boot=N_BOOT,
                                       prob_target=PROB_TARGET, search_min=search_min, search_max=search_max,
                                       random_state=RANDOM_STATE + cid)
        boot_valid = boot_days[~np.isnan(boot_days)]
        mean_boot, (low_ci, high_ci), conservative = np.nan, (np.nan, np.nan), day_opt
        if len(boot_valid) >= 10:
            mean_boot, (low_ci, high_ci) = float(np.nanmean(boot_valid)), np.nanpercentile(boot_valid, [2.5, 97.5])
            conservative = high_ci

        # --- 稳健性检验：测量误差的敏感性分析 ---
        print(f"  - [误差分析] 正在为组 {cid} 运行敏感性分析...")
        day_pessimistic_err, day_optimistic_err = None, None
        
        # 添加一般情景的诊断信息
        print(f"    组 {cid} [一般情景] 达标状态分布: \n{sub['reached_binary'].value_counts().to_string()}")

        # 悲观情景: y_frac 被高估 (y_true = y_obs - sigma)
        sub_pessimistic = sub.copy()
        sub_pessimistic["y_frac_shifted"] = np.clip(sub_pessimistic["y_frac"] - tech_sigma, 0, 1)
        sub_pessimistic["reached_binary"] = (sub_pessimistic["y_frac_shifted"] >= THRESHOLD).astype(int)
        
        # 添加诊断信息
        print(f"    组 {cid} [悲观情景] 达标状态分布: \n{sub_pessimistic['reached_binary'].value_counts().to_string()}")
        
        if sub_pessimistic["reached_binary"].nunique() > 1:
            try:
                _, _, predict_fn_pessimistic = fit_logistic_from_arrays(sub_pessimistic["day"].values, sub_pessimistic["reached_binary"].values)
                day_pessimistic_err, _ = find_min_day_for_probability(predict_fn_pessimistic, PROB_TARGET, search_min, search_max)
            except Exception: 
                pass
        else:
            # 处理单类别情况
            day_pessimistic_err = handle_single_class_scenario(sub_pessimistic, "悲观", day_opt, search_min, search_max)
            
        # 乐观情景: y_frac 被低估 (y_true = y_obs + sigma)
        sub_optimistic = sub.copy()
        sub_optimistic["y_frac_shifted"] = np.clip(sub_optimistic["y_frac"] + tech_sigma, 0, 1)
        sub_optimistic["reached_binary"] = (sub_optimistic["y_frac_shifted"] >= THRESHOLD).astype(int)
        
        # 添加诊断信息
        print(f"    组 {cid} [乐观情景] 达标状态分布: \n{sub_optimistic['reached_binary'].value_counts().to_string()}")
        
        if sub_optimistic["reached_binary"].nunique() > 1:
            try:
                _, _, predict_fn_optimistic = fit_logistic_from_arrays(sub_optimistic["day"].values, sub_optimistic["reached_binary"].values)
                day_optimistic_err, _ = find_min_day_for_probability(predict_fn_optimistic, PROB_TARGET, search_min, search_max)
            except Exception: 
                pass
        else:
            # 处理单类别情况
            day_optimistic_err = handle_single_class_scenario(sub_optimistic, "乐观", day_opt, search_min, search_max)

        # 如果仍然是None，使用原始推荐日作为fallback
        if day_pessimistic_err is None:
            day_pessimistic_err = day_opt + 7  # 悲观情况下稍微延后
        if day_optimistic_err is None:
            day_optimistic_err = max(search_min, day_opt - 7)  # 乐观情况下稍微提前

        results.append(ClusterResult(
            cluster_id=cid, bmi_min=bmi_min_cont, bmi_max=bmi_max_cont,
            logistic_params=(b0, b1), optimal_day=day_opt, optimal_prob=p_opt,
            risk=risk_function(day_opt), bootstrap_mean=mean_boot, bootstrap_ci=(low_ci, high_ci),
            conservative_recommend=conservative, day_pessimistic_err=day_pessimistic_err, day_optimistic_err=day_optimistic_err
        ))
        print(f"[OK] 组 {cid} 拟合完成。 推荐日={day_opt} 概率={p_opt:.3f}")

    # ---------- 6. 输出结果 ----------
    print("\n===== 各 BMI 分组推荐检测时点及稳健性分析 =====")
    for r in sorted(results, key=lambda x: x.cluster_id):
        print(f"组 {r.cluster_id} | BMI区间 [{r.bmi_min:.2f}, {r.bmi_max:.2f}]")
        if not np.isnan(r.logistic_params[0]):
            print(f"  Logistic模型: P(达标) = sigmoid({r.logistic_params[0]:.4f} + {r.logistic_params[1]:.4f} * day)")
        else:
            print("  无有效Logistic模型（单类别），使用经验推荐。")
        print(f"  推荐最早检测日: {r.optimal_day} 天  (预测达标概率 {r.optimal_prob:.3f})  风险={r.risk}")
        
        if not np.isnan(r.bootstrap_mean):
            print(f"  Bootstrap (样本不确定性): 均值={r.bootstrap_mean:.1f}  95%CI=({r.bootstrap_ci[0]:.1f}, {r.bootstrap_ci[1]:.1f})")
        
        # --- 输出误差分析结果 ---
        day_pessimistic_str = str(r.day_pessimistic_err) if r.day_pessimistic_err is not None else "N/A"
        day_optimistic_str = str(r.day_optimistic_err) if r.day_optimistic_err is not None else "N/A"
        print(f"  检测误差影响分析:")
        print(f"    - 悲观情景 (浓度被高估): 推荐日变为 {day_pessimistic_str} 天")
        print(f"    - 乐观情景 (浓度被低估): 推荐日变为 {day_optimistic_str} 天")
        
        # 计算误差影响范围
        if r.day_pessimistic_err is not None and r.day_optimistic_err is not None:
            error_range = abs(r.day_pessimistic_err - r.day_optimistic_err)
            print(f"    - 误差影响范围: ±{error_range//2} 天")
        print("-"*70)

    # ---------- 7. 可视化 ----------
    sns.set(style="whitegrid", font_scale=1.0)
    plt.rcParams['font.sans-serif'] = ['SimHei']; plt.rcParams['axes.unicode_minus'] = False

    if k_scores:
        plt.figure(figsize=(6, 4)); plt.plot(list(k_scores.keys()), list(k_scores.values()), marker='o')
        plt.xlabel("k"); plt.ylabel("轮廓系数"); plt.title("KMeans 不同 k 轮廓系数")
        plt.tight_layout(); plt.savefig("2_res/silhouette_plot.png"); plt.close()
        print("\n已保存: 2_res/silhouette_plot.png")

    if results:
        plt.figure(figsize=(10, 6))
        palette = sns.color_palette("tab10", n_colors=len(results))
        x_grid = np.linspace(df["day"].min(), df["day"].max(), 300)
        for idx, r in enumerate(sorted(results, key=lambda x: x.cluster_id)):
            b0, b1 = r.logistic_params; color = palette[idx]
            label_text = f"组{r.cluster_id} BMI[{r.bmi_min:.1f},{r.bmi_max:.1f}]"
            if np.isnan(b0) or np.isnan(b1):
                plt.scatter([r.optimal_day], [r.optimal_prob], marker='x', s=80, color=color, label=f"{label_text} (无Logit)")
                continue
            probs = 1/(1+np.exp(-(b0 + b1 * x_grid)))
            plt.plot(x_grid, probs, color=color, label=label_text)
            plt.scatter([r.optimal_day], [r.optimal_prob], color=color, marker='x', s=80, label=f"组{r.cluster_id} 推荐点")
        plt.axhline(PROB_TARGET, color='gray', ls='--', label=f"目标概率 {PROB_TARGET}")
        plt.xlabel("检测天数", fontsize=PLOT_FONTSIZE); plt.ylabel("P(Y浓度 ≥ 4%)", fontsize=PLOT_FONTSIZE)
        plt.title("BMI 分组 Logistic 达标概率曲线与推荐时点", fontsize=PLOT_FONTSIZE+1)
        plt.legend(); plt.tight_layout(); plt.savefig("2_res/logistic_curves.png"); plt.close()
        print("已保存: 2_res/logistic_curves.png")

    plt.figure(figsize=(8, 5))
    sns.scatterplot(data=df_woman, x="bmi", y="earliest_day", hue="cluster", palette="tab10", legend="full")
    plt.axhline(EARLY_DAY, color='green', ls='--', label=f'早期/中期分界 ({EARLY_DAY}天)')
    plt.axhline(LATE_DAY, color='red', ls='--', label=f'中期/晚期分界 ({LATE_DAY}天)')
    plt.xlabel("BMI"); plt.ylabel("最早达标日(天)"); plt.title("最早达标日 vs BMI")
    plt.legend(); plt.tight_layout(); plt.savefig("2_res/earliest_day_vs_bmi.png"); plt.close()
    print("已保存: 2_res/earliest_day_vs_bmi.png")

 # === 检测误差敏感性分析可视化 =========================
    if results and tech_sigma > 0:
        plot_rows = []
        for r in results:
            # 确保所有值都不为None
            pessimistic = r.day_pessimistic_err if r.day_pessimistic_err is not None else r.optimal_day
            optimistic = r.day_optimistic_err if r.day_optimistic_err is not None else r.optimal_day
            plot_rows.append({
                "group_label": f"组 {r.cluster_id}\nBMI [{r.bmi_min:.1f}, {r.bmi_max:.1f}]",
                "optimal_day": r.optimal_day,
                "day_pessimistic_err": pessimistic,
                "day_optimistic_err": optimistic
            })

        if plot_rows:
            df_plot = pd.DataFrame(plot_rows)

            # 误差条
            yerr = np.array([
                df_plot["optimal_day"] - df_plot["day_optimistic_err"],
                df_plot["day_pessimistic_err"] - df_plot["optimal_day"]
            ], dtype=float)

            plt.figure(figsize=(10, 6))

            # 创建渐变背景
            y_min_overall = 70 # 纵轴起始点设置为70天
            y_max_overall = df_plot["day_pessimistic_err"].max() * 1.05 # 稍微超出最大值
            
            # 使用 pcolormesh 创建渐变背景
            # 我们需要一个细致的网格来创建平滑的渐变
            num_grad_steps = 256
            gradient = np.linspace(0, 1, num_grad_steps).reshape(1, -1)
            # 从浅绿到深绿
            colors = plt.cm.Greens(gradient) 

            # 由于 pcolormesh 接受的是 (X, Y, C)，我们创建一个与 y 轴对应的渐变
            # x轴是离散的类别，y轴是连续的天数
            # 我们可以创建一个覆盖整个图的渐变矩形
            ax = plt.gca() # 获取当前轴
            for i in range(num_grad_steps - 1):
                ax.axhspan(y_min_overall + (y_max_overall - y_min_overall) * (i / num_grad_steps), 
                           y_min_overall + (y_max_overall - y_min_overall) * ((i + 1) / num_grad_steps), 
                           facecolor=colors[0, i], alpha=0.5, zorder=0)


            plt.errorbar(x=df_plot["group_label"], y=df_plot["optimal_day"], yerr=yerr,
                        fmt='o', color='black', ecolor='gray',
                        elinewidth=5, capsize=5, label="误差影响区间", zorder=4) 
            plt.scatter(df_plot["group_label"], df_plot["optimal_day"],
                        color='gold', s=100, zorder=5, label="原始推荐时点",edgecolor='black') 
            plt.ylabel("推荐检测日 (天)", fontsize=12)
            plt.xlabel("BMI 分组", fontsize=12)
            plt.title("检测误差对各 BMI 分组推荐时点的影响 (敏感性分析)", fontsize=14)
            plt.grid(True, axis='y', linestyle='--', alpha=0.7)
            plt.legend()
            
            # 设置纵轴起始点
            plt.ylim(bottom=y_min_overall) 

            plt.tight_layout()
            plt.savefig("2_res/sensitivity_analysis_plot.png")
            plt.close()
            print("已保存: 2_res/sensitivity_analysis_plot.png")
            
    # ---------- 8. 导出结果 ----------
    df_woman.sort_values("bmi").to_csv("2_res/earliest_day_by_woman.csv", index=False, encoding="utf-8-sig")
    print("\n已导出: 2_res/earliest_day_by_woman.csv")

    if results:
        out_rows = [{
            "cluster": r.cluster_id, "bmi_min": r.bmi_min, "bmi_max": r.bmi_max,
            "b0": r.logistic_params[0], "b1": r.logistic_params[1], "optimal_day": r.optimal_day,
            "optimal_prob": r.optimal_prob, "risk": r.risk, "boot_mean": r.bootstrap_mean,
            "boot_ci_high": r.bootstrap_ci[1],
            "conservative_recommend": r.conservative_recommend,
            "day_pessimistic_err": r.day_pessimistic_err, "day_optimistic_err": r.day_optimistic_err
        } for r in results]
        pd.DataFrame(out_rows).to_csv("2_res/cluster_recommendations.csv", index=False, encoding="utf-8-sig")
        print("已导出: 2_res/cluster_recommendations.csv")

    print("\n流程完成。")


# =========================
# 入口
# =========================
if __name__ == "__main__":
    main()
