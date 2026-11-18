import os
import numpy as np
import pandas as pd
from dataclasses import dataclass
from typing import List, Tuple, Dict, Optional
import warnings

import matplotlib.pyplot as plt
import seaborn as sns

import statsmodels.formula.api as smf
import statsmodels.api as sm

warnings.filterwarnings("ignore", category=UserWarning)

# =========================
# 参数区
# =========================
THRESHOLD = 0.04              # 达标阈值
PROB_MIN = 0.8               # 成本法要求的最低可接受概率
ALPHA_COST = 1.0              # 成本函数中 (1 - p(d)) 的权重
EARLY_DAY = 12 * 7            # 风险分界
LATE_DAY  = 27 * 7
RISK_WEIGHTS = {'early': 0, 'mid': 1, 'late': 3}

MAX_GROUPS = 6                # BMI 最多切成多少组
MIN_GROUP_SIZE = 25           # 每组最少样本(孕妇)数

SEARCH_DAY_MIN = 50           # 全局搜索下限(若数据更早自动覆盖)
SEARCH_DAY_MAX = 220          # 全局搜索上限(若数据更晚自动覆盖)

# =========================
# 数据类
# =========================
@dataclass
class GroupResult:
    group_id: int
    bmi_min: float
    bmi_max: float
    n_women: int
    logistic_b0: float
    logistic_b1: float
    method: str
    rec_day_cost: int
    prob_at_cost_day: float
    cost_value: float
    earliest_day_median: float
    earliest_day_iqr: float
    info_note: str
    day_pessimistic_err: Optional[int]   # 推荐日（当测量值系统性偏高时，即悲观情景）
    day_optimistic_err: Optional[int]  # 推荐日（当测量值系统性偏低时，即乐观情景）


# =========================
# 工具函数
# =========================
def risk_weight(day: int) -> int:
    if day <= EARLY_DAY:
        return RISK_WEIGHTS['early']
    elif day <= LATE_DAY:
        return RISK_WEIGHTS['mid']
    return RISK_WEIGHTS['late']

def logistic_predict(b0, b1, d):
    return 1.0 / (1.0 + np.exp(-(b0 + b1 * d)))

def linear_interpolate_threshold(days, values, threshold=THRESHOLD):
    days = np.array(days, dtype=float)
    values = np.array(values, dtype=float)
    if len(days) == 0:
        return np.nan
    idx = np.argsort(days)
    days, values = days[idx], values[idx]
    if values[0] >= threshold:
        return float(days[0])
    for i in range(len(days) - 1):
        v1, v2 = values[i], values[i+1]
        d1, d2 = days[i], days[i+1]
        if (v1 < threshold) and (v2 >= threshold) and (v2 > v1):
            frac = (threshold - v1) / (v2 - v1)
            return float(d1 + frac * (d2 - d1))
    return np.nan

def fit_logit_day(sub_df):
    # reached_binary ~ day
    # 注意：此函数需要一个名为 'reached_binary' 的列
    if 'reached_binary' not in sub_df.columns or sub_df['reached_binary'].nunique() < 2:
        return None, "single_class"
    try:
        model = smf.logit("reached_binary ~ day", data=sub_df).fit(disp=False)
        b0 = model.params.get("Intercept", model.params.get("const", model.params.iloc[0]))
        b1 = model.params['day']
        return (b0, b1), "logit"
    except Exception:
        try:
            glm = smf.glm("reached_binary ~ day", data=sub_df, family=sm.families.Binomial()).fit()
            b0 = glm.params.get("Intercept", glm.params.get("const", glm.params.iloc[0]))
            b1 = glm.params['day']
            return (b0, b1), "glm_binom"
        except Exception:
            return None, "fail"

def find_cost_optimal_day(b0, b1, day_min, day_max,
                          prob_min=PROB_MIN, alpha=ALPHA_COST):
    grid = np.arange(day_min, day_max + 1)
    probs = logistic_predict(b0, b1, grid)
    feasible = probs >= prob_min
    if not feasible.any():
        # 如果没有点满足最低概率要求，则返回概率最高的点
        idx = np.argmax(probs)
        # 成本在这种情况下无意义
        return int(grid[idx]), probs[idx], np.nan
    candidate_days = grid[feasible]
    candidate_probs = probs[feasible]
    costs = []
    for d, p in zip(candidate_days, candidate_probs):
        c = risk_weight(d) + alpha * (1 - p)
        costs.append(c)
    costs = np.array(costs)
    idx = np.argmin(costs)
    return int(candidate_days[idx]), float(candidate_probs[idx]), float(costs[idx])

# ===== 1D 监督式最优切分：按 earliest_day 最小化组内 SSE =====
def optimal_bmi_partition(bmi_vals, target_vals,
                          max_groups=MAX_GROUPS,
                          min_size=MIN_GROUP_SIZE):
    """
    bmi_vals: 一维数组 (每孕妇)
    target_vals: 对应的 earliest_day (可含 NaN，将只对非 NaN 参与 SSE)
    返回: (best_groups: List[(bmi_min,bmi_max)], assign_index: array group_id)
    """
    # 过滤掉 target_vals 为 NaN 的数据，因为它们不参与 SSE 计算
    valid_mask_init = ~np.isnan(target_vals)
    bmi_vals_valid = bmi_vals[valid_mask_init]
    target_vals_valid = target_vals[valid_mask_init]

    # 排序
    order = np.argsort(bmi_vals_valid)
    bmi_sorted = bmi_vals_valid[order]
    target_sorted = target_vals_valid[order]

    n = len(bmi_sorted)
    if n == 0:
        # 如果没有有效的目标值，则无法切分
        assign_full = np.zeros(len(bmi_vals), dtype=int)
        min_bmi_overall, max_bmi_overall = bmi_vals.min(), bmi_vals.max()
        return [(min_bmi_overall, max_bmi_overall)], assign_full,{}
        
    # 预计算 prefix for mean / SSE
    sum_pref = np.cumsum(np.insert(target_sorted, 0, 0))
    sumsq_pref = np.cumsum(np.insert(target_sorted**2, 0, 0))

    def interval_sse(l, r):
        # 区间 [l, r] (含) 的 SSE
        total = r - l + 1
        if total <= 1:
            return 0.0
        s = sum_pref[r+1] - sum_pref[l]
        ss = sumsq_pref[r+1] - sumsq_pref[l]
        mean_ = s / total
        return ss - 2*mean_*s + total*mean_**2

    # dp[k][j] = 前 j 个(索引0..j)切成 k 组的最小 SSE
    INF = 1e18
    dp = [[INF]*n for _ in range(max_groups+1)]
    prev = [[-1]*n for _ in range(max_groups+1)]

    # k=1
    for j in range(n):
        if (j+1) >= min_size:
            dp[1][j] = interval_sse(0, j)
            prev[1][j] = -1

    # k>1
    for k in range(2, max_groups+1):
        for j in range(n):
            # 最后一组至少 min_size, 前面 k-1 组至少 (k-1)*min_size
            min_i = max(0, (k-1)*min_size)
            for i in range(j - min_size, min_i - 2, -1):
                if i < 0: continue
                if dp[k-1][i] < INF:
                    cur_sse = dp[k-1][i] + interval_sse(i+1, j)
                    if cur_sse < dp[k][j]:
                        dp[k][j] = cur_sse
                        prev[k][j] = i

    # 选择 k: 用 BIC 风格
    n_valid = n
    best_score = INF
    best_k = None
    bic_scores: Dict[int, float] = {}
    
    for k in range(1, max_groups+1):
        final_sse = dp[k][n-1]
        if final_sse >= INF/10:
            continue
        if n_valid > k and final_sse > 1e-9: # 避免 log(0)
            bic = n_valid * np.log(final_sse / n_valid) + k * np.log(n_valid)
        else:
            bic = final_sse 
            
        bic_scores[k] = bic # 存储分数
        if bic < best_score:
            best_score = bic
            best_k = k

    if best_k is None or dp[best_k][n-1] >= INF/10:
        best_k = 1

    # 回溯
    cuts = []
    cur_end = n-1
    for k in range(best_k, 0, -1):
        start_prev = prev[k][cur_end]
        start_idx = start_prev + 1
        cuts.append((start_idx, cur_end))
        cur_end = start_prev
    cuts.reverse()

    groups = []
    assign = np.zeros(n, dtype=int)
    for gid, (l, r) in enumerate(cuts):
        groups.append((bmi_sorted[l], bmi_sorted[r]))
        assign[l:r+1] = gid

    # 还原原始顺序
    assign_valid = np.zeros_like(bmi_vals_valid, dtype=int)
    assign_valid[order] = assign
    
    # 将分组结果映射回包含 NaN 的完整数据集
    assign_full = np.full(len(bmi_vals), -1, dtype=int)
    assign_full[valid_mask_init] = assign_valid
    
    # 对未分组的(earliest_day为NaN)进行近邻分配
    if np.any(assign_full == -1):
        from scipy.interpolate import interp1d
        
        valid_indices = np.where(valid_mask_init)[0]
        # 使用插值找到最近的分组
        f = interp1d(valid_indices, assign_valid, kind='nearest', bounds_error=False, fill_value="extrapolate")
        all_indices = np.arange(len(bmi_vals))
        assign_full = f(all_indices).astype(int)

    return groups, assign_full,bic_scores


# =========================
# 主流程
# =========================
def main():
    data_file = "data/3_man.xlsx"
    if not os.path.exists(data_file):
        if not os.path.exists("data"):
            os.makedirs("data")
        print("未找到 data/3_man.xlsx，正在创建一个用于演示的虚拟文件...")
        dummy_data = {
            '身高': np.random.uniform(155, 175, 500),
            '体重': np.random.uniform(45, 90, 500),
            '年龄': np.random.randint(20, 40, 500),
            '孕周天数': np.random.randint(50, 200, 500),
            'BMI': lambda x: x['体重'] / (x['身高']/100)**2,
            'Y浓度': np.random.rand(500) * 0.1
        }
        pd.DataFrame(dummy_data).to_excel(data_file, index=False)
        print(f"已创建虚拟数据文件: {data_file}")


    if not os.path.exists("3_res"):
        os.makedirs("3_res")

    df = pd.read_excel(data_file)

    # 简单 rename
    rename_map = {}
    for c in df.columns:
        if "身高" in c: rename_map[c] = "height"
        if "体重" in c: rename_map[c] = "weight"
        if "年龄" in c: rename_map[c] = "age"
        if ("检测" in c and "天" in c) or ("孕周" in c):
            rename_map[c] = "day"
        if "BMI" in c.upper(): rename_map[c] = "bmi"
        if ("Y" in c and "浓度" in c): rename_map[c] = "y_frac"
    df = df.rename(columns=rename_map)

    needed = ["bmi", "day", "y_frac"]
    for col in needed:
        if col not in df.columns:
            # 动态计算BMI
            if col == 'bmi' and 'height' in df.columns and 'weight' in df.columns:
                df['bmi'] = df['weight'] / (df['height']/100)**2
                print("自动计算 BMI 列。")
            else:
                 raise ValueError(f"缺少必要列: {col}")

    df = df.dropna(subset=needed)
    df = df[(df["y_frac"] >= 0) & (df["y_frac"] <= 1)]
    df = df[df["day"] > 0]

    # 构造 woman_id
    id_cols = ["bmi", "height", "weight", "age"]
    existing_id_cols = [c for c in id_cols if c in df.columns]
    df["woman_id"] = df[existing_id_cols].round(5).astype(str).agg('_'.join, axis=1)

    df["reached_binary"] = (df["y_frac"] >= THRESHOLD).astype(int)

    # --- 估计技术重复测量误差 ---
    rep_std = []
    for (wid, day), sub_rep in df.groupby(["woman_id", "day"]):
        if len(sub_rep) >= 2:
            s = sub_rep["y_frac"].std()
            if not np.isnan(s):
                rep_std.append(s)
    tech_sigma = np.median(rep_std) if rep_std else 0.0
    print(f"\n技术重复中位标准差 (sigma)，作为检测误差的估计 = {tech_sigma:.5f}")


    # 计算每孕妇 earliest_day
    woman_rows = []
    for wid, sub in df.groupby("woman_id"):
        days = sub["day"].values
        vals = sub["y_frac"].values
        earliest = linear_interpolate_threshold(days, vals)
        # 确保从子数据框中获取唯一的bmi值
        woman_rows.append({
            "woman_id": wid,
            "bmi": sub["bmi"].iloc[0],
            "earliest_day": earliest
        })
    df_woman = pd.DataFrame(woman_rows)

    print("\n孕妇级 earliest_day 描述：")
    print(df_woman["earliest_day"].describe())

    # ========== 监督式 BMI 切分 ==========
    groups, assign ,bic_scores= optimal_bmi_partition(
        df_woman["bmi"].values,
        df_woman["earliest_day"].values,
        max_groups=MAX_GROUPS,
        min_size=MIN_GROUP_SIZE
    )
    df_woman["group"] = assign
    
    if bic_scores:
        best_k_bic = min(bic_scores, key=bic_scores.get)
        print(f"\n监督式分组的BIC分数: {bic_scores}")
        print(f"根据BIC准则，选择的最佳分组数 K = {best_k_bic}")
        
        plt.rcParams['font.sans-serif'] = ['SimHei']
        plt.figure(figsize=(8, 5))
        ks = list(bic_scores.keys())
        scores = list(bic_scores.values())
        plt.plot(ks, scores, marker='o', linestyle='-')
        plt.axvline(best_k_bic, color='red', linestyle='--', label=f'最佳 K = {best_k_bic} (BIC分数最低)')
        plt.xlabel("分组数量 K", fontsize=12)
        plt.ylabel("BIC 分数 (越低越好)", fontsize=12)
        plt.title("监督式分组的最佳 K 值选择 (BIC准则)", fontsize=14)
        plt.xticks(ks)
        plt.legend()
        plt.grid(True)
        plt.tight_layout()
        plt.savefig("3_res/supervised_k_selection_bic.png")
        plt.close()
        print("已保存: 3_res/supervised_k_selection_bic.png")

    # ========== 创建连续的BMI区间 ==========
    print("\n监督式切分得到的原始(非连续)BMI分组：")
    for gid, (bmin, bmax) in enumerate(groups):
        print(f"  组 {gid}: BMI ∈ [{bmin:.2f}, {bmax:.2f}]")

    continuous_groups = [list(g) for g in groups] # 转为列表
    for i in range(len(continuous_groups) - 1):
        midpoint = (continuous_groups[i][1] + continuous_groups[i+1][0]) / 2.0
        continuous_groups[i][1] = midpoint
        continuous_groups[i+1][0] = midpoint
    # 转回元组列表
    continuous_groups = [tuple(g) for g in continuous_groups]

    print("\n修正后连续的BMI分组区间：")
    for gid, (bmin, bmax) in enumerate(continuous_groups):
        subset = df_woman[df_woman["group"] == gid]
        print(f"  组 {gid}: BMI ∈ [{bmin:.2f}, {bmax:.2f}] (人数={len(subset)})  earliest_day中位数={subset['earliest_day'].median():.1f}")


    # 写回行级数据
    df = df.merge(df_woman[["woman_id", "group"]], on="woman_id", how="left")

    # 全局 day 搜索范围
    global_min_day = max(SEARCH_DAY_MIN, int(df["day"].min()))
    global_max_day = min(SEARCH_DAY_MAX, int(df["day"].max()))

    results: List[GroupResult] = []

    # ========== 使用 continuous_groups 进行迭代 ==========
    for gid, (bmin, bmax) in enumerate(continuous_groups):
        sub = df[df["group"] == gid].copy()
        info_note = ""
        if sub.empty:
            continue

        # --- 一般情景 ---
        model_params, method = fit_logit_day(sub)
        print(f"  - [误差分析] 正在为组 {gid} 运行...")
        print(f"    组 {gid} [一般情景] 达标状态分布: \n{sub['reached_binary'].value_counts().to_string()}")

        if model_params is None:
            if method == "single_class":
                uniq = sub["reached_binary"].iloc[0]
                rec_day_cost = int(np.median(sub["day"]) + 14) if uniq == 0 else int(sub["day"].min())
                prob_at_cost = 0.0 if uniq == 0 else 1.0
                info_note = "单类全0" if uniq == 0 else "单类全1"
                cost_val = np.nan
                b0 = b1 = np.nan
            else:
                info_note = "拟合失败"
                continue
        else:
            b0, b1 = model_params
            rec_day_cost, prob_at_cost, cost_val = find_cost_optimal_day(
                b0, b1, global_min_day, global_max_day,
                prob_min=PROB_MIN, alpha=ALPHA_COST
            )
        
        # --- 检测误差影响分析 (三情景法) ---
        day_pessimistic_err, day_optimistic_err = None, None
        
        # --- 悲观情景: y_frac 被高估 (y_true = y_obs - sigma) ---
        sub_low = sub.copy()
        sub_low["y_frac_shifted"] = np.clip(sub_low["y_frac"] - tech_sigma, 0, 1)
        sub_low["reached_binary"] = (sub_low["y_frac_shifted"] >= THRESHOLD).astype(int)
        print(f"    组 {gid} [悲观情景] 达标状态分布: \n{sub_low['reached_binary'].value_counts().to_string()}")
        
        params_low, _ = fit_logit_day(sub_low)
        if params_low:
            b0_low, b1_low = params_low
            day_pessimistic_err, _, _ = find_cost_optimal_day(b0_low, b1_low, global_min_day, global_max_day, PROB_MIN, ALPHA_COST)
            
        # --- 乐观情景: y_frac 被低估 (y_true = y_obs + sigma) ---
        sub_high = sub.copy()
        sub_high["y_frac_shifted"] = np.clip(sub_high["y_frac"] + tech_sigma, 0, 1)
        sub_high["reached_binary"] = (sub_high["y_frac_shifted"] >= THRESHOLD).astype(int)
        print(f"    组 {gid} [乐观情景] 达标状态分布: \n{sub_high['reached_binary'].value_counts().to_string()}")
        
        params_high, _ = fit_logit_day(sub_high)
        if params_high:
            b0_high, b1_high = params_high
            day_optimistic_err, _, _ = find_cost_optimal_day(b0_high, b1_high, global_min_day, global_max_day, PROB_MIN, ALPHA_COST)

        # earliest_day 描述
        ed_sub = df_woman[df_woman["group"] == gid]["earliest_day"]
        earliest_med = ed_sub.median()
        earliest_iqr = ed_sub.quantile(0.75) - ed_sub.quantile(0.25)

        results.append(
            GroupResult(
                group_id=gid,
                bmi_min=bmin,
                bmi_max=bmax,
                n_women=len(ed_sub),
                logistic_b0=b0,
                logistic_b1=b1,
                method=method,
                rec_day_cost=rec_day_cost,
                prob_at_cost_day=prob_at_cost,
                cost_value=cost_val,
                earliest_day_median=earliest_med,
                earliest_day_iqr=earliest_iqr,
                info_note=info_note,
                day_pessimistic_err=day_pessimistic_err,
                day_optimistic_err=day_optimistic_err
            )
        )

    # 输出结果
    print("\n===== 分组结果与推荐时点（监督式 BMI 切分）=====")
    for r in results:
        print(f"组 {r.group_id} | BMI [{r.bmi_min:.2f}, {r.bmi_max:.2f}] (n={r.n_women})  earliest_day中位数={r.earliest_day_median:.1f} IQR={r.earliest_day_iqr:.1f}")
        if r.method in ["logit", "glm_binom"]:
            print(f"  Logit: p = sigmoid({r.logistic_b0:.4f} + {r.logistic_b1:.4f} * day)")
            print(f"  成本最优法推荐: day = {r.rec_day_cost} (p={r.prob_at_cost_day:.3f}) cost={r.cost_value:.3f}")
        else:
            print(f"  无可用Logit ({r.info_note}) 经验推荐 day = {r.rec_day_cost}")
        
        # --- 输出误差分析结果 ---
        day_low_str = str(r.day_pessimistic_err) if r.day_pessimistic_err is not None else "N/A"
        day_high_str = str(r.day_optimistic_err) if r.day_optimistic_err is not None else "N/A"
        print(f"  检测误差影响分析:")
        print(f"    - 悲观情景 (浓度被高估): 推荐日变为 {day_low_str} 天")
        print(f"    - 乐观情景 (浓度被低估): 推荐日变为 {day_high_str} 天")
        print("-"*70)

    # 保存结果
    out_rows = []
    for r in results:
        out_rows.append({
            "group": r.group_id,
            "bmi_min": r.bmi_min,
            "bmi_max": r.bmi_max,
            "n_women": r.n_women,
            "b0": r.logistic_b0,
            "b1": r.logistic_b1,
            "method": r.method,
            "cost_method_day": r.rec_day_cost,
            "cost_method_p": r.prob_at_cost_day,
            "cost_value": r.cost_value,
            "earliest_day_median": r.earliest_day_median,
            "earliest_day_iqr": r.earliest_day_iqr,
            "note": r.info_note,
            "day_pessimistic_err": r.day_pessimistic_err,
            "day_optimistic_err": r.day_optimistic_err
        })
    pd.DataFrame(out_rows).to_csv("3_res/supervised_bmi_groups_results.csv",
                                  index=False, encoding="utf-8-sig")
    df_woman.to_csv("3_res/woman_earliest_with_groups.csv",
                    index=False, encoding="utf-8-sig")
    print("\n已导出 3_res/supervised_bmi_groups_results.csv 与 woman_earliest_with_groups.csv")

    # 可视化
    sns.set(style="whitegrid", font_scale=1.0)
    plt.rcParams['font.sans-serif'] = ['SimHei']
    plt.rcParams['axes.unicode_minus'] = False
    
    plt.figure(figsize=(8,5))
    sns.scatterplot(data=df_woman, x="bmi", y="earliest_day", hue="group", palette="tab10")
    plt.axhline(EARLY_DAY, color='green', ls='--')
    plt.axhline(LATE_DAY, color='red', ls='--')
    plt.xlabel("BMI")
    plt.ylabel("earliest_day")
    plt.title("监督式 BMI 切分与 earliest_day")
    plt.tight_layout()
    plt.savefig("3_res/supervised_scatter.png")
    plt.close()
    print("已保存: 3_res/supervised_scatter.png")


    # 概率曲线
    plt.figure(figsize=(10,6))
    x_grid = np.linspace(global_min_day, global_max_day, 300)
    for r in results:
        if r.method in ["logit","glm_binom"] and not np.isnan(r.logistic_b0):
            probs = logistic_predict(r.logistic_b0, r.logistic_b1, x_grid)
            plt.plot(x_grid, probs, label=f"组{r.group_id} BMI[{r.bmi_min:.1f},{r.bmi_max:.1f}]")
            plt.scatter([r.rec_day_cost],[r.prob_at_cost_day], marker='o', s=80, facecolors='none', label=f'组{r.group_id} 成本最优点', edgecolors='red')
    
    plt.axhline(PROB_MIN, color='yellow', ls='--', label=f"成本法最低概率 {PROB_MIN}")
    plt.xlabel("day")
    plt.ylabel("P(reached)")
    
    # 创建一个干净的图例
    handles, labels = plt.gca().get_legend_handles_labels()
    by_label = dict(zip(labels, handles))
    plt.legend(by_label.values(), by_label.keys())

    plt.title("各 BMI 组 Logistic 曲线与成本最优点")
    plt.tight_layout()
    plt.savefig("3_res/supervised_logistic_curves.png")
    plt.close()
    print("已保存: 3_res/supervised_logistic_curves.png")

 # 敏感性分析可视化
    if results and tech_sigma > 0:
        plot_rows = []
        for r in results:
            # 确保所有值都不为None，若为None则使用optimal_day作为默认值
            # 这里的 r.optimal_day 应该对应 r.rec_day_cost
            optimal_day_val = r.rec_day_cost if r.rec_day_cost is not None else np.nan
            pessimistic = r.day_pessimistic_err if r.day_pessimistic_err is not None else optimal_day_val
            optimistic = r.day_optimistic_err if r.day_optimistic_err is not None else optimal_day_val
            
            # 只有当optimal_day_val不是nan且pessimistic和optimistic也不是nan时才添加到plot_rows
            if not np.isnan(optimal_day_val) and not np.isnan(pessimistic) and not np.isnan(optimistic):
                plot_rows.append({
                    "group_label": f"组 {r.group_id}\nBMI [{r.bmi_min:.1f}, {r.bmi_max:.1f}]",
                    "optimal_day": optimal_day_val,
                    "day_pessimistic_err": pessimistic,
                    "day_optimistic_err": optimistic
                })

        if plot_rows:
            df_plot = pd.DataFrame(plot_rows)

            # 误差条
            # 确保这些是浮点数，以避免numpy警告
            yerr = np.array([
                df_plot["optimal_day"] - df_plot["day_optimistic_err"],
                df_plot["day_pessimistic_err"] - df_plot["optimal_day"]
            ], dtype=float)

            plt.figure(figsize=(10, 6))

            # 创建渐变背景
            y_min_overall = 70 # 纵轴起始点设置为70天
            # 确保所有潜在的y值都考虑在内，包括optimal_day，以及optimistic和pessimistic的边界
            y_max_overall = max(df_plot["day_pessimistic_err"].max(), df_plot["optimal_day"].max()) * 1.05
            
            # 使用 ax.axhspan 创建渐变背景
            num_grad_steps = 256
            
            ax = plt.gca() # 获取当前轴
            for i in range(num_grad_steps - 1):
                color_val = i / (num_grad_steps - 1)
                # 从浅绿到深绿
                facecolor_alpha = plt.cm.Greens(color_val) 
                # 设置透明度，如果需要
                facecolor_alpha = (facecolor_alpha[0], facecolor_alpha[1], facecolor_alpha[2], 0.5) 

                ax.axhspan(y_min_overall + (y_max_overall - y_min_overall) * (i / num_grad_steps), 
                           y_min_overall + (y_max_overall - y_min_overall) * ((i + 1) / num_grad_steps), 
                           facecolor=facecolor_alpha, zorder=0)


            plt.errorbar(x=df_plot["group_label"], y=df_plot["optimal_day"], yerr=yerr,
                        fmt='o', color='black', ecolor='gray',
                        elinewidth=5, capsize=5, label="误差影响区间", zorder=4) # 加粗 elinewidth=5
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
            plt.savefig("3_res/sensitivity_analysis_plot.png")
            plt.close()
            print("已保存: 3_res/sensitivity_analysis_plot.png")

if __name__ == "__main__":
    main()