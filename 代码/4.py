# -*- coding: utf-8 -*-

import os
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split, cross_val_score, KFold
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.multioutput import MultiOutputClassifier
from sklearn.metrics import (
    accuracy_score, classification_report, f1_score,
    hamming_loss, jaccard_score, roc_auc_score, average_precision_score,
    confusion_matrix, ConfusionMatrixDisplay, RocCurveDisplay, PrecisionRecallDisplay
)
from sklearn import tree
from sklearn.tree import DecisionTreeClassifier, export_text, plot_tree


# 设置字体以支持中文显示（根据运行环境可能需要调整）
plt.rcParams['font.sans-serif'] = ['SimHei']
plt.rcParams['axes.unicode_minus'] = False

# ---------- 配置 ----------
DATA_PATH = 'data/4_woman.xlsx'
OUT_DIR = '4_res'
N_TREES_TO_PLOT = 3   # 每个输出绘制前 N 棵弱树
N_SAMPLES_EXPLAIN = 5 # 从测试集中选择多少个样本做详尽可解释性输出
# -----------------------

os.makedirs(OUT_DIR, exist_ok=True)

try:
    # --------- 1. 加载与预处理 ----------
    if not os.path.exists(DATA_PATH):
        raise FileNotFoundError(f"错误: 文件 '{DATA_PATH}' 未找到。")

    df = pd.read_excel(DATA_PATH)

    target_col = '染色体的非整倍体'
    df[target_col] = df[target_col].fillna('Normal')

    df['T13'] = df[target_col].str.contains('T13', na=False).astype(int)
    df['T18'] = df[target_col].str.contains('T18', na=False).astype(int)
    df['T21'] = df[target_col].str.contains('T21', na=False).astype(int)

    features = [
        '年龄', '检测天数', '身高', '体重', '孕妇BMI', '原始读段数', '在参考基因组上比对的比例',
        '重复读段的比例', '唯一比对的读段数', 'GC含量', '13号染色体的Z值',
        '18号染色体的Z值', '21号染色体的Z值', 'X染色体的Z值', 'X染色体浓度',
        '13号染色体的GC含量', '18号染色体的GC含量', '21号染色体的GC含量',
        '被过滤掉读段数的比例', '怀孕次数', '生产次数'
    ]
    target = ['T13', 'T18', 'T21']

    X = df[features].copy()
    y = df[target].copy()

    for col in X.columns:
        if X[col].isnull().any():
            X[col] = X[col].fillna(X[col].median())

    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    # --------- 2. 训练模型 ----------
    gbr = GradientBoostingClassifier(n_estimators=100, learning_rate=0.1, max_depth=3, random_state=42)
    model = MultiOutputClassifier(gbr)
    model.fit(X_train, y_train)

    # --------- 3. 评估 ----------
    y_pred = model.predict(X_test)

    print("模型评估报告:")
    print("整体准确率:", accuracy_score(y_test, y_pred))
    print("宏平均F1:", f1_score(y_test, y_pred, average='macro'))
    print("微平均F1:", f1_score(y_test, y_pred, average='micro'))
    print("Hamming Loss:", hamming_loss(y_test, y_pred))
    print("Jaccard Score(微):", jaccard_score(y_test, y_pred, average='micro'))

    try:
        # 获取概率需要特殊处理
        y_prob = np.array([est.predict_proba(X_test) for est in model.estimators_])
        # y_prob 的形状是 (n_outputs, n_samples, n_classes), 我们需要 (n_samples, n_outputs) 的阳性概率
        y_prob_positive = np.array([y_prob[i, :, 1] for i in range(len(target))]).T
        
        print("ROC AUC(微):", roc_auc_score(y_test, y_prob_positive, average='micro'))
        print("PR AUC(微):", average_precision_score(y_test, y_prob_positive, average='micro'))
    except Exception as e:
        print(f"注意: 计算概率AUC时出现问题: {e}")


    print("\n分类报告 (逐个标签):")
    for i, label in enumerate(target):
        print(f"--- {label} 的分类报告 ---")
        print(classification_report(y_test.iloc[:, i], y_pred[:, i]))

    # --------- 4. 可视化评估 ----------
    for i, label in enumerate(target):
        cm = confusion_matrix(y_test.iloc[:, i], y_pred[:, i])
        disp = ConfusionMatrixDisplay(cm, display_labels=[0,1])
        disp.plot(cmap="Blues")
        plt.title(f"混淆矩阵 - {label}")
        plt.savefig(os.path.join(OUT_DIR, f"confusion_matrix_{label}.png"))
        plt.close()

        try:
            RocCurveDisplay.from_estimator(model.estimators_[i], X_test, y_test.iloc[:, i])
            plt.title(f"ROC曲线 - {label}")
            plt.savefig(os.path.join(OUT_DIR, f"roc_curve_{label}.png"))
            plt.close()

            PrecisionRecallDisplay.from_estimator(model.estimators_[i], X_test, y_test.iloc[:, i])
            plt.title(f"PR曲线 - {label}")
            plt.savefig(os.path.join(OUT_DIR, f"pr_curve_{label}.png"))
            plt.close()
        except Exception:
            pass

    # --------- 5. 交叉验证 ----------
    kf = KFold(n_splits=5, shuffle=True, random_state=42)
    cv_scores = cross_val_score(GradientBoostingClassifier(n_estimators=100, learning_rate=0.1, max_depth=3, random_state=42), X, y['T21'], cv=kf, scoring='f1')
    print("\n5折交叉验证(T21标签, F1得分):", cv_scores)
    print("平均F1:", np.mean(cv_scores), "方差:", np.var(cv_scores))

    # --------- 6. 单样本可解释性（将每棵树对样本的输出按 '使用到的特征' 分配贡献） ---------
    def explain_sample_for_output(estimator_gb, X_sample_df, features, out_label, sample_id=0):
        X_np = X_sample_df.values.reshape(1, -1)
        n_features = len(features)
        contributions = np.zeros(n_features, dtype=float)
        rules_lines = []
        estimators_array = getattr(estimator_gb, "estimators_", None)
        if estimators_array is None:
            return contributions, "（无法获取弱学习器）"

        n_trees = estimators_array.shape[0]
        for t in range(n_trees):
            try:
                tree_obj = estimators_array[t, 0]
            except IndexError:
                tree_obj = estimators_array[t]
            
            node_indicator = tree_obj.decision_path(X_np)
            node_index = node_indicator.indices
            leaf_id = tree_obj.apply(X_np)[0]
            leaf_value = tree_obj.tree_.value[leaf_id][0, 0]
            
            used_feature_indices = []
            for nid in node_index:
                feat = tree_obj.tree_.feature[nid]
                if feat >= 0:
                    used_feature_indices.append(feat)
                    threshold = tree_obj.tree_.threshold[nid]
                    sample_val = X_np[0, feat]
                    rules_lines.append(
                        f"树{t} 节点{nid}: 特征 '{features[feat]}' (值={sample_val:.4f}) {'<=' if sample_val <= threshold else '>'} {threshold:.4f}"
                    )
            
            if len(used_feature_indices) == 0:
                contributions[0] += leaf_value
            else:
                unique_feats = np.unique(used_feature_indices)
                per_feat = leaf_value / len(unique_feats)
                for fi in unique_feats:
                    contributions[fi] += per_feat

        lr = getattr(estimator_gb, 'learning_rate', 1.0)
        contributions = contributions * lr
        init_score = getattr(estimator_gb, 'init_', None)
        init_val = init_score.constant_[0][0] if init_score and hasattr(init_score, 'constant_') else 0.0

        rules_text = f"输出变量: {out_label}\n样本 ID: {sample_id}\n学习率: {lr}\n初始分数(init): {init_val}\n"
        rules_text += "------ 每棵弱树上样本路径说明 (部分) ------\n"
        rules_text += "\n".join(rules_lines[:100])
        rules_text += "\n------ 近似特征贡献（数值） ------\n"
        for fi, name in enumerate(features):
            rules_text += f"{name}: {contributions[fi]:.6f}\n"

        return contributions, rules_text

    X_test_reset = X_test.reset_index(drop=True)
    y_test_reset = y_test.reset_index(drop=True)

    n_to_explain = min(N_SAMPLES_EXPLAIN, X_test_reset.shape[0])
    for sample_idx in range(n_to_explain):
        sample_X = X_test_reset.iloc[sample_idx]
        sample_folder = os.path.join(OUT_DIR, f"sample_{sample_idx}")
        os.makedirs(sample_folder, exist_ok=True)
        
        info_txt = os.path.join(sample_folder, f"sample_{sample_idx}_info.txt")
        with open(info_txt, "w", encoding="utf-8") as f:
            f.write(f"样本 {sample_idx} 特征值:\n{sample_X.to_string()}\n\n")
            f.write(f"真实标签:\n{y_test_reset.iloc[sample_idx].to_string()}\n\n")
            pred_df = pd.Series(y_pred[sample_idx], index=target, name="预测标签")
            f.write(f"模型预测:\n{pred_df.to_string()}\n")

        for i, est in enumerate(model.estimators_):
            out_label = target[i]
            contribs, rules_text = explain_sample_for_output(est, sample_X, features, out_label, sample_id=sample_idx)

            sorted_idx = np.argsort(np.abs(contribs))
            plt.figure(figsize=(10, 8))
            plt.barh(np.array(features)[sorted_idx], contribs[sorted_idx])
            plt.title(f"样本 {sample_idx} 对 {out_label} 预测的近似特征贡献")
            plt.xlabel("近似贡献值 (已乘学习率)")
            plt.tight_layout()
            plot_path = os.path.join(sample_folder, f"sample_{sample_idx}_explanation_{out_label}_contribs.png")
            plt.savefig(plot_path)
            plt.close()

            rules_path = os.path.join(sample_folder, f"sample_{sample_idx}_explanation_{out_label}_rules.txt")
            with open(rules_path, "w", encoding="utf-8") as f:
                f.write(rules_text)

        print(f"已为测试样本 {sample_idx} 生成解释并保存在目录: {sample_folder}")

    # --------- 7. 保存模型 ----------
    model_filename = os.path.join(OUT_DIR, 'gradient_boosting_multi_output_model.joblib')
    joblib.dump(model, model_filename)
    print(f"\n模型已成功保存为 '{model_filename}'。")

    # --------- 8. 女胎异常判定方法 ----------
    print("\n开始生成女胎异常判定方法...")

    # 假设 '4_woman.xlsx' 文件已是女胎数据, 修复 KeyError: 'Y染色体浓度'
    # 直接使用加载的df, 不再进行筛选
    df_female = df.copy()

    # 将 'BMI' 改为 '孕妇BMI' 以匹配列名
    female_features = [
        '年龄', '孕妇BMI', '原始读段数', '在参考基因组上比对的比例',
        'GC含量', '13号染色体的Z值', '18号染色体的Z值', '21号染色体的Z值',
        'X染色体的Z值', 'X染色体浓度',
        '13号染色体的GC含量', '18号染色体的GC含量', '21号染色体的GC含量'
    ]
    
    # 确保所有需要的列都存在
    missing_cols = [col for col in female_features if col not in df_female.columns]
    if missing_cols:
        raise ValueError(f"女胎分析所需的列不存在: {missing_cols}")

    X_female = df_female[female_features].copy()
    
    # 对特征数据进行填充
    for col in X_female.columns:
        if X_female[col].isnull().any():
            X_female[col] = X_female[col].fillna(X_female[col].median())

    # 标签: 是否异常 (AB列: 染色体非整倍体)
    y_female = (df_female['染色体的非整倍体'] != 'Normal').astype(int)

    # 训练决策树
    clf = DecisionTreeClassifier(max_depth=4, random_state=42)
    clf.fit(X_female, y_female)

    # 输出规则文本
    rules_txt = export_text(clf, feature_names=female_features)
    with open(os.path.join(OUT_DIR, "female_abnormal_rules.txt"), "w", encoding="utf-8") as f:
        f.write(rules_txt)

    # 绘制判定方法的决策树图
    plt.figure(figsize=(20, 12))
    plot_tree(clf, feature_names=female_features, class_names=["正常", "异常"],
              filled=True, rounded=True, fontsize=8)
    plt.title("女胎异常判定方法 (决策树)")
    plt.savefig(os.path.join(OUT_DIR, "female_abnormal_tree.png"))
    plt.close()

    print("女胎异常判定方法已生成，规则保存在 female_abnormal_rules.txt，图保存在 female_abnormal_tree.png")


except FileNotFoundError as e:
    print(e)
except Exception as e:
    import traceback
    print(f"发生了意外错误: {e}")
    traceback.print_exc()

