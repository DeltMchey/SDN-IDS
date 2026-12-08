import warnings

import lightgbm as lgb
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.metrics import auc, classification_report, confusion_matrix, roc_curve
from sklearn.model_selection import train_test_split

warnings.filterwarnings('ignore')

# 图表样式设置（纯英文标签，避免中文字体依赖）
sns.set_context("notebook", font_scale=1.1)
sns.set_style("whitegrid")


def load_and_clean_data():
    """加载公开 InSDN CSV 数据集并进行特征清洗。"""
    print("[*] 正在加载公开 InSDN CSV 数据集...")

    try:
        df_normal = pd.read_csv('Normal_data.csv')
        df_ovs = pd.read_csv('OVS.csv')
        df_meta = pd.read_csv('metasploitable-2.csv')

        df = pd.concat([df_normal, df_ovs, df_meta], ignore_index=True)
        print(f"[*] 数据集合并完成，原始总样本数: {len(df)}")

        core_features = [
            'Flow Duration',
            'Tot Fwd Pkts',
            'TotLen Fwd Pkts',
            'Flow Byts/s',
            'Flow Pkts/s',
            'Pkt Len Mean',
            'Label',
        ]

        missing_cols = [col for col in core_features if col not in df.columns]
        if missing_cols:
            print(f"[!] 错误: CSV 数据集缺失必需列名: {missing_cols}")
            raise SystemExit(1)

        df = df[core_features]

        print("[*] 正在执行数据清洗 (剔除 Inf 和 NaN 值)...")
        df = df.replace([np.inf, -np.inf], np.nan)
        df = df.dropna()

        print("[*] 正在统一 Label 标签格式...")

        def standardize_label(x):
            val = str(x).strip().lower()
            if val in ('0', '0.0', 'normal', 'benign'):
                return 0
            return 1

        df['Label'] = df['Label'].apply(standardize_label)
        df = df.sample(frac=1, random_state=42).reset_index(drop=True)

        print(f"[*] 数据清洗完成，有效样本数: {len(df)}")
        print(f"    -> Normal (Label=0): {len(df[df['Label'] == 0])}")
        print(f"    -> Attack (Label=1): {len(df[df['Label'] == 1])}")

        return df

    except FileNotFoundError as e:
        print(f"[!] 找不到文件: {e.filename}")
        raise SystemExit(1)


def train_lightgbm_model(X_train, y_train, X_test, y_test):
    """训练离线评估用 LightGBM 模型并返回验证集预测结果。"""
    print("[*] 正在训练 LightGBM 评估模型...")
    train_data = lgb.Dataset(X_train, label=y_train)
    test_data = lgb.Dataset(X_test, label=y_test, reference=train_data)

    params = {
        'objective': 'binary',
        'metric': 'auc',
        'boosting_type': 'gbdt',
        'learning_rate': 0.05,
        'num_leaves': 31,
        'max_depth': -1,
        'feature_fraction': 0.8,
        'verbose': -1,
    }

    model = lgb.train(params, train_data, num_boost_round=100, valid_sets=[test_data])

    y_pred_prob = model.predict(X_test, num_iteration=model.best_iteration)
    y_pred_bin = (y_pred_prob > 0.5).astype(int)

    return model, y_pred_prob, y_pred_bin


def plot_feature_importance(model, feature_names):
    print("[*] 正在绘制特征重要性图...")
    importance = model.feature_importance(importance_type='gain')
    feat_imp = pd.DataFrame({'Feature': feature_names, 'Importance': importance})
    feat_imp = feat_imp.sort_values(by='Importance', ascending=False)

    plt.figure(figsize=(8, 5), dpi=300)
    sns.barplot(x='Importance', y='Feature', data=feat_imp, palette='viridis')

    plt.title('LightGBM Feature Importance (Gain)', fontsize=14, pad=15)
    plt.xlabel('Importance Score', fontsize=12)
    plt.ylabel('Flow Features', fontsize=12)

    plt.tight_layout()
    plt.savefig('fig1_feature_importance.png', bbox_inches='tight')
    plt.close()


def plot_confusion_matrix(y_true, y_pred):
    print("[*] 正在绘制混淆矩阵...")
    cm = confusion_matrix(y_true, y_pred)

    plt.figure(figsize=(6, 5), dpi=300)
    sns.heatmap(
        cm,
        annot=True,
        fmt='d',
        cmap='Blues',
        cbar=False,
        annot_kws={'size': 16},
        xticklabels=['Normal (0)', 'Attack (1)'],
        yticklabels=['Normal (0)', 'Attack (1)'],
    )

    plt.title('LightGBM Confusion Matrix', fontsize=14, pad=15)
    plt.xlabel('Predicted Class', fontsize=12)
    plt.ylabel('Actual Class', fontsize=12)

    plt.tight_layout()
    plt.savefig('fig2_confusion_matrix.png', bbox_inches='tight')
    plt.close()


def plot_roc_curve(y_true, y_pred_prob):
    print("[*] 正在绘制 ROC 曲线...")
    fpr, tpr, _ = roc_curve(y_true, y_pred_prob)
    roc_auc = auc(fpr, tpr)

    plt.figure(figsize=(6, 6), dpi=300)
    plt.plot(fpr, tpr, color='#d9534f', lw=2, label=f'LightGBM (AUC = {roc_auc:.4f})')
    plt.plot([0, 1], [0, 1], color='gray', lw=1.5, linestyle='--')

    plt.xlim([-0.02, 1.0])
    plt.ylim([0.0, 1.05])

    plt.xlabel('False Positive Rate (FPR)', fontsize=12)
    plt.ylabel('True Positive Rate (TPR)', fontsize=12)
    plt.title('Receiver Operating Characteristic (ROC) Curve', fontsize=14, pad=15)
    plt.legend(loc="lower right", frameon=True, fontsize=12)
    plt.grid(True, linestyle=':', alpha=0.6)

    plt.tight_layout()
    plt.savefig('fig3_roc_curve.png', bbox_inches='tight')
    plt.close()


if __name__ == "__main__":
    df = load_and_clean_data()
    X = df.drop('Label', axis=1)
    y = df['Label']
    feature_names = X.columns.tolist()

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    model, y_pred_prob, y_pred_bin = train_lightgbm_model(X_train, y_train, X_test, y_test)

    print("\n" + "=" * 40)
    print("Classification Report:")
    print("=" * 40)
    print(classification_report(y_test, y_pred_bin, target_names=['Normal (0)', 'Attack (1)']))

    plot_feature_importance(model, feature_names)
    plot_confusion_matrix(y_test, y_pred_bin)
    plot_roc_curve(y_test, y_pred_prob)

    print("[*] 评估与绘图完成，输出文件：")
    print("    -> fig1_feature_importance.png")
    print("    -> fig2_confusion_matrix.png")
    print("    -> fig3_roc_curve.png")
