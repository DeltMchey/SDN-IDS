import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd
from imblearn.over_sampling import SMOTE

print("正在加载公开 InSDN 数据集...")
df_normal = pd.read_csv('Normal_data.csv')
df_ovs = pd.read_csv('OVS.csv')
df_meta = pd.read_csv('metasploitable-2.csv')

# 合并公开 InSDN 基础数据集
df = pd.concat([df_normal, df_ovs, df_meta], ignore_index=True)

# 将字符串标签映射为二分类标签 (Normal -> 0, Attack -> 1)
df['Label'] = (df['Label'] != 'Normal').astype(int)

# 仅保留在线流统计可提取的 6 维核心特征及标签列
features_to_keep = [
    'Flow Duration',
    'Tot Fwd Pkts',
    'TotLen Fwd Pkts',
    'Flow Byts/s',
    'Flow Pkts/s',
    'Pkt Len Mean',
    'Label',
]
df = df[features_to_keep]

print("正在清理异常值 (Inf/NaN)...")
df.replace([np.inf, -np.inf], -1, inplace=True)
df.dropna(inplace=True)

y = df['Label']
X = df.drop(columns=['Label'])

# 保存特征列顺序，供 Flask AI 引擎加载推理使用
expected_columns = X.columns.tolist()
joblib.dump(expected_columns, 'expected_columns.pkl')

print("正在执行 SMOTE 样本平衡...")
smote = SMOTE(random_state=42)
X_res, y_res = smote.fit_resample(X, y)

print("正在训练 LightGBM 二分类模型...")
model = lgb.LGBMClassifier(
    boosting_type='gbdt',
    objective='binary',
    learning_rate=0.01,
    num_leaves=50,
    max_depth=5,
    n_estimators=500,
)
model.fit(X_res, y_res)

joblib.dump(model, 'lgbm_model.pkl')
print("模型训练完成，已保存 lgbm_model.pkl 与 expected_columns.pkl。")
