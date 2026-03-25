# ============== 模块1：数据读取与基础检查 ==============
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
plt.rcParams["font.sans-serif"] = ["SimHei"]
plt.rcParams["axes.unicode_minus"] = False

# 🔥 这行是终极修复版，专门适配你的数据格式 🔥
df = pd.read_csv("smart_agri_tomato_timeseries_raw.xls", sep=",", encoding="utf-8")

print("===== 模块1：数据基础信息 =====")
print(f"数据集行列数：{df.shape}")
print("\n数据前5行：")
print(df.head())
print("\n数据字段与数据类型：")
print(df.info())

missing_counts = df.isnull().sum()
print("\n各字段缺失值数量：")
print(missing_counts)
print("\n实验预测目标字段：yield_next_24h（未来24小时产量）")
# ============== 模块2：EDA探索性数据分析 ==============
print("\n===== 模块2：EDA可视化分析 =====")
missing_counts = df.isnull().sum()
plt.figure(figsize=(8,4))
missing_counts.plot(kind="bar")
plt.title("各字段缺失值数量统计")
plt.ylabel("缺失值数量")
plt.xlabel("字段名")
plt.grid(axis="y", alpha=0.3)
plt.tight_layout()
plt.show()

numeric_cols = [
    "temp","humidity","light","co2","irrigation","fertilizer_ec",
    "ph","canopy_temp","temp_24h_mean","light_24h_sum",
    "co2_24h_mean","irrigation_24h_sum","growth_index",
    "yield_now","yield_next_24h"
]
df[numeric_cols].hist(figsize=(14,10), bins=20)
plt.suptitle("所有数值特征分布直方图", fontsize=16)
plt.tight_layout()
plt.show()

corr = df[numeric_cols].corr()
plt.figure(figsize=(10,8))
plt.imshow(corr, cmap="coolwarm", interpolation="nearest")
plt.colorbar(label="相关系数")
plt.xticks(range(len(corr.columns)), corr.columns, rotation=45, ha="right")
plt.yticks(range(len(corr.columns)), corr.columns)
plt.title("数值特征相关性矩阵热力图")
plt.tight_layout()
plt.show()

fig, axes = plt.subplots(2,2,figsize=(10,8))
axes[0,0].scatter(df["temp"], df["yield_next_24h"], alpha=0.5)
axes[0,0].set_title("温度 vs 未来24小时产量")
axes[0,0].set_xlabel("温度")
axes[0,0].set_ylabel("未来24小时产量")
axes[0,1].scatter(df["light"], df["yield_next_24h"], alpha=0.5)
axes[0,1].set_title("光照强度 vs 未来24小时产量")
axes[0,1].set_xlabel("光照强度")
axes[0,1].set_ylabel("未来24小时产量")
axes[1,0].scatter(df["co2"], df["yield_next_24h"], alpha=0.5)
axes[1,0].set_title("CO2浓度 vs 未来24小时产量")
axes[1,0].set_xlabel("CO2浓度")
axes[1,0].set_ylabel("未来24小时产量")
axes[1,1].scatter(df["growth_index"], df["yield_next_24h"], alpha=0.5)
axes[1,1].set_title("生长指数 vs 未来24小时产量")
axes[1,1].set_xlabel("生长指数")
axes[1,1].set_ylabel("未来24小时产量")
plt.tight_layout()
plt.show()

gh1 = df[df["greenhouse_id"]==1].sort_values("timestamp")
plt.figure(figsize=(12,4))
plt.plot(gh1["timestamp"][:200], gh1["temp"][:200], label="温度")
plt.plot(gh1["timestamp"][:200], gh1["humidity"][:200], label="湿度")
plt.legend(loc="best")
plt.title("1号温室 温度&湿度 时序变化趋势（前200个样本）")
plt.xlabel("采集时间")
plt.ylabel("数值")
plt.xticks(rotation=45)
plt.tight_layout()
plt.show()

# ============== 模块3：预处理与Pipeline构建 ==============
print("\n===== 模块3：数据预处理与Pipeline =====")
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder

X = df.drop(columns=["yield_next_24h", "timestamp"])
y = df["yield_next_24h"]

numeric_features = [
    "temp","humidity","light","co2","irrigation","fertilizer_ec",
    "ph","canopy_temp","temp_24h_mean","light_24h_sum",
    "co2_24h_mean","irrigation_24h_sum","growth_index","yield_now"
]
categorical_features = ["greenhouse_id"]

numeric_transformer = Pipeline([
    ("imputer", SimpleImputer(strategy="mean")),
    ("scaler", StandardScaler())
])

categorical_transformer = Pipeline([
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("onehot", OneHotEncoder(handle_unknown="ignore"))
])

preprocessor = ColumnTransformer([
    ("num", numeric_transformer, numeric_features),
    ("cat", categorical_transformer, categorical_features)
])

print("预处理Pipeline构建完成！")
print(f"数值特征列表：{numeric_features}")
print(f"类别特征列表：{categorical_features}")

# ============== 模块4：防数据泄漏（时间序列切分） ==============
print("\n===== 模块4：防数据泄漏 - 时间序列数据切分 =====")
df = df.sort_values("timestamp").reset_index(drop=True)
X = df.drop(columns=["yield_next_24h", "timestamp"])
y = df["yield_next_24h"]

split_idx = int(len(df)*0.8)
X_train = X.iloc[:split_idx].copy()
X_test = X.iloc[split_idx:].copy()
y_train = y.iloc[:split_idx].copy()
y_test = y.iloc[split_idx:].copy()

X_train_processed = preprocessor.fit_transform(X_train)
X_test_processed = preprocessor.transform(X_test)

print(f"训练集特征形状：{X_train_processed.shape}")
print(f"测试集特征形状：{X_test_processed.shape}")
print(f"训练集目标形状：{y_train.shape}")
print(f"测试集目标形状：{y_test.shape}")
print("时间序列数据切分完成，无数据泄漏！")

# ============== 模块5：线性回归 - 手写梯度下降（GD）实现 ==============
print("\n===== 模块5：手写梯度下降实现线性回归 =====")
from sklearn.metrics import mean_squared_error, r2_score

X_train_gd = X_train_processed.toarray() if hasattr(X_train_processed, "toarray") else X_train_processed
X_test_gd = X_test_processed.toarray() if hasattr(X_test_processed, "toarray") else X_test_processed

X_train_b = np.c_[np.ones((X_train_gd.shape[0], 1)), X_train_gd]
X_test_b = np.c_[np.ones((X_test_gd.shape[0], 1)), X_test_gd]

y_train_np = y_train.values.reshape(-1, 1)
y_test_np = y_test.values.reshape(-1, 1)

theta = np.zeros((X_train_b.shape[1], 1))
lr = 0.01
epochs = 500
loss_history = []

for epoch in range(epochs):
    y_pred = X_train_b @ theta
    error = y_pred - y_train_np
    loss = np.mean(error ** 2)
    loss_history.append(loss)
    grad = (2 / X_train_b.shape[0]) * X_train_b.T @ error
    theta = theta - lr * grad

plt.figure(figsize=(8,4))
plt.plot(loss_history, color="blue")
plt.title("手写梯度下降 损失曲线（MSE）")
plt.xlabel("迭代次数（Epoch）")
plt.ylabel("均方误差（MSE Loss）")
plt.grid(alpha=0.3)
plt.tight_layout()
plt.show()

y_test_pred_gd = X_test_b @ theta
mse_gd = mean_squared_error(y_test_np, y_test_pred_gd)
r2_gd = r2_score(y_test_np, y_test_pred_gd)
print("手写GD线性回归 测试集评估结果：")
print(f"均方误差（MSE）= {mse_gd:.4f}")
print(f"决定系数（R²）= {r2_gd:.4f}")
print(f"模型最终参数θ（含偏置项）形状：{theta.shape}")

# ============== 模块6：sklearn线性回归对照模型 ==============
print("\n===== 模块6：sklearn线性回归对照模型 =====")
from sklearn.linear_model import LinearRegression

model_sklearn = Pipeline([
    ("preprocessor", preprocessor),
    ("regressor", LinearRegression())
])

model_sklearn.fit(X_train, y_train)
y_test_pred_sklearn = model_sklearn.predict(X_test)

mse_sklearn = mean_squared_error(y_test, y_test_pred_sklearn)
r2_sklearn = r2_score(y_test, y_test_pred_sklearn)
print("sklearn线性回归 测试集评估结果：")
print(f"均方误差（MSE）= {mse_sklearn:.4f}")
print(f"决定系数（R²）= {r2_sklearn:.4f}")

print("\n===== 手写GD vs sklearn 结果对比 =====")
print(f"手写GD - MSE：{mse_gd:.4f}，R²：{r2_gd:.4f}")
print(f"sklearn - MSE：{mse_sklearn:.4f}，R²：{r2_sklearn:.4f}")

# ============== 模块7：残差分析（模型诊断） ==============
print("\n===== 模块7：残差分析 - 模型诊断 =====")
residuals = y_test - y_test_pred_sklearn

plt.figure(figsize=(8,4))
plt.scatter(y_test_pred_sklearn, residuals, alpha=0.7, color="blue")
plt.axhline(0, color="red", linestyle="--", linewidth=2)
plt.title("残差散点图（预测值 vs 残差）")
plt.xlabel("预测产量（Predicted Yield）")
plt.ylabel("残差（Residual = 真实值 - 预测值）")
plt.grid(alpha=0.3)
plt.tight_layout()
plt.show()

plt.figure(figsize=(8,4))
plt.hist(residuals, bins=20, edgecolor="black", alpha=0.7)
plt.title("残差分布直方图")
plt.xlabel("残差（Residual）")
plt.ylabel("频次（Frequency）")
plt.grid(alpha=0.3)
plt.tight_layout()
plt.show()

plt.figure(figsize=(8,4))
plt.scatter(y_test, y_test_pred_sklearn, alpha=0.7, color="green")
plt.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], "r--", linewidth=2)
plt.title("真实值 vs 预测值散点图")
plt.xlabel("真实产量（True Yield）")
plt.ylabel("预测产量（Predicted Yield）")
plt.grid(alpha=0.3)
plt.tight_layout()
plt.show()

print("残差分析完成，模型诊断图表已生成！")