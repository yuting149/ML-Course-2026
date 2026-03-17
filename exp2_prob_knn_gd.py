import matplotlib.pyplot as plt
plt.rcParams["font.sans-serif"] = ["SimHei"]  # 用系统黑体显示中文
plt.rcParams["axes.unicode_minus"] = False    # 解决负号显示问题
# ============== 模块1：参数估计（MLE与MAP） ==============
import torch
import numpy as np
import matplotlib.pyplot as plt
from scipy.stats import beta

# 1. 构造0-1样本数据并计算MLE、MAP
data = torch.tensor([1.,1.,0.,1.,0.])
p_mle = torch.mean(data)
alpha = 2  # Beta先验参数α
beta_param = 2  # Beta先验参数β（避免与scipy的beta重名）
p_map = (torch.sum(data) + alpha - 1) / (len(data) + alpha + beta_param - 2)
# 打印结果
print("===== 模块1：MLE与MAP计算结果 =====")
print(f"MLE估计值 = {p_mle.item():.4f}")
print(f"MAP估计值 = {p_map.item():.4f}\n")

# 2. 可视化：似然、先验、后验曲线 + MLE/MAP标注
data_np = np.array([1,1,0,1,0])
N = len(data_np)
sum_x = np.sum(data_np)
p = np.linspace(0,1,100)  # 生成0-1的100个点
# 计算似然、先验、后验
likelihood = p**sum_x * (1-p)**(N - sum_x)
prior = beta.pdf(p, alpha, beta_param)
posterior = p**(sum_x + alpha -1) * (1-p)**(N - sum_x + beta_param -1)  # 后验=似然*先验
# 绘图
plt.figure(figsize=(8, 6))
plt.plot(p, likelihood, label="Likelihood（似然）", linewidth=2)
plt.plot(p, prior, label="Prior（Beta先验）", linewidth=2)
plt.plot(p, posterior, label="Posterior（后验）", linewidth=2)
plt.axvline(p_mle.item(), color='r', linestyle='--', label=f"MLE = {p_mle.item():.4f}")
plt.axvline(p_map.item(), color='g', linestyle='--', label=f"MAP = {p_map.item():.4f}")
plt.xlabel("参数p")
plt.ylabel("概率密度/似然值")
plt.title("MLE vs MAP（伯努利分布+Beta先验）")
plt.legend()
plt.grid(alpha=0.3)
plt.savefig("exp2_mle_map.png")  # 保存图片至仓库（用于实验报告）
plt.show()
# ============== 模块2：KNN分类 ==============
from sklearn.neighbors import KNeighborsClassifier

# 1. 构造二维样本数据
X = np.array([[1,2],[2,3],[3,3],[6,5],[7,7],[8,6]])  # 特征数据
y = np.array([0,0,0,1,1,1])  # 标签（0/1两类）

# 2. 生成网格数据（用于绘制分类边界）
xx, yy = np.meshgrid(np.linspace(0,10,200), np.linspace(0,10,200))
grid_data = np.c_[xx.ravel(), yy.ravel()]  # 转换为模型可识别的格式

# 3. 遍历不同K值，训练模型并绘制分类边界
for k in [1,3,5]:
    # 初始化并训练KNN模型
    knn_model = KNeighborsClassifier(n_neighbors=k)
    knn_model.fit(X, y)
    # 预测网格数据的标签，绘制分类边界
    Z = knn_model.predict(grid_data)
    Z = Z.reshape(xx.shape)
    # 绘图
    plt.figure(figsize=(6, 4))
    plt.contourf(xx, yy, Z, alpha=0.3, cmap="coolwarm")  # 分类背景
    plt.scatter(X[:,0], X[:,1], c=y, s=100, cmap="coolwarm", edgecolors="black")  # 样本点
    plt.xlabel("特征X1")
    plt.ylabel("特征X2")
    plt.title(f"KNN分类边界（K={k}）")
    plt.grid(alpha=0.3)
    plt.savefig(f"exp2_knn_k{k}.png")  # 保存每个K值的图片
    plt.show()

print("===== 模块2：KNN分类完成 =====")
print("已生成K=1、3、5的分类边界图片\n")
# ============== 模块3：梯度下降法（最小化二次函数） ==============
# 实验3.1：参数迭代更新，输出最终结果
print("===== 模块3：梯度下降法 =====")
x = torch.tensor([5.0], requires_grad=True)  # 初始化参数x，开启梯度追踪
lr = 0.1  # 学习率
epochs = 20  # 迭代次数
for i in range(epochs):
    y = x**2 + 2*x + 1  # 目标函数（损失函数）
    y.backward()  # 反向传播计算梯度
    with torch.no_grad():  # 关闭梯度追踪，更新参数
        x -= lr * x.grad
    x.grad.zero_()  # 梯度清零（必须操作，否则梯度累加）
# 打印最终参数和损失值
print(f"梯度下降20次后：最优参数x = {x.item():.4f}，损失值y = {y.item():.4f}\n")

# 实验3.2：可视化损失曲线（观察损失变化趋势）
loss_list = []
x = torch.tensor([5.0], requires_grad=True)
lr = 0.1
epochs = 20
for i in range(epochs):
    y = x**2 + 2*x + 1
    loss_list.append(y.item())  # 记录每次迭代的损失
    y.backward()
    with torch.no_grad():
        x -= lr * x.grad
    x.grad.zero_()
# 绘制损失曲线
plt.figure(figsize=(8, 4))
plt.plot(loss_list, marker='o', markersize=6, linewidth=2, color='blue')
plt.xlabel("迭代次数")
plt.ylabel("损失值y")
plt.title("梯度下降损失曲线（学习率lr=0.1）")
plt.grid(alpha=0.3)
plt.savefig("exp2_gd_loss_curve.png")
plt.show()

# 实验3.3：可视化优化路径（观察参数x的逼近过程）
x_vals = np.linspace(-5, 5, 100)
y_vals = x_vals**2 + 2*x_vals + 1  # 目标函数曲线
x_path = []  # 记录参数x的迭代路径
x = torch.tensor([5.0], requires_grad=True)
lr = 0.3  # 增大学习率，让路径更明显
epochs = 10
for i in range(epochs):
    y = x**2 + 2*x + 1
    x_path.append(x.item())  # 记录当前x值
    y.backward()
    with torch.no_grad():
        x -= lr * x.grad
    x.grad.zero_()
# 绘制优化路径
plt.figure(figsize=(8, 6))
plt.plot(x_vals, y_vals, linewidth=2, label="目标函数y=x²+2x+1")
plt.scatter(x_path, [xx**2 + 2*xx + 1 for xx in x_path], 
            color='red', s=80, label="参数优化路径")
plt.xlabel("参数x")
plt.ylabel("损失值y")
plt.title("梯度下降优化路径（学习率lr=0.3）")
plt.legend()
plt.grid(alpha=0.3)
plt.savefig("exp2_gd_optim_path.png")
plt.show()

print("===== 模块3：梯度下降法完成 =====")
print("已生成损失曲线和优化路径图片\n")