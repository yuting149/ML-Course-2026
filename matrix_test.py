import torch

# 定义两个矩阵
a = torch.tensor([[1, 2], [3, 4]])
b = torch.tensor([[5, 6], [7, 8]])

# 矩阵乘法
c = torch.matmul(a, b)
print("矩阵 A:")
print(a)
print("矩阵 B:")
print(b)
print("矩阵 A × B 的结果:")
print(c)