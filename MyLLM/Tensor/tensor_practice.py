import torch

print(torch.__version__)

print ("cuda是否可用",torch.cuda.is_available())
print("mps是否可用",torch.backends.mps.is_available())

x=torch.tensor([1,2,3,4,5])

print("first tensor",x)
# ==============================
# 任务2.1：创建零维张量
# ==============================

scalar = torch.tensor(10)

print("零维张量:", scalar)
print("张量形状:", scalar.shape)
print("张量维度:", scalar.ndim)

# ==============================
# 任务2.2：创建一维张量
# ==============================

vector = torch.tensor([1, 2, 3, 4, 5])

print("一维张量:", vector)
print("张量形状:", vector.shape)
print("张量维度:", vector.ndim)

# ==============================
# 任务2.3：创建二维张量
# ==============================

matrix = torch.tensor([
    [1, 2, 3],
    [4, 5, 6]
])

print("二维张量:", matrix)
print("张量形状:", matrix.shape)
print("张量维度:", matrix.ndim)

# ==============================
# 任务2.4：创建三维张量
# ==============================

tensor_3d = torch.tensor([
    [
        [1, 2, 3],
        [4, 5, 6]
    ],
    [
        [7, 8, 9],
        [10, 11, 12]
    ]
])

print("三维张量:", tensor_3d)
print("张量形状:", tensor_3d.shape)
print("张量维度:", tensor_3d.ndim)