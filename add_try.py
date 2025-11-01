import torch

# 创建需要梯度的张量
x = torch.tensor([2.0], requires_grad=True)
y = torch.tensor([3.0], requires_grad=True)

# 计算损失
z = x * y
loss = z.mean()

print(f"loss: {loss}")
print(f"loss.requires_grad: {loss.requires_grad}")  # True
print(f"loss.grad_fn: {loss.grad_fn}")  # 有梯度函数

# 使用 detach()
loss_detached = loss.detach()
print(f"loss_detached: {loss_detached}")
print(f"loss_detached.requires_grad: {loss_detached.requires_grad}")  # False
print(f"loss_detached.grad_fn: {loss_detached.grad_fn}")  # None