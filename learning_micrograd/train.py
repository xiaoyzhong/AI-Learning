import random

from mygrad.my_nn import MLP

random.seed(0)

# 1. 数据集
xs = [[0, 0], [0, 1], [1, 0], [1, 1]]
ys = [0, 1, 1, 0]

# 2. 创建模型
model = MLP(2, [4, 1])

lr = 0.1
epochs = 1000

# 3. 训练循环
for epoch in range(epochs):
    # 前向传播
    ypred = [model(x) for x in xs]

    # 计算损失
    loss = sum((yp - yt) ** 2 for yp, yt in zip(ypred, ys)) / len(ys)

    # 梯度清零
    model.zero_grad()

    # 反向传播
    loss.backward()

    # 更新参数
    for p in model.parameters():
        p.data -= lr * p.grad

    # 打印训练信息
    if epoch % 100 == 0:
        print(f"Epoch {epoch}, Loss: {loss.data:.6f}")

# 4. 测试训练结果
for x, y in zip(xs, ys):
    pred = model(x).data
    print(x, "真实值:", y, "预测值:", pred)
