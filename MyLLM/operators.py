x=10
weight=0.8
bias=0.5
target=10 #真实值
target_loss=0.0000001

print("Target value (target):", target)
y = weight * x + bias
print("Predicted value (y):", y)
error=y-target
loss=0.5*error**2
print("Error:", error)
print("Loss:", loss)
gradient_weight=error*x
gradient_bias=error
print("Gradient with respect to weight:", gradient_weight)
print("Gradient with respect to bias:", gradient_bias)
weight -= 0.01 * gradient_weight
bias -= 0.01 * gradient_bias
print("Updated weight:", weight)
print("Updated bias:", bias)    
y=weight * x + bias
print("New predicted value (y):", y)
#自动梯度下降，自动判断是否停止学习
for i in range(1000000):
    y = weight * x + bias
    error = y - target
    loss = 0.5 * error ** 2
    gradient_weight = error * x
    gradient_bias = error
    weight -= 0.01 * gradient_weight
    bias -= 0.01 * gradient_bias
    print("训练次数",i+1)
    if loss<target_loss:
        print("Training stopped at iteration:", i)
        print("Loss is below target loss:", loss)
        break
print("Final weight after training:", weight)
print("Final bias after training:", bias)

#在这里我们可以引入计算图来进行求解
