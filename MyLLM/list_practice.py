# 创建一个有gpt,llama,deepseek,qwen,minigpt的五个元素的列表
llm_list = ["gpt", "llama", "deepseek", "qwen", "minigpt"]
#获取第一个元素
first_element= llm_list[0]
print("第一个元素是:", first_element)
#获取最后一个元素
last_element= llm_list[-1]
print("最后一个元素是:", last_element)
#添加gemma这个元素
llm_list.append("gemma")
print("添加gemma后的列表:", llm_list)
#删除第一个元素
del llm_list[0]
print("删除第一个元素后的列表:", llm_list)
#将minigpt替换为gemma
llm_list[3] = "gemma"
print("将minigpt替换为gemma后的列表:", llm_list)
#删除qwen这个元素
llm_list.remove("qwen")
print("删除qwen后的列表:", llm_list)
losses = [10.5, 8.2, 6.3, 4.1, 2.8, 1.5, 0.8, 0.3]
print("损失值列表:", losses)
# 1.统计总训练次数
ltotal_training_iterations = len(losses)
print("总训练次数:", ltotal_training_iterations)
#2.获取最大损失
max_loss = max(losses)
print("最大损失:", max_loss)
#3.统计最小损失
min_loss = min(losses)
print("最小损失:", min_loss)

#4.计算平均损失
mean_loss = sum(losses) / len(losses)
print("平均损失:", mean_loss)

#5.获取第一次训练损失
first_loss = losses[0]
print("第一次训练损失:", first_loss)

# 6.获取最后一次训练损失
last_loss = losses[-1]
print("最后一次训练损失:", last_loss)

#7.计算损失下降百分比
loss_decrease_percentage = (first_loss - last_loss) / first_loss * 100
print("损失下降百分比:", loss_decrease_percentage, "%")

#模型输入数据：
tokens =[" ","我","喜","欢","学","人", "工","智","能"]
#1.去掉最后一个元素，tokens[:-1]
tokens = tokens[:-1]
print("去掉最后一个元素后的tokens:", tokens)
#去掉第一个元素，tokens[1:]
tokens = tokens[1:]
print("去掉第一个元素后的tokens:", tokens)
#构造输入序列：
input_sequence = tokens
print("输入序列:", input_sequence)

#构造目标序列：
target_sequence = tokens[1:]
print("目标序列:", target_sequence)

#使用列表记录神经网络训练过程的损失：
loss_history = []
# 模拟训练过程，添加循环并向内部注入损失的数值：
for epoch in range(5):
    # 模拟损失值
    loss = 10.0 / (epoch + 1)
    loss_history.append(loss)
    print(f"Epoch {epoch + 1}, Loss: {loss}")

# 完成以下功能：
# 1.计算损失记录数量：
loss_count =len(loss_history)
print("损失记录数量:", loss_count)

#2.获取最大损失值：
loss_max = max(loss_history)
print ("最大损失值:", loss_max)
#3.获取最小损失值：
loss_min = min(loss_history)
print("最小损失值:", loss_min)
#4.获取初始损失值：
loss_initial=loss_history[0]
print("初始损失值:", loss_initial)
#5.获取最终损失值：
loss_final=loss_history[-1]
print("最终损失值:", loss_final)

#6.计算平均损失值：
loss_mean = sum(loss_history) / len(loss_history)
print("平均损失值:", loss_mean)

#7.计算损失下降百分比：
loss_decrease_percentage = (loss_initial - loss_final) / loss_initial * 100
print("损失下降百分比:", loss_decrease_percentage, "%")



