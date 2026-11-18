import matplotlib
print(matplotlib.matplotlib_fname())
# 输出: E:\ProgramData\anaconda3\envs\pythonLearn1\Lib\site-packages\matplotlib\mpl-data\matplotlibrc

print(matplotlib.get_cachedir())
# 输出: C:\Users\Lenovo\.matplotlib

import matplotlib.pyplot as plt
import numpy as np

# # --- 新增代码开始 ---
# # Windows系统
# plt.rcParams['font.sans-serif'] = ['SimHei']  # 'SimHei' 是黑体的文件名
# # Mac系统
# # plt.rcParams['font.sans-serif'] = ['PingFang SC']
# # Linux系统（需要确认已安装的字体）
# # plt.rcParams['font.sans-serif'] = ['WenQuanYi Micro Hei']

# plt.rcParams['axes.unicode_minus'] = False  # 解决负号显示问题
# # --- 新增代码结束 ---


# 准备数据
x = np.arange(-5, 6)
y = x**2

# 创建图表
plt.figure(figsize=(8, 6))
plt.plot(x, y, marker='o')

# 添加中文标题和标签
plt.title("二次函数 $y = x^2$ 图像")
plt.xlabel("X轴：自变量")
plt.ylabel("Y轴：因变量")
plt.grid(True)

# 显示图表
plt.show()