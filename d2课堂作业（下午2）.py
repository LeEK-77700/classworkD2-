import numpy as np

# 任务1：股票收益率计算

prices = np.array([100, 102, 105, 103, 107])

# 逐步计算
print("原始股价:", prices)

r1 = prices[1:] / prices[:-1]
print("价格比:", r1)

# 取对数
r2= np.log(r1)
print("对数收益率:", r2)

# 等价写法
r3 = np.diff(np.log(prices))
print("用diff写的:", r3)

# 任务2：移动平均线

np.random.seed(42)
prices_100 = 100 + np.cumsum(np.random.randn(100) * 0.5)

w5 = 5
m5 = np.convolve(prices_100, np.ones(w5)/w5, mode='valid')

w20 = 20
m20 = np.convolve(prices_100, np.ones(w20)/w20, mode='valid')
print()
print("5日均线(前5个):", m5[:5])
print("20日均线(前5个):", m20[:5])


# 任务3：风险分析

np.random.seed(42)
returns_data = np.random.randn(1000, 252)

annual_vol = np.std(returns_data, axis=1) * np.sqrt(252)
print()
print("年化波动率(前5个):", annual_vol[:5])

corr_matrix = np.corrcoef(returns_data[:20])
print("相关系数矩阵形状:", corr_matrix.shape)