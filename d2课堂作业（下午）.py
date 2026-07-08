import numpy as np
import time

# 任务1：矩阵乘法性能对比

print("\n1.1 矩阵乘法性能对比")

# 生成随机矩阵
np.random.seed(42)
A = np.random.rand(1000, 2000)
B = np.random.rand(2000, 3000)


# 使用np.dot
start = time.time()
C1 = np.dot(A, B)
end = time.time()
print("np.dot 耗时:", end - start, "秒")

# 使用@运算符
start = time.time()
C2 = A @ B
end = time.time()
print("@运算符 耗时:", end - start, "秒")

# 使用np.matmul
start = time.time()
C3 = np.matmul(A, B)
end = time.time()
print("np.matmul 耗时:", end - start, "秒")

# 验证结果是否一致
print("C1与C2是否一致:", np.array_equal(C1, C2))
print("C1与C3是否一致:", np.array_equal(C1, C3))

# 任务2：内存布局对性能的影响

print("\n1.2 内存布局对性能的影响")

size = 1000

# 创建不同存储顺序的数组
arr_c = np.random.rand(size, size)  # C顺序（行优先）
arr_f = np.asfortranarray(np.random.rand(size, size))  # F顺序（列优先）

print("arr_c 内存是否连续(C顺序):", arr_c.flags['C_CONTIGUOUS'])
print("arr_f 内存是否连续(F顺序):", arr_f.flags['F_CONTIGUOUS'])

# 按行求和
start = time.time()
sum_c_row = np.sum(arr_c, axis=1)
end = time.time()
print("C顺序按行求和耗时:", (end - start) * 1000, "毫秒")

start = time.time()
sum_f_row = np.sum(arr_f, axis=1)
end = time.time()
print("F顺序按行求和耗时:", (end - start) * 1000, "毫秒")

# 按列求和
start = time.time()
sum_c_col = np.sum(arr_c, axis=0)
end = time.time()
print("C顺序按列求和耗时:", (end - start) * 1000, "毫秒")

start = time.time()
sum_f_col = np.sum(arr_f, axis=0)
end = time.time()
print("F顺序按列求和耗时:", (end - start) * 1000, "毫秒")


# 任务3：避免临时内存分配

print("\n1.3 避免临时内存分配")

A2 = np.random.rand(2000, 2000)
start = time.time()
result1 = A2 * A2 + 2 * A2 + 1
end = time.time()
print("常规:", end - start, "秒")

# 使用out参数优化
result2 = np.empty_like(A2)
temp = np.empty_like(A2)

start = time.time()
np.square(A2, out=result2)      # result2 = A^2
np.multiply(2, A2, out=temp)    # temp = 2A
np.add(temp, 1, out=temp)       # temp = 2A + 1
np.add(result2, temp, out=result2)  # result2 = A^2 + 2A + 1
end = time.time()

print("out:", end - start, "秒")