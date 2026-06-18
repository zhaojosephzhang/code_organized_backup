import dask
from dask.distributed import Client, progress
import dask.array as da

# 连接到 Dask 调度器
client = Client(scheduler_file='scheduler.json')

# 示例：查看集群状态
print(client)

# 创建一个大的随机数组，并计算它的均值
x = da.random.random((10000, 10000), chunks=(1000, 1000))
mean = x.mean()

# 提交任务并行执行
mean_result = mean.compute()

print("Mean of the array:", mean_result)
