import time
from concurrent.futures import ProcessPoolExecutor
from joblib import Parallel, delayed

def task(n):
    return n * n

# 使用 ProcessPoolExecutor
start_time = time.time()
with ProcessPoolExecutor(max_workers=4) as executor:
    results = list(executor.map(task, range(10)))
end_time = time.time()
print("ProcessPoolExecutor Results:", results)
print("ProcessPoolExecutor Time:", end_time - start_time)

# 使用 joblib
start_time = time.time()
results = Parallel(n_jobs=4)(delayed(task)(i) for i in range(10))
end_time = time.time()
print("joblib Results:", results)
print("joblib Time:", end_time - start_time)

