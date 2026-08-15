import numpy as np
#均方误差
def mean_squared_error(y,t):
    y=np.array(y)
    t=np.array(t)
    return 0.5*np.sum((y-t)**2)
#交叉熵误差
def cross_entropy_error(y,t):
    delta=1e-7
    return -np.sum(t*np.log(y+delta))
t = [0, 0, 1, 0, 0, 0, 0, 0, 0, 0]
y = [0.1, 0.05, 0.6, 0.0, 0.05, 0.1, 0.0, 0.1, 0.0, 0.0]
result=mean_squared_error(y,t)
print(result)
outcome=cross_entropy_error(np.array(y), np.array(t))
print(outcome)