import numpy as np
A=np.array([0.3,2.9,4.0])
def softmax(x):
    c=np.max(x)
    exp_a=np.exp(x-c)
    sum_exp_a=np.sum(exp_a)
    y=exp_a/sum_exp_a
    return y
print(softmax(A))