def f1(x):
    return 0.01*x**2+0.1*x
def numerical_diff(f,x):
    h=1e-4
    return ((f(x+h)-f(x-h))/(2*h))
import numpy as np
import matplotlib.pylab as plt
x=np.arange(0.0,20.0,0.1)
y=f1(x)
plt.xlabel("x")
plt.ylabel("f(x)")
plt.plot(x,y)
plt.show()
result=numerical_diff(f1,5)
print(result)
def function_2(x):
    return x[0]**2+x[1]**2
def numerical_gradient(f,x):
    h=1e-4
    grad=np.zeros_like(x)
    for idx in range(x.size):
        tmp_val=x[idx]
        x[idx]=tmp_val+h
        fxh1=f(x)
        x[idx]=tmp_val-h
        fxh2=f(x)
        grad[idx]=(fxh1-fxh2)/(2*h)
        x[idx]=tmp_val
    return grad
print(numerical_gradient(function_2, np.array([3.0, 4.0])))