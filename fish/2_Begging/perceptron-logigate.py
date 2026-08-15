def AND(x1,x2):
    w1,w2,theta=0.5,0.5,0.7
    tmp=x1*w1+x2*w2
    if tmp<=theta:
        return 0
    elif tmp>theta:
        return 1
import numpy as np
x=np.array([0,1])
w=np.array([0.5,0.5])
b=-0.7
np.sum(w*x)
print(np.sum(w*x)+b)
def NAND(x1,x2):
    x=np.array([x1,x2])
    w=np.array([-0.5,-0.5])
    b=0.7
    tmp=np.sum(w*x)+b
    if tmp<=0:
        return 0
    else:
        return 1
def OR(x1,x2):
    x=np.array([x1,x2])
    w=np.array([0.5,0.5])
    b=-0.2
    tmp=np.sum(w*x+b)
    if tmp<=0:
        return 0
    else:
        return 1
def XOR(x1,x2):
    s1=NAND(x1,x2)
    s2=OR(x1,x2)
    y=AND(s1,s2)
    return y
print(AND(0,0),end="")
print(AND(1,0),end="")
print(AND(0,1),end="")
print(AND(1,1),end="\n")
print(NAND(0,0),end="")
print(NAND(1,0),end="")
print(NAND(0,1),end="")
print(NAND(1,1),end="\n")
print(OR(0,0),end="")
print(OR(1,0),end="")
print(OR(0,1),end="")
print(OR(1,1),end="\n")
print(XOR(0,0),end="")
print(XOR(1,0),end="")
print(XOR(0,1),end="")
print(XOR(1,1),end="\n")