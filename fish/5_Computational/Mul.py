class Mulayer:
    def __init__(self):
        pass
    def forward(self,x,y):
        self.x=x
        self.y=y
        out=x*y
        return out
    def backword(self,dout):
        dx=dout*self.y
        dy=dout*self.x
        return dx,dy
apple=100
apple_num=2
tax=1.1
procedure1=Mulayer()
procedure2=Mulayer()
apple_price=procedure1.forward(apple,apple_num)
price=procedure2.forward(apple_price,tax)
print(price)
dprice=1
dapple_price,dtax=procedure2.backword(dprice)
dapple,dapple_num=procedure1.backword(dapple_price)
print(dapple,dapple_num,dtax)