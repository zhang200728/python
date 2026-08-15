from Mul import Mulayer
class AddLyer:
    def __int__(self):
        pass
    def forward(self,x,y):
        out=x+y
        return out
    def backword(self,dout):
        dx=dout*1
        dy=dout*1
        return dx,dy
apple = 100
apple_num = 2
orange = 150
orange_num = 3
tax = 1.1
# layer
mul_apple_layer = Mulayer()
mul_orange_layer = Mulayer()
add_apple_orange_layer = AddLyer()
mul_tax_layer = Mulayer()
# forward
apple_price = mul_apple_layer.forward(apple, apple_num) #(1)
orange_price = mul_orange_layer.forward(orange, orange_num) #(2)
all_price = add_apple_orange_layer.forward(apple_price, orange_price) #(3)
price = mul_tax_layer.forward(all_price, tax) #(4)
# backward
dprice = 1
dall_price, dtax = mul_tax_layer.backword(dprice) #(4)
dapple_price, dorange_price = add_apple_orange_layer.backword(dall_price) #(3)
dorange, dorange_num = mul_orange_layer.backword(dorange_price) #(2)
dapple, dapple_num = mul_apple_layer.backword(dapple_price) #(1)
print(price) # 715
print(dapple_num, dapple, dorange, dorange_num, dtax)