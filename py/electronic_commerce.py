def electronic_money(name,price,number,coupon,points):
    first_money=price*number
    if first_money>=5000:
        discount=coupon+points/100
        if(discount<first_money):
            money=first_money-discount
    else:
        money=first_money
    return money
print("please input your shopping's name")
name=input()
print("please input your shopping's price")
price=int(input())
print("please input your shopping's number")
number=int(input())
print("please input your shopping's coupon")
coupon=int(input())
print("please input your shopping's points")
points=int(input())
print("your final money is",electronic_money(name,price,number,coupon,points))