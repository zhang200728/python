word="""
    welcome to the shopping_cart
    1.add to the shopping_cart
    2.alter the shopping_cart
    3.delect the shopping_cart
    4.check the shopping_cart
    5.quit the shopping_cart
"""
print(word)
shopping_cart={}
print("Do you want to do operate,yes or no")
discuss=input()
if discuss=="yes":
    while discuss=="yes":
        print("what do you want to do")
        operation=int(input())
        match operation:
            case 1:
                print("please input your shopping's name")
                name1=input()
                print("please input your shopping's price")
                price1=int(input())
                print("please input your shopping's number")
                number1=int(input())
                shopping_cart[name1]={"price":price1,"number":number1}
                print("Add successfully")
                print("you can comtinue to operate if you want to,or you can quit by inputting 5")
            case 2:
                print("please input your shopping's name that you want to alter")
                name2=input()
                for i in shopping_cart.keys():
                    if i==name2:
                        print("please input your new shopping price")
                        price2=int(input())
                        print("please input your new shopping number")
                        number2=int(input())
                        shopping_cart[name2]={"price":price2,"number":number2}
                        print("Alter successfully")
                        break
                else:
                    print("there isn't your shopping")
            case 3:
                print("which shopping do you want to delect")
                name3=input()
                for i3 in shopping_cart.keys():
                    if i3==name3:
                        del shopping_cart[name3]
                        print("Delect successfully")
                        break
                else:
                    print("there isn't your shopping")
            case 4:
                print(shopping_cart)
            case 5:
                discuss="no"
                print("Looking forward to your coming again")
            case _:
                print("please input number from one to five")
elif discuss=="no":
    print("Looking forward to your coming again")
else:
    print("please input right respond")