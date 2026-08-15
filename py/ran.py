import random
num = random.randint(1,100)
while True:
    print("please input your number")
    num1=int(input())
    if num1==num:
        print("your number is right,congratulations!")
        break
    elif num1>num:
        print("your number is biger")
        continue
    elif num1<num:
        print("your number is smaller")
        continue