print("请输入你的名字")
name=str(input())
print("请输入你的密码")
password=int(input())
if name=="张睿松" and password==123456:
    print("登录成功")
if name!="张睿松" or password!=123456:
    print("登录失败")