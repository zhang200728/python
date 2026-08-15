key=0
while key==0:
    print("请输入你的名字")
    word=input()
    print("请输入你的密码")
    password=input()    
    match word:
        case "张睿松":
            if password=="1234qwer":
                print("Login successfully")
                key=1
            else:
                print("Login wrongly,please input again")
                key=0
        case "李思辰":
            if password=="123456":
                print("Login successfully")
                key=1
            else:
                print("Login failed,please input again")
                key=0
        case "":
            print("word can't be empty")
            key=0
    match password:
        case "":
            print("password can't be empty")
    if key==1:
        break
    