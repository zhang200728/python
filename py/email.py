print("please input yout email")
mail=input()
if mail.find("@")==-1 or mail.find(".")==-1:
    print("your email's format is wrong")
else:
    print("youe email is right,congratulations!")
word=[]
s=input("please iuput one word")
for i in s:
    word.append(i)
print(word)
if word.reverse==word:
    print("Yes")
else: 
    print("No")