num=0
s=[]
print("请输入你的数字")
while num<10:
    s.append(int(input()))
    num+=1
s.sort()
print("最小值为",s[0])
print("最大值为",s[9])
sum=0
for i in s:
    sum+=i
print("和为",sum)