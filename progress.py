def progress_bar(duration: float):
    from time import sleep
    a = ""
    for i in range(6):
        if i == 0:
            a += f"\r{i*'='}{(5-i)*'-'}   {i*20}%"
        elif i < 5:
            a += f"\r{i*'='}{(5-i)*'-'}  {i*20}%"
        else:
            a += f"\r{i*'='}{(5-i)*'-'} {i*20}%"
        print(a, end="")
        sleep(duration)
    print()

progress_bar(0.5)
