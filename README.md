# fde-lab

FDE 学习计划的动手练习仓库。每周一个目录（`w01`、`w02` …），放当周跑通的代码。

远程仓库：https://github.com/JCshisi/fde-lab

```powershell
# 换一台电脑时，先克隆下来（本机访问 GitHub 的 22 端口会被封，故走 443，已写进 ~/.ssh/config）
git clone git@github.com:JCshisi/fde-lab.git
```

## 怎么跑

1. 复制配置模板，填入自己的 key：

   ```powershell
   Copy-Item .env.example .env
   notepad .env
   ```

2. 进入目录，运行当周脚本：

   ```powershell
   # 切到本仓库（注意路径里有中文，整串要用双引号包起来）
   cd "$env:USERPROFILE\Desktop\AI时代大航海\AI学习HELLO\fde-lab"

   # 给 Python 长路径起短名
   $py = "$env:LOCALAPPDATA\Programs\Python\Python312\python.exe"

   # 跑第一周脚本
   & $py w01\first_agent.py
   ```

## 注意

`.env` 里有能花你钱的 API key，已被 `.gitignore` 排除。**永远不要 `git add -f .env`。**
