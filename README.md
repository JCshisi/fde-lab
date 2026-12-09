# fde-lab

FDE 学习计划的动手练习仓库。每周一个目录（`w01`、`w02` …），放当周跑通的代码。

## 怎么跑

1. 复制配置模板，填入自己的 key：

   ```powershell
   Copy-Item .env.example .env
   notepad .env
   ```

2. 进入目录，运行当周脚本：

   ```powershell
   cd "$env:USERPROFILE\Desktop\fde-lab"
   $py = "$env:LOCALAPPDATA\Programs\Python\Python312\python.exe"
   & $py w01\first_agent.py
   ```

## 注意

`.env` 里有能花你钱的 API key，已被 `.gitignore` 排除。**永远不要 `git add -f .env`。**
