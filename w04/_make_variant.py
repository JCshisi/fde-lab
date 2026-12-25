# 临时工具：从正版 ReAct 复制一份，只删掉 stop 那一行，生成对照组
# 为什么要生成而不是手改：对照实验必须保证"除了这一处，别的完全一样"，
# 只要还动了别的地方，结论就不可信。

import io

src = io.open("w04/react_manual.py", encoding="utf-8").read()

old = '        "stop": ["Observation:"], # ← 关键：不许它自己演 Observation'
new = '        # 【对照组】stop 已移除：让它自由发挥，看会不会自己编 Observation'

assert old in src, "没找到要替换的那一行，检查原文是否被改过"

out = src.replace(old, new)
out = out.replace("react_run.json", "react_run_nostop.json")
out = out.replace("手写 ReAct · 不用任何框架", "对照组 · 删掉 stop 之后")

io.open("w04/react_nostop.py", "w", encoding="utf-8", newline="\n").write(out)
print("已生成 w04/react_nostop.py（与正版只差 stop 一行）")
