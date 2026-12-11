# W03 · 任务 2 配套实验：KV Cache 到底有多贵
#
# 这个脚本不联网、不花 API 钱，纯算数——但用的是真实模型的公开参数，
# 所以算出来的数字就是真机上的量级。
#
# 运行：& $py w03\kv_cache_cost.py


GB = 1024 ** 3   # 1 GB = 1024^3 字节
MB = 1024 ** 2   # 1 MB = 1024^2 字节


# 三个公开模型的结构参数，来自各自 HuggingFace 仓库里的 config.json
#   layers   = 有几层 Transformer
#   heads    = 每层有几个注意力头
#   head_dim = 每个头多少维
#   ctx      = 官方支持的最大上下文长度
MODELS = [
    dict(name="Llama-3-8B",  layers=32, heads=32, head_dim=128, ctx=8192),
    dict(name="Qwen2.5-7B",  layers=28, heads=28, head_dim=128, ctx=32768),
    dict(name="Llama-3-70B", layers=80, heads=64, head_dim=128, ctx=8192),
]


def per_token_bytes(m, nbytes=1):
    """算「每多一个 token，KV Cache 多占多少字节」。

    公式：2 × 层数 × 头数 × 每头维度 × 每个数占的字节数
      · 2      —— 要存两份：K（键）和 V（值）
      · 层数   —— 每一层都各有一套 K/V，不是只有一层
      · 头数 × 每头维度 —— 就是这一层隐藏状态的维度
      · nbytes —— fp16 精度下每个数占 2 字节（int8 量化则写 1）
    """
    return 2 * m["layers"] * m["heads"] * m["head_dim"] * nbytes


print("=" * 66)
print("① 每多一个 token，要多占多少显存")
print("=" * 66)
for m in MODELS:
    b = per_token_bytes(m)
    print("%-12s 层数 %2d · 头数 %2d · 每头 %3d 维  →  每 token %6.0f KB"
          % (m["name"], m["layers"], m["heads"], m["head_dim"], b / 1024))

print()
print("=" * 66)
print("② 上下文一长，总量就爆了（以 Qwen2.5-7B 为例）")
print("=" * 66)
m = MODELS[1]
b = per_token_bytes(m)
for n in (1024, 8192, 32768, 131072):
    total = b * n
    flag = "  ← 官方上限" if n == m["ctx"] else ""
    print("上下文 %7d token  →  KV Cache 占 %8.2f GB%s" % (n, total / GB, flag))

print()
print("=" * 66)
print("③ 为什么必须缓存：不缓存的话，计算量是平方级")
print("=" * 66)
print("自回归模型一次只吐一个 token。要生成第 n 个 token，得看前面全部 n-1 个。")
print("不缓存 → 每步都要把前面所有 token 的 K/V 重新算一遍，总计 n(n+1)/2 次")
print("有缓存 → 前面算过的直接取，每步只算新的一个，总计 n 次")
print()
print("%8s %14s %14s %10s" % ("生成长度", "不缓存(次)", "有缓存(次)", "省了多少"))
for n in (100, 1000, 8000, 32000):
    no_cache = n * (n + 1) // 2
    with_cache = n
    print("%8d %14s %14s %9.0f×" % (n, format(no_cache, ","), format(with_cache, ","), no_cache / with_cache))

print()
print("=" * 66)
print("④ 一张 80GB 的卡，上下文能开到多长")
print("=" * 66)
m = MODELS[1]
b = per_token_bytes(m)
card = 80 * GB
weights = 14 * GB          # 7B 参数按 fp16 存，大约占 14GB
room = card - weights       # 剩下的全给 KV Cache 和计算缓冲
max_tok = int(room / b)
print("Qwen2.5-7B 权重约占 %.0f GB，卡 80 GB → 剩 %.0f GB 给 KV Cache" % (weights / GB, room / GB))
print("按每 token %.0f KB 算，理论上最多能放 %s 个 token" % (b / 1024, format(max_tok, ",")))
print("（实际要再留计算缓冲，所以真实可用上下文比这个数小）")
