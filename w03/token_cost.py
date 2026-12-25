# -*- coding: utf-8 -*-
"""
W03 第 4 条 · 算一次 token 成本账
======================================
把 prompt_ab.py 里那些 token 数字，换算成"钱"。

三个价格概念，先记住：
  1. 输入未命中 = 这段文字模型第一次见，全价收费
  2. 输入命中   = 这段文字以前发过、服务端存着，只收 2%
  3. 输出       = 模型吐出来的字（含它思考的过程），最贵，是输入的 4 倍

你要动的只有一个地方：下面的 CACHE_HIT_RATE
把 0.0 改成 0.9 再跑一次，看成本怎么掉。
"""

# ---------- 1. 官方单价（元 / 每百万 token，2026-12 现行） ----------
# 单位是"每百万"，所以后面算钱时都要除以 1_000_000
PRICE = {
    "peak":    {"hit": 0.04, "miss": 2.00, "out": 8.00},   # 高峰：工作日 9-12 点、14-18 点
    "offpeak": {"hit": 0.02, "miss": 1.00, "out": 4.00},   # 空闲：其余时间 + 周末 + 节假日
}

# ---------- 2. 实测数据：prompt_ab.py 跑出来的真实 token 数 ----------
# 每个版本 4 组 (输入token, 输出token)，依次对应 C1~C4 四道测试题
MEASURED = {
    "V1 零样本·一句话":        [(53, 145), (53, 120), (46, 88),  (56, 294)],
    "V2 零样本+固定格式":      [(68, 46),  (68, 57),  (61, 41),  (71, 44)],
    "V3 单样本":               [(68, 157), (68, 55),  (61, 47),  (71, 158)],
    "V4 少样本(3例含边界)":    [(94, 85),  (94, 80),  (87, 66),  (97, 103)],
    "V5 角色+规则+样本+JSON":  [(246, 57), (246, 96), (239, 77), (249, 101)],
}

# ---------- 3. 三个可调旋钮 ----------
CACHE_HIT_RATE = 0.9    # 缓存命中率：0.0 = 一次都没命中；0.9 = 九成输入命中（真实 Agent 常见）
TIER = "offpeak"        # 用哪档价：offpeak 空闲价 / peak 高峰价
CALLS_PER_DAY = 1000    # 每天调用多少次（业务量大就改成 10000）


def avg(usage):
    """把 4 道题的 (输入, 输出) 求平均，得到"一次典型调用"的 token 数"""
    n = len(usage)
    return sum(u[0] for u in usage) / n, sum(u[1] for u in usage) / n


def cost_of(avg_in, avg_out, tier=TIER, cache=CACHE_HIT_RATE):
    """算单次调用多少钱（元）。

    输入分成两块：
      命中缓存的那部分 → 按 hit 价（便宜 50 倍）
      没命中的那部分   → 按 miss 价（全价）
    输出不缓存，永远按 out 价（最贵）。
    最后除以 1_000_000，因为单价是"每百万 token"。
    """
    p = PRICE[tier]
    hit_in = avg_in * cache              # 命中缓存的输入 token 数
    miss_in = avg_in * (1 - cache)       # 没命中的输入 token 数
    total = hit_in * p["hit"] + miss_in * p["miss"] + avg_out * p["out"]
    return total / 1_000_000


# ================= 开始算账 =================
tier_cn = "高峰价" if TIER == "peak" else "空闲价"
print()
print("=" * 78)
print(f"档位：{tier_cn}   缓存命中率：{CACHE_HIT_RATE:.0%}   每天调用：{CALLS_PER_DAY} 次")
print("=" * 78)
print(f"{'版本':<24}{'均输入':>8}{'均输出':>8}{'单次(元)':>12}{'每天(元)':>11}{'每月(元)':>11}")
print("-" * 78)

rows = {}   # 把每个版本的单次成本记下来，后面比较用
for name, usage in MEASURED.items():
    ai, ao = avg(usage)
    c = cost_of(ai, ao)
    rows[name] = {"cost": c, "in": ai, "out": ao}
    print(f"{name:<24}{ai:>8.0f}{ao:>8.0f}{c:>12.6f}{c * CALLS_PER_DAY:>11.2f}{c * CALLS_PER_DAY * 30:>11.2f}")

# ---------- 比较 V1 和 V5：token 多的一方，钱一定多吗？ ----------
v1 = rows["V1 零样本·一句话"]
v5 = rows["V5 角色+规则+样本+JSON"]
print()
print("【反直觉结论】")
print(f"  V1 总共 {v1['in'] + v1['out']:.0f} token，V5 总共 {v5['in'] + v5['out']:.0f} token，V5 多了 {v5['in'] + v5['out'] - v1['in'] - v1['out']:.0f} 个")
print(f"  但 V5 的单次成本只有 V1 的 {v5['cost'] / v1['cost']:.0%}")
print("  原因：输出价是输入价的 4 倍。V1 把 token 全花在'说理由'（输出）上，V5 花在把规则讲清楚（输入）上。")

# ---------- 缓存值多少钱：同样 V5，命中率从 0 拉到 90% ----------
print()
print("【缓存值多少钱】V5 在不同缓存命中率下的单次成本")
for r in (0.0, 0.5, 0.9):
    print(f"  命中 {r:>4.0%}  ->  {cost_of(v5['in'], v5['out'], cache=r):.6f} 元   每天 {cost_of(v5['in'], v5['out'], cache=r) * CALLS_PER_DAY:.2f} 元")

# ---------- 错峰值多少钱：同一版 prompt，峰时 vs 闲时 ----------
print()
print("【错峰值多少钱】V5 单次成本")
for t in ("peak", "offpeak"):
    label = "高峰" if t == "peak" else "空闲"
    print(f"  {label}  ->  {cost_of(v5['in'], v5['out'], tier=t):.6f} 元")

print()
print("提示：把上面的 CACHE_HIT_RATE 改成 0.9，重跑，看整张表怎么变。")
print("=" * 78)
