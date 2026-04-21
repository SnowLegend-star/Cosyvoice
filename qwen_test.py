# import time
# import requests
# import json

# # 1. 定义教案（作为上下文/Prompt）
# # 这里模拟数字人老师脑子里的知识库。
# lesson_content = """
# 同学们，今天我们学习《落花生》。
# 父亲说：“花生的好处很多，有一样最可贵：它的果实埋在地里，不像桃子、石榴、苹果那样，把鲜红嫩绿的果实高高地挂在枝头上，使人一见就生爱慕之心。
# 你们看它矮矮地长在地上，等到成熟了，也不能立刻分辨出来它有没有果实，必须挖起来才知道。”
# 我们都说是，母亲也点点头。
# 父亲接下去说：“所以你们要像花生，它虽然不好看，可是很有用。”
# 我说：“那么，人要做有用的人，不要做只讲体面，而对别人没有好处的人。”
# 父亲说：“对。这是我对你们的希望。”
# """

# # 2. 模拟学生提问
# # 这种问题会诱导模型复述上面的原文
# student_questions = [
#     "老师，父亲说花生的果实和桃子有什么不同？",
#     "老师，父亲希望我们成为什么样的人？",
#     "老师，这一课最核心的道理是什么？"
# ]

# def run_test(question):
#     url = "http://localhost:30000/v1/chat/completions"
    
#     # 构造 Prompt：教案 + 问题
#     # 关键点：让模型觉得“答案就在原文里”
#     messages = [
#         {"role": "system", "content": f"你是一位小学语文老师。请根据以下课文内容回答学生的问题，尽量引用课文原话。\n\n课文内容：\n{lesson_content}"},
#         {"role": "user", "content": question}
#     ]

#     payload = {
#         "model": "/home/aitogether/xuyuxiang/models/Qwen2-0.5B-Instruct",
#         "messages": messages,
#         "max_tokens": 200,
#         "temperature": 0.1,  # 低温让模型更倾向于复述，增加 Ngram 命中率
#     }

#     start_time = time.time()
#     response = requests.post(url, json=payload).json()
#     end_time = time.time()

#     content = response['choices'][0]['message']['content']
#     total_tokens = response['usage']['completion_tokens']
#     duration = end_time - start_time
#     tps = total_tokens / duration

#     print(f"--- 问题: {question} ---")
#     print(f"回答: {content[:50]}...") # 只打印前50个字
#     print(f"生成 Token 数: {total_tokens}")
#     print(f"耗时: {duration:.4f} s")
#     print(f"速度 (TPS): {tps:.2f} tokens/s")
#     print("-" * 30)
#     return tps

# if __name__ == "__main__":
#     print("开始数字人老师 Ngram 加速测试...\n")
    
#     # 预热一次（SGLang 有时需要预热 Cache）
#     run_test("你好")
    
#     total_tps = 0
#     for q in student_questions:
#         total_tps += run_test(q)
#         time.sleep(2)
        
#     print(f"\n平均 TPS: {total_tps / len(student_questions):.2f}")

import time
import requests
import json
import numpy as np
from collections import defaultdict

# ================= 配置区域 =================
MODEL_PATH = "/home/aitogether/xuyuxiang/models/Qwen2-0.5B-Instruct"
URL = "http://localhost:30000/v1/chat/completions"
TOTAL_ROUNDS = 200  # 循环总次数

# 教案（System Prompt）
lesson_content = """
同学们，今天我们学习《落花生》。
父亲说：“花生的好处很多，有一样最可贵：它的果实埋在地里，不像桃子、石榴、苹果那样，把鲜红嫩绿的果实高高地挂在枝头上，使人一见就生爱慕之心。
你们看它矮矮地长在地上，等到成熟了，也不能立刻分辨出来它有没有果实，必须挖起来才知道。”
我们都说是，母亲也点点头。
父亲接下去说：“所以你们要像花生，它虽然不好看，可是很有用。”
我说：“那么，人要做有用的人，不要做只讲体面，而对别人没有好处的人。”
父亲说：“对。这是我对你们的希望。”
"""

# 问题列表
questions = [
    "你好",                                     # Q0
    "老师，父亲说花生的果实和桃子有什么不同？",       # Q1
    "老师，父亲希望我们成为什么样的人？",            # Q2
    "老师，这一课最核心的道理是什么？"               # Q3 (有分支)
]

# ================= 核心逻辑 =================

def send_request(question):
    """发送请求并返回 (TPS, 回答内容)"""
    # messages = [
    #     {"role": "system", "content": f"你是一位小学语文老师。请根据以下课文内容回答学生的问题，尽量引用课文原话。\n\n课文内容：\n{lesson_content}"},
    #     {"role": "user", "content": question}
    # ]

    # 这种写法会击穿 Prefix Cache，让 Prefill 变慢
    combined_prompt = f"学生的问题是：{question}\n\n参考课文内容如下:\n{lesson_content}\n\n请老师回答:"
    
    messages = [
        {"role": "user", "content": combined_prompt}
    ]

    payload = {
        # "model": MODEL_PATH,
        # "messages": messages,
        # "max_tokens": 200,
        # "temperature": 0.01, # 保持低温，但允许微小随机性以触发不同分支（如果是0则可能永远只出一种）
        "model": MODEL_PATH,
        "messages": messages,
        "max_tokens": 200,
        "temperature": 1.0,
        "top_k": 25,
        "top_p": 0.8,
    }

    start_time = time.time()
    try:
        response = requests.post(URL, json=payload).json()
        end_time = time.time()
        
        if 'usage' not in response:
            return 0, "Error"

        content = response['choices'][0]['message']['content']
        total_tokens = response['usage']['completion_tokens']
        duration = end_time - start_time
        
        tps = total_tokens / duration if duration > 0 else 0
        time.sleep(2)
        # print(f"Q: {question}\nA: {content}")
        return tps, content
    except Exception as e:
        print(f"Request failed: {e}")
        return 0, ""

def analyze_q3_type(content):
    """判断 Q3 的回答属于哪一类"""
    # 模式 A: 引用“所以你们要像花生...”
    # if "所以你们要像花生" in content:
    #     return "Pattern_A (像花生...)"
    if "这一课最核心的道理是“人要做有用的人" in content:
        return "Pattern_A (核心的道理是...)"
    
    # 模式 B: 引用“父亲说：花生的好处很多...”
    elif "花生的好处很多" in content or "父亲说" in content:
        return "Pattern_B (父亲说...)"
    else:
        return "Pattern_Other (其他)"

if __name__ == "__main__":
    print(f"=== 开始 {TOTAL_ROUNDS} 次循环压测统计 ===")
    print("正在预热 (Warmup)...")
    send_request("你好") # 预热一发
    
    # 统计容器
    stats = {
        "Q0": [],
        "Q1": [],
        "Q2": [],
        "Q3_A": [], # Pattern A
        "Q3_B": [], # Pattern B
        "Q3_Other": []
    }

    for i in range(TOTAL_ROUNDS):
        print(f"\r正在进行第 {i+1}/{TOTAL_ROUNDS} 轮测试...", end="", flush=True)
        
        # --- Q0 ---
        tps, _ = send_request(questions[0])
        stats["Q0"].append(tps)
        
        # --- Q1 ---
        tps, _ = send_request(questions[1])
        stats["Q1"].append(tps)
        
        # --- Q2 ---
        tps, _ = send_request(questions[2])
        stats["Q2"].append(tps)
        
        # --- Q3 (特殊处理) ---
        tps, content = send_request(questions[3])
        p_type = analyze_q3_type(content)
        
        if "Pattern_A" in p_type:
            stats["Q3_A"].append(tps)
        elif "Pattern_B" in p_type:
            stats["Q3_B"].append(tps)
        else:
            stats["Q3_Other"].append(tps)

    print("\n\n" + "="*40)
    print(f"       测试报告 (循环 {TOTAL_ROUNDS} 次)")
    print("="*40)

    def print_metric(name, data_list):
        if not data_list:
            print(f"{name:<25}: 无数据")
            return
        avg_tps = np.mean(data_list)
        # p99_tps = np.percentile(data_list, 99) 
        p1_tps = np.percentile(data_list, 1)    # 统计最慢的那批，也就是tps最小的
        p5_tps = np.percentile(data_list, 5)
        min_tps = np.min(data_list)
        count = len(data_list)
        print(f"{name:<25}: 平均 TPS = {avg_tps:.2f} | 样本数 = {count} | Min = {min_tps:.2f} | P01 = {p1_tps:.2f} | P05 = {p5_tps:.2f}")

    print_metric("Q0 (你好)", stats["Q0"])
    print_metric("Q1 (花生的不同)", stats["Q1"])
    print_metric("Q2 (成为什么人)", stats["Q2"])
    print("-" * 40)
    print(f"Q3 (核心道理) 分类统计:")
    print_metric("  -> 模式 A (像花生...)", stats["Q3_A"])
    print_metric("  -> 模式 B (父亲说...)", stats["Q3_B"])
    print_metric("  -> 其他回答", stats["Q3_Other"])
    print("="*40)