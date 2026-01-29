import os

# 目标文件路径 (请确认你的 verL 安装路径是否多了一个 ppo 目录，通常是 verl/trainer/main_ppo.py)
# 如果你的路径确实是 trainer/ppo/main_ppo.py，请保持原样；如果报错找不到文件，请去掉中间的 /ppo/
TARGET_FILE = "/usr/local/lib/python3.11/site-packages/verl/trainer/main_ppo.py" 
# 或者: "/usr/local/lib/python3.11/site-packages/verl/trainer/ppo/main_ppo.py"

# 要插入的代码块（保持原始缩进）
INJECT_BLOCK = r"""import sys
import os
# [INJECTED] 1. 把你的代码目录加入系统路径
sys.path.append("/mnt/workspace/ldq/math-ep/math-agent-ppo")

# [INJECTED] 2. 导入奖励函数模块
try:
    import math_agent_reward_concurrent
    print("[main_ppo] ✅ 成功导入 math_agent_reward_concurrent，math_judge 已注册")
except ImportError as e:
    print(f"[main_ppo] ⚠️ 警告：无法导入 math_agent_reward_concurrent: {e}")

"""

def inject_code():
    if not os.path.exists(TARGET_FILE):
        print(f"❌ 找不到文件: {TARGET_FILE}")
        print("提示: 请检查路径中是否有 '/ppo/' 子目录")
        return

    # 读取原始内容
    with open(TARGET_FILE, 'r') as f:
        original_content = f.read()

    # 防止重复注入
    if "math_agent_reward_concurrent" in original_content:
        print("⚠️ 代码似乎已经注入过了，跳过操作。")
        return

    # 拼接：新代码 + 换行 + 旧代码
    new_content = INJECT_BLOCK + original_content

    # 写入
    with open(TARGET_FILE, 'w') as f:
        f.write(new_content)
    
    print(f"✅ 成功将代码注入到文件头部: {TARGET_FILE}")

if __name__ == "__main__":
    inject_code()