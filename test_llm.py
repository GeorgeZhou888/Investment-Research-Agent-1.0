# test_llm.py —— DeepSeek API 连通性测试脚本（Phase 2.3）
# 用途：独立验证 "网络 + API Key + DeepSeek 服务器" 这条链路是否通畅
# 本脚本只发一句最简单的对话，不涉及新闻、不涉及 app.py

import os                          # 用于读取环境变量
from openai import OpenAI          # OpenAI 官方 SDK，DeepSeek 兼容这套接口
from dotenv import load_dotenv     # 用于把 .env 文件里的内容加载成环境变量

# ----------------------------------------------------------------------
# 第 1 步：加载 .env 文件
# load_dotenv() 会自动找到当前目录下的 .env 文件，
# 把里面的 DEEPSEEK_API_KEY=xxx 加载到"环境变量"里
# ----------------------------------------------------------------------
load_dotenv()

# os.getenv 从环境变量里把 Key 取出来；取不到会返回 None
api_key = os.getenv("DEEPSEEK_API_KEY")

# 防御性检查：如果 Key 没读到，立刻报错退出，而不是带着空 Key 去请求
if not api_key:
    # raise 主动抛出异常，中断程序，并打印明确的中文原因
    raise ValueError("未读取到 DEEPSEEK_API_KEY，请检查 .env 文件是否存在、内容是否正确。")

print("API Key 已成功读取，准备连接 DeepSeek……")

# ----------------------------------------------------------------------
# 第 2 步：创建一个 OpenAI 客户端对象，但把它指向 DeepSeek 的服务器
# - api_key：你的密钥
# - base_url：DeepSeek 的 API 地址（这是它和 OpenAI 唯一的区别）
# ----------------------------------------------------------------------
client = OpenAI(
    api_key=api_key,
    base_url="https://api.deepseek.com"  # DeepSeek 官方 API 地址
)

# ----------------------------------------------------------------------
# 第 3 步：发起一次对话请求
# - model="deepseek-chat" 对应 DeepSeek-V3 通用对话模型（适合我们的情绪分析/研报场景）
# - messages 是对话内容列表，每条是一个字典：
#     role="system" 设定模型的身份/角色
#     role="user"   是用户说的话
# ----------------------------------------------------------------------
response = client.chat.completions.create(
    model="deepseek-chat",
    messages=[
        {"role": "system", "content": "你是一个简洁的测试助手。"},
        {"role": "user", "content": "请用一句话确认你能正常工作。"}
    ],
    stream=False  # False 表示等模型把话说完一次性返回，测试阶段用这个最简单
)

# ----------------------------------------------------------------------
# 第 4 步：从返回结果里取出模型说的话
# response.choices[0].message.content 是模型回复的正文文本
# ----------------------------------------------------------------------
reply = response.choices[0].message.content
print("=" * 50)
print("DeepSeek 回复：", reply)
print("=" * 50)
print("链路验证成功！API 可正常调用。")