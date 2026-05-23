# agent_sentiment.py —— 短线情绪分析 Agent（Phase 2.4）
# 职责：输入股票代码，输出该标的近期新闻的情绪分析结果（dict）
# 本模块是"后端 Agent"，与前端 app.py 解耦；app.py 后续只 import 并调用本文件的函数

import os
import json                        # 用于把 LLM 返回的 JSON 字符串解析成 Python dict
import akshare as ak
import pandas as pd
from datetime import datetime, timedelta
from openai import OpenAI
from dotenv import load_dotenv

# 模块被导入时就加载一次 .env，把 API Key 准备好
load_dotenv()  # 模块导入时加载一次 .env（本地环境用）

def _get_api_key() -> str:
    """
    获取 DeepSeek API Key，兼容两种运行环境：
      - 云端（Streamlit Cloud）：Key 存在 st.secrets 里
      - 本地：Key 存在 .env 文件里，由 load_dotenv() 读进环境变量
    返回 Key 字符串；两处都找不到则抛出明确错误。
    """
    # 先尝试从 Streamlit 的 secrets 读（云端环境）
    try:
        import streamlit as st
        # st.secrets 像字典一样用；用 in 判断键是否存在，避免 KeyError
        if "DEEPSEEK_API_KEY" in st.secrets:
            return st.secrets["DEEPSEEK_API_KEY"]
    except Exception:
        # 本地用命令行直接跑 Agent 时，没有 streamlit 运行上下文，
        # 上面可能抛异常 —— 忽略它，转而走下面的 .env 方案
        pass

    # 退回从环境变量读（本地环境，由 .env 提供）
    key = os.getenv("DEEPSEEK_API_KEY")
    if not key:
        raise ValueError(
            "未找到 DEEPSEEK_API_KEY：本地请检查 .env 文件，"
            "云端请检查 Streamlit Cloud 的 Secrets 配置。"
        )
    return key

# ======================================================================
# 函数 1：拉新闻 + 清洗（直接搬运 Step 2.2 已验证通过的逻辑）
# ======================================================================
def _fetch_and_clean_news(code: str, recent_days: int = 3,
                           max_items: int = 8, content_limit: int = 150) -> str:
    """
    拉取指定股票的新闻并清洗成纯文本。
    函数名以下划线开头，是 Python 惯例，表示"这是模块内部用的辅助函数"。
    返回：清洗后的新闻文本；若无新闻返回空字符串 ""。
    """
    # 拉原始新闻数据
    news_df = ak.stock_news_em(symbol=code)

    # 时间列转类型 + 复制防污染（逻辑同 Step 2.2）
    news_df = news_df.copy()
    news_df["发布时间"] = pd.to_datetime(news_df["发布时间"], errors="coerce")

    # 计算时间下限，筛最近 recent_days 天
    cutoff = datetime.now() - timedelta(days=recent_days)
    recent_df = news_df[news_df["发布时间"] >= cutoff]
    recent_df = recent_df.sort_values("发布时间", ascending=False).head(max_items)

    # 无新闻则返回空串
    if recent_df.empty:
        return ""

    # 逐行拼接成带序号的文本
    lines = []
    for idx, (_, row) in enumerate(recent_df.iterrows(), start=1):
        title = row["新闻标题"]
        pub_time = row["发布时间"].strftime("%Y-%m-%d %H:%M")
        content = str(row["新闻内容"])[:content_limit]
        lines.append(f"[{idx}] {title}（{pub_time}）\n    摘要：{content}")
    return "\n".join(lines)


# ======================================================================
# 函数 2：调用 DeepSeek 做情绪分析
# ======================================================================
def _analyze_sentiment_with_llm(code: str, news_text: str) -> dict:
    """
    把新闻文本喂给 DeepSeek，让它输出情绪分析。
    返回：含 sentiment / summary 两个字段的 dict。
    """
    # 获取 API Key：兼容本地与云端两种运行环境
    client = OpenAI(
        api_key=_get_api_key(),
        base_url="https://api.deepseek.com"
    )

    # --- system prompt：设定 Agent 固定身份与输出规则 ---
    # 关键：明确要求只输出 JSON，并指定字段名，让输出结构可预测
    system_prompt = (
        "你是一名专业的A股市场短期情绪分析师。"
        "你会收到某只股票近期的新闻列表，需要据此判断该标的的短期市场情绪。"
        "你必须只返回一个JSON对象，不要输出任何额外文字。JSON包含两个字段："
        "sentiment（字符串，取值只能是'偏多'、'中性'、'偏空'三者之一）；"
        "summary（字符串，150字以内，概括利好、利空与短期冲击预测，可用换行分点）。"
    )

    # --- user prompt：放本次具体要分析的新闻 ---
    user_prompt = f"股票代码：{code}\n\n近期新闻如下：\n{news_text}"

    # --- 发起请求 ---
    response = client.chat.completions.create(
        model="deepseek-chat",
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        # response_format 指定 json_object：这是 DeepSeek 的强约束参数，
        # 开启后模型保证返回合法 JSON，从根本上避免它包 Markdown 代码块的坑
        response_format={"type": "json_object"},
        stream=False,
    )

    # 取出模型返回的文本（此时它是一个 JSON 格式的字符串）
    raw_text = response.choices[0].message.content

    # json.loads 把 JSON 字符串解析成 Python dict
    result = json.loads(raw_text)
    return result


# ======================================================================
# 函数 3：对外总入口 —— 这就是完整的"短线情绪 Agent"
# ======================================================================
def run_sentiment_agent(code: str) -> dict:
    """
    短线情绪 Agent 主入口。
    参数：code —— 6 位 A 股代码
    返回：dict，结构与 Phase 1 的 mock_sentiment_report 完全一致：
          { generated_at, sentiment, summary }
    这样 Step 2.5 接进 app.py 时，前端代码一行都不用改。
    """
    now_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    # 步骤 1：拉取并清洗新闻
    news_text = _fetch_and_clean_news(code)

    # 步骤 2：若近期无新闻，直接返回提示，不浪费一次 LLM 调用
    if news_text == "":
        return {
            "generated_at": now_str,
            "sentiment": "中性",
            "summary": f"未获取到标的 {code} 近 3 日的新闻，暂无足够信息进行情绪判断。",
        }

    # 步骤 3：调用 LLM 分析
    llm_result = _analyze_sentiment_with_llm(code, news_text)

    # 步骤 4：组装成与 Mock 一致的返回结构
    return {
        "generated_at": now_str,
        "sentiment": llm_result.get("sentiment", "中性"),  # .get 防字段缺失
        "summary": llm_result.get("summary", "（LLM 未返回摘要）"),
    }


# ======================================================================
# 自测入口：只有直接运行本文件时才执行；被 app.py import 时不会执行
# ======================================================================
if __name__ == "__main__":
    test_code = "600519"
    print(f"开始运行短线情绪 Agent，标的：{test_code} ……")
    print("（拉新闻 + 调用 DeepSeek，约需 5~15 秒，请稍候）")

    output = run_sentiment_agent(test_code)

    print("=" * 60)
    print("Agent 运行结果：")
    print(f"  生成时间：{output['generated_at']}")
    print(f"  情绪标签：{output['sentiment']}")
    print(f"  摘要：\n{output['summary']}")
    print("=" * 60)