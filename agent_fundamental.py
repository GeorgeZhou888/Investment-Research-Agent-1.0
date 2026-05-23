# agent_fundamental.py —— 长线基本面分析 Agent（巴菲特视角，Phase 3.3）
# 职责：输入股票代码，输出该标的的深度价值研报（dict）
# 本模块是"后端 Agent"，与前端 app.py 解耦

import os
import akshare as ak
import pandas as pd
from datetime import datetime
from openai import OpenAI
from dotenv import load_dotenv

load_dotenv()  # 模块导入时加载一次 .env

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

# ----------------------------------------------------------------------
# 核心指标清单（直接搬运 Step 3.2 已验证通过的最终版本）
# 用"主营业务成本率"替代为空的"销售毛利率"，清洗时换算
# ----------------------------------------------------------------------
CORE_INDICATORS = [
    "加权净资产收益率(%)",
    "主营业务成本率(%)",
    "销售净利率(%)",
    "主营业务收入增长率(%)",
    "净利润增长率(%)",
    "资产负债率(%)",
    "流动比率",
    "经营现金净流量与净利润的比率(%)",
]


# ======================================================================
# 函数 1：拉财务指标 + 清洗（搬运 Step 3.2 验证通过的逻辑）
# ======================================================================
def _fetch_and_clean_finance(code: str, recent_years: int = 4) -> str:
    """拉取并清洗财务指标，返回精简文本；无年报数据返回空字符串。"""
    # 拉原始大表。start_year 取 5 年前，保证能覆盖 recent_years 个完整年报
    start_year = str(datetime.now().year - 5)
    indicator_df = ak.stock_financial_analysis_indicator(
        symbol=code, start_year=start_year
    )

    df = indicator_df.copy()
    # 日期列强制转字符串（Step 3.2 修复点：防 datetime 类型导致 .str 报错）
    df["日期"] = df["日期"].astype(str)

    # 只保留年报行（12-31 结尾），按日期升序后取最近 recent_years 个
    annual_df = df[df["日期"].str.endswith("12-31")]
    annual_df = annual_df.sort_values("日期").tail(recent_years)

    if annual_df.empty:
        return ""

    # 逐年拼接，并把成本率换算成毛利率
    lines = []
    for _, row in annual_df.iterrows():
        year = row["日期"][:4]
        parts = []
        for col in CORE_INDICATORS:
            val = row.get(col)
            if val is None or pd.isna(val):
                label = "销售毛利率(%)" if col == "主营业务成本率(%)" else col
                parts.append(f"{label}=数据缺失")
            else:
                if col == "主营业务成本率(%)":
                    gross_margin = round(100 - float(val), 2)
                    parts.append(f"销售毛利率(%)={gross_margin}")
                else:
                    parts.append(f"{col}={val}")
        lines.append(f"【{year}年报】" + " | ".join(parts))
    return "\n".join(lines)


# ======================================================================
# 函数 2：调用 DeepSeek 生成巴菲特视角研报
# ======================================================================
def _generate_report_with_llm(code: str, finance_text: str) -> str:
    """把财务文本喂给 DeepSeek，返回 Markdown 格式的研报正文字符串。"""
    client = OpenAI(
        api_key=_get_api_key(),
        base_url="https://api.deepseek.com"
    )

    # --- system prompt：把巴菲特方法论 + 输出结构 + 数据纪律全部规定死 ---
    system_prompt = (
        "你是一位信奉沃伦·巴菲特价值投资理念的资深基本面分析师。"
        "你会收到某只A股近几年的核心财务指标，需据此撰写一份深度价值研报。\n"
        "分析必须聚焦：企业护城河、长期盈利能力的稳定性、财务结构的安全性、"
        "增长的可持续性，以及当前是否具备安全边际。\n"
        "【输出纪律】只能基于我提供的财务数据进行推理，严禁编造数据中不存在的"
        "具体数字；股价/估值数据未提供，故估值部分只做定性判断。\n"
        "【输出格式】必须用Markdown，严格按以下五个二级标题章节组织：\n"
        "## 一、护城河分析\n## 二、盈利能力\n## 三、财务健康度\n"
        "## 四、风险与隐忧\n## 五、投资结论\n"
        "每个章节2-4句话，结论章节给出'值得长期关注/需观望/暂时回避'之一的明确倾向。\n"
        "【重要】直接以'## 一、护城河分析'作为第一行开始输出，"
        "禁止任何开场白、寒暄或'好的'之类的引导语。"
    )

    user_prompt = (
        f"股票代码：{code}\n\n"
        f"近几年核心财务指标如下：\n{finance_text}"
    )

    response = client.chat.completions.create(
        model="deepseek-chat",
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        # 本步不强制 JSON：研报是给人读的整段 Markdown，不需要结构化解析
        stream=False,
    )

    # 直接返回模型生成的 Markdown 正文文本
    return response.choices[0].message.content


# ======================================================================
# 函数 3：对外总入口 —— 完整的"长线价值分析 Agent"
# ======================================================================
def run_fundamental_agent(code: str, progress_callback=None) -> dict:
    """
    长线基本面 Agent 主入口。
    参数:
        code: 6 位 A 股代码
        progress_callback: 可选。一个"接收字符串"的函数。
            Agent 会在各阶段开始时调用它，把当前进度说明传出去。
            若不传（默认 None），Agent 就静默运行（命令行自测时用不到）。
    返回:
        dict，结构同 Phase 1 的 mock_fundamental_report：{ generated_at, report }
    """
    now_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    # 内部小工具：统一封装"汇报进度"这个动作
    # 只有调用方真的传了 callback，才去调用它，否则什么都不做（防 None 报错）
    def _report(msg: str):
        if progress_callback is not None:
            progress_callback(msg)

    # --- 阶段 1：拉取并清洗财务数据 ---
    _report("阶段 1/2：正在拉取并清洗财务数据……")
    finance_text = _fetch_and_clean_finance(code)

    # 无财务数据则直接返回提示，不浪费 LLM 调用
    if finance_text == "":
        return {
            "generated_at": now_str,
            "report": f"未能获取到标的 {code} 的年度财务数据，无法生成基本面研报。",
        }

    # --- 阶段 2：调用大模型生成研报（耗时大头）---
    _report("阶段 2/2：财务数据就绪，正在调用大模型撰写研报（约 15~40 秒）……")
    report_text = _generate_report_with_llm(code, finance_text)

    # 汇报收尾
    _report("研报生成完成。")

    return {
        "generated_at": now_str,
        "report": report_text,
    }


# ======================================================================
# 自测入口：直接运行本文件时才执行；被 app.py import 时不执行
# ======================================================================
if __name__ == "__main__":
    test_code = "600519"
    print(f"开始运行长线基本面 Agent，标的：{test_code} ……")
    print("（拉财务数据 + 调用 DeepSeek 生成研报，约需 15~40 秒，请稍候）")

    output = run_fundamental_agent(test_code)

    print("=" * 60)
    print(f"生成时间：{output['generated_at']}")
    print("研报正文：\n")
    print(output["report"])
    print("=" * 60)