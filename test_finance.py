# test_finance.py —— 财务指标提取与清洗脚本（Phase 3.2）
# 用途：从 86 字段的财务指标大表中，筛出年报 + 巴菲特核心指标，清洗成精简文本

import akshare as ak
import pandas as pd

# ----------------------------------------------------------------------
# 把"清洗逻辑"封装成独立函数（设计原则同 Step 2.2 的 clean_news_to_text）：
# 函数签名固定为 (输入 DataFrame -> 输出 str)，Step 3.3 接 Agent 时直接复用
# ----------------------------------------------------------------------

# 巴菲特视角核心指标清单。
# 这里的字符串必须与 AkShare 返回的列名【一字不差】，否则会 KeyError。
# 以下 8 个均来自 Step 3.1 真实日志，已逐一核对。
# 注意：这里特意【不】用"销售毛利率(%)"——经实测该字段在本接口中长期为空。
# 改用"主营业务成本率(%)"，它有稳定数据，且 毛利率 = 100 - 成本率，
# 在清洗时换算回毛利率喂给 LLM。
CORE_INDICATORS = [
    "加权净资产收益率(%)",          # ROE —— 巴菲特最看重的盈利能力指标
    "主营业务成本率(%)",            # 成本率 —— 后续换算成毛利率（护城河/定价权）
    "销售净利率(%)",                # 净利率 —— 反映最终赚钱效率
    "主营业务收入增长率(%)",        # 营收增速 —— 成长性
    "净利润增长率(%)",              # 净利润增速 —— 成长性
    "资产负债率(%)",                # 负债率 —— 财务安全
    "流动比率",                     # 流动比率 —— 短期偿债能力
    "经营现金净流量与净利润的比率(%)",  # 现金流 / 净利润 —— 利润含金量
]


def clean_finance_to_text(indicator_df: pd.DataFrame, recent_years: int = 4) -> str:
    """
    把财务指标大表清洗成精简文本。
    参数:
        indicator_df: ak.stock_financial_analysis_indicator 返回的原始表
        recent_years: 保留最近多少个年度（默认 4 年）
    返回:
        按年份纵向排列的精简文本；若无年报数据返回空字符串 ""
    """
    df = indicator_df.copy()  # 复制防污染原表

    # --- 0. 关键修复：把"日期"列无条件转成字符串类型 ---
    # AkShare 返回的"日期"列可能是 datetime 类型，也可能是字符串，
    # datetime 类型没有 .str 访问器，直接用会报错。
    # astype(str) 对任何类型都适用：本就是字符串则不变，
    # 是 datetime 则转成 "2021-12-31" 这种文本，从根上消除类型不确定性。
    df["日期"] = df["日期"].astype(str)

    # --- 1. 只保留"年报"行：报告期日期以 "12-31" 结尾的才是年报 ---
    # 经过上一步，df["日期"] 现在一定是字符串，.str 访问器可安全使用
    # .str.endswith("12-31") 生成一列 True/False，框出年报行
    annual_df = df[df["日期"].str.endswith("12-31")]

    # --- 2. 按日期升序排列（老年份在前），再取最近 recent_years 个 ---
    # tail(N) 取末尾 N 行，也就是最近的 N 个年度
    annual_df = annual_df.sort_values("日期").tail(recent_years)

    # --- 3. 若一条年报都没有，返回空串交给调用方处理 ---
    if annual_df.empty:
        return ""

    # --- 4. 逐年拼接成文本 ---
    lines = []
    for _, row in annual_df.iterrows():
        # 年报日期形如 "2024-12-31"，取前 4 位当年份标签
        year = row["日期"][:4]
        # 收集该年度每个核心指标的 "指标名: 值"
        parts = []
        for col in CORE_INDICATORS:
            # 用 row.get(col) 安全取值：万一某列不存在，返回 None 而不报错
            val = row.get(col)
            # 财务数据可能有缺失值(NaN)，pd.isna 判断是否为缺失
            if val is None or pd.isna(val):
                # 缺失时也要给出可读标签
                if col == "主营业务成本率(%)":
                    parts.append("销售毛利率(%)=数据缺失")
                else:
                    parts.append(f"{col}=数据缺失")
            else:
                # 特殊处理：把"主营业务成本率"换算成"销售毛利率"再写入
                # 毛利率 = 100 - 成本率；round(..., 2) 保留两位小数
                if col == "主营业务成本率(%)":
                    gross_margin = round(100 - float(val), 2)
                    parts.append(f"销售毛利率(%)={gross_margin}")
                else:
                    parts.append(f"{col}={val}")
        # 把该年度所有指标拼成一行，用 " | " 分隔
        lines.append(f"【{year}年报】" + " | ".join(parts))

    # 用换行连接各年度
    return "\n".join(lines)


# ======================================================================
# 测试主流程
# ======================================================================
if __name__ == "__main__":
    test_code = "600519"
    print(f"开始拉取并清洗 {test_code} 的财务指标……")

    # 拉原始大表（逻辑同 Step 3.1）
    indicator_df = ak.stock_financial_analysis_indicator(
        symbol=test_code, start_year="2021"
    )
    print(f"原始数据：{indicator_df.shape[0]} 个报告期。")

    # 调用清洗函数
    cleaned = clean_finance_to_text(indicator_df, recent_years=4)

    print("=" * 60)
    if cleaned == "":
        print("未提取到任何年报数据。")
    else:
        print("清洗后的财务文本（将来要喂给巴菲特 Agent 的内容）：")
        print(cleaned)
    print("=" * 60)