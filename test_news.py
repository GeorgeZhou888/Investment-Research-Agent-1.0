# test_news.py —— AkShare 新闻接口探路 + 清洗脚本（Phase 2.2）
# 用途：拉取新闻 → 筛选最近 N 天 → 清洗拼接成可喂给 LLM 的纯文本

import akshare as ak
import pandas as pd                  # 需要用 pandas 做时间转换与筛选
from datetime import datetime, timedelta  # timedelta 用于做"今天减 N 天"的日期计算

# ----------------------------------------------------------------------
# 把"清洗逻辑"封装成独立函数。
# 设计原则同 Phase 1：函数签名 (输入 DataFrame，输出 str) 固定下来，
# Phase 2.3 接 LLM 时直接调用它，不用重写。
# ----------------------------------------------------------------------
def clean_news_to_text(news_df: pd.DataFrame, recent_days: int = 3,
                        max_items: int = 8, content_limit: int = 150) -> str:
    """
    把 AkShare 返回的新闻 DataFrame 清洗成一段纯文本。
    参数:
        news_df:       ak.stock_news_em 返回的原始表格
        recent_days:   只保留最近多少天的新闻（默认 3 天）
        max_items:     最多保留多少条（默认 8 条，防止文本过长烧 token）
        content_limit: 每条新闻正文最多保留多少字（默认 150 字）
    返回:
        一段带序号的结构化纯文本字符串；若无符合条件的新闻，返回空字符串 ""
    """
    # --- 1. 把"发布时间"列从字符串转成 pandas 的时间类型 ---
    # errors="coerce" 表示：万一某行时间格式不合法，不报错，转成空值(NaT)
    news_df = news_df.copy()  # 复制一份再改，不污染传入的原始表格（好习惯）
    news_df["发布时间"] = pd.to_datetime(news_df["发布时间"], errors="coerce")

    # --- 2. 计算时间下限：今天往前推 recent_days 天 ---
    # datetime.now() 是当前时刻；减去 timedelta(days=N) 得到 N 天前的时刻
    cutoff = datetime.now() - timedelta(days=recent_days)

    # --- 3. 布尔索引筛选：只留发布时间 >= cutoff 的行 ---
    # news_df["发布时间"] >= cutoff 会生成一列 True/False
    # 用它框住 news_df，留下 True 的那些行
    recent_df = news_df[news_df["发布时间"] >= cutoff]

    # --- 4. 按时间倒序排列（最新的在前），再截取前 max_items 条 ---
    recent_df = recent_df.sort_values("发布时间", ascending=False).head(max_items)

    # --- 5. 若筛完一条都不剩，直接返回空字符串，交给调用方处理 ---
    if recent_df.empty:
        return ""

    # --- 6. 逐行遍历，把每条新闻拼成 "[序号] 标题 + 时间 + 正文摘要" 的格式 ---
    lines = []  # 用列表暂存每条新闻的文本块，最后统一拼接
    # enumerate 在遍历时附带一个从 1 开始的序号 idx
    # iterrows() 逐行返回 (行索引, 行数据)，我们只要行数据 row
    for idx, (_, row) in enumerate(recent_df.iterrows(), start=1):
        title = row["新闻标题"]
        # 时间转成字符串，只保留到分钟，够用了
        pub_time = row["发布时间"].strftime("%Y-%m-%d %H:%M")
        # 正文做截断：取前 content_limit 个字符，超出的丢掉
        content = str(row["新闻内容"])[:content_limit]
        # 拼成一个文本块
        block = f"[{idx}] {title}（{pub_time}）\n    摘要：{content}"
        lines.append(block)

    # 用换行符把所有文本块连成一整段
    return "\n".join(lines)


# ======================================================================
# 以下是测试主流程：拉数据 → 清洗 → 打印结果
# ======================================================================
test_code = "600519"
print(f"开始拉取股票 {test_code} 的新闻数据……")

# 拉原始数据
news_df = ak.stock_news_em(symbol=test_code)
print(f"原始数据：共 {news_df.shape[0]} 条新闻。")

# 调用清洗函数
cleaned_text = clean_news_to_text(news_df, recent_days=3)

# 打印清洗结果
print("=" * 60)
if cleaned_text == "":
    # 注意：如果最近 3 天确实没新闻，这里会走到空分支，属正常现象
    print("最近 3 天没有符合条件的新闻。可尝试调大 recent_days 参数。")
else:
    print("清洗后的新闻文本（这就是将来要喂给 LLM 的内容）：")
    print(cleaned_text)
print("=" * 60)