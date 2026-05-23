# app.py —— 双智能体金融投资助手主入口（Phase 1.2 三区静态骨架版）
import streamlit as st
import threading                                     # Python 标准库，用于创建后台线程
from datetime import datetime  # 用于给每份 Mock 报告打上生成时间戳
from agent_sentiment import run_sentiment_agent  # 导入短线情绪 Agent
from agent_fundamental import run_fundamental_agent  # 导入长线基本面 Agent

# 页面级配置：必须是第一个 streamlit 命令
st.set_page_config(
    page_title="双智能体金融投资助手",
    layout="wide"
)

# ======================================================================
# 后台工作函数：在独立线程中运行长线基本面 Agent
# ----------------------------------------------------------------------
# 【铁律】本函数运行在后台线程里，绝对禁止调用任何 st.xxx ——
# 后台线程没有 Streamlit 运行上下文，调用 st.* 会出错。
# 它只允许读写传进来的普通字典 task_state，靠这个字典与主线程通信。
# ======================================================================
def _fundamental_worker(code: str, task_state: dict):
    """
    参数:
        code:       6 位股票代码
        task_state: 一个普通字典，充当"任务状态板"。本函数把进度/结果/错误写进它，
                    主线程则读取它来决定页面显示什么。
    """
    try:
        # 进度回调：Agent 每汇报一个阶段，就把这句话写进状态板的 progress 字段
        # 注意这里写的是字典，不是 st.write —— 符合"后台线程不碰 st.*"的铁律
        def cb(msg: str):
            task_state["progress"] = msg

        # 调用长线 Agent。它内部是同步阻塞的（约 15~40 秒），
        # 但因为整段代码运行在后台线程，不会卡住主线程 / 页面
        result = run_fundamental_agent(code, progress_callback=cb)

        # 成功：把结果写入状态板，并把状态标记为 done
        task_state["result"] = result
        task_state["status"] = "done"
    except Exception as e:
        # 失败：把错误信息写入状态板，状态标记为 error
        task_state["error"] = str(e)
        task_state["status"] = "error"

# ======================================================================
# 区域 1：标的锁定区
# ======================================================================
with st.container(border=True):
    st.subheader("🎯 区域 1：标的锁定区")

    # ------------------------------------------------------------------
    # 状态初始化：第一次进入页面时，session_state 里还没有 "locked_code" 这个键
    # 必须用 if 判断后赋初值，否则后面读取时会抛 KeyError
    # 这是 streamlit 项目的标准写法，几乎每个跨交互的状态字段都要这样初始化一次
    # ------------------------------------------------------------------
    if "locked_code" not in st.session_state:
        st.session_state["locked_code"] = ""  # 初始为空字符串，表示"尚未锁定任何标的"

    # ------------------------------------------------------------------
    # 输入框：用 st.text_input 创建一个单行文本输入控件
    # - 第一个参数是显示在输入框上方的标签文字
    # - value 参数是输入框的默认值，这里给一个常见的茅台代码方便测试
    # - max_chars 限制最多输入 6 位，A 股代码就是 6 位数字
    # 返回值是当前输入框里的内容（字符串）
    # ------------------------------------------------------------------
    code_input = st.text_input(
        label="请输入 A 股标的代码（6 位数字，例如：600519 贵州茅台 / 000001 平安银行）",
        value="600519",
        max_chars=6
    )

    # ------------------------------------------------------------------
    # 按钮：st.button 返回一个布尔值
    # - 用户在本次 rerun 中点击了按钮 → 返回 True
    # - 没点 / 其他控件触发的 rerun → 返回 False
    # 因此判断 if st.button(...) 本质上是在判断"本次 rerun 是不是由这个按钮触发的"
    # ------------------------------------------------------------------
    if st.button("🔒 锁定标的", type="primary"):
        # 简单做一次输入校验：A 股代码必须是 6 位纯数字
        # str.isdigit() 判断字符串是否全部由数字字符组成
        if len(code_input) == 6 and code_input.isdigit():
            # 校验通过：写入 session_state，实现"跨交互持久化"
            st.session_state["locked_code"] = code_input
        else:
            # 校验失败：用 st.error 弹一个红色错误条，但不修改 session_state
            # 这样原来已锁定的标的不会被错误输入冲掉
            st.error("代码格式不正确：必须是 6 位纯数字。请重新输入。")

    # ------------------------------------------------------------------
    # 状态展示：无论本次 rerun 是不是按钮触发的，都从 session_state 读取并展示
    # 这种"写入与展示分离"的写法，是 streamlit 状态管理的标准范式
    # ------------------------------------------------------------------
    if st.session_state["locked_code"]:
        # st.success 渲染一个绿色提示条，视觉上表示"成功状态"
        st.success(f"✅ 当前锁定标的：**{st.session_state['locked_code']}**")
    else:
        # st.info 渲染一个蓝色提示条，视觉上表示"中性信息"
        st.info("ℹ️ 尚未锁定任何标的，请在上方输入代码并点击锁定。")

# st.divider 渲染一条水平分隔线，纯视觉用途
st.divider()

# ======================================================================
# 区域 2：短期冲击与市场情绪预测区
# ======================================================================
with st.container(border=True):
    st.subheader("⚡ 区域 2：短期冲击与市场情绪预测")

    # 状态初始化：本区域的"最近一次报告"存在这个 key 下
    # 值的类型设计为 dict 或 None，None 表示"还没生成过"
    if "sentiment_result" not in st.session_state:
        st.session_state["sentiment_result"] = None

    # 关键按钮：key 参数显式指定，避免和后面区域3 的按钮发生 widget id 冲突
    # （streamlit 内部用 key 区分组件实例；多按钮时养成显式给 key 的习惯）
    if st.button("🔄 更新今日动态", key="btn_sentiment"):
        # 前置校验：必须先在区域1 锁定标的
        if not st.session_state.get("locked_code"):
            st.warning("⚠️ 请先在区域1 锁定一个标的，再更新动态。")
        else:
            # 取出当前锁定的标的代码
            code = st.session_state["locked_code"]

            # try / except 把真实 Agent 调用包起来：
            # 这是"防弹架构"的关键 —— 即使 Agent 因网络/接口异常崩了，
            # 异常也会被 except 捕获，只在本区域弹错误条，
            # 绝不会让整个页面（含区域1、区域3）跟着崩溃
            try:
                # st.spinner 是上下文管理器：with 块内代码执行期间，
                # 页面上会显示转圈 + 提示文字；代码执行完，提示自动消失
                with st.spinner(f"正在分析 {code} 的近期新闻，请稍候（约 5~15 秒）……"):
                    # 调用真实的短线情绪 Agent，替换掉原来的 mock 函数
                    result = run_sentiment_agent(code)
                # 成功拿到结果 → 写入 session_state 持久化
                st.session_state["sentiment_result"] = result
            except Exception as e:
                # 捕获任何异常：网络超时、接口失效、JSON 解析失败等都会落到这里
                # st.error 在本区域弹红色错误条；str(e) 把异常信息转成文字给用户看
                st.error(f"❌ 情绪分析失败：{e}")
                # 注意：这里不修改 session_state["sentiment_result"]，
                # 所以如果之前成功生成过报告，旧报告依然完整保留在页面上

    # 展示逻辑：始终从 session_state 读取并渲染，与按钮点击事件解耦
    # 这样将来用户点区域3 的按钮触发 rerun 时，本区域已有的结果不会丢
    sentiment = st.session_state["sentiment_result"]
    if sentiment is None:
        st.info("ℹ️ 尚未生成情绪报告。点击上方按钮以更新。")
    else:
        # st.caption 用小灰字展示元信息（生成时间），不抢正文焦点
        st.caption(f"⏱️ 生成时间：{sentiment['generated_at']}")
        # st.metric 用大字突出一个关键指标；适合放"情绪标签"这种核心结论
        st.metric(label="今日情绪", value=sentiment["sentiment"])
        # st.write 自动识别字符串中的换行；正文用它即可
        st.write(sentiment["summary"])

# ======================================================================
# 区域 3：长期基本面分析区（后台线程 + 片段自动刷新版）
# ======================================================================
with st.container(border=True):
    st.subheader("🏛️ 区域 3：长期基本面分析（巴菲特视角）")

    # 状态板初始化（逻辑同 4.2）
    if "fundamental_task" not in st.session_state:
        st.session_state["fundamental_task"] = {"status": "idle"}

    task = st.session_state["fundamental_task"]

    # 按钮放在【片段之外】：点击它会触发整个脚本的完整重跑，
    # 从而让下面的 refresh_interval 被重新计算 —— 这是自动刷新得以启动的前提。
    if st.button("📊 更新基本面报告", key="btn_fundamental"):
        if not st.session_state.get("locked_code"):
            st.warning("⚠️ 请先在区域1 锁定一个标的，再更新基本面报告。")
        elif task["status"] == "running":
            # 已有任务在跑，禁止重复开线程
            st.warning("⚠️ 已有研报任务在后台运行中，请等待其完成。")
        else:
            code = st.session_state["locked_code"]
            new_task = {
                "status": "running",
                "progress": "任务已启动，正在初始化……",
                "result": None,
                "error": None,
            }
            st.session_state["fundamental_task"] = new_task
            # 启动后台线程（逻辑同 4.2）
            worker = threading.Thread(
                target=_fundamental_worker,
                args=(code, new_task),
                daemon=True,
            )
            worker.start()
            task = new_task

    # 计算刷新间隔：
    #   任务运行中 -> "2s"，下面的片段每 2 秒自动重跑一次
    #   其它状态   -> None，片段不自动刷新（避免任务结束后还空转）
    refresh_interval = "2s" if task["status"] == "running" else None

    # @st.fragment 把被装饰的函数变成一个"片段"：
    #   - run_every=refresh_interval：片段按该间隔自动重跑
    #   - 核心特性：片段自动重跑时【只有片段本身重跑】，
    #     不会带动整个脚本，区域1、区域2 完全不受影响
    @st.fragment(run_every=refresh_interval)
    def render_fundamental_area():
        # 每次片段重跑都重新读状态板 —— 后台线程会持续往里写最新进度/结果
        task = st.session_state["fundamental_task"]
        status = task["status"]

        # 停轮询判断：
        # 若当前处于自动刷新模式(refresh_interval 不为 None)，且任务已结束，
        # 则触发一次完整脚本重跑。完整重跑后 refresh_interval 会变成 None，
        # 片段不再自动刷新。st.rerun() 会立即中断本次执行，干净利落。
        if refresh_interval is not None and status in ("done", "error"):
            st.rerun()

        # 按状态板渲染对应内容
        if status == "idle":
            st.info("ℹ️ 尚未生成基本面报告。点击上方按钮以更新。")
        elif status == "running":
            st.info(f"⏳ 后台生成中：{task.get('progress', '')}")
            st.caption("研报正在后台线程生成，期间可正常操作其他区域，进度每 2 秒自动刷新。")
        elif status == "error":
            st.error(f"❌ 基本面研报生成失败：{task.get('error', '未知错误')}")
        elif status == "done":
            result = task["result"]
            st.caption(f"⏱️ 生成时间：{result['generated_at']}")
            st.markdown(result["report"])

    # 调用片段函数，使其渲染到页面上
    render_fundamental_area()