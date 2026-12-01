"""Streamlit Cloud 入口兼容层。

Cloud 应用的 Main file path 仍是 app.py；主页逻辑在 0_主页.py。
app/ 是前端组件包，Python 中包优先于同名模块，`from app.components...` 不受影响。
"""
import os
from pathlib import Path

# 云端标记：页面据此关闭 API 补数等"本地才成立"的行为
os.environ.setdefault("MARKET_PULSE_CLOUD", "1")

# 云端首次启动：没有 DB 就用 data/cloud/*.parquet 重建（约 10-40 秒）
import streamlit as _st

from scripts.bootstrap_cloud import ensure as _ensure_db

if "db_ready" not in _st.session_state:
    _st.session_state["db_ready"] = True
    try:
        with _st.spinner("首次启动：正在从云端数据重建行情库（约 10-40 秒）…"):
            _ensure_db()
    except Exception as _e:  # noqa: BLE001
        _st.error(
            "云端数据初始化失败："
            f"{type(_e).__name__}: {str(_e)[:200]}\n\n"
            "常见原因：内存不足 / data/cloud 下的 parquet 缺失。"
            "本地运行不受影响。"
        )
        _st.stop()

_home = Path(__file__).with_name("0_主页.py")
exec(compile(_home.read_text(encoding="utf-8"), str(_home), "exec"))
