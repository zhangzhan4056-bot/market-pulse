"""配置管理 - API key 和 symbol 映射"""

import os
from pathlib import Path


def get_api_key() -> str:
    """获取 Twelve Data API key

    优先级：
    1. Streamlit secrets (st.secrets["TWELVEDATA_API_KEY"])
    2. 环境变量 TWELVEDATA_API_KEY
    3. ~/.local/bin/finquote.conf
    """
    # Streamlit Cloud secrets
    try:
        import streamlit as st
        key = st.secrets.get("TWELVEDATA_API_KEY")
        if key:
            return key
    except (ImportError, AttributeError, FileNotFoundError):
        pass

    # 环境变量
    key = os.environ.get("TWELVEDATA_API_KEY")
    if key:
        return key

    # 配置文件（支持 key=value 格式和纯 key 格式）
    conf_path = Path.home() / ".local" / "bin" / "finquote.conf"
    if conf_path.exists():
        for line in conf_path.read_text().strip().splitlines():
            line = line.strip()
            if line and not line.startswith("#"):
                if "=" in line:
                    return line.split("=", 1)[1].strip()
                return line

    raise ValueError(
        "未找到 Twelve Data API key。"
        "请在 Streamlit Cloud Settings → Secrets 中配置 TWELVEDATA_API_KEY"
    )


# 大类资产 symbol 映射
ASSETS = {
    # 美股大类资产（以美股为主）
    "us_equity": {
        "SPY": "标普500 ETF",
        "QQQ": "纳斯达克100 ETF",
    },
    "us_international": {
        "EFA": "MSCI发达市场 ETF",
        "EEM": "MSCI新兴市场 ETF",
    },
    "us_bond": {
        "TLT": "20年期国债 ETF（替代 TNX）",
        "SHY": "1-3年短债 ETF（现金代理）",
    },
    "us_oil": {
        "CL": "WTI原油期货",
    },
    "us_commodity": {
        "GLD": "黄金ETF",
    },
    # A股指数（受美股影响大，作为辅助观测）
    "cn_equity": {
        "399006": "创业板指",
        "000688": "科创50",
        "000300": "沪深300",
        "399813": "国证半导体",
        "399986": "中证银行",
        "399989": "中证医疗",
        "000932": "中证消费",
        "399396": "国证有色",
        "399809": "煤炭",
        "399393": "国证地产",
    },
    # 其他亚太指数
    "global_equity": {
        "日经225": "日经225",
        "KOSPI": "韩国KOSPI",
    },
    # 美股板块 ETF（用于赛道分析）
    "us_sectors": {
        "XLK": "科技",
        "XLF": "金融",
        "XLE": "能源",
        "XLV": "医疗",
        "XLI": "工业",
        "XLP": "消费必需",
        "XLY": "可选消费",
        "XLU": "公用事业",
        "XLRE": "房地产",
        "XLB": "材料",
        "XLC": "通信",
    },
}

# 所有美股 symbol（含国际宽基与短债）
US_SYMBOLS = {
    sym: desc
    for category in ["us_equity", "us_international", "us_bond", "us_oil", "us_commodity"]
    for sym, desc in ASSETS[category].items()
}

# 所有 A股 symbol
CN_SYMBOLS = ASSETS["cn_equity"]

# 全球指数 symbol（日韩等）
GLOBAL_SYMBOLS = ASSETS["global_equity"]

# 美股板块 ETF symbol
US_SECTORS_SYMBOLS = ASSETS["us_sectors"]

# 美股个股宇宙（成长动量策略专用，不进 STRATEGY_UNIVERSE，避免污染 ETF 策略）
# 2019 年市值前列 + 已知落后股（INTC/GE/T/PFE 等），降低幸存者偏差
US_STOCK_UNIVERSE = {
    # 科技/半导体
    "AAPL": "苹果", "MSFT": "微软", "AMZN": "亚马逊", "GOOGL": "谷歌",
    "META": "Meta", "NVDA": "英伟达", "AVGO": "博通", "ADBE": "Adobe",
    "CRM": "Salesforce", "ORCL": "甲骨文", "AMD": "AMD", "TSLA": "特斯拉",
    "NFLX": "奈飞", "QCOM": "高通", "TXN": "德州仪器", "AMAT": "应用材料",
    "LRCX": "拉姆研究", "MU": "美光", "INTC": "英特尔", "CSCO": "思科",
    "IBM": "IBM",
    # 消费/医药
    "COST": "好市多", "UNH": "联合健康", "V": "Visa", "MA": "万事达",
    "HD": "家得宝", "MCD": "麦当劳", "NKE": "耐克", "SBUX": "星巴克",
    "PM": "菲利普莫里斯", "JNJ": "强生", "PG": "宝洁", "KO": "可口可乐",
    "PEP": "百事", "WMT": "沃尔玛", "ABBV": "艾伯维", "MRK": "默沙东",
    "PFE": "辉瑞", "BMY": "百时美施贵宝", "LLY": "礼来",
    # 金融/能源/工业
    "JPM": "摩根大通", "BAC": "美银", "WFC": "富国", "GS": "高盛",
    "MS": "摩根士丹利", "AXP": "美国运通", "XOM": "埃克森美孚", "CVX": "雪佛龙",
    "BA": "波音", "CAT": "卡特彼勒", "HON": "霍尼韦尔", "GE": "GE",
    "T": "AT&T", "VZ": "威瑞森", "DIS": "迪士尼",
}

# 成长动量策略宇宙 = 个股 + 基准/防御代理
GROWTH_UNIVERSE = {
    **US_STOCK_UNIVERSE,
    "SPY": "标普500 ETF",
    "QQQ": "纳斯达克100 ETF",
    "SHY": "1-3年短债 ETF",
}

# 大盘母池（流动性换血的候选宇宙；生产策略仍用 55 股静态池）
# 2019 年已是大盘、持续上市的美股普通股；排除 2019 后 IPO / 外国 ADR
US_LARGE_CAP_UNIVERSE = {
    **US_STOCK_UNIVERSE,
    # 科技
    "ACN": "埃森哲", "NOW": "ServiceNow", "INTU": "直觉软件", "ADP": "安德普翰",
    "CMCSA": "康卡斯特", "CHTR": "特许通讯", "BKNG": "Booking",
    # 消费/医药
    "AMGN": "安进", "GILD": "吉利德", "MDT": "美敦力", "ISRG": "直觉外科",
    "SYK": "史赛克", "ABT": "雅培", "TMO": "赛默飞", "DHR": "丹纳赫",
    "LOW": "劳氏", "TGT": "塔吉特", "CL": "高露洁", "MO": "奥驰亚",
    # 金融/能源/工业
    "BRK.B": "伯克希尔", "C": "花旗", "BLK": "贝莱德", "SCHW": "嘉信理财",
    "SPGI": "标普全球", "MMC": "威达信", "CB": "丘博保险", "USB": "美国合众银行",
    "PNC": "PNC金融", "AON": "怡安", "UPS": "联合包裹", "UNP": "联合太平洋",
    "LMT": "洛克希德马丁", "MMM": "3M", "DE": "迪尔", "FDX": "联邦快递",
    "GD": "通用动力", "ITW": "伊利诺伊工具", "RTX": "雷神技术", "LIN": "林德",
    "NEE": "新纪元能源", "AMT": "美国电塔", "PLD": "安博", "SLB": "斯伦贝谢",
    "PSX": "菲利普斯66", "GM": "通用汽车",
}

GROWTH_WIDE_UNIVERSE = {
    **US_LARGE_CAP_UNIVERSE,
    "SPY": "标普500 ETF",
    "QQQ": "纳斯达克100 ETF",
    "SHY": "1-3年短债 ETF",
}

# 策略可交易宇宙 = 大类 + 国际 + 板块（ETF 策略共用，不含个股）
STRATEGY_UNIVERSE = {
    **US_SYMBOLS,
    **CN_SYMBOLS,
    **GLOBAL_SYMBOLS,
    **US_SECTORS_SYMBOLS,
}

# 现金代理：策略未配满的仓位买入短债，不再闲置 0% 收益
CASH_PROXY = "SHY"

# 数据黑名单：akshare 映射错误/无法修复的 symbol，读库时直接返回空
# SGP（Schering-Plough）2009 年已并入 MRK，akshare 2010-2026 返回的是别的标的
# （价格 0~1049、40 次零/正价切换），进池会污染选股
BLACKLIST_SYMBOLS = {"SGP"}

# 关注持仓（用于风险预警的特别监控）
WATCHED_HOLDINGS = {
    # 美股板块
    "XLK": {"name": "科技ETF", "type": "sector", "threshold": "sensitive"},
    # A股场外基金
    "011369": {"name": "华商均衡成长混合A", "type": "fund"},
    "000979": {"name": "景顺长城沪港深精选", "type": "fund"},
    "012922": {"name": "易方达全球成长精选C", "type": "fund"},
    "457001": {"name": "国富亚洲机会股票A", "type": "fund"},
}

# SEC EDGAR 13-F 跟踪机构列表（CIK 零填充 10 位，已验证）
THIRTEEN_F_MANAGERS = {
    "0001067983": {"name": "Berkshire Hathaway", "category": "other"},
    "0001350694": {"name": "Bridgewater Associates", "category": "hedge_fund"},
    "0001423053": {"name": "Citadel Advisors", "category": "hedge_fund"},
    "0001603466": {"name": "Point72 Asset Management", "category": "hedge_fund"},
    "0001037389": {"name": "Renaissance Technologies", "category": "hedge_fund"},
    "0001179392": {"name": "Two Sigma Investments", "category": "hedge_fund"},
    "0001273087": {"name": "Millennium Management", "category": "hedge_fund"},
    "0001009207": {"name": "D.E. Shaw & Co.", "category": "hedge_fund"},
    "0001048445": {"name": "Elliott Management", "category": "hedge_fund"},
    "0001029160": {"name": "Soros Fund Management", "category": "hedge_fund"},
    "0001167483": {"name": "Tiger Global Management", "category": "hedge_fund"},
    "0001135730": {"name": "Coatue Management", "category": "hedge_fund"},
    "0001040273": {"name": "Third Point", "category": "hedge_fund"},
    "0001336528": {"name": "Pershing Square Capital", "category": "hedge_fund"},
    "0001167557": {"name": "AQR Capital Management", "category": "hedge_fund"},
    "0001061768": {"name": "Baupost Group", "category": "hedge_fund"},
    "0001103804": {"name": "Viking Global Investors", "category": "hedge_fund"},
    "0001061165": {"name": "Lone Pine Capital", "category": "hedge_fund"},
    "0001656456": {"name": "Appaloosa Management", "category": "hedge_fund"},
    "0000921669": {"name": "Carl Icahn", "category": "other"},
}

# SEC EDGAR 配置
EDGAR_USER_AGENT = "MarketPulse research@marketpulse.com"
EDGAR_RATE_LIMIT = 0.12  # 请求间隔秒数（SEC 限制 10 req/sec）

# Twelve Data API 配置
TWELVEDATA_BASE_URL = "https://api.twelvedata.com"
TWELVEDATA_RATE_LIMIT = 8  # 每分钟请求次数（免费计划）

# 宏观指标配置（数据源：FRED - Federal Reserve Economic Data）
MACRO_INDICATORS = {
    "cpi_yoy": {
        "name": "CPI 同比",
        "unit": "%",
        "frequency": "monthly",
        "fred_series": "CPIAUCSL",  # CPI for All Urban Consumers (Index)
        "is_index": True,           # 需要计算同比变化率
    },
    "ppi": {
        "name": "PPI 同比",
        "unit": "%",
        "frequency": "monthly",
        "fred_series": "WPSFD4131", # PPI Final Demand Less Foods and Energy
        "is_index": True,
    },
    "treasury_10y": {
        "name": "10Y 国债收益率",
        "unit": "%",
        "frequency": "monthly",
        "fred_series": "GS10",      # Market Yield on U.S. Treasury Securities at 10-Year (Monthly)
    },
    "fedfunds": {
        "name": "联邦基金利率",
        "unit": "%",
        "frequency": "monthly",
        "fred_series": "FEDFUNDS",  # Federal Funds Effective Rate (Monthly)
    },
    "unemployment": {
        "name": "失业率",
        "unit": "%",
        "frequency": "monthly",
        "fred_series": "UNRATE",    # Unemployment Rate (Monthly, Seasonally Adjusted)
    },
    "vix": {
        "name": "VIX 恐慌指数",
        "unit": "点",
        "frequency": "daily",
        "fred_series": "VIXCLS",    # CBOE Volatility Index (Daily)
        "is_index": False,
    },
}

MACRO_DISPLAY_ORDER = ["cpi_yoy", "ppi", "treasury_10y", "fedfunds", "unemployment", "vix"]
MACRO_COLORS = {
    "cpi_yoy": "#ef5350",
    "ppi": "#ff9800",
    "treasury_10y": "#2196f3",
    "fedfunds": "#9c27b0",
    "unemployment": "#607d8b",
    "vix": "#d32f2f",
}
