# Next AI Judge（ML-Powered OKX Quantitative System）

> 几个以前写的 OKX 量化交易的小脚本，本项目皆在于探索量化交易及多层次的 OKX 永续合约自动化交易解决方案，从基础的逻辑判定到基于机器学习的波动率预测，本项目提供了一套完整的生产级交易工具链
>
> 注意：本项目编写于 2025 年 5 月，相关代码可能已经过时，开源是因为有更好的交易策略故把旧的交易策略放出来参考

## 脚本说明

- okx_judge.py

**定位**：轻量级信号判定工具。

**场景**：用于快速验证指标逻辑（如金叉/死叉）在实时行情中的表现。

**特点**：纯逻辑驱动，本项目第一个手写脚本。

- okx_traditional.py

**定位**：实盘自动化交易机器人

**核心**：EMA 趋势过滤 + 布林带均值回归 + ATR 动态调仓

**技术**：基于 `ThreadPoolExecutor` 的多线程并发，内置飞书告警与 72h 日志轮转

- okx_xgboost.py

**定位**：智能量化决策平台

**黑科技**：集成 **XGBoost 机器学习模型**

**功能**：实时特征工程、在线模型重训、AI 预测未来波动率，并配备账户级**硬熔断机制**

## 安装

先安装几个依赖吧

```bash
pip install pandas numpy matplotlib ta-lib xgboost scikit-learn okx-python colorama requests joblib
```

然后配置一下文件，建议直接上模拟盘，来回测数据

```json
{
    "okx": {
        "flag": "1",
        "apiKey": "XXXX",
        "secret": "XXXX",
        "password": "XXXX",
        "leverage": 1.0,
        "stop_loss_pct": 2,
        "low_trail_stop_loss_pct": 0.2,
        "trail_stop_loss_pct": 0.2,
        "higher_trail_stop_loss_pct": 0.25,
        "low_trail_profit_threshold": 0.3,
        "first_trail_profit_threshold": 1.0,
        "second_trail_profit_threshold": 3.0,
        "blacklist": ["ETH/USDT:USDT","BTC/USDT:USDT"],
        "all_stop_loss_pct": 0.2,
        "all_low_trail_stop_loss_pct": 0.1,
        "all_trail_stop_loss_pct": 0.2,
        "all_higher_trail_stop_loss_pct": 0.25,
        "all_low_trail_profit_threshold": 0.1,
        "all_first_trail_profit_threshold": 1.0,
        "all_second_trail_profit_threshold": 3.0
    },
    "feishu_webhook": "https://open.feishu.cn/open-apis/bot/v2/hook/XXXX",
    "monitor_interval": 10,
    "leverage": 100,
    "tradingPairs": {
        "BTC-USDT-SWAP": {
            "long_amount_usdt": 10000,
            "short_amount_usdt": 10000,
            "value_multiplier": 3,
            "ema": 0
        }
    }
}
```

## 部分交易逻辑流

1. **数据层**：从 OKX Rest/Websocket 获取 OHLCV 高频数据
2. **特征层**：通过 `TA-Lib` 计算 RSI、MACD、ATR 等 20+ 维度特征
3. **决策层**：
   - 基础版：执行 EMA/Bollinger 几何判定
   - AI 版：XGBoost 输出波动率概率分布
4. **风控层**：执行单日回撤熔断检查
5. **执行层**：通过 OKX V5 接口下发限价单

# 参考代码

感谢大佬开源分享策略，吃水不忘挖井人

- https://github.com/huojichuanqi/jiezhen
- https://github.com/huojichuanqi/Kronos
- https://github.com/huojichuanqi/buou_trail
- https://github.com/huojichuanqi/buou_grid
- https://github.com/huojichuanqi/dongliang

# 关于 PR

如果您对量化感兴趣，欢迎电联作者！
