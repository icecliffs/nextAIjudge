# -*- coding: utf-8 -*-
# @Time : 2025/5/29 14:49
# @Author : IceCliffs
# @File : ai_deepseek_okx.py
# @Software: PyCharm
# @Desc:
import json, time
import logging
import os, requests
import numpy as np
import pandas as pd
import talib
from concurrent.futures import as_completed
from concurrent.futures.thread import ThreadPoolExecutor
from okx import MarketData, PublicData
from colorama import init, Fore
from logging.handlers import TimedRotatingFileHandler
from collections import deque
import okx.Trade as Trade
import okx.Account as Account
import okx.SpreadTrading as SpreadTrading
from sklearn.preprocessing import StandardScaler
from xgboost import XGBRegressor
from datetime import datetime, timedelta
import joblib  # 用于保存/加载机器学习模型

# proxy
os.environ["http_proxy"] = "http://127.0.0.1:7890"
os.environ["https_proxy"] = "http://127.0.0.1:7890"

# 配置Logger
init(autoreset=True)
logFile = f"log/iceTrade-{time.strftime('%Y-%m-%d-%s')}.log"
logger = logging.getLogger(__name__)
logger.setLevel(logging.INFO)

file_handler = TimedRotatingFileHandler(logFile, when='midnight', interval=1, backupCount=7, encoding='utf-8')
file_handler.suffix = "%Y-%m-%d"
formatter = logging.Formatter('%(asctime)s - %(name)s - %(levelname)s - %(message)s')
file_handler.setFormatter(formatter)
logger.addHandler(file_handler)
console_handler = logging.StreamHandler()
console_handler.setFormatter(formatter)
logger.addHandler(console_handler)

with open("./config.json", "r") as f:
    config = json.load(f)


def print_colored(key, value, color=Fore.CYAN):
    print(f"{Fore.YELLOW}{key:<15}:{color}{value}")


# 配置提取
trading_pairs_config = config.get('tradingPairs', {})
instrumentInfoDict = {}
okxConfig = config['myokx']
feishuWebhook = config['feishu_webhook']
monitorInterval = config['monitor_interval']
leverageValue = config.get('leverage', 10)


# 飞书发送
def sendFeishuNotification(message: str):
    if feishuWebhook:
        headers = {'Content-Type': 'application/json'}
        data = {"msg_type": "text", "content": {"text": message}}
        response = requests.post(feishuWebhook, headers=headers, json=data)
        if response.status_code == 200:
            logger.info("飞书通知发送成功")
        else:
            logger.error(f"飞书通知发送失败: {response.text}")


# 判断是否为开平仓模式
accountAPI = Account.AccountAPI(
    okxConfig['apiKey'],
    okxConfig['secret'],
    okxConfig['password'],
    False,
    okxConfig['flag']
)

position_mode_info = accountAPI.get_account_config()
is_dual_side = position_mode_info['data'][0]['posMode'] == 'long_short_mode'


# 获取单个产品交易信息
def getSingleCoinData(name: str):
    marketDataAPI = MarketData.MarketAPI(okxConfig['flag'])
    data = marketDataAPI.get_ticker(
        instId=name
    )
    data = data['data'][0]
    print_colored("产品类型", data["instType"])
    print_colored("产品ID", data["instId"])
    print_colored("最新成交价", data["last"], Fore.GREEN)
    print_colored("最新成交量", data["lastSz"])
    print_colored("卖一价", data["askPx"], Fore.RED)
    print_colored("卖一挂单量", data["askSz"])
    print_colored("买一价", data["bidPx"], Fore.BLUE)
    print_colored("买一挂单量", data["bidSz"])
    print_colored("24h开盘价", data["open24h"])
    print_colored("24h最高价", data["high24h"], Fore.MAGENTA)
    print_colored("24h最低价", data["low24h"], Fore.CYAN)
    print_colored("24h成交量(币)", data["volCcy24h"])
    print_colored("24h成交量(张)", data["vol24h"])
    print_colored("UTC 0开盘价", data["sodUtc0"])
    print_colored("UTC+8开盘价", data["sodUtc8"])
    print_colored("时间戳(ms)", data["ts"], Fore.WHITE)


# 获取单个产品最新成交价格
def getSingleCoinDataLastPrice(name: str):
    marketDataAPI = MarketData.MarketAPI(okxConfig['flag'])
    data = marketDataAPI.get_ticker(
        instId=name
    )
    data = data['data'][0]
    lastPrice = data["last"]
    return float(lastPrice)


# 获取单个产品历史K线数据
def getSingleCoinKlineDataHistory(name: str, bar="1m", limit=100):
    marketDataAPI = MarketData.MarketAPI(okxConfig['flag'])
    data = marketDataAPI.get_candlesticks(
        instId=name,
        bar=bar,
        limit=limit
    )
    data = data['data']
    # 添加空数据校验
    if not data or len(data) < 2:
        logger.warning(f"{name} 获取的K线数据不足")
        return []
    return data


# ATR指标，根据K线来计算
def calculateATR(klines: list, period: int = 60) -> float:
    trs = deque(maxlen=period)
    for i in range(1, len(klines)):
        high = float(klines[i][2])  # 当前K线的最高价
        low = float(klines[i][3])  # 当前K线的最低价
        prev_close = float(klines[i - 1][4])  # 前一K线的收盘价
        tr = max(high - low, abs(high - prev_close), abs(low - prev_close))
        trs.append(tr)
    atr = sum(trs) / len(trs) if trs else 0  # 如果 trs 为空，则返回 0
    return atr


# 计算EMA
def calculateEMAPandas(data, period: int):
    '''
    计算EMA
    :param data: 收盘价列表
    :param period: EMA 周期
    :return: EMA 值
    '''
    df = pd.Series(data)
    ema = df.ewm(span=period, adjust=False).mean()
    return ema.iloc[-1]


# 计算振幅
def calculateAverageAmplitude(klines, period=60):
    amplitudes = []
    for i in range(len(klines) - period, len(klines)):
        high = float(klines[i][2])
        low = float(klines[i][3])
        close = float(klines[i][4])
        amplitude = ((high - low) / close) * 100
        amplitudes.append(amplitude)
    average_amplitude = sum(amplitudes) / len(amplitudes)
    return average_amplitude


# 计算布林带
def calculateBollingerBands(klines, period=20, num_std_dev=2):
    closes = [float(kline[4]) for kline in klines]
    df = pd.Series(closes)
    sma = df.rolling(window=period).mean()
    std_dev = df.rolling(window=period).std()
    upper_band = sma + (std_dev * num_std_dev)
    lower_band = sma - (std_dev * num_std_dev)
    return upper_band.iloc[-1], sma.iloc[-1], lower_band.iloc[-1]


# 止损
def stopLoss(instId: str):
    '''
    止损所有产品，取消所有挂单
    :param name:
    :return:
    '''
    tradeAPI = Trade.TradeAPI(okxConfig['apiKey'],
                              okxConfig['secret'],
                              okxConfig['password'],
                              False,
                              okxConfig['flag'])
    open_orders = tradeAPI.get_order_list(instId=instId, state='live')
    if 'data' in open_orders and open_orders['data']:
        order_ids = [order['ordId'] for order in open_orders['data']]
        for ord_id in order_ids:
            spreadAPI = SpreadTrading.SpreadTradingAPI(
                okxConfig['apiKey'],
                okxConfig['secret'],
                okxConfig['password'],
                False,
                okxConfig['flag']
            )
            spreadAPI.cancel_order(ordId=ord_id)
        logger.info(f"{instId} 挂单取消成功")
    else:
        logger.info(f"{instId} 没有挂单需要取消")


# 杠杆设置
def setLeverage(instId, leverage, mgnMode='isolated', posSide=None):
    try:
        body = {
            "instId": instId,
            "lever": str(leverage),
            "mgnMode": mgnMode
        }
        if is_dual_side and posSide:
            body["posSide"] = posSide
        if mgnMode == 'isolated' and posSide:
            body["posSide"] = posSide
        accountAPI = Account.AccountAPI(
            okxConfig['apiKey'],
            okxConfig['secret'],
            okxConfig['password'],
            False,
            okxConfig['flag']
        )
        response = accountAPI.set_leverage(**body)
        if response['code'] == '0':
            logger.info(f"杠杆已设置为 {leverage} 倍，交易对为 {instId}，保证金模式为：{mgnMode}。")
        else:
            logger.error(f"设置杠杆失败：{response['msg']}")
    except Exception as e:
        logger.error(f"设置杠杆时出错：{e}")


# 小数点计算
def roundPriceToTick(price, tick_size):
    # 计算 tick_size 的小数位数
    tick_decimals = len(f"{tick_size:.10f}".rstrip('0').split('.')[1]) if '.' in f"{tick_size:.10f}" else 0
    # 调整价格为 tick_size 的整数倍
    adjusted_price = round(price / tick_size) * tick_size
    return f"{adjusted_price:.{tick_decimals}f}"


# 下单
def placeOrder(instId, price, amount_usdt, side, pos_side=None):
    '''
    下单
    :param instId: 币种
    :param price: 下单价格
    :param amount_usdt: 以 USDT 为单位的交易金额
    :param side: 做空或做多
    :param pos_side: 仓位方向 (long/short)
    :return:
    '''
    if instId not in instrumentInfoDict:
        logger.error(f"在OKX中未找到交易对 {instId}")
        return False

    tick_size = float(instrumentInfoDict[instId]['tickSz'])
    adjusted_price = roundPriceToTick(price, tick_size)

    publicDataAPI = PublicData.PublicAPI(flag=okxConfig['flag'])

    response = publicDataAPI.get_convert_contract_coin(type='1',
                                                       instId=instId,
                                                       sz=str(amount_usdt),
                                                       px=str(adjusted_price),
                                                       unit='usdt')
    if response['code'] == '0':
        sz = response['data'][0]['sz']
        if float(sz) > 0:
            # 如果没有指定仓位方向，则根据side确定
            if not pos_side:
                pos_side = 'long' if side == 'buy' else 'short'

            setLeverage(instId, leverageValue, mgnMode='isolated', posSide=pos_side)

            tradeAPI = Trade.TradeAPI(
                okxConfig['apiKey'],
                okxConfig['secret'],
                okxConfig['password'],
                False,
                okxConfig['flag']
            )
            if is_dual_side:
                order_result = tradeAPI.place_order(
                    instId=instId,
                    tdMode='isolated',
                    posSide=pos_side,
                    side=side,
                    ordType='limit',
                    sz=sz,
                    px=str(adjusted_price)
                )
            else:
                order_result = tradeAPI.place_order(
                    instId=instId,
                    tdMode='isolated',
                    side=side,
                    ordType='limit',
                    sz=sz,
                    px=str(adjusted_price)
                )

            if order_result['code'] == '0':
                logger.info(f"下单成功: {instId} {side}@{adjusted_price} 数量:{sz}")
                return True
            else:
                logger.error(f"下单失败: {order_result['msg']}")
                return False
        else:
            logger.info(f"{instId} 计算出的合约张数太小，无法下单")
            return False
    else:
        logger.info(f"{instId} 转换失败 {response['msg']}")
        sendFeishuNotification(f"{instId} 转换失败 {response['msg']}")
        return False


# 自适应趋势跟踪策略
def adaptive_trend_strategy(klines, close_prices):
    # 计算波动率
    volatility = pd.Series(close_prices).pct_change().rolling(24).std() * 100
    volatility = volatility.iloc[-1] if not np.isnan(volatility.iloc[-1]) else 0.5

    # 动态计算最优均线周期
    fast_period = int(np.clip(30 - volatility * 10, 15, 45))
    slow_period = fast_period * 3

    # 双均线系统
    fast_ema = talib.EMA(np.array(close_prices, dtype=float), fast_period)[-1]
    slow_ema = talib.EMA(np.array(close_prices, dtype=float), slow_period)[-1]

    # 动态布林带
    upper_band, middle_band, lower_band = calculateBollingerBands(klines,
                                                                  period=int(20 + volatility * 5),
                                                                  num_std_dev=1.8 + volatility / 5)

    # 生成信号
    long_signal = (fast_ema > slow_ema) and (close_prices[-1] > upper_band)
    short_signal = (fast_ema < slow_ema) and (close_prices[-1] < lower_band)

    return {
        'long_signal': long_signal,
        'short_signal': short_signal,
        'fast_ema': fast_ema,
        'slow_ema': slow_ema,
        'upper_band': upper_band,
        'middle_band': middle_band,
        'lower_band': lower_band
    }


# 机器学习波动预测
class VolatilityPredictor:
    def __init__(self):
        self.models = {}
        self.last_trained = {}
        self.scalers = {}

    def create_features(self, df):
        """创建特征工程"""
        df['ret_1h'] = df['close'].pct_change()
        df['vol_6h'] = df['ret_1h'].rolling(6).std()
        df['vol_24h'] = df['ret_1h'].rolling(24).std()
        df['rsi'] = talib.RSI(df['close'], 14)
        df['adx'] = talib.ADX(df['high'], df['low'], df['close'], 14)
        df['obv'] = talib.OBV(df['close'], df['volume'])
        df['macd'], df['macd_signal'], _ = talib.MACD(df['close'], fastperiod=12, slowperiod=26, signalperiod=9)
        df['atr'] = talib.ATR(df['high'], df['low'], df['close'], timeperiod=14)
        return df

    def train_model(self, instId, klines):
        """训练波动率预测模型"""
        try:
            # 转换数据为DataFrame
            df = pd.DataFrame(klines,
                              columns=['timestamp', 'open', 'high', 'low', 'close', 'volume', 'vol_ccy', 'confirm'])
            df = df.apply(pd.to_numeric, errors='coerce')

            # 特征工程
            df = self.create_features(df)

            # 目标变量：未来3小时波动率
            df['target_vol'] = df['ret_1h'].shift(-3).abs().rolling(3).mean()

            # 移除空值
            df = df.dropna()

            if len(df) < 100:
                logger.warning(f"{instId} 数据不足，无法训练模型")
                return None

            # 特征和目标
            features = ['vol_6h', 'vol_24h', 'rsi', 'adx', 'volume', 'obv', 'macd', 'macd_signal', 'atr']
            X = df[features].values
            y = df['target_vol'].values

            # 标准化
            scaler = StandardScaler()
            X_scaled = scaler.fit_transform(X)

            # 训练模型
            model = XGBRegressor(n_estimators=200, learning_rate=0.05, max_depth=5, random_state=42)
            model.fit(X_scaled[:-50], y[:-50])  # 保留最新50个点用于测试

            # 保存模型和scaler
            self.models[instId] = model
            self.scalers[instId] = scaler
            self.last_trained[instId] = datetime.now()

            logger.info(f"{instId} 波动率预测模型训练完成")
            return model, scaler
        except Exception as e:
            logger.error(f"训练波动率模型失败: {e}")
            return None

    def predict_volatility(self, instId, klines):
        """预测波动率"""
        # 检查是否需要训练或重新训练模型
        if instId not in self.models or (instId in self.last_trained and
                                         datetime.now() - self.last_trained[instId] > timedelta(hours=1)):
            self.train_model(instId, klines)

        if instId not in self.models:
            return 0.02  # 默认波动率

        try:
            # 转换数据为DataFrame
            df = pd.DataFrame(klines,
                              columns=['timestamp', 'open', 'high', 'low', 'close', 'volume', 'vol_ccy', 'confirm'])
            df = df.apply(pd.to_numeric, errors='coerce')

            # 特征工程
            df = self.create_features(df)

            # 使用最新数据
            features = ['vol_6h', 'vol_24h', 'rsi', 'adx', 'volume', 'obv', 'macd', 'macd_signal', 'atr']
            X = df[features].iloc[-1:].values

            # 标准化
            X_scaled = self.scalers[instId].transform(X)

            # 预测
            pred_vol = self.models[instId].predict(X_scaled)[0]

            # 生成仓位系数 (0-1)
            volatility_factor = 1 / (1 + np.exp(3 * (pred_vol - 0.02)))

            logger.info(f"{instId} 预测波动率: {pred_vol:.4f}, 仓位系数: {volatility_factor:.2f}")
            return volatility_factor
        except Exception as e:
            logger.error(f"预测波动率失败: {e}")
            return 0.5  # 默认仓位系数


# 动态仓位管理
def dynamic_position_sizing(account_balance, volatility_factor, confidence=0.8):
    """动态仓位管理"""
    # 最大单笔风险：账户1%
    max_risk = account_balance * 0.01

    # 基础仓位计算
    base_size = max_risk / (volatility_factor * 0.03)  # 3%作为波动基准

    # 信心系数调整 (0.5-1.2)
    size = base_size * confidence

    # 最大不超过账户20%
    return min(size, account_balance * 0.2)


# 熔断机制
class CircuitBreaker:
    def __init__(self):
        self.daily_loss_limit = -0.03  # 单日最大亏损3%
        self.max_drawdown = -0.05  # 连续最大回撤5%
        self.trading_enabled = True
        self.last_check = datetime.now()

    def check_limits(self, account_balance, starting_balance, max_equity):
        """检查熔断条件"""
        # 每5分钟检查一次
        if datetime.now() - self.last_check < timedelta(minutes=5):
            return self.trading_enabled

        self.last_check = datetime.now()

        # 计算当日盈亏
        daily_pnl = (account_balance - starting_balance) / starting_balance

        # 计算回撤
        drawdown = (account_balance - max_equity) / max_equity

        # 检查当日亏损
        if daily_pnl < self.daily_loss_limit:
            self.trading_enabled = False
            logger.error(f"熔断触发: 当日亏损{daily_pnl * 100:.2f}%超过限制{self.daily_loss_limit * 100}%")
            sendFeishuNotification(
                f"交易熔断触发! 当日亏损{daily_pnl * 100:.2f}%超过限制{self.daily_loss_limit * 100}%")

        # 检查连续回撤
        elif drawdown < self.max_drawdown:
            self.trading_enabled = False
            logger.error(f"熔断触发: 账户回撤{drawdown * 100:.2f}%超过限制{self.max_drawdown * 100}%")
            sendFeishuNotification(f"交易熔断触发! 账户回撤{drawdown * 100:.2f}%超过限制{self.max_drawdown * 100}%")

        return self.trading_enabled

    def reset_daily(self, starting_balance):
        """每日重置熔断状态"""
        self.trading_enabled = True
        self.starting_balance = starting_balance
        logger.info("熔断状态已重置")


# 获取账户余额
def get_account_balance(ccy='USDT'):
    """获取账户可用余额"""
    try:
        accountAPI = Account.AccountAPI(
            okxConfig['apiKey'],
            okxConfig['secret'],
            okxConfig['password'],
            False,
            okxConfig['flag']
        )
        response = accountAPI.get_account_balance(ccy=ccy)
        if response['code'] == '0' and response['data']:
            return float(response['data'][0]['details'][0]['availBal'])
        else:
            logger.error(f"获取账户余额失败: {response.get('msg', '未知错误')}")
            return 0.0
    except Exception as e:
        logger.error(f"获取账户余额异常: {e}")
        return 0.0


# 交易策略
def process_pair(instId, pair_config, account_balance, volatility_predictor, circuit_breaker, max_equity):
    try:
        # 检查熔断状态
        if not circuit_breaker.check_limits(account_balance, account_balance, max_equity):
            logger.warning(f"熔断状态激活，跳过交易 {instId}")
            return

        mark_price = getSingleCoinDataLastPrice(instId)
        klines = getSingleCoinKlineDataHistory(instId, bar="15m", limit=200)  # 使用15分钟K线

        # 添加数据校验
        if not klines or len(klines) < 100:  # 需要至少100根K线
            logger.warning(f"{instId} 无有效K线数据或数据不足，跳过处理")
            return

        # 提取收盘价数据用于计算
        close_prices = [float(kline[4]) for kline in klines[::-1]]  # 反转使最新数据在最后

        # 应用自适应趋势策略
        trend_data = adaptive_trend_strategy(klines, close_prices)

        # 应用波动率预测
        volatility_factor = volatility_predictor.predict_volatility(instId, klines)

        # 计算动态仓位
        position_size = dynamic_position_sizing(account_balance, volatility_factor)

        logger.info(f"{instId} 趋势信号 - 多头: {trend_data['long_signal']}, 空头: {trend_data['short_signal']}")
        logger.info(f"{instId} 动态仓位: ${position_size:.2f}, 波动系数: {volatility_factor:.2f}")

        # 取消现有挂单
        stopLoss(instId)

        # 根据趋势信号下单
        if trend_data['long_signal']:
            # 在布林带中轨下方挂多单
            target_price_long = trend_data['middle_band'] * 0.995
            logger.info(f"{instId} 多头目标价：{target_price_long:.6f}")
            placeOrder(instId, target_price_long, position_size, 'buy', 'long')

        if trend_data['short_signal']:
            # 在布林带中轨上方挂空单
            target_price_short = trend_data['middle_band'] * 1.005
            logger.info(f"{instId} 空头目标价：{target_price_short:.6f}")
            placeOrder(instId, target_price_short, position_size, 'sell', 'short')

    except Exception as e:
        error_message = f'处理 {instId} 时出错: {str(e)}'
        logger.error(error_message)
        sendFeishuNotification(error_message)


# 获取所有币对信息
def fetchAndStoreAllInstruments(instType='SWAP'):
    try:
        logger.info(f"正在获取类型为 {instType} 的所有币种")
        publicDataAPI = PublicData.PublicAPI(flag=okxConfig['flag'])
        response = publicDataAPI.get_instruments(instType=instType)
        if 'data' in response and len(response['data']) > 0:
            instrumentInfoDict.clear()
            for instrument in response['data']:
                instId = instrument['instId']
                instrumentInfoDict[instId] = instrument
            logger.info(f"已存储 {len(instrumentInfoDict)} 个币种信息")
        else:
            raise ValueError("意外的响应结构或没有可用的币种数据")
    except Exception as e:
        logger.error(f"获取币种时发生错误: {e}")
        raise


# 启动程序
def main():
    fetchAndStoreAllInstruments()
    inst_ids = list(trading_pairs_config.keys())
    batch_size = 3

    # 初始化组件
    volatility_predictor = VolatilityPredictor()
    circuit_breaker = CircuitBreaker()

    # 获取初始账户余额
    account_balance = get_account_balance()
    starting_balance = account_balance
    max_equity = account_balance  # 最高权益

    logger.info(f"初始账户余额: ${account_balance:.2f}")

    last_daily_reset = datetime.now()

    while True:
        # 每日重置熔断状态
        if datetime.now().hour == 0 and datetime.now().minute < 5:
            if datetime.now().date() != last_daily_reset.date():
                circuit_breaker.reset_daily(account_balance)
                starting_balance = account_balance
                max_equity = account_balance
                last_daily_reset = datetime.now()
                logger.info("每日重置完成")

        # 更新账户余额
        current_balance = get_account_balance()
        if current_balance > max_equity:
            max_equity = current_balance

        # 处理交易对
        for i in range(0, len(inst_ids), batch_size):
            batch = inst_ids[i:i + batch_size]
            with ThreadPoolExecutor(max_workers=batch_size) as executor:
                futures = [executor.submit(process_pair,
                                           instId,
                                           trading_pairs_config[instId],
                                           account_balance,
                                           volatility_predictor,
                                           circuit_breaker,
                                           max_equity) for instId in batch]
                for future in as_completed(futures):
                    future.result()

        time.sleep(monitorInterval)


if __name__ == '__main__':
    main()