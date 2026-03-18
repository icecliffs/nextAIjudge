import json, time
import logging
import os, requests
from concurrent.futures import as_completed
from concurrent.futures.thread import ThreadPoolExecutor
from okx import MarketData, PublicData
from colorama import init, Fore
from logging.handlers import TimedRotatingFileHandler
import pandas as pd
from collections import deque
import okx.Trade as Trade
import okx.Account as Account
import okx.SpreadTrading as SpreadTrading

# 代理配置
os.environ["http_proxy"] = "http://127.0.0.1:7890"
os.environ["https_proxy"] = "http://127.0.0.1:7890"

# 初始化Logger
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
okxConfig = config['okx']
feishuWebhook = config['feishu_webhook']
monitorInterval = config['monitor_interval']
leverageValue = config.get('leverage', 10)


# 飞书通知函数
def sendFeishuNotification(message: str):
    if feishuWebhook:
        headers = {'Content-Type': 'application/json'}
        data = {"msg_type": "text", "content": {"text": message}}
        response = requests.post(feishuWebhook, headers=headers, json=data)
        if response.status_code == 200:
            logger.info("飞书通知发送成功")
        else:
            logger.error(f"飞书通知发送失败: {response.text}")


# 账户配置检查
accountAPI = Account.AccountAPI(
    okxConfig['apiKey'],
    okxConfig['secret'],
    okxConfig['password'],
    False,
    okxConfig['flag']
)

position_mode_info = accountAPI.get_account_config()
is_dual_side = position_mode_info['data'][0]['posMode'] == 'long_short_mode'


# 获取单个产品数据
def getSingleCoinDataLastPrice(name: str):
    marketDataAPI = MarketData.MarketAPI(okxConfig['flag'])
    data = marketDataAPI.get_ticker(instId=name)
    return float(data['data'][0]['last'])


def getSingleCoinKlineDataHistory(name: str, bar="1m", limit=100):
    marketDataAPI = MarketData.MarketAPI(okxConfig['flag'])
    data = marketDataAPI.get_candlesticks(instId=name, bar=bar, limit=limit)
    return data['data'][::-1]  # 转换为旧到新的时间顺序


# 指标计算函数
def calculateATR(klines: list, period: int = 14) -> float:
    trs = []
    for i in range(1, len(klines)):
        high = float(klines[i][2])
        low = float(klines[i][3])
        prev_close = float(klines[i - 1][4])
        tr = max(high - low, abs(high - prev_close), abs(low - prev_close))
        trs.append(tr)
        if len(trs) > period:
            trs.pop(0)
    return sum(trs) / len(trs) if trs else 0


def calculateEMAPandas(data, period: int):
    return pd.Series(data).ewm(span=period, adjust=False).mean().iloc[-1]


def calculateBollingerBands(klines, period=20, num_std_dev=2):
    closes = [float(k[4]) for k in klines]
    sma = pd.Series(closes).rolling(period).mean().iloc[-1]
    std = pd.Series(closes).rolling(period).std().iloc[-1]
    return sma + num_std_dev * std, sma, sma - num_std_dev * std


# 交易相关函数
def stopLoss(instId: str):
    tradeAPI = Trade.TradeAPI(okxConfig['apiKey'], okxConfig['secret'], okxConfig['password'], False, okxConfig['flag'])
    orders = tradeAPI.get_order_list(instId=instId, state='live').get('data', [])
    for order in orders:
        tradeAPI.cancel_order(ordId=order['ordId'])
    logger.info(f"{instId} 所有挂单已取消")


def setLeverage(instId, leverage, mgnMode='isolated', posSide=None):
    try:
        body = {"instId": instId, "lever": str(leverage), "mgnMode": mgnMode}
        if is_dual_side and posSide:
            body["posSide"] = posSide
        accountAPI.set_leverage(**body)
        logger.info(f"{instId} 杠杆设置为{leverage}x")
    except Exception as e:
        logger.error(f"设置杠杆失败: {e}")


def roundPriceToTick(price, tick_size):
    tick_decimals = len(f"{tick_size:.10f}".rstrip('0').split('.')[1]) if '.' in f"{tick_size:.10f}" else 0
    return round(price / tick_size) * tick_size


def placeOrder(instId, price, amount_usdt, side):
    if instId not in instrumentInfoDict:
        logger.error(f"无效交易对 {instId}")
        return

    tick_size = float(instrumentInfoDict[instId]['tickSz'])
    px = roundPriceToTick(price, tick_size)

    publicDataAPI = PublicData.PublicAPI(flag=okxConfig['flag'])
    response = publicDataAPI.get_convert_contract_coin(
        type='1',
        instId=instId,
        sz=str(amount_usdt),
        px=str(px),
        unit='usdt'
    )

    if response['code'] == '0':
        sz = response['data'][0]['sz']
        if float(sz) > 0:
            pos_side = 'long' if side == 'buy' else 'short'
            setLeverage(instId, leverageValue, posSide=pos_side)

            tradeAPI = Trade.TradeAPI(okxConfig['apiKey'], okxConfig['secret'], okxConfig['password'], False,
                                      okxConfig['flag'])
            params = {
                "instId": instId,
                "tdMode": "isolated",
                "side": side,
                "ordType": "limit",
                "sz": sz,
                "px": str(px)
            }
            if is_dual_side:
                params["posSide"] = pos_side

            result = tradeAPI.place_order(**params)
            logger.info(f"{instId} {side}订单提交: {result}")
        else:
            logger.warning(f"{instId} 交易量过小")


# 核心交易策略
def process_pair(instId, pair_config):
    try:
        mark_price = getSingleCoinDataLastPrice(instId)
        klines = getSingleCoinKlineDataHistory(instId, limit=100)

        if len(klines) < 20:
            logger.warning(f"{instId} 数据不足")
            return

        # 计算指标
        close_prices = [float(k[4]) for k in klines]
        ema_period = pair_config.get('ema', 60)
        ema = calculateEMAPandas(close_prices, ema_period)
        upper_band, sma, lower_band = calculateBollingerBands(klines)
        atr = calculateATR(klines)

        # 趋势判断
        is_bullish = mark_price > ema
        is_bearish = mark_price < ema

        # 动态仓位调整
        volatility_ratio = (atr / mark_price) * 100
        size_multiplier = max(0.5, min(2, 2 - volatility_ratio / 10))  # 波动率每增加1%，仓位减少10%

        # 挂单价格计算
        target_long = lower_band if is_bullish else None
        target_short = upper_band if is_bearish else None

        # 取消旧订单
        stopLoss(instId)

        # 挂单逻辑
        if target_long:
            base_amount = pair_config.get('long_amount_usdt', 20000)
            adj_amount = base_amount * size_multiplier
            placeOrder(instId, target_long, adj_amount, 'buy')
            logger.info(f"{instId} 多头挂单于{target_long:.4f}，金额{adj_amount:.2f} USDT")

        if target_short:
            base_amount = pair_config.get('short_amount_usdt', 20000)
            adj_amount = base_amount * size_multiplier
            placeOrder(instId, target_short, adj_amount, 'sell')
            logger.info(f"{instId} 空头挂单于{target_short:.4f}，金额{adj_amount:.2f} USDT")

    except Exception as e:
        logger.error(f"{instId} 处理失败: {str(e)}")
        sendFeishuNotification(f"{instId} 交易异常: {str(e)}")


# 初始化交易对信息
def fetchAndStoreAllInstruments(instType='SWAP'):
    try:
        publicDataAPI = PublicData.PublicAPI(flag=okxConfig['flag'])
        instruments = publicDataAPI.get_instruments(instType=instType).get('data', [])
        for inst in instruments:
            instrumentInfoDict[inst['instId']] = inst
        logger.info(f"已加载{len(instruments)}个交易对信息")
    except Exception as e:
        logger.error(f"获取交易对失败: {e}")
        raise


# 主循环
def main():
    fetchAndStoreAllInstruments()
    pairs = list(trading_pairs_config.keys())

    while True:
        with ThreadPoolExecutor(max_workers=5) as executor:
            futures = [executor.submit(process_pair, pair, trading_pairs_config[pair]) for pair in pairs]
            for future in as_completed(futures):
                try:
                    future.result()
                except Exception as e:
                    logger.error(f"交易对处理异常: {e}")
        time.sleep(monitorInterval)


if __name__ == '__main__':
    main()