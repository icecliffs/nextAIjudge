import json, time
import logging
import os, requests
from concurrent.futures import as_completed  # 修正导入
from concurrent.futures.thread import ThreadPoolExecutor
from okx import MarketData, PublicData
from colorama import init, Fore
from logging.handlers import TimedRotatingFileHandler
import pandas as pd
from collections import deque
import okx.Trade as Trade
import okx.Account as Account
import okx.SpreadTrading as SpreadTrading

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
    return upper_band.iloc[-1], lower_band.iloc[-1]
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
        # print(body["instId"])
        # print(body["lever"])
        # print(body["mgnMode"])
        response = accountAPI.set_leverage(**body)
        # print(response)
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
def placeOrder(instId, price, amount_usdt, side):
    '''
    下单
    :param instId: 币种
    :param price: 下单价格
    :param amount_usdt: 以 USDT 为单位的交易金额
    :param side: 做空或做多
    :return:
    '''
    if instId not in instrumentInfoDict:
        logger.error(f"在OKX中未找到交易对 {instId}")
        return
    tick_size = float(instrumentInfoDict[instId]['tickSz'])
    adjusted_price = roundPriceToTick(price, tick_size)
    print(adjusted_price)

    publicDataAPI = PublicData.PublicAPI(flag=okxConfig['flag'])

    response = publicDataAPI.get_convert_contract_coin(type='1',
                                                       instId=instId,
                                                       sz=str(amount_usdt),
                                                       px=str(adjusted_price),
                                                       unit='usdt')
    if response['code'] == '0':
        sz = response['data'][0]['sz']
        if float(sz) > 0:
            pos_side = 'long' if side == 'buy' else 'short'
            print(f"下单方向: {pos_side}")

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
            logger.info(f"下单信息: {order_result}")
        else:
            logger.info(f"{instId} 计算出的合约张数太小，无法下单")
    else:
        logger.info(f"{instId} 转换失败 {response['msg']}")
        sendFeishuNotification(f"{instId} 转换失败 {response['msg']}")

# 交易策略
def process_pair(instId, pair_config):
    try:
        mark_price = getSingleCoinDataLastPrice(instId)
        klines = getSingleCoinKlineDataHistory(instId)
        # 添加数据校验
        if not klines:
            logger.warning(f"{instId} 无有效K线数据，跳过处理")
            return
        if len(klines) < 60:  # 根据实际需要的周期调整
            logger.warning(f"{instId} 历史数据不足{len(klines)}根，跳过处理")
            return
        # 提取收盘价数据用于计算 EMA
        close_prices = [float(kline[4]) for kline in klines[::-1]]  # K线中的收盘价，顺序要新的在最后
        # 计算 EMA
        ema_value = pair_config.get('ema', 240)
        # 如果ema值为0 不区分方向，两头都挂单
        if ema_value == 0:
            is_bullish_trend = True
            is_bearish_trend = True
        else:
            ema60 = calculateEMAPandas(close_prices, period=ema_value)
            print(f"{instId} EMA{ema_value}: {ema60:.6f}, 当前价格: {mark_price:.6f}")
            # 打印当前价格和EMA值
            logger.info(f"{instId} EMA{ema_value}: {ema60:.6f}, 当前价格: {mark_price:.6f}")
            logger.info(f"{instId} EMA60: {ema60:.6f}, 当前价格: {mark_price:.6f}")
            # 判断趋势：多头趋势或空头趋势
            is_bullish_trend = close_prices[-1] > ema60  # 收盘价在 EMA60 之上
            is_bearish_trend = close_prices[-1] < ema60  # 收盘价在 EMA60 之下
        # 计算 ATR
        atr = calculateATR(klines)
        price_atr_ratio = (mark_price / atr) / 100
        logger.info(f"{instId} ATR: {atr}, 当前价格/ATR比值: {price_atr_ratio:.3f}")

        average_amplitude = calculateAverageAmplitude(klines)
        logger.info(f"{instId} ATR: {atr}, 平均振幅: {average_amplitude:.2f}%")

        value_multiplier = pair_config.get('value_multiplier', 2)
        selected_value = (average_amplitude + price_atr_ratio)/2 * value_multiplier

        long_price_factor = 1 - selected_value / 100
        short_price_factor = 1 + selected_value / 100

        long_amount_usdt = pair_config.get('long_amount_usdt', 20000)
        short_amount_usdt = pair_config.get('short_amount_usdt', 2000)

        target_price_long = mark_price * long_price_factor
        target_price_short = mark_price * short_price_factor

        logger.info(f"{instId} 多头目标价：{target_price_long:.6f}，空头目标价：{target_price_short:.6f}")

        stopLoss(instId)

        # 判断趋势后决定是否挂单
        if is_bullish_trend:
            logger.info(f"{instId} 当前为多头趋势，允许挂多单")
            placeOrder(instId, target_price_long, long_amount_usdt, 'buy')
        else:
            logger.info(f"{instId} 当前非多头趋势，跳过多单挂单")

        if is_bearish_trend:
            logger.info(f"{instId} 当前为空头趋势，允许挂空单")
            placeOrder(instId, target_price_short, short_amount_usdt, 'sell')
        else:
            logger.info(f"{instId} 当前非空头趋势，跳过空单挂单")

    except Exception as e:
        error_message = f'Error processing {instId}: {e}'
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
                logger.info(f"已存储的币种: {instId}")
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

    while True:
        for i in range(0, len(inst_ids), batch_size):
            batch = inst_ids[i:i + batch_size]
            with ThreadPoolExecutor(max_workers=batch_size) as executor:
                # 提交任务到线程池
                futures = [executor.submit(process_pair, instId, trading_pairs_config[instId]) for instId in batch]
                # 使用concurrent.futures的as_completed
                for future in as_completed(futures):
                    future.result()  # 获取结果或处理异常

        time.sleep(monitorInterval)
if __name__ == '__main__':
    # 查看当前账户信息
    # getAccountInfoDualSide()
    main()