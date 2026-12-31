import datetime

def get_prev_trade_date(date_obj=None):
    """往前找最近交易日（简单跳周末）"""
    d = date_obj or datetime.date.today()
    d = d - datetime.timedelta(days=1)
    while d.weekday() >= 5:
        d -= datetime.timedelta(days=1)
    return d