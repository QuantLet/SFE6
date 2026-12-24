"""Download the bitcoin option trades that SFEbtcCalls uses from the public history of Deribit and write trades.csv.

Weekdays from 1 September to 30 November 2026, 15:00 to 17:00 UTC, time to maturity 6.5 to 95 days, strike between 0.7 and 1.4 times
the index. The terms of Deribit allow the use of its market data for personal use only and forbid their publication without
approval; trades.csv is therefore not distributed with the Quantlet.

Author: Daniel Traian Pele
"""
import csv
import datetime as dt
import json
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.request import Request, urlopen

OUTPUT = Path(__file__).resolve().parent
URL = "https://history.deribit.com/api/v2/public/get_last_trades_by_currency_and_time?currency=BTC&kind=option&count=1000&sorting=asc"
UTC = dt.timezone.utc


def request(start, end):
    for attempt in range(6):
        try:
            address = Request(f"{URL}&start_timestamp={start}&end_timestamp={end}", headers={"User-Agent": "research/1.0"})
            return json.load(urlopen(address, timeout=30))["result"]
        except (OSError, ValueError, KeyError) as problem:
            error = problem
            time.sleep(1 + attempt)
    raise error


def trades(day):
    start = int(dt.datetime(day.year, day.month, day.day, 15, tzinfo=UTC).timestamp() * 1000)
    end, found = start + 7_200_000, {}
    while True:
        result = request(start, end)
        found.update((t["trade_id"], t) for t in result["trades"])
        if not result["has_more"] or not result["trades"]:
            return list(found.values())
        stamps = {t["timestamp"] for t in result["trades"]}
        start = max(stamps) + (len(stamps) == 1)


def main():
    days = [dt.date(2026, 9, 1) + dt.timedelta(i) for i in range(91)]
    with ThreadPoolExecutor(3) as pool:
        found = [t for day in pool.map(trades, [d for d in days if d.weekday() < 5]) for t in day]
    rows = []
    for t in sorted(found, key=lambda t: (t["timestamp"], str(t["trade_id"]))):
        moment = dt.datetime.fromtimestamp(t["timestamp"] / 1000, UTC)
        _, expiry, strike, kind = t["instrument_name"].split("-")
        expiry = dt.datetime.strptime(expiry, "%d%b%y").replace(hour=8, tzinfo=UTC)
        if 6.5 <= (expiry - moment).total_seconds() / 86400 <= 95 and .7 < float(strike) / t["index_price"] < 1.4:
            rows.append([f"{moment:%Y-%m-%d %H:%M:%S}", f"{expiry:%Y-%m-%d}", int(float(strike)), kind, t["price"], t["iv"], t["index_price"], t["amount"]])
    with (OUTPUT / "trades.csv").open("w", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["time_utc", "expiry", "strike", "type", "price_btc", "iv", "index_price", "amount"])
        writer.writerows(rows)
    return len(rows)


if __name__ == "__main__":
    print(main(), "trades")
