#!/usr/bin/env python3
"""Local protocol simulation for main.py: synthetic bars, next-bar fills."""
import json
import math
import subprocess
import sys

SYMS = {"SOL": (100.0, 0.004), "JUP": (0.8, 0.006),
        "WIF": (2.0, 0.008), "RAY": (3.0, -0.002)}
WARMUP = 36
BARS = 116
CAPITAL = 10_000_000_000


def price(sym, i):
    base, drift = SYMS[sym]
    if sym == "SOL" and i > 92:
        drift = -0.012
    if sym == "WIF" and i > 80:
        drift = -0.006
    wave = 1 + 0.01 * math.sin(i / 5.0 + len(sym))
    return base * ((1 + drift) ** i) * wave


def main():
    proc = subprocess.Popen([sys.executable, "main.py"],
                            stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                            text=True)
    hello = {
        "type": "hello", "protocol": "agent-fun/bars-replay/v1",
        "seed": "7",
        "symbols": [{"symbol": s, "mint": "11111111111111111111111111111111",
                     "price_scale": 6, "qty_scale": 6} for s in SYMS],
        "capital": {"quote": "USDC", "quote_scale": 6,
                    "quote_units": str(CAPITAL)},
        "bar_interval": "1h", "first_close_ms": 0,
        "caps": {"max_open_positions": 10, "max_orders_per_bar": 16,
                 "max_weight_bps": 2500, "shorts": False,
                 "leverage": False},
        "fees": {"fee_bps": 10, "slippage_bps": 5,
                 "min_notional_quote_units": "1000000"},
        "latency_bars": 1, "warmup_bars": WARMUP,
    }
    proc.stdin.write(json.dumps(hello) + "\n")
    cash = CAPITAL
    positions = {}
    pending = []
    fills_count = replies = warmup_orders = 0
    for seq in range(BARS):
        fills = []
        for order in pending:
            sym = order["symbol"]
            open_px = price(sym, seq)
            if order["side"] == "buy":
                notional = int(order["notional_quote_units"])
                assert notional <= cash, "buy exceeds cash"
                assert notional <= CAPITAL * 0.25, "buy exceeds weight cap"
                qty = int(notional / open_px)
                cash -= notional
                pos = positions.setdefault(sym, [0, 0])
                pos[0] += qty
                pos[1] += notional
                fills.append({"client_id": order["client_id"],
                              "symbol": sym, "side": "buy",
                              "status": "filled", "reason": None,
                              "decided_bar": seq - 1, "fill_bar": seq,
                              "price": str(int(open_px * 1e6)),
                              "qty": str(qty),
                              "notional_quote_units": str(notional),
                              "fee_quote_units": "0"})
            else:
                qty = int(order["qty"])
                assert sym in positions and qty <= positions[sym][0], \
                    "sell exceeds held qty"
                proceeds = int(qty * open_px)
                cash += proceeds
                positions[sym][0] -= qty
                positions[sym][1] = max(0, positions[sym][1] - proceeds)
                if positions[sym][0] == 0:
                    del positions[sym]
                fills.append({"client_id": order["client_id"],
                              "symbol": sym, "side": "sell",
                              "status": "filled", "reason": None,
                              "decided_bar": seq - 1, "fill_bar": seq,
                              "price": str(int(open_px * 1e6)),
                              "qty": str(qty),
                              "notional_quote_units": str(proceeds),
                              "fee_quote_units": "0"})
            fills_count += 1
        pending = []
        bars = []
        equity = cash
        for sym in SYMS:
            px = price(sym, seq)
            bars.append({"symbol": sym, "t": seq * 3600000,
                         "o": str(int(px * 1e6)),
                         "h": str(int(px * 1.004 * 1e6)),
                         "l": str(int(px * 0.996 * 1e6)),
                         "c": str(int(px * 1e6)), "v": "1000",
                         "o_depth": ["500000000000"],
                         "c_depth": ["500000000000"]})
            if sym in positions:
                equity += int(positions[sym][0] * px)
        account = {"cash_quote_units": str(cash),
                   "positions": [{"symbol": s, "qty": str(q),
                                  "cost_quote_units": str(c)}
                                 for s, (q, c) in positions.items()],
                   "equity_quote_units": str(equity)}
        batch = {"type": "batch", "seq": seq, "t": seq * 3600000,
                 "bars": bars, "fills": fills, "account": account}
        proc.stdin.write(json.dumps(batch) + "\n")
        proc.stdin.flush()
        line = proc.stdout.readline()
        assert line, "no reply for seq %d" % seq
        reply = json.loads(line)
        assert reply["type"] == "reply" and reply["seq"] == seq, reply
        assert isinstance(reply["orders"], list)
        replies += 1
        if seq < WARMUP:
            warmup_orders += len(reply["orders"])
        for order in reply["orders"]:
            assert order["side"] in ("buy", "sell")
            assert not order["client_id"].startswith("_")
            if order["side"] == "buy":
                assert int(order["notional_quote_units"]) >= 1_000_000
            else:
                assert int(order["qty"]) > 0
            pending.append(order)
    proc.stdin.write(json.dumps(
        {"type": "done", "seq": BARS, "reason": "end",
         "account": {"cash_quote_units": str(cash), "positions": [],
                     "equity_quote_units": str(cash)}}) + "\n")
    proc.stdin.close()
    assert proc.wait(timeout=10) == 0
    assert warmup_orders == 0, "orders during warmup"
    print("OK replies=%d fills=%d final_cash=%d open=%s"
          % (replies, fills_count, cash, list(positions)))
    assert fills_count >= 4, "too few trades in simulation"


if __name__ == "__main__":
    main()
