#!/usr/bin/env python3
"""Solana 1H paper-trading bot, bars-replay/v1 harness (Dec 26 sprint).

Design: breadth-gated cross-sectional momentum rotation.

  * Breadth first: each bar, breadth = share of tracked symbols whose
    close sits above their slow EMA and whose 24h return is positive.
    Broad tape (>=45%) allows full-size entries in up to 3 names;
    narrow tape (25-45%) allows only the single strongest name at
    half size; washed-out tape (<25%) blocks new entries entirely
    (protective exits still run).  This keeps the bot from buying
    isolated pops while the whole complex is rolling over.
  * Ranking: symbols are scored by volatility-normalised 8h and 24h
    momentum plus EMA-spread, with an RSI exhaustion penalty, and
    ranked against each other every bar.
  * Sizing: fraction of equity scales inversely with hourly realised
    volatility, capped under the harness weight cap and by 1% of the
    latest pool depth, always leaving an 8%-of-equity cash reserve.
    The entry score bar rises after tradable bar 50 so late-window
    churn has to clear a higher hurdle.
  * Drawdown guard: size halves at -7% from peak equity and new
    entries stop at -13% (exits unaffected).
  * Exits: vol-scaled hard stop, trailing give-back once meaningfully
    in profit, trend break, RSI blow-off take-profit, stale timeout,
    and rotation when a holding lags the best outsider by a clear
    margin (checked every 5 bars, hysteresis against churn).
  * Late-window guard: the scored window is 72 hourly bars, so no new
    entries after tradable bar 62, trailing stops tighten after bar
    66, and weak holdings are flattened after bar 69 rather than
    carried into the final print.  Early on, if the book is empty
    past bar 12 and breadth is not washed out, a half-size probe in
    the strongest name keeps capital from idling all window; a
    late activity rotation keeps the minimum trade count in reach.

Long only, deterministic, stdlib only, no network/randomness/clock.
Protocol: NDJSON stdin; "hello"/"done" get no reply; every "batch"
gets one {"type":"reply","seq":...,"orders":[...]} line.  Warm-up
batches (seq < hello.warmup_bars) are recorded, never traded.  Fills
and the account snapshot are authoritative for qty/cost/cash/equity.
"""

import json
import math
import sys

EMA_FAST = 9
EMA_SLOW = 30
RSI_PERIOD = 14
VOL_WINDOW = 20
MOM_SHORT = 8
MOM_LONG = 24
MIN_BARS = 34
MAX_NAMES = 3
BASE_FRACTION = 0.19
MIN_FRACTION = 0.06
MAX_FRACTION = 0.22
REFERENCE_VOL = 0.014
DEPTH_FRACTION = 0.01
BUY_SLIPPAGE_BPS = 110
SELL_SLIPPAGE_BPS = 140
BREADTH_FULL = 0.45
BREADTH_HALF = 0.25
ROTATION_MARGIN = 0.9
ROTATION_EVERY = 5
PROBE_AFTER = 12
ACTIVITY_AFTER = 46
MIN_TRADES_TARGET = 9
LATE_NO_ENTRY = 62
LATE_TIGHTEN = 66
LATE_FLATTEN = 69
MAX_HOLD_BARS = 56
PENDING_TIMEOUT = 4
COOLDOWN_BARS = 6
FALLBACK_EQUITY = 10_000_000_000


def inum(value, default=0):
    if isinstance(value, bool) or value is None:
        return default
    try:
        return int(value)
    except (TypeError, ValueError):
        try:
            return int(float(value))
        except (TypeError, ValueError):
            return default


def fnum(value, default=0.0):
    if isinstance(value, bool) or value is None:
        return default
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


class SymbolState:
    __slots__ = ("closes", "highs", "depth", "qty", "entry_price",
                 "peak", "entry_bar", "bar_count", "pending_side",
                 "pending_since", "cooldown_until")

    def __init__(self):
        self.closes = []
        self.highs = []
        self.depth = 0
        self.qty = 0
        self.entry_price = 0.0
        self.peak = 0.0
        self.entry_bar = -1
        self.bar_count = 0
        self.pending_side = None
        self.pending_since = -1
        self.cooldown_until = -1

    def add_bar(self, bar):
        close = fnum(bar.get("c", bar.get("close")))
        if close <= 0:
            return False
        high = fnum(bar.get("h", bar.get("high")), close)
        self.closes.append(close)
        self.highs.append(high if high > 0 else close)
        depth = bar.get("c_depth") or bar.get("o_depth") or []
        if isinstance(depth, list) and depth:
            vals = [inum(d) for d in depth if inum(d) > 0]
            if vals:
                self.depth = min(vals)
        self.bar_count += 1
        if self.qty > 0 and self.highs[-1] > self.peak:
            self.peak = self.highs[-1]
        if len(self.closes) > 500:
            del self.closes[:150]
            del self.highs[:150]
        return True

    def ema(self, span):
        n = len(self.closes)
        if n < span:
            return 0.0
        value = sum(self.closes[:span]) / span
        k = 2.0 / (span + 1)
        for close in self.closes[span:]:
            value += k * (close - value)
        return value

    def rsi(self):
        n = len(self.closes)
        if n <= RSI_PERIOD:
            return 50.0
        gains = losses = 0.0
        for i in range(n - RSI_PERIOD, n):
            diff = self.closes[i] - self.closes[i - 1]
            if diff > 0:
                gains += diff
            else:
                losses -= diff
        if losses <= 0:
            return 100.0 if gains > 0 else 50.0
        rs = (gains / RSI_PERIOD) / (losses / RSI_PERIOD)
        return 100.0 - 100.0 / (1.0 + rs)

    def hourly_vol(self):
        n = len(self.closes)
        window = min(VOL_WINDOW, n - 1)
        if window < 4:
            return REFERENCE_VOL
        rets = [math.log(self.closes[i] / self.closes[i - 1])
                for i in range(n - window, n)
                if self.closes[i - 1] > 0 and self.closes[i] > 0]
        if len(rets) < 4:
            return REFERENCE_VOL
        mean = sum(rets) / len(rets)
        var = sum((r - mean) ** 2 for r in rets) / len(rets)
        return min(max(math.sqrt(var), 0.0015), 0.08)

    def momentum(self, bars):
        if len(self.closes) <= bars:
            return 0.0
        base = self.closes[-bars - 1]
        return self.closes[-1] / base - 1.0 if base > 0 else 0.0

    def score(self):
        vol = self.hourly_vol()
        fast, slow = self.ema(EMA_FAST), self.ema(EMA_SLOW)
        if fast <= 0 or slow <= 0 or not self.closes:
            return -99.0
        spread = (fast - slow) / self.closes[-1]
        value = (self.momentum(MOM_LONG) / (vol * math.sqrt(MOM_LONG))
                 + 0.6 * self.momentum(MOM_SHORT)
                 / (vol * math.sqrt(MOM_SHORT))
                 + 1.2 * spread / (vol * 3.0))
        rsi = self.rsi()
        if rsi > 72.0:
            value -= (rsi - 72.0) / 16.0
        elif rsi < 44.0:
            value -= (44.0 - rsi) / 28.0
        return value

    def trend_up(self):
        fast, slow = self.ema(EMA_FAST), self.ema(EMA_SLOW)
        return fast > slow > 0 and self.closes[-1] > slow

    def breadth_member(self):
        """True when this symbol counts toward positive breadth."""
        slow = self.ema(EMA_SLOW)
        return (slow > 0 and self.closes[-1] > slow
                and self.momentum(MOM_LONG) > 0)


class Strategy:
    def __init__(self):
        self.symbols = {}
        self.scales = {}
        self.cash = 0
        self.equity = 0
        self.warmup_bars = 0
        self.max_weight_bps = 2500
        self.max_orders = 16
        self.max_open = 10
        self.min_notional = 1_000_000
        self.quote_scale = 6
        self.tradable_batches = 0
        self.filled_trades = 0
        self.order_counter = 0
        self.batch_counter = 0
        self.peak_equity = 0

    def state(self, symbol):
        st = self.symbols.get(symbol)
        if st is None:
            st = SymbolState()
            self.symbols[symbol] = st
        return st

    def handle_hello(self, msg):
        self.warmup_bars = inum(msg.get("warmup_bars"), 0)
        for info in msg.get("symbols") or []:
            if isinstance(info, dict) and info.get("symbol"):
                sym = str(info["symbol"])
                self.scales[sym] = (inum(info.get("price_scale"), 6),
                                    inum(info.get("qty_scale"), 6))
                self.state(sym)
        capital = msg.get("capital") or {}
        self.quote_scale = inum(capital.get("quote_scale"), 6)
        units = inum(capital.get("quote_units"))
        if units > 0:
            self.cash = self.equity = units
        caps = msg.get("caps") or {}
        self.max_weight_bps = inum(caps.get("max_weight_bps"), 2500)
        self.max_orders = max(1, inum(caps.get("max_orders_per_bar"), 16))
        self.max_open = max(1, inum(caps.get("max_open_positions"), 10))
        fees = msg.get("fees") or {}
        self.min_notional = inum(fees.get("min_notional_quote_units"),
                                 1_000_000)

    def apply_account(self, account):
        if not isinstance(account, dict):
            return
        cash = inum(account.get("cash_quote_units"), -1)
        if cash >= 0:
            self.cash = cash
        equity = inum(account.get("equity_quote_units"), -1)
        if equity > 0:
            self.equity = equity
        positions = account.get("positions")
        if isinstance(positions, list):
            seen = set()
            for pos in positions:
                if not isinstance(pos, dict) or not pos.get("symbol"):
                    continue
                sym = str(pos["symbol"])
                seen.add(sym)
                st = self.state(sym)
                qty = inum(pos.get("qty"))
                cost = inum(pos.get("cost_quote_units"))
                if qty > 0:
                    if st.qty <= 0 and st.entry_bar < 0:
                        st.entry_bar = st.bar_count
                    st.qty = qty
                    price_scale, qty_scale = self.scales.get(sym, (6, 6))
                    if cost > 0:
                        exponent = price_scale + qty_scale - self.quote_scale
                        st.entry_price = cost * (10.0 ** exponent) / qty
                    if st.peak <= 0 and st.closes:
                        st.peak = max(st.closes[-1], st.entry_price)
                else:
                    st.qty = 0
            for sym, st in self.symbols.items():
                if sym not in seen and st.pending_side != "buy" and st.qty > 0:
                    st.qty = 0
                    st.entry_price = 0.0
                    st.peak = 0.0
                    st.entry_bar = -1

    def apply_fills(self, fills):
        if not isinstance(fills, list):
            return
        for fill in fills:
            if not isinstance(fill, dict) or not fill.get("symbol"):
                continue
            st = self.state(str(fill["symbol"]))
            st.pending_side = None
            if fill.get("status") != "filled":
                continue
            self.filled_trades += 1
            qty = inum(fill.get("qty"))
            price = fnum(fill.get("price"))
            side = str(fill.get("side", "")).lower()
            if side == "buy" and qty > 0:
                if st.qty > 0 and st.entry_price > 0 and price > 0:
                    st.entry_price = ((st.entry_price * st.qty
                                       + price * qty) / (st.qty + qty))
                elif price > 0:
                    st.entry_price = price
                st.qty += qty
                if st.entry_bar < 0:
                    st.entry_bar = st.bar_count
                st.peak = max(st.peak, price)
            elif side == "sell" and qty > 0:
                st.qty = max(0, st.qty - qty)
                if st.qty == 0:
                    st.entry_price = 0.0
                    st.peak = 0.0
                    st.entry_bar = -1

    def client_id(self, seq, symbol, side):
        self.order_counter += 1
        clean = "".join(ch for ch in symbol if ch.isalnum()) or "SYM"
        return "z5-%s-%s-%s-%d" % (seq, clean, side, self.order_counter)

    def equity_units(self):
        return self.equity or self.cash or FALLBACK_EQUITY

    def buy_order(self, seq, symbol, st, cash_left, scale=1.0):
        fraction = BASE_FRACTION * REFERENCE_VOL / st.hourly_vol()
        fraction = max(MIN_FRACTION, min(MAX_FRACTION, fraction)) * scale
        fraction = min(fraction, (self.max_weight_bps - 200) / 10000.0)
        notional = int(self.equity_units() * fraction)
        reserve = int(self.equity_units() * 0.08)
        notional = min(notional, max(0, cash_left - reserve))
        if st.depth > 0:
            notional = min(notional, int(st.depth * DEPTH_FRACTION))
        if notional < max(self.min_notional, 1):
            return None
        return {"side": "buy",
                "client_id": self.client_id(seq, symbol, "buy"),
                "symbol": symbol,
                "notional_quote_units": str(notional),
                "max_slippage_bps": BUY_SLIPPAGE_BPS}, notional

    def sell_order(self, seq, symbol, st):
        if st.qty <= 0:
            return None
        return {"side": "sell",
                "client_id": self.client_id(seq, symbol, "sell"),
                "symbol": symbol,
                "qty": str(int(st.qty)),
                "max_slippage_bps": SELL_SLIPPAGE_BPS}

    def exit_reason(self, st):
        close = st.closes[-1]
        entry = st.entry_price
        vol = st.hourly_vol()
        late = self.tradable_batches >= LATE_TIGHTEN
        if entry > 0:
            gain = close / entry - 1.0
            stop = min(0.085, max(0.038, 3.2 * vol))
            if gain <= -stop:
                return "hard_stop"
            if gain >= 0.16 and st.rsi() >= 76.0:
                return "exhaustion"
            if st.peak > entry * 1.035:
                giveback = min(0.065, max(0.028, 2.2 * vol))
                if late:
                    giveback *= 0.6
                if close <= st.peak * (1.0 - giveback):
                    return "trailing"
            if (st.entry_bar >= 0
                    and st.bar_count - st.entry_bar >= MAX_HOLD_BARS
                    and gain < 0.01):
                return "stale"
            if (self.tradable_batches >= LATE_FLATTEN
                    and gain < 0.02 and not st.trend_up()):
                return "late_flatten"
        if not st.trend_up() and st.rsi() < 45.0:
            return "trend_break"
        return None

    def decide(self, seq, touched):
        equity = self.equity_units()
        self.peak_equity = max(self.peak_equity, equity)
        drawdown = (1.0 - equity / self.peak_equity
                    if self.peak_equity > 0 else 0.0)
        dd_scale = 0.5 if drawdown >= 0.07 else 1.0
        entries_blocked = drawdown >= 0.13
        orders = []
        for st in self.symbols.values():
            if (st.pending_side is not None
                    and self.batch_counter - st.pending_since
                    > PENDING_TIMEOUT):
                st.pending_side = None

        ranked = []
        for sym in touched:
            st = self.symbols[sym]
            if len(st.closes) >= MIN_BARS:
                ranked.append((st.score(), sym))
        ranked.sort(key=lambda item: (-item[0], item[1]))
        score_of = {sym: score for score, sym in ranked}

        # Breadth across every symbol with enough history.
        universe = [st for st in self.symbols.values()
                    if len(st.closes) >= MIN_BARS]
        breadth = (sum(1 for st in universe if st.breadth_member())
                   / len(universe)) if universe else 0.0

        best_outsider = None
        for score, sym in ranked:
            st = self.symbols[sym]
            if st.qty <= 0 and st.pending_side is None:
                best_outsider = (score, sym)
                break

        # 1) Protective exits first.
        sold = set()
        for sym in touched:
            st = self.symbols[sym]
            if st.qty > 0 and st.pending_side is None:
                if self.exit_reason(st) is not None:
                    order = self.sell_order(seq, sym, st)
                    if order is not None:
                        orders.append(order)
                        sold.add(sym)
                        st.pending_side = "sell"
                        st.pending_since = self.batch_counter
                        st.cooldown_until = st.bar_count + COOLDOWN_BARS

        # 2) Rotation out of a clear laggard / late activity rotation.
        held = [sym for sym in touched
                if self.symbols[sym].qty > 0
                and self.symbols[sym].pending_side is None
                and sym in score_of]
        force = (self.tradable_batches >= ACTIVITY_AFTER
                 and self.filled_trades + len(orders) < MIN_TRADES_TARGET
                 and self.tradable_batches % 6 == 0
                 and self.tradable_batches < LATE_NO_ENTRY)
        if ((self.tradable_batches % ROTATION_EVERY == 0 or force)
                and held and best_outsider is not None
                and self.tradable_batches < LATE_NO_ENTRY):
            weakest = min(held, key=lambda s: (score_of[s], s))
            gap = best_outsider[0] - score_of[weakest]
            if gap >= ROTATION_MARGIN or (force and gap > 0.15):
                st = self.symbols[weakest]
                order = self.sell_order(seq, weakest, st)
                if order is not None:
                    orders.append(order)
                    sold.add(weakest)
                    st.pending_side = "sell"
                    st.pending_since = self.batch_counter
                    st.cooldown_until = st.bar_count + COOLDOWN_BARS

        # 3) Entries, gated by breadth, drawdown and the late window.
        if entries_blocked or self.tradable_batches >= LATE_NO_ENTRY:
            return orders[:self.max_orders]
        if breadth >= BREADTH_FULL:
            name_cap, breadth_scale = MAX_NAMES, 1.0
        elif breadth >= BREADTH_HALF:
            name_cap, breadth_scale = 1, 0.5
        else:
            return orders[:self.max_orders]
        open_count = sum(1 for sym, st in self.symbols.items()
                         if sym not in sold
                         and (st.qty > 0 or st.pending_side == "buy"))
        slots = min(name_cap, self.max_open) - open_count
        cash_left = self.cash if self.cash > 0 else equity
        probe = (open_count == 0
                 and self.tradable_batches >= PROBE_AFTER)
        for score, sym in ranked:
            if slots <= 0 or len(orders) >= self.max_orders:
                break
            st = self.symbols[sym]
            if st.qty > 0 or st.pending_side is not None or sym in sold:
                continue
            if st.bar_count <= st.cooldown_until:
                continue
            rsi = st.rsi()
            score_bar = 0.6 if self.tradable_batches >= 50 else 0.3
            gated = (score > score_bar and st.trend_up()
                     and 46.0 <= rsi <= 72.0)
            scale = breadth_scale
            if not gated:
                if not (probe and score > -0.15 and rsi >= 44.0
                        and st.ema(EMA_FAST) > st.ema(EMA_SLOW) * 0.995):
                    continue
                scale *= 0.5
            made = self.buy_order(seq, sym, st, cash_left,
                                  scale * dd_scale)
            if made is None:
                continue
            order, notional = made
            orders.append(order)
            cash_left -= notional
            st.pending_side = "buy"
            st.pending_since = self.batch_counter
            slots -= 1
            open_count += 1
            probe = False
        return orders[:self.max_orders]

    def handle_batch(self, msg):
        self.batch_counter += 1
        seq = inum(msg.get("seq"), self.batch_counter)
        touched = []
        for bar in msg.get("bars") or []:
            if isinstance(bar, dict) and bar.get("symbol"):
                sym = str(bar["symbol"])
                if self.state(sym).add_bar(bar) and sym not in touched:
                    touched.append(sym)
        self.apply_fills(msg.get("fills"))
        self.apply_account(msg.get("account"))
        if seq < self.warmup_bars:
            return {"type": "reply", "seq": seq, "orders": []}
        self.tradable_batches += 1
        return {"type": "reply", "seq": seq,
                "orders": self.decide(seq, touched)}


def main():
    strategy = Strategy()
    out = sys.stdout
    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        try:
            msg = json.loads(line)
        except ValueError:
            continue
        if not isinstance(msg, dict):
            continue
        kind = str(msg.get("type") or "").lower()
        if kind == "hello":
            strategy.handle_hello(msg)
        elif kind == "done":
            break
        elif kind == "batch":
            reply = strategy.handle_batch(msg)
            out.write(json.dumps(reply, separators=(",", ":")) + "\n")
            out.flush()


if __name__ == "__main__":
    main()
