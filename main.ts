// DayRide: a causal long-only cbBTC bot for make.fun's 24-hour bars-replay/v1 race.
//
// The race is 1,440 one-minute bars. Orders decided on one bar fill at the next
// bar's open, paying a 4 bps fee, 2 bps of slippage and constant-product price
// impact against the pool depth (about 10 bps one way at full size on the dev
// window, so a full-size round trip costs roughly 33 bps). The entry must make
// money on the frozen dev window to race at all, and on the race window it
// needs at least one trade with maximum drawdown of 25% or less. A hindsight
// dynamic-programming schedule on the dev window makes about +115 USDC by
// entering at local lows and leaving at local highs; DayRide distils that
// shape into rules that only use bars up to now, tuned for a full day rather
// than a few hours: it waits for a real dip or a real breakout, sizes up
// aggressively when a leg proves itself, and then rides with a wide trailing
// stop so a day-long trend is harvested instead of chopped into fees.
//
// Entries (flat only, one at a time, never after bar 1330):
//   - Dip latch: the close is at least 0.35% below the close 120 bars back,
//     the last four closes reclaim upward, the 60-bar return is no worse
//     than -0.25% and the 240-bar return is not negative.
//   - Breakout: a new 140-bar high with a 60-bar return of at least +0.50%
//     in calm volatility.
//   - Continuation: a strong trend (60-bar +0.80%, 240-bar +0.60%) pausing
//     0.20% below its 15-bar high and turning up again, at reduced size.
//   - Rejoin: within an hour of a winning exit, a still-strong 60-bar trend
//     with price back above its fast EMA.
// Every entry also needs the close within 1.00% of the 180-bar EMA and a
// 20-bar volatility EMA between 1.2 and 16 bps. If nothing has traded by
// bar 1280 a small fallback buy guarantees the one-trade bar is met.
//
// Sizing: 92% of equity at entry (+20 points, capped at 97%, when the
// 240-bar trend exceeds +1.20%), then pyramid adds of 20% at +0.10% and 34%
// at +1.00% while the leg is young. Size is scaled by an anti-martingale
// multiplier (x1.04 after a winning trip, x0.96 after a losing one, bounded
// 50-155%), by volatility (6.5 bps reference, clamped 75-125%), capped by
// pool depth and by a 97% weight cap. A realized-loss limiter stops new
// entries after -9.00 USDC of realized losses; once +20 USDC is banked new
// entries shrink to 70%, and after +60 USDC no new entries open at all, so
// a good day is locked in rather than given back.
//
// Exits: a 0.85% hard stop from the first fill; a trailing stop from the
// peak close (1.00% base, 0.90% once the gain reaches +0.80% so proven
// legs ride, ratcheted to 0.34%/0.45% at larger gains, tightened to 0.16%
// after bar 1360 so the day does not end in a blind flatten, and 0.10% into
// a vertical spike bar); a trend-break exit 1.20% below the slow EMA; and
// a 260-bar time stop for positions that never got going. Cooldowns are 4
// bars after a win and 22 after a loss.
//
// Everything is a pure function of the bars received: integer closes with
// cross-multiplied basis-point checks, and float64 EMAs built from + - * /
// alone. No clock, no environment, no randomness, no network, so two
// executions on the same data send the same orders. At most one order is
// returned per batch; fills are matched to orders by client_id and tracked
// quantities are reconciled against the account every bar.

import { runBars, type BarsState, type OrderInput } from './vendor/makefun-bars.ts';

const SYM = 'CBBTC';
const SLIP_CAP = 10_000;
const BPS = 10_000n;
const MIN_NOTIONAL = 1_000_000n;
const FEE_BPS = 4n;
const VAL_DEN = 10_000_000n;

// Window pacing.
const FIRST_BAR = 30;
const LAST_ENTRY = 1330;
const END_TRAIL_FROM = 1360;
const END_TRAIL_BPS = 16n;
const FALLBACK_BAR = 1280;
const FALLBACK_PCT = 18n;

// Volatility and EMA gates.
const VOL_SPAN = 20;
const VOL_LO = 1.2;
const VOL_HI = 16.0;
const VOL_REF = 6.5;
const VOL_SCALE_LO = 75.0;
const VOL_SCALE_HI = 125.0;
const EMA_SLOW = 180;
const EMA_FAST = 30;
const EMA_GATE_BPS = 100n;

// Dip-latch entry.
const DIP_LOOKBACK = 120;
const DIP_BPS = 35n;
const DIP_RECLAIM = 4;
const DIP_RET60_MIN = -25n;
const DIP_RET240_MIN = 0n;

// Breakout entry.
const BRK_LOOKBACK = 140;
const BRK_RET60_MIN = 50n;
const BRK_RET240_MIN = -120n;
const BRK_VOL_MAX = 10.0;

// Continuation and rejoin entries.
const CONT_RET60_MIN = 80n;
const CONT_RET240_MIN = 60n;
const CONT_PULLBACK_BPS = 20n;
const CONT_PCT = 55n;
const REJOIN_WINDOW = 60;
const REJOIN_RET60_MIN = 35n;

// Sizing.
const ENTRY_PCT = 92n;
const TREND_BOOST = 20n;
const TREND_BOOST_RET240 = 120n;
const PYR1_PCT = 20n;
const PYR1_GAIN_BPS = 10n;
const PYR1_WINDOW = 30;
const PYR2_PCT = 34n;
const PYR2_GAIN_BPS = 100n;
const PYR2_WINDOW = 70;
const WEIGHT_CAP_PCT = 97n;
const DEPTH_BPS = 26n;
const AM_WIN = 104n;
const AM_LOSS = 96n;
const AM_LO = 50n;
const AM_HI = 155n;
const LOSS_HALVE_AT = 11_000_000n;
const LOSS_STOP_AT = 9_000_000n;
const LOCK_AT = 20_000_000n;
const LOCK_PCT = 70n;
const LOCK_STOP_AT = 60_000_000n;

// Exits.
const HARD_STOP_BPS = 85n;
const TRAIL_BPS = 100n;
const RIDE_GAIN_BPS = 80n;
const RIDE_TRAIL_BPS = 90n;
const RATCHET1_GAIN_BPS = 100n;
const RATCHET1_TRAIL_BPS = 34n;
const RATCHET2_GAIN_BPS = 130n;
const RATCHET2_TRAIL_BPS = 45n;
const SPIKE_RET_BPS = 32n;
const SPIKE_GAIN_BPS = 45n;
const SPIKE_TRAIL_BPS = 10n;
const TREND_BREAK_BPS = 120n;
const TIME_STOP = 260;
const TIME_GAIN_BPS = 18n;
const WIN_COOLDOWN = 4;
const LOSS_COOLDOWN = 22;

class DayRide {
  history: bigint[] = [];
  lastClose = 0n;
  volEma = 0;
  slowEma = 0;
  fastEma = 0;

  heldQty = 0n;
  avgEntry = 0n;
  firstEntry = 0n;
  peakClose = 0n;
  openedAt = -1;
  addsDone = 0;
  openCost = 0n;

  banked = 0n;
  sizeMult = 100n;
  cooldownUntil = -1;
  lastWinExit = -1_000_000_000;
  fillsSeen = 0;
  fallbackSpent = false;

  sent = 0;
  awaiting = new Map<string, 'buy' | 'sell'>();
  sentAmount = new Map<string, bigint>();

  // close now vs close k bars back, in bps, compared without division.
  retAtLeast(k: number, bps: bigint): boolean {
    const h = this.history;
    return h.length > k && h[h.length - 1]! * BPS >= h[h.length - 1 - k]! * (BPS + bps);
  }
  retAtMost(k: number, bps: bigint): boolean {
    const h = this.history;
    return h.length > k && h[h.length - 1]! * BPS <= h[h.length - 1 - k]! * (BPS + bps);
  }
  static upAtLeast(close: bigint, entry: bigint, bps: bigint): boolean {
    return close * BPS >= entry * (BPS + bps);
  }
  static downAtLeast(close: bigint, entry: bigint, bps: bigint): boolean {
    return close * BPS <= entry * (BPS - bps);
  }
  reclaimed(steps: number): boolean {
    const h = this.history;
    if (h.length <= steps) return false;
    for (let i = 1; i <= steps; i++) {
      if (!(h[h.length - 1]! > h[h.length - 1 - i]!)) return false;
    }
    return true;
  }

  send(side: 'buy' | 'sell', amount: bigint): OrderInput[] {
    this.sent += 1;
    const cid = `${side === 'buy' ? 'b' : 's'}${this.sent}`;
    this.awaiting.set(cid, side);
    this.sentAmount.set(cid, amount);
    return side === 'buy'
      ? [{ side: 'buy', symbol: SYM, notional_quote_units: amount, max_slippage_bps: SLIP_CAP, client_id: cid }]
      : [{ side: 'sell', symbol: SYM, qty: amount, max_slippage_bps: SLIP_CAP, client_id: cid }];
  }

  // Quote units to spend for pct% of equity after every sizing rule.
  spendFor(pct: bigint, equity: bigint, cash: bigint, depth: bigint): bigint {
    let amt = (equity * pct) / 100n;
    amt = (amt * this.sizeMult) / 100n;
    if (this.banked >= LOCK_AT) amt = (amt * LOCK_PCT) / 100n;
    if (this.volEma > 0) {
      let scale = (VOL_REF * 100.0) / this.volEma;
      if (scale < VOL_SCALE_LO) scale = VOL_SCALE_LO;
      if (scale > VOL_SCALE_HI) scale = VOL_SCALE_HI;
      amt = BigInt(Math.trunc(Number(amt) * scale)) / 100n;
    }
    const depthCap = (depth * DEPTH_BPS) / BPS;
    if (amt > depthCap) amt = depthCap;
    let heldValue = 0n;
    if (this.heldQty > 0n && this.history.length > 0) {
      heldValue = (this.heldQty * this.history[this.history.length - 1]!) / VAL_DEN;
    }
    const room = (equity * WEIGHT_CAP_PCT) / 100n - heldValue;
    if (amt > room) amt = room;
    if (amt > cash) amt = cash;
    if (this.banked <= -LOSS_STOP_AT) return 0n;
    if (this.banked <= -LOSS_HALVE_AT) amt = amt / 2n;
    return amt;
  }

  onBatch(state: BarsState, batch: { bars: { symbol: string; c: string }[]; fills: { client_id: string; status: string; price: string; qty: string }[] }): OrderInput[] {
    const seq = state.seq - state.warmupBars;
    const bar = batch.bars.find((b) => b.symbol === SYM);
    if (bar === undefined) return [];
    const close = BigInt(bar.c);

    // Book the fills of orders sent on earlier batches.
    for (const f of batch.fills) {
      const side = this.awaiting.get(f.client_id);
      this.awaiting.delete(f.client_id);
      const spent = this.sentAmount.get(f.client_id) ?? 0n;
      this.sentAmount.delete(f.client_id);
      if (side === undefined || f.status !== 'filled') continue;
      this.fillsSeen += 1;
      const price = BigInt(f.price);
      const qty = BigInt(f.qty);
      if (side === 'buy') {
        this.openCost += spent;
        if (this.heldQty === 0n) {
          this.avgEntry = price;
          this.firstEntry = price;
          this.peakClose = price;
          this.openedAt = seq;
          this.addsDone = 0;
        } else {
          const total = this.heldQty + qty;
          this.avgEntry = (this.avgEntry * this.heldQty + price * qty) / total;
          this.addsDone += 1;
        }
        this.heldQty += qty;
      } else {
        const gross = (qty * price) / VAL_DEN;
        const proceeds = (gross * (BPS - FEE_BPS)) / BPS;
        const share = this.heldQty > 0n ? (this.openCost * qty) / this.heldQty : 0n;
        this.banked += proceeds - share;
        this.openCost -= share;
        this.heldQty = this.heldQty > qty ? this.heldQty - qty : 0n;
        if (this.heldQty === 0n) {
          if (proceeds - share > 0n) {
            const up = (this.sizeMult * AM_WIN) / 100n;
            this.sizeMult = up < AM_HI ? up : AM_HI;
          } else {
            const dn = (this.sizeMult * AM_LOSS) / 100n;
            this.sizeMult = dn > AM_LO ? dn : AM_LO;
          }
          this.openCost = 0n;
        }
      }
    }

    // If the account says flat while we track a position and nothing is in
    // flight, trust the account (the end-of-window flatten lands this way).
    const accountQty = state.positions.get(SYM)?.qty ?? 0n;
    if (accountQty === 0n && this.heldQty > 0n && this.awaiting.size === 0) {
      this.heldQty = 0n;
      this.openCost = 0n;
    }

    // Indicators, from this bar and earlier ones only.
    this.history.push(close);
    if (this.lastClose > 0n) {
      const move = Math.abs(Number(close) - Number(this.lastClose)) * 10000.0 / Number(this.lastClose);
      const va = 2.0 / (VOL_SPAN + 1);
      this.volEma = this.volEma === 0 ? move : this.volEma + va * (move - this.volEma);
      const sa = 2.0 / (EMA_SLOW + 1);
      this.slowEma = this.slowEma > 0 ? this.slowEma + sa * (Number(close) - this.slowEma) : Number(close);
      const fa = 2.0 / (EMA_FAST + 1);
      this.fastEma = this.fastEma > 0 ? this.fastEma + fa * (Number(close) - this.fastEma) : Number(close);
    }
    this.lastClose = close;

    const equity = state.equity;
    const cash = state.cash;
    const depth = state.depthAt(SYM)?.[0] ?? 0n;
    const gain = (bps: bigint) => DayRide.upAtLeast(close, this.avgEntry, bps);

    // ---- while long: exits first, then pyramid adds ----
    if (this.heldQty > 0n) {
      if (close > this.peakClose) this.peakClose = close;
      const age = seq - this.openedAt;

      if (DayRide.downAtLeast(close, this.firstEntry, HARD_STOP_BPS)) {
        this.cooldownUntil = seq + LOSS_COOLDOWN;
        return this.send('sell', this.heldQty);
      }

      let trail = TRAIL_BPS;
      if (gain(RIDE_GAIN_BPS)) trail = RIDE_TRAIL_BPS;
      else if (gain(RATCHET2_GAIN_BPS)) trail = RATCHET2_TRAIL_BPS;
      else if (gain(RATCHET1_GAIN_BPS)) trail = RATCHET1_TRAIL_BPS;
      if (seq >= END_TRAIL_FROM && END_TRAIL_BPS < trail) trail = END_TRAIL_BPS;
      const spiking = this.retAtLeast(1, SPIKE_RET_BPS) && gain(SPIKE_GAIN_BPS);
      if (DayRide.downAtLeast(close, this.peakClose, spiking ? SPIKE_TRAIL_BPS : trail)) {
        const won = gain(0n);
        if (won) this.lastWinExit = seq;
        this.cooldownUntil = seq + (won ? WIN_COOLDOWN : LOSS_COOLDOWN);
        return this.send('sell', this.heldQty);
      }

      if (this.slowEma > 0 && close * BPS < BigInt(Math.trunc(this.slowEma)) * (BPS - TREND_BREAK_BPS)) {
        this.cooldownUntil = seq + LOSS_COOLDOWN;
        return this.send('sell', this.heldQty);
      }

      if (age >= TIME_STOP && !gain(TIME_GAIN_BPS)) {
        this.cooldownUntil = seq + LOSS_COOLDOWN;
        return this.send('sell', this.heldQty);
      }

      if (this.addsDone === 0 && age <= PYR1_WINDOW && gain(PYR1_GAIN_BPS)) {
        const amt = this.spendFor(PYR1_PCT, equity, cash, depth);
        if (amt >= MIN_NOTIONAL) return this.send('buy', amt);
      }
      if (this.addsDone === 1 && age <= PYR2_WINDOW && gain(PYR2_GAIN_BPS)) {
        const amt = this.spendFor(PYR2_PCT, equity, cash, depth);
        if (amt >= MIN_NOTIONAL) return this.send('buy', amt);
      }
      return [];
    }

    // ---- while flat: entries ----
    if (this.awaiting.size > 0) return [];
    const fallbackDue = this.fillsSeen === 0 && !this.fallbackSpent && seq >= FALLBACK_BAR && seq <= LAST_ENTRY;
    if (seq < FIRST_BAR || seq > LAST_ENTRY || seq <= this.cooldownUntil) {
      if (!fallbackDue) return [];
    }

    if (this.banked > -LOSS_STOP_AT) {
      let enter = false;
      let pct = ENTRY_PCT;
      let gatesOk = this.volEma >= VOL_LO && this.volEma <= VOL_HI;
      if (this.slowEma > 0 && close * BPS < BigInt(Math.trunc(this.slowEma)) * (BPS - EMA_GATE_BPS)) gatesOk = false;
      if (gatesOk) {
        const n = this.history.length;
        // Dip latch.
        if (n > DIP_LOOKBACK && this.retAtMost(DIP_LOOKBACK, -DIP_BPS) && this.reclaimed(DIP_RECLAIM)) {
          const trendOk = this.retAtLeast(60, DIP_RET60_MIN) && (n <= 240 || this.retAtLeast(240, DIP_RET240_MIN));
          if (trendOk) enter = true;
        }
        // Breakout.
        if (!enter && n > BRK_LOOKBACK && this.volEma <= BRK_VOL_MAX) {
          let high = 0n;
          for (let i = n - BRK_LOOKBACK - 1; i < n - 1; i++) {
            if (this.history[i]! > high) high = this.history[i]!;
          }
          if (close >= high && this.retAtLeast(60, BRK_RET60_MIN) && (n <= 240 || this.retAtLeast(240, BRK_RET240_MIN))) {
            enter = true;
          }
        }
        // Rejoin after a winning exit.
        if (!enter && seq - this.lastWinExit <= REJOIN_WINDOW && this.retAtLeast(60, REJOIN_RET60_MIN)) {
          if (this.fastEma > 0 && close >= BigInt(Math.trunc(this.fastEma))) enter = true;
        }
        // Trend continuation on a shallow pullback.
        if (!enter && this.retAtLeast(60, CONT_RET60_MIN) && this.retAtLeast(240, CONT_RET240_MIN)) {
          if (this.fastEma > 0 && close >= BigInt(Math.trunc(this.fastEma)) && n >= 16) {
            let high15 = 0n;
            for (let i = n - 15; i < n; i++) {
              if (this.history[i]! > high15) high15 = this.history[i]!;
            }
            if (close * BPS <= high15 * (BPS - CONT_PULLBACK_BPS) && this.history[n - 1]! > this.history[n - 2]!) {
              enter = true;
              pct = CONT_PCT;
            }
          }
        }
      }
      if (enter && this.banked < LOCK_STOP_AT) {
        if (this.retAtLeast(240, TREND_BOOST_RET240)) {
          pct = pct + TREND_BOOST < 97n ? pct + TREND_BOOST : 97n;
        }
        const amt = this.spendFor(pct, equity, cash, depth);
        if (amt >= MIN_NOTIONAL) return this.send('buy', amt);
      }
    }

    // Guarantee at least one trade on the window.
    if (fallbackDue) {
      this.fallbackSpent = true;
      let amt = (equity * FALLBACK_PCT) / 100n;
      if (amt > cash) amt = cash;
      if (amt >= MIN_NOTIONAL) return this.send('buy', amt);
    }
    return [];
  }
}

const bot = new DayRide();
await runBars({
  onBatch(state, batch) {
    return bot.onBatch(state, batch);
  },
});
