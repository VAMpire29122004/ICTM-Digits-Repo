"""Google-Sheets storage + abuse protection for ICTM-Digits v2.1 (no Streamlit imports).

Design goals
  * Visitors can only APPEND rows. Nothing in the app deletes or edits existing data.
  * Writes are queued and sent in batches by ONE background thread, so a traffic spike cannot hit
    the Google Sheets rate limit, and a slow/failed write never blocks (or breaks) a visitor's game.
  * Hard caps (per session, per hour, total rows) stop floods from filling the spreadsheet.
  * Reads skip the large `pixels` column; the gallery fetches only the rows it shows.
"""
from __future__ import annotations

import collections
import re
import threading
import time

import gspread
import pandas as pd
from google.oauth2.service_account import Credentials
from gspread.utils import rowcol_to_a1

import core

SCOPES_SHEETS = ["https://www.googleapis.com/auth/spreadsheets"]
SCOPES_FULL = SCOPES_SHEETS + ["https://www.googleapis.com/auth/drive"]


def col_letter(n):
    return re.sub(r"\d+", "", rowcol_to_a1(1, n))


def _pad(rows, width):
    return [list(r) + [""] * (width - len(r)) for r in rows]


# ------------------------------------------------------------------ limits
class SlidingLimit:
    """Allow at most `max_events` per `window_s` seconds."""

    def __init__(self, max_events, window_s):
        self.max_events, self.window_s = max_events, window_s
        self.events = collections.deque()
        self.lock = threading.Lock()

    def allow(self, now=None):
        now = time.time() if now is None else now
        with self.lock:
            while self.events and now - self.events[0] > self.window_s:
                self.events.popleft()
            if len(self.events) >= self.max_events:
                return False
            self.events.append(now)
            return True


def session_gate(state, now, min_interval=2.5, max_total=150):
    """Per-session guard. `state` is a plain dict kept in st.session_state. Returns (ok, message)."""
    if state.get("count", 0) >= max_total:
        return False, "That's a lot of battles from one visitor! Come back later or share the app with a friend."
    if now - state.get("last", 0.0) < min_interval:
        return False, "Easy there! Give the models a second to catch their breath."
    state["last"] = now
    state["count"] = state.get("count", 0) + 1
    return True, ""


# ------------------------------------------------------------------ store
class Store:
    def __init__(self, creds_info, sheet_id=None, sheet_name="MNIST_Feedback_Data", worksheet="v2_all_models"):
        self.creds_info = dict(creds_info)
        self.sheet_id = sheet_id or None
        self.sheet_name = sheet_name
        self.worksheet_name = worksheet

    # A fresh client per use keeps threads from sharing one HTTP session.
    def authorize(self):
        # With a spreadsheet ID only the Sheets scope is needed (least privilege); the Drive scope
        # is only required to look a spreadsheet up by its title.
        scopes = SCOPES_SHEETS if self.sheet_id else SCOPES_FULL
        return gspread.authorize(Credentials.from_service_account_info(self.creds_info, scopes=scopes))

    def worksheet(self, client=None, create=False):
        client = client or self.authorize()
        sh = client.open_by_key(self.sheet_id) if self.sheet_id else client.open(self.sheet_name)
        try:
            return sh.worksheet(self.worksheet_name)
        except gspread.exceptions.WorksheetNotFound:
            if not create:
                return None
            return sh.add_worksheet(title=self.worksheet_name, rows=2000, cols=40)

    # ---- reads
    def scoreboard_df(self):
        """Every row WITHOUT the pixels column (small and fast)."""
        ws = self.worksheet()
        if ws is None:
            return None
        header = ws.row_values(1)
        n = len(ws.col_values(1))
        if not header or n < 2:
            return None
        last = col_letter(len(header))
        if "pixels" in header:
            p = header.index("pixels") + 1
            ranges, names = [], []
            if p > 1:
                ranges.append(f"A2:{col_letter(p - 1)}{n}")
                names += header[:p - 1]
            if p < len(header):
                ranges.append(f"{col_letter(p + 1)}2:{last}{n}")
                names += header[p:]
            blocks = ws.batch_get(ranges)
            widths = ([p - 1] if p > 1 else []) + ([len(header) - p] if p < len(header) else [])
            padded = [_pad(blk, w) for blk, w in zip(blocks, widths)]
            rows = []
            for i in range(max(len(blk) for blk in padded)):
                row = []
                for blk, w in zip(padded, widths):
                    row += blk[i] if i < len(blk) else [""] * w
                rows.append(row)
            return pd.DataFrame(rows, columns=names)
        vals = ws.get(f"A2:{last}{n}")
        return pd.DataFrame(_pad(vals, len(header)), columns=header)

    def recent_rows(self, k=200):
        """The last k rows INCLUDING pixels."""
        ws = self.worksheet()
        if ws is None:
            return None
        header = ws.row_values(1)
        n = len(ws.col_values(1))
        if not header or n < 2:
            return None
        start = max(2, n - k + 1)
        vals = ws.get(f"A{start}:{col_letter(len(header))}{n}")
        return pd.DataFrame(_pad(vals, len(header)), columns=header)

    def approved_rows(self, k=40):
        """Rows you marked moderation=approve in the sheet (latest k), including pixels."""
        ws = self.worksheet()
        if ws is None:
            return None
        header = ws.row_values(1)
        if "moderation" not in header:
            return None
        col = ws.col_values(header.index("moderation") + 1)
        rows = [i + 1 for i, v in enumerate(col) if i > 0 and str(v).strip().lower() == "approve"][-k:]
        if not rows:
            return None
        last = col_letter(len(header))
        blocks = ws.batch_get([f"A{r}:{last}{r}" for r in rows])
        data = [b[0] for b in blocks if len(b)]
        return pd.DataFrame(_pad(data, len(header)), columns=header)


# ------------------------------------------------------------------ batching writer
class LogQueue:
    def __init__(self, store, flush_every=8.0, batch=200, max_queue=2000, hourly_cap=1500, total_cap=30000, base_backoff=2.0):
        self.store = store
        self.base_backoff = base_backoff
        self.flush_every, self.batch, self.max_queue, self.total_cap = flush_every, batch, max_queue, total_cap
        self.hourly = SlidingLimit(hourly_cap, 3600)
        self.q = collections.deque()
        self.lock = threading.Lock()
        self.stats = dict(submitted=0, written=0, paused=0, failures=0, last_error="", last_flush=None)
        self._wake = threading.Event()
        self._stop = threading.Event()
        self._thread = None
        self._backoff = 0.0
        self._client = None

    def submit(self, row):
        """Queue one row. Returns "queued" or "paused" (caps reached). Never raises, never blocks on Google."""
        with self.lock:
            if len(self.q) >= self.max_queue or not self.hourly.allow():
                self.stats["paused"] += 1
                return "paused"
            self.q.append(row)
            self.stats["submitted"] += 1
        self._wake.set()
        return "queued"

    def pending(self):
        with self.lock:
            return len(self.q)

    def flush_once(self):
        """Write up to `batch` queued rows in ONE API call. Returns rows written (0 if nothing / failed)."""
        with self.lock:
            rows = [self.q.popleft() for _ in range(min(self.batch, len(self.q)))]
        if not rows:
            return 0
        try:
            if self._client is None:
                self._client = self.store.authorize()
            ws = self.store.worksheet(self._client, create=True)
            header = ws.row_values(1)
            existing = max(0, len(ws.col_values(1)) - (1 if header else 0))
            if existing >= self.total_cap:
                self.stats["paused"] += len(rows)
                self.stats["last_error"] = "total row cap reached; logging paused"
                return 0
            new_header = list(header)
            for r in rows:
                new_header, _ = core.align_row(new_header, r)
            if new_header != header:
                if len(new_header) > ws.col_count:
                    ws.add_cols(len(new_header) - ws.col_count)
                ws.update(range_name="A1", values=[new_header])
            ws.append_rows([[r.get(h, "") for h in new_header] for r in rows], value_input_option="RAW")
            self.stats["written"] += len(rows)
            self.stats["last_flush"] = time.strftime("%H:%M:%S")
            self._backoff = 0.0
            return len(rows)
        except Exception as e:  # noqa: BLE001  (never show Google error text to visitors)
            with self.lock:
                self.q.extendleft(reversed(rows))          # put them back, oldest first
            self.stats["failures"] += 1
            self.stats["last_error"] = f"{type(e).__name__}: {str(e)[:150]}"
            self._client = None
            self._backoff = min(60.0, (self._backoff or self.base_backoff) * 2)
            print("[logqueue] write failed:", self.stats["last_error"], flush=True)
            return 0

    def _loop(self):
        while not self._stop.is_set():
            if not self.pending():
                self._wake.wait(timeout=30)
                self._wake.clear()
                if self._stop.is_set():
                    break
                if not self.pending():
                    continue
                time.sleep(self.flush_every)               # let a few rows accumulate -> fewer API calls
            else:                                          # rows left over from a failed write: retry with backoff
                time.sleep(max(self._backoff, self.flush_every))
            while self.pending():
                if not self.flush_once():
                    break

    def start(self):
        if self._thread is None or not self._thread.is_alive():
            self._stop.clear()
            self._thread = threading.Thread(target=self._loop, name="logqueue", daemon=True)
            self._thread.start()
        return self

    def stop(self):
        self._stop.set()
        self._wake.set()
