"""
nse_client.py
-------------
Small adapter around `nselib` for the NSE data this project needs:
  1. F&O bhavcopy
  2. Live option chains
  3. F&O ban-period securities
  4. Current F&O stock universe

`nselib` owns the NSE session/cookie details and archive URL handling. This
module keeps the older `NSEClient` surface stable for the rest of the pipeline.
"""

from __future__ import annotations

from datetime import date, datetime
from typing import Any

import pandas as pd
from nselib import capital_market, derivatives


class NSEClient:
    """Project-facing NSE data client backed by `nselib`."""

    @staticmethod
    def _nselib_date(value: date | datetime | str | None) -> str:
        """Return the dd-mm-YYYY date format expected by nselib."""
        if value is None:
            value = date.today()
        if isinstance(value, datetime):
            return value.strftime("%d-%m-%Y")
        if isinstance(value, date):
            return value.strftime("%d-%m-%Y")
        return value

    @staticmethod
    def _first_present(row: pd.Series, *columns: str, default: Any = 0) -> Any:
        for column in columns:
            if column in row and pd.notna(row[column]):
                return row[column]
        return default

    def get_option_chain_df(
        self,
        symbol: str,
        expiry_date: date | datetime | str | None = None,
        oi_mode: str = "full",
    ) -> pd.DataFrame:
        """
        Live option chain from nselib as a DataFrame.

        expiry_date is optional. If supplied, pass dd-mm-YYYY, date, or datetime.
        """
        expiry = self._nselib_date(expiry_date) if expiry_date else None
        return derivatives.nse_live_option_chain(
            symbol=symbol.upper(),
            expiry_date=expiry,
            oi_mode=oi_mode,
        )

    def get_option_chain(
        self,
        symbol: str,
        expiry_date: date | datetime | str | None = None,
    ) -> dict:
        """
        Live option chain for one underlying.

        Returns an NSE-style JSON dictionary so existing code can keep using
        synthetic.parse_option_chain(raw, expiry). Use get_option_chain_df()
        when you want nselib's DataFrame directly.
        """
        chain_df = self.get_option_chain_df(symbol, expiry_date=expiry_date, oi_mode="full")
        records = []
        timestamp = None

        for _, row in chain_df.iterrows():
            expiry = self._first_present(row, "Expiry_Date", "expiryDate", "expiryDates", default=None)
            timestamp = timestamp or self._first_present(row, "Fetch_Time", default=None)
            strike = self._first_present(row, "Strike_Price", "strikePrice", default=None)

            records.append({
                "strikePrice": strike,
                "expiryDate": expiry,
                "CE": {
                    "openInterest": self._first_present(row, "CALLS_OI"),
                    "changeinOpenInterest": self._first_present(row, "CALLS_Chng_in_OI"),
                    "totalTradedVolume": self._first_present(row, "CALLS_Volume"),
                    "impliedVolatility": self._first_present(row, "CALLS_IV"),
                    "lastPrice": self._first_present(row, "CALLS_LTP"),
                    "change": self._first_present(row, "CALLS_Net_Chng"),
                    "buyQuantity1": self._first_present(row, "CALLS_Bid_Qty"),
                    "buyPrice1": self._first_present(row, "CALLS_Bid_Price"),
                    "sellPrice1": self._first_present(row, "CALLS_Ask_Price"),
                    "sellQuantity1": self._first_present(row, "CALLS_Ask_Qty"),
                    "bidprice": self._first_present(row, "CALLS_Bid_Price"),
                    "askPrice": self._first_present(row, "CALLS_Ask_Price"),
                },
                "PE": {
                    "openInterest": self._first_present(row, "PUTS_OI"),
                    "changeinOpenInterest": self._first_present(row, "PUTS_Chng_in_OI"),
                    "totalTradedVolume": self._first_present(row, "PUTS_Volume"),
                    "impliedVolatility": self._first_present(row, "PUTS_IV"),
                    "lastPrice": self._first_present(row, "PUTS_LTP"),
                    "change": self._first_present(row, "PUTS_Net_Chng"),
                    "buyQuantity1": self._first_present(row, "PUTS_Bid_Qty"),
                    "buyPrice1": self._first_present(row, "PUTS_Bid_Price"),
                    "sellPrice1": self._first_present(row, "PUTS_Ask_Price"),
                    "sellQuantity1": self._first_present(row, "PUTS_Ask_Qty"),
                    "bidprice": self._first_present(row, "PUTS_Bid_Price"),
                    "askPrice": self._first_present(row, "PUTS_Ask_Price"),
                },
            })

        return {"records": {"timestamp": timestamp, "data": records}}

    def get_fo_bhavcopy(self, trade_date: date | datetime | str) -> pd.DataFrame:
        """Daily F&O bhavcopy as a DataFrame."""
        return derivatives.fno_bhav_copy(trade_date=self._nselib_date(trade_date))

    def get_stock_future_price(
        self,
        bhavcopy_df: pd.DataFrame,
        symbol: str,
        expiry: str,
    ) -> dict:
        """
        Pull settlement, underlying, OI, and volume for one stock future row.

        expiry should match the bhavcopy's expiry column format exactly.
        """
        symbol = symbol.upper()
        row = bhavcopy_df[
            (bhavcopy_df["TckrSymb"].astype(str).str.upper() == symbol)
            & (bhavcopy_df["FinInstrmTp"] == "STF")
            & (bhavcopy_df["XpryDt"].astype(str) == expiry)
        ]
        if row.empty:
            raise ValueError(
                f"No STF row found for {symbol} expiry {expiry}. "
                "Check symbol/expiry spelling against the raw bhavcopy."
            )

        row = row.iloc[0]
        return {
            "settle_price": row["SttlmPric"],
            "underlying_price": row["UndrlygPric"],
            "open_interest": row["OpnIntrst"],
            "volume": row["TtlTradgVol"],
        }

    def get_fo_ban_list(self, trade_date: date | datetime | str | None = None) -> list[str]:
        """
        Securities in the F&O ban period for the given date.

        Defaults to today when no date is supplied.
        """
        securities = derivatives.fno_security_in_ban_period(
            trade_date=self._nselib_date(trade_date)
        )
        if isinstance(securities, pd.DataFrame):
            if securities.empty:
                return []
            symbol_col = next(
                (col for col in securities.columns if col.lower() in {"symbol", "symbols", "security"}),
                securities.columns[0],
            )
            return securities[symbol_col].dropna().astype(str).str.strip().tolist()
        return [str(symbol).strip() for symbol in securities if str(symbol).strip()]

    def get_fno_stock_list(self) -> list[str]:
        """List of symbols currently in the F&O segment."""
        stocks_df = capital_market.fno_equity_list()
        symbol_col = next(
            (col for col in stocks_df.columns if col.lower() == "symbol"),
            stocks_df.columns[0],
        )
        return stocks_df[symbol_col].dropna().astype(str).str.upper().tolist()


if __name__ == "__main__":
    client = NSEClient()
    stocks = client.get_fno_stock_list()
    print(f"Found {len(stocks)} F&O stocks. First 10: {stocks[:10]}")
