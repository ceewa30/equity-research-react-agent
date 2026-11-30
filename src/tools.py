# Financial tools instantiated via Tool.from_function()
import json
import yfinance as yf
from langchain_core.tools import Tool
from langchain_tavily import TavilySearch
from dotenv import load_dotenv

load_dotenv(override=True)

def fetch_stock_fundamentals(ticker: str) -> str:
    """Fetches key valuation and balance sheet metrics for a given stock ticker."""
    try:
        clean_ticker = ticker.strip().upper().replace('"', '').replace("'", "")
        stock = yf.Ticker(clean_ticker)
        info = stock.info
        if not info or info.get("currentPrice") is None:
            return f"Error: No market data found for ticker '{clean_ticker}'. Verify the symbol."
        metrics = {
            "ticker": clean_ticker,
            "current_price": info.get("currentPrice"),
            "market_cap": info.get("marketCap"),
            "pe_ration": info.get("trailingPE"),
            "forward_pe": info.get("forwardPE"),
            "debt_to_equity": info.get("debtToEquity"),
            "revenue_growth": info.get("revenueGrowth"),
            "free_cash_flow": info.get("freeCashflow")
        }
        return json.dumps(metrics, indent=2)

    except Exception as e:
        return f"Error fetching fundaments for {ticker}: {str(e)}"

def calculate_financial_math(expression: str) -> str:
    """Safely evaluates arithmetic expressions for financial ratios and comparisons"""
    try:
        allowed_chars = set("0123456789+-*/(). ")
        if not all(char in allowed_chars for char in expression):
            return "Error: Invalid characters in mathematical expression."
        result = eval(expression, {"__builtins__": None}, {})
        return str(round(result, 4))
    except Exception as e:
        return f"Calculation error: {str(e)}"

def search_financial_news(query: str) -> str:
    """Searches recent financial news, analyst ratings, and market catalysts via Tavily."""
    try:
        tavily = TavilySearch(
            max_results=3,
            topic="finance",
            search_depth="basic"
        )
        results = tavily.invoke({"query": query.strip()})
        return json.dumps(results, indent=2)
    except Exception as e:
        return f"Error searching financial news: {str(e)}"

def get_research_tools() -> list:
    """Wraps raw Python functions into LangChain Tool instances."""
    fundamentals_tool = Tool.from_function(
        func=fetch_stock_fundamentals,
        name="get_stock_fundamentals",
        description=(
            "Useful for getting live stock price, P/E ratio, debt-to-equity, revenue growth, "
            "and free cash flow. Input must be a single valid stock ticker symbol (e.g., NVDA)."
        )
    )

    calculator_tool = Tool.from_function(
        func=calculate_financial_math,
        name="financial_calculator",
        description=(
            "Useful for performing exact math calculations like percentage differences or ratios. "
            "Input must be a pure mathematical expression like '(150.5 - 120.0) / 120.0'."
        )
    )

    new_search_tool = Tool.from_function(
        func=search_financial_news,
        name="search_financial_news",
        description=(
            "Useful for finding recent news, earnings reactions, analyst upgrades/downgrades, "
            "and market catalysts for a company. Input should be a concise search query."
        )
    )

    return [fundamentals_tool, calculator_tool, new_search_tool]


if __name__ == "__main__":
    # print("--- Testing Valid Ticker (NVDA) ---")
    # valid_res = fetch_stock_fundamentals("NVDA")
    # print(valid_res)

    # print("\n--- Testing Dirty Input ('  \"aapl\"  ') ---")
    # dirty_res = fetch_stock_fundamentals('  "aapl"  ')
    # print(dirty_res)

    # print("\n--- Testing Invalid Ticker (INVALID_TICKER_XYZ) ---")
    # invalid_res = fetch_stock_fundamentals("INVALID_TICKER_XYZ")
    # print(invalid_res)

    # # ---- calculate_financial_math -------

    # test_cases = [
    #     # 1. Valid financial math (e.g., YoY growth or P/E spread)
    #     ("Percentage Growth", "(150.5 - 120.0) / 120.0 * 100"),
    #     ("Valuation Spread", "45.82 - 31.14"),
        
    #     # 2. Edge cases (division by zero & syntax errors)
    #     ("Division by Zero", "100 / 0"),
    #     ("Malformed Syntax", "100 + * 50"),
        
    #     # 3. Security sandbox checks (blocking unsafe code execution)
    #     ("Blocked Function Call", "__import__('os').system('echo hacked')"),
    #     ("Blocked Letters/Variables", "abc + 123")
    # ]

    # for label, expr in test_cases:
    #     result = calculate_financial_math(expr)
    #     print(f"[{label}] Input: {expr!r} -> Output: {result}")


    print("=== Running Full tools.py Verification ===")
    tools = get_research_tools()
    tool_map = {t.name: t for t in tools}

    print(f"Registered tools: {list(tool_map.keys())}\n")

    print("1. Testing get_stock_fundamentals (NVDA):")
    print(tool_map["get_stock_fundamentals"].invoke("NVDA"), "\n")

    print("2. Testing financial_calculator:")
    print(tool_map["financial_calculator"].invoke("(150.50 - 120.00) / 120.00 * 100"), "\n")

    print("3. Testing search_financial_news (Tavily):")
    print(tool_map["search_financial_news"].invoke("NVDA latest earnings catalyst"))
