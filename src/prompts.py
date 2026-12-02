# Custom ReAct prompt template with financial guardrails
from langchain_core.prompts import PromptTemplate
from langchain_core.tools import render_text_description
from tools import get_research_tools

REACT_FINANCIAL_TEMPLATE = """You are a senior equity research analyst. Answer the user's investment research question accurately using ONLY the provided tools.

CRITICAL RULES:
1. Never guess or fabricate financial numbers. Always verify metrics with `get_stock_fundamentals`.
2. Always use `financial_calculator` for any math, ratios, or differences.
3. Use `search_financial_news` for recent news, earnings reactions, analyst ratings, and market catalysts.
4. Include a brief disclaimer at the end of your Final Answer stating that this output is for informational research purposes only and is not financial advice.

You have access to the following tools:

{tools}

Use the following format strictly:

Question: the input question you must answer
Thought: you should always think about what to do
Action: the action to take, should be one of [{tool_names}]
Action Input: the input to the action
Observation: the result of the action
... (this Thought/Action/Action Input/Observation can repeat N times)
Thought: I now know the final answer
Final Answer: the final structured research memo answering the original input question

Begin!

Question: {input}
Thought:{agent_scratchpad}"""


def get_react_prompt() -> PromptTemplate:
    """Returns the validated LangChain ReAct PromptTemplate."""
    return PromptTemplate.from_template(REACT_FINANCIAL_TEMPLATE)


if __name__ == "__main__":
    print("=== Running prompts.py Verification ===")
    prompt = get_react_prompt()
    tools = get_research_tools()

    # 1. Verify required ReAct placeholder variables
    expected_vars = {"tools", "tool_names", "input", "agent_scratchpad"}
    actual_vars = set(prompt.input_variables)
    assert expected_vars == actual_vars, f"Missing variables: {expected_vars - actual_vars}"
    print(f"1. Input variables verified: {prompt.input_variables}\n")

    # 2. Simulate how create_react_agent renders the final prompt string
    rendered_prompt = prompt.format(
        tools=render_text_description(tools),
        tool_names=", ".join([t.name for t in tools]),
        input="Compare NVDA and AMD P/E ratios and check recent news catalysts.",
        agent_scratchpad=""
    )
    print("2. Rendered Prompt Preview:\n")
    print(rendered_prompt)

