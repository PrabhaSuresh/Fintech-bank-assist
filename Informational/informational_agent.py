from typing import Dict, TypedDict, Optional
from langgraph.graph import StateGraph, END
from langchain_core.prompts import ChatPromptTemplate
from langchain_openai import ChatOpenAI
import os
from dotenv import load_dotenv
load_dotenv()
import csv
import re
import json
from datetime import datetime, timedelta


# ── State ──────────────────────────────────────────────────────────────────────
# acc_id is populated once at login and shared across every node.
# It is intentionally NOT collected via input() anywhere inside the graph.

class State(TypedDict):
    query:   str
    acc_id:  str          # set at login; shared across the whole session
    Indent:  str
    response: str


# ── Helpers ────────────────────────────────────────────────────────────────────

def extract_dates(query: str) -> tuple[Optional[datetime], Optional[datetime]]:
    """
    Uses an LLM to extract an optional from-date and to-date from the user query.
    Returns a (from_date, to_date) tuple where each element is either a
    datetime object or None if the date wasn't mentioned.
    """
    prompt = ChatPromptTemplate.from_messages([
        (
            "system",
            "You are a date extractor for a banking assistant.\n\n"
            "From the user's query, extract a FROM date and a TO date if present.\n"
            "Dates may be written as month names, MM-YYYY, YYYY-MM-DD, relative terms "
            "(e.g. 'last month', 'this year'), or any natural language form.\n\n"
            "TODAY'S DATE: {today}\n\n"
            "OUTPUT RULES:\n"
            "- Respond with ONLY a raw JSON object — no markdown, no explanation.\n"
            "- Format: {{\"from\": \"YYYY-MM-DD\", \"to\": \"YYYY-MM-DD\"}}\n"
            "- If a date is not present, use null for that field.\n"
            "- For month-level ranges, from = first day of the month, "
            "to = last day of the month.\n"
            "- Example: {{\"from\": \"2025-01-01\", \"to\": \"2025-03-31\"}}"
        ),
        ("human", "{query}")
    ])

    model = ChatOpenAI(model="gpt-4o-mini", temperature=0)
    chain = prompt | model
    raw = chain.invoke({
        "query": query,
        "today": datetime.today().strftime("%Y-%m-%d")
    }).content.strip()

    try:
        data = json.loads(raw)
        from_date = datetime.strptime(data["from"], "%Y-%m-%d") if data.get("from") else None
        to_date   = datetime.strptime(data["to"],   "%Y-%m-%d") if data.get("to")   else None
        return from_date, to_date
    except Exception:
        return None, None


# ── Nodes ──────────────────────────────────────────────────────────────────────

def categorize(state: State) -> State:
    """Classifies the user query into one of three banking intents."""
    prompt = ChatPromptTemplate.from_messages([
        (
            "system",
            "You are a STRICT intent classifier for a banking customer support agent.\n\n"
            "You MUST classify the user's query into EXACTLY ONE of the following intents:\n\n"
            "check_balance\n"
            "account_statement\n"
            "transaction_history\n\n"
            "DEFINITIONS:\n"
            "- check_balance: User asks for current balance, available balance, or account balance.\n"
            "- account_statement: User asks for bank statement, full statement, or transactions over a date range.\n"
            "- transaction_history: User asks for recent transactions, last N transactions, or recent activity.\n\n"
            "STRICT OUTPUT RULES:\n"
            "- Output MUST be EXACTLY ONE of the three intent names above.\n"
            "- Output MUST be lowercase.\n"
            "- Output MUST contain NO spaces, NO punctuation, NO newlines.\n"
            "- Output MUST contain NO explanations or extra text.\n"
            "- If uncertain, choose the MOST RELEVANT intent.\n\n"
            "INVALID OUTPUT EXAMPLES (DO NOT DO THIS):\n"
            "- \"check balance\"\n"
            "- \"Intent: check_balance\"\n"
            "- \"transaction history\"\n"
            "- \"check_balance\\n\"\n\n"
            "VALID OUTPUT EXAMPLES (ONLY THESE):\n"
            "check_balance\n"
            "account_statement\n"
            "transaction_history"
        ),
        ("human", "{query}")
    ])

    model = ChatOpenAI(model="gpt-4o-mini", temperature=0)
    chain = prompt | model
    result = chain.invoke({"query": state["query"]}).content.strip().lower()
    return {**state, "Indent": result}


def check_balance(state: State) -> State:
    """Looks up the balance for the account ID already in state."""
    acc_id = state["acc_id"]
    path   = r"C:\merged_partition_content\Prabha\AI430_INTERN\Agents\bcs_agent\Informational\dummy_db\accounts.csv"

    with open(path, mode="r", newline="") as file:
        reader = csv.DictReader(file)
        for row in reader:
            if row["account_id"] == acc_id:
                balance = row["balance"]
                return {**state, "response": f"Your account ({acc_id}) has an available balance of {balance}."}

    return {**state, "response": "Sorry, I could not find the account details. Please contact support."}


def account_statement(state: State) -> State:
    """
    Returns a statement for the account in state.
    Dates are extracted from the query; if none are found, returns the full history.
    """
    acc_id = state["acc_id"]
    path   = r"C:\merged_partition_content\Prabha\AI430_INTERN\Agents\bcs_agent\Informational\dummy_db\transactions.csv"

    # ── Extract dates from the query ──
    from_date, to_date = extract_dates(state["query"])

    transactions   = []
    account_exists = False

    with open(path, mode="r", newline="") as file:
        reader = csv.DictReader(file)
        for row in reader:
            if row["account_id"] == acc_id:
                account_exists = True

                if from_date and to_date:
                    txn_date = datetime.strptime(row["date"], "%Y-%m-%d")
                    if not (from_date <= txn_date <= to_date):
                        continue

                transactions.append(row)

    if not account_exists:
        return {**state, "response": "Invalid Account ID. Please contact support."}

    if not transactions:
        return {**state, "response": "No transactions found for the selected period."}

    transactions.sort(key=lambda x: x["date"])

    return {
        **state,
        "response": {
            "title":        "account_statement",
            "from_date":    from_date.strftime("%Y-%m-%d") if from_date else "all",
            "to_date":      to_date.strftime("%Y-%m-%d")   if to_date   else "all",
            "transactions": [
                {
                    "date":        txn["date"],
                    "account_id":  txn["account_id"],
                    "amount":      txn["amount"],
                    "description": txn["description"],
                }
                for txn in transactions
            ],
        },
    }


def transaction_history(state: State) -> State:
    """
    Returns recent transactions for the account in state.
    - If dates are found in the query  → filter by that date range.
    - If no dates are found            → return the last 15 transactions.
    """
    acc_id = state["acc_id"]
    path   = r"C:\merged_partition_content\Prabha\AI430_INTERN\Agents\bcs_agent\Informational\dummy_db\transactions.csv"

    # ── Extract dates from the query ──
    from_date, to_date = extract_dates(state["query"])
    use_date_filter    = from_date is not None or to_date is not None

    all_account_txns = []
    account_exists   = False

    with open(path, mode="r", newline="") as file:
        reader = csv.DictReader(file)
        for row in reader:
            if row["account_id"] == acc_id:
                account_exists = True
                all_account_txns.append(row)

    if not account_exists:
        return {**state, "response": "Invalid Account ID. Please verify and try again."}

    if use_date_filter:
        # ── Date-range mode ──
        filtered = []
        for row in all_account_txns:
            txn_date = datetime.strptime(row["date"], "%Y-%m-%d")
            after_from = (from_date is None) or (txn_date >= from_date)
            before_to  = (to_date   is None) or (txn_date <= to_date)
            if after_from and before_to:
                filtered.append(row)

        transactions = sorted(filtered, key=lambda x: x["date"], reverse=True)
        period_label = (
            f"{from_date.strftime('%Y-%m-%d') if from_date else 'beginning'} "
            f"to {to_date.strftime('%Y-%m-%d') if to_date else 'today'}"
        )
    else:
        # ── Default mode: last 15 transactions ──
        transactions = sorted(all_account_txns, key=lambda x: x["date"], reverse=True)[:15]
        period_label = "last 15 transactions"

    if not transactions:
        return {**state, "response": "No transactions found for the selected period."}

    return {
        **state,
        "response": {
            "title":        "recent_transactions",
            "period":       period_label,
            "account_id":   acc_id,
            "transactions": [
                {
                    "date":        txn["date"],
                    "type":        txn["type"],
                    "amount":      txn["amount"],
                    "description": txn["description"],
                }
                for txn in transactions
            ],
        },
    }




def route_function(state: State) -> str:
    intent_map = {
        "check_balance":      "check_balance",
        "account_statement":  "account_statement",
        "transaction_history":"transaction_history",
    }
    return intent_map.get(state["Indent"], "check_balance")



workflow = StateGraph(State)

workflow.add_node("categorize",          categorize)
workflow.add_node("check_balance",       check_balance)
workflow.add_node("account_statement",   account_statement)
workflow.add_node("transaction_history", transaction_history)

workflow.add_conditional_edges(
    "categorize",
    route_function,
    {
        "check_balance":       "check_balance",
        "account_statement":   "account_statement",
        "transaction_history": "transaction_history",
    },
)

workflow.add_edge("check_balance",       END)
workflow.add_edge("account_statement",   END)
workflow.add_edge("transaction_history", END)

workflow.set_entry_point("categorize")

info_app = workflow.compile()



def informational_assist(query: str, acc_id: str) -> str:
    """
    Entry point called from the login-aware layer.
    acc_id is resolved at login and passed in here — never collected inside the graph.
    """
    result = info_app.invoke({"query": query, "acc_id": acc_id})
    return result["response"]