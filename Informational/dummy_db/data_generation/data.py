import csv
import random
from datetime import date, timedelta

# ---------------- CONFIG ---------------- #
START_DATE = date(2025, 1, 1)
END_DATE = date(2026, 1, 31)

ACCOUNTS = {
    "ACC1001": 50000,
    "ACC1002": 40000,
    "ACC1003": 45000,
    "ACC1004": 60000,
    "ACC1005": 38000,
    "ACC1006": 42000,
    "ACC1007": 48000,
    "ACC1008": 52000,
    "ACC1009": 39000,
    "ACC1010": 55000,
}

EXPENSES = [
    ("Grocery", 1000, 1800),
    ("Electricity Bill", 600, 1000),
    ("Online Shopping", 1400, 2600),
    ("ATM Withdrawal", 1600, 2800),
    ("Taxi", 400, 700),
    ("Mobile Recharge", 450, 700),
    ("Petrol", 700, 1200),
    ("Restaurant", 550, 900),
]

OUTPUT_FILE = "synthetic_bank_transactions_15_per_user.csv"
# --------------------------------------- #

def random_date(start, end):
    delta = end - start
    return start + timedelta(days=random.randint(0, delta.days))


def generate_transactions():
    transactions = []
    txn_id = 1

    for account_id, salary in ACCOUNTS.items():

        account_txns = []

        # ---- Salary credits (5) ----
        for _ in range(5):
            account_txns.append([
                f"TXN{txn_id:05d}",
                account_id,
                random_date(START_DATE, END_DATE),
                "CREDIT",
                salary + random.randint(-2000, 2000),
                "Salary"
            ])
            txn_id += 1

        # ---- Refund / Bonus (2) ----
        for _ in range(2):
            account_txns.append([
                f"TXN{txn_id:05d}",
                account_id,
                random_date(START_DATE, END_DATE),
                "CREDIT",
                random.randint(1800, 3500),
                random.choice(["Refund", "Bonus"])
            ])
            txn_id += 1

        # ---- Expenses (8) ----
        for _ in range(8):
            desc, low, high = random.choice(EXPENSES)
            account_txns.append([
                f"TXN{txn_id:05d}",
                account_id,
                random_date(START_DATE, END_DATE),
                "DEBIT",
                random.randint(low, high),
                desc
            ])
            txn_id += 1

        # Sort by date (important for statements)
        account_txns.sort(key=lambda x: x[2])

        transactions.extend(account_txns)

    return transactions


def write_csv(data):
    with open(OUTPUT_FILE, "w", newline="") as f:
        writer = csv.writer(f)
        writer.writerow([
            "transaction_id",
            "account_id",
            "date",
            "type",
            "amount",
            "description"
        ])
        writer.writerows(data)


if __name__ == "__main__":
    data = generate_transactions()
    write_csv(data)
    print(f"Generated {len(data)} transactions")
    print(f" Saved to {OUTPUT_FILE}")
