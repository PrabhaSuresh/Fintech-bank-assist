from typing import Dict,TypedDict
from langchain_core.documents import Document
from langchain_community.vectorstores import Chroma
from langchain_openai import OpenAIEmbeddings
from dotenv import load_dotenv
load_dotenv()



bank_docs = [
    # --- Bank & Branch Details ---
    "ABC Bank is a leading private sector bank in India offering retail and corporate banking services.",
    "Our main branch is located at MG Road, Bangalore, Karnataka – 560001.",
    "ABC Bank has over 500 branches and 1,200 ATMs across India.",
    "The bank provides services including savings accounts, current accounts, fixed deposits, and loans.",
    "Customers can access banking services through branches, ATMs, net banking, and mobile banking apps.",

    # --- Branch Timings ---
    "Bank branch operating hours are from 9:00 AM to 4:00 PM, Monday to Friday.",
    "Cash deposit and withdrawal services are available between 9:00 AM and 3:30 PM.",
    "Branches remain closed on Sundays and national holidays.",
    "Limited branch services are available on the first and third Saturdays of every month.",
    "Customer service counters close 30 minutes before branch closing time.",

    # --- Customer Support ---
    "Customers can contact customer support at 1800-123-456 for any banking assistance.",
    "Customer support is available 24/7 for card blocking and emergency services.",
    "For general inquiries, customers can email support@abcbank.com.",
    "Complaints can be registered via net banking or by visiting the nearest branch.",

    # --- Loan Information ---
    "ABC Bank offers Home Loans, Personal Loans, Education Loans, and Vehicle Loans.",
    "Home loan interest rates start from 8.5% per annum depending on eligibility.",
    "Home loans are available for tenures up to 30 years.",
    "Personal loans can be approved within 24 hours subject to eligibility and document verification.",
    "Personal loan interest rates start from 11.5% per annum.",
    "Education loans are available for higher studies in India and abroad.",
    "Education loan repayment starts after course completion or six months after employment.",
    "Vehicle loans are available for both new and used cars with flexible repayment options.",

    # --- Account Related Info ---
    "Savings accounts require a minimum balance of ₹5,000.",
    "Zero-balance savings accounts are available for students and senior citizens.",
    "Fixed deposits offer interest rates up to 7.5% per annum.",
    "Current accounts are designed for businesses with high transaction volumes.",

    # --- Digital Banking ---
    "Customers can use net banking to check balances, download statements, and transfer funds.",
    "The ABC Bank mobile app supports UPI, bill payments, and fund transfers.",
    "Net banking services are available 24/7 except during scheduled maintenance windows.",
    "Customers can reset net banking passwords online using registered mobile numbers.",

    # --- Security & Compliance ---
    "ABC Bank never asks for OTP, PIN, or passwords over phone or email.",
    "Customers should immediately report unauthorized transactions to customer support.",
    "Two-factor authentication is mandatory for all digital banking transactions."
]

documents = [Document(page_content=text) for text in bank_docs]

embedding = OpenAIEmbeddings()
vector = Chroma.from_documents(collection_name="general_agent_knowledge",
                               documents=documents,
                               embedding=embedding,
                               persist_directory=r".\bcs_agent\General\vectore_store\chroma_db")

vector.persist()

