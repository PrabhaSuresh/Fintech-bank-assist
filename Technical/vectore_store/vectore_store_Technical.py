from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_openai import OpenAIEmbeddings
from dotenv import load_dotenv
load_dotenv()
bank_docs = [
    #  Login & Authentication Issues
    "If you are unable to log in to the ABC Bank mobile app, ensure your username and password are correct and that CAPS LOCK is off.",
    "After three consecutive failed login attempts, the account will be temporarily locked for security reasons.",
    "Customers can reset their login password using the 'Forgot Password' option on the app login screen.",
    "Login issues may occur if the app version is outdated; customers should update to the latest version from the app store.",

    # OTP Issues
    "If OTP is not received, customers should check network connectivity and ensure the registered mobile number is active.",
    "OTP delivery may be delayed due to telecom network issues; please wait for 60 seconds before retrying.",
    "Customers should not request multiple OTPs within a short period as it may temporarily block OTP delivery.",
    "OTP is valid only for a limited time and expires automatically for security reasons.",
    "ABC Bank never asks customers to share OTP with anyone, including bank staff.",

    #  App Performance Issues
    "If the mobile banking app crashes frequently, customers should clear the app cache or reinstall the application.",
    "Slow app performance may be caused by low device storage or poor internet connectivity.",
    "The ABC Bank app may not function properly on rooted or jailbroken devices.",
    "Customers should allow required app permissions for proper functioning of mobile banking services.",

    #  Connectivity & Server Issues
    "Temporary service unavailability may occur during scheduled maintenance windows.",
    "Customers experiencing connection errors should switch between mobile data and Wi-Fi to resolve the issue.",
    "Server-related issues are usually resolved automatically without customer intervention.",

    # Transaction & Sync Issues
    "If a transaction status shows 'pending', it usually resolves within 24 hours automatically.",
    "In case of failed transactions where the amount is debited, the amount will be reversed within 3–5 working days.",
    "Transaction history may take some time to refresh due to synchronization delays.",

    #  Security & Device Verification
    "Logging in from a new device may require additional verification for security purposes.",
    "Customers should immediately log out and change their password if suspicious activity is detected.",
    "For security reasons, the app automatically logs out after a period of inactivity.",

    #  General Technical Guidance
    "Customers should ensure their device operating system meets the minimum app requirements.",
    "Push notifications must be enabled to receive important alerts and transaction updates.",
    "If issues persist, customers should contact technical support via the official help section in the app."
]

doucments = [Document(page_content=text) for text in bank_docs]

embeddings = OpenAIEmbeddings()

vector = Chroma.from_documents(collection_name="Technical_agent_knowledge",
                               documents=doucments,
                               embedding=embeddings,
                               persist_directory=r".\bcs_agent\Technical\vectore_store")

