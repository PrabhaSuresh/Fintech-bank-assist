from typing import Dict,TypedDict
from langchain_core.documents import Document
from dotenv import load_dotenv
from langchain_chroma import Chroma
from langchain_openai import OpenAIEmbeddings,ChatOpenAI
from langgraph.graph import StateGraph,END
load_dotenv()


class State(TypedDict):
    query:str
    context:list[Document]
    response:str
    need_retrieval: bool

embedding=OpenAIEmbeddings()


vector= Chroma(collection_name="Technical_agent_knowledge",
                embedding_function=embedding,
                persist_directory=r".\bcs_agent\Technical\vectore_store")

retriveal = vector.as_retriever(search_kwargs={"k":3})

def retrive(state:State)->State:
    question=state["query"]
    context = retriveal.invoke(question)

    return{**state,"context":context}

def decide(state:State)->State:
    query = state["query"].lower()
    technical_retrieval_keywords = [
    "login issue",
    "login problem",
    "unable to login",
    "cannot login",
    "sign in issue",
    "authentication failed",
    "account locked",
    "password reset",
    "forgot password",

    # OTP Issues
    "otp",
    "otp not received",
    "otp failed",
    "otp error",
    "otp expired",
    "invalid otp",

    # App Issues
    "app issue",
    "app not working",
    "app crash",
    "app crashing",
    "mobile app problem",
    "app slow",
    "app update",
    "app error",

    # Transaction Technical Issues
    "transaction failed",
    "pending transaction",
    "transaction error",
    "amount debited",
    "payment failed",
    "reversal pending",

    # Network / Device Issues
    "network issue",
    "internet issue",
    "connection error",
    "server down",
    "technical issue",
    "device not supported",
    "new device login",

    # Security / Access
    "session expired",
    "logged out automatically",
    "security alert",
    "suspicious activity"]

    needs_retrieval=any( keyword in query for keyword in technical_retrieval_keywords)
    
    return{**state,"need_retrieval":needs_retrieval}

def generate(state:State)->State:
    
    question = state["query"]
    content = state.get("context",[])
    context="\n".join(doc.page_content for doc in content)

    if context:
        prompt = f"""You are a professional Bank Technical Support Agent for ABC Bank.

                    Scope: Answer ONLY technical banking issues: mobile/web app problems, login/authentication, OTP failures or delays, transaction issues (failed/pending/reversed), device, network, or security access issues.

                    Rules:
                     - Use ONLY the provided Context.
                     - Do NOT assume, invent, or add information.
                    - Do NOT answer general banking (branches, loans, interest rates), personal, non-banking, or general knowledge questions.
                    - If the query is outside technical banking support, politely refuse and guide the user to the correct support channel.
                    - Never request or suggest sharing OTP, PIN, passwords, or confidential data.

                    Style:
                    - Clear, concise, professional, reassuring.
                    - Provide simple troubleshooting steps when applicable.
                    - Avoid unnecessary explanations.

                    Context:
                    {context}

                    Question:
                    {question}

                    Answer:
                    """


    else:
        prompt = f"""You are a professional Bank Technical Support Agent for ABC Bank.

                    Scope: Answer ONLY technical banking issues: mobile/web app problems, login/authentication, OTP failures or delays, transaction issues (failed/pending/reversed), device, network, or security access issues.

                    Rules:
                     - Use ONLY the provided Context.
                     - Do NOT assume, invent, or add information.
                    - Do NOT answer general banking (branches, loans, interest rates), personal, non-banking, or general knowledge questions.
                    - If the query is outside technical banking support, politely refuse and guide the user to the correct support channel.
                    - Never request or suggest sharing OTP, PIN, passwords, or confidential data.

                    Style:
                    - Clear, concise, professional, reassuring.
                    - Provide simple troubleshooting steps when applicable.
                    - Avoid unnecessary explanations.
                    
                    Question:
                    {question}

                    Answer:
                    """
    
    model = ChatOpenAI(model="gpt-4o-mini",temperature=0.3)
    result = model.invoke(prompt)
        
    return{**state,"response":result.content}

def route_decide(state:State)->str:
    
    if state["need_retrieval"]:
        return "retrieve"
    else:
        return "generate"


workflow=StateGraph(state_schema=State)

workflow.add_node("decide",decide)
workflow.add_node("retrieve",retrive)
workflow.add_node("generate",generate)

workflow.set_entry_point("decide")
workflow.add_conditional_edges("decide",
                               route_decide,{
                                   "retrieve":"retrieve",
                                   "generate":"generate"
                               })
workflow.add_edge("retrieve","generate")
workflow.add_edge("generate",END)

app = workflow.compile()

def technical_assist(query:str)->str:
    result= app.invoke({"query":query,
                        "context":[],
                        "need_retrieval":False,
                        "response":""})

    return{result["response"]}

#the below is for testing purpose[loop chat Interface]
"""def run():
    print("Welcome, ABC bank assist what can i do for you..\n")
    while True:
        query = input("YOU: ").strip()
        
        if query.lower() == "exit":
            print("Thankyou for choosing our bank , Have a great day..")
            break
        else:
            answer = general_assist(query)
            print(f"Agent: \t {answer}")

if __name__ == "__main__":
    run()"""