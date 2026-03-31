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
    acc_id: str

embedding=OpenAIEmbeddings()


vector= Chroma(collection_name="general_agent_knowledge",
                embedding_function=embedding,
                persist_directory=r".\bcs_agent\General\vectore_store\chroma_db")
retriveal = vector.as_retriever(search_kwargs={"k":3})

def retrive(state:State)->State:
    question=state["query"]
    context = retriveal.invoke(question)

    return{**state,"context":context}

def decide(state:State)->State:
    query = state["query"].lower()
    retrieval_keywords = [
        "bank details",
        "branch timing",
        "branch timings",
        "loan",
        "loan information",
        "interest rate",
        "home loan",
        "personal loan"
    ]
    needs_retrieval=any( keyword in query for keyword in retrieval_keywords)
    
    return{**state,"need_retrieval":needs_retrieval}

def generate(state:State)->State:
    
    question = state["query"]
    content = state.get("context",[])
    context="\n".join(doc.page_content for doc in content)

    if context:
        prompt = f"""You are a professional bank customer support agent.
        Rules:
        - Answer ONLY questions related to banking services such as:
        branch details, bank timings, loans, interest rates, accounts, or customer support.
        - Use the provided context ONLY if it is relevant.
        - If the question is NOT related to banking, politely refuse and say you can only assist with bank-related queries.
        - Do NOT answer general knowledge, personal, technical, or unrelated questions.
        Context:{context}
        Customer Question:{question}
        Bank Agent Answer: """

    else:
        prompt = f"""You are a professional bank customer support agent.
        Rules:
        - Answer ONLY questions related to banking services such as:
        branch details, bank timings, loans, interest rates, accounts, or customer support.
        - Use the provided context ONLY if it is relevant.
        - If the question is NOT related to banking, politely refuse and say you can only assist with bank-related queries.
        - Do NOT answer general knowledge, personal, technical, or unrelated questions.
        Customer Question:{question}
        Bank Agent Answer: """
    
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

def general_assist(query:str, acc_id:str)->str:
    result= app.invoke({"query":query,
                        "context":[],
                        "need_retrieval":False,
                        "acc_id":acc_id,
                        "response":""})

    return{result["response"]}

### the below is for testing[loop chat interface]

"""def run():
    print("Welcome, ABC bank assist what can i do for you..\n")
    while True:
        query = input("YOU: ").strip()
        
        if query.lower() == "exit":
            print("Thankyou for choosing our bank , Have a great day..")
            break
        else:
            answer = general_assist(query=query)
            print(f"Agent: \t {answer}")

if __name__ == "__main__":
    run()"""