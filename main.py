from typing import Dict,TypedDict
from langgraph.graph import StateGraph,END
from langchain_core.prompts import ChatPromptTemplate
from langchain_openai import ChatOpenAI
import os
from dotenv import load_dotenv
load_dotenv()

from bcs_agent.Informational.informational_agent import informational_assist
from bcs_agent.General.general_agent import general_assist
from bcs_agent.Technical.technical_agent import technical_assist

class State(TypedDict):
    query:str
    category:str
    sentiment:str
    response:str

def categorize(state: State) -> State:
    """Analyze the input query and categorize it as technical, informational or general."""
    prompt = ChatPromptTemplate.from_template(
    "You are a bank support intent classifier.\n"
    "Task: Classify the query into exactly ONE label: General, Informational, Technical.\n"
    "Rules: Return ONLY the label. No explanation, punctuation, or extra text. Choose closest if unsure.\n"
    "General: bank/branch details, timings, loan info, interest rates, no authentication required.\n"
    "Informational (Auth required): account balance, statements, transaction history, user-specific data.\n"
    "Technical: app issues, login problems, OTP failure, website/system errors.\n"
    "Query: {query}")
    model = ChatOpenAI(model="gpt-4o-mini", temperature=0)
    chain = prompt | model
    category = chain.invoke({"query": state["query"]}).content.strip().lower()
    return {"category": category}


def analyse_sentiment(state: State) -> State:
    """Return the sentiment analysis of the user query."""
    prompt = ChatPromptTemplate.from_template(
        "You are a bank support sentiment classifier.\n"
        "Task: Classify the customer query into ONE label only: Positive, Neutral, Negative.\n"
        "Rules: Return ONLY the label. No explanation or extra text. Choose closest if unsure.\n"
        "Positive: polite, satisfied, thankful.\n"
        "Neutral: factual or informational, no emotion.\n"
        "Negative: complaint, frustration, anger, urgency.\n"
        "Query: {query}"
    )
    model = ChatOpenAI(model="gpt-4o-mini", temperature=0)
    chain = prompt | model
    sentiment = chain.invoke({"query": state["query"]}).content.strip().lower()
    return {"sentiment": sentiment}


def handle_technical(state: State) -> State:
    """Provide a technical support response."""
    
    result = technical_assist(query=state["query"])
    return {"response": result}


def handle_informational(state: State) -> State:
    """Provide a informational support response."""
    result=informational_assist(query=state["query"])
    return {"response": result}


def handle_general(state: State) -> State:
    """Provide a general support response."""
    result = general_assist(query=state["query"])
    return {"response": result}


def escalate(state: State) -> State:
    """Escalate the query to a human agent due to negative sentiment."""
    return {
        "response": "This query has been escalated to a human agent due to its negative sentiment."
    }


def route_query(state: State) -> str:
    if state["sentiment"] == "negative" and state["category"] in ["technical", "informational"]:
        return "escalate"
    elif state["category"] == "technical":
        return "handle_technical"
    elif state["category"] == "informational":
        return "handle_informational"
    elif state["category"] == "general":
        return "handle_general"


"""--------- From here we define our agent workflow ----------"""
#create our workflow
workflow = StateGraph(state_schema=State)

#initialize and create all the node
workflow.add_node("categorize",categorize)
workflow.add_node("analyse_sentiment",analyse_sentiment)
workflow.add_node("handle_technical",handle_technical)
workflow.add_node("handle_informational",handle_informational)
workflow.add_node("handle_general",handle_general)
workflow.add_node("escalate",escalate)

#define our agent workflow structure
workflow.add_edge("categorize","analyse_sentiment")
workflow.add_conditional_edges("analyse_sentiment",
                               route_query,
                               {
                                   "handle_technical":"handle_technical",
                                   "handle_informational":"handle_informational",
                                   "handle_general":"handle_general",
                                   "escalate":"escalate"
                               }
                               )
workflow.add_edge("handle_technical",END)
workflow.add_edge("handle_informational",END)
workflow.add_edge("handle_general",END)
workflow.add_edge("escalate",END)

#set entrypoint
workflow.set_entry_point("categorize")

app = workflow.compile()

def run_customer_support(query:str) -> Dict[str,str]:
    result = app.invoke({"query": query})
    return  {
        "category":result["category"],
        "sentiment":result["sentiment"],
        "response":result["response"] 
        }   

"""print("Enter you query: ")
query = input()
result = run_customer_support(query)
print(f"Query: {query}")
print(f"Category: {result['category']}")
print(f"Sentiment: {result['sentiment']}")
print(f"Response: {result['response']}")
print("\n")"""

def run():
    print("Welcome, ABC bank assist what can i do for you..\n")
    while True:
        query = input("YOU: ").strip()
        
        if query.lower() == "exit":
            print("Thankyou for choosing our bank , Have a great day..")
            break
        else:
            answer = run_customer_support(query=query)
            print(f"Agent: \t {answer}")

if __name__ == "__main__":
    run()

