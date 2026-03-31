from fastapi import FastAPI, Form, Request
from fastapi.responses import HTMLResponse
from fastapi.templating import Jinja2Templates
from informational_agent import informational_assist
import json

app = FastAPI()
templates = Jinja2Templates(directory="templates")


@app.get("/", response_class=HTMLResponse)
async def home(request: Request):
    return templates.TemplateResponse("index.html", {"request": request})


@app.post("/process", response_class=HTMLResponse)
async def process(request: Request, acc_id: str = Form(...), query: str = Form(...)):
    try:
        result = informational_assist(query=query, acc_id=acc_id)

        # If response is dict → pretty format
        if isinstance(result, dict):
            formatted_result = json.dumps(result, indent=4)
        else:
            formatted_result = result

        return templates.TemplateResponse(
            "index.html",
            {
                "request": request,
                "response": formatted_result,
                "acc_id": acc_id,
                "query": query
            },
        )

    except Exception as e:
        return templates.TemplateResponse(
            "index.html",
            {
                "request": request,
                "response": f"Error: {str(e)}"
            },
        )
