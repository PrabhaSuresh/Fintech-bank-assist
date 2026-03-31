from fastapi import FastAPI, Request, Form
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.templating import Jinja2Templates
from general_agent import general_assist
import json

app = FastAPI()
templates = Jinja2Templates(directory="templates")


# ==============================
# Web UI
# ==============================
@app.get("/", response_class=HTMLResponse)
async def home(request: Request):
    return templates.TemplateResponse("chat.html", {"request": request})


@app.post("/chat", response_class=HTMLResponse)
async def chat(request: Request, acc_id: str = Form(...), query: str = Form(...)):
    try:
        response = general_assist(query=query, acc_id=acc_id)

        return templates.TemplateResponse(
            "chat.html",
            {
                "request": request,
                "acc_id": acc_id,
                "query": query,
                "response": response
            }
        )

    except Exception as e:
        return templates.TemplateResponse(
            "chat.html",
            {
                "request": request,
                "response": f"Error: {str(e)}"
            }
        )


# ==============================
# JSON API Endpoint (Postman)
# ==============================
@app.post("/api/chat")
async def api_chat(payload: dict):
    try:
        acc_id = payload.get("acc_id")
        query = payload.get("query")

        response = general_assist(query=query, acc_id=acc_id)

        return JSONResponse(content={
            "status": "success",
            "acc_id": acc_id,
            "query": query,
            "response": response
        })

    except Exception as e:
        return JSONResponse(content={
            "status": "error",
            "message": str(e)
        })
