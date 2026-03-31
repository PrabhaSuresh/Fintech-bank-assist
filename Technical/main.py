from fastapi import FastAPI, Request, Form
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.templating import Jinja2Templates
from technical_agent import technical_assist

app = FastAPI()
templates = Jinja2Templates(directory="templates")


# ==================================
# Web UI
# ==================================
@app.get("/", response_class=HTMLResponse)
async def home(request: Request):
    return templates.TemplateResponse("technical_chat.html", {"request": request})


@app.post("/technical-chat", response_class=HTMLResponse)
async def chat(request: Request, query: str = Form(...)):
    try:
        response = technical_assist(query=query)

        return templates.TemplateResponse(
            "technical_chat.html",
            {
                "request": request,
                "query": query,
                "response": response
            }
        )

    except Exception as e:
        return templates.TemplateResponse(
            "technical_chat.html",
            {
                "request": request,
                "response": f"System Error: {str(e)}"
            }
        )


# ==================================
# API Endpoint (JSON)
# ==================================
@app.post("/api/technical-chat")
async def api_chat(payload: dict):
    try:
        query = payload.get("query")

        response = technical_assist(query=query)

        return JSONResponse(content={
            "status": "success",
            "query": query,
            "response": response
        })

    except Exception as e:
        return JSONResponse(content={
            "status": "error",
            "message": str(e)
        })
