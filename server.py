"""
server.py  —  FastAPI backend for the Multi-Agent Research System
Run with:  uvicorn server:app --reload --port 8000
"""

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import StreamingResponse, FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel
import json
import asyncio
from concurrent.futures import ThreadPoolExecutor

# ── import your existing pipeline pieces ──────────────────────────────────────
from agents import build_search_agent, build_reader_agent, writer_chain, critic_chain

app = FastAPI()

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

executor = ThreadPoolExecutor(max_workers=4)

class TopicRequest(BaseModel):
    topic: str


def send(event: str, data: dict) -> str:
    """Format a Server-Sent Event message."""
    return f"event: {event}\ndata: {json.dumps(data)}\n\n"


def run_pipeline_sync(topic: str):
    """
    Generator that yields SSE strings as each agent step completes.
    Runs synchronously inside a thread so it doesn't block the event loop.
    """
    state = {}

    # ── Step 1 : Search agent ────────────────────────────────────────────────
    yield send("step", {"step": 1, "status": "active", "msg": "Search agent is working..."})

    try:
        search_agent = build_search_agent()
        search_result = search_agent.invoke({
            "messages": [("user", f"Find recent, reliable and detailed information about: {topic}")]
        })
        state["search_results"] = search_result["messages"][-1].content
        yield send("step", {"step": 1, "status": "done", "msg": "Search complete"})
        yield send("result", {"type": "search", "content": state["search_results"]})
    except Exception as e:
        yield send("error", {"step": 1, "msg": str(e)})
        return

    # ── Step 2 : Reader / scraper agent ─────────────────────────────────────
    yield send("step", {"step": 2, "status": "active", "msg": "Reader agent is scraping top resources..."})

    try:
        reader_agent = build_reader_agent()
        reader_result = reader_agent.invoke({
            "messages": [("user",
                f"Based on the following search results about '{topic}', "
                f"pick the most relevant URL and scrape it for deeper content.\n\n"
                f"Search Results:\n{state['search_results'][:800]}"
            )]
        })
        state["scraped_content"] = reader_result["messages"][-1].content
        yield send("step", {"step": 2, "status": "done", "msg": "Scraping complete"})
        yield send("result", {"type": "scrape", "content": state["scraped_content"]})
    except Exception as e:
        yield send("error", {"step": 2, "msg": str(e)})
        return

    # ── Step 3 : Writer chain ────────────────────────────────────────────────
    yield send("step", {"step": 3, "status": "active", "msg": "Writer is drafting the report..."})

    try:
        research_combined = (
            f"SEARCH RESULTS:\n{state['search_results']}\n\n"
            f"DETAILED SCRAPED CONTENT:\n{state['scraped_content']}"
        )
        state["report"] = writer_chain.invoke({"topic": topic, "research": research_combined})
        yield send("step", {"step": 3, "status": "done", "msg": "Report written"})
        yield send("result", {"type": "report", "content": state["report"]})
    except Exception as e:
        yield send("error", {"step": 3, "msg": str(e)})
        return

    # ── Step 4 : Critic chain ────────────────────────────────────────────────
    yield send("step", {"step": 4, "status": "active", "msg": "Critic is reviewing the report..."})

    try:
        state["feedback"] = critic_chain.invoke({"report": state["report"]})
        yield send("step", {"step": 4, "status": "done", "msg": "Review complete"})
        yield send("result", {"type": "critic", "content": state["feedback"]})
    except Exception as e:
        yield send("error", {"step": 4, "msg": str(e)})
        return

    yield send("done", {"msg": "Pipeline complete"})


async def pipeline_stream(topic: str):
    """Async wrapper — runs sync generator in thread, yields SSE to client."""
    loop = asyncio.get_event_loop()
    queue = asyncio.Queue()

    def producer():
        for chunk in run_pipeline_sync(topic):
            asyncio.run_coroutine_threadsafe(queue.put(chunk), loop)
        asyncio.run_coroutine_threadsafe(queue.put(None), loop)   # sentinel

    loop.run_in_executor(executor, producer)

    while True:
        item = await queue.get()
        if item is None:
            break
        yield item


@app.post("/research")
async def research(req: TopicRequest):
    return StreamingResponse(
        pipeline_stream(req.topic),
        media_type="text/event-stream",
        headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"},
    )


@app.get("/")
async def root():
    return FileResponse("ui/index.html")


# Mount static files (the ui/ folder)
import os
if os.path.exists("ui"):
    app.mount("/ui", StaticFiles(directory="ui"), name="ui")