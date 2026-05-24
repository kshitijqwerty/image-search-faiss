"""
Server entry point.

Run dev server:
    python main.py

Or directly via uvicorn (same thing):
    uvicorn api.app:app --host 0.0.0.0 --port 8000 --reload
"""

import uvicorn

if __name__ == "__main__":
    uvicorn.run(
        "api.app:app",
        host="0.0.0.0",
        port=8000,
        reload=True,    # auto-restart on code change — dev only
        log_level="info",
    )