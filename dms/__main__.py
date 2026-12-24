"""Start the app:  .venv/bin/python -m dms   then open http://localhost:8020"""
import os

import uvicorn

if __name__ == "__main__":
    # only this computer can open it
    uvicorn.run("dms.web.app:app", host="127.0.0.1", port=int(os.environ.get("DMS_PORT", 8020)), log_level="warning")
