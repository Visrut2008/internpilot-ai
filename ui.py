"""InternPilot AI main UI"""

from pathlib import Path
from fastapi.responses import FileResponse
from jobs import app

@app.get("/app")
def ui_page():
    return FileResponse(Path(__file__).with_name("app.html"))

import full  # Register career routes
