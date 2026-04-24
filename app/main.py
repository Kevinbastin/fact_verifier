"""
Fact-Verifier FastAPI Application
"""

import logging
from pathlib import Path

from fastapi import FastAPI, HTTPException, Request
from fastapi.staticfiles import StaticFiles
from fastapi.templating import Jinja2Templates
from fastapi.responses import HTMLResponse, JSONResponse
from fastapi.middleware.cors import CORSMiddleware

from .models.claim import ClaimRequest, SourceType
from .models.report import VerificationReport
from .pipeline.orchestrator import get_orchestrator
from .config import settings

# Configure logging
logging.basicConfig(
    level=getattr(logging, settings.log_level),
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)

logger = logging.getLogger(__name__)

# Create FastAPI app
app = FastAPI(
    title="Fact-Verifier",
    description="Multi-agent AI system for claim verification",
    version="1.0.0",
)

# Add CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Get paths
BASE_DIR = Path(__file__).resolve().parent.parent
STATIC_DIR = BASE_DIR / "static"
TEMPLATES_DIR = BASE_DIR / "templates"

# Mount static files if directory exists
if STATIC_DIR.exists():
    app.mount("/static", StaticFiles(directory=str(STATIC_DIR)), name="static")

# Setup templates
templates = Jinja2Templates(directory=str(TEMPLATES_DIR)) if TEMPLATES_DIR.exists() else None


@app.get("/", response_class=HTMLResponse)
async def home(request: Request):
    """Serve the web UI."""
    if templates:
        return templates.TemplateResponse(request, "index.html")
    return HTMLResponse(content="""
        <html>
            <head><title>Fact-Verifier</title></head>
            <body>
                <h1>Fact-Verifier API</h1>
                <p>Use POST /api/verify to verify claims.</p>
                <p><a href="/docs">API Documentation</a></p>
            </body>
        </html>
    """)


@app.get("/api/health")
async def health_check():
    """Health check endpoint."""
    return {
        "status": "healthy",
        "version": "1.0.0",
        "message": "All sources are FREE - no API keys needed!",
        "sources_available": {
            "wikipedia": True,
            "wikidata": True,
            "duckduckgo": True,
            "knowledge_base": True,
        }
    }


@app.get("/api/sources")
async def list_sources():
    """List available evidence sources - ALL FREE!"""
    return {
        "sources": [
            {
                "name": source.value,
                "display_name": source.value.replace("_", " ").title(),
                "available": True,  # All sources are free and available
                "credibility_weight": settings.source_weights.get(source.value, 0.5),
            }
            for source in SourceType
        ]
    }


@app.post("/api/verify", response_model=VerificationReport)
async def verify_claim(request: ClaimRequest):
    """
    Verify a claim and return a detailed report.
    
    This endpoint triggers the multi-agent verification pipeline.
    """
    logger.info(f"Received verification request: {request.claim[:100]}...")
    
    try:
        orchestrator = get_orchestrator()
        report = await orchestrator.verify_claim(request)
        return report
    except Exception as e:
        logger.error(f"Verification failed: {e}")
        raise HTTPException(
            status_code=500,
            detail=f"Verification failed: {str(e)}"
        )


@app.exception_handler(Exception)
async def global_exception_handler(request: Request, exc: Exception):
    """Handle uncaught exceptions."""
    logger.error(f"Unhandled exception: {exc}")
    return JSONResponse(
        status_code=500,
        content={"detail": "An internal error occurred. Please try again."}
    )


if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
