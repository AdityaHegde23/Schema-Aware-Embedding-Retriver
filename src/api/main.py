from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
import logging
import sys
from pathlib import Path
import uvicorn

# Add src to path for imports
sys.path.append(str(Path(__file__).parent.parent.parent))

from src.api.retrieval_router import router as retrieval_router, initialize_service

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

# Create FastAPI app
app = FastAPI(
    title="Schema-Aware Embedding Retriever",
    description="A sophisticated embedding system for intelligent database schema retrieval",
    version="1.0.0",
    docs_url="/docs",
    redoc_url="/redoc"
)

# Add CORS middleware
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],  # In production, specify actual origins
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Include routers
app.include_router(retrieval_router)

@app.on_event("startup")
async def startup_event():
    """Initialize the retrieval service on startup"""
    try:
        logger.info("Starting Schema-Aware Embedding Retriever API...")
        
        # Paths to data and schema
        base_path = Path(__file__).parent.parent.parent
        schema_path = base_path / "data" / "raw" / "schema_definition.json"
        data_path = base_path / "data" / "raw"
        
        # Optional paths for saved models/indices
        model_path = base_path / "data" / "processed" / "model"
        index_path = base_path / "data" / "processed" / "index"
        
        # Initialize service
        initialize_service(
            schema_path=str(schema_path),
            data_path=str(data_path),
            model_path=str(model_path) if model_path.exists() else None,
            index_path=str(index_path) if index_path.exists() else None,
            force_rebuild=False
        )
        
        logger.info("API startup completed successfully")
        
    except Exception as e:
        logger.error(f"Failed to initialize service: {str(e)}")
        raise e

@app.on_event("shutdown")
async def shutdown_event():
    """Cleanup on shutdown"""
    logger.info("Shutting down Schema-Aware Embedding Retriever API...")

@app.get("/")
async def root():
    """Root endpoint with API information"""
    return {
        "message": "Schema-Aware Embedding Retriever API",
        "version": "1.0.0",
        "description": "Intelligent database schema retrieval using hybrid embeddings",
        "docs_url": "/docs",
        "endpoints": {
            "retrieve": "/api/v1/retrieve",
            "health": "/api/v1/health",
            "statistics": "/api/v1/statistics"
        }
    }

@app.exception_handler(Exception)
async def global_exception_handler(request, exc):
    """Global exception handler"""
    logger.error(f"Unhandled exception: {str(exc)}")
    return JSONResponse(
        status_code=500,
        content={"detail": "Internal server error occurred"}
    )

if __name__ == "__main__":
    # Run the server
    uvicorn.run(
        "main:app",
        host="0.0.0.0",
        port=8000,
        reload=True,
        log_level="info"
    )






