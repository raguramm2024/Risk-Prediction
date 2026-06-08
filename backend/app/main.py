from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from api.routes import router
import uvicorn

# Create FastAPI app with better configuration
app = FastAPI(
    title="Accident Risk Analysis API",
    description="API for analyzing traffic accident risks using machine learning",
    version="1.0.0",
    docs_url="/docs",  # Enable Swagger UI
    redoc_url="/redoc",  # Enable ReDoc
    openapi_url="/openapi.json"
)

# Configure CORS with more specific settings
app.add_middleware(
    CORSMiddleware,
    allow_origins=[
        "http://localhost:3000",
        "http://localhost:5173",  # Vite default
        "http://localhost:8080",
        "*"  # For development only, remove in production
    ],
    allow_credentials=True,
    allow_methods=["GET", "POST", "PUT", "DELETE", "OPTIONS", "PATCH"],
    allow_headers=["*"],
    expose_headers=["*"],
    max_age=3600,
)

# Include router
app.include_router(router, prefix="/api")

@app.get("/")
async def root():
    return {
        "message": "🚗 Accident Risk Analysis API",
        "status": "running",
        "version": "1.0.0",
        "endpoints": {
            "health_check": "/api/health",
            "analyze_risk": "/api/analyze-risk",
            "test": "/api/test",
            "documentation": "/docs"
        }
    }

@app.get("/health")
async def health():
    """Simple health check at root level"""
    return {"status": "healthy", "service": "risk-analysis-api"}

if __name__ == "__main__":
    print("🚀 Starting Accident Risk Analysis API...")
    print("📚 API Documentation: http://localhost:5000/docs")
    print("🌐 Health Check: http://localhost:5000/health")
    print("🔗 API Base URL: http://localhost:5000/api")
    
    uvicorn.run(
        "main:app",
        host="0.0.0.0",  # Bind to all interfaces
        port=5000,
        reload=True,  # Auto-reload on code changes
        log_level="info",
        access_log=True,
        timeout_keep_alive=60
    )