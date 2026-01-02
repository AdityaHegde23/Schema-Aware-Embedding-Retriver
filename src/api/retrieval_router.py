from fastapi import APIRouter, HTTPException, Depends, Query
from typing import List, Optional, Dict, Any
import logging

from src.models.schema_models import RetrievalQuery, RetrievalResponse, RetrievalResult
from src.services.retrieval_service import SchemaAwareRetrievalService

logger = logging.getLogger(__name__)

# Global service instance (will be initialized on startup)
retrieval_service: Optional[SchemaAwareRetrievalService] = None

router = APIRouter(prefix="/api/v1", tags=["retrieval"])

def get_retrieval_service() -> SchemaAwareRetrievalService:
    """Dependency to get retrieval service instance"""
    if retrieval_service is None:
        raise HTTPException(status_code=503, detail="Retrieval service not initialized")
    return retrieval_service

@router.post("/retrieve", response_model=RetrievalResponse)
async def retrieve_schema_elements(
    query: RetrievalQuery,
    service: SchemaAwareRetrievalService = Depends(get_retrieval_service)
) -> RetrievalResponse:
    """
    Retrieve relevant schema elements for a natural language query
    
    Args:
        query: Retrieval query with question and parameters
        
    Returns:
        Retrieval response with ranked results
    """
    try:
        logger.info(f"Processing retrieval query: {query.question}")
        response = service.retrieve(query)
        logger.info(f"Retrieved {response.total_results} results in {response.processing_time_ms:.2f}ms")
        return response
    
    except Exception as e:
        logger.error(f"Error processing retrieval query: {str(e)}")
        raise HTTPException(status_code=500, detail=f"Internal server error: {str(e)}")

@router.get("/retrieve", response_model=RetrievalResponse)
async def retrieve_schema_elements_get(
    question: str = Query(..., description="Natural language question"),
    top_k: int = Query(10, ge=1, le=100, description="Number of results to return"),
    element_types: Optional[List[str]] = Query(None, description="Filter by element types"),
    service: SchemaAwareRetrievalService = Depends(get_retrieval_service)
) -> RetrievalResponse:
    """
    Retrieve relevant schema elements using GET request
    
    Args:
        question: Natural language question
        top_k: Number of results to return
        element_types: Filter by element types (table, column, metric)
        
    Returns:
        Retrieval response with ranked results
    """
    query = RetrievalQuery(
        question=question,
        top_k=top_k,
        element_types=element_types or ["table", "column", "metric"]
    )
    
    return await retrieve_schema_elements(query, service)

@router.get("/element/{element_id}", response_model=Dict[str, Any])
async def get_element_details(
    element_id: str,
    service: SchemaAwareRetrievalService = Depends(get_retrieval_service)
) -> Dict[str, Any]:
    """
    Get detailed information about a specific schema element
    
    Args:
        element_id: Element identifier (e.g., "customers", "orders.customer_id")
        
    Returns:
        Element details including metadata and relationships
    """
    try:
        details = service.get_element_details(element_id)
        if details is None:
            raise HTTPException(status_code=404, detail=f"Element '{element_id}' not found")
        
        return details
    
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error getting element details for {element_id}: {str(e)}")
        raise HTTPException(status_code=500, detail=f"Internal server error: {str(e)}")

@router.get("/explain/{element_id}")
async def explain_retrieval(
    element_id: str,
    question: str = Query(..., description="Original query question"),
    service: SchemaAwareRetrievalService = Depends(get_retrieval_service)
) -> Dict[str, Any]:
    """
    Explain why an element was retrieved for a specific query
    
    Args:
        element_id: Element identifier
        question: Original query question
        
    Returns:
        Explanation of retrieval reasoning
    """
    try:
        explanation = service.explain_retrieval(question, element_id)
        if not explanation:
            raise HTTPException(status_code=404, detail=f"Cannot explain retrieval for element '{element_id}'")
        
        return explanation
    
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error explaining retrieval for {element_id}: {str(e)}")
        raise HTTPException(status_code=500, detail=f"Internal server error: {str(e)}")

@router.get("/statistics")
async def get_service_statistics(
    service: SchemaAwareRetrievalService = Depends(get_retrieval_service)
) -> Dict[str, Any]:
    """
    Get service performance and usage statistics
    
    Returns:
        Service statistics including query performance and schema info
    """
    try:
        return service.get_service_statistics()
    
    except Exception as e:
        logger.error(f"Error getting service statistics: {str(e)}")
        raise HTTPException(status_code=500, detail=f"Internal server error: {str(e)}")

@router.get("/health")
async def health_check() -> Dict[str, str]:
    """
    Health check endpoint
    
    Returns:
        Service health status
    """
    try:
        if retrieval_service is None:
            return {"status": "unhealthy", "message": "Service not initialized"}
        
        # Basic health check - try to get statistics
        stats = retrieval_service.get_service_statistics()
        
        return {
            "status": "healthy",
            "message": "Service is running",
            "total_elements": str(stats.get('index_stats', {}).get('total_vectors', 0))
        }
    
    except Exception as e:
        logger.error(f"Health check failed: {str(e)}")
        return {"status": "unhealthy", "message": str(e)}

@router.get("/schema/tables")
async def list_tables(
    service: SchemaAwareRetrievalService = Depends(get_retrieval_service)
) -> Dict[str, Any]:
    """
    List all tables in the schema
    
    Returns:
        List of tables with basic information
    """
    try:
        if not service.schema_metadata:
            raise HTTPException(status_code=503, detail="Schema not loaded")
        
        tables = []
        for table_name, table_meta in service.schema_metadata.tables.items():
            tables.append({
                "name": table_name,
                "description": table_meta.description,
                "column_count": len(table_meta.columns),
                "row_count": table_meta.row_count
            })
        
        return {"tables": tables, "total_count": len(tables)}
    
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error listing tables: {str(e)}")
        raise HTTPException(status_code=500, detail=f"Internal server error: {str(e)}")

@router.get("/schema/metrics")
async def list_metrics(
    service: SchemaAwareRetrievalService = Depends(get_retrieval_service)
) -> Dict[str, Any]:
    """
    List all business metrics in the schema
    
    Returns:
        List of metrics with basic information
    """
    try:
        if not service.schema_metadata:
            raise HTTPException(status_code=503, detail="Schema not loaded")
        
        metrics = []
        for metric in service.schema_metadata.metrics:
            metrics.append({
                "name": metric.name,
                "description": metric.description,
                "type": metric.type.value,
                "tables": metric.tables
            })
        
        return {"metrics": metrics, "total_count": len(metrics)}
    
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error listing metrics: {str(e)}")
        raise HTTPException(status_code=500, detail=f"Internal server error: {str(e)}")

@router.get("/schema/relationships")
async def list_relationships(
    service: SchemaAwareRetrievalService = Depends(get_retrieval_service)
) -> Dict[str, Any]:
    """
    List all relationships in the schema
    
    Returns:
        List of table relationships
    """
    try:
        if not service.schema_metadata:
            raise HTTPException(status_code=503, detail="Schema not loaded")
        
        relationships = []
        for rel in service.schema_metadata.relationships:
            relationships.append({
                "from_table": rel.from_table,
                "from_column": rel.from_column,
                "to_table": rel.to_table,
                "to_column": rel.to_column,
                "relationship_type": rel.relationship_type.value,
                "description": rel.description
            })
        
        return {"relationships": relationships, "total_count": len(relationships)}
    
    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Error listing relationships: {str(e)}")
        raise HTTPException(status_code=500, detail=f"Internal server error: {str(e)}")

# Function to initialize the service (called from main app)
def initialize_service(schema_path: str, data_path: str, 
                      model_path: Optional[str] = None, 
                      index_path: Optional[str] = None,
                      force_rebuild: bool = False):
    """
    Initialize the global retrieval service
    
    Args:
        schema_path: Path to schema definition
        data_path: Path to sample data
        model_path: Path to saved model (optional)
        index_path: Path to saved index (optional)
        force_rebuild: Force rebuilding embeddings and index
    """
    global retrieval_service
    
    logger.info("Initializing retrieval service...")
    retrieval_service = SchemaAwareRetrievalService(
        schema_path=schema_path,
        data_path=data_path,
        model_path=model_path,
        index_path=index_path
    )
    
    retrieval_service.initialize(force_rebuild=force_rebuild)
    logger.info("Retrieval service initialized successfully")

def get_service_instance() -> Optional[SchemaAwareRetrievalService]:
    """Get the global service instance"""
    return retrieval_service






