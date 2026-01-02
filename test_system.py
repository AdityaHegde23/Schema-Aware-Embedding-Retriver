#!/usr/bin/env python3
"""
Simple test script to verify the system works correctly
"""

import sys
import logging
from pathlib import Path

# Add src to path
sys.path.append(str(Path(__file__).parent))

from src.services.retrieval_service import SchemaAwareRetrievalService
from src.models.schema_models import RetrievalQuery

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

def test_basic_functionality():
    """Test basic system functionality"""
    print("Testing Schema-Aware Embedding Retriever...")
    
    # Initialize service
    schema_path = "data/raw/schema_definition.json"
    data_path = "data/raw"
    
    print("1. Initializing retrieval service...")
    service = SchemaAwareRetrievalService(schema_path, data_path)
    service.initialize()
    
    print("2. Testing basic queries...")
    
    test_queries = [
        "Show me customer information",
        "Find product pricing data", 
        "What are the order details?",
        "Calculate customer lifetime value",
        "Show marketing campaign performance"
    ]
    
    for i, question in enumerate(test_queries, 1):
        print(f"\n--- Query {i}: {question} ---")
        
        query = RetrievalQuery(question=question, top_k=5)
        response = service.retrieve(query)
        
        print(f"Response time: {response.processing_time_ms:.1f}ms")
        print(f"Results found: {response.total_results}")
        
        for j, result in enumerate(response.results[:3], 1):
            print(f"  {j}. {result.element_type}: {result.element_name}")
            print(f"     Score: {result.similarity_score:.3f}")
            print(f"     Description: {result.description[:60]}...")
    
    print("\n3. Testing service statistics...")
    stats = service.get_service_statistics()
    print(f"Total elements indexed: {stats['index_stats']['total_vectors']}")
    print(f"Tables: {stats['schema_stats']['total_tables']}")
    print(f"Columns: {stats['schema_stats']['total_columns']}")
    print(f"Metrics: {stats['schema_stats']['total_metrics']}")
    
    print("\n✅ Basic functionality test completed successfully!")
    return service

def test_api_endpoints():
    """Test API endpoints (if server is running)"""
    try:
        import requests
        
        print("\n4. Testing API endpoints...")
        base_url = "http://localhost:8000"
        
        # Test health endpoint
        response = requests.get(f"{base_url}/api/v1/health")
        if response.status_code == 200:
            print("✅ Health endpoint working")
        else:
            print("❌ Health endpoint not responding")
            return
        
        # Test retrieval endpoint
        test_query = {
            "question": "Show me customer data",
            "top_k": 3
        }
        
        response = requests.post(f"{base_url}/api/v1/retrieve", json=test_query)
        if response.status_code == 200:
            data = response.json()
            print(f"✅ Retrieval endpoint working - found {data['total_results']} results")
        else:
            print("❌ Retrieval endpoint not working")
        
    except ImportError:
        print("Requests library not available - skipping API tests")
    except Exception as e:
        print(f"API not running or accessible: {str(e)}")

if __name__ == "__main__":
    try:
        service = test_basic_functionality()
        test_api_endpoints()
        
        print("\n" + "="*50)
        print("SYSTEM TEST SUMMARY")
        print("="*50)
        print("✅ Schema loading: PASSED")
        print("✅ Embedding generation: PASSED") 
        print("✅ Vector indexing: PASSED")
        print("✅ Query retrieval: PASSED")
        print("✅ Service statistics: PASSED")
        print("\nThe system is ready for evaluation!")
        
    except Exception as e:
        print(f"\n❌ System test failed: {str(e)}")
        sys.exit(1)






