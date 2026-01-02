import time
import logging
from typing import List, Dict, Optional, Tuple
from pathlib import Path
import numpy as np

from src.models.schema_models import (
    RetrievalQuery, RetrievalResponse, RetrievalResult, 
    SchemaMetadata, EmbeddingVector
)
from src.core.schema_parser import SchemaParser
from src.core.embedding_generator import HybridEmbeddingGenerator
from src.services.vector_index import FAISSVectorIndex, VectorIndexManager

logger = logging.getLogger(__name__)

class SchemaAwareRetrievalService:
    """Main retrieval service combining all components"""
    
    def __init__(self, 
                 schema_path: str,
                 data_path: str,
                 model_path: Optional[str] = None,
                 index_path: Optional[str] = None):
        """
        Initialize retrieval service
        
        Args:
            schema_path: Path to schema definition file
            data_path: Path to sample data directory
            model_path: Path to saved model (optional)
            index_path: Path to saved index (optional)
        """
        self.schema_path = schema_path
        self.data_path = data_path
        self.model_path = model_path
        self.index_path = index_path
        
        # Initialize components
        self.schema_parser = SchemaParser(schema_path, data_path)
        self.embedding_generator: Optional[HybridEmbeddingGenerator] = None
        self.vector_index: Optional[FAISSVectorIndex] = None
        self.schema_metadata: Optional[SchemaMetadata] = None
        
        # Cache for embeddings
        self.embedding_cache: Dict[str, EmbeddingVector] = {}
        
        # Performance tracking
        self.query_stats = {
            'total_queries': 0,
            'avg_response_time': 0.0,
            'cache_hits': 0
        }
    
    def initialize(self, force_rebuild: bool = False):
        """
        Initialize the retrieval service
        
        Args:
            force_rebuild: Force rebuilding embeddings and index
        """
        logger.info("Initializing Schema-Aware Retrieval Service...")
        
        # Load schema and data
        self.schema_metadata = self.schema_parser.load_schema()
        self.schema_parser.load_sample_data()
        
        # Initialize embedding generator
        if self.model_path and Path(self.model_path).exists() and not force_rebuild:
            logger.info(f"Loading existing model from {self.model_path}")
            self.embedding_generator = HybridEmbeddingGenerator()
            self.embedding_generator.load_model(self.model_path)
        else:
            logger.info("Creating new embedding generator")
            self.embedding_generator = HybridEmbeddingGenerator(
                use_enhanced_encoders=True,
                combination_method="concatenate"
            )
            self.embedding_generator.initialize_schema(self.schema_metadata)
        
        # Initialize vector index
        embedding_dim = self.embedding_generator.get_embedding_dimension()
        
        if self.index_path and Path(self.index_path).exists() and not force_rebuild:
            logger.info(f"Loading existing index from {self.index_path}")
            self.vector_index = FAISSVectorIndex(
                dimension=embedding_dim,
                index_type="IVF",
                nlist=50,  # Smaller for toy dataset
                nprobe=10
            )
            self.vector_index.load_index(self.index_path)
        else:
            logger.info("Building new vector index")
            self._build_vector_index()
        
        logger.info("Initialization complete!")
        logger.info(f"Index statistics: {self.vector_index.get_statistics()}")
    
    def _build_vector_index(self):
        """Build vector index from schema elements"""
        # Get all schema elements
        elements = self.schema_parser.get_all_elements()
        
        # Generate embeddings
        logger.info(f"Generating embeddings for {len(elements)} schema elements")
        embedding_vectors = self.embedding_generator.create_embedding_vectors(elements)
        
        # Create vector index
        embedding_dim = self.embedding_generator.get_embedding_dimension()
        self.vector_index = FAISSVectorIndex(
            dimension=embedding_dim,
            index_type="IVF",
            nlist=min(50, len(elements) // 10),  # Adaptive nlist
            nprobe=10
        )
        
        # Add embeddings to index
        self.vector_index.add_embeddings(embedding_vectors)
        
        # Cache embeddings
        for emb_vec in embedding_vectors:
            self.embedding_cache[emb_vec.element_id] = emb_vec
        
        logger.info(f"Built vector index with {len(embedding_vectors)} embeddings")
    
    def retrieve(self, query: RetrievalQuery) -> RetrievalResponse:
        """
        Retrieve relevant schema elements for a query
        
        Args:
            query: Retrieval query
            
        Returns:
            Retrieval response with ranked results
        """
        start_time = time.time()
        
        try:
            # Encode query
            query_embedding = self.embedding_generator.encode_query(query.question)
            
            # Search vector index
            results = self.vector_index.search(
                query_vector=query_embedding,
                k=query.top_k,
                element_types=query.element_types
            )
            
            # Apply filters if specified
            if query.filters:
                results = self._apply_filters(results, query.filters)
            
            # Post-process results
            results = self._post_process_results(results, query)
            
            # Calculate processing time
            processing_time = (time.time() - start_time) * 1000
            
            # Update statistics
            self._update_query_stats(processing_time)
            
            return RetrievalResponse(
                query=query.question,
                results=results,
                total_results=len(results),
                processing_time_ms=processing_time
            )
        
        except Exception as e:
            logger.error(f"Error during retrieval: {str(e)}")
            return RetrievalResponse(
                query=query.question,
                results=[],
                total_results=0,
                processing_time_ms=(time.time() - start_time) * 1000
            )
    
    def _apply_filters(self, results: List[RetrievalResult], 
                      filters: Dict) -> List[RetrievalResult]:
        """Apply additional filters to results"""
        filtered_results = []
        
        for result in results:
            # Apply element type filter
            if 'element_types' in filters:
                if result.element_type not in filters['element_types']:
                    continue
            
            # Apply similarity threshold
            if 'min_similarity' in filters:
                if result.similarity_score < filters['min_similarity']:
                    continue
            
            # Apply table filter (for columns)
            if 'tables' in filters and result.element_type == 'column':
                table_name = result.element_id.split('.')[0]
                if table_name not in filters['tables']:
                    continue
            
            filtered_results.append(result)
        
        return filtered_results
    
    def _post_process_results(self, results: List[RetrievalResult], 
                            query: RetrievalQuery) -> List[RetrievalResult]:
        """Post-process results for better ranking"""
        # Add additional metadata
        for result in results:
            # Add schema context
            if result.element_type == 'column':
                table_name = result.element_id.split('.')[0]
                if table_name in self.schema_metadata.tables:
                    table_desc = self.schema_metadata.tables[table_name].description
                    result.metadata['table_description'] = table_desc
            
            # Add relationship information
            if result.element_type in ['table', 'column']:
                relationships = self._get_element_relationships(result.element_id)
                result.metadata['relationships'] = relationships
        
        # Re-rank based on query context (simple heuristics)
        results = self._contextual_rerank(results, query.question)
        
        return results
    
    def _get_element_relationships(self, element_id: str) -> List[str]:
        """Get relationships for an element"""
        relationships = []
        
        if '.' in element_id:  # Column
            table_name, column_name = element_id.split('.', 1)
            # Find foreign key relationships
            for rel in self.schema_metadata.relationships:
                if (rel.from_table == table_name and rel.from_column == column_name) or \
                   (rel.to_table == table_name and rel.to_column == column_name):
                    relationships.append(f"{rel.from_table}.{rel.from_column} -> {rel.to_table}.{rel.to_column}")
        else:  # Table
            table_name = element_id
            for rel in self.schema_metadata.relationships:
                if rel.from_table == table_name or rel.to_table == table_name:
                    relationships.append(f"{rel.from_table} -> {rel.to_table}")
        
        return relationships
    
    def _contextual_rerank(self, results: List[RetrievalResult], 
                          query: str) -> List[RetrievalResult]:
        """Apply contextual re-ranking based on query"""
        query_lower = query.lower()
        
        # Boost scores based on query keywords
        boost_keywords = {
            'customer': ['customer', 'user', 'client'],
            'product': ['product', 'item', 'goods'],
            'order': ['order', 'purchase', 'transaction'],
            'sales': ['sales', 'revenue', 'income'],
            'marketing': ['marketing', 'campaign', 'promotion']
        }
        
        for result in results:
            boost_factor = 1.0
            
            # Check for keyword matches
            for category, keywords in boost_keywords.items():
                if any(keyword in query_lower for keyword in keywords):
                    if category in result.element_name.lower() or \
                       category in result.description.lower():
                        boost_factor *= 1.2
            
            # Boost primary keys and foreign keys for relationship queries
            if any(word in query_lower for word in ['related', 'connect', 'join', 'link']):
                if result.element_type == 'column':
                    element_meta = self._get_column_metadata(result.element_id)
                    if element_meta and (element_meta.is_primary_key or element_meta.is_foreign_key):
                        boost_factor *= 1.3
            
            # Apply boost
            result.similarity_score *= boost_factor
        
        # Sort by updated scores
        results.sort(key=lambda x: x.similarity_score, reverse=True)
        return results
    
    def _get_column_metadata(self, element_id: str):
        """Get column metadata by element ID"""
        if '.' not in element_id:
            return None
        
        table_name, column_name = element_id.split('.', 1)
        if table_name in self.schema_metadata.tables:
            table_meta = self.schema_metadata.tables[table_name]
            return table_meta.columns.get(column_name)
        
        return None
    
    def _update_query_stats(self, processing_time: float):
        """Update query statistics"""
        self.query_stats['total_queries'] += 1
        
        # Update average response time
        total_queries = self.query_stats['total_queries']
        current_avg = self.query_stats['avg_response_time']
        new_avg = ((current_avg * (total_queries - 1)) + processing_time) / total_queries
        self.query_stats['avg_response_time'] = new_avg
    
    def get_element_details(self, element_id: str) -> Optional[Dict]:
        """Get detailed information about a schema element"""
        if element_id in self.embedding_cache:
            emb_vec = self.embedding_cache[element_id]
            details = {
                'element_id': element_id,
                'element_type': emb_vec.element_type,
                'metadata': emb_vec.metadata,
                'embedding_dimension': emb_vec.dimension
            }
            
            # Add schema-specific details
            if emb_vec.element_type == 'table' and element_id in self.schema_metadata.tables:
                table_meta = self.schema_metadata.tables[element_id]
                details['columns'] = list(table_meta.columns.keys())
                details['relationships'] = self._get_element_relationships(element_id)
            
            elif emb_vec.element_type == 'column' and '.' in element_id:
                column_meta = self._get_column_metadata(element_id)
                if column_meta:
                    details['data_type'] = column_meta.type.value
                    details['cardinality'] = column_meta.cardinality
                    details['null_percentage'] = column_meta.null_percentage
                    details['is_primary_key'] = column_meta.is_primary_key
                    details['is_foreign_key'] = column_meta.is_foreign_key
            
            return details
        
        return None
    
    def get_service_statistics(self) -> Dict:
        """Get service performance statistics"""
        stats = {
            'query_stats': self.query_stats.copy(),
            'schema_stats': {
                'total_tables': len(self.schema_metadata.tables),
                'total_columns': sum(len(table.columns) for table in self.schema_metadata.tables.values()),
                'total_metrics': len(self.schema_metadata.metrics),
                'total_relationships': len(self.schema_metadata.relationships)
            }
        }
        
        if self.vector_index:
            stats['index_stats'] = self.vector_index.get_statistics()
        
        if self.embedding_generator:
            stats['embedding_stats'] = self.embedding_generator.get_component_dimensions()
        
        return stats
    
    def save_model_and_index(self, model_path: str, index_path: str):
        """Save model and index to disk"""
        if self.embedding_generator:
            self.embedding_generator.save_model(model_path)
            logger.info(f"Saved embedding generator to {model_path}")
        
        if self.vector_index:
            self.vector_index.save_index(index_path)
            logger.info(f"Saved vector index to {index_path}")
    
    def add_new_elements(self, elements: List[Dict]):
        """Add new schema elements to the system"""
        if not self.embedding_generator or not self.vector_index:
            raise ValueError("Service not initialized")
        
        # Generate embeddings for new elements
        embedding_vectors = self.embedding_generator.create_embedding_vectors(elements)
        
        # Add to vector index
        self.vector_index.add_embeddings(embedding_vectors)
        
        # Update cache
        for emb_vec in embedding_vectors:
            self.embedding_cache[emb_vec.element_id] = emb_vec
        
        logger.info(f"Added {len(elements)} new elements to the system")
    
    def explain_retrieval(self, query: str, element_id: str) -> Dict:
        """Explain why an element was retrieved for a query"""
        if not self.embedding_generator or element_id not in self.embedding_cache:
            return {}
        
        # Get query and element embeddings
        query_embedding = self.embedding_generator.encode_query(query)
        element_embedding = np.array(self.embedding_cache[element_id].vector)
        
        # Calculate similarity
        similarity = self.embedding_generator.compute_similarities(
            query_embedding.reshape(1, -1),
            element_embedding.reshape(1, -1)
        )[0]
        
        # Get element details
        element_details = self.get_element_details(element_id)
        
        explanation = {
            'query': query,
            'element_id': element_id,
            'similarity_score': float(similarity),
            'element_details': element_details,
            'explanation': self._generate_explanation_text(query, element_details, similarity)
        }
        
        return explanation
    
    def _generate_explanation_text(self, query: str, element_details: Dict, 
                                 similarity: float) -> str:
        """Generate human-readable explanation"""
        element_type = element_details.get('element_type', 'unknown')
        element_name = element_details.get('metadata', {}).get('name', 'unknown')
        
        explanation = f"The {element_type} '{element_name}' was retrieved with a similarity score of {similarity:.3f} because "
        
        # Add type-specific explanations
        if element_type == 'table':
            explanation += f"it contains data relevant to your query about '{query}'. "
        elif element_type == 'column':
            explanation += f"this column likely contains the specific data you're looking for. "
        elif element_type == 'metric':
            explanation += f"this business metric is calculated using data related to your query. "
        
        # Add relationship context
        relationships = element_details.get('relationships', [])
        if relationships:
            explanation += f"It's also connected to other schema elements: {', '.join(relationships[:3])}."
        
        return explanation






