import numpy as np
from typing import List, Dict, Optional, Tuple, Union
import pickle
from pathlib import Path

from src.models.schema_models import (
    HybridFeatures, EmbeddingVector, SchemaMetadata, 
    TextFeatures, StatisticalFeatures, GraphFeatures
)
from src.core.text_encoder import TextEncoder, EnhancedTextEncoder
from src.core.stats_encoder import StatisticalEncoder, AdvancedStatisticalEncoder
from src.core.graph_encoder import GraphEncoder
from src.core.schema_parser import SchemaParser

class HybridEmbeddingGenerator:
    """Hybrid embedding generator combining text, statistical, and graph encoders"""
    
    def __init__(self, 
                 text_model: str = "all-MiniLM-L6-v2",
                 text_dim: Optional[int] = None,
                 stats_dim: int = 64,
                 graph_dim: int = 64,
                 use_enhanced_encoders: bool = True,
                 combination_method: str = "concatenate"):
        """
        Initialize hybrid embedding generator
        
        Args:
            text_model: Sentence transformer model name
            text_dim: Text embedding dimension (None for model default)
            stats_dim: Statistical embedding dimension
            graph_dim: Graph embedding dimension
            use_enhanced_encoders: Whether to use enhanced encoder variants
            combination_method: How to combine embeddings ("concatenate", "weighted_sum", "learned")
        """
        # Initialize encoders
        if use_enhanced_encoders:
            self.text_encoder = EnhancedTextEncoder(text_model)
            self.stats_encoder = AdvancedStatisticalEncoder(stats_dim)
        else:
            self.text_encoder = TextEncoder(text_model)
            self.stats_encoder = StatisticalEncoder(stats_dim)
        
        self.graph_encoder = GraphEncoder(graph_dim)
        
        # Get actual text dimension
        self.text_dim = text_dim or self.text_encoder.get_embedding_dimension()
        self.stats_dim = stats_dim
        self.graph_dim = graph_dim
        
        self.combination_method = combination_method
        self.schema_metadata = None
        
        # Combination weights (learned or predefined)
        self.combination_weights = {
            'text': 0.5,
            'stats': 0.3,
            'graph': 0.2
        }
        
        # Total embedding dimension
        if combination_method == "concatenate":
            self.total_dim = self.text_dim + self.stats_dim + self.graph_dim
        else:
            self.total_dim = max(self.text_dim, self.stats_dim, self.graph_dim)
    
    def initialize_schema(self, schema_metadata: SchemaMetadata):
        """
        Initialize with schema metadata
        
        Args:
            schema_metadata: Schema metadata for building graph structure
        """
        self.schema_metadata = schema_metadata
        self.graph_encoder.build_schema_graph(schema_metadata)
    
    def generate_embedding(self, features: HybridFeatures) -> np.ndarray:
        """
        Generate hybrid embedding from features
        
        Args:
            features: Hybrid features containing text, stats, and graph components
            
        Returns:
            Combined embedding vector
        """
        embeddings = []
        
        # Text embedding (always present)
        text_embedding = self.text_encoder.encode_text_features(features.text_features)
        embeddings.append(('text', text_embedding))
        
        # Statistical embedding (if available)
        if features.statistical_features:
            stats_embedding = self.stats_encoder.encode_statistical_features(features.statistical_features)
            embeddings.append(('stats', stats_embedding))
        else:
            stats_embedding = np.zeros(self.stats_dim)
            embeddings.append(('stats', stats_embedding))
        
        # Graph embedding (if available)
        if features.graph_features:
            graph_embedding = self.graph_encoder.encode_graph_features(features.graph_features)
            embeddings.append(('graph', graph_embedding))
        else:
            graph_embedding = np.zeros(self.graph_dim)
            embeddings.append(('graph', graph_embedding))
        
        # Combine embeddings
        return self._combine_embeddings(embeddings)
    
    def _combine_embeddings(self, embeddings: List[Tuple[str, np.ndarray]]) -> np.ndarray:
        """
        Combine multiple embedding vectors
        
        Args:
            embeddings: List of (type, embedding) tuples
            
        Returns:
            Combined embedding vector
        """
        if self.combination_method == "concatenate":
            return self._concatenate_embeddings(embeddings)
        elif self.combination_method == "weighted_sum":
            return self._weighted_sum_embeddings(embeddings)
        elif self.combination_method == "learned":
            return self._learned_combination_embeddings(embeddings)
        else:
            raise ValueError(f"Unknown combination method: {self.combination_method}")
    
    def _concatenate_embeddings(self, embeddings: List[Tuple[str, np.ndarray]]) -> np.ndarray:
        """Concatenate embeddings"""
        vectors = [emb for _, emb in embeddings]
        return np.concatenate(vectors)
    
    def _weighted_sum_embeddings(self, embeddings: List[Tuple[str, np.ndarray]]) -> np.ndarray:
        """Weighted sum of embeddings (requires same dimensions)"""
        # Normalize all embeddings to same dimension
        target_dim = self.total_dim
        normalized_embeddings = []
        
        for emb_type, emb in embeddings:
            if len(emb) < target_dim:
                # Pad with zeros
                padded = np.pad(emb, (0, target_dim - len(emb)), 'constant')
                normalized_embeddings.append(padded)
            elif len(emb) > target_dim:
                # Truncate
                normalized_embeddings.append(emb[:target_dim])
            else:
                normalized_embeddings.append(emb)
        
        # Weighted combination
        result = np.zeros(target_dim)
        for i, (emb_type, _) in enumerate(embeddings):
            weight = self.combination_weights.get(emb_type, 1.0)
            result += weight * normalized_embeddings[i]
        
        return result
    
    def _learned_combination_embeddings(self, embeddings: List[Tuple[str, np.ndarray]]) -> np.ndarray:
        """Learned combination (placeholder for future neural combination)"""
        # For now, use weighted sum
        return self._weighted_sum_embeddings(embeddings)
    
    def generate_batch_embeddings(self, features_list: List[HybridFeatures]) -> np.ndarray:
        """
        Generate embeddings for multiple features in batch
        
        Args:
            features_list: List of hybrid features
            
        Returns:
            Matrix of embeddings
        """
        # Separate features by type for batch processing
        text_features = [f.text_features for f in features_list]
        stats_features = [f.statistical_features for f in features_list if f.statistical_features]
        graph_features = [f.graph_features for f in features_list if f.graph_features]
        
        # Batch encode each type
        text_embeddings = self.text_encoder.encode_batch(text_features)
        
        # Handle missing statistical features
        if len(stats_features) == len(features_list):
            stats_embeddings = self.stats_encoder.encode_batch(stats_features)
        else:
            stats_embeddings = []
            stats_idx = 0
            for f in features_list:
                if f.statistical_features:
                    if stats_idx == 0:
                        # First batch encoding
                        temp_stats = self.stats_encoder.encode_batch([f.statistical_features])
                        stats_embeddings.append(temp_stats[0])
                    else:
                        stats_embeddings.append(self.stats_encoder.encode_statistical_features(f.statistical_features))
                    stats_idx += 1
                else:
                    stats_embeddings.append(np.zeros(self.stats_dim))
            stats_embeddings = np.vstack(stats_embeddings)
        
        # Handle missing graph features
        if len(graph_features) == len(features_list):
            graph_embeddings = self.graph_encoder.encode_batch(graph_features)
        else:
            graph_embeddings = []
            for f in features_list:
                if f.graph_features:
                    graph_embeddings.append(self.graph_encoder.encode_graph_features(f.graph_features))
                else:
                    graph_embeddings.append(np.zeros(self.graph_dim))
            graph_embeddings = np.vstack(graph_embeddings)
        
        # Combine all embeddings
        combined_embeddings = []
        for i in range(len(features_list)):
            embeddings = [
                ('text', text_embeddings[i]),
                ('stats', stats_embeddings[i]),
                ('graph', graph_embeddings[i])
            ]
            combined = self._combine_embeddings(embeddings)
            combined_embeddings.append(combined)
        
        return np.vstack(combined_embeddings)
    
    def create_embedding_vectors(self, elements: List[Dict]) -> List[EmbeddingVector]:
        """
        Create embedding vectors for schema elements
        
        Args:
            elements: List of schema elements with features
            
        Returns:
            List of embedding vectors
        """
        features_list = [elem['features'] for elem in elements]
        embeddings_matrix = self.generate_batch_embeddings(features_list)
        
        embedding_vectors = []
        for i, elem in enumerate(elements):
            embedding_vector = EmbeddingVector(
                vector=embeddings_matrix[i].tolist(),
                dimension=len(embeddings_matrix[i]),
                element_type=elem['type'],
                element_id=elem['id'],
                metadata={
                    'name': elem['name'],
                    'combination_method': self.combination_method,
                    'text_dim': self.text_dim,
                    'stats_dim': self.stats_dim,
                    'graph_dim': self.graph_dim
                }
            )
            embedding_vectors.append(embedding_vector)
        
        return embedding_vectors
    
    def encode_query(self, query: str) -> np.ndarray:
        """
        Encode a natural language query
        
        Args:
            query: Natural language query
            
        Returns:
            Query embedding vector
        """
        # For queries, we primarily use text encoding
        query_embedding = self.text_encoder.encode_query(query)
        
        # Pad to match hybrid embedding dimension if using concatenation
        if self.combination_method == "concatenate":
            # Add zero padding for stats and graph components
            stats_padding = np.zeros(self.stats_dim)
            graph_padding = np.zeros(self.graph_dim)
            return np.concatenate([query_embedding, stats_padding, graph_padding])
        else:
            # For other methods, normalize to total dimension
            if len(query_embedding) < self.total_dim:
                return np.pad(query_embedding, (0, self.total_dim - len(query_embedding)), 'constant')
            elif len(query_embedding) > self.total_dim:
                return query_embedding[:self.total_dim]
            else:
                return query_embedding
    
    def compute_similarities(self, query_embedding: np.ndarray, 
                           candidate_embeddings: np.ndarray) -> np.ndarray:
        """
        Compute similarities between query and candidate embeddings
        
        Args:
            query_embedding: Query embedding vector
            candidate_embeddings: Matrix of candidate embeddings
            
        Returns:
            Similarity scores
        """
        return self.text_encoder.compute_similarity(query_embedding, candidate_embeddings)
    
    def save_model(self, path: str):
        """
        Save the embedding generator to disk
        
        Args:
            path: Path to save the model
        """
        save_path = Path(path)
        save_path.mkdir(parents=True, exist_ok=True)
        
        # Save text encoder
        self.text_encoder.save_model(str(save_path / "text_encoder"))
        
        # Save other components
        model_data = {
            'stats_encoder': self.stats_encoder,
            'graph_encoder': self.graph_encoder,
            'combination_method': self.combination_method,
            'combination_weights': self.combination_weights,
            'dimensions': {
                'text_dim': self.text_dim,
                'stats_dim': self.stats_dim,
                'graph_dim': self.graph_dim,
                'total_dim': self.total_dim
            },
            'schema_metadata': self.schema_metadata
        }
        
        with open(save_path / "model_data.pkl", 'wb') as f:
            pickle.dump(model_data, f)
    
    def load_model(self, path: str):
        """
        Load the embedding generator from disk
        
        Args:
            path: Path to load the model from
        """
        load_path = Path(path)
        
        # Load text encoder
        self.text_encoder.load_model(str(load_path / "text_encoder"))
        
        # Load other components
        with open(load_path / "model_data.pkl", 'rb') as f:
            model_data = pickle.load(f)
        
        self.stats_encoder = model_data['stats_encoder']
        self.graph_encoder = model_data['graph_encoder']
        self.combination_method = model_data['combination_method']
        self.combination_weights = model_data['combination_weights']
        
        dims = model_data['dimensions']
        self.text_dim = dims['text_dim']
        self.stats_dim = dims['stats_dim']
        self.graph_dim = dims['graph_dim']
        self.total_dim = dims['total_dim']
        
        self.schema_metadata = model_data['schema_metadata']
    
    def get_embedding_dimension(self) -> int:
        """Get the total dimension of hybrid embeddings"""
        return self.total_dim
    
    def get_component_dimensions(self) -> Dict[str, int]:
        """Get dimensions of individual components"""
        return {
            'text': self.text_dim,
            'stats': self.stats_dim,
            'graph': self.graph_dim,
            'total': self.total_dim
        }
    
    def update_combination_weights(self, weights: Dict[str, float]):
        """
        Update combination weights for weighted sum method
        
        Args:
            weights: Dictionary of component weights
        """
        self.combination_weights.update(weights)
        
        # Normalize weights to sum to 1
        total_weight = sum(self.combination_weights.values())
        if total_weight > 0:
            for key in self.combination_weights:
                self.combination_weights[key] /= total_weight






