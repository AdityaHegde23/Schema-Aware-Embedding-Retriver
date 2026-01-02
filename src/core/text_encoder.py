import numpy as np
from typing import List, Dict, Optional
from sentence_transformers import SentenceTransformer
import torch

from src.models.schema_models import TextFeatures, EmbeddingVector

class TextEncoder:
    """Text embedding encoder using Sentence Transformers"""
    
    def __init__(self, model_name: str = "all-MiniLM-L6-v2", device: Optional[str] = None):
        """
        Initialize text encoder
        
        Args:
            model_name: Name of the sentence transformer model
            device: Device to run model on ('cpu', 'cuda', or None for auto)
        """
        self.model_name = model_name
        self.device = device or ('cuda' if torch.cuda.is_available() else 'cpu')
        self.model = SentenceTransformer(model_name, device=self.device)
        self.embedding_dim = self.model.get_sentence_embedding_dimension()
    
    def encode_text_features(self, text_features: TextFeatures) -> np.ndarray:
        """
        Encode text features into embedding vector
        
        Args:
            text_features: Text features to encode
            
        Returns:
            Embedding vector as numpy array
        """
        # Construct text for embedding
        text_parts = [text_features.name, text_features.description]
        
        if text_features.context:
            text_parts.append(text_features.context)
        
        # Join with special tokens for better semantic understanding
        full_text = f"[NAME] {text_features.name} [DESC] {text_features.description}"
        if text_features.context:
            full_text += f" [CONTEXT] {text_features.context}"
        
        # Generate embedding
        embedding = self.model.encode(full_text, convert_to_numpy=True)
        return embedding
    
    def encode_batch(self, text_features_list: List[TextFeatures]) -> np.ndarray:
        """
        Encode multiple text features in batch for efficiency
        
        Args:
            text_features_list: List of text features to encode
            
        Returns:
            Matrix of embeddings (n_samples, embedding_dim)
        """
        texts = []
        for features in text_features_list:
            full_text = f"[NAME] {features.name} [DESC] {features.description}"
            if features.context:
                full_text += f" [CONTEXT] {features.context}"
            texts.append(full_text)
        
        embeddings = self.model.encode(texts, convert_to_numpy=True, batch_size=32)
        return embeddings
    
    def encode_query(self, query: str) -> np.ndarray:
        """
        Encode a natural language query
        
        Args:
            query: Natural language query string
            
        Returns:
            Query embedding vector
        """
        # Add query prefix for better semantic matching
        formatted_query = f"[QUERY] {query}"
        embedding = self.model.encode(formatted_query, convert_to_numpy=True)
        return embedding
    
    def compute_similarity(self, query_embedding: np.ndarray, 
                          candidate_embeddings: np.ndarray) -> np.ndarray:
        """
        Compute cosine similarity between query and candidate embeddings
        
        Args:
            query_embedding: Query embedding vector
            candidate_embeddings: Matrix of candidate embeddings
            
        Returns:
            Similarity scores array
        """
        # Normalize embeddings
        query_norm = query_embedding / np.linalg.norm(query_embedding)
        candidate_norms = candidate_embeddings / np.linalg.norm(candidate_embeddings, axis=1, keepdims=True)
        
        # Compute cosine similarity
        similarities = np.dot(candidate_norms, query_norm)
        return similarities
    
    def create_embedding_vector(self, embedding: np.ndarray, element_type: str, 
                               element_id: str, metadata: Dict = None) -> EmbeddingVector:
        """
        Create EmbeddingVector object from numpy array
        
        Args:
            embedding: Numpy embedding array
            element_type: Type of element (table, column, metric)
            element_id: Unique identifier for element
            metadata: Additional metadata
            
        Returns:
            EmbeddingVector object
        """
        return EmbeddingVector(
            vector=embedding.tolist(),
            dimension=len(embedding),
            element_type=element_type,
            element_id=element_id,
            metadata=metadata or {}
        )
    
    def get_embedding_dimension(self) -> int:
        """Get the dimension of embeddings produced by this encoder"""
        return self.embedding_dim
    
    def save_model(self, path: str):
        """Save the model to disk"""
        self.model.save(path)
    
    def load_model(self, path: str):
        """Load model from disk"""
        self.model = SentenceTransformer(path, device=self.device)
        self.embedding_dim = self.model.get_sentence_embedding_dimension()

class EnhancedTextEncoder(TextEncoder):
    """Enhanced text encoder with domain-specific optimizations"""
    
    def __init__(self, model_name: str = "all-MiniLM-L6-v2", device: Optional[str] = None):
        super().__init__(model_name, device)
        
        # Domain-specific vocabulary for better understanding
        self.schema_vocabulary = {
            'primary_key': 'unique identifier',
            'foreign_key': 'reference to another table',
            'cardinality': 'number of unique values',
            'null_percentage': 'missing data rate',
            'aggregate': 'summary calculation',
            'ratio': 'proportional measure',
            'time_series': 'temporal data pattern'
        }
    
    def enhance_text(self, text: str) -> str:
        """
        Enhance text with domain-specific vocabulary expansion
        
        Args:
            text: Original text
            
        Returns:
            Enhanced text with expanded vocabulary
        """
        enhanced = text.lower()
        
        # Replace technical terms with more descriptive language
        for term, description in self.schema_vocabulary.items():
            enhanced = enhanced.replace(term, f"{term} ({description})")
        
        return enhanced
    
    def encode_text_features(self, text_features: TextFeatures) -> np.ndarray:
        """
        Enhanced encoding with vocabulary expansion
        
        Args:
            text_features: Text features to encode
            
        Returns:
            Enhanced embedding vector
        """
        # Enhance description with domain vocabulary
        enhanced_desc = self.enhance_text(text_features.description)
        
        # Create enhanced text features
        enhanced_features = TextFeatures(
            name=text_features.name,
            description=enhanced_desc,
            context=text_features.context
        )
        
        return super().encode_text_features(enhanced_features)






