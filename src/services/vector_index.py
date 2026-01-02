import numpy as np
import faiss
from typing import List, Dict, Optional, Tuple, Any
import pickle
import json
from pathlib import Path
import logging

from src.models.schema_models import EmbeddingVector, RetrievalResult

logger = logging.getLogger(__name__)

class FAISSVectorIndex:
    """FAISS-based vector index for fast similarity search"""
    
    def __init__(self, 
                 dimension: int,
                 index_type: str = "IVF",
                 nlist: int = 100,
                 nprobe: int = 10,
                 metric: str = "cosine"):
        """
        Initialize FAISS vector index
        
        Args:
            dimension: Embedding dimension
            index_type: Type of FAISS index ("Flat", "IVF", "HNSW")
            nlist: Number of clusters for IVF index
            nprobe: Number of clusters to search in IVF index
            metric: Distance metric ("cosine", "l2", "ip")
        """
        self.dimension = dimension
        self.index_type = index_type
        self.nlist = nlist
        self.nprobe = nprobe
        self.metric = metric
        
        # Initialize index
        self.index = self._create_index()
        self.is_trained = False
        
        # Metadata storage
        self.id_to_metadata: Dict[int, Dict] = {}
        self.element_id_to_faiss_id: Dict[str, int] = {}
        self.faiss_id_to_element_id: Dict[int, str] = {}
        self.next_id = 0
    
    def _create_index(self) -> faiss.Index:
        """Create FAISS index based on configuration"""
        if self.metric == "cosine":
            # For cosine similarity, we'll normalize vectors and use inner product
            base_index = self._create_base_index("ip")
        elif self.metric == "l2":
            base_index = self._create_base_index("l2")
        elif self.metric == "ip":
            base_index = self._create_base_index("ip")
        else:
            raise ValueError(f"Unsupported metric: {self.metric}")
        
        return base_index
    
    def _create_base_index(self, metric: str) -> faiss.Index:
        """Create base FAISS index"""
        if self.index_type == "Flat":
            if metric == "l2":
                return faiss.IndexFlatL2(self.dimension)
            else:  # ip
                return faiss.IndexFlatIP(self.dimension)
        
        elif self.index_type == "IVF":
            # Create quantizer
            if metric == "l2":
                quantizer = faiss.IndexFlatL2(self.dimension)
                index = faiss.IndexIVFFlat(quantizer, self.dimension, self.nlist)
            else:  # ip
                quantizer = faiss.IndexFlatIP(self.dimension)
                index = faiss.IndexIVFFlat(quantizer, self.dimension, self.nlist)
            
            index.nprobe = self.nprobe
            return index
        
        elif self.index_type == "HNSW":
            index = faiss.IndexHNSWFlat(self.dimension, 32)
            index.hnsw.efConstruction = 200
            index.hnsw.efSearch = 50
            return index
        
        else:
            raise ValueError(f"Unsupported index type: {self.index_type}")
    
    def _normalize_vectors(self, vectors: np.ndarray) -> np.ndarray:
        """Normalize vectors for cosine similarity"""
        if self.metric == "cosine":
            norms = np.linalg.norm(vectors, axis=1, keepdims=True)
            norms[norms == 0] = 1  # Avoid division by zero
            return vectors / norms
        return vectors
    
    def add_embeddings(self, embedding_vectors: List[EmbeddingVector]):
        """
        Add embedding vectors to the index
        
        Args:
            embedding_vectors: List of embedding vectors to add
        """
        if not embedding_vectors:
            return
        
        # Convert to numpy array
        vectors = np.array([emb.vector for emb in embedding_vectors], dtype=np.float32)
        
        # Normalize if using cosine similarity
        vectors = self._normalize_vectors(vectors)
        
        # Train index if needed
        if not self.is_trained and self.index_type in ["IVF"]:
            logger.info(f"Training FAISS index with {len(vectors)} vectors")
            self.index.train(vectors)
            self.is_trained = True
        
        # Add vectors to index
        start_id = self.next_id
        self.index.add(vectors)
        
        # Store metadata
        for i, emb_vector in enumerate(embedding_vectors):
            faiss_id = start_id + i
            self.id_to_metadata[faiss_id] = {
                'element_type': emb_vector.element_type,
                'element_id': emb_vector.element_id,
                'metadata': emb_vector.metadata
            }
            self.element_id_to_faiss_id[emb_vector.element_id] = faiss_id
            self.faiss_id_to_element_id[faiss_id] = emb_vector.element_id
        
        self.next_id += len(embedding_vectors)
        logger.info(f"Added {len(embedding_vectors)} vectors to index. Total: {self.index.ntotal}")
    
    def search(self, 
               query_vector: np.ndarray, 
               k: int = 10,
               element_types: Optional[List[str]] = None) -> List[RetrievalResult]:
        """
        Search for similar vectors
        
        Args:
            query_vector: Query embedding vector
            k: Number of results to return
            element_types: Filter by element types (optional)
            
        Returns:
            List of retrieval results
        """
        if self.index.ntotal == 0:
            return []
        
        # Normalize query vector
        query_vector = query_vector.reshape(1, -1).astype(np.float32)
        query_vector = self._normalize_vectors(query_vector)
        
        # Search with larger k to allow for filtering
        search_k = min(k * 3, self.index.ntotal) if element_types else k
        
        # Perform search
        scores, indices = self.index.search(query_vector, search_k)
        
        # Convert results
        results = []
        for i in range(len(indices[0])):
            faiss_id = indices[0][i]
            if faiss_id == -1:  # No more results
                break
            
            score = float(scores[0][i])
            
            # Get metadata
            if faiss_id in self.id_to_metadata:
                metadata = self.id_to_metadata[faiss_id]
                
                # Filter by element type if specified
                if element_types and metadata['element_type'] not in element_types:
                    continue
                
                result = RetrievalResult(
                    element_type=metadata['element_type'],
                    element_id=metadata['element_id'],
                    element_name=metadata['metadata'].get('name', metadata['element_id']),
                    description=metadata['metadata'].get('description', ''),
                    similarity_score=score,
                    metadata=metadata['metadata']
                )
                results.append(result)
                
                if len(results) >= k:
                    break
        
        return results
    
    def get_vector_by_id(self, element_id: str) -> Optional[np.ndarray]:
        """
        Get vector by element ID
        
        Args:
            element_id: Element identifier
            
        Returns:
            Vector if found, None otherwise
        """
        if element_id not in self.element_id_to_faiss_id:
            return None
        
        faiss_id = self.element_id_to_faiss_id[element_id]
        vector = self.index.reconstruct(faiss_id)
        return vector
    
    def remove_by_id(self, element_id: str) -> bool:
        """
        Remove vector by element ID
        
        Args:
            element_id: Element identifier
            
        Returns:
            True if removed, False if not found
        """
        if element_id not in self.element_id_to_faiss_id:
            return False
        
        faiss_id = self.element_id_to_faiss_id[element_id]
        
        # FAISS doesn't support direct removal, so we'll mark as removed
        # In a production system, you might rebuild the index periodically
        if faiss_id in self.id_to_metadata:
            del self.id_to_metadata[faiss_id]
        
        del self.element_id_to_faiss_id[element_id]
        del self.faiss_id_to_element_id[faiss_id]
        
        return True
    
    def get_statistics(self) -> Dict[str, Any]:
        """Get index statistics"""
        stats = {
            'total_vectors': self.index.ntotal,
            'dimension': self.dimension,
            'index_type': self.index_type,
            'metric': self.metric,
            'is_trained': self.is_trained
        }
        
        if self.index_type == "IVF":
            stats.update({
                'nlist': self.nlist,
                'nprobe': self.nprobe
            })
        
        # Element type distribution
        type_counts = {}
        for metadata in self.id_to_metadata.values():
            element_type = metadata['element_type']
            type_counts[element_type] = type_counts.get(element_type, 0) + 1
        
        stats['element_type_distribution'] = type_counts
        
        return stats
    
    def save_index(self, path: str):
        """
        Save index to disk
        
        Args:
            path: Path to save directory
        """
        save_path = Path(path)
        save_path.mkdir(parents=True, exist_ok=True)
        
        # Save FAISS index
        faiss.write_index(self.index, str(save_path / "faiss_index.bin"))
        
        # Save metadata
        metadata = {
            'dimension': self.dimension,
            'index_type': self.index_type,
            'nlist': self.nlist,
            'nprobe': self.nprobe,
            'metric': self.metric,
            'is_trained': self.is_trained,
            'next_id': self.next_id,
            'id_to_metadata': self.id_to_metadata,
            'element_id_to_faiss_id': self.element_id_to_faiss_id,
            'faiss_id_to_element_id': self.faiss_id_to_element_id
        }
        
        with open(save_path / "metadata.pkl", 'wb') as f:
            pickle.dump(metadata, f)
        
        # Save configuration as JSON for easy inspection
        config = {
            'dimension': self.dimension,
            'index_type': self.index_type,
            'nlist': self.nlist,
            'nprobe': self.nprobe,
            'metric': self.metric,
            'total_vectors': self.index.ntotal
        }
        
        with open(save_path / "config.json", 'w') as f:
            json.dump(config, f, indent=2)
        
        logger.info(f"Saved FAISS index to {path}")
    
    def load_index(self, path: str):
        """
        Load index from disk
        
        Args:
            path: Path to load directory
        """
        load_path = Path(path)
        
        # Load FAISS index
        self.index = faiss.read_index(str(load_path / "faiss_index.bin"))
        
        # Load metadata
        with open(load_path / "metadata.pkl", 'rb') as f:
            metadata = pickle.load(f)
        
        self.dimension = metadata['dimension']
        self.index_type = metadata['index_type']
        self.nlist = metadata['nlist']
        self.nprobe = metadata['nprobe']
        self.metric = metadata['metric']
        self.is_trained = metadata['is_trained']
        self.next_id = metadata['next_id']
        self.id_to_metadata = metadata['id_to_metadata']
        self.element_id_to_faiss_id = metadata['element_id_to_faiss_id']
        self.faiss_id_to_element_id = metadata['faiss_id_to_element_id']
        
        # Update nprobe if IVF index
        if self.index_type == "IVF":
            self.index.nprobe = self.nprobe
        
        logger.info(f"Loaded FAISS index from {path} with {self.index.ntotal} vectors")
    
    def rebuild_index(self, embedding_vectors: List[EmbeddingVector]):
        """
        Rebuild the entire index (useful for removing deleted vectors)
        
        Args:
            embedding_vectors: All embedding vectors to include in new index
        """
        # Create new index
        old_index = self.index
        self.index = self._create_index()
        self.is_trained = False
        
        # Clear metadata
        self.id_to_metadata.clear()
        self.element_id_to_faiss_id.clear()
        self.faiss_id_to_element_id.clear()
        self.next_id = 0
        
        # Add all vectors
        self.add_embeddings(embedding_vectors)
        
        logger.info(f"Rebuilt index with {len(embedding_vectors)} vectors")

class VectorIndexManager:
    """Manager for multiple vector indices (e.g., separate indices per element type)"""
    
    def __init__(self, dimension: int, **index_kwargs):
        """
        Initialize vector index manager
        
        Args:
            dimension: Embedding dimension
            **index_kwargs: Arguments for FAISS index creation
        """
        self.dimension = dimension
        self.index_kwargs = index_kwargs
        self.indices: Dict[str, FAISSVectorIndex] = {}
        self.unified_index: Optional[FAISSVectorIndex] = None
    
    def create_unified_index(self) -> FAISSVectorIndex:
        """Create a single unified index for all element types"""
        if not self.unified_index:
            self.unified_index = FAISSVectorIndex(self.dimension, **self.index_kwargs)
        return self.unified_index
    
    def create_type_specific_index(self, element_type: str) -> FAISSVectorIndex:
        """Create index for specific element type"""
        if element_type not in self.indices:
            self.indices[element_type] = FAISSVectorIndex(self.dimension, **self.index_kwargs)
        return self.indices[element_type]
    
    def add_embeddings(self, embedding_vectors: List[EmbeddingVector], use_unified: bool = True):
        """
        Add embeddings to appropriate indices
        
        Args:
            embedding_vectors: Embedding vectors to add
            use_unified: Whether to use unified index or type-specific indices
        """
        if use_unified:
            unified_index = self.create_unified_index()
            unified_index.add_embeddings(embedding_vectors)
        else:
            # Group by element type
            type_groups = {}
            for emb in embedding_vectors:
                element_type = emb.element_type
                if element_type not in type_groups:
                    type_groups[element_type] = []
                type_groups[element_type].append(emb)
            
            # Add to type-specific indices
            for element_type, embeddings in type_groups.items():
                index = self.create_type_specific_index(element_type)
                index.add_embeddings(embeddings)
    
    def search(self, 
               query_vector: np.ndarray,
               k: int = 10,
               element_types: Optional[List[str]] = None,
               use_unified: bool = True) -> List[RetrievalResult]:
        """
        Search across indices
        
        Args:
            query_vector: Query vector
            k: Number of results
            element_types: Element types to search
            use_unified: Whether to use unified index
            
        Returns:
            Combined search results
        """
        if use_unified and self.unified_index:
            return self.unified_index.search(query_vector, k, element_types)
        
        # Search type-specific indices
        all_results = []
        search_types = element_types or list(self.indices.keys())
        
        for element_type in search_types:
            if element_type in self.indices:
                results = self.indices[element_type].search(query_vector, k)
                all_results.extend(results)
        
        # Sort by similarity score and return top k
        all_results.sort(key=lambda x: x.similarity_score, reverse=True)
        return all_results[:k]






