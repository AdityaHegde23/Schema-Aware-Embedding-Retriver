import numpy as np
from typing import List, Dict, Optional, Union
from sklearn.preprocessing import StandardScaler, MinMaxScaler
import math

from src.models.schema_models import StatisticalFeatures, DataType

class StatisticalEncoder:
    """Encoder for statistical features of database columns"""
    
    def __init__(self, embedding_dim: int = 64, normalize: bool = True):
        """
        Initialize statistical encoder
        
        Args:
            embedding_dim: Dimension of output embeddings
            normalize: Whether to normalize features
        """
        self.embedding_dim = embedding_dim
        self.normalize = normalize
        self.scaler = StandardScaler() if normalize else None
        self.is_fitted = False
        
        # Data type encoding
        self.data_type_encoding = {
            DataType.INTEGER: [1, 0, 0, 0, 0, 0],
            DataType.STRING: [0, 1, 0, 0, 0, 0],
            DataType.DECIMAL: [0, 0, 1, 0, 0, 0],
            DataType.DATE: [0, 0, 0, 1, 0, 0],
            DataType.DATETIME: [0, 0, 0, 0, 1, 0],
            DataType.BOOLEAN: [0, 0, 0, 0, 0, 1]
        }
    
    def _extract_raw_features(self, stats: StatisticalFeatures) -> np.ndarray:
        """
        Extract raw numerical features from statistical metadata
        
        Args:
            stats: Statistical features object
            
        Returns:
            Raw feature vector
        """
        features = []
        
        # Cardinality features
        log_cardinality = math.log10(max(1, stats.cardinality))
        features.extend([
            stats.cardinality,
            log_cardinality,
            1.0 / max(1, stats.cardinality)  # Inverse cardinality
        ])
        
        # Null percentage
        features.append(stats.null_percentage / 100.0)
        
        # Data type one-hot encoding
        features.extend(self.data_type_encoding[stats.data_type])
        
        # Numeric range features (for numeric types)
        if stats.min_value is not None and stats.max_value is not None:
            range_val = stats.max_value - stats.min_value
            features.extend([
                stats.min_value,
                stats.max_value,
                range_val,
                math.log10(max(1, range_val))
            ])
        else:
            features.extend([0, 0, 0, 0])
        
        # String length features
        if stats.avg_length is not None:
            features.extend([
                stats.avg_length,
                math.log10(max(1, stats.avg_length))
            ])
        else:
            features.extend([0, 0])
        
        # Uniqueness ratio
        if stats.unique_ratio is not None:
            features.extend([
                stats.unique_ratio,
                -math.log10(max(1e-10, stats.unique_ratio))  # Negative log for entropy-like measure
            ])
        else:
            features.extend([0, 0])
        
        # Derived features
        # Selectivity (how selective the column is)
        selectivity = 1.0 / max(1, stats.cardinality)
        features.append(selectivity)
        
        # Data quality score (based on null percentage)
        quality_score = 1.0 - (stats.null_percentage / 100.0)
        features.append(quality_score)
        
        # Complexity score (combination of cardinality and data type)
        type_complexity = {
            DataType.BOOLEAN: 1,
            DataType.INTEGER: 2,
            DataType.DECIMAL: 3,
            DataType.DATE: 4,
            DataType.DATETIME: 5,
            DataType.STRING: 6
        }
        complexity = type_complexity[stats.data_type] * log_cardinality
        features.append(complexity)
        
        return np.array(features, dtype=np.float32)
    
    def _create_bucket_embeddings(self, stats: StatisticalFeatures) -> np.ndarray:
        """
        Create bucket-based embeddings for categorical features
        
        Args:
            stats: Statistical features
            
        Returns:
            Bucket embedding vector
        """
        # Create buckets based on cardinality
        if stats.cardinality <= 2:
            bucket = "very_low"
        elif stats.cardinality <= 10:
            bucket = "low"
        elif stats.cardinality <= 100:
            bucket = "medium"
        elif stats.cardinality <= 1000:
            bucket = "high"
        else:
            bucket = "very_high"
        
        # Bucket embeddings (learned representations)
        bucket_embeddings = {
            "very_low": np.array([1, 0, 0, 0, 0]),
            "low": np.array([0, 1, 0, 0, 0]),
            "medium": np.array([0, 0, 1, 0, 0]),
            "high": np.array([0, 0, 0, 1, 0]),
            "very_high": np.array([0, 0, 0, 0, 1])
        }
        
        return bucket_embeddings[bucket]
    
    def encode_statistical_features(self, stats: StatisticalFeatures) -> np.ndarray:
        """
        Encode statistical features into embedding vector
        
        Args:
            stats: Statistical features to encode
            
        Returns:
            Statistical embedding vector
        """
        # Extract raw features
        raw_features = self._extract_raw_features(stats)
        
        # Create bucket embeddings
        bucket_features = self._create_bucket_embeddings(stats)
        
        # Combine features
        combined_features = np.concatenate([raw_features, bucket_features])
        
        # Pad or truncate to desired dimension
        if len(combined_features) < self.embedding_dim:
            # Pad with zeros
            padding = np.zeros(self.embedding_dim - len(combined_features))
            combined_features = np.concatenate([combined_features, padding])
        elif len(combined_features) > self.embedding_dim:
            # Truncate
            combined_features = combined_features[:self.embedding_dim]
        
        return combined_features
    
    def encode_batch(self, stats_list: List[StatisticalFeatures]) -> np.ndarray:
        """
        Encode multiple statistical features in batch
        
        Args:
            stats_list: List of statistical features
            
        Returns:
            Matrix of statistical embeddings
        """
        embeddings = []
        for stats in stats_list:
            embedding = self.encode_statistical_features(stats)
            embeddings.append(embedding)
        
        embeddings_matrix = np.vstack(embeddings)
        
        # Fit and transform with scaler if needed
        if self.normalize:
            if not self.is_fitted:
                self.scaler.fit(embeddings_matrix)
                self.is_fitted = True
            embeddings_matrix = self.scaler.transform(embeddings_matrix)
        
        return embeddings_matrix
    
    def fit_scaler(self, stats_list: List[StatisticalFeatures]):
        """
        Fit the scaler on a dataset of statistical features
        
        Args:
            stats_list: List of statistical features for fitting
        """
        if not self.normalize:
            return
        
        embeddings = []
        for stats in stats_list:
            embedding = self.encode_statistical_features(stats)
            embeddings.append(embedding)
        
        embeddings_matrix = np.vstack(embeddings)
        self.scaler.fit(embeddings_matrix)
        self.is_fitted = True
    
    def get_embedding_dimension(self) -> int:
        """Get the dimension of embeddings produced by this encoder"""
        return self.embedding_dim

class AdvancedStatisticalEncoder(StatisticalEncoder):
    """Advanced statistical encoder with learned representations"""
    
    def __init__(self, embedding_dim: int = 64, normalize: bool = True):
        super().__init__(embedding_dim, normalize)
        
        # Distribution shape features
        self.distribution_patterns = {
            'uniform': np.array([1, 0, 0, 0]),
            'normal': np.array([0, 1, 0, 0]),
            'skewed': np.array([0, 0, 1, 0]),
            'bimodal': np.array([0, 0, 0, 1])
        }
    
    def _infer_distribution_pattern(self, stats: StatisticalFeatures) -> str:
        """
        Infer distribution pattern from statistical features
        
        Args:
            stats: Statistical features
            
        Returns:
            Inferred distribution pattern
        """
        # Simple heuristics for distribution inference
        if stats.unique_ratio is not None:
            if stats.unique_ratio > 0.8:
                return 'uniform'
            elif stats.unique_ratio < 0.1:
                return 'skewed'
            elif 0.3 < stats.unique_ratio < 0.7:
                return 'normal'
            else:
                return 'bimodal'
        
        # Fallback based on data type
        if stats.data_type in [DataType.INTEGER, DataType.DECIMAL]:
            return 'normal'
        else:
            return 'skewed'
    
    def _create_interaction_features(self, stats: StatisticalFeatures) -> np.ndarray:
        """
        Create interaction features between different statistics
        
        Args:
            stats: Statistical features
            
        Returns:
            Interaction features vector
        """
        features = []
        
        # Cardinality-Null interaction
        card_null_interaction = stats.cardinality * (1 - stats.null_percentage / 100.0)
        features.append(card_null_interaction)
        
        # Uniqueness-Quality interaction
        if stats.unique_ratio is not None:
            quality = 1.0 - (stats.null_percentage / 100.0)
            uniqueness_quality = stats.unique_ratio * quality
            features.append(uniqueness_quality)
        else:
            features.append(0)
        
        # Type-Cardinality interaction
        type_weights = {
            DataType.BOOLEAN: 0.1,
            DataType.INTEGER: 0.3,
            DataType.DECIMAL: 0.4,
            DataType.DATE: 0.5,
            DataType.DATETIME: 0.6,
            DataType.STRING: 0.8
        }
        type_card_interaction = type_weights[stats.data_type] * math.log10(max(1, stats.cardinality))
        features.append(type_card_interaction)
        
        return np.array(features)
    
    def encode_statistical_features(self, stats: StatisticalFeatures) -> np.ndarray:
        """
        Advanced encoding with distribution patterns and interactions
        
        Args:
            stats: Statistical features to encode
            
        Returns:
            Advanced statistical embedding vector
        """
        # Get base features
        base_features = super().encode_statistical_features(stats)
        
        # Add distribution pattern features
        pattern = self._infer_distribution_pattern(stats)
        pattern_features = self.distribution_patterns[pattern]
        
        # Add interaction features
        interaction_features = self._create_interaction_features(stats)
        
        # Combine all features
        all_features = np.concatenate([
            base_features[:self.embedding_dim-8],  # Reserve space for new features
            pattern_features,
            interaction_features
        ])
        
        # Ensure correct dimension
        if len(all_features) < self.embedding_dim:
            padding = np.zeros(self.embedding_dim - len(all_features))
            all_features = np.concatenate([all_features, padding])
        elif len(all_features) > self.embedding_dim:
            all_features = all_features[:self.embedding_dim]
        
        return all_features






