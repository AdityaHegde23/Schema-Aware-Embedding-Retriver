from typing import Dict, List, Optional, Any, Union
from pydantic import BaseModel, Field
from datetime import datetime, date
from enum import Enum

class DataType(str, Enum):
    """Supported column data types"""
    INTEGER = "integer"
    STRING = "string"
    DECIMAL = "decimal"
    DATE = "date"
    DATETIME = "datetime"
    BOOLEAN = "boolean"

class RelationshipType(str, Enum):
    """Types of relationships between tables"""
    ONE_TO_ONE = "one_to_one"
    ONE_TO_MANY = "one_to_many"
    MANY_TO_ONE = "many_to_one"
    MANY_TO_MANY = "many_to_many"

class MetricType(str, Enum):
    """Types of business metrics"""
    AGGREGATE = "aggregate"
    RATIO = "ratio"
    CALCULATED = "calculated"
    TIME_SERIES = "time_series"

class ColumnMetadata(BaseModel):
    """Metadata for a database column"""
    name: str
    type: DataType
    description: str
    is_primary_key: bool = False
    is_foreign_key: bool = False
    is_unique: bool = False
    references: Optional[str] = None  # Format: "table.column"
    cardinality: int
    null_percentage: float = Field(ge=0, le=100)
    
    # Type-specific statistics
    min_value: Optional[Union[int, float, str, date, datetime]] = None
    max_value: Optional[Union[int, float, str, date, datetime]] = None
    avg_length: Optional[float] = None  # For string columns
    values: Optional[List[str]] = None  # For categorical columns
    
class TableMetadata(BaseModel):
    """Metadata for a database table"""
    name: str
    description: str
    columns: Dict[str, ColumnMetadata]
    row_count: Optional[int] = None
    
    def get_primary_key(self) -> Optional[str]:
        """Get the primary key column name"""
        for col_name, col_meta in self.columns.items():
            if col_meta.is_primary_key:
                return col_name
        return None
    
    def get_foreign_keys(self) -> List[str]:
        """Get list of foreign key column names"""
        return [col_name for col_name, col_meta in self.columns.items() 
                if col_meta.is_foreign_key]

class Relationship(BaseModel):
    """Relationship between two tables"""
    from_table: str
    from_column: str
    to_table: str
    to_column: str
    relationship_type: RelationshipType
    description: str

class Metric(BaseModel):
    """Business metric definition"""
    name: str
    description: str
    calculation: str
    tables: List[str]
    type: MetricType
    
class SchemaMetadata(BaseModel):
    """Complete schema metadata"""
    tables: Dict[str, TableMetadata]
    relationships: List[Relationship]
    metrics: List[Metric]
    
    def get_table_relationships(self, table_name: str) -> List[Relationship]:
        """Get all relationships involving a specific table"""
        return [rel for rel in self.relationships 
                if rel.from_table == table_name or rel.to_table == table_name]
    
    def get_metrics_for_table(self, table_name: str) -> List[Metric]:
        """Get all metrics that involve a specific table"""
        return [metric for metric in self.metrics if table_name in metric.tables]

class EmbeddingVector(BaseModel):
    """Vector embedding with metadata"""
    vector: List[float]
    dimension: int
    element_type: str  # "table", "column", "metric"
    element_id: str
    metadata: Dict[str, Any] = {}

class TextFeatures(BaseModel):
    """Text-based features for embedding"""
    name: str
    description: str
    context: Optional[str] = None  # Additional context like table name
    
class StatisticalFeatures(BaseModel):
    """Statistical features for embedding"""
    cardinality: int
    null_percentage: float
    data_type: DataType
    min_value: Optional[Union[int, float]] = None
    max_value: Optional[Union[int, float]] = None
    avg_length: Optional[float] = None
    unique_ratio: Optional[float] = None  # cardinality / row_count

class GraphFeatures(BaseModel):
    """Graph-based features for embedding"""
    node_id: str
    node_type: str  # "table", "column"
    connections: List[str] = []  # Connected node IDs
    centrality_score: Optional[float] = None
    clustering_coefficient: Optional[float] = None

class HybridFeatures(BaseModel):
    """Combined features for hybrid embedding"""
    text_features: TextFeatures
    statistical_features: Optional[StatisticalFeatures] = None
    graph_features: Optional[GraphFeatures] = None

class RetrievalQuery(BaseModel):
    """Query for retrieving relevant schema elements"""
    question: str
    top_k: int = Field(default=10, ge=1, le=100)
    element_types: List[str] = Field(default=["table", "column", "metric"])
    filters: Optional[Dict[str, Any]] = None

class RetrievalResult(BaseModel):
    """Result from schema element retrieval"""
    element_type: str
    element_id: str
    element_name: str
    description: str
    similarity_score: float
    metadata: Dict[str, Any] = {}

class RetrievalResponse(BaseModel):
    """Complete response from retrieval API"""
    query: str
    results: List[RetrievalResult]
    total_results: int
    processing_time_ms: float






