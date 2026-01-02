import json
import pandas as pd
from typing import Dict, List, Optional
from pathlib import Path

from src.models.schema_models import (
    SchemaMetadata, TableMetadata, ColumnMetadata, Relationship, Metric,
    DataType, RelationshipType, MetricType, HybridFeatures, TextFeatures,
    StatisticalFeatures, GraphFeatures
)

class SchemaParser:
    """Parser for schema definitions and sample data"""
    
    def __init__(self, schema_path: str, data_path: str):
        self.schema_path = Path(schema_path)
        self.data_path = Path(data_path)
        self.schema_metadata: Optional[SchemaMetadata] = None
        self.sample_data: Dict[str, pd.DataFrame] = {}
    
    def load_schema(self) -> SchemaMetadata:
        """Load schema definition from JSON file"""
        with open(self.schema_path, 'r') as f:
            schema_dict = json.load(f)
        
        # Parse tables
        tables = {}
        for table_name, table_data in schema_dict['tables'].items():
            columns = {}
            for col_name, col_data in table_data['columns'].items():
                columns[col_name] = ColumnMetadata(
                    name=col_name,
                    type=DataType(col_data['type']),
                    description=col_data['description'],
                    is_primary_key=col_data.get('is_primary_key', False),
                    is_foreign_key=col_data.get('is_foreign_key', False),
                    is_unique=col_data.get('is_unique', False),
                    references=col_data.get('references'),
                    cardinality=col_data.get('cardinality', 1),
                    null_percentage=col_data.get('null_percentage', 0.0),
                    min_value=col_data.get('min_value'),
                    max_value=col_data.get('max_value'),
                    avg_length=col_data.get('avg_length'),
                    values=col_data.get('values')
                )
            
            tables[table_name] = TableMetadata(
                name=table_name,
                description=table_data['description'],
                columns=columns
            )
        
        # Parse relationships
        relationships = []
        for rel_data in schema_dict['relationships']:
            relationships.append(Relationship(
                from_table=rel_data['from_table'],
                from_column=rel_data['from_column'],
                to_table=rel_data['to_table'],
                to_column=rel_data['to_column'],
                relationship_type=RelationshipType(rel_data['relationship_type']),
                description=rel_data['description']
            ))
        
        # Parse metrics
        metrics = []
        for metric_data in schema_dict['metrics']:
            metrics.append(Metric(
                name=metric_data['name'],
                description=metric_data['description'],
                calculation=metric_data['calculation'],
                tables=metric_data['tables'],
                type=MetricType(metric_data['type'])
            ))
        
        self.schema_metadata = SchemaMetadata(
            tables=tables,
            relationships=relationships,
            metrics=metrics
        )
        
        return self.schema_metadata
    
    def load_sample_data(self) -> Dict[str, pd.DataFrame]:
        """Load sample data for all tables"""
        if not self.schema_metadata:
            raise ValueError("Schema must be loaded before sample data")
        
        for table_name in self.schema_metadata.tables.keys():
            csv_path = self.data_path / f"{table_name}.csv"
            if csv_path.exists():
                self.sample_data[table_name] = pd.read_csv(csv_path)
                # Update row count in metadata
                self.schema_metadata.tables[table_name].row_count = len(self.sample_data[table_name])
        
        return self.sample_data
    
    def get_table_features(self, table_name: str) -> HybridFeatures:
        """Extract hybrid features for a table"""
        if not self.schema_metadata:
            raise ValueError("Schema not loaded")
        
        table_meta = self.schema_metadata.tables[table_name]
        
        # Text features
        text_features = TextFeatures(
            name=table_name,
            description=table_meta.description,
            context=f"Table with {len(table_meta.columns)} columns"
        )
        
        # Graph features
        relationships = self.schema_metadata.get_table_relationships(table_name)
        connections = []
        for rel in relationships:
            if rel.from_table == table_name:
                connections.append(rel.to_table)
            else:
                connections.append(rel.from_table)
        
        graph_features = GraphFeatures(
            node_id=table_name,
            node_type="table",
            connections=list(set(connections))
        )
        
        return HybridFeatures(
            text_features=text_features,
            graph_features=graph_features
        )
    
    def get_column_features(self, table_name: str, column_name: str) -> HybridFeatures:
        """Extract hybrid features for a column"""
        if not self.schema_metadata:
            raise ValueError("Schema not loaded")
        
        table_meta = self.schema_metadata.tables[table_name]
        col_meta = table_meta.columns[column_name]
        
        # Text features
        context = f"Column in {table_name} table"
        if col_meta.is_primary_key:
            context += " (Primary Key)"
        if col_meta.is_foreign_key:
            context += f" (Foreign Key -> {col_meta.references})"
        
        text_features = TextFeatures(
            name=column_name,
            description=col_meta.description,
            context=context
        )
        
        # Statistical features
        unique_ratio = None
        if table_meta.row_count and table_meta.row_count > 0:
            unique_ratio = col_meta.cardinality / table_meta.row_count
        
        statistical_features = StatisticalFeatures(
            cardinality=col_meta.cardinality,
            null_percentage=col_meta.null_percentage,
            data_type=col_meta.type,
            min_value=col_meta.min_value if isinstance(col_meta.min_value, (int, float)) else None,
            max_value=col_meta.max_value if isinstance(col_meta.max_value, (int, float)) else None,
            avg_length=col_meta.avg_length,
            unique_ratio=unique_ratio
        )
        
        # Graph features
        connections = []
        if col_meta.is_foreign_key and col_meta.references:
            connections.append(col_meta.references)
        
        # Find columns that reference this column
        for table in self.schema_metadata.tables.values():
            for col in table.columns.values():
                if col.references == f"{table_name}.{column_name}":
                    connections.append(f"{table.name}.{col.name}")
        
        graph_features = GraphFeatures(
            node_id=f"{table_name}.{column_name}",
            node_type="column",
            connections=connections
        )
        
        return HybridFeatures(
            text_features=text_features,
            statistical_features=statistical_features,
            graph_features=graph_features
        )
    
    def get_metric_features(self, metric_name: str) -> HybridFeatures:
        """Extract hybrid features for a metric"""
        if not self.schema_metadata:
            raise ValueError("Schema not loaded")
        
        metric = next((m for m in self.schema_metadata.metrics if m.name == metric_name), None)
        if not metric:
            raise ValueError(f"Metric {metric_name} not found")
        
        # Text features
        context = f"Business metric involving tables: {', '.join(metric.tables)}"
        text_features = TextFeatures(
            name=metric_name,
            description=metric.description,
            context=context
        )
        
        # Graph features (metrics connect to tables they use)
        graph_features = GraphFeatures(
            node_id=metric_name,
            node_type="metric",
            connections=metric.tables
        )
        
        return HybridFeatures(
            text_features=text_features,
            graph_features=graph_features
        )
    
    def get_all_elements(self) -> List[Dict]:
        """Get all schema elements with their features"""
        if not self.schema_metadata:
            raise ValueError("Schema not loaded")
        
        elements = []
        
        # Add tables
        for table_name in self.schema_metadata.tables.keys():
            features = self.get_table_features(table_name)
            elements.append({
                'type': 'table',
                'id': table_name,
                'name': table_name,
                'features': features
            })
        
        # Add columns
        for table_name, table_meta in self.schema_metadata.tables.items():
            for column_name in table_meta.columns.keys():
                features = self.get_column_features(table_name, column_name)
                elements.append({
                    'type': 'column',
                    'id': f"{table_name}.{column_name}",
                    'name': column_name,
                    'features': features
                })
        
        # Add metrics
        for metric in self.schema_metadata.metrics:
            features = self.get_metric_features(metric.name)
            elements.append({
                'type': 'metric',
                'id': metric.name,
                'name': metric.name,
                'features': features
            })
        
        return elements
    
    def calculate_graph_metrics(self):
        """Calculate graph centrality and clustering metrics"""
        import networkx as nx
        
        if not self.schema_metadata:
            raise ValueError("Schema not loaded")
        
        # Build graph
        G = nx.Graph()
        
        # Add table nodes
        for table_name in self.schema_metadata.tables.keys():
            G.add_node(table_name, type='table')
        
        # Add column nodes
        for table_name, table_meta in self.schema_metadata.tables.items():
            for column_name in table_meta.columns.keys():
                node_id = f"{table_name}.{column_name}"
                G.add_node(node_id, type='column')
                # Connect column to its table
                G.add_edge(node_id, table_name)
        
        # Add relationship edges
        for rel in self.schema_metadata.relationships:
            from_node = f"{rel.from_table}.{rel.from_column}"
            to_node = f"{rel.to_table}.{rel.to_column}"
            G.add_edge(from_node, to_node)
        
        # Calculate centrality measures
        centrality = nx.degree_centrality(G)
        clustering = nx.clustering(G)
        
        return centrality, clustering
