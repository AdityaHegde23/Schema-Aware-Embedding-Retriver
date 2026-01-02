import numpy as np
import networkx as nx
from typing import List, Dict, Optional, Tuple
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.preprocessing import StandardScaler

from src.models.schema_models import GraphFeatures, Relationship, SchemaMetadata

class GraphEncoder:
    """Graph-based encoder for schema relationships"""
    
    def __init__(self, embedding_dim: int = 64, normalize: bool = True):
        """
        Initialize graph encoder
        
        Args:
            embedding_dim: Dimension of output embeddings
            normalize: Whether to normalize features
        """
        self.embedding_dim = embedding_dim
        self.normalize = normalize
        self.scaler = StandardScaler() if normalize else None
        self.is_fitted = False
        self.graph = None
        self.node_to_idx = {}
        self.idx_to_node = {}
    
    def build_schema_graph(self, schema_metadata: SchemaMetadata) -> nx.Graph:
        """
        Build NetworkX graph from schema metadata
        
        Args:
            schema_metadata: Schema metadata containing tables and relationships
            
        Returns:
            NetworkX graph representing schema structure
        """
        G = nx.Graph()
        
        # Add table nodes
        for table_name, table_meta in schema_metadata.tables.items():
            G.add_node(table_name, 
                      type='table', 
                      description=table_meta.description,
                      column_count=len(table_meta.columns))
        
        # Add column nodes
        for table_name, table_meta in schema_metadata.tables.items():
            for column_name, column_meta in table_meta.columns.items():
                node_id = f"{table_name}.{column_name}"
                G.add_node(node_id,
                          type='column',
                          description=column_meta.description,
                          data_type=column_meta.type.value,
                          is_primary_key=column_meta.is_primary_key,
                          is_foreign_key=column_meta.is_foreign_key,
                          cardinality=column_meta.cardinality)
                
                # Connect column to its table
                G.add_edge(node_id, table_name, relation_type='belongs_to')
        
        # Add metric nodes
        for metric in schema_metadata.metrics:
            G.add_node(metric.name,
                      type='metric',
                      description=metric.description,
                      metric_type=metric.type.value)
            
            # Connect metrics to tables they use
            for table_name in metric.tables:
                if table_name in G.nodes:
                    G.add_edge(metric.name, table_name, relation_type='uses')
        
        # Add relationship edges
        for rel in schema_metadata.relationships:
            from_node = f"{rel.from_table}.{rel.from_column}"
            to_node = f"{rel.to_table}.{rel.to_column}"
            
            if from_node in G.nodes and to_node in G.nodes:
                G.add_edge(from_node, to_node, 
                          relation_type='foreign_key',
                          relationship_type=rel.relationship_type.value)
        
        self.graph = G
        self._build_node_mappings()
        return G
    
    def _build_node_mappings(self):
        """Build mappings between nodes and indices"""
        nodes = list(self.graph.nodes())
        self.node_to_idx = {node: idx for idx, node in enumerate(nodes)}
        self.idx_to_node = {idx: node for idx, node in enumerate(nodes)}
    
    def _compute_centrality_features(self) -> Dict[str, float]:
        """
        Compute various centrality measures for all nodes
        
        Returns:
            Dictionary mapping node IDs to centrality scores
        """
        if not self.graph:
            return {}
        
        # Degree centrality
        degree_centrality = nx.degree_centrality(self.graph)
        
        # Betweenness centrality
        betweenness_centrality = nx.betweenness_centrality(self.graph)
        
        # Closeness centrality
        closeness_centrality = nx.closeness_centrality(self.graph)
        
        # Eigenvector centrality (if graph is connected)
        try:
            eigenvector_centrality = nx.eigenvector_centrality(self.graph, max_iter=1000)
        except:
            eigenvector_centrality = {node: 0.0 for node in self.graph.nodes()}
        
        # PageRank
        pagerank = nx.pagerank(self.graph)
        
        # Combine centrality measures
        centrality_features = {}
        for node in self.graph.nodes():
            centrality_features[node] = {
                'degree': degree_centrality.get(node, 0),
                'betweenness': betweenness_centrality.get(node, 0),
                'closeness': closeness_centrality.get(node, 0),
                'eigenvector': eigenvector_centrality.get(node, 0),
                'pagerank': pagerank.get(node, 0)
            }
        
        return centrality_features
    
    def _compute_structural_features(self, node_id: str) -> np.ndarray:
        """
        Compute structural features for a specific node
        
        Args:
            node_id: Node identifier
            
        Returns:
            Structural features vector
        """
        if not self.graph or node_id not in self.graph.nodes:
            return np.zeros(10)
        
        features = []
        
        # Basic degree features
        degree = self.graph.degree(node_id)
        features.append(degree)
        features.append(np.log10(max(1, degree)))
        
        # Neighbor type distribution
        neighbors = list(self.graph.neighbors(node_id))
        neighbor_types = [self.graph.nodes[n].get('type', 'unknown') for n in neighbors]
        
        type_counts = {'table': 0, 'column': 0, 'metric': 0}
        for ntype in neighbor_types:
            if ntype in type_counts:
                type_counts[ntype] += 1
        
        features.extend([type_counts['table'], type_counts['column'], type_counts['metric']])
        
        # Clustering coefficient
        clustering = nx.clustering(self.graph, node_id)
        features.append(clustering)
        
        # Distance to important nodes (tables with many connections)
        table_nodes = [n for n in self.graph.nodes() if self.graph.nodes[n].get('type') == 'table']
        if table_nodes:
            # Find most connected table
            table_degrees = [(n, self.graph.degree(n)) for n in table_nodes]
            most_connected_table = max(table_degrees, key=lambda x: x[1])[0]
            
            try:
                distance_to_hub = nx.shortest_path_length(self.graph, node_id, most_connected_table)
            except nx.NetworkXNoPath:
                distance_to_hub = float('inf')
            
            features.append(min(distance_to_hub, 10))  # Cap at 10
        else:
            features.append(0)
        
        # Node attribute features
        node_attrs = self.graph.nodes[node_id]
        node_type = node_attrs.get('type', 'unknown')
        
        # One-hot encode node type
        type_encoding = {'table': [1, 0, 0], 'column': [0, 1, 0], 'metric': [0, 0, 1]}
        features.extend(type_encoding.get(node_type, [0, 0, 0]))
        
        return np.array(features[:10])  # Ensure fixed size
    
    def encode_graph_features(self, graph_features: GraphFeatures) -> np.ndarray:
        """
        Encode graph features into embedding vector
        
        Args:
            graph_features: Graph features to encode
            
        Returns:
            Graph embedding vector
        """
        if not self.graph:
            return np.zeros(self.embedding_dim)
        
        node_id = graph_features.node_id
        
        # Structural features
        structural_features = self._compute_structural_features(node_id)
        
        # Centrality features
        centrality_data = self._compute_centrality_features()
        if node_id in centrality_data:
            centrality_features = np.array(list(centrality_data[node_id].values()))
        else:
            centrality_features = np.zeros(5)
        
        # Connection pattern features
        connection_features = self._encode_connection_patterns(graph_features)
        
        # Combine all features
        all_features = np.concatenate([
            structural_features,
            centrality_features,
            connection_features
        ])
        
        # Pad or truncate to desired dimension
        if len(all_features) < self.embedding_dim:
            padding = np.zeros(self.embedding_dim - len(all_features))
            all_features = np.concatenate([all_features, padding])
        elif len(all_features) > self.embedding_dim:
            all_features = all_features[:self.embedding_dim]
        
        return all_features
    
    def _encode_connection_patterns(self, graph_features: GraphFeatures) -> np.ndarray:
        """
        Encode connection patterns for a node
        
        Args:
            graph_features: Graph features
            
        Returns:
            Connection pattern features
        """
        features = []
        
        # Number of connections
        num_connections = len(graph_features.connections)
        features.append(num_connections)
        features.append(np.log10(max(1, num_connections)))
        
        # Connection diversity (types of connected nodes)
        if self.graph and graph_features.node_id in self.graph.nodes:
            connected_types = set()
            for conn in graph_features.connections:
                if conn in self.graph.nodes:
                    node_type = self.graph.nodes[conn].get('type', 'unknown')
                    connected_types.add(node_type)
            
            diversity = len(connected_types)
            features.append(diversity)
        else:
            features.append(0)
        
        # Centrality scores if available
        if hasattr(graph_features, 'centrality_score') and graph_features.centrality_score is not None:
            features.append(graph_features.centrality_score)
        else:
            features.append(0)
        
        # Clustering coefficient if available
        if hasattr(graph_features, 'clustering_coefficient') and graph_features.clustering_coefficient is not None:
            features.append(graph_features.clustering_coefficient)
        else:
            features.append(0)
        
        return np.array(features)
    
    def encode_batch(self, graph_features_list: List[GraphFeatures]) -> np.ndarray:
        """
        Encode multiple graph features in batch
        
        Args:
            graph_features_list: List of graph features
            
        Returns:
            Matrix of graph embeddings
        """
        embeddings = []
        for features in graph_features_list:
            embedding = self.encode_graph_features(features)
            embeddings.append(embedding)
        
        embeddings_matrix = np.vstack(embeddings)
        
        # Normalize if requested
        if self.normalize:
            if not self.is_fitted:
                self.scaler.fit(embeddings_matrix)
                self.is_fitted = True
            embeddings_matrix = self.scaler.transform(embeddings_matrix)
        
        return embeddings_matrix
    
    def get_embedding_dimension(self) -> int:
        """Get the dimension of embeddings produced by this encoder"""
        return self.embedding_dim
    
    def get_graph_statistics(self) -> Dict:
        """Get statistics about the schema graph"""
        if not self.graph:
            return {}
        
        stats = {
            'num_nodes': self.graph.number_of_nodes(),
            'num_edges': self.graph.number_of_edges(),
            'density': nx.density(self.graph),
            'is_connected': nx.is_connected(self.graph),
            'num_components': nx.number_connected_components(self.graph)
        }
        
        # Node type distribution
        node_types = {}
        for node in self.graph.nodes():
            node_type = self.graph.nodes[node].get('type', 'unknown')
            node_types[node_type] = node_types.get(node_type, 0) + 1
        
        stats['node_types'] = node_types
        
        return stats

class GNNEncoder(nn.Module):
    """Graph Neural Network encoder using PyTorch"""
    
    def __init__(self, input_dim: int, hidden_dim: int, output_dim: int, num_layers: int = 2):
        """
        Initialize GNN encoder
        
        Args:
            input_dim: Input feature dimension
            hidden_dim: Hidden layer dimension
            output_dim: Output embedding dimension
            num_layers: Number of GNN layers
        """
        super(GNNEncoder, self).__init__()
        
        self.num_layers = num_layers
        self.layers = nn.ModuleList()
        
        # Input layer
        self.layers.append(nn.Linear(input_dim, hidden_dim))
        
        # Hidden layers
        for _ in range(num_layers - 2):
            self.layers.append(nn.Linear(hidden_dim, hidden_dim))
        
        # Output layer
        self.layers.append(nn.Linear(hidden_dim, output_dim))
        
        self.dropout = nn.Dropout(0.1)
        self.activation = nn.ReLU()
    
    def forward(self, node_features: torch.Tensor, adjacency_matrix: torch.Tensor) -> torch.Tensor:
        """
        Forward pass through GNN
        
        Args:
            node_features: Node feature matrix [num_nodes, input_dim]
            adjacency_matrix: Adjacency matrix [num_nodes, num_nodes]
            
        Returns:
            Node embeddings [num_nodes, output_dim]
        """
        x = node_features
        
        for i, layer in enumerate(self.layers):
            # Graph convolution: aggregate neighbor features
            x = torch.mm(adjacency_matrix, x)
            
            # Apply linear transformation
            x = layer(x)
            
            # Apply activation (except for last layer)
            if i < len(self.layers) - 1:
                x = self.activation(x)
                x = self.dropout(x)
        
        return x






