import json
import time
import numpy as np
from typing import List, Dict, Tuple, Optional, Set
from pathlib import Path
import pandas as pd
from dataclasses import dataclass
import matplotlib.pyplot as plt
import seaborn as sns

from src.models.schema_models import RetrievalQuery, RetrievalResult
from src.services.retrieval_service import SchemaAwareRetrievalService
from src.core.text_encoder import TextEncoder
from src.core.embedding_generator import HybridEmbeddingGenerator

@dataclass
class EvaluationQuery:
    """Test query with ground truth"""
    question: str
    relevant_elements: Set[str]  # Set of relevant element IDs
    element_types: List[str] = None
    difficulty: str = "medium"  # easy, medium, hard
    category: str = "general"  # general, relationship, aggregation, etc.

@dataclass
class EvaluationResult:
    """Results from evaluation"""
    query: str
    precision_at_k: Dict[int, float]
    recall_at_k: Dict[int, float]
    f1_at_k: Dict[int, float]
    mrr: float  # Mean Reciprocal Rank
    ndcg_at_k: Dict[int, float]  # Normalized Discounted Cumulative Gain
    response_time_ms: float
    retrieved_elements: List[str]

class EvaluationSuite:
    """Comprehensive evaluation suite for the retrieval system"""
    
    def __init__(self, retrieval_service: SchemaAwareRetrievalService):
        """
        Initialize evaluation suite
        
        Args:
            retrieval_service: The retrieval service to evaluate
        """
        self.retrieval_service = retrieval_service
        self.test_queries = self._create_test_queries()
        self.results_cache = {}
    
    def _create_test_queries(self) -> List[EvaluationQuery]:
        """Create comprehensive test queries with ground truth"""
        queries = [
            # Customer-related queries
            EvaluationQuery(
                question="Show me customer information and demographics",
                relevant_elements={"customers", "customers.customer_id", "customers.first_name", 
                                 "customers.last_name", "customers.age", "customers.city", "customers.country"},
                category="customer",
                difficulty="easy"
            ),
            EvaluationQuery(
                question="Find customer email addresses for marketing campaigns",
                relevant_elements={"customers.email", "customers", "marketing_campaigns", "campaign_roi"},
                category="customer",
                difficulty="medium"
            ),
            
            # Product-related queries
            EvaluationQuery(
                question="What products do we sell and their pricing information?",
                relevant_elements={"products", "products.product_name", "products.price", 
                                 "products.category", "products.subcategory"},
                category="product",
                difficulty="easy"
            ),
            EvaluationQuery(
                question="Show me product margins and profitability",
                relevant_elements={"products.price", "products.cost", "product_margin", "products"},
                category="product",
                difficulty="medium"
            ),
            
            # Order-related queries
            EvaluationQuery(
                question="Display order history and transaction details",
                relevant_elements={"orders", "orders.order_id", "orders.order_date", 
                                 "orders.total_amount", "orders.status"},
                category="order",
                difficulty="easy"
            ),
            EvaluationQuery(
                question="Find orders with their items and quantities",
                relevant_elements={"orders", "order_items", "orders.order_id", "order_items.order_id",
                                 "order_items.quantity", "order_items.product_id"},
                category="relationship",
                difficulty="medium"
            ),
            
            # Relationship queries
            EvaluationQuery(
                question="Which customers have placed multiple orders?",
                relevant_elements={"customers", "orders", "customers.customer_id", "orders.customer_id",
                                 "repeat_purchase_rate"},
                category="relationship",
                difficulty="hard"
            ),
            EvaluationQuery(
                question="Connect products to their sales performance",
                relevant_elements={"products", "order_items", "products.product_id", "order_items.product_id",
                                 "order_items.quantity", "orders"},
                category="relationship",
                difficulty="hard"
            ),
            
            # Metric queries
            EvaluationQuery(
                question="Calculate customer lifetime value",
                relevant_elements={"customer_lifetime_value", "customers", "orders", "orders.total_amount"},
                category="metric",
                difficulty="medium"
            ),
            EvaluationQuery(
                question="Show me average order value trends",
                relevant_elements={"average_order_value", "orders", "orders.total_amount"},
                category="metric",
                difficulty="medium"
            ),
            EvaluationQuery(
                question="What is the repeat purchase rate?",
                relevant_elements={"repeat_purchase_rate", "customers", "orders"},
                category="metric",
                difficulty="medium"
            ),
            
            # Marketing queries
            EvaluationQuery(
                question="Analyze marketing campaign performance and ROI",
                relevant_elements={"marketing_campaigns", "campaign_roi", "marketing_campaigns.conversion_rate",
                                 "marketing_campaigns.budget"},
                category="marketing",
                difficulty="medium"
            ),
            
            # Complex analytical queries
            EvaluationQuery(
                question="Find low performing products with poor repeat purchase rates",
                relevant_elements={"products", "repeat_purchase_rate", "order_items", "products.product_id",
                                 "order_items.product_id", "customer_lifetime_value"},
                category="complex",
                difficulty="hard"
            ),
            EvaluationQuery(
                question="Identify high-value customers in specific geographic regions",
                relevant_elements={"customers", "customers.city", "customers.country", "customer_lifetime_value",
                                 "orders", "orders.total_amount"},
                category="complex",
                difficulty="hard"
            ),
            
            # Data quality queries
            EvaluationQuery(
                question="Show me columns with missing data or null values",
                relevant_elements={"customers.age", "customers.city", "customers.country", 
                                 "order_items.discount_amount"},
                category="data_quality",
                difficulty="medium"
            )
        ]
        
        return queries
    
    def evaluate_query(self, eval_query: EvaluationQuery, k_values: List[int] = [1, 3, 5, 10]) -> EvaluationResult:
        """
        Evaluate a single query
        
        Args:
            eval_query: Query to evaluate
            k_values: List of k values for precision@k and recall@k
            
        Returns:
            Evaluation results
        """
        # Create retrieval query
        query = RetrievalQuery(
            question=eval_query.question,
            top_k=max(k_values),
            element_types=eval_query.element_types or ["table", "column", "metric"]
        )
        
        # Measure response time
        start_time = time.time()
        response = self.retrieval_service.retrieve(query)
        response_time = (time.time() - start_time) * 1000
        
        # Extract retrieved element IDs
        retrieved_elements = [result.element_id for result in response.results]
        
        # Calculate metrics
        precision_at_k = {}
        recall_at_k = {}
        f1_at_k = {}
        ndcg_at_k = {}
        
        for k in k_values:
            retrieved_k = set(retrieved_elements[:k])
            relevant_set = eval_query.relevant_elements
            
            # Precision@K
            if len(retrieved_k) > 0:
                precision_at_k[k] = len(retrieved_k.intersection(relevant_set)) / len(retrieved_k)
            else:
                precision_at_k[k] = 0.0
            
            # Recall@K
            if len(relevant_set) > 0:
                recall_at_k[k] = len(retrieved_k.intersection(relevant_set)) / len(relevant_set)
            else:
                recall_at_k[k] = 0.0
            
            # F1@K
            if precision_at_k[k] + recall_at_k[k] > 0:
                f1_at_k[k] = 2 * (precision_at_k[k] * recall_at_k[k]) / (precision_at_k[k] + recall_at_k[k])
            else:
                f1_at_k[k] = 0.0
            
            # NDCG@K
            ndcg_at_k[k] = self._calculate_ndcg(retrieved_elements[:k], eval_query.relevant_elements)
        
        # Mean Reciprocal Rank
        mrr = self._calculate_mrr(retrieved_elements, eval_query.relevant_elements)
        
        return EvaluationResult(
            query=eval_query.question,
            precision_at_k=precision_at_k,
            recall_at_k=recall_at_k,
            f1_at_k=f1_at_k,
            mrr=mrr,
            ndcg_at_k=ndcg_at_k,
            response_time_ms=response_time,
            retrieved_elements=retrieved_elements
        )
    
    def _calculate_mrr(self, retrieved_elements: List[str], relevant_elements: Set[str]) -> float:
        """Calculate Mean Reciprocal Rank"""
        for i, element in enumerate(retrieved_elements):
            if element in relevant_elements:
                return 1.0 / (i + 1)
        return 0.0
    
    def _calculate_ndcg(self, retrieved_elements: List[str], relevant_elements: Set[str]) -> float:
        """Calculate Normalized Discounted Cumulative Gain"""
        if not retrieved_elements:
            return 0.0
        
        # Binary relevance (1 if relevant, 0 if not)
        relevance_scores = [1 if elem in relevant_elements else 0 for elem in retrieved_elements]
        
        # DCG calculation
        dcg = relevance_scores[0]
        for i in range(1, len(relevance_scores)):
            dcg += relevance_scores[i] / np.log2(i + 1)
        
        # IDCG calculation (ideal ranking)
        ideal_scores = sorted([1] * len(relevant_elements) + [0] * (len(retrieved_elements) - len(relevant_elements)), reverse=True)
        idcg = ideal_scores[0] if ideal_scores else 0
        for i in range(1, len(ideal_scores)):
            idcg += ideal_scores[i] / np.log2(i + 1)
        
        return dcg / idcg if idcg > 0 else 0.0
    
    def run_full_evaluation(self, k_values: List[int] = [1, 3, 5, 10]) -> Dict:
        """
        Run evaluation on all test queries
        
        Args:
            k_values: List of k values for evaluation metrics
            
        Returns:
            Comprehensive evaluation results
        """
        print("Running comprehensive evaluation...")
        
        all_results = []
        category_results = {}
        difficulty_results = {}
        
        for i, eval_query in enumerate(self.test_queries):
            print(f"Evaluating query {i+1}/{len(self.test_queries)}: {eval_query.question[:50]}...")
            
            result = self.evaluate_query(eval_query, k_values)
            all_results.append(result)
            
            # Group by category
            if eval_query.category not in category_results:
                category_results[eval_query.category] = []
            category_results[eval_query.category].append(result)
            
            # Group by difficulty
            if eval_query.difficulty not in difficulty_results:
                difficulty_results[eval_query.difficulty] = []
            difficulty_results[eval_query.difficulty].append(result)
        
        # Calculate aggregate metrics
        aggregate_metrics = self._calculate_aggregate_metrics(all_results, k_values)
        category_metrics = {cat: self._calculate_aggregate_metrics(results, k_values) 
                          for cat, results in category_results.items()}
        difficulty_metrics = {diff: self._calculate_aggregate_metrics(results, k_values) 
                            for diff, results in difficulty_results.items()}
        
        return {
            'overall_metrics': aggregate_metrics,
            'category_metrics': category_metrics,
            'difficulty_metrics': difficulty_metrics,
            'individual_results': all_results,
            'query_count': len(self.test_queries)
        }
    
    def _calculate_aggregate_metrics(self, results: List[EvaluationResult], k_values: List[int]) -> Dict:
        """Calculate aggregate metrics across multiple results"""
        if not results:
            return {}
        
        aggregate = {
            'precision_at_k': {},
            'recall_at_k': {},
            'f1_at_k': {},
            'ndcg_at_k': {},
            'mrr': np.mean([r.mrr for r in results]),
            'avg_response_time_ms': np.mean([r.response_time_ms for r in results])
        }
        
        for k in k_values:
            aggregate['precision_at_k'][k] = np.mean([r.precision_at_k[k] for r in results])
            aggregate['recall_at_k'][k] = np.mean([r.recall_at_k[k] for r in results])
            aggregate['f1_at_k'][k] = np.mean([r.f1_at_k[k] for r in results])
            aggregate['ndcg_at_k'][k] = np.mean([r.ndcg_at_k[k] for r in results])
        
        return aggregate
    
    def run_ablation_study(self) -> Dict:
        """
        Run ablation study comparing different embedding approaches
        
        Returns:
            Comparison results between different approaches
        """
        print("Running ablation study...")
        
        # Test different embedding configurations
        configurations = [
            {"name": "Text Only", "text_weight": 1.0, "stats_weight": 0.0, "graph_weight": 0.0},
            {"name": "Text + Stats", "text_weight": 0.7, "stats_weight": 0.3, "graph_weight": 0.0},
            {"name": "Text + Graph", "text_weight": 0.7, "stats_weight": 0.0, "graph_weight": 0.3},
            {"name": "Full Hybrid", "text_weight": 0.5, "stats_weight": 0.3, "graph_weight": 0.2},
        ]
        
        ablation_results = {}
        
        for config in configurations:
            print(f"Testing configuration: {config['name']}")
            
            # Update embedding weights
            original_weights = self.retrieval_service.embedding_generator.combination_weights.copy()
            self.retrieval_service.embedding_generator.update_combination_weights({
                'text': config['text_weight'],
                'stats': config['stats_weight'],
                'graph': config['graph_weight']
            })
            
            # Run evaluation
            results = self.run_full_evaluation()
            ablation_results[config['name']] = results['overall_metrics']
            
            # Restore original weights
            self.retrieval_service.embedding_generator.combination_weights = original_weights
        
        return ablation_results
    
    def generate_evaluation_report(self, results: Dict, output_path: str = "evaluation_report.json"):
        """
        Generate comprehensive evaluation report
        
        Args:
            results: Evaluation results
            output_path: Path to save the report
        """
        report = {
            'evaluation_summary': {
                'total_queries': results['query_count'],
                'evaluation_date': time.strftime('%Y-%m-%d %H:%M:%S'),
                'system_configuration': self.retrieval_service.get_service_statistics()
            },
            'performance_metrics': results['overall_metrics'],
            'category_breakdown': results['category_metrics'],
            'difficulty_breakdown': results['difficulty_metrics']
        }
        
        # Add top performing queries
        individual_results = results['individual_results']
        individual_results.sort(key=lambda x: x.f1_at_k[5], reverse=True)
        
        report['top_performing_queries'] = [
            {
                'query': r.query,
                'f1_at_5': r.f1_at_k[5],
                'precision_at_5': r.precision_at_k[5],
                'recall_at_5': r.recall_at_k[5],
                'response_time_ms': r.response_time_ms
            }
            for r in individual_results[:5]
        ]
        
        report['worst_performing_queries'] = [
            {
                'query': r.query,
                'f1_at_5': r.f1_at_k[5],
                'precision_at_5': r.precision_at_k[5],
                'recall_at_5': r.recall_at_k[5],
                'response_time_ms': r.response_time_ms
            }
            for r in individual_results[-5:]
        ]
        
        # Save report
        with open(output_path, 'w') as f:
            json.dump(report, f, indent=2, default=str)
        
        print(f"Evaluation report saved to {output_path}")
        return report
    
    def create_visualizations(self, results: Dict, output_dir: str = "evaluation_plots"):
        """
        Create visualization plots for evaluation results
        
        Args:
            results: Evaluation results
            output_dir: Directory to save plots
        """
        output_path = Path(output_dir)
        output_path.mkdir(exist_ok=True)
        
        # Set style
        plt.style.use('seaborn-v0_8')
        
        # 1. Precision/Recall curves by K
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6))
        
        k_values = list(results['overall_metrics']['precision_at_k'].keys())
        precision_values = list(results['overall_metrics']['precision_at_k'].values())
        recall_values = list(results['overall_metrics']['recall_at_k'].values())
        
        ax1.plot(k_values, precision_values, marker='o', label='Precision@K')
        ax1.plot(k_values, recall_values, marker='s', label='Recall@K')
        ax1.set_xlabel('K')
        ax1.set_ylabel('Score')
        ax1.set_title('Precision and Recall by K')
        ax1.legend()
        ax1.grid(True)
        
        # 2. F1 scores by category
        categories = list(results['category_metrics'].keys())
        f1_scores = [results['category_metrics'][cat]['f1_at_k'][5] for cat in categories]
        
        ax2.bar(categories, f1_scores)
        ax2.set_xlabel('Category')
        ax2.set_ylabel('F1@5 Score')
        ax2.set_title('F1@5 Scores by Query Category')
        ax2.tick_params(axis='x', rotation=45)
        
        plt.tight_layout()
        plt.savefig(output_path / 'precision_recall_analysis.png', dpi=300, bbox_inches='tight')
        plt.close()
        
        # 3. Response time distribution
        response_times = [r.response_time_ms for r in results['individual_results']]
        
        plt.figure(figsize=(10, 6))
        plt.hist(response_times, bins=20, alpha=0.7, edgecolor='black')
        plt.xlabel('Response Time (ms)')
        plt.ylabel('Frequency')
        plt.title('Response Time Distribution')
        plt.axvline(np.mean(response_times), color='red', linestyle='--', label=f'Mean: {np.mean(response_times):.1f}ms')
        plt.legend()
        plt.grid(True, alpha=0.3)
        plt.savefig(output_path / 'response_time_distribution.png', dpi=300, bbox_inches='tight')
        plt.close()
        
        # 4. Performance heatmap by difficulty and category
        difficulty_levels = list(results['difficulty_metrics'].keys())
        categories = list(results['category_metrics'].keys())
        
        # Create matrix for heatmap
        heatmap_data = []
        for difficulty in difficulty_levels:
            row = []
            for category in categories:
                # Find queries matching both difficulty and category
                matching_queries = [
                    r for r in results['individual_results'] 
                    if any(q.difficulty == difficulty and q.category == category 
                          for q in self.test_queries if q.question == r.query)
                ]
                if matching_queries:
                    avg_f1 = np.mean([r.f1_at_k[5] for r in matching_queries])
                    row.append(avg_f1)
                else:
                    row.append(0)
            heatmap_data.append(row)
        
        plt.figure(figsize=(12, 8))
        sns.heatmap(heatmap_data, 
                   xticklabels=categories, 
                   yticklabels=difficulty_levels,
                   annot=True, 
                   fmt='.3f', 
                   cmap='YlOrRd')
        plt.title('F1@5 Performance Heatmap (Difficulty vs Category)')
        plt.xlabel('Query Category')
        plt.ylabel('Difficulty Level')
        plt.tight_layout()
        plt.savefig(output_path / 'performance_heatmap.png', dpi=300, bbox_inches='tight')
        plt.close()
        
        print(f"Visualizations saved to {output_dir}/")

def run_comprehensive_evaluation(schema_path: str, data_path: str) -> Dict:
    """
    Run comprehensive evaluation of the retrieval system
    
    Args:
        schema_path: Path to schema definition
        data_path: Path to sample data
        
    Returns:
        Complete evaluation results
    """
    # Initialize retrieval service
    retrieval_service = SchemaAwareRetrievalService(schema_path, data_path)
    retrieval_service.initialize()
    
    # Create evaluation suite
    eval_suite = EvaluationSuite(retrieval_service)
    
    # Run full evaluation
    results = eval_suite.run_full_evaluation()
    
    # Run ablation study
    ablation_results = eval_suite.run_ablation_study()
    results['ablation_study'] = ablation_results
    
    # Generate report and visualizations
    eval_suite.generate_evaluation_report(results)
    eval_suite.create_visualizations(results)
    
    return results






