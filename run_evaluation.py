#!/usr/bin/env python3
"""
Script to run comprehensive evaluation and ablation studies
"""

import sys
import logging
from pathlib import Path
import argparse

# Add src to path
sys.path.append(str(Path(__file__).parent))

from tests.evaluation_suite import run_comprehensive_evaluation
from src.services.retrieval_service import SchemaAwareRetrievalService
from tests.evaluation_suite import EvaluationSuite

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

def main():
    """Main evaluation script"""
    parser = argparse.ArgumentParser(description='Run Schema-Aware Embedding Retriever Evaluation')
    parser.add_argument('--schema-path', type=str, 
                       default='data/raw/schema_definition.json',
                       help='Path to schema definition file')
    parser.add_argument('--data-path', type=str,
                       default='data/raw',
                       help='Path to sample data directory')
    parser.add_argument('--output-dir', type=str,
                       default='evaluation_results',
                       help='Output directory for results')
    parser.add_argument('--skip-ablation', action='store_true',
                       help='Skip ablation study (faster evaluation)')
    parser.add_argument('--force-rebuild', action='store_true',
                       help='Force rebuilding embeddings and index')
    
    args = parser.parse_args()
    
    # Create output directory
    output_dir = Path(args.output_dir)
    output_dir.mkdir(exist_ok=True)
    
    logger.info("Starting Schema-Aware Embedding Retriever Evaluation")
    logger.info(f"Schema path: {args.schema_path}")
    logger.info(f"Data path: {args.data_path}")
    logger.info(f"Output directory: {args.output_dir}")
    
    try:
        # Initialize retrieval service
        logger.info("Initializing retrieval service...")
        retrieval_service = SchemaAwareRetrievalService(
            schema_path=args.schema_path,
            data_path=args.data_path
        )
        retrieval_service.initialize(force_rebuild=args.force_rebuild)
        
        # Create evaluation suite
        logger.info("Creating evaluation suite...")
        eval_suite = EvaluationSuite(retrieval_service)
        
        # Run full evaluation
        logger.info("Running comprehensive evaluation...")
        results = eval_suite.run_full_evaluation()
        
        # Print summary results
        print("\n" + "="*60)
        print("EVALUATION RESULTS SUMMARY")
        print("="*60)
        
        overall = results['overall_metrics']
        print(f"Overall Performance:")
        print(f"  Precision@5: {overall['precision_at_k'][5]:.3f}")
        print(f"  Recall@5: {overall['recall_at_k'][5]:.3f}")
        print(f"  F1@5: {overall['f1_at_k'][5]:.3f}")
        print(f"  MRR: {overall['mrr']:.3f}")
        print(f"  Avg Response Time: {overall['avg_response_time_ms']:.1f}ms")
        
        print(f"\nPerformance by Category:")
        for category, metrics in results['category_metrics'].items():
            print(f"  {category.capitalize()}: F1@5 = {metrics['f1_at_k'][5]:.3f}")
        
        print(f"\nPerformance by Difficulty:")
        for difficulty, metrics in results['difficulty_metrics'].items():
            print(f"  {difficulty.capitalize()}: F1@5 = {metrics['f1_at_k'][5]:.3f}")
        
        # Run ablation study if not skipped
        if not args.skip_ablation:
            logger.info("Running ablation study...")
            ablation_results = eval_suite.run_ablation_study()
            results['ablation_study'] = ablation_results
            
            print(f"\nAblation Study Results:")
            for config_name, metrics in ablation_results.items():
                print(f"  {config_name}: F1@5 = {metrics['f1_at_k'][5]:.3f}")
        
        # Generate report and visualizations
        logger.info("Generating evaluation report...")
        report_path = output_dir / "evaluation_report.json"
        eval_suite.generate_evaluation_report(results, str(report_path))
        
        logger.info("Creating visualizations...")
        plots_dir = output_dir / "plots"
        eval_suite.create_visualizations(results, str(plots_dir))
        
        print(f"\nEvaluation completed successfully!")
        print(f"Results saved to: {args.output_dir}")
        print(f"Report: {report_path}")
        print(f"Plots: {plots_dir}")
        
        # Performance recommendations
        print("\n" + "="*60)
        print("PERFORMANCE RECOMMENDATIONS")
        print("="*60)
        
        f1_score = overall['f1_at_k'][5]
        if f1_score >= 0.8:
            print("✅ Excellent performance! The system is working very well.")
        elif f1_score >= 0.6:
            print("✅ Good performance. Consider fine-tuning for specific use cases.")
        elif f1_score >= 0.4:
            print("⚠️  Moderate performance. Consider:")
            print("   - Improving text descriptions in schema")
            print("   - Adding more training examples")
            print("   - Tuning embedding weights")
        else:
            print("❌ Poor performance. Consider:")
            print("   - Reviewing schema quality")
            print("   - Improving embedding model")
            print("   - Adding domain-specific training")
        
        response_time = overall['avg_response_time_ms']
        if response_time <= 100:
            print("✅ Excellent response time!")
        elif response_time <= 500:
            print("✅ Good response time.")
        else:
            print("⚠️  Consider optimizing for faster response times:")
            print("   - Use smaller embedding dimensions")
            print("   - Optimize FAISS index configuration")
            print("   - Add caching layer")
        
    except Exception as e:
        logger.error(f"Evaluation failed: {str(e)}")
        raise e

if __name__ == "__main__":
    main()






