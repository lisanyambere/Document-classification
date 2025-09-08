import os
import sys
import argparse
import json
from agent import DocumentClassificationAgent

class DocumentProcessor:
    def __init__(self):
        print("Initializing Document Classification System...")
        try:
            self.agent = DocumentClassificationAgent()
            print("Agent initialized successfully.")
        except Exception as e:
            print(f"FATAL: Could not initialize the agent. Error: {e}")
            sys.exit(1)
    
    def process_file(self, filepath: str, strategy: str = None):
        if not os.path.exists(filepath):
            print(f"Error: File not found at '{filepath}'")
            return
        
        try:
            with open(filepath, 'r', encoding='utf-8', errors='ignore') as f:
                content = f.read()
        except Exception as e:
            print(f"Error reading file: {e}")
            return
            
        metadata = {'filename': os.path.basename(filepath), 'file_size_bytes': os.path.getsize(filepath)}
        
        print("\n" + "="*50)
        print(f"Processing document: {metadata['filename']}")
        print(f"Content length: {len(content)} characters")
        print("="*50)
        
        result = self.agent.classify_document(content, metadata, strategy)
        
        print("\n--- AGENT'S ROUTING DECISION ---")
        print(f"Strategy Used: {result.routing_decision.strategy_used.value}")
        print(f"Reasoning: {result.routing_decision.reasoning}")
        
        print("\n--- FINAL CLASSIFICATION RESULT ---")
        print(f"Classifier Used: {result.classifier_used.value.upper()}")
        if result.fallback_used: print("NOTE: A fallback classifier was used due to an error.")
        print(f"Predicted Category: {result.category.value.replace('_', ' ').title()}")
        print(f"Confidence Score: {result.confidence:.3f}")
        print(f"Total Processing Time: {result.processing_time_ms:.2f} ms")
        print(f"Classifier Reasoning: {result.reasoning}")
        print("-" * 50 + "\n")

def main():
    parser = argparse.ArgumentParser(description='Document Classification System')
    parser.add_argument('filepath', nargs='?', help='Path to document to classify')
    parser.add_argument('strategy', nargs='?', help='Strategy: simple_split, document_length, content_complexity, performance_based, hybrid')
    parser.add_argument('--evaluate', action='store_true', help='Run system evaluation')
    parser.add_argument('--eval-samples', type=int, default=20, help='Number of samples for evaluation')
    parser.add_argument('--output', help='Output file for evaluation results')
    parser.add_argument('--visualize', action='store_true', help='Generate visualization plots during evaluation')
    parser.add_argument('--viz-path', default='./evaluation_plots', help='Directory to save visualization plots')
    parser.add_argument('--parallel', action='store_true', help='Enable multiprocessing for faster evaluation')
    parser.add_argument('--workers', type=int, help='Number of parallel workers (default: CPU count)')
    
    args = parser.parse_args()
    
    # Run evaluation if requested
    if args.evaluate:
        print("Running system evaluation...")
        print("=" * 60)
        
        try:
            from src.evaluation.system_evaluator import SystemEvaluator
            evaluator = SystemEvaluator()
            
            # Run full evaluation
            print(f"Evaluating {args.eval_samples} documents...")
            if args.parallel:
                print(f"Using multiprocessing with {args.workers or 'CPU count'} workers for maximum throughput")
            report = evaluator.run_full_evaluation(
                data_path='business_documents_dataset_cleaned.csv',
                max_samples=args.eval_samples,
                use_multiprocessing=args.parallel,
                max_workers=args.workers
            )
            
            print(f"\n{'='*60}")
            print("EVALUATION RESULTS")
            print("=" * 60)
            
            # Display key results
            print(f"Dataset: {report['dataset_info']['evaluated_documents']} documents evaluated")
            print(f"Categories: {report['dataset_info']['unique_categories']} document types")
            
            print(f"\nACCURACY COMPARISON:")
            for approach, accuracy in report['accuracy_comparison'].items():
                print(f"  {approach:10}: {accuracy:.3f} ({accuracy*100:.1f}%)")
            
            # Cost analysis
            print(f"\nCOST ANALYSIS:")
            cost_data = report['cost_analysis']
            for approach in ['hybrid', 'ml_only', 'llm_only']:
                if approach in cost_data:
                    cost = cost_data[approach]['cost_per_1k_docs']
                    print(f"  {approach:10}: ${cost:.4f} per 1,000 docs")
            
            # Throughput analysis  
            print(f"\nTHROUGHPUT ANALYSIS:")
            speed_data = report['speed_comparison']
            for approach in ['hybrid', 'ml_only', 'llm_only']:
                if approach in speed_data:
                    throughput = speed_data[approach]['theoretical_docs_per_hour']
                    print(f"  {approach:10}: {throughput:,.0f} docs/hour")
            
            # Routing analysis
            routing = report['routing_analysis']
            print(f"\nROUTING ANALYSIS:")
            print(f"  ML routing:  {routing['ml_routing_percentage']:.1f}%")
            print(f"  LLM routing: {routing['llm_routing_percentage']:.1f}%")
            
            # Success criteria check
            print(f"\nSUCCESS CRITERIA CHECK:")
            criteria = report['success_criteria_check']
            print(f"  ✓ Accuracy ≥95%:     {'✓' if criteria['accuracy_target']['met'] else '✗'} ({criteria['accuracy_target']['actual']:.1f}%)")
            throughput_actual = criteria['throughput_target']['actual']
            batch_throughput = criteria['throughput_target'].get('batch_processing_actual', throughput_actual)
            print(f"  ✓ Throughput ≥1M/hr: {'✓' if criteria['throughput_target']['met'] else '✗'} ({throughput_actual:,.0f} mixed, {batch_throughput:,.0f} ML-batch)")
            print(f"  ✓ Cost ≤$0.01/1K:    {'✓' if criteria['cost_target']['met'] else '✗'} (${criteria['cost_target']['actual']:.4f})")
            print(f"  ✓ ML routing 85-95%: {'✓' if criteria['routing_target']['met'] else '✗'} ({criteria['routing_target']['actual']:.1f}%)")
            
            overall_success = criteria['overall_success']['success_rate_percent']
            print(f"\n  Overall Success Rate: {overall_success:.0f}% ({criteria['overall_success']['targets_met']}/{criteria['overall_success']['total_targets']} targets met)")
            
            # Generate visualizations if requested
            if args.visualize:
                print(f"\n{'='*60}")
                print("GENERATING VISUALIZATIONS")
                print("=" * 60)
                
                import os
                os.makedirs(args.viz_path, exist_ok=True)
                
                print(f"Saving plots to: {args.viz_path}")
                
                try:
                    # Generate comprehensive visual report
                    evaluator.generate_comprehensive_visual_report(report, args.viz_path)
                    
                    print(f"\nVisualization files generated:")
                    viz_files = [
                        "accuracy_comparison.png",
                        "cost_benefit_analysis.png", 
                        "speed_throughput_analysis.png",
                        "routing_analysis.png",
                        "executive_summary.png"
                    ]
                    
                    for viz_file in viz_files:
                        file_path = os.path.join(args.viz_path, viz_file)
                        if os.path.exists(file_path):
                            print(f"  ✓ {viz_file}")
                        else:
                            print(f"  ✗ {viz_file} (failed to generate)")
                    
                    print(f"\nOpen these files to view the comprehensive evaluation results!")
                    
                except Exception as viz_error:
                    print(f"Warning: Visualization generation failed: {viz_error}")
                    print("The evaluation data is still available in the text output above.")
            
            # Save detailed report
            if args.output:
                with open(args.output, 'w') as f:
                    json.dump(report, f, indent=2)
                print(f"\nDetailed JSON report saved to: {args.output}")
            
            # Save CSV results  
            csv_output = args.output.replace('.json', '.csv') if args.output else 'evaluation_results.csv'
            evaluator.save_detailed_results(csv_output)
            print(f"Detailed CSV results saved to: {csv_output}")
                
        except Exception as e:
            print(f"Evaluation failed: {e}")
            print("\nMake sure you have:")
            print("1. business_documents_dataset_cleaned.csv in the current directory")
            print("2. Trained ML models in models/ directory") 
            print("3. Valid GROQ_API_KEY in .env file")
            print("4. Required packages: matplotlib, seaborn, pandas, numpy")
        return
    
    # Original document classification functionality
    if not args.filepath:
        print("Usage: python main.py <path_to_document> [strategy]")
        print("   or: python main.py --evaluate [--eval-samples 20] [--parallel] [--visualize]")
        print("Strategies: simple_split, document_length, content_complexity, performance_based, hybrid (default)")
        print("\nEvaluation Options:")
        print("  --evaluate        Run comprehensive system evaluation")
        print("  --eval-samples N  Number of documents to evaluate (default: 20)")
        print("  --parallel        Enable multiprocessing for faster evaluation (boosts throughput)")
        print("  --workers N       Number of parallel workers (default: CPU count)")
        print("  --visualize       Generate visualization plots")
        print("  --viz-path DIR    Directory to save plots (default: ./evaluation_plots)")
        print("  --output FILE     Save JSON report to file")
        return
    
    processor = DocumentProcessor()
    processor.process_file(args.filepath, args.strategy)

if __name__ == "__main__":
    main()