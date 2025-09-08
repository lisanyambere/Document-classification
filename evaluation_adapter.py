#!/usr/bin/env python3
"""
Evaluation adapter for feature/evals branch
Adapts the SystemEvaluator to work with the flat structure in feature/evals
"""

import time
import logging
import pandas as pd
import numpy as np
from typing import Dict, List, Tuple, Any, Optional
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score

# Import the local classes from feature/evals structure
from agent import DocumentClassificationAgent
from document_classifier import DocumentClassifier
from llm_classifier import LLMDocumentClassifier

class EvaluationAdapter:
    """Simple evaluation adapter for feature/evals branch"""
    
    def __init__(self):
        self.logger = logging.getLogger(__name__)
        self.logger.info("Initializing EvaluationAdapter for feature/evals branch...")
        
        # Initialize the components
        self.ml_classifier = DocumentClassifier()
        self.llm_classifier = LLMDocumentClassifier()
        self.agent = DocumentClassificationAgent()
        
        self.logger.info("EvaluationAdapter initialized successfully")
        
    def run_evaluation(self, data_path: str = 'business_documents_dataset_cleaned.csv', 
                      max_samples: int = 20):
        """Run evaluation on the feature/evals implementation"""
        
        print(f"Running evaluation on feature/evals branch...")
        print(f"Dataset: {data_path}, Samples: {max_samples}")
        
        # Load dataset
        try:
            df = pd.read_csv(data_path)
            print(f"Loaded {len(df)} documents from dataset")
        except FileNotFoundError:
            print(f"Dataset not found: {data_path}")
            return
            
        # Sample data
        if len(df) > max_samples:
            df = df.sample(n=max_samples, random_state=42)
            
        results = {
            'hybrid': [],
            'ml_only': [],
            'llm_only': [],
            'ground_truth': []
        }
        
        print(f"Evaluating {len(df)} documents...")
        
        for i, (_, row) in enumerate(df.iterrows()):
            content = row.get('filename', row.get('content', ''))
            true_label = row['label']
            metadata = {
                'filename': f"doc_{i}.txt",
                'file_size_bytes': len(content)
            }
            
            print(f"[{i+1}/{len(df)}] Evaluating document: {true_label}")
            
            try:
                # 1. Hybrid approach (agent)
                start_time = time.time()
                hybrid_result = self.agent.classify_document(content, metadata)
                hybrid_time = (time.time() - start_time) * 1000
                
                # 2. Pure ML
                start_time = time.time()
                ml_result = self.ml_classifier.predict(content)
                ml_time = (time.time() - start_time) * 1000
                
                # 3. Pure LLM  
                start_time = time.time()
                llm_result = self.llm_classifier.predict(content, metadata)
                llm_time = (time.time() - start_time) * 1000
                
                results['hybrid'].append({
                    'prediction': hybrid_result.category.value,
                    'confidence': hybrid_result.confidence,
                    'time_ms': hybrid_time,
                    'classifier_used': hybrid_result.classifier_used.value,
                    'routing_strategy': hybrid_result.routing_decision.strategy_used.value
                })
                
                results['ml_only'].append({
                    'prediction': ml_result.category.value,
                    'confidence': ml_result.confidence, 
                    'time_ms': ml_time
                })
                
                results['llm_only'].append({
                    'prediction': llm_result.category.value,
                    'confidence': llm_result.confidence,
                    'time_ms': llm_time
                })
                
                results['ground_truth'].append(true_label)
                
            except Exception as e:
                print(f"Error evaluating document {i}: {e}")
                continue
            
            # Small delay
            time.sleep(0.1)
        
        # Generate report
        self._generate_report(results)
        
    def _generate_report(self, results):
        """Generate evaluation report"""
        
        if not results['ground_truth']:
            print("No results to analyze")
            return
            
        print("\n" + "="*60)
        print("FEATURE/EVALS EVALUATION RESULTS")
        print("="*60)
        
        ground_truth = results['ground_truth']
        
        # Calculate accuracies
        hybrid_preds = [r['prediction'] for r in results['hybrid']]
        ml_preds = [r['prediction'] for r in results['ml_only']]  
        llm_preds = [r['prediction'] for r in results['llm_only']]
        
        hybrid_accuracy = accuracy_score(ground_truth, hybrid_preds)
        ml_accuracy = accuracy_score(ground_truth, ml_preds)
        llm_accuracy = accuracy_score(ground_truth, llm_preds)
        
        print(f"Dataset: {len(ground_truth)} documents evaluated")
        print(f"Categories: {len(set(ground_truth))} unique categories")
        
        print("\nACCURACY COMPARISON:")
        print(f"  Hybrid      : {hybrid_accuracy:.3f} ({hybrid_accuracy*100:.1f}%)")
        print(f"  ML Only     : {ml_accuracy:.3f} ({ml_accuracy*100:.1f}%)")  
        print(f"  LLM Only    : {llm_accuracy:.3f} ({llm_accuracy*100:.1f}%)")
        
        # Speed comparison
        hybrid_times = [r['time_ms'] for r in results['hybrid']]
        ml_times = [r['time_ms'] for r in results['ml_only']]
        llm_times = [r['time_ms'] for r in results['llm_only']]
        
        print("\nSPEED COMPARISON:")
        print(f"  Hybrid      : {np.mean(hybrid_times):.2f}ms ({3600000/np.mean(hybrid_times):,.0f} docs/hour)")
        print(f"  ML Only     : {np.mean(ml_times):.2f}ms ({3600000/np.mean(ml_times):,.0f} docs/hour)")
        print(f"  LLM Only    : {np.mean(llm_times):.2f}ms ({3600000/np.mean(llm_times):,.0f} docs/hour)")
        
        # Routing analysis
        classifiers_used = [r['classifier_used'] for r in results['hybrid']]
        strategies_used = [r['routing_strategy'] for r in results['hybrid']]
        
        ml_routing = sum(1 for c in classifiers_used if c == 'ml') / len(classifiers_used) * 100
        llm_routing = sum(1 for c in classifiers_used if c == 'llm') / len(classifiers_used) * 100
        
        print("\nROUTING ANALYSIS:")
        print(f"  ML Routing:     {ml_routing:.1f}%")
        print(f"  LLM Routing:    {llm_routing:.1f}%")
        
        print("\nROUTING STRATEGIES USED:")
        strategy_counts = {}
        for strategy in strategies_used:
            strategy_counts[strategy] = strategy_counts.get(strategy, 0) + 1
        for strategy, count in strategy_counts.items():
            print(f"  {strategy}: {count}/{len(strategies_used)} ({count/len(strategies_used)*100:.1f}%)")
        
        # Success criteria
        print("\nSUCCESS CRITERIA CHECK:")
        print(f"  Accuracy >=95%:     {'PASS' if hybrid_accuracy >= 0.95 else 'FAIL'} ({hybrid_accuracy*100:.1f}%)")
        print(f"  Throughput >=1M/hr: {'PASS' if 3600000/np.mean(hybrid_times) >= 1000000 else 'FAIL'} ({3600000/np.mean(hybrid_times):,.0f})")
        print(f"  ML routing 85-95%:  {'PASS' if 85 <= ml_routing <= 95 else 'FAIL'} ({ml_routing:.1f}%)")
        
        print("\n" + "="*60)
        print("COMPARISON WITH EVALUATION BRANCH RESULTS:")
        print("This should show BETTER performance than evaluation branch!")
        print("="*60)


def main():
    """Main entry point for evaluation"""
    import sys
    
    max_samples = int(sys.argv[1]) if len(sys.argv) > 1 else 20
    
    evaluator = EvaluationAdapter()
    evaluator.run_evaluation(max_samples=max_samples)


if __name__ == "__main__":
    main()