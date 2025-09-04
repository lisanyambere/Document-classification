import os
import sys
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
    if len(sys.argv) < 2:
        print("Usage: python main.py <path_to_document> [strategy]")
        print("Strategies: simple_split, document_length, content_complexity, performance_based, hybrid (default)")
        print("Example: python main.py my_invoice.txt content_complexity")
        return
    
    filepath = sys.argv[1]
    strategy = sys.argv[2] if len(sys.argv) > 2 else None
    
    processor = DocumentProcessor()
    processor.process_file(filepath, strategy)

if __name__ == "__main__":
    main()