import os
import sys
from pathlib import Path
from agent import DocumentClassificationAgent

class DocumentProcessor:
    """Handles file I/O and document processing"""
    
    def __init__(self):
        self.agent = DocumentClassificationAgent()
        print("Document Classification System Initialized")
    
    def process_file(self, filepath):
        """Process a single document file"""
        if not os.path.exists(filepath):
            print(f"Error: File {filepath} not found")
            return None
        
        # Extract metadata
        filename = os.path.basename(filepath)
        file_size = os.path.getsize(filepath)
        
        # Read content
        try:
            with open(filepath, 'r', encoding='utf-8') as f:
                content = f.read()
        except Exception as e:
            print(f"Error reading {filepath}: {e}")
            return None
        
        # Create metadata
        metadata = {
            'filename': filename,
            'filepath': filepath,
            'file_size': file_size
        }
        
        print(f"\nProcessing: {filename}")
        print("-" * 50)
        print(f"File size: {file_size} bytes")
        print(f"Content preview: {content[:150]}...")
        print()
        
        # Classify document
        result = self.agent.classify_document(content, metadata)
        
        # Display results
        print(f"Classifier used: {result.classifier_used.value}")
        print(f"Category: {result.category.value}")
        print(f"Confidence: {result.confidence:.3f}")
        print(f"Reasoning: {result.reasoning}")
        print(f"Processing time: {result.processing_time_ms:.2f}ms")
        print(f"Routing strategy: {result.routing_decision.strategy_used.value}")
        
        if result.fallback_used:
            print("⚠️ Fallback classifier was used")
        
        print("=" * 50)
        
        return result
    
    def process_directory(self, directory):
        """Process all documents in a directory"""
        if not os.path.exists(directory):
            print(f"Error: Directory {directory} not found")
            return
        
        # Find all text files
        text_files = []
        for ext in ['.txt', '.md', '.log']:
            text_files.extend(Path(directory).glob(f'*{ext}'))
        
        if not text_files:
            print(f"No text files found in {directory}")
            return
        
        print(f"Found {len(text_files)} documents to process")
        results = []
        
        for filepath in text_files:
            result = self.process_file(str(filepath))
            if result:
                results.append(result)
        
        # Summary
        self.print_summary(results)
        
        return results
    
    def print_summary(self, results):
        """Print classification summary"""
        if not results:
            return
        
        print(f"\n{'='*50}")
        print("CLASSIFICATION SUMMARY")
        print(f"{'='*50}")
        
        total = len(results)
        ml_count = sum(1 for r in results if r.classifier_used.value == 'ml')
        llm_count = sum(1 for r in results if r.classifier_used.value == 'llm')
        fallback_count = sum(1 for r in results if r.fallback_used)
        
        print(f"Total documents: {total}")
        print(f"ML classifier: {ml_count} ({ml_count/total*100:.1f}%)")
        print(f"LLM classifier: {llm_count} ({llm_count/total*100:.1f}%)")
        print(f"Fallback used: {fallback_count}")
        
        # Category distribution
        categories = {}
        for result in results:
            cat = result.category.value
            categories[cat] = categories.get(cat, 0) + 1
        
        print(f"\nCategory distribution:")
        for cat, count in sorted(categories.items()):
            print(f"  {cat}: {count}")
        
        # Average confidence
        avg_confidence = sum(r.confidence for r in results) / total
        print(f"\nAverage confidence: {avg_confidence:.3f}")

def main():
    """Main entry point"""
    processor = DocumentProcessor()
    
    if len(sys.argv) < 2:
        print("Usage:")
        print("  python main.py <file_path>       # Process single file")
        print("  python main.py <directory_path>  # Process all files in directory")
        print("  python main.py test_docs         # Process test documents")
        return
    
    path = sys.argv[1]
    
    if os.path.isfile(path):
        processor.process_file(path)
    elif os.path.isdir(path):
        processor.process_directory(path)
    else:
        print(f"Error: {path} is not a valid file or directory")

if __name__ == "__main__":
    main()