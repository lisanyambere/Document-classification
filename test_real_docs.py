import os
from agent import DocumentClassificationAgent

def test_document_file(filepath, agent):
    """Test a single document file"""
    filename = os.path.basename(filepath)
    
    # Read file content
    with open(filepath, 'r', encoding='utf-8') as f:
        content = f.read()
    
    print(f"Testing: {filename}")
    print("-" * 50)
    print(f"Content preview: {content[:100]}...")
    print()
    
    # Test with filename (ML)
    result_ml = agent.classify_document(content, metadata={'filename': filename})
    print(f"ML Result: {result_ml.classifier_used.value} -> {result_ml.category.value} (conf: {result_ml.confidence})")
    
    # Test without filename (LLM) 
    result_llm = agent.classify_document(content)
    print(f"LLM Result: {result_llm.classifier_used.value} -> {result_llm.category.value} (conf: {result_llm.confidence})")
    
    print("=" * 50)
    print()

if __name__ == "__main__":
    test_dir = "test_docs"
    
    if not os.path.exists(test_dir):
        print(f"Test directory {test_dir} not found")
        exit(1)
    
    # Initialize agent once
    print("Initializing agent...")
    agent = DocumentClassificationAgent()
    print()
    
    # Get all .txt files in test directory
    test_files = [f for f in os.listdir(test_dir) if f.endswith('.txt')]
    
    print(f"Found {len(test_files)} test documents")
    print()
    
    for test_file in test_files:
        filepath = os.path.join(test_dir, test_file)
        test_document_file(filepath, agent)