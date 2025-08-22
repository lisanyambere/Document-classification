from agent import DocumentClassificationAgent

# Test documents with different categories
test_documents = [
    {
        "filename": "invoice_2024_Q1_001.pdf",
        "content": """INVOICE #INV-2024-001
Date: March 15, 2024
Due Date: April 15, 2024

Bill To:
ABC Corporation
123 Business Street
New York, NY 10001

Description                    Qty    Rate      Amount
Software License               1      $2,500    $2,500.00
Technical Support             12      $150      $1,800.00
Implementation Services        8      $200      $1,600.00

                              Subtotal: $5,900.00
                              Tax (8%): $472.00
                              TOTAL: $6,372.00

Payment Terms: Net 30 days
Thank you for your business!""",
        "expected": "invoice"
    },
    
    {
        "filename": "business_letter_client_meeting.docx", 
        "content": """Dear Mr. Johnson,

I hope this letter finds you well. I am writing to follow up on our meeting last Tuesday regarding the proposed marketing campaign for Q2 2024.

As discussed, we have prepared a comprehensive strategy that includes digital advertising, social media engagement, and traditional print media. The total budget allocation would be approximately $45,000 over the three-month period.

I would appreciate the opportunity to present our detailed proposal to your executive team next week. Please let me know your availability for a meeting.

Looking forward to your response.

Best regards,

Sarah Mitchell
Marketing Director
ABC Marketing Solutions""",
        "expected": "letter"
    },
    
    {
        "filename": "company_memo_policy_update.pdf",
        "content": """MEMORANDUM

TO: All Staff
FROM: Human Resources Department  
DATE: March 10, 2024
RE: Updated Remote Work Policy

Effective April 1, 2024, the company will implement the following changes to our remote work policy:

1. Hybrid Schedule: Employees may work remotely up to 3 days per week
2. Core Hours: All remote workers must be available 10 AM - 3 PM EST
3. Equipment: Company laptops must be used for all remote work
4. Reporting: Weekly check-ins with direct supervisors required

Please review the complete policy document on the company intranet and acknowledge receipt by March 25, 2024.

For questions, contact HR at ext. 5500.""",
        "expected": "memo"
    },
    
    {
        "filename": "quarterly_financial_report_Q4.xlsx",
        "content": """QUARTERLY FINANCIAL REPORT
Q4 2023 Analysis

EXECUTIVE SUMMARY
This report presents the financial performance analysis for Q4 2023, including revenue trends, expense analysis, and market projections.

KEY FINDINGS:
- Revenue increased 12% compared to Q4 2022
- Operating expenses reduced by 8% through efficiency initiatives  
- Net profit margin improved to 15.2%
- Cash flow remained positive throughout the quarter

REVENUE ANALYSIS:
Product sales: $2.3M (65% of total)
Service contracts: $1.1M (30% of total)
Other income: $180K (5% of total)

RECOMMENDATIONS:
1. Continue focus on high-margin service contracts
2. Expand product line in growing market segments
3. Maintain current cost reduction strategies""",
        "expected": "scientific_report"
    },
    
    {
        "filename": "employee_survey_form_2024.pdf",
        "content": """EMPLOYEE SATISFACTION SURVEY 2024

Please complete this anonymous survey to help us improve your work experience.

1. How satisfied are you with your current role?
   □ Very Satisfied  □ Satisfied  □ Neutral  □ Dissatisfied  □ Very Dissatisfied

2. Rate your work-life balance:
   □ Excellent  □ Good  □ Fair  □ Poor

3. How likely are you to recommend our company as a great place to work?
   Scale: 1 (Not likely) to 10 (Very likely) ___

4. What areas need improvement? (Check all that apply)
   □ Communication  □ Benefits  □ Career Development  □ Management  □ Facilities

5. Additional comments:
   ________________________________
   ________________________________

Please submit by March 30, 2024. Thank you for your participation!""",
        "expected": "form"
    },
    
    {
        "filename": "marketing_presentation_slides.pptx",
        "content": """MARKETING STRATEGY PRESENTATION
Q2 2024 Campaign Launch

SLIDE 1: AGENDA
• Market Analysis
• Target Demographics  
• Campaign Strategy
• Budget Allocation
• Timeline & Milestones

SLIDE 2: MARKET OVERVIEW
Current market size: $2.8B
Growth rate: 15% annually
Key competitors: CompanyA, CompanyB, CompanyC

SLIDE 3: TARGET AUDIENCE
Primary: Ages 25-45, Urban professionals
Secondary: Ages 18-34, College students  
Income: $50K+ annually

SLIDE 4: CAMPAIGN STRATEGY
Digital Focus: 60% of budget
Social Media: Instagram, LinkedIn, TikTok
Traditional: 40% print and radio

SLIDE 5: NEXT STEPS
• Finalize creative assets by April 15
• Launch phase 1 by May 1
• Monitor and optimize throughout Q2""",
        "expected": "presentation"
    }
]

def test_classification_system():
    """Test the complete classification system"""
    print("Testing Document Classification System")
    print("=" * 50)
    
    # Initialize agent
    agent = DocumentClassificationAgent()
    
    results = []
    
    for i, doc in enumerate(test_documents, 1):
        print(f"\nTest {i}: {doc['filename']}")
        print("-" * 40)
        
        # Test with filename (should use ML)
        result_with_filename = agent.classify_document(
            doc['content'], 
            metadata={'filename': doc['filename']}
        )
        
        # Test without filename (should use LLM)
        result_without_filename = agent.classify_document(doc['content'])
        
        # Store results
        test_result = {
            'filename': doc['filename'],
            'expected': doc['expected'],
            'ml_result': result_with_filename.category.value,
            'ml_classifier': result_with_filename.classifier_used.value,
            'ml_confidence': result_with_filename.confidence,
            'llm_result': result_without_filename.category.value,
            'llm_classifier': result_without_filename.classifier_used.value,
            'llm_confidence': result_without_filename.confidence,
            'ml_correct': result_with_filename.category.value == doc['expected'],
            'llm_correct': result_without_filename.category.value == doc['expected']
        }
        results.append(test_result)
        
        print(f"Expected: {doc['expected']}")
        print(f"ML ({result_with_filename.classifier_used.value}): {result_with_filename.category.value} (conf: {result_with_filename.confidence:.2f})")
        print(f"LLM ({result_without_filename.classifier_used.value}): {result_without_filename.category.value} (conf: {result_without_filename.confidence:.2f})")
        print(f"ML Correct: {test_result['ml_correct']}")
        print(f"LLM Correct: {test_result['llm_correct']}")
    
    # Summary
    print(f"\n{'='*50}")
    print("SUMMARY RESULTS")
    print(f"{'='*50}")
    
    ml_correct = sum(1 for r in results if r['ml_correct'])
    llm_correct = sum(1 for r in results if r['llm_correct'])
    total = len(results)
    
    print(f"ML Accuracy: {ml_correct}/{total} ({ml_correct/total*100:.1f}%)")
    print(f"LLM Accuracy: {llm_correct}/{total} ({llm_correct/total*100:.1f}%)")
    
    # Show misclassifications
    print(f"\nMisclassifications:")
    for r in results:
        if not r['ml_correct']:
            print(f"ML: {r['filename']} -> Expected: {r['expected']}, Got: {r['ml_result']}")
        if not r['llm_correct']:
            print(f"LLM: {r['filename']} -> Expected: {r['expected']}, Got: {r['llm_result']}")
    
    return results

if __name__ == "__main__":
    test_classification_system()