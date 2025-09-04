import os
import time
import logging
import random # <-- NEWLY ADDED for exponential backoff jitter
from typing import Dict, List, Optional, Any
from dataclasses import dataclass
from enum import Enum

# LangChain imports
from langchain.llms.base import LLM
from langchain.callbacks.manager import CallbackManagerForLLMRun
from langchain.prompts import PromptTemplate
from langchain.schema import BaseOutputParser
import requests
import json
from dotenv import load_dotenv

# Load environment variables
load_dotenv()

# Configure logging
logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class DocumentCategory(Enum):
    """Document categories matching the ML classifier"""
    LETTER = "letter"
    FORM = "form"
    EMAIL = "email"
    HANDWRITTEN = "handwritten"
    ADVERTISEMENT = "advertisement"
    SCIENTIFIC_REPORT = "scientific_report"
    SCIENTIFIC_PUBLICATION = "scientific_publication"
    SPECIFICATION = "specification"
    FILE_FOLDER = "file_folder"
    NEWS_ARTICLE = "news_article"
    BUDGET = "budget"
    INVOICE = "invoice"
    PRESENTATION = "presentation"
    QUESTIONNAIRE = "questionnaire"
    RESUME = "resume"
    MEMO = "memo"

@dataclass
class ClassificationResult:
    """Result of document classification"""
    category: DocumentCategory
    confidence: float
    reasoning: str
    processing_time_ms: float
    tokens_used: Optional[int] = None

class GroqAPI(LLM):
    """Custom LangChain LLM wrapper for Groq API"""
    
    api_key: str
    model_name: str
    temperature: float
    base_url: str
    
    def __init__(self, api_key: str = None, model_name: str = None, temperature: float = None):
        # Get configuration from environment variables
        api_key = api_key or os.getenv("GROQ_API_KEY")
        model_name = model_name or os.getenv("GROQ_MODEL_NAME")
        temp_env = os.getenv("GROQ_TEMPERATURE")
        if temp_env is not None:
            temperature = temperature or float(temp_env)
        base_url = os.getenv("GROQ_BASE_URL")
        
        if not api_key:
            raise ValueError("GROQ_API_KEY not found in environment variables")
        if not model_name:
            raise ValueError("GROQ_MODEL_NAME not found in environment variables")
        if temp_env is None:
            raise ValueError("GROQ_TEMPERATURE not found in environment variables")
        if not base_url:
            raise ValueError("GROQ_BASE_URL not found in environment variables")
        
        super().__init__(
            api_key=api_key,
            model_name=model_name,
            temperature=temperature,
            base_url=base_url
        )
        
    @property
    def _llm_type(self) -> str:
        return "groq"
    
    # --- MODIFIED: Replaced _call method with robust version ---
    def _call(
        self,
        prompt: str,
        stop: Optional[List[str]] = None,
        run_manager: Optional[CallbackManagerForLLMRun] = None,
        **kwargs: Any,
    ) -> str:
        """
        Make API call to Groq with robust exponential backoff.
        """
        headers = {
            "Authorization": f"Bearer {self.api_key}",
            "Content-Type": "application/json"
        }
        payload = {
            "model": self.model_name,
            "messages": [{"role": "user", "content": prompt}],
            "temperature": self.temperature,
            "max_tokens": int(os.getenv("GROQ_MAX_TOKENS", 1024))
        }
        
        # --- Exponential Backoff Logic ---
        max_retries = 5
        base_delay = 1  # start with a 1-second delay
        
        for attempt in range(max_retries):
            try:
                response = requests.post(
                    f"{self.base_url}/chat/completions",
                    headers=headers,
                    json=payload,
                    timeout=int(os.getenv("GROQ_TIMEOUT", 30))
                )
                
                # If the status code indicates an error (like 429 Too Many Requests or 5xx server errors),
                # this line will raise an exception, triggering the retry logic.
                response.raise_for_status()
                
                # If successful, return the content
                result = response.json()
                return result["choices"][0]["message"]["content"]

            except requests.exceptions.RequestException as e:
                logger.warning(f"Groq API call failed on attempt {attempt + 1}/{max_retries}. Error: {e}")
                
                # If this was the last attempt, re-raise the exception to fail the call
                if attempt == max_retries - 1:
                    logger.error("Max retries reached. Failing the API call.")
                    raise Exception(f"Failed to call Groq API after {max_retries} attempts: {e}")
                
                # Calculate delay with jitter (randomness to avoid thundering herd problem)
                delay = (base_delay * 2 ** attempt) + random.uniform(0, 1)
                logger.info(f"Retrying in {delay:.2f} seconds...")
                time.sleep(delay)
                
        # This fallback should ideally not be reached if max_retries > 0
        raise Exception("Failed to get a response from Groq API.")

class DocumentCategoryParser(BaseOutputParser):
    """Parse LLM output to extract category and confidence"""
    
    def parse(self, text: str) -> Dict[str, Any]:
        """Parse the LLM response to extract classification results"""
        try:
            import re
            json_match = re.search(r'\{.*\}', text, re.DOTALL)
            if json_match:
                json_str = json_match.group()
                result = json.loads(json_str)
                if 'category' not in result or 'confidence' not in result:
                    raise ValueError("Missing required fields in JSON response")
                return {
                    'category': result['category'],
                    'confidence': float(result['confidence']),
                    'reasoning': result.get('reasoning', 'No reasoning provided')
                }
            
            category_match = re.search(r'category["\s]*:["\s]*([a-zA-Z_]+)', text, re.IGNORECASE)
            confidence_match = re.search(r'confidence["\s]*:["\s]*([0-9.]+)', text, re.IGNORECASE)
            if category_match and confidence_match:
                category = category_match.group(1).lower()
                confidence = float(confidence_match.group(1))
                return {'category': category, 'confidence': confidence, 'reasoning': text}
            
            return {'category': 'unknown', 'confidence': 0.0, 'reasoning': text}
            
        except Exception as e:
            logger.error(f"Error parsing LLM response: {e}")
            return {'category': 'unknown', 'confidence': 0.0, 'reasoning': f"Parsing error: {str(e)}"}

class LLMDocumentClassifier:
    """LLM-based document classifier using Groq API"""
    
    def __init__(self, api_key: str = None, model_name: str = None):
        self.api_key = api_key or os.getenv("GROQ_API_KEY")
        self.model_name = model_name or os.getenv("GROQ_MODEL_NAME")
        self.max_chars = int(os.getenv("LLM_MAX_CHARS", 4000))
        self.max_words = int(os.getenv("LLM_MAX_WORDS", 800))
        
        if not self.api_key or not self.model_name:
            raise ValueError("GROQ_API_KEY and GROQ_MODEL_NAME must be set in environment variables.")
        
        self.llm = GroqAPI(api_key=self.api_key, model_name=self.model_name)
        
        self.classification_prompt = PromptTemplate(
            input_variables=["document_sample", "document_metadata"],
            template="""You are an expert document classifier. Analyze the following document sample and classify it into one of the specified categories.

Document Sample (first portion):
{document_sample}

Document Metadata:
{document_metadata}

Available Categories:
- letter: Business letters, correspondence
- form: Applications, registration forms, surveys
- email: Email communications, messages
- handwritten: Handwritten notes, manuscripts
- advertisement: Marketing materials, ads, promotions
- scientific_report: Research reports, study reports, analysis
- scientific_publication: Academic papers, journal articles, conference papers
- specification: Technical specifications, product specs
- file_folder: Document folders, directories, organizers
- news_article: News articles, press releases
- budget: Financial budgets, budget plans
- invoice: Billing documents, receipts, payment records
- presentation: Slides, decks, PowerPoint files
- questionnaire: Surveys, polls, feedback forms
- resume: CVs, job applications, curriculum vitae
- memo: Business memos, memorandums

Please respond with a JSON object containing:
1. "category": The most appropriate category from the list above
2. "confidence": A confidence score between 0.0 and 1.0
3. "reasoning": A brief explanation of why you chose this category

Response format:
{{
    "category": "category_name",
    "confidence": 0.85,
    "reasoning": "This document appears to be a business letter because..."
}}"""
        )
        
        self.chain = self.classification_prompt | self.llm
        self.parser = DocumentCategoryParser()
        self.classification_history = []
        
    def _sample_document(self, document_content: str) -> str:
        content = ' '.join(document_content.split())
        if len(content) <= self.max_chars:
            return content
        sample = content[:self.max_chars]
        last_space = sample.rfind(' ')
        if last_space > self.max_chars * 0.8:
            sample = sample[:last_space]
        sample += "..."
        return sample
    
    def classify_document(self, document_content: str, metadata: Dict[str, Any] = None) -> ClassificationResult:
        start_time = time.time()
        
        try:
            document_sample = self._sample_document(document_content)
            metadata_str = json.dumps(metadata, indent=2) if metadata else "No metadata provided"
            
            original_length = len(document_content)
            sample_length = len(document_sample)
            logger.info(f"Document sampled: {original_length} -> {sample_length} chars ({sample_length/original_length*100:.1f}%)")
            
            response = self.chain.invoke({
                "document_sample": document_sample,
                "document_metadata": metadata_str
            })
            
            parsed_result = self.parser.parse(response)
            
            try:
                category = DocumentCategory(parsed_result['category'])
            except ValueError:
                category = DocumentCategory.LETTER
                logger.warning(f"Unknown category '{parsed_result['category']}', defaulting to LETTER")
            
            processing_time_ms = (time.time() - start_time) * 1000
            
            result = ClassificationResult(
                category=category,
                confidence=parsed_result['confidence'],
                reasoning=parsed_result['reasoning'],
                processing_time_ms=processing_time_ms
            )
            
            self.classification_history.append({
                'timestamp': time.time(),
                'category': category.value,
                'confidence': result.confidence,
                'processing_time_ms': processing_time_ms,
            })
            
            return result
            
        except Exception as e:
            logger.error(f"Classification error: {e}")
            return ClassificationResult(
                category=DocumentCategory.LETTER,
                confidence=0.0,
                reasoning=f"Classification failed: {str(e)}",
                processing_time_ms=(time.time() - start_time) * 1000
            )
    
    # (The get_performance_stats, save_classification_history, and load_classification_history methods are unchanged)
    def get_performance_stats(self) -> Dict[str, Any]: ...
    def save_classification_history(self, filepath: str): ...
    def load_classification_history(self, filepath: str): ...

# Example usage and testing
if __name__ == "__main__":
    try:
        classifier = LLMDocumentClassifier()
        print("LLM classifier initialized successfully")
        print(f"Model: {classifier.model_name}")
    except ValueError as e:
        print(f"Configuration error: {e}")
        print("Please check your environment variables (.env file).")
        exit(1)