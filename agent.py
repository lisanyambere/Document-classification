import os
import time
import json
import logging
import random
from typing import Dict, Any, Tuple
from dataclasses import dataclass
from enum import Enum
import numpy as np
import joblib

from document_classifier import DocumentClassifier
from llm_classifier import LLMDocumentClassifier, ClassificationResult, DocumentCategory

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class ClassifierType(Enum):
    ML = "ml"
    LLM = "llm"

class RoutingStrategy(Enum):
    SIMPLE_SPLIT = "simple_split"
    DOCUMENT_LENGTH = "document_length"
    CONTENT_COMPLEXITY = "content_complexity"
    PERFORMANCE_BASED = "performance_based"
    HYBRID = "hybrid"

@dataclass
class RoutingDecision:
    classifier_type: ClassifierType
    reasoning: str
    decision_time_ms: float
    strategy_used: RoutingStrategy

@dataclass
class AgentClassificationResult:
    category: DocumentCategory
    confidence: float
    reasoning: str
    classifier_used: ClassifierType
    processing_time_ms: float
    routing_decision: RoutingDecision
    fallback_used: bool = False

class DocumentComplexityAnalyzer:
    @staticmethod
    def analyze_complexity(document_content: str) -> float:
        if not document_content: return 0.0
        word_count = len(document_content.split())
        unique_words = len(set(document_content.lower().split()))
        vocab_diversity = unique_words / word_count if word_count > 0 else 0
        length_score = min(word_count / 500.0, 1.0)
        return (length_score * 0.5) + (vocab_diversity * 0.5)

class PerformanceTracker:
    # A simplified tracker for demonstration
    def __init__(self):
        self.ml_history = []
        self.llm_history = []
    def record_ml_success(self, proc_time): self.ml_history.append({'time': proc_time, 'success': 1})
    def record_llm_success(self, proc_time): self.llm_history.append({'time': proc_time, 'success': 1})
    def get_ml_score(self):
        if not self.ml_history: return 0.8 # Default preference for ML
        avg_time = np.mean([h['time'] for h in self.ml_history])
        return 1.0 / (1.0 + avg_time / 1000) # Faster is better
    def get_llm_score(self):
        if not self.llm_history: return 0.5
        avg_time = np.mean([h['time'] for h in self.llm_history])
        return 1.0 / (1.0 + avg_time / 1000)

class DocumentClassificationAgent:
    def __init__(self):
        self.config = {
            "default_strategy": "hybrid", 
            "content_complexity_threshold": 0.55, 
            "long_doc_threshold": 4000,
            "ml_confidence_escalation_threshold": 0.70 # If ML confidence is below this, escalate to LLM
        }
        self.ml_classifier = None
        self.llm_classifier = None
        self.performance_tracker = PerformanceTracker()
        self._initialize_classifiers()
        logger.info("Agent initialized with CONFIDENCE-AWARE routing logic.")

    def _initialize_classifiers(self):
        try:
            self.ml_classifier = DocumentClassifier()
            model_dir = "models"
            self.ml_classifier.best_model = joblib.load(os.path.join(model_dir, 'best_model.pkl'))
            self.ml_classifier.vectorizer = joblib.load(os.path.join(model_dir, 'vectorizer.pkl'))
            self.ml_classifier.label_encoder = joblib.load(os.path.join(model_dir, 'label_encoder.pkl'))
            logger.info("Filename-based ML classifier loaded with best model.")
        except FileNotFoundError:
            logger.warning("ML models not found. ML classification will be unavailable.")
            self.ml_classifier = None
        except Exception as e:
            logger.error(f"Failed to load ML classifier: {e}")
        try:
            self.llm_classifier = LLMDocumentClassifier()
            logger.info("Content-based LLM classifier initialized.")
        except Exception as e:
            logger.error(f"Failed to initialize LLM classifier: {e}")

    def _make_routing_decision(self, document_content: str, strategy: RoutingStrategy) -> RoutingDecision:
        start_time = time.time()
        
        complexity = DocumentComplexityAnalyzer.analyze_complexity(document_content)
        length = len(document_content)
        
        if strategy == RoutingStrategy.CONTENT_COMPLEXITY:
            if complexity > self.config['content_complexity_threshold']:
                ctype, reason = ClassifierType.LLM, f"Content complexity ({complexity:.2f}) is high."
            else:
                ctype, reason = ClassifierType.ML, f"Content complexity ({complexity:.2f}) is low."
        
        elif strategy == RoutingStrategy.DOCUMENT_LENGTH:
            if length > self.config['long_doc_threshold']:
                ctype, reason = ClassifierType.LLM, f"Document is long ({length} chars)."
            else:
                ctype, reason = ClassifierType.ML, f"Document is short ({length} chars)."
                
        elif strategy == RoutingStrategy.PERFORMANCE_BASED:
            ml_score = self.performance_tracker.get_ml_score()
            llm_score = self.performance_tracker.get_llm_score()
            if ml_score >= llm_score:
                ctype, reason = ClassifierType.ML, f"ML performance is better (Score: {ml_score:.2f} vs {llm_score:.2f})."
            else:
                ctype, reason = ClassifierType.LLM, f"LLM performance is better (Score: {llm_score:.2f} vs {ml_score:.2f})."

        elif strategy == RoutingStrategy.HYBRID:
            ml_perf = self.performance_tracker.get_ml_score()
            # Calibrated formula for ~90% ML / 10% LLM routing
            ml_score = (1.0 - complexity) * 0.4 + (1.0 - length / 8000) * 0.2 + ml_perf * 0.4
            # Use confidence-based escalation: if ML confidence would be low, route to LLM
            # This creates a more intelligent 90/10 split based on document difficulty  
            if ml_score > 0.65:  # Lowered threshold slightly to get closer to 90% ML
                 ctype, reason = ClassifierType.ML, f"Hybrid score ({ml_score:.2f}) favors ML."
            else:  # Complex/long documents route to LLM
                 ctype, reason = ClassifierType.LLM, f"Hybrid score ({ml_score:.2f}) favors LLM."
        
        else: # SIMPLE_SPLIT
            if random.random() < 0.8: # 80% ML
                ctype, reason = ClassifierType.ML, "Random 80/20 split."
            else:
                ctype, reason = ClassifierType.LLM, "Random 80/20 split."

        if (ctype == ClassifierType.ML and not self.ml_classifier):
            ctype = ClassifierType.LLM
            reason += f" (Forced fallback as ML is unavailable)."
        if (ctype == ClassifierType.LLM and not self.llm_classifier):
            ctype = ClassifierType.ML
            reason += f" (Forced fallback as LLM is unavailable)."

        decision_time_ms = (time.time() - start_time) * 1000
        return RoutingDecision(ctype, reason, decision_time_ms, strategy)

    def _classify_with_ml(self, metadata: Dict[str, Any]) -> Tuple[ClassificationResult, float]:
        if not self.ml_classifier: raise RuntimeError("ML classifier not available.")
        filename = metadata.get('filename')
        if not filename: raise ValueError("ML classifier requires a 'filename'.")
        
        start_time = time.time()
        predictions = self.ml_classifier.predict([filename])
        proc_time = (time.time() - start_time) * 1000
        
        label, confidence = predictions[0]
        result = ClassificationResult(DocumentCategory(label.lower()), float(confidence), f"ML prediction on filename: '{filename}'", proc_time)
        return result, proc_time

    def _classify_with_llm(self, document_content: str, metadata: Dict[str, Any]) -> Tuple[ClassificationResult, float]:
        if not self.llm_classifier: raise RuntimeError("LLM classifier not available.")
        start_time = time.time()
        result = self.llm_classifier.classify_document(document_content, metadata)
        proc_time = (time.time() - start_time) * 1000
        return result, proc_time

    def classify_document(self, document_content: str, metadata: Dict[str, Any], strategy: str = None) -> AgentClassificationResult:
        if not self.ml_classifier and not self.llm_classifier:
            raise RuntimeError("No classifiers are available.")
        
        strat_enum = RoutingStrategy(strategy) if strategy else RoutingStrategy(self.config['default_strategy'])
        routing_decision = self._make_routing_decision(document_content, strat_enum)
        
        fallback_used = False
        escalated_to_llm = False

        try:
            # --- STAGE 1: Initial Classification Attempt ---
            if routing_decision.classifier_type == ClassifierType.LLM:
                result, proc_time = self._classify_with_llm(document_content, metadata)
                self.performance_tracker.record_llm_success(proc_time)
            else: # Initial route is ML
                result, proc_time = self._classify_with_ml(metadata)
                self.performance_tracker.record_ml_success(proc_time)

                # --- STAGE 2: Confidence Review and Potential Escalation ---
                if result.confidence < self.config['ml_confidence_escalation_threshold']:
                    logger.info(f"ML confidence ({result.confidence:.2f}) is below threshold. Escalating to LLM.")
                    escalated_to_llm = True
                    original_ml_reasoning = result.reasoning
                    
                    # Call the LLM for a final decision
                    result, llm_proc_time = self._classify_with_llm(document_content, metadata)
                    
                    # Update the final report details
                    result.reasoning = f"Escalated from ML. Initial guess: {original_ml_reasoning}. Final LLM reason: {result.reasoning}"
                    proc_time += llm_proc_time # Add the LLM time to the total
                    
        except Exception as e:
            logger.warning(f"Classifier {routing_decision.classifier_type.value} failed: {e}. Attempting fallback.")
            fallback_used = True
            try:
                if routing_decision.classifier_type == ClassifierType.LLM and self.ml_classifier:
                    result, proc_time = self._classify_with_ml(metadata)
                elif routing_decision.classifier_type == ClassifierType.ML and self.llm_classifier:
                    result, proc_time = self._classify_with_llm(document_content, metadata)
                else:
                    raise e # Re-raise if no fallback is possible
            except Exception as fallback_e:
                logger.error(f"Fallback classifier also failed: {fallback_e}")
                result = ClassificationResult(DocumentCategory.LETTER, 0.0, str(fallback_e), 0, None)
                proc_time = 0
        
        final_classifier_used = ClassifierType.LLM if escalated_to_llm else routing_decision.classifier_type
        if escalated_to_llm:
            result.reasoning = "[ESCALATED] " + result.reasoning

        return AgentClassificationResult(result.category, result.confidence, result.reasoning,
                                       final_classifier_used, proc_time, routing_decision, fallback_used)