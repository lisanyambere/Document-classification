import os
import time
import json
import logging
from typing import Dict, List, Optional, Any, Union, Tuple
from dataclasses import dataclass
from enum import Enum
import numpy as np
import joblib
from collections import defaultdict, deque

from document_classifier import DocumentClassifier
from llm_classifier import LLMDocumentClassifier, ClassificationResult, DocumentCategory

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class ClassifierType(Enum):
    """Types of classifiers available"""
    ML = "ml"
    LLM = "llm"

class RoutingStrategy(Enum):
    """Routing strategies for classifier selection"""
    SIMPLE_SPLIT = "simple_split"
    DOCUMENT_LENGTH = "document_length"
    CONTENT_COMPLEXITY = "content_complexity"
    PERFORMANCE_BASED = "performance_based"
    CONFIDENCE_BASED = "confidence_based"
    HYBRID = "hybrid"

@dataclass
class RoutingDecision:
    """Result of routing decision"""
    classifier_type: ClassifierType
    confidence: float
    reasoning: str
    strategy_used: RoutingStrategy
    decision_time_ms: float

@dataclass
class AuditTrail:
    """Audit trail for classification decisions"""
    timestamp: float
    document_id: str
    classifier_used: ClassifierType
    category: DocumentCategory
    confidence: float
    reasoning: str
    cost_estimate: float
    user_correction: Optional[str] = None
    correction_timestamp: Optional[float] = None

@dataclass
class AgentClassificationResult:
    """Enhanced classification result from the agent"""
    category: DocumentCategory
    confidence: float
    reasoning: str
    classifier_used: ClassifierType
    processing_time_ms: float
    routing_decision: RoutingDecision
    audit_trail: AuditTrail
    fallback_used: bool = False

class DocumentComplexityAnalyzer:
    """Analyzes document complexity to inform routing decisions"""
    
    @staticmethod
    def analyze_complexity(document_content: str, metadata: Dict[str, Any] = None) -> Dict[str, Any]:
        """Analyze document complexity metrics"""
        if not document_content:
            return {"complexity_score": 0.0, "metrics": {}}
        
        # Basic text metrics
        char_count = len(document_content)
        word_count = len(document_content.split())
        line_count = len(document_content.split('\n'))
        
        # Content analysis
        unique_words = len(set(document_content.lower().split()))
        vocab_diversity = unique_words / word_count if word_count > 0 else 0
        
        # Special character analysis
        special_chars = sum(1 for c in document_content if not c.isalnum() and not c.isspace())
        special_char_ratio = special_chars / char_count if char_count > 0 else 0
        
        # Structure analysis
        has_structured_data = any(marker in document_content.lower() for marker in [
            'invoice', 'receipt', 'total:', 'amount:', 'date:', 'from:', 'to:', 'subject:'
        ])
        
        # Technical content indicators
        has_technical_content = any(term in document_content.lower() for term in [
            'specification', 'technical', 'algorithm', 'method', 'analysis', 'report'
        ])
        
        # Calculate complexity score (0-1 scale)
        complexity_factors = [
            min(word_count / 1000, 1.0) * 0.3,  # Length factor
            vocab_diversity * 0.2,  # Vocabulary diversity
            special_char_ratio * 0.2,  # Special characters
            (1.0 if has_structured_data else 0.0) * 0.15,  # Structured data
            (1.0 if has_technical_content else 0.0) * 0.15  # Technical content
        ]
        
        complexity_score = sum(complexity_factors)
        
        metrics = {
            "char_count": char_count,
            "word_count": word_count,
            "line_count": line_count,
            "unique_words": unique_words,
            "vocab_diversity": vocab_diversity,
            "special_char_ratio": special_char_ratio,
            "has_structured_data": has_structured_data,
            "has_technical_content": has_technical_content
        }
        
        return {
            "complexity_score": complexity_score,
            "metrics": metrics
        }

class PerformanceTracker:
    """Tracks performance of different classifiers for learning"""
    
    def __init__(self, history_size: int = 1000):
        self.history_size = history_size
        self.ml_history = deque(maxlen=history_size)
        self.llm_history = deque(maxlen=history_size)
        self.routing_history = deque(maxlen=history_size)
        
    def record_ml_result(self, document_length: int, complexity: float, 
                        processing_time: float, success: bool):
        """Record ML classifier performance"""
        self.ml_history.append({
            'timestamp': time.time(),
            'document_length': document_length,
            'complexity': complexity,
            'processing_time': processing_time,
            'success': success
        })
    
    def record_llm_result(self, document_length: int, complexity: float,
                         processing_time: float, confidence: float, success: bool):
        """Record LLM classifier performance"""
        self.llm_history.append({
            'timestamp': time.time(),
            'document_length': document_length,
            'complexity': complexity,
            'processing_time': processing_time,
            'confidence': confidence,
            'success': success
        })
    
    def record_routing_decision(self, decision: RoutingDecision, 
                              document_length: int, complexity: float):
        """Record routing decision"""
        self.routing_history.append({
            'timestamp': time.time(),
            'classifier_type': decision.classifier_type.value,
            'confidence': decision.confidence,
            'strategy_used': decision.strategy_used.value,
            'decision_time_ms': decision.decision_time_ms,
            'document_length': document_length,
            'complexity': complexity
        })
    
    def get_ml_performance_stats(self) -> Dict[str, float]:
        """Get ML classifier performance statistics"""
        if not self.ml_history:
            return {"avg_processing_time": 0.0, "success_rate": 0.0, "sample_count": 0}
        
        recent_results = list(self.ml_history)[-100:]  # Last 100 results
        
        avg_processing_time = np.mean([r['processing_time'] for r in recent_results])
        success_rate = np.mean([r['success'] for r in recent_results])
        
        return {
            "avg_processing_time": avg_processing_time,
            "success_rate": success_rate,
            "sample_count": len(recent_results)
        }
    
    def get_llm_performance_stats(self) -> Dict[str, float]:
        """Get LLM classifier performance statistics"""
        if not self.llm_history:
            return {"avg_processing_time": 0.0, "avg_confidence": 0.0, 
                   "success_rate": 0.0, "sample_count": 0}
        
        recent_results = list(self.llm_history)[-100:]  # Last 100 results
        
        avg_processing_time = np.mean([r['processing_time'] for r in recent_results])
        avg_confidence = np.mean([r['confidence'] for r in recent_results])
        success_rate = np.mean([r['success'] for r in recent_results])
        
        return {
            "avg_processing_time": avg_processing_time,
            "avg_confidence": avg_confidence,
            "success_rate": success_rate,
            "sample_count": len(recent_results)
        }

class DocumentClassificationAgent:
    """Intelligent routing agent for document classification"""
    
    def __init__(self, config_path: str = None):
        """Initialize the classification agent"""
        
        # Simple configuration
        self.ml_percentage = 90  # 90% ML, 10% LLM
        
        # Initialize classifiers
        self.ml_classifier = None
        self.llm_classifier = None
        
        # Audit trail storage
        self.audit_trails = []
        
        # Performance metrics
        self.metrics = {
            "total_documents": 0,
            "ml_documents": 0,
            "llm_documents": 0,
            "start_time": time.time()
        }
        
        # Initialize performance tracker
        self.performance_tracker = PerformanceTracker()
        
        # Load configuration
        self.config = self._load_config(config_path)
        
        # Load classifiers
        self._initialize_classifiers()
        
        logger.info("Document Classification Agent initialized")
    
    def _load_config(self, config_path: str = None) -> Dict[str, Any]:
        """Load agent configuration"""
        default_config = {
            # Routing thresholds
            "ml_confidence_threshold": 0.7,
            "llm_confidence_threshold": 0.8,
            "short_document_threshold": 500,  # characters
            "long_document_threshold": 5000,  # characters
            "complexity_threshold": 0.6,
            
            # Performance weights
            "processing_time_weight": 0.3,
            "confidence_weight": 0.4,
            "success_rate_weight": 0.3,
            
            # Fallback settings
            "enable_fallback": True,
            "max_retries": 2,
            
            # Strategy settings
            "default_strategy": "hybrid",
            "performance_history_size": 1000,
            
            # Model paths
            "ml_model_dir": "models",
            "ml_best_model_path": "models/best_model.pkl",
            "ml_vectorizer_path": "models/vectorizer.pkl",
            "ml_label_encoder_path": "models/label_encoder.pkl"
        }
        
        if config_path and os.path.exists(config_path):
            try:
                with open(config_path, 'r') as f:
                    user_config = json.load(f)
                default_config.update(user_config)
                logger.info(f"Loaded configuration from {config_path}")
            except Exception as e:
                logger.warning(f"Failed to load config from {config_path}: {e}")
        
        return default_config
    
    def _initialize_classifiers(self):
        """Initialize both ML and LLM classifiers"""
        
        # Initialize ML classifier
        try:
            self.ml_classifier = DocumentClassifier()
            
            # Try to load pre-trained models
            model_paths = {
                "best_model": "models/best_model.pkl",
                "vectorizer": "models/vectorizer.pkl",
                "label_encoder": "models/label_encoder.pkl"
            }
            
            if all(os.path.exists(path) for path in model_paths.values()):
                self.ml_classifier.best_model = joblib.load(model_paths["best_model"])
                self.ml_classifier.vectorizer = joblib.load(model_paths["vectorizer"])
                self.ml_classifier.label_encoder = joblib.load(model_paths["label_encoder"])
                logger.info("ML classifier loaded with pre-trained models")
            else:
                logger.warning("ML classifier initialized but no pre-trained models found")
                
        except Exception as e:
            logger.error(f"Failed to initialize ML classifier: {e}")
            self.ml_classifier = None
        
        # Initialize LLM classifier
        try:
            self.llm_classifier = LLMDocumentClassifier()
            logger.info("LLM classifier initialized successfully")
        except Exception as e:
            logger.error(f"Failed to initialize LLM classifier: {e}")
            self.llm_classifier = None
        
        # Check if at least one classifier is available
        if not self.ml_classifier and not self.llm_classifier:
            raise RuntimeError("No classifiers available - both ML and LLM initialization failed")
    
    def _make_routing_decision(self, document_content: str, 
                             metadata: Dict[str, Any] = None,
                             strategy: RoutingStrategy = None) -> RoutingDecision:
        """Intelligent routing decision based on document characteristics"""
        start_time = time.time()
        
        # Analyze document complexity
        complexity_analysis = DocumentComplexityAnalyzer.analyze_complexity(document_content, metadata)
        complexity_score = complexity_analysis["complexity_score"]
        document_length = len(document_content)
        
        # Get performance stats
        ml_stats = self.performance_tracker.get_ml_performance_stats()
        llm_stats = self.performance_tracker.get_llm_performance_stats()
        
        # Use hybrid routing by default
        if strategy is None:
            strategy = RoutingStrategy.HYBRID
            
        # Route based on strategy
        if strategy == RoutingStrategy.HYBRID:
            decision = self._route_hybrid(document_content, complexity_score, document_length, ml_stats, llm_stats)
        elif strategy == RoutingStrategy.DOCUMENT_LENGTH:
            decision = self._route_by_length(document_length)
        elif strategy == RoutingStrategy.CONTENT_COMPLEXITY:
            decision = self._route_by_complexity(complexity_score)
        elif strategy == RoutingStrategy.PERFORMANCE_BASED:
            decision = self._route_by_performance(ml_stats, llm_stats)
        elif strategy == RoutingStrategy.CONFIDENCE_BASED:
            decision = self._route_by_confidence(document_content, complexity_score)
        else:  # SIMPLE_SPLIT
            import random
            use_llm = random.randint(1, 100) > self.ml_percentage
            decision = RoutingDecision(
                classifier_type=ClassifierType.LLM if use_llm else ClassifierType.ML,
                confidence=0.8 if use_llm else 0.9,
                reasoning=f"Random selection ({'LLM' if use_llm else 'ML'})",
                strategy_used=RoutingStrategy.SIMPLE_SPLIT,
                decision_time_ms=0.0
            )
        
        # Update decision timing
        decision.decision_time_ms = (time.time() - start_time) * 1000
        
        return decision
    
    def _route_by_length(self, document_length: int) -> RoutingDecision:
        """Route based on document length"""
        if document_length < self.config["short_document_threshold"]:
            return RoutingDecision(
                classifier_type=ClassifierType.ML,
                confidence=0.8,
                reasoning=f"Short document ({document_length} chars) - ML classifier preferred",
                strategy_used=RoutingStrategy.DOCUMENT_LENGTH,
                decision_time_ms=0.0
            )
        elif document_length > self.config["long_document_threshold"]:
            return RoutingDecision(
                classifier_type=ClassifierType.LLM,
                confidence=0.7,
                reasoning=f"Long document ({document_length} chars) - LLM with sampling preferred",
                strategy_used=RoutingStrategy.DOCUMENT_LENGTH,
                decision_time_ms=0.0
            )
        else:
            return RoutingDecision(
                classifier_type=ClassifierType.ML,
                confidence=0.6,
                reasoning=f"Medium document ({document_length} chars) - ML classifier preferred",
                strategy_used=RoutingStrategy.DOCUMENT_LENGTH,
                decision_time_ms=0.0
            )
    
    def _route_by_complexity(self, complexity_score: float) -> RoutingDecision:
        """Route based on content complexity"""
        if complexity_score > self.config["complexity_threshold"]:
            return RoutingDecision(
                classifier_type=ClassifierType.LLM,
                confidence=0.8,
                reasoning=f"Complex document (score: {complexity_score:.2f}) - LLM preferred",
                strategy_used=RoutingStrategy.CONTENT_COMPLEXITY,
                decision_time_ms=0.0
            )
        else:
            return RoutingDecision(
                classifier_type=ClassifierType.ML,
                confidence=0.7,
                reasoning=f"Simple document (score: {complexity_score:.2f}) - ML preferred",
                strategy_used=RoutingStrategy.CONTENT_COMPLEXITY,
                decision_time_ms=0.0
            )
    
    def _route_by_performance(self, ml_stats: Dict, llm_stats: Dict) -> RoutingDecision:
        """Route based on historical performance"""
        if not ml_stats["sample_count"] and not llm_stats["sample_count"]:
            # No history - default to ML
            return RoutingDecision(
                classifier_type=ClassifierType.ML,
                confidence=0.5,
                reasoning="No performance history - defaulting to ML",
                strategy_used=RoutingStrategy.PERFORMANCE_BASED,
                decision_time_ms=0.0
            )
        
        # Calculate performance scores
        ml_score = self._calculate_performance_score(ml_stats)
        llm_score = self._calculate_performance_score(llm_stats)
        
        if ml_score > llm_score:
            return RoutingDecision(
                classifier_type=ClassifierType.ML,
                confidence=min(ml_score, 0.9),
                reasoning=f"ML performance better (ML: {ml_score:.2f}, LLM: {llm_score:.2f})",
                strategy_used=RoutingStrategy.PERFORMANCE_BASED,
                decision_time_ms=0.0
            )
        else:
            return RoutingDecision(
                classifier_type=ClassifierType.LLM,
                confidence=min(llm_score, 0.9),
                reasoning=f"LLM performance better (ML: {ml_score:.2f}, LLM: {llm_score:.2f})",
                strategy_used=RoutingStrategy.PERFORMANCE_BASED,
                decision_time_ms=0.0
            )
    
    def _route_by_confidence(self, document_content: str, complexity_score: float) -> RoutingDecision:
        """Route based on expected confidence"""
        # Heuristic: complex documents likely need LLM for higher confidence
        if complexity_score > 0.7:
            return RoutingDecision(
                classifier_type=ClassifierType.LLM,
                confidence=0.8,
                reasoning="High complexity document - LLM likely more confident",
                strategy_used=RoutingStrategy.CONFIDENCE_BASED,
                decision_time_ms=0.0
            )
        else:
            return RoutingDecision(
                classifier_type=ClassifierType.ML,
                confidence=0.7,
                reasoning="Low complexity document - ML sufficient",
                strategy_used=RoutingStrategy.CONFIDENCE_BASED,
                decision_time_ms=0.0
            )
    
    def _route_hybrid(self, document_content: str, complexity_score: float,
                     document_length: int, ml_stats: Dict, llm_stats: Dict) -> RoutingDecision:
        """Hybrid routing combining multiple factors"""
        
        # Factor 1: Document length
        length_score_ml = 1.0 if document_length < 2000 else max(0.2, 1.0 - (document_length - 2000) / 8000)
        length_score_llm = max(0.3, min(1.0, document_length / 5000))
        
        # Factor 2: Complexity
        complexity_score_ml = max(0.3, 1.0 - complexity_score)
        complexity_score_llm = max(0.4, complexity_score * 1.2)
        
        # Factor 3: Performance history
        ml_perf_score = self._calculate_performance_score(ml_stats) if ml_stats["sample_count"] > 10 else 0.7
        llm_perf_score = self._calculate_performance_score(llm_stats) if llm_stats["sample_count"] > 10 else 0.6
        
        # Factor 4: Availability
        ml_available = self.ml_classifier is not None and hasattr(self.ml_classifier, 'best_model') and self.ml_classifier.best_model is not None
        llm_available = self.llm_classifier is not None
        
        # Calculate weighted scores
        weights = {
            'length': 0.25,
            'complexity': 0.35,
            'performance': 0.3,
            'availability': 0.1
        }
        
        ml_total_score = (
            length_score_ml * weights['length'] +
            complexity_score_ml * weights['complexity'] +
            ml_perf_score * weights['performance'] +
            (1.0 if ml_available else 0.0) * weights['availability']
        )
        
        llm_total_score = (
            length_score_llm * weights['length'] +
            complexity_score_llm * weights['complexity'] +
            llm_perf_score * weights['performance'] +
            (1.0 if llm_available else 0.0) * weights['availability']
        )
        
        # Make decision
        if ml_total_score > llm_total_score:
            return RoutingDecision(
                classifier_type=ClassifierType.ML,
                confidence=min(ml_total_score, 0.95),
                reasoning=f"Hybrid analysis favors ML (ML: {ml_total_score:.2f}, LLM: {llm_total_score:.2f})",
                strategy_used=RoutingStrategy.HYBRID,
                decision_time_ms=0.0
            )
        else:
            return RoutingDecision(
                classifier_type=ClassifierType.LLM,
                confidence=min(llm_total_score, 0.95),
                reasoning=f"Hybrid analysis favors LLM (ML: {ml_total_score:.2f}, LLM: {llm_total_score:.2f})",
                strategy_used=RoutingStrategy.HYBRID,
                decision_time_ms=0.0
            )
    
    def _calculate_performance_score(self, stats: Dict) -> float:
        """Calculate performance score from statistics"""
        if stats["sample_count"] == 0:
            return 0.5  # Default score
        
        # Normalize processing time (lower is better)
        processing_time_score = max(0.1, 1.0 - min(stats["avg_processing_time"] / 5000, 1.0))
        
        # Success rate (higher is better)
        success_rate_score = stats["success_rate"]
        
        # Confidence score (for LLM only)
        confidence_score = stats.get("avg_confidence", 0.7)
        
        # Weighted combination
        if "avg_confidence" in stats:
            # LLM stats
            score = (
                processing_time_score * self.config["processing_time_weight"] +
                confidence_score * self.config["confidence_weight"] +
                success_rate_score * self.config["success_rate_weight"]
            )
        else:
            # ML stats
            score = (
                processing_time_score * (self.config["processing_time_weight"] + self.config["confidence_weight"]) +
                success_rate_score * self.config["success_rate_weight"]
            )
        
        return max(0.1, min(1.0, score))
    
    def classify_document(self, document_content: str, metadata: Dict[str, Any] = None,
                         strategy: RoutingStrategy = None, document_id: str = None) -> AgentClassificationResult:
        """Classify document using intelligent routing"""
        
        # Generate document ID if not provided
        if not document_id:
            document_id = f"doc_{int(time.time() * 1000)}"
        
        # Make routing decision
        routing_decision = self._make_routing_decision(document_content, metadata, strategy)
        
        # Update metrics
        self.metrics["total_documents"] += 1
        if routing_decision.classifier_type == ClassifierType.LLM:
            self.metrics["llm_documents"] += 1
        else:
            self.metrics["ml_documents"] += 1
        
        fallback_used = False
        
        try:
            # Use selected classifier
            if routing_decision.classifier_type == ClassifierType.LLM:
                result = self._classify_with_llm(document_content, metadata)
            else:
                result = self._classify_with_ml(document_content, metadata)
            
        except Exception as e:
            logger.warning(f"Primary classifier failed: {e}")
            
            # Try fallback
            try:
                fallback_type = ClassifierType.ML if routing_decision.classifier_type == ClassifierType.LLM else ClassifierType.LLM
                logger.info(f"Attempting fallback to {fallback_type.value}")
                
                if fallback_type == ClassifierType.LLM:
                    result = self._classify_with_llm(document_content, metadata)
                else:
                    result = self._classify_with_ml(document_content, metadata)
                
                fallback_used = True
                routing_decision.classifier_type = fallback_type
                
            except Exception as fallback_error:
                logger.error(f"Fallback classifier also failed: {fallback_error}")
                
                # Return default result  
                return AgentClassificationResult(
                    category=DocumentCategory.LETTER,
                    confidence=0.0,
                    reasoning=f"Both classifiers failed: {str(e)}, {str(fallback_error)}",
                    classifier_used=routing_decision.classifier_type,
                    processing_time_ms=0.0,
                    routing_decision=routing_decision,
                    audit_trail=AuditTrail(
                        timestamp=time.time(),
                        document_id=document_id,
                        classifier_used=routing_decision.classifier_type,
                        category=DocumentCategory.LETTER,
                        confidence=0.0,
                        reasoning="Classification failed",
                        cost_estimate=0.0
                    ),
                    fallback_used=True
                )
        
        # Create audit trail
        audit_trail = AuditTrail(
            timestamp=time.time(),
            document_id=document_id,
            classifier_used=routing_decision.classifier_type,
            category=result.category,
            confidence=result.confidence,
            reasoning=result.reasoning,
            cost_estimate=0.0  # Manual calculation
        )
        
        # Store audit trail
        self.audit_trails.append(audit_trail)
        
        # Create agent result
        agent_result = AgentClassificationResult(
            category=result.category,
            confidence=result.confidence,
            reasoning=result.reasoning,
            classifier_used=routing_decision.classifier_type,
            processing_time_ms=result.processing_time_ms,
            routing_decision=routing_decision,
            audit_trail=audit_trail,
            fallback_used=fallback_used
        )
        
        return agent_result
    
    def _classify_with_llm(self, document_content: str, metadata: Dict[str, Any] = None) -> AgentClassificationResult:
        """Classify using LLM classifier"""
        if not self.llm_classifier:
            raise RuntimeError("LLM classifier not available")
        
        llm_result = self.llm_classifier.classify_document(document_content, metadata)
        
        return AgentClassificationResult(
            category=llm_result.category,
            confidence=llm_result.confidence,
            reasoning=llm_result.reasoning,
            classifier_used=ClassifierType.LLM,
            processing_time_ms=llm_result.processing_time_ms,
            routing_decision=None,  # Will be set by caller
            audit_trail=None,  # Will be set by caller
            fallback_used=False
        )
    
    def _classify_with_ml(self, document_content: str, metadata: Dict[str, Any] = None) -> AgentClassificationResult:
        """Classify using ML classifier"""
        if not self.ml_classifier or not hasattr(self.ml_classifier, 'best_model') or not self.ml_classifier.best_model:
            raise RuntimeError("ML classifier not available or not trained")
        
        start_time = time.time()
        
        # Extract filename from metadata
        if not metadata or 'filename' not in metadata:
            raise RuntimeError("ML classifier requires filename in metadata")
        
        filename = metadata['filename']
        
        try:
            predictions = self.ml_classifier.predict([filename])
            predicted_category = DocumentCategory(predictions[0].lower())
            
            processing_time_ms = (time.time() - start_time) * 1000
            
            return AgentClassificationResult(
                category=predicted_category,
                confidence=0.75,  # ML classifier doesn't provide confidence, use default
                reasoning=f"ML classifier prediction based on filename pattern: {filename}",
                classifier_used=ClassifierType.ML,
                processing_time_ms=processing_time_ms,
                routing_decision=None,  # Will be set by caller
                audit_trail=None,  # Will be set by caller
                fallback_used=False
            )
            
        except Exception as e:
            raise RuntimeError(f"ML classification failed: {str(e)}")
    
    def get_performance_summary(self) -> Dict[str, Any]:
        """Get comprehensive performance summary"""
        ml_stats = self.performance_tracker.get_ml_performance_stats()
        llm_stats = self.performance_tracker.get_llm_performance_stats()
        
        # Routing statistics
        routing_history = list(self.performance_tracker.routing_history)
        if routing_history:
            ml_route_count = sum(1 for r in routing_history if r['classifier_type'] == 'ml')
            llm_route_count = sum(1 for r in routing_history if r['classifier_type'] == 'llm')
            avg_decision_time = np.mean([r['decision_time_ms'] for r in routing_history])
        else:
            ml_route_count = llm_route_count = avg_decision_time = 0
        
        return {
            "ml_performance": ml_stats,
            "llm_performance": llm_stats,
            "routing_stats": {
                "total_decisions": len(routing_history),
                "ml_routes": ml_route_count,
                "llm_routes": llm_route_count,
                "ml_route_percentage": (ml_route_count / len(routing_history) * 100) if routing_history else 0,
                "avg_decision_time_ms": avg_decision_time
            },
            "classifier_availability": {
                "ml_available": self.ml_classifier is not None and hasattr(self.ml_classifier, 'best_model') and self.ml_classifier.best_model is not None,
                "llm_available": self.llm_classifier is not None
            },
            "config": self.config
        }
    
    def save_performance_data(self, filepath: str):
        """Save performance tracking data"""
        data = {
            "ml_history": list(self.performance_tracker.ml_history),
            "llm_history": list(self.performance_tracker.llm_history),
            "routing_history": list(self.performance_tracker.routing_history),
            "config": self.config
        }
        
        with open(filepath, 'w') as f:
            json.dump(data, f, indent=2, default=str)
        
        logger.info(f"Performance data saved to {filepath}")
    
    def load_performance_data(self, filepath: str):
        """Load performance tracking data"""
        try:
            with open(filepath, 'r') as f:
                data = json.load(f)
            
            # Restore history
            for record in data.get("ml_history", []):
                self.performance_tracker.ml_history.append(record)
            
            for record in data.get("llm_history", []):
                self.performance_tracker.llm_history.append(record)
            
            for record in data.get("routing_history", []):
                self.performance_tracker.routing_history.append(record)
            
            logger.info(f"Performance data loaded from {filepath}")
            
        except Exception as e:
            logger.error(f"Failed to load performance data: {e}")

# Example usage and testing
if __name__ == "__main__":
    try:
        # Initialize agent
        agent = DocumentClassificationAgent()
        
        # Test classification
        test_document = """
        Dear Mr. Johnson,
        
        I am writing to follow up on our meeting last week regarding the quarterly budget review.
        As discussed, we need to allocate additional funds for the marketing campaign.
        
        Please find attached the detailed budget breakdown for Q2 2024.
        
        Best regards,
        Sarah Smith
        Marketing Director
        """
        
        test_metadata = {
            "filename": "budget_letter_q2_2024.pdf",
            "sender": "sarah.smith@company.com"
        }
        
        print("Testing document classification agent...")
        result = agent.classify_document(test_document, test_metadata)
        
        print(f"\nClassification Result:")
        print(f"Category: {result.category.value}")
        print(f"Confidence: {result.confidence:.3f}")
        print(f"Classifier Used: {result.classifier_used.value}")
        print(f"Processing Time: {result.processing_time_ms:.2f}ms")
        print(f"Fallback Used: {result.fallback_used}")
        print(f"Reasoning: {result.reasoning}")
        print(f"\nRouting Decision:")
        print(f"Strategy: {result.routing_decision.strategy_used.value}")
        print(f"Decision Confidence: {result.routing_decision.confidence:.3f}")
        print(f"Decision Time: {result.routing_decision.decision_time_ms:.2f}ms")
        print(f"Routing Reasoning: {result.routing_decision.reasoning}")
        
        # Show performance summary
        print(f"\nPerformance Summary:")
        summary = agent.get_performance_summary()
        print(json.dumps(summary, indent=2, default=str))
        
    except Exception as e:
        print(f"Error: {e}")
        import traceback
        traceback.print_exc()