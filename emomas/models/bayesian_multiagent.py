"""
Bayesian Multi-Agent System for Optimizing Emotional Transitions
Combines Game Theory, Online RL, and Emotional Coherence agents
using Bayesian probability to optimize emotional state transitions in negotiations
"""

import math
import numpy as np
from typing import Dict, List, Any, Tuple, Optional
from dataclasses import dataclass
from models.base_model import BaseEmotionModel
import json
from datetime import datetime
from collections import defaultdict
import warnings
from utils.statistical_analysis import enhance_results_with_statistics, format_ci_results
from models import q_state
from models import coherence_distiller
from llm.vllm_client import clamp_temperature
from llm import time_parse
warnings.filterwarnings('ignore')

# Maps each specialist AgentPrediction.agent_name to the short key the
# calibrated proper-scoring weights use (coherence_distiller._SPECIALISTS).
_AGENT_TO_SPECIALIST = {
    'GameTheory': 'gt',
    'OnlineRL': 'rl',
    'EmotionalCoherence': 'coherence',
}


def _prediction_distribution(target_emotion: str, confidence: float) -> np.ndarray:
    """A bounded 7-way distribution standing in for a specialist's belief: the
    recommended emotion gets its (clipped) confidence, the rest share the
    remainder uniformly. Used only by the calibrated scorer, so the default
    (agreement-based) path is unaffected."""
    p = np.full(N_EMOTIONS, 0.0, dtype=float)
    conf = float(np.clip(confidence, 1e-3, 1.0 - 1e-3))
    idx = EMOTION_TO_IDX.get(target_emotion, EMOTION_TO_IDX['N'])
    p[:] = (1.0 - conf) / (N_EMOTIONS - 1)
    p[idx] = conf
    return p

# Emotion definitions matching your paper
EMOTIONS = ['J', 'S', 'A', 'F', 'Su', 'D', 'N']  # Joy, Sadness, Anger, Fear, Surprise, Disgust, Neutral
EMOTION_NAMES = {
    'J': 'Joy', 'S': 'Sadness', 'A': 'Anger', 'F': 'Fear', 
    'Su': 'Surprise', 'D': 'Disgust', 'N': 'Neutral'
}
N_EMOTIONS = len(EMOTIONS)
EMOTION_TO_IDX = {e: i for i, e in enumerate(EMOTIONS)}
IDX_TO_EMOTION = {i: e for i, e in enumerate(EMOTIONS)}

# Payoff matrix from your paper Table 2
PAYOFF_MATRIX = np.array([
    # J    S    A    F    Su   D    N
    [(4,4), (2,3), (1,2), (2,1), (3,3), (2,2), (3,3)],  # J
    [(3,2), (3,3), (1,2), (2,1), (2,2), (1,1), (2,3)],  # S
    [(2,1), (2,1), (1,1), (1,0), (1,2), (0,1), (1,2)],  # A
    [(1,2), (1,2), (0,1), (2,2), (1,2), (0,1), (2,3)],  # F
    [(3,3), (2,2), (2,1), (2,1), (4,4), (1,2), (3,3)],  # Su
    [(2,2), (1,1), (1,0), (1,0), (2,1), (2,2), (2,2)],  # D
    [(3,3), (2,3), (2,1), (3,2), (3,3), (2,2), (3,3)],  # N
])

# # HMM parameters from your paper Table 1 (commented out as not used)
# TRANSITION_PROBS = np.array([
#     # J    S    A    F    Su   D    N
#     [0.50, 0.10, 0.05, 0.05, 0.20, 0.05, 0.05],  # J
#     [0.20, 0.40, 0.10, 0.10, 0.05, 0.10, 0.05],  # S
#     [0.10, 0.20, 0.40, 0.10, 0.05, 0.10, 0.05],  # A
#     [0.10, 0.20, 0.10, 0.40, 0.05, 0.10, 0.05],  # F
#     [0.30, 0.05, 0.05, 0.05, 0.50, 0.05, 0.05],  # Su
#     [0.10, 0.20, 0.10, 0.10, 0.05, 0.40, 0.05],  # D
#     [0.20, 0.10, 0.05, 0.05, 0.20, 0.05, 0.35],  # N
# ])

# # Emission probabilities: P(client_emotion | agent_emotion)
# EMISSION_PROBS = np.array([
#     # J    S    A    F    Su   D    N
#     [0.60, 0.05, 0.05, 0.05, 0.10, 0.05, 0.10],  # J
#     [0.05, 0.50, 0.20, 0.10, 0.05, 0.05, 0.05],  # S
#     [0.05, 0.20, 0.50, 0.10, 0.05, 0.05, 0.05],  # A
#     [0.05, 0.20, 0.10, 0.50, 0.05, 0.05, 0.05],  # F
#     [0.10, 0.05, 0.05, 0.05, 0.60, 0.05, 0.10],  # Su
#     [0.05, 0.10, 0.20, 0.10, 0.05, 0.50, 0.05],  # D
#     [0.10, 0.10, 0.10, 0.10, 0.10, 0.10, 0.40],  # N
# ])

# # Hidden states for HMM (commented out as not used)
# HIDDEN_STATES = ['Cooperative', 'Confrontational', 'Distressed', 'Strategic']
# N_HIDDEN_STATES = len(HIDDEN_STATES)
# STATE_TO_IDX = {s: i for i, s in enumerate(HIDDEN_STATES)}

@dataclass
class AgentPrediction:
    """Prediction from a single agent for emotional transition"""
    agent_name: str
    target_emotion: str  # Emotion to transition TO (in EMOTIONS format)
    confidence: float
    reasoning: str
    transition_value: float  # Value of this specific transition
    context_features: Dict[str, Any]

@dataclass
class TransitionContext:
    """Context for emotional transition optimization"""
    current_emotion: str  # Current agent emotion
    debtor_emotion: str   # Current debtor emotion
    negotiation_phase: str  # 'early', 'middle', 'late', 'crisis'
    round_number: int
    emotional_history: List[str]  # List of emotion symbols
    debt_amount: float
    recent_success_rate: float
    gap_size: float  # Offer gap, in the scenario's own unit (days / minutes)
    # Unit-free gap category from the negotiator (gap vs target, llm/time_parse.py).
    # None -> legacy rule gap_size > 20, which only makes sense for days.
    gap_large: Optional[bool] = None
    # The character's private Bayesian read of its counterpart (character/
    # manipulation.py): True = counterpart likely manipulating. None (every
    # non-character caller) leaves the context key exactly as before.
    opp_manip: Optional[bool] = None
    # 4-tier gap bucket (q_state.gap_tier), set only when LearningConfig.gap_tiers
    # is 4; None keeps the paper's small/large RL state.
    gap_tier: Optional[str] = None

    def is_gap_large(self) -> bool:
        if self.gap_large is not None:
            return bool(self.gap_large)
        return self.gap_size > 20

    def to_features(self) -> Dict[str, Any]:
        """Convert context to feature vector for learning"""
        return {
            'current_emotion': self.current_emotion,
            'debtor_emotion': self.debtor_emotion,
            'phase': self.negotiation_phase,
            'round': self.round_number,
            'history_len': len(self.emotional_history),
            'debt_large': self.debt_amount > 10000,
            'recent_success': self.recent_success_rate,
            'gap_large': self.is_gap_large(),
        }


class TransitionGameTheoryAgent:
    """Game Theory agent implementing pure WSLS strategy with payoff maximization"""
    
    def __init__(self, exploration_rate: float = 0.1):
        self.name = "GameTheory"
        self.exploration_rate = exploration_rate
        self.last_debtor_emotion = None
        self.last_agent_emotion = None
        self.last_successful = True  # Win-Stay, Lose-Shift tracking
        
        # Positive and negative emotion sets for WSLS
        self.positive_emotions = {'J', 'N', 'Su'}  # Joy, Neutral, Surprise
        self.negative_emotions = {'A', 'D', 'F'}   # Anger, Disgust, Fear
        
    def get_payoff(self, debtor_emotion: str, agent_emotion: str) -> float:
        """Get creditor payoff from payoff matrix"""
        d_idx = EMOTION_TO_IDX[debtor_emotion]
        a_idx = EMOTION_TO_IDX[agent_emotion]
        return PAYOFF_MATRIX[d_idx, a_idx][1]  # Second element is creditor payoff
    
    def wsls_strategy(self, debtor_emotion: str, context: TransitionContext) -> str:
        """Pure Win-Stay, Lose-Shift strategy"""
        if self.last_debtor_emotion is None or self.last_agent_emotion is None:
            # First move: start with neutral
            return 'N'
        
        # Check if last move was successful (positive payoff)
        last_payoff = self.get_payoff(self.last_debtor_emotion, self.last_agent_emotion)
        was_successful = last_payoff >= 2.0  # Threshold for "win"
        
        if was_successful:
            # WIN: Stay with similar strategy
            if debtor_emotion in self.positive_emotions:
                # Positive debtor emotion: maintain
                return self.last_agent_emotion
            else:
                # Negative debtor emotion: cautious neutral
                return 'N'
        else:
            # LOSE: Shift strategy
            if debtor_emotion in self.negative_emotions:
                # Facing negative emotion: neutral de-escalation
                return 'N'
            elif debtor_emotion in self.positive_emotions:
                # Facing positive emotion: reciprocate
                return debtor_emotion
            else:
                # Sadness or other: neutral response
                return 'N'
    
    def predict(self, context: TransitionContext) -> AgentPrediction:
        """Predict optimal emotional transition using pure game theory"""
        debtor_emotion = context.debtor_emotion
        current_emotion = context.current_emotion

        # Exploration: With small probability, explore random emotion
        if np.random.random() < self.exploration_rate:
            random_emotion = np.random.choice(EMOTIONS)
            reasoning = f"EXPLORATION: Random choice {random_emotion}"
            return AgentPrediction(
                agent_name=self.name,
                target_emotion=random_emotion,
                confidence=0.3,
                reasoning=reasoning,
                transition_value=0.5,
                context_features=context.to_features()
            )
        
        # Get pure WSLS strategy
        wsls_emotion = self.wsls_strategy(debtor_emotion, context)
        
        # Calculate payoffs for all possible emotions
        payoffs = {}
        for emotion in EMOTIONS:
            payoff = self.get_payoff(debtor_emotion, emotion)
            
            # PURE WSLS: Only favor the WSLS-recommended emotion
            if emotion == wsls_emotion:
                payoff *= 1.3  # Favor WSLS-recommended emotion
            
            payoffs[emotion] = payoff
        
        # Select emotion with maximum payoff
        best_emotion = max(payoffs, key=payoffs.get)
        max_payoff = payoffs[best_emotion]
        
        # Normalize confidence
        total_payoff = sum(payoffs.values())
        confidence = max_payoff / total_payoff if total_payoff > 0 else 0.5
        
        # Store for next round's WSLS
        self.last_debtor_emotion = debtor_emotion
        self.last_agent_emotion = best_emotion
        
        reasoning = f"Pure WSLS: {current_emotion} → {best_emotion} (payoff: {max_payoff:.2f})"
        reasoning += f" | Facing {debtor_emotion}, {'Win-Stay' if self.last_successful else 'Lose-Shift'}"
        
        return AgentPrediction(
            agent_name=self.name,
            target_emotion=best_emotion,
            confidence=confidence,
            reasoning=reasoning,
            transition_value=float(max_payoff),
            context_features=context.to_features()
        )
    
    def update_success(self, success: bool):
        """Update WSLS success tracking"""
        self.last_successful = success




class OnlineRLTransitionModel:
    """
    The paper's 392-state tabular Q-learning agent (models/q_state.py):
    state <e_c, e_d, phase(4), gap(2)>, Q ~ N(0, 0.01), alpha 0.1, gamma 0.9,
    softmax tau 0.1, per-turn TD updates over the whole negotiation.

    Replaces the earlier version, which (a) never learned in practice: its
    trajectory update needed a `context_history` the negotiator never returned,
    (b) mixed epsilon-greedy with softmax, (c) started Q at 0 and (d) bumped random
    replay-buffer entries by the macro reward.
    """

    def __init__(self, exploration_rate: float = 0.2, learning_rate: float = q_state.ALPHA,
                 seed: Optional[int] = None, learning: Optional[q_state.LearningConfig] = None):
        self.name = "OnlineRL"
        self.exploration_rate = exploration_rate   # kept for callers; softmax does the exploring
        self.learning_rate = learning_rate
        self.learning = learning or q_state.LearningConfig()
        self.table = q_state.TabularQ(alpha=learning_rate, seed=seed, double=self.learning.double_q)
        self.experience_buffer = []                # (state_key, action) of the current episode
        self.success_counts = defaultdict(int)
        self.total_counts = defaultdict(int)

    @property
    def q_table(self) -> Dict[str, np.ndarray]:
        return self.table.q

    def get_state_key(self, context: TransitionContext) -> str:
        tier = context.gap_tier if self.learning.gap_tiers == 4 else None
        return q_state.state_key(context.current_emotion, context.debtor_emotion,
                                 context.negotiation_phase, context.is_gap_large(), tier)

    def predict(self, context: TransitionContext) -> AgentPrediction:
        state_key = self.get_state_key(context)
        selected_emotion, prob, probs = self.table.select(state_key)
        q = self.table.values(state_key)[EMOTION_TO_IDX[selected_emotion]]
        reasoning = (f"RL: {context.current_emotion}→{selected_emotion} facing {context.debtor_emotion}"
                     f" | Q-value: {q:.3f}, Prob: {prob:.3f} | Phase: {context.negotiation_phase}")
        return AgentPrediction(
            agent_name=self.name,
            target_emotion=selected_emotion,
            confidence=prob,
            reasoning=reasoning,
            transition_value=float(q),
            context_features=context.to_features()
        )

    def learn_episode(self, steps: List[Tuple[str, str]], reward: float, success: bool,
                      step_rewards: Optional[List[float]] = None) -> List[float]:
        """steps: [(state_key, executed_emotion)] in turn order. Q-learning is
        off-policy, so it learns from the emotion the orchestrator actually played.
        step_rewards: optional per-turn rewards (LearningConfig.step_reward)."""
        if not steps:
            return []
        errors = self.table.learn_episode(steps, reward, step_rewards)
        for key, _ in steps:
            self.total_counts[key] += 1
            if success:
                self.success_counts[key] += 1
        print(f"  🎯 OnlineRL: TD over {len(steps)} turns, R={reward:.3f}, "
              f"{len(self.table.q)}/{self.learning.n_states} states seen"
              + (f", step rewards sum {sum(step_rewards):+.3f}" if step_rewards else "")
              + (" (double Q)" if self.table.double else ""))
        return errors

    def get_top_policies(self, top_n: int = 5) -> List[Dict]:
        """Get top learned policies"""
        policies = []
        for state_key, q_values in self.table.q.items():
            if self.total_counts.get(state_key, 0) > 3:
                best_idx = int(np.argmax(q_values))
                success_rate = self.success_counts.get(state_key, 0) / self.total_counts[state_key]
                policies.append({
                    'state': state_key,
                    'recommended': EMOTIONS[best_idx],
                    'q_value': float(q_values[best_idx]),
                    'success_rate': float(success_rate),
                    'samples': self.total_counts[state_key]
                })
        policies.sort(key=lambda x: x['q_value'] * (1 + x['success_rate']), reverse=True)
        return policies[:top_n]


class EmotionalCoherenceAgent:
    """LLM-based agent for psychological plausibility and credible emotional transitions"""
    
    def __init__(self, llm_client=None):
        self.name = "EmotionalCoherence"
        self.llm_client = llm_client
        
        # No hard-coded rules - relying entirely on LLM reasoning
        self.coherence_threshold = 0.6  # Minimum plausibility score
        self.min_transition_confidence = 0.1  # Minimum confidence for recommendations
        
        # Track historical transitions for learning
        self.transition_history = []
        self.successful_transitions = []

        # Last 7x3 coherence matrix (plausibility, appropriateness,
        # strategic_value per emotion, in EMOTIONS order) produced from a real
        # LLM assessment. Consumed by the CPU coherence distiller as a teacher
        # label. None until the first non-fallback assessment.
        self.last_matrix_7x3: Optional[np.ndarray] = None

    def _create_coherence_prompt(self, context: TransitionContext) -> str:
        """Create LLM prompt for assessing emotional transition plausibility"""
        
        prompt = f"""You are an emotional intelligence expert analyzing emotional transitions in debt collection.

Current Situation:
- Your current emotion: {context.current_emotion}
- Debtor's emotion: {context.debtor_emotion}
- Negotiation phase: {context.negotiation_phase}
- Round: {context.round_number}
- Gap: {context.gap_size} days
- Debt: ${context.debt_amount:,.0f}

Analyze each possible next emotion (J, S, A, F, Su, D, N) from a psychological perspective.

For each emotion, provide:
1. Plausibility (0-1): How natural does this transition feel?
2. Appropriateness (0-1): How suitable for this negotiation phase?
3. Strategic value (0-1): How likely to help collect the debt?
4. Brief reasoning: Psychological rationale

Return JSON array with 7 items - one for each emotion."""        
        return prompt
    
    def _parse_llm_response(self, response: str) -> List[Dict[str, Any]]:
        """Parse LLM response into structured assessments"""
        try:
            # Extract JSON from response
            import json
            import re
            
            # Try to find JSON array in response
            json_match = re.search(r'\[.*\]', response, re.DOTALL)
            if json_match:
                assessments = json.loads(json_match.group(0))
                
                # Validate structure and length
                valid_assessments = []
                for item in assessments:
                    if isinstance(item, dict) and 'emotion' in item:
                        valid_item = {
                            'emotion': str(item['emotion']),
                            'plausibility': float(item.get('plausibility', 0.5)),
                            'appropriateness': float(item.get('appropriateness', 0.5)),
                            'strategic_value': float(item.get('strategic_value', 0.5)),
                            'reasoning': str(item.get('reasoning', 'No reasoning provided'))
                        }
                        valid_assessments.append(valid_item)
                
                # Verify we have assessments for all 7 emotions
                if len(valid_assessments) == 7:
                    return valid_assessments
                else:
                    print(f"⚠️ LLM returned {len(valid_assessments)} assessments, expected 7")
        except Exception as e:
            print(f"⚠️ Error parsing LLM response: {e}")
        
        # Fallback: Generate default assessments
        return self._generate_fallback_assessments()
    
    def _generate_fallback_assessments(self) -> List[Dict[str, Any]]:
        """Generate fallback assessments when LLM fails"""
        assessments = []
        for emotion in EMOTIONS:
            assessments.append({
                'emotion': emotion,
                'plausibility': 0.5,
                'appropriateness': 0.5,
                'strategic_value': 0.5,
                'reasoning': f"Fallback assessment for {emotion}"
            })
        return assessments
    
    def _calculate_coherence_score(self, assessment: Dict[str, Any], context: TransitionContext) -> float:
        """Calculate overall coherence score from assessment components"""
        # Simple weighted average - let LLM do the reasoning
        plausibility_weight = 0.4
        appropriateness_weight = 0.3
        strategic_weight = 0.3
        
        score = (
            assessment['plausibility'] * plausibility_weight +
            assessment['appropriateness'] * appropriateness_weight +
            assessment['strategic_value'] * strategic_weight
        )
        
        # Apply coherence threshold
        if score < self.coherence_threshold:
            score *= 0.7  # Penalize low-coherence transitions
        
        return min(max(score, 0.0), 1.0)
    
    def predict(self, context: TransitionContext) -> AgentPrediction:
        """Predict next emotion based on psychological coherence using LLM reasoning"""
        
        emotion_scores = {}
        
        # Method 1: Use LLM if available (PRIMARY METHOD)
        if self.llm_client is not None:
            try:
                # Create prompt
                prompt = self._create_coherence_prompt(context)
                
                # Get LLM response
                response = self.llm_client.generate(
                    prompt=prompt,
                    temperature=0.7,  # Medium temperature for creative reasoning
                    max_tokens=800  # More tokens for detailed reasoning
                )
                
                # Parse assessments
                assessments = self._parse_llm_response(response)
                
                # Calculate scores for each emotion based on LLM reasoning
                for assessment in assessments:
                    emotion = assessment['emotion']
                    if emotion in EMOTIONS:
                        score = self._calculate_coherence_score(assessment, context)
                        emotion_scores[emotion] = {
                            'score': score,
                            'reasoning': assessment['reasoning'],
                            'plausibility': assessment['plausibility'],
                            'appropriateness': assessment['appropriateness'],
                            'strategic_value': assessment['strategic_value']
                        }

                # Snapshot the 7x3 numeric matrix (emotions in EMOTIONS order)
                # as a teacher label for the CPU coherence distiller. Free-text
                # rationale is dropped. Only set on a real (non-fallback) parse.
                if len(emotion_scores) == N_EMOTIONS:
                    self.last_matrix_7x3 = np.array(
                        [[emotion_scores[e]['plausibility'],
                          emotion_scores[e]['appropriateness'],
                          emotion_scores[e]['strategic_value']] for e in EMOTIONS],
                        dtype=float,
                    )

                print("        🤔 EmotionalCoherence LLM analysis complete")
                
            except Exception as e:
                print(f"⚠️ LLM coherence check failed: {e}")
                emotion_scores = self._fallback_prediction(context)
        
        # Method 2: Fallback if LLM unavailable
        else:
            emotion_scores = self._fallback_prediction(context)
        
        # **CRITICAL FIX: Enable exploration instead of fixed selection**
        # Convert scores to probabilities for exploration
        emotions = list(emotion_scores.keys())
        scores = [emotion_scores[e]['score'] for e in emotions]
        print(scores)

        
        
        # Apply softmax for exploration
        import math
        
        # Temperature for exploration (higher = more exploration)
        temperature = 1.0  # Adjustable parameter
        
        # Calculate softmax probabilities
        exp_scores = [math.exp(score / temperature) for score in scores]
        sum_exp = sum(exp_scores)
        probabilities = [exp / sum_exp for exp in exp_scores]
        
        # **EXPLORATION: Sample from distribution instead of taking max**
        import random
        
        # With 80% probability, choose top emotion (exploitation)
        # With 20% probability, sample from distribution (exploration)
        if random.random() < 0.8:
            # Exploitation: Choose best emotion
            best_idx = scores.index(max(scores))
            selected_emotion = emotions[best_idx]
            selection_type = "exploitation"
        else:
            # Exploration: Sample from probability distribution
            selected_emotion = random.choices(emotions, weights=probabilities, k=1)[0]
            selection_type = "exploration"
        
        # Get reasoning and score for selected emotion
        selected_score = emotion_scores[selected_emotion]['score']
        reasoning = emotion_scores[selected_emotion]['reasoning']
        
        # Calculate confidence based on score distribution
        if len(scores) > 1:
            sorted_scores = sorted(scores, reverse=True)
            if sorted_scores[0] > 0:
                # Confidence = how much better than second best
                confidence = (sorted_scores[0] - sorted_scores[1]) / sorted_scores[0]
                confidence = max(confidence, self.min_transition_confidence)
            else:
                confidence = self.min_transition_confidence
        else:
            confidence = selected_score
        
        # Add exploration indicator to reasoning
        full_reasoning = f"{reasoning} [{selection_type.upper()}] (Score: {selected_score:.2f})"
        
        return AgentPrediction(
            agent_name=self.name,
            target_emotion=selected_emotion,
            confidence=confidence,
            reasoning=full_reasoning,
            transition_value=float(selected_score),
            context_features=context.to_features()
        )
    
    def _fallback_prediction(self, context: TransitionContext) -> Dict[str, Dict[str, Any]]:
        """Fallback prediction method without LLM - MINIMAL RULES"""
        
        emotion_scores = {}
        
        # Minimal baseline - let LLM handle reasoning in normal operation
        for emotion in EMOTIONS:
            # Start with neutral baseline
            score = 0.5
            reasoning = "Fallback: Neutral assessment"
            
            emotion_scores[emotion] = {
                'score': score,
                'reasoning': reasoning
            }
        
        return emotion_scores
    
    def learn_from_transition(self, transition: Tuple[str, str], success: bool, context: TransitionContext):
        """Learn from transition outcomes to improve coherence understanding"""
        self.transition_history.append({
            'transition': transition,
            'success': success,
            'context': {
                'phase': context.negotiation_phase,
                'debtor_emotion': context.debtor_emotion,
                'gap_size': context.gap_size
            }
        })
        
        if success:
            self.successful_transitions.append(transition)
        
        # Simple learning: Adjust coherence threshold based on history
        if len(self.transition_history) > 10:
            success_rate = len(self.successful_transitions) / len(self.transition_history)
            
            # Adjust coherence threshold
            if success_rate > 0.7:
                self.coherence_threshold = min(0.7, self.coherence_threshold + 0.05)
            elif success_rate < 0.3:
                self.coherence_threshold = max(0.3, self.coherence_threshold - 0.05)




class BayesianTransitionOrchestrator:
    """
    Bayesian orchestrator for optimizing emotional transitions
    Uses Bayesian probability to combine agent recommendations
    """
    
    def __init__(self, exploration_rate: float = 0.3, alpha: float = 1.0, exploration_decay: float = 0.99):
        self.exploration_rate = exploration_rate
        self.alpha = alpha
        self.exploration_decay = exploration_decay
        
        # Agent reliability tracking - Dirichlet priors
        self.agent_reliability = defaultdict(lambda: np.ones(N_EMOTIONS) * 2.0)
        
        # Context-specific learning
        self.context_success_counts = defaultdict(lambda: np.zeros((N_EMOTIONS, N_EMOTIONS)))
        self.context_failure_counts = defaultdict(lambda: np.zeros((N_EMOTIONS, N_EMOTIONS)))
        
        # Reward history for adaptive learning
        self.reward_history = []
        self.learning_history = []
    
    def learn_from_trajectory(self, agent_performance: Dict[str, Dict[str, Any]],
                     success: bool, negotiation_rounds: int,collection_rate: float = 0.0,
                     visits: Optional[List[Tuple[str, str, str]]] = None):
        """
        Reliability update over one negotiation (paper eq. 4, Δw ∝ ρ × accuracy).

        visits: (agent, context_key, emotion) for every turn where the agent
        recommended the emotion that was actually played. Only those cells move:
        up by ρ × accuracy on agreement, down on breakdown. (The old code bumped
        argmax(reliability) in every context the agent had ever seen, whatever it
        had predicted, so weight grew where it was already largest.)
        """
        print("\n🎯 DEBUG learn_from_trajectory called:")
        print(f"  Success: {success}")
        print(f"  Negotiation rounds: {negotiation_rounds}")
        
        # 1. 计算宏观奖励/惩罚
        if success:
            # 成功谈判：基础奖励
            base_reward = 1.0 / (1 + np.log(max(1, negotiation_rounds)))
            # 回收率平方使高回收率获得更高奖励
            macro_reward = base_reward*collection_rate
            print(f"  Macro reward: {macro_reward}")
        else:
            # 失败谈判：显著惩罚（比奖励更强！）
            macro_penalty = -0.3  # 固定惩罚，比奖励更强
            print(f"  Macro penalty: {macro_penalty}")
        
        # 2. 计算每个Agent的表现分数
        agent_scores = {}
        for agent_name, perf in agent_performance.items():
            if perf['total_predictions'] > 0:
                # 准确率 = 正确预测次数 / 总预测次数
                accuracy = perf['correct_predictions'] / perf['total_predictions']
                
                # 置信度加权准确率 = 正确预测的总置信度 / 总置信度
                if perf['total_confidence'] > 0:
                    confidence_weighted_accuracy = perf['correct_confidence'] / perf['total_confidence']
                else:
                    confidence_weighted_accuracy = accuracy
                
                # Score = Accuracy × ConfidenceWeightedAccuracy
                agent_scores[agent_name] = accuracy * confidence_weighted_accuracy
                agent_scores[agent_name] = max(agent_scores[agent_name], 0.01)
            else:
                agent_scores[agent_name] = 0.01
        
        # 3. 归一化Agent分数
        total_score = sum(agent_scores.values())
        
        if total_score > 0:
            normalized_scores = {agent: score/total_score for agent, score in agent_scores.items()}
        else:
            normalized_scores = {agent: 1.0/len(agent_scores) for agent in agent_scores.keys()}
        
        # 4. Move only the (agent, context, emotion) cells this negotiation used.
        #    Δ per visit = ρ × accuracy × scale / visits_of_agent, so one negotiation
        #    moves an agent by at most ρ × accuracy × scale in total.
        rho = macro_reward if success else macro_penalty
        scale = 2.0 if success else 1.5
        visits = list(visits or [])
        per_agent = defaultdict(int)
        for agent_name, _, _ in visits:
            per_agent[agent_name] += 1
        update_count = 0
        for agent_name, context_key, emotion in visits:
            if emotion not in EMOTION_TO_IDX:
                continue
            accuracy = agent_scores.get(agent_name, 0.01)
            delta = rho * accuracy * scale / per_agent[agent_name]
            dist = self.agent_reliability[(agent_name, context_key)]
            idx = EMOTION_TO_IDX[emotion]
            old_value = dist[idx]
            dist[idx] = max(0.01, dist[idx] + delta)
            update_count += 1
            print(f"  {'✅' if success else '❌'} {agent_name} in {context_key} [{emotion}]: "
                  f"{old_value:.3f} → {dist[idx]:.3f} ({delta:+.3f})")

        print(f"  Total updates applied: {update_count}")
        
        # 5. 记录学习事件
        learning_event = {
            'type': 'trajectory_learning',
            'success': success,
            'macro_update': macro_reward if success else macro_penalty,
            'agent_scores': agent_scores,
            'normalized_scores': normalized_scores,
            'negotiation_rounds': negotiation_rounds,
            'agent_performance': dict(agent_performance),
            'agents': list(agent_performance.keys()),
            'selected_by': [agent for agent, perf in agent_performance.items() 
                        if perf.get('correct_predictions', 0) / max(perf.get('total_predictions', 1), 1) > 0.5]
        }
        
        self.learning_history.append(learning_event)
        print(f"  📝 Learning event recorded (success={success})")
    
    def combine_transition_predictions(self, predictions: List[AgentPrediction],
                                context: TransitionContext,
                                specialist_weights: Optional[Dict[str, float]] = None) -> Dict[str, Any]:
        """
        SUM of (reliability × confidence) for each emotion.

        When ``specialist_weights`` is given (calibrated-scoring mode only, see
        BayesianTransitionModel.calibrated), each specialist's contribution is
        additionally scaled by its outcome-calibrated global weight, so a
        specialist that has been scoring well on real next-turn progress carries
        more of the vote. Omitted (the default) leaves the paper's math exactly
        as published.
        """
        context_key = self._context_to_key(context)

        # Track scores for each emotion
        emotion_scores = defaultdict(float)

        for prediction in predictions:
            agent_name = prediction.agent_name
            target_emotion = prediction.target_emotion
            agent_confidence = prediction.confidence

            # Get agent reliability for this context
            reliability_key = (agent_name, context_key)
            reliability_dist = self.agent_reliability[reliability_key]
            reliability_probs = reliability_dist / reliability_dist.sum()

            # Get reliability for this specific emotion
            emotion_idx = EMOTION_TO_IDX[target_emotion]
            emotion_reliability = reliability_probs[emotion_idx]

            # Score = reliability × confidence
            score = emotion_reliability * agent_confidence

            # Calibrated mode: scale by the specialist's global proper-scoring weight.
            if specialist_weights is not None:
                key = _AGENT_TO_SPECIALIST.get(agent_name)
                if key is not None:
                    score *= float(specialist_weights.get(key, 1.0 / len(specialist_weights)))

            # Add to emotion's total score
            emotion_scores[target_emotion] += score
        
        # Also need to consider emotions NOT recommended?
        # With sum, we can just use the scores as-is
        
        # Find emotion with highest total score
        if emotion_scores:
            selected_emotion = max(emotion_scores, key=emotion_scores.get)
            max_score = emotion_scores[selected_emotion]
            
            # Normalize scores to get probabilities
            total_score = sum(emotion_scores.values())
            probabilities = {e: score/total_score for e, score in emotion_scores.items()}
            confidence = max_score / total_score
        else:
            # Fallback: uniform over all emotions
            selected_emotion = np.random.choice(EMOTIONS)
            probabilities = {e: 1.0/N_EMOTIONS for e in EMOTIONS}
            confidence = 1.0/N_EMOTIONS
        
        # Find agreeing agents
        agreeing_agents = [
            p.agent_name for p in predictions 
            if p.target_emotion == selected_emotion
        ]
        
        return {
            'selected_emotion': selected_emotion,
            'selected_probability': float(confidence),
            'transition_probabilities': probabilities,
            'confidence': float(confidence),
            'exploration': False,
            'agent_agreement': {
                'agreement_score': len(agreeing_agents) / len(predictions),
                'num_agreeing': len(agreeing_agents),
                'total_agents': len(predictions),
                'agreeing_agents': agreeing_agents
            },
            'selection_mechanism': 'sum_reliability_x_confidence'
        }
    

            
    def _context_to_key(self, context: TransitionContext) -> str:
        """Create context key for reliability tracking"""
        key_parts = [
            f"from_{context.current_emotion}",
            f"debtor_{context.debtor_emotion}",
            f"phase_{context.negotiation_phase}",
            f"gap_{'large' if context.is_gap_large() else 'small'}"
        ]
        if context.opp_manip is not None:
            key_parts.append(f"opp_{'high' if context.opp_manip else 'low'}")
        return "_".join(key_parts)
    
    def get_context_success_rates(self, context: TransitionContext) -> Dict[str, float]:
        """Get success rates for transitions from current context"""
        context_key = self._context_to_key(context)
        current_idx = EMOTION_TO_IDX[context.current_emotion]
        
        success_counts = self.context_success_counts[context_key][current_idx]
        failure_counts = self.context_failure_counts[context_key][current_idx]
        
        success_rates = {}
        for i in range(N_EMOTIONS):
            total = success_counts[i] + failure_counts[i]
            if total > 0:
                success_rates[IDX_TO_EMOTION[i]] = success_counts[i] / total
            else:
                success_rates[IDX_TO_EMOTION[i]] = 0.5
        
        return success_rates
    
    def get_learning_history_summary(self) -> Dict[str, Any]:
        """Get summary of learning history"""
        if not self.learning_history:
            return {'total_events': 0, 'success_rate': 0.0}
        
        total = len(self.learning_history)
        successes = sum(1 for event in self.learning_history if event['success'])
        
        # Calculate agent accuracy
        agent_accuracy = defaultdict(list)
        for event in self.learning_history:
            for agent in event['agents']:
                agent_correct = agent in event['selected_by']
                agent_accuracy[agent].append(agent_correct)
        
        accuracy_stats = {}
        for agent, correct_list in agent_accuracy.items():
            accuracy_stats[agent] = {
                'accuracy': np.mean(correct_list) if correct_list else 0.0,
                'total_predictions': len(correct_list),
                'correct_predictions': sum(correct_list)
            }
        
        return {
            'total_events': total,
            'success_rate': successes / total if total > 0 else 0.0,
            'agent_accuracy': accuracy_stats,
            'recent_events': self.learning_history[-5:] if self.learning_history else []
        }

class BayesianTransitionModel:
    """
    Main model: Bayesian optimization of emotional transitions
    Combines three specialized agents to optimize emotional state changes
    """
    
    def __init__(self, exploration_rate: float = 0.2, agent_exploration_rate: float = 0.1,
                 calibrated_scoring: Optional[bool] = None,
                 learning: Optional[q_state.LearningConfig] = None):
        # Learning upgrades (q_state.LearningConfig): all OFF unless set here or by
        # the EMOMAS_* env vars, so the default is the paper's 392-state learner.
        self.learning = learning if learning is not None else q_state.LearningConfig.from_env()
        # Initialize specialized agents (HMM removed)
        self.game_theory_agent = TransitionGameTheoryAgent(exploration_rate=agent_exploration_rate)
        self.online_rl_agent = OnlineRLTransitionModel(exploration_rate=0.2, learning=self.learning)
        self.coherence_agent = EmotionalCoherenceAgent()

        # Initialize Bayesian orchestrator
        self.orchestrator = BayesianTransitionOrchestrator(exploration_rate)

        # Outcome-calibrated proper scoring + CPU coherence distiller. OFF by
        # default (CLAUDE.md §2: do not change the paper's framing); flip on via
        # the constructor arg or EMOMAS_CALIBRATED_SCORING=1. When off, `scorer`
        # is None and every code path below is the published one.
        self.calibrated = coherence_distiller.calibration_enabled(calibrated_scoring)
        self.scorer = coherence_distiller.CalibratedScorer() if self.calibrated else None
        # Per-turn (specialist_probs, chosen_idx) records for micro/macro scoring,
        # and the previous turn's record whose outcome we learn once the next
        # turn reveals the gap movement.
        self._calib_trajectory: List[Dict[str, Any]] = []
        self._prev_calib: Optional[Dict[str, Any]] = None
        # Last turn's calibration snapshot, surfaced in select_emotion's output.
        self._last_calib_info: Optional[Dict[str, Any]] = None

        # State tracking
        self.current_emotion = 'N'  # Start with Neutral
        self.emotion_history = []
        self.negotiation_round = 0
        self.recent_successes = []

        # Per-negotiation record, filled by select_emotion and consumed by update_model:
        # one entry per creditor turn with the RL state, the orchestrator context key,
        # every agent's recommendation and the emotion actually played.
        self.turns: List[Dict[str, Any]] = []
        self.debtor_seen: List[str] = []
        self.gap_seen: List[float] = []
        # per turn: the gap when acting, None when unknown (no offer on a side yet);
        # used only by the optional step reward and 4-tier gap
        self.gap_known: List[Optional[float]] = []

        # Performance tracking
        self.performance = {
            'total_transitions': 0,
            'successful_transitions': 0,
            'agent_selections': defaultdict(int)
        }

        # Negative emotion set for the crisis rule (models/q_state.py)
        self.negative_emotions = set(q_state.NEGATIVE_EMOTIONS)
        self.negativity_threshold = q_state.CRISIS_K

    def _start_episode(self) -> None:
        self.turns = []
        self.debtor_seen = []
        self.gap_seen = []
        self.gap_known = []
        self._calib_trajectory = []
        self._prev_calib = None

    def _learn_from_trajectory(self, turns: List[Dict[str, Any]], success: bool,
                               negotiation_rounds: int, collection_rate: float) -> None:
        """Score each agent on the turns of this negotiation (did it recommend the
        emotion that was played?) and update reliability on the cells it used."""
        agent_performance = defaultdict(lambda: {
            'total_predictions': 0,
            'correct_predictions': 0,
            'total_confidence': 0.0,
            'correct_confidence': 0.0
        })
        visits = []
        for turn in turns:
            played = turn.get('selected_emotion')
            context_key = turn.get('context_key')
            for pred in turn.get('predictions', []):
                agent_name = pred.get('agent', 'Unknown')
                target = pred.get('target', 'N')
                confidence = float(pred.get('confidence', 0.5))
                perf = agent_performance[agent_name]
                perf['total_predictions'] += 1
                perf['total_confidence'] += confidence
                if target == played:
                    perf['correct_predictions'] += 1
                    perf['correct_confidence'] += confidence
                    if context_key:
                        visits.append((agent_name, context_key, target))

        if not agent_performance:
            print("  ⚠️ No agent performance data collected")
            return
        for agent, perf in agent_performance.items():
            if perf['total_predictions'] > 0:
                accuracy = perf['correct_predictions'] / perf['total_predictions']
                print(f"    {agent}: {accuracy:.1%} accuracy ({perf['correct_predictions']}/{perf['total_predictions']})")
        self.orchestrator.learn_from_trajectory(
            agent_performance=agent_performance,
            success=success,
            negotiation_rounds=negotiation_rounds,
            collection_rate=collection_rate,
            visits=visits
        )

    def _apply_calibration(self, predictions: List[AgentPrediction],
                           context: TransitionContext) -> Dict[str, float]:
        """Calibrated-scoring hook (opt-in). Returns the current global
        specialist weights to scale the combination by, and along the way:

        1. settles the *previous* turn's micro proper-scoring update now that
           this turn reveals whether the gap closed (progress) or stalled;
        2. feeds the coherence model's latest 7x3 matrix to the CPU student as
           a teacher label;
        3. on a quiet, confident tick lets the distilled student stand in for
           the coherence specialist (entropy-gated), instead of a stale/fallback
           coherence vote.
        """
        scorer = self.scorer
        gaps = self.gap_seen
        # Gap velocity: lower gap is better, so a drop is progress.
        gap = float(gaps[-1]) if gaps else 0.0
        prev_gap = float(gaps[-2]) if len(gaps) >= 2 else gap
        dg = gap - prev_gap
        delta_norm = abs(dg)

        # 1. Settle the previous turn's micro-update against observed progress.
        if self._prev_calib is not None:
            if dg < 0:
                progress_sign = 1          # gap closed
            elif dg > 0:
                progress_sign = -1         # gap widened / stalled
            else:
                progress_sign = 0
            scorer.micro_update(self._prev_calib['specialist_probs'],
                                self._prev_calib['chosen_idx'], progress_sign)

        # Build the CPU feature vector from primitives already in RAM.
        x_vec = coherence_distiller.build_feature_vector(
            current_emotion=context.current_emotion,
            debtor_emotion=context.debtor_emotion,
            phase=context.negotiation_phase,
            round_number=context.round_number,
            gap=gap,
            gap_velocity=dg,
            delta_norm=delta_norm,
            stall_count=self._consecutive_stalls(),
            stall_flag=dg >= 0 and len(gaps) >= 2,
            emotion_history=self.emotion_history,
        )

        # 2. Record the coherence teacher label (only when a real matrix exists).
        matrix = getattr(self.coherence_agent, 'last_matrix_7x3', None)
        if matrix is not None:
            scorer.student.record_teacher(x_vec, matrix)
            self.coherence_agent.last_matrix_7x3 = None  # consume once

        # 3. Entropy-gated routing: on a quiet, confident tick, replace the
        #    coherence specialist's vote with the distilled student's.
        phase_changed = (self._prev_calib is not None
                         and self._prev_calib.get('phase') != context.negotiation_phase)
        new_finding = (dg < 0)
        escalate = scorer.should_escalate(
            x_vec, delta_norm=delta_norm, eps=0.02,
            phase_changed=phase_changed, new_finding=new_finding)
        student_entropy = None
        used_student = False
        if scorer.student.is_warm:
            probs, student_entropy = scorer.student.predict(x_vec)
            if not escalate:
                used_student = True
                idx = int(np.argmax(probs))
                for pred in predictions:
                    if pred.agent_name == 'EmotionalCoherence':
                        pred.target_emotion = IDX_TO_EMOTION[idx]
                        # Confidence as 1 - normalised entropy (bounded).
                        max_ent = math.log(N_EMOTIONS)
                        pred.confidence = float(max(0.1, 1.0 - student_entropy / max_ent))
                        pred.reasoning = (f"CPU-distilled coherence (quiet tick, "
                                          f"H={student_entropy:.2f}) -> {pred.target_emotion}")
                        break

        # A compact, serialisable snapshot of this turn's calibration, surfaced
        # in select_emotion's output so each character's EmoMAS trace shows which
        # specialist carried the vote and what the CPU distiller decided.
        self._last_calib_info = {
            "weights": {k: round(float(v), 4) for k, v in scorer.weights.items()},
            "chosen_specialist": max(scorer.weights, key=scorer.weights.get),
            "student_warm": bool(scorer.student.is_warm),
            "student_entropy": None if student_entropy is None else round(float(student_entropy), 4),
            "escalated": bool(escalate),
            "used_distilled_coherence": used_student,
        }
        return dict(scorer.weights)

    def _consecutive_stalls(self) -> int:
        """Number of most-recent consecutive turns where the gap did not close
        (non-decreasing gap). A negotiation-only analogue of a stall counter."""
        gaps = [float(g) for g in self.gap_seen]
        n = 0
        for i in range(len(gaps) - 1, 0, -1):
            if gaps[i] >= gaps[i - 1]:
                n += 1
            else:
                break
        return n

    def _record_calibration_turn(self, predictions: List[AgentPrediction],
                                 selected_emotion: str, context: TransitionContext) -> None:
        """Snapshot this turn's specialist distributions for the next micro-update
        and for the terminal macro Brier update."""
        specialist_probs = {}
        for pred in predictions:
            key = _AGENT_TO_SPECIALIST.get(pred.agent_name)
            if key is not None:
                specialist_probs[key] = _prediction_distribution(pred.target_emotion, pred.confidence)
        chosen_idx = EMOTION_TO_IDX.get(selected_emotion, EMOTION_TO_IDX['N'])
        record = {
            'specialist_probs': specialist_probs,
            'chosen_idx': chosen_idx,
            'phase': context.negotiation_phase,
        }
        self._prev_calib = record
        self._calib_trajectory.append(record)

    def select_emotion(self, state: Dict[str, Any]) -> Dict[str, Any]:
        """Select next emotion with Bayesian-optimized transition"""
        if state.get('round') == 1 or self.negotiation_round == 0:
            self._start_episode()
        self.negotiation_round += 1

        # Create transition context
        context = self._create_transition_context(state)

        # Get predictions from all agents
        predictions = [
            self.game_theory_agent.predict(context),
            self.online_rl_agent.predict(context),
            self.coherence_agent.predict(context)
        ]

        # --- Calibrated scoring + CPU coherence distiller (opt-in) ---------
        specialist_weights = None
        if self.calibrated and self.scorer is not None:
            specialist_weights = self._apply_calibration(predictions, context)

        # Bayesian combination
        bayesian_result = self.orchestrator.combine_transition_predictions(
            predictions, context, specialist_weights=specialist_weights)

        selected_emotion = bayesian_result['selected_emotion']

        if self.calibrated and self.scorer is not None:
            self._record_calibration_turn(predictions, selected_emotion, context)

        # Update state
        previous_emotion = self.current_emotion
        self.current_emotion = selected_emotion
        self.emotion_history.append(selected_emotion)

        # Track agent contributions
        for pred in predictions:
            if pred.target_emotion == selected_emotion:
                self.performance['agent_selections'][pred.agent_name] += 1
        self.performance['total_transitions'] += 1

        # Build explanation
        explanation = self._build_transition_explanation(predictions, bayesian_result, context, previous_emotion)

        # Determine temperature
        temperature = self._calculate_temperature(bayesian_result['confidence'], context)

        # Emotion prompts
        emotion_prompts = {
            "J": "Use an optimistic and positive tone, expressing confidence",
            "S": "Use an empathetic and understanding tone, acknowledging difficulty",
            "A": "Use a firm and assertive tone, emphasizing urgency and importance",
            "F": "Use a cautious and concerned tone, highlighting potential consequences",
            "Su": "Use an engaging and unexpected approach, introducing creative solutions",
            "D": "Use a disappointed tone, expressing concern while remaining professional",
            "N": "Use a balanced and professional tone, focusing on facts and practical solutions"
        }

        # Simplified agent predictions format
        agent_predictions_formatted = [
            {
                'agent': p.agent_name,
                'target': p.target_emotion,
                'confidence': float(p.confidence),
                'reasoning': p.reasoning[:100]  # First 100 chars only
            } for p in predictions
        ]

        context_key = self.orchestrator._context_to_key(context)
        rl_state_key = self.online_rl_agent.get_state_key(context)
        self.turns.append({
            'round': context.round_number,
            'context_key': context_key,
            'rl_state_key': rl_state_key,
            'phase': context.negotiation_phase,
            'predictions': agent_predictions_formatted,
            'selected_emotion': selected_emotion,
            'gap': self.gap_known[-1] if self.gap_known else None,
        })

        # RETURN ONLY WHAT'S NEEDED
        calibrated_on = self.calibrated and self.scorer is not None
        result = {
            "emotion": selected_emotion,
            "emotion_name": EMOTION_NAMES[selected_emotion],
            "emotion_text": emotion_prompts.get(selected_emotion, "Use a professional tone"),
            "temperature": temperature,
            "confidence": float(bayesian_result['confidence']),
            "explanation": explanation,
            "transition": f"{previous_emotion} → {selected_emotion}",
            "agent_predictions": agent_predictions_formatted,
            "context_key": context_key,
            "rl_state_key": rl_state_key,
            "phase": context.negotiation_phase,
            "policy_mode": "calibrated" if calibrated_on else "bayesian"
        }
        # Surface the calibrated specialist weights + CPU-distiller signals so each
        # character's EmoMAS output shows what carried the vote this turn.
        if calibrated_on and self._last_calib_info is not None:
            result["calibration"] = self._last_calib_info
        return result

    def _count_recent_negativity(self, context: TransitionContext) -> int:
        """Negative debtor emotions among the last CRISIS_WINDOW debtor turns."""
        recent = self.debtor_seen[-q_state.CRISIS_WINDOW:]
        return sum(1 for emotion in recent if emotion in self.negative_emotions)

    def _create_transition_context(self, state: Dict[str, Any]) -> TransitionContext:
        """Create transition context from state"""
        round_num = self.negotiation_round
        debtor_emotion = q_state.to_code(state.get('debtor_emotion', 'N'))
        gap_size = float(state.get('gap_size', 0) or 0)
        self.debtor_seen.append(debtor_emotion)
        self.gap_seen.append(gap_size)

        # Phase: crisis when the negotiator says so, or when this model sees the
        # debtor's negativity / a widening gap (q_state.is_crisis). Before, crisis was
        # read only from state['crisis_indicator'], which no caller set.
        crisis = bool(state.get('crisis_indicator', False)) or q_state.is_crisis(self.debtor_seen, self.gap_seen)
        phase = q_state.phase_for(round_num, crisis)

        # Calculate recent success rate
        recent_success_rate = 0.5
        if self.recent_successes:
            window = min(5, len(self.recent_successes))
            recent_success_rate = np.mean(self.recent_successes[-window:])

        gap_large = state.get('gap_large')
        # A caller may mark the gap unknown (no offer on one side yet); the paper's
        # path ignores this, the optional step reward / 4-tier gap use it.
        known = state.get('gap_known', True)
        prev_known = next((g for g in reversed(self.gap_known) if g is not None), None)
        self.gap_known.append(gap_size if known else None)
        tier = None
        if self.learning.gap_tiers == 4:
            if not known and prev_known is None:
                tier = 'stalled'       # no offer on one side yet: not near, not moving
            else:
                tier = q_state.gap_tier(gap_size if known else prev_known,
                                        state.get('target_value'),
                                        prev_known if known else None,
                                        None if gap_large is None else bool(gap_large))
        return TransitionContext(
            current_emotion=self.current_emotion,
            debtor_emotion=debtor_emotion,
            negotiation_phase=phase,
            round_number=round_num,
            emotional_history=self.emotion_history[-5:] if self.emotion_history else [],
            debt_amount=state.get('debt_amount', 0),
            recent_success_rate=recent_success_rate,
            gap_size=gap_size,
            gap_large=None if gap_large is None else bool(gap_large),
            opp_manip=None if state.get('opp_manip') is None else bool(state['opp_manip']),
            gap_tier=tier,
        )

    def _calculate_temperature(self, confidence: float, context: TransitionContext) -> float:
        """Calculate temperature for response generation"""
        base_temp = 0.7

        # Adjust based on confidence
        if confidence > 0.8:
            temperature = base_temp * 0.5  # High confidence → deterministic
        elif confidence < 0.4:
            temperature = base_temp * 1.5  # Low confidence → exploratory
        else:
            temperature = base_temp

        # Adjust based on phase
        if context.negotiation_phase == 'crisis':
            temperature *= 0.7  # More deterministic in crises
        elif context.negotiation_phase == 'early':
            temperature *= 1.2  # More exploratory early on

        # CLAUDE.md §4 envelope [0.1, 1.1] (was clipped to 1.0 here)
        return clamp_temperature(temperature)

    def _build_transition_explanation(self, predictions: List[AgentPrediction],
                                bayesian_result: Dict[str, Any],
                                context: TransitionContext,
                                previous_emotion: str) -> str:
        """Build human-readable explanation of the transition"""
        lines = []
        
        lines.append("🧠 EMO-MAS TRANSITION OPTIMIZATION:")
        lines.append(f"Transition: {EMOTION_NAMES[previous_emotion]} → {EMOTION_NAMES[bayesian_result['selected_emotion']]}")
        
        # FIX: Safely check for agent_agreement and total_agents
        agent_agreement = bayesian_result.get('agent_agreement', {})
        total_agents = agent_agreement.get('total_agents', len(predictions))
        lines.append(f"Mode: {'Bayesian Orchestrator' if total_agents > 1 else 'Game Theory Only'}")
        
        lines.append(f"Context: {EMOTION_NAMES[context.debtor_emotion]} debtor, {context.negotiation_phase} phase, Round {context.round_number}")
        lines.append("")
        
        if len(predictions) > 1:
            lines.append("AGENT RECOMMENDATIONS:")
            for pred in predictions:
                lines.append(f"  • {pred.agent_name}: {EMOTION_NAMES[pred.target_emotion]}")
                lines.append(f"    Confidence: {pred.confidence:.2f}, Value: {pred.transition_value:.2f}")
                lines.append(f"    Reasoning: {pred.reasoning}")
            
            lines.append("")
            lines.append("BAYESIAN COMBINATION:")
            lines.append(f"  Selected: {EMOTION_NAMES[bayesian_result['selected_emotion']]}")
            lines.append(f"  Confidence: {bayesian_result.get('confidence', 0.5):.2f}")
            lines.append(f"  Exploration: {'Yes' if bayesian_result.get('exploration', False) else 'No'}")
            
            # Show top transition probabilities (if available)
            probs = bayesian_result.get('transition_probabilities', {})
            if probs:
                top_transitions = sorted(probs.items(), key=lambda x: x[1], reverse=True)[:3]
                lines.append("  Top Probabilities:")
                for emotion, prob in top_transitions:
                    lines.append(f"    {EMOTION_NAMES[emotion]}: {prob:.3f}")
        else:
            lines.append("GAME THEORY STRATEGY:")
            lines.append(f"  Selected: {EMOTION_NAMES[bayesian_result['selected_emotion']]}")
            lines.append("  Payoff-based decision for non-adversarial context")
        
        return "\n".join(lines)
    
    def update_model(self, negotiation_result: Dict[str, Any]) -> None:
        """Learn from one finished negotiation: Q-learning over every turn, then the
        orchestrator's reliability update on the cells those turns used."""
        success = bool(negotiation_result.get('success', False))
        negotiation_rounds = negotiation_result.get('negotiation_rounds', 1)

        # Update recent successes
        self.recent_successes.append(success)
        if len(self.recent_successes) > 10:
            self.recent_successes = self.recent_successes[-10:]

        if success:
            self.performance['successful_transitions'] += 1

        # Update Game Theory agent success tracking
        self.game_theory_agent.update_success(success)

        # Update emotion history from negotiator
        if 'emotion_history' in negotiation_result and negotiation_result['emotion_history']:
            self.emotion_history = negotiation_result['emotion_history'].copy()

        turns = self.turns
        if not turns:
            # Model state was lost (e.g. a new instance): rebuild from the
            # negotiator's per-round records, which carry context_key too.
            turns = [
                {'context_key': r.get('context_key'), 'rl_state_key': None,
                 'predictions': r.get('predictions', []), 'selected_emotion': r.get('selected_emotion')}
                for r in negotiation_result.get('agent_predictions_history', []) if isinstance(r, dict)
            ]
        if not turns:
            print("  ⚠️ update_model: no turns recorded, nothing to learn")
            return

        # ρ: the scenario's own target / agreed value, all in the same unit (days,
        # minutes, minutes past 8 PM). Lower is better in every dataset (decision 14).
        # Before, a missing target defaulted to 30 "days" for every dataset.
        target = negotiation_result.get('creditor_target_days')
        achieved = negotiation_result.get('collection_days')
        direction = negotiation_result.get('utility_direction', 'lower_is_better')
        collection_rate = time_parse.outcome_ratio(target, achieved, direction) if success else 0.0
        # Character matches: learn from the verifier's manipulation-discounted
        # reward R = clip(O_i) * (1 - m) instead of the raw collection rate, so a
        # manipulative agreement raises reliability less, or lowers it (R < 0).
        if negotiation_result.get('reward') is not None:
            collection_rate = float(negotiation_result['reward']) if success else 0.0

        # 1. Q-learning: TD over every turn, terminal R = 1 + O_i (or -0.5)
        idx = [i for i, t in enumerate(turns) if t.get('rl_state_key') and t.get('selected_emotion')]
        used = [turns[i] for i in idx]
        steps = [(t['rl_state_key'], t['selected_emotion']) for t in used]
        reward = q_state.terminal_reward(success, target, achieved, direction)
        step_r = None
        if self.learning.step_reward and steps:
            # Optional dense reward: potential-based gap closing minus this side's
            # per-line manipulation (turn_manipulation[i] = i-th own line's posterior).
            manip = list(negotiation_result.get('turn_manipulation') or [])
            step_r = q_state.step_rewards([t.get('gap') for t in used], target,
                                          [manip[i] if i < len(manip) else 0.0 for i in idx],
                                          self.learning, self.online_rl_agent.table.gamma)
        self.online_rl_agent.learn_episode(steps, reward, success, step_r)

        # 2. Orchestrator reliability
        self._learn_from_trajectory(turns, success, negotiation_rounds, collection_rate)

        # 3. Calibrated scoring (opt-in): terminal discounted-Brier macro update
        #    on the manipulation-discounted reward R_obj. Prefer the verifier's
        #    reward when present (already R = clip(O_i)*(1-m)); else the
        #    collection rate on a win, a small negative on a breakdown.
        if self.calibrated and self.scorer is not None and self._calib_trajectory:
            if negotiation_result.get('reward') is not None:
                r_obj = float(negotiation_result['reward'])
            elif success:
                r_obj = float(collection_rate)
            else:
                r_obj = -0.3
            self.scorer.macro_update(self._calib_trajectory, r_obj)

        self._start_episode()

    def get_stats(self) -> Dict[str, Any]:
        """Get comprehensive model statistics"""
        # Create dummy context for statistics
        current_context = TransitionContext(
            current_emotion=self.current_emotion,
            debtor_emotion='N',
            negotiation_phase='middle',
            round_number=self.negotiation_round,
            emotional_history=self.emotion_history[-5:] if self.emotion_history else [],
            debt_amount=0,
            recent_success_rate=np.mean(self.recent_successes) if self.recent_successes else 0.5,
            gap_size=0
        )
        
        success_rates = self.orchestrator.get_context_success_rates(current_context)
        learning_summary = self.orchestrator.get_learning_history_summary()
        
        return {
            'current_emotion': self.current_emotion,
            'current_emotion_name': EMOTION_NAMES[self.current_emotion],
            'round_number': self.negotiation_round,
            'emotion_history': self.emotion_history[-10:],
            'performance': {
                'success_rate': (
                    self.performance['successful_transitions'] / 
                    self.performance['total_transitions'] 
                    if self.performance['total_transitions'] > 0 else 0.0
                ),
                'total_transitions': self.performance['total_transitions'],
                'successful_transitions': self.performance['successful_transitions'],
                'agent_selections': dict(self.performance['agent_selections'])
            },
            'learning': {
                'exploration_rate': self.orchestrator.exploration_rate,
                'learning_events': len(self.orchestrator.learning_history),
                'context_success_rates': success_rates,
                'learning_summary': learning_summary
            },
            # Removed HMM state section
        }
    
    def reset(self) -> None:
        """Reset model state for new negotiation"""
        # Only reset current emotion and negotiation state
        # The negotiator calls reset() before the experiment calls update_model(),
        # so the turn record (self.turns) and recent_successes must survive here.
        self.current_emotion = 'N'
        self.negotiation_round = 0

        # Reset agent states but keep learned knowledge
        self.game_theory_agent.last_debtor_emotion = None
        self.game_theory_agent.last_agent_emotion = None
        self.game_theory_agent.last_successful = True
        
        # Reset Online RL experience buffer
        self.online_rl_agent.experience_buffer = []

# ========== For backward compatibility ==========
# BaseEmotionModel interface implementation
class BaseBayesianTransitionModel(BaseEmotionModel):
    """Wrapper for compatibility with existing negotiator code"""
    
    def __init__(self, exploration_rate: float = 0.2):
        self.model = BayesianTransitionModel(exploration_rate)
        self.agent_name = "BayesianTransition"
    
    def select_emotion(self, state: Dict[str, Any]) -> Dict[str, Any]:
        return self.model.select_emotion(state)
    
    def update_model(self, negotiation_result: Dict[str, Any]) -> None:
        self.model.update_model(negotiation_result)
    
    def get_stats(self) -> Dict[str, Any]:
        return self.model.get_stats()
    
    def reset(self) -> None:
        self.model.reset()



def run_bayesian_transition_experiment(
    scenarios: List[Dict[str, Any]],
    iterations: int = 10,
    model_creditor: str = "gpt-4o-mini",
    model_debtor: str = "gpt-4o-mini",
    debtor_emotion: str = "neutral",
    debtor_model_type: str = "vanilla",
    max_dialog_len: int = 30,
    out_dir: str = "results/bayesian_transition"
) -> Dict[str, Any]:
    """Run Bayesian Transition Optimization experiment with detailed logging"""
    
    from llm.negotiator_multiagent import DebtNegotiator
    import os
    
    # Create output directory
    if not os.path.exists(out_dir):
        os.makedirs(out_dir)
    
    # Create model
    model = BayesianTransitionModel(exploration_rate=0.2)
    
    # Main results structure
    results = {
        'experiment_type': 'bayesian_transition_optimization',
        'timestamp': datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        'config': {
            'iterations': iterations,
            'scenarios': len(scenarios),
            'model_creditor': model_creditor,
            'model_debtor': model_debtor,
            'debtor_emotion': debtor_emotion,
            'max_dialog_len': max_dialog_len,
            'mode': 'bayesian_orchestration'
        },
        'detailed_negotiations': [],  # Will contain ALL negotiation details
        'summary_statistics': {},
        'transition_analysis': {}
    }
    
    all_negotiation_results = []
    
    print("="*80)
    print("🧠 BAYESIAN TRANSITION OPTIMIZATION EXPERIMENT")
    print("="*80)
    print(f"Iterations: {iterations}")
    print(f"Scenarios: {len(scenarios)}")
    print("Mode: Detailed logging enabled")
    print("="*80)
    
    for iteration in range(iterations):
        print(f"\n🔄 Iteration {iteration + 1}/{iterations}")
        
        for scenario_idx, scenario in enumerate(scenarios):
            print(f"\n  🎭 Scenario {scenario_idx + 1}/{len(scenarios)}: {scenario['id']}")
            
            # Create negotiator
            negotiator = DebtNegotiator(
                config=scenario,
                emotion_model=model,
                model_creditor=model_creditor,
                model_debtor=model_debtor,
                debtor_emotion=debtor_emotion,
                debtor_model_type=debtor_model_type
            )
            
            # Run negotiation
            result = negotiator.run_negotiation(max_dialog_len=max_dialog_len)
            all_negotiation_results.append(result)
            
            # ===== EXTRACT DETAILED NEGOTIATION DATA =====
            negotiation_details = {
                'negotiation_id': f"iter{iteration+1}_scen{scenario_idx+1}",
                'iteration': iteration + 1,
                'scenario_id': scenario['id'],
                'timestamp': datetime.now().strftime("%H:%M:%S"),
                'outcome': {
                    'final_state': result.get('final_state', 'unknown'),
                    'success': result.get('success', False),
                    'collection_days': result.get('collection_days') or 0,
                    # the row's real target (None if it has none), never a 30-day default
                    'creditor_target_days': time_parse.result_target(result),
                    'collection_rate': time_parse.result_ratio(result) if result.get('success') else 0.0,
                    'negotiation_rounds': result.get('negotiation_rounds', 0),
                    'final_gap': result.get('final_gap', 0),
                    'initial_gap': result.get('initial_gap', 0)
                },
                'emotion_trajectory': {
                    'final_emotion_sequence': result.get('emotion_sequence', []),
                    'emotion_history': result.get('emotion_history', []),
                    'debtor_emotions': result.get('debtor_emotion_history', []),
                    'total_transitions': len(result.get('emotion_sequence', [])) - 1 if result.get('emotion_sequence') else 0
                },
                'agent_predictions_history': [],
                'conversation_history': [],
                'bayesian_decisions': [],
                'learning_updates': []
            }
            
            # 1. Extract agent predictions for each round
            if 'agent_predictions_history' in result:
                for round_idx, round_preds in enumerate(result['agent_predictions_history']):
                    round_details = {
                        'round': round_idx + 1,
                        'predictions': [],
                        'bayesian_decision': {},
                        'actual_emotion_used': None
                    }
                    
                    # Extract each agent's prediction
                    for pred in round_preds.get('predictions', []):
                        agent_pred = {
                            'agent_name': pred.get('agent', 'unknown'),
                            'recommended_emotion': pred.get('target', 'N'),
                            'confidence': pred.get('confidence', 0.5),
                            'reasoning': pred.get('reasoning', ''),
                            'value_score': pred.get('transition_value', 0.0)
                        }
                        round_details['predictions'].append(agent_pred)
                    
                    # Get Bayesian decision details
                    if 'bayesian_analysis' in result:
                        round_details['bayesian_decision'] = {
                            'selected_emotion': result['bayesian_analysis'].get('selected_emotion', 'N'),
                            'confidence': result['bayesian_analysis'].get('confidence', 0.5),
                            'exploration': result['bayesian_analysis'].get('exploration', False),
                            'agent_agreement': result['bayesian_analysis'].get('agent_agreement', {})
                        }
                    
                    # Get actual emotion used (from sequence)
                    if result.get('emotion_sequence') and round_idx < len(result['emotion_sequence']):
                        round_details['actual_emotion_used'] = result['emotion_sequence'][round_idx]
                    
                    negotiation_details['agent_predictions_history'].append(round_details)
            
            # 2. Extract conversation history
            if 'dialog_history' in result:
                for dialog_round, dialog in enumerate(result['dialog_history']):
                    conversation_round = {
                        'round': dialog_round + 1,
                        'creditor_message': dialog.get('creditor', ''),
                        'debtor_message': dialog.get('debtor', ''),
                        'creditor_emotion': dialog.get('creditor_emotion', 'N'),
                        'debtor_emotion': dialog.get('debtor_emotion', 'N'),
                        'temperature': dialog.get('temperature', 0.7)
                    }
                    negotiation_details['conversation_history'].append(conversation_round)
            
            # 3. Extract Bayesian decisions from emotion_config
            if 'emotion_config' in result:
                emo_config = result['emotion_config']
                bayesian_info = {
                    'final_selected_emotion': emo_config.get('emotion', 'N'),
                    'emotion_name': emo_config.get('emotion_name', 'Neutral'),
                    'confidence': emo_config.get('confidence', 0.5),
                    'transition': emo_config.get('transition', 'N->N'),
                    'explanation': emo_config.get('explanation', ''),
                    'policy_mode': emo_config.get('policy_mode', 'unknown'),
                    'temperature': emo_config.get('temperature', 0.7)
                }
                
                # Add Bayesian analysis if available
                if 'bayesian_analysis' in emo_config:
                    bayesian_info['bayesian_analysis'] = {
                        'selection_mechanism': emo_config['bayesian_analysis'].get('selection_mechanism', ''),
                        'transition_probabilities': emo_config['bayesian_analysis'].get('transition_probabilities', {}),
                        'agent_reliability': emo_config['bayesian_analysis'].get('agent_reliability', {})
                    }
                
                # Add agent agreement stats
                if 'agent_predictions' in emo_config:
                    agent_agreement = []
                    for agent_pred in emo_config['agent_predictions']:
                        agent_agreement.append({
                            'agent': agent_pred.get('agent', 'unknown'),
                            'recommended': agent_pred.get('target', 'N'),
                            'agreed': agent_pred.get('target', 'N') == emo_config.get('emotion', 'N')
                        })
                    bayesian_info['agent_agreement'] = agent_agreement
                
                negotiation_details['bayesian_decisions'].append(bayesian_info)
            
            # 4. Extract learning updates
            if 'context_history' in result and 'emotion_sequence' in result:
                learning_updates = []
                for i in range(len(result['context_history'])):
                    if i < len(result.get('emotion_sequence', [])) - 1:
                        update = {
                            'round': i + 1,
                            'context': result['context_history'][i],
                            'transition': f"{result['emotion_sequence'][i]}->{result['emotion_sequence'][i+1]}",
                            'agent_predictions': []
                        }
                        learning_updates.append(update)
                negotiation_details['learning_updates'] = learning_updates
            
            # Add to results
            results['detailed_negotiations'].append(negotiation_details)
            
            # Update model
            model.update_model(result)
            
            # Clean up GPU memory after each negotiation (important for offline models)
            try:
                negotiator.cleanup_models()
            except Exception as e:
                print(f"⚠️ Cleanup warning: {e}")
            
            # Print brief summary
            outcome = "✅" if result.get('final_state') == 'accept' else "❌"
            days = result.get('collection_days', 'N/A')
            print(f"    {outcome} Result: {result.get('final_state')} | Days: {days}")
            
            # Print emotion summary if available
            if 'emotion_sequence' in result and result['emotion_sequence']:
                emotions = "→".join(result['emotion_sequence'][-5:])  # Last 5 emotions
                print(f"    🎭 Emotions: {emotions}")
    
    # ===== CALCULATE SUMMARY STATISTICS =====
    successful = [r for r in all_negotiation_results if r.get('final_state') == 'accept']
    success_rate = len(successful) / len(all_negotiation_results) if all_negotiation_results else 0
    
    # Collection rates - MATCH VANILLA METHOD
    collection_rates = []
    for r in successful:
        # the row's own target and direction; no 30-day default (time_parse.result_ratio)
        collection_rate = time_parse.result_ratio(r)
        if collection_rate is not None:
            collection_rates.append(collection_rate)
    
    # Rounds
    negotiation_rounds = [r.get('negotiation_rounds', 0) for r in all_negotiation_results]
    
    # Emotion transition analysis
    all_transitions = []
    for negot in results['detailed_negotiations']:
        seq = negot['emotion_trajectory']['final_emotion_sequence']
        if seq and len(seq) > 1:
            for i in range(len(seq) - 1):
                all_transitions.append(f"{seq[i]}→{seq[i+1]}")
    
    from collections import Counter
    transition_counts = Counter(all_transitions)
    
    # Agent performance analysis
    agent_performance = {}
    for negot in results['detailed_negotiations']:
        for round_preds in negot['agent_predictions_history']:
            actual_emotion = round_preds.get('actual_emotion_used')
            if actual_emotion:
                for pred in round_preds['predictions']:
                    agent = pred['agent_name']
                    if agent not in agent_performance:
                        agent_performance[agent] = {'total': 0, 'correct': 0}
                    agent_performance[agent]['total'] += 1
                    if pred['recommended_emotion'] == actual_emotion:
                        agent_performance[agent]['correct'] += 1
    
    # Calculate transition success rates
    transition_success_counts = defaultdict(int)
    transition_total_counts = defaultdict(int)
    
    for negot in results['detailed_negotiations']:
        seq = negot['emotion_trajectory']['final_emotion_sequence']
        success = negot['outcome']['success']
        
        if seq and len(seq) > 1:
            for i in range(len(seq) - 1):
                transition = f"{seq[i]}→{seq[i+1]}"
                transition_total_counts[transition] += 1
                if success:
                    transition_success_counts[transition] += 1
    
    transition_success_rates = {
        trans: success_count / transition_total_counts[trans]
        for trans, success_count in transition_success_counts.items()
        if transition_total_counts[trans] > 0
    }
    
    # Compile summary statistics
    import numpy as np
    
    results['summary_statistics'] = {
        'success_rate': float(success_rate),
        'collection_rate': {
            'mean': float(np.mean(collection_rates)) if collection_rates else 0,
            'std': float(np.std(collection_rates)) if collection_rates else 0,
            'min': float(min(collection_rates)) if collection_rates else 0,
            'max': float(max(collection_rates)) if collection_rates else 0,
            'median': float(np.median(collection_rates)) if collection_rates else 0,
            'n_samples': len(collection_rates)
        },
        'negotiation_rounds': {
            'mean': float(np.mean(negotiation_rounds)) if negotiation_rounds else 0,
            'std': float(np.std(negotiation_rounds)) if negotiation_rounds else 0,
            'min': int(min(negotiation_rounds)) if negotiation_rounds else 0,
            'max': int(max(negotiation_rounds)) if negotiation_rounds else 0,
            'median': float(np.median(negotiation_rounds)) if negotiation_rounds else 0,
            'n_samples': len(negotiation_rounds)
        },
        'emotion_transitions': {
            'total_transitions': len(all_transitions),
            'unique_transitions': len(transition_counts),
            'most_common_transitions': dict(transition_counts.most_common(10)),
            'transition_entropy': float(-sum((count/len(all_transitions)) * np.log2(count/len(all_transitions)) 
                                          for count in transition_counts.values())) if all_transitions else 0
        },
        'agent_performance': {
            agent: {
                'accuracy': perf['correct'] / perf['total'] if perf['total'] > 0 else 0,
                'total_predictions': perf['total'],
                'correct_predictions': perf['correct']
            } for agent, perf in agent_performance.items()
        },
        'counts': {
            'total_negotiations': len(all_negotiation_results),
            'successful_negotiations': len(successful),
            'failed_negotiations': len(all_negotiation_results) - len(successful),
            'total_dialog_rounds': sum(negotiation_rounds)
        }
    }
    
    # Transition analysis
    results['transition_analysis'] = {
        'transition_counts': dict(transition_counts),
        'transition_success_counts': dict(transition_success_counts),
        'transition_success_rates': transition_success_rates,
        'most_common_transitions': transition_counts.most_common(10),
        'most_successful_transitions': sorted(
            transition_success_rates.items(), 
            key=lambda x: x[1], 
            reverse=True
        )[:10]
    }
    
    # Bayesian model statistics
    results['model_statistics'] = model.get_stats()
    
    # ===== ADD STATISTICAL ANALYSIS WITH 95% CONFIDENCE INTERVALS =====
    results = enhance_results_with_statistics(
        results, 
        all_negotiation_results, 
        scenarios, 
        method="bootstrap"
    )
    
    # ===== SAVE COMPLETE RESULTS =====
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    result_file = f"{out_dir}/bayesian_transition_{timestamp}.json"
    
    with open(result_file, "w", encoding='utf-8') as f:
        json.dump(results, f, indent=2, default=str)
    
    # ===== PRINT SUMMARY WITH CONFIDENCE INTERVALS =====
    print("\n" + "="*80)
    print("📊 BAYESIAN EXPERIMENT RESULTS SUMMARY")
    print("="*80)
    
    # Print statistical analysis with CIs
    if 'statistical_analysis' in results:
        print(format_ci_results(results['statistical_analysis']))
        print("="*80)
    print("="*80)
    
    stats = results['summary_statistics']
    print("\n🎯 PERFORMANCE METRICS:")
    print(f"  Success Rate:        {stats['success_rate']:.1%}")
    print(f"  Collection Rate:     {stats['collection_rate']['mean']:.3f} ± {stats['collection_rate']['std']:.3f}")
    print(f"  Negotiation Rounds:  {stats['negotiation_rounds']['mean']:.1f} ± {stats['negotiation_rounds']['std']:.1f}")
    
    print("\n🎭 EMOTION ANALYSIS:")
    print(f"  Total Transitions:   {stats['emotion_transitions']['total_transitions']}")
    print(f"  Unique Transitions:  {stats['emotion_transitions']['unique_transitions']}")
    
    if stats['emotion_transitions']['most_common_transitions']:
        print("  Top 3 Transitions:")
        for trans, count in list(stats['emotion_transitions']['most_common_transitions'].items())[:3]:
            success_rate = results['transition_analysis']['transition_success_rates'].get(trans, 0)
            print(f"    {trans}: {count} times ({success_rate:.1%} success)")
    
    print("\n🤖 AGENT PERFORMANCE:")
    for agent, perf in stats['agent_performance'].items():
        print(f"  {agent}: {perf['accuracy']:.1%} ({perf['correct_predictions']}/{perf['total_predictions']})")
    
    print("\n📈 DETAILED COUNTS:")
    print(f"  Negotiations: {stats['counts']['total_negotiations']} total")
    print(f"  Successful:   {stats['counts']['successful_negotiations']}")
    print(f"  Failed:       {stats['counts']['failed_negotiations']}")
    print(f"  Dialog Rounds:{stats['counts']['total_dialog_rounds']}")
    
    print(f"\n💾 Complete results saved to: {result_file}")
    print(f"   Contains {len(results['detailed_negotiations'])} detailed negotiations")
    
    return results