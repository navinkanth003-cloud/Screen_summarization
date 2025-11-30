"""
Evaluation metrics for screen summarization.
"""

import torch
import numpy as np
from nltk.translate.bleu_score import sentence_bleu, SmoothingFunction
from nltk.translate.meteor_score import meteor_score
from rouge_score import rouge_scorer
import nltk

# Download required NLTK data
try:
    nltk.data.find('tokenizers/punkt')
except LookupError:
    nltk.download('punkt')
try:
    nltk.data.find('corpora/wordnet')
except LookupError:
    nltk.download('wordnet')


class SummarizationMetrics:
    """Metrics for evaluating screen summarization."""
    
    def __init__(self):
        self.rouge_scorer = rouge_scorer.RougeScorer(['rouge1', 'rouge2', 'rougeL'], use_stemmer=True)
        self.smoothing = SmoothingFunction().method1
    
    def compute_bleu(self, reference, hypothesis):
        """
        Compute BLEU score.
        
        Args:
            reference: Reference text (string)
            hypothesis: Generated text (string)
        
        Returns:
            BLEU score (float)
        """
        reference_tokens = reference.lower().split()
        hypothesis_tokens = hypothesis.lower().split()
        
        # BLEU expects list of references
        return sentence_bleu([reference_tokens], hypothesis_tokens, smoothing_function=self.smoothing)
    
    def compute_rouge(self, reference, hypothesis):
        """
        Compute ROUGE scores.
        
        Args:
            reference: Reference text (string)
            hypothesis: Generated text (string)
        
        Returns:
            Dictionary with ROUGE-1, ROUGE-2, ROUGE-L scores
        """
        scores = self.rouge_scorer.score(reference, hypothesis)
        return {
            'rouge1': scores['rouge1'].fmeasure,
            'rouge2': scores['rouge2'].fmeasure,
            'rougeL': scores['rougeL'].fmeasure
        }
    
    def compute_meteor(self, reference, hypothesis):
        """
        Compute METEOR score.
        
        Args:
            reference: Reference text (string)
            hypothesis: Generated text (string)
        
        Returns:
            METEOR score (float)
        """
        reference_tokens = reference.lower().split()
        hypothesis_tokens = hypothesis.lower().split()
        
        return meteor_score([reference_tokens], hypothesis_tokens)
    
    def compute_accuracy(self, reference, hypothesis):
        """
        Compute exact match accuracy.
        
        Args:
            reference: Reference text (string)
            hypothesis: Generated text (string)
        
        Returns:
            1.0 if exact match, 0.0 otherwise
        """
        return 1.0 if reference.lower().strip() == hypothesis.lower().strip() else 0.0
    
    def compute_all_metrics(self, reference, hypothesis):
        """
        Compute all metrics.
        
        Args:
            reference: Reference text (string)
            hypothesis: Generated text (string)
        
        Returns:
            Dictionary with all metrics
        """
        rouge_scores = self.compute_rouge(reference, hypothesis)
        
        return {
            'bleu': self.compute_bleu(reference, hypothesis),
            'rouge1': rouge_scores['rouge1'],
            'rouge2': rouge_scores['rouge2'],
            'rougeL': rouge_scores['rougeL'],
            'meteor': self.compute_meteor(reference, hypothesis),
            'accuracy': self.compute_accuracy(reference, hypothesis)
        }
    
    def compute_batch_metrics(self, references, hypotheses):
        """
        Compute metrics for a batch of samples.
        
        Args:
            references: List of reference texts
            hypotheses: List of generated texts
        
        Returns:
            Dictionary with average metrics
        """
        all_metrics = {
            'bleu': [],
            'rouge1': [],
            'rouge2': [],
            'rougeL': [],
            'meteor': [],
            'accuracy': []
        }
        
        for ref, hyp in zip(references, hypotheses):
            metrics = self.compute_all_metrics(ref, hyp)
            for key in all_metrics:
                all_metrics[key].append(metrics[key])
        
        # Compute averages
        avg_metrics = {key: np.mean(values) for key, values in all_metrics.items()}
        
        return avg_metrics


def tokens_to_text(token_ids, idx2word):
    """
    Convert token IDs to text.
    
    Args:
        token_ids: List or tensor of token IDs
        idx2word: Dictionary mapping indices to words
    
    Returns:
        Text string
    """
    if isinstance(token_ids, torch.Tensor):
        token_ids = token_ids.cpu().numpy()
    
    words = []
    for idx in token_ids:
        if idx == 0:  # <PAD>
            continue
        elif idx == 1:  # <START>
            continue
        elif idx == 2:  # <END>
            break
        else:
            words.append(idx2word.get(idx, "<UNK>"))
    
    return " ".join(words)


if __name__ == "__main__":
    # Test metrics
    print("Testing evaluation metrics...")
    
    metrics = SummarizationMetrics()
    
    reference = "This is a login screen with username and password fields"
    hypothesis = "Login screen with username and password input"
    
    scores = metrics.compute_all_metrics(reference, hypothesis)
    
    print("\nMetrics:")
    for metric, score in scores.items():
        print(f"{metric}: {score:.4f}")
    
    print("\n✅ Metrics test complete!")
