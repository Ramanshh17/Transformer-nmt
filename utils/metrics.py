"""
Evaluation metrics
"""
import sacrebleu
from typing import List


def calculate_bleu(predictions: List[str], references: List[str]) -> float:
    """
    Calculate BLEU score.
    
    Args:
        predictions: List of predicted translations
        references: List of reference translations
    Returns:
        BLEU score
    """
    # sacrebleu expects references as list of lists
    references = [[ref] for ref in references]
    
    bleu = sacrebleu.corpus_bleu(predictions, references)
    return bleu.score


def calculate_sentence_bleu(prediction: str, reference: str) -> float:
    """
    Calculate BLEU score for a single sentence.
    
    Args:
        prediction: Predicted translation
        reference: Reference translation
    Returns:
        BLEU score
    """
    bleu = sacrebleu.sentence_bleu(prediction, [reference])
    return bleu.score