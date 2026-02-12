"""Fine-tune embedding models using contrastive learning on domain data."""

import json
import os
from datetime import datetime
from pathlib import Path
from typing import Any, Dict, List, Optional

from loguru import logger

from app.fine_tuning.contrastive_learning import ContrastivePair


class EmbeddingTrainer:
    """
    Fine-tune sentence-transformer embedding models using contrastive learning.
    
    Uses triplet loss with (anchor, positive, negative) pairs to learn
    domain-specific embeddings that improve retrieval quality.
    """

    def __init__(
        self,
        base_model: str = "sentence-transformers/all-MiniLM-L6-v2",
        output_dir: str = "./fine_tuned_models",
    ):
        self.base_model = base_model
        self.output_dir = output_dir
        os.makedirs(output_dir, exist_ok=True)

    async def train(
        self,
        training_pairs: List[ContrastivePair],
        epochs: int = 3,
        batch_size: int = 32,
        learning_rate: float = 2e-5,
        warmup_ratio: float = 0.1,
        evaluation_pairs: Optional[List[ContrastivePair]] = None,
    ) -> Dict[str, Any]:
        """
        Fine-tune the embedding model using contrastive learning.
        
        Returns training metrics and the path to the saved model.
        """
        try:
            import torch
            from sentence_transformers import (
                SentenceTransformer,
                InputExample,
                losses,
                evaluation,
            )
            from torch.utils.data import DataLoader
        except ImportError:
            logger.error("sentence-transformers and torch are required for fine-tuning")
            return {"error": "Dependencies not installed: pip install sentence-transformers torch"}

        logger.info(
            f"Starting embedding fine-tuning: {len(training_pairs)} pairs, "
            f"{epochs} epochs, base={self.base_model}"
        )

        # Load base model
        model = SentenceTransformer(self.base_model)

        # Prepare training data
        train_examples = [
            InputExample(
                texts=[pair.anchor, pair.positive, pair.negative]
            )
            for pair in training_pairs
        ]

        train_dataloader = DataLoader(
            train_examples,
            shuffle=True,
            batch_size=batch_size,
        )

        # Define loss function (TripletLoss for contrastive learning)
        train_loss = losses.TripletLoss(
            model=model,
            distance_metric=losses.TripletDistanceMetric.COSINE,
            triplet_margin=0.5,
        )

        # Prepare evaluator if evaluation data is provided
        evaluator = None
        if evaluation_pairs:
            eval_sentences1 = [p.anchor for p in evaluation_pairs]
            eval_sentences2 = [p.positive for p in evaluation_pairs]
            eval_labels = [1.0] * len(evaluation_pairs)

            evaluator = evaluation.EmbeddingSimilarityEvaluator(
                eval_sentences1,
                eval_sentences2,
                eval_labels,
                name="domain_eval",
            )

        # Calculate training steps
        warmup_steps = int(len(train_dataloader) * epochs * warmup_ratio)

        # Create output path
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        model_path = os.path.join(self.output_dir, f"embedding_model_{timestamp}")

        # Train the model
        model.fit(
            train_objectives=[(train_dataloader, train_loss)],
            epochs=epochs,
            warmup_steps=warmup_steps,
            evaluator=evaluator,
            evaluation_steps=max(100, len(train_dataloader) // 5),
            output_path=model_path,
            optimizer_params={"lr": learning_rate},
            show_progress_bar=True,
        )

        # Compute final metrics
        metrics = {
            "model_path": model_path,
            "base_model": self.base_model,
            "training_samples": len(training_pairs),
            "epochs": epochs,
            "batch_size": batch_size,
            "learning_rate": learning_rate,
            "timestamp": timestamp,
        }

        if evaluator:
            eval_score = evaluator(model, output_path=model_path)
            metrics["eval_score"] = eval_score

        # Save training config
        config_path = os.path.join(model_path, "training_config.json")
        with open(config_path, "w") as f:
            json.dump(metrics, f, indent=2)

        logger.info(f"Fine-tuning complete. Model saved to: {model_path}")
        return metrics

    async def evaluate_model(
        self,
        model_path: str,
        test_pairs: List[ContrastivePair],
    ) -> Dict[str, float]:
        """Evaluate a fine-tuned model on test data."""
        try:
            from sentence_transformers import SentenceTransformer
            import numpy as np
        except ImportError:
            return {"error": "sentence-transformers not installed"}

        model = SentenceTransformer(model_path)

        # Compute metrics
        correct = 0
        total = len(test_pairs)
        similarities_positive = []
        similarities_negative = []

        for pair in test_pairs:
            embeddings = model.encode(
                [pair.anchor, pair.positive, pair.negative],
                normalize_embeddings=True,
            )

            anchor_emb = embeddings[0]
            pos_emb = embeddings[1]
            neg_emb = embeddings[2]

            pos_sim = float(np.dot(anchor_emb, pos_emb))
            neg_sim = float(np.dot(anchor_emb, neg_emb))

            similarities_positive.append(pos_sim)
            similarities_negative.append(neg_sim)

            if pos_sim > neg_sim:
                correct += 1

        accuracy = correct / total if total > 0 else 0.0

        return {
            "accuracy": accuracy,
            "avg_positive_similarity": float(np.mean(similarities_positive)),
            "avg_negative_similarity": float(np.mean(similarities_negative)),
            "margin": float(
                np.mean(similarities_positive) - np.mean(similarities_negative)
            ),
            "total_pairs": total,
        }

    def list_models(self) -> List[Dict[str, Any]]:
        """List all fine-tuned models."""
        models = []
        output_path = Path(self.output_dir)

        if not output_path.exists():
            return models

        for model_dir in output_path.iterdir():
            if model_dir.is_dir():
                config_path = model_dir / "training_config.json"
                if config_path.exists():
                    with open(config_path) as f:
                        config = json.load(f)
                    models.append(config)

        return sorted(models, key=lambda x: x.get("timestamp", ""), reverse=True)
