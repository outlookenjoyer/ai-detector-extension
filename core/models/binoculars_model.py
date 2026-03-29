import os
import mlx.core as mx
import mlx.nn as nn
import numpy as np
from mlx_lm import load
from huggingface_hub import snapshot_download
from transformers import AutoTokenizer


class BinocularsPredictor:
    def __init__(
        self, 
        observer_repo='mlx-community/Meta-Llama-3.1-8B-4bit', 
        performer_repo='mlx-community/Meta-Llama-3.1-8B-Instruct-4bit',
        weights_dir='./weights',
        threshold=0.9
    ):
        self.threshold = threshold
        
        os.makedirs(weights_dir, exist_ok=True)
        
        observer_path = os.path.join(weights_dir, 'llama-3.1-8b-4bit')
        performer_path = os.path.join(weights_dir, 'llama-3.1-8b-instruct-4bit')
        
        snapshot_download(repo_id=observer_repo, local_dir=observer_path, local_dir_use_symlinks=False)
        
        snapshot_download(repo_id=performer_repo, local_dir=performer_path, local_dir_use_symlinks=False)
        
        self.observer_model, _ = load(observer_path)
        self.performer_model, _ = load(performer_path)
        
        self.tokenizer = AutoTokenizer.from_pretrained(observer_path)
        
        if self.tokenizer.pad_token is None:
            self.tokenizer.pad_token = self.tokenizer.eos_token

    def _tokenize(self, batch):
        encodings = self.tokenizer(
            batch, 
            return_tensors='np', 
            padding='longest' if len(batch) > 1 else False, 
            truncation=True,
            max_length=512
        )
        return mx.array(encodings['input_ids']), mx.array(encodings['attention_mask'])

    def _get_logits(self, input_ids):
        observer_logits = self.observer_model(input_ids)
        performer_logits = self.performer_model(input_ids)
        mx.eval(observer_logits, performer_logits)
        
        observer_logits = observer_logits.astype(mx.float32)
        performer_logits = performer_logits.astype(mx.float32)
        
        return observer_logits, performer_logits

    def _perplexity(self, input_ids, attention_mask, logits):
        shifted_logits = logits[:, :-1, :]
        shifted_labels = input_ids[:, 1:]
        shifted_mask = attention_mask[:, 1:]

        losses = nn.losses.cross_entropy(shifted_logits, shifted_labels)
        masked_losses = losses * shifted_mask
        ppl = mx.sum(masked_losses, axis=1) / mx.sum(shifted_mask, axis=1)
        return np.array(ppl)

    def _cross_perplexity(self, attention_mask, observer_logits, performer_logits):
        performer_probs = mx.softmax(performer_logits, axis=-1)
        
        observer_logprobs = observer_logits - mx.logsumexp(observer_logits, axis=-1, keepdims=True)
        
        xppl_full = -mx.sum(performer_probs * observer_logprobs, axis=-1)
        
        masked_xppl = xppl_full * attention_mask
        xppl = mx.sum(masked_xppl, axis=1) / mx.sum(attention_mask, axis=1)
        return np.array(xppl)

    def predict(self, text: str, threshold: float = None) -> dict:
        active_threshold = threshold if threshold is not None else self.threshold

        batch = [text]
        input_ids, attention_mask = self._tokenize(batch)
        observer_logits, performer_logits = self._get_logits(input_ids)
        
        shifted_logits = observer_logits[:, :-1, :]
        shifted_labels = input_ids[:, 1:]
        shifted_mask = attention_mask[:, 1:]
        
        token_losses = nn.losses.cross_entropy(shifted_logits, shifted_labels)
        
        performer_probs = mx.softmax(performer_logits[:, :-1, :], axis=-1)
        observer_logprobs = shifted_logits - mx.logsumexp(shifted_logits, axis=-1, keepdims=True)
        token_xppl = -mx.sum(performer_probs * observer_logprobs, axis=-1)
        
        token_scores = (token_losses / (token_xppl + 1e-10))
        final_score = float(mx.mean(token_scores))
        
        token_scores_np = np.array(token_scores[0])
        final_score = float(np.mean(token_scores_np))
        
        tokens = [self.tokenizer.decode([t]) for t in input_ids[0, 1:].tolist()]
        
        min_val = active_threshold - 0.15
        max_val = active_threshold + 0.15
        
        display_scores = np.clip(token_scores_np, min_val, max_val)
        display_scores = (display_scores - min_val) / (max_val - min_val)

        return {
            'score': final_score,
            'is_ai': bool(final_score < active_threshold),
            'tokens': tokens,
            'token_scores': display_scores.tolist()
        }