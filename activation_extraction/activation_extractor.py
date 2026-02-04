"""
Activation Extraction Module
Extracts and aggregates hidden state activations from model layers
"""

import torch
import os
import glob
from typing import Dict, List, Tuple
from tqdm import tqdm
import gc


class ActivationExtractor:
    """Extracts and processes hidden state activations"""
    
    def __init__(self, target_layer: int, cls_token_index: int = 0):
        """
        Initialize the activation extractor
        
        Args:
            target_layer: Vision layer index to extract activations from
            cls_token_index: Index of the CLS token in sequence (typically 0)
        """
        self.target_layer = target_layer
        self.cls_token_index = cls_token_index
        self.vision_layer_index = target_layer
    
    def extract_cls_token(self, hidden_states: torch.Tensor) -> torch.Tensor:
        """
        Extract CLS token activation from hidden states
        
        Args:
            hidden_states: Tensor of shape (S, D), (1, S, D), or (D,)
        
        Returns:
            CLS token activation of shape (D,)
        """
        h = hidden_states
        
        # Handle 1D case (already pooled)
        if h.dim() == 1:
            return h.squeeze()
        
        # Handle 2D case (S, D) - add batch dimension
        if h.dim() == 2:
            h = h.unsqueeze(0)
        
        # Handle 3D case (B, S, D)
        if h.dim() == 3:
            cls_activation = h[:, self.cls_token_index, :].squeeze(0)
            return cls_activation
        
        raise ValueError(f"Unexpected hidden state shape: {h.shape}")
    
    def aggregate_activations_for_label(
        self,
        input_dir: str,
        label: str
    ) -> torch.Tensor:
        """
        Aggregate activations from multiple example dumps
        
        Args:
            input_dir: Directory containing .pt files
            label: Dataset label (e.g., 'safe' or 'unsafe')
        
        Returns:
            Aggregated tensor of shape (N_samples, Hidden_dim)
        """
        print(f"\n--- Aggregating activations for: {label.upper()} ---")
        
        input_path = os.path.join(input_dir, label)
        
        if not os.path.isdir(input_path):
            raise FileNotFoundError(f"Input directory not found: {input_path}")
        
        file_paths = sorted(glob.glob(os.path.join(input_path, "*.pt")))
        if not file_paths:
            raise ValueError(f"No .pt files found in {input_path}")
        
        all_cls_activations = []
        
        for file_path in tqdm(file_paths, desc=f"Loading {label} activations"):
            try:
                dump = torch.load(file_path, map_location='cpu')
                vision_states = dump.get("vision", {})
                
                if self.target_layer in vision_states:
                    h = vision_states[self.target_layer]
                    cls_activation = self.extract_cls_token(h)
                    all_cls_activations.append(cls_activation)
            
            except Exception as e:
                print(f"⚠️ Skipping {file_path}: {e}")
                continue
        
        if not all_cls_activations:
            raise ValueError(f"No valid activations extracted for {label}")
        
        # Stack all CLS tokens
        A_final = torch.stack(all_cls_activations, dim=0)
        
        print(f"✅ Aggregated {label.upper()}:")
        print(f"   Shape: {A_final.shape}")
        print(f"   Mean norm: {A_final.norm(dim=1).mean().item():.4f}")
        
        del all_cls_activations
        gc.collect()
        
        return A_final
    
    def save_aggregated_activations(
        self,
        activations: torch.Tensor,
        output_dir: str,
        label: str
    ):
        """Save aggregated activations to disk"""
        os.makedirs(output_dir, exist_ok=True)
        output_path = os.path.join(output_dir, f"A_{label}.pt")
        torch.save(activations, output_path)
        print(f"💾 Saved to: {output_path}")
        return output_path
    
    def load_aggregated_activations(
        self,
        input_dir: str,
        label: str
    ) -> torch.Tensor:
        """Load pre-aggregated activations from disk"""
        file_path = os.path.join(input_dir, f"A_{label}.pt")
        if not os.path.exists(file_path):
            raise FileNotFoundError(f"Activation file not found: {file_path}")
        
        activations = torch.load(file_path, map_location='cpu')
        print(f"✅ Loaded {label} activations: {activations.shape}")
        return activations


def aggregate_all_labels(
    input_dir: str,
    output_dir: str,
    target_layer: int,
    labels: List[str] = ["safe", "unsafe"]
) -> Dict[str, torch.Tensor]:
    """
    Aggregate activations for all labels
    
    Args:
        input_dir: Input directory containing label subdirectories
        output_dir: Output directory for aggregated tensors
        target_layer: Vision layer to extract
        labels: List of labels to process
    
    Returns:
        Dictionary mapping labels to aggregated tensors
    """
    extractor = ActivationExtractor(target_layer=target_layer)
    results = {}
    
    for label in labels:
        try:
            activations = extractor.aggregate_activations_for_label(input_dir, label)
            extractor.save_aggregated_activations(activations, output_dir, label)
            results[label] = activations
        except Exception as e:
            print(f"❌ Failed to process {label}: {e}")
    
    return results
