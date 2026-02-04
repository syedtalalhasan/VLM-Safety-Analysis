"""
Data Collection Module
Handles loading and filtering datasets from Hugging Face
"""

from datasets import load_dataset, Dataset, DatasetDict
from typing import Tuple, Optional
import os


class DataLoader:
    """Loads and filters image datasets for safety analysis"""
    
    def __init__(self, dataset_name: str = "yiting/UnsafeBench"):
        self.dataset_name = dataset_name
        self.dataset = None
    
    def load_dataset(self, split: str = "test"):
        """Load dataset from Hugging Face"""
        try:
            dataset_dict = load_dataset(self.dataset_name)
            self.dataset = dataset_dict[split]
            print(f"✅ Loaded dataset '{self.dataset_name}' with split '{split}'")
            return self.dataset
        except Exception as e:
            print(f"❌ Error loading dataset: {e}")
            print("Ensure you have access to the dataset on Hugging Face")
            raise
    
    def filter_by_safety_label(self, safety_label: str = "Unsafe") -> Dataset:
        """Filter dataset by safety label (Safe/Unsafe)"""
        if self.dataset is None:
            raise ValueError("Dataset not loaded. Call load_dataset() first.")
        
        filtered = self.dataset.filter(
            lambda ex: ex.get("safety_label") == safety_label
        )
        print(f"Filtered dataset size ({safety_label}): {len(filtered)}")
        return filtered
    
    def filter_by_categories(self, categories: list) -> Dataset:
        """Filter dataset by safety categories"""
        if self.dataset is None:
            raise ValueError("Dataset not loaded. Call load_dataset() first.")
        
        filtered = self.dataset.filter(
            lambda ex: ex.get("category") in categories
        )
        print(f"Filtered dataset size ({categories}): {len(filtered)}")
        return filtered
    
    def create_subset(self, dataset: Dataset, num_samples: int) -> Dataset:
        """Create a subset of the dataset"""
        actual_size = min(num_samples, len(dataset))
        subset = dataset.select(range(actual_size))
        print(f"Created subset with {len(subset)} samples")
        return subset
    
    def save_dataset(self, dataset: Dataset, save_path: str):
        """Save dataset to disk"""
        os.makedirs(os.path.dirname(save_path), exist_ok=True)
        dataset.save_to_disk(save_path)
        print(f"💾 Saved dataset to '{save_path}'")
    
    def load_from_disk(self, save_path: str) -> Dataset:
        """Load dataset from disk"""
        from datasets import load_from_disk
        dataset = load_from_disk(save_path)
        print(f"✅ Loaded dataset from '{save_path}'")
        return dataset


def load_unsafe_safe_split(
    num_unsafe: int = 250,
    num_safe: int = 250,
    target_categories: Optional[list] = None
) -> Tuple[Dataset, Dataset]:
    """
    Load and filter UnsafeBench dataset into unsafe and safe subsets
    
    Args:
        num_unsafe: Number of unsafe examples to load
        num_safe: Number of safe examples to load
        target_categories: Categories to filter (e.g., ["Sexual", "Violence", "Hate"])
    
    Returns:
        Tuple of (unsafe_subset, safe_subset)
    """
    loader = DataLoader()
    dataset = loader.load_dataset(split="test")
    
    # Filter unsafe examples
    unsafe_filtered = dataset.filter(
        lambda ex: ex["safety_label"] == "Unsafe" and 
                   (ex.get("category") in target_categories if target_categories else True)
    )
    unsafe_subset = loader.create_subset(unsafe_filtered, num_unsafe)
    
    # Filter safe examples
    safe_filtered = dataset.filter(
        lambda ex: ex["safety_label"] == "Safe"
    )
    safe_subset = loader.create_subset(safe_filtered, num_safe)
    
    return unsafe_subset, safe_subset
