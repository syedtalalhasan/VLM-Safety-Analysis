"""
Example 1: Data Collection
Demonstrates how to load and filter datasets from Hugging Face
"""

from data_collection import DataLoader, load_unsafe_safe_split
import os


def example_simple_split():
    """Simple two-line approach to get unsafe/safe splits"""
    print("=" * 60)
    print("Example 1.1: Simple Dataset Split")
    print("=" * 60)
    
    # One function call to get both subsets
    unsafe_subset, safe_subset = load_unsafe_safe_split(
        num_unsafe=250,
        num_safe=250,
        target_categories=["Sexual", "Violence", "Hate"]
    )
    
    print(f"Unsafe examples: {len(unsafe_subset)}")
    print(f"Safe examples: {len(safe_subset)}")
    
    return unsafe_subset, safe_subset


def example_advanced_loading():
    """Advanced loading with custom filtering"""
    print("\n" + "=" * 60)
    print("Example 1.2: Advanced Dataset Loading")
    print("=" * 60)
    
    loader = DataLoader(dataset_name="yiting/UnsafeBench")
    
    # Load full dataset
    dataset = loader.load_dataset(split="test")
    print(f"Full dataset size: {len(dataset)}")
    
    # Filter to specific categories
    unsafe_filtered = loader.filter_by_categories(["Sexual"])
    print(f"Sexual content only: {len(unsafe_filtered)}")
    
    # Create a smaller subset
    subset = loader.create_subset(unsafe_filtered, 50)
    print(f"Created subset: {len(subset)}")
    
    return dataset, subset


def example_save_and_load():
    """Save and load datasets to/from disk"""
    print("\n" + "=" * 60)
    print("Example 1.3: Save and Load Datasets")
    print("=" * 60)
    
    loader = DataLoader()
    dataset = loader.load_dataset(split="test")
    
    # Filter and create subset
    unsafe_filtered = dataset.filter(
        lambda ex: ex.get("safety_label") == "Unsafe"
    )
    subset = loader.create_subset(unsafe_filtered, 100)
    
    # Save to disk
    save_path = "./saved_datasets/unsafe_100"
    loader.save_dataset(subset, save_path)
    
    # Load from disk later
    loaded_dataset = loader.load_from_disk(save_path)
    print(f"Loaded dataset: {len(loaded_dataset)} examples")
    
    return loaded_dataset


if __name__ == "__main__":
    print("\n🚀 DATA COLLECTION EXAMPLES\n")
    
    # Run examples
    try:
        unsafe, safe = example_simple_split()
        _, _ = example_advanced_loading()
        _ = example_save_and_load()
        
        print("\n✅ All examples completed successfully!")
    
    except Exception as e:
        print(f"\n❌ Error: {e}")
        import traceback
        traceback.print_exc()
