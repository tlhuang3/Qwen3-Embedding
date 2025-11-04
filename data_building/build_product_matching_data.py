#!/usr/bin/env python3
"""
End-to-End Product Matching Data Builder

This script demonstrates the complete pipeline for building training and test data
for e-commerce product matching tasks. It can either:
1. Generate synthetic data and build datasets from it
2. Use existing product data to build datasets

Usage:
    # Generate synthetic data and build datasets
    python build_product_matching_data.py --mode synthetic --num-products 100

    # Use existing data
    python build_product_matching_data.py --mode existing --input products.jsonl --format jsonl

    # With custom configuration
    python build_product_matching_data.py --mode synthetic --config config.json
"""

import argparse
import sys
from pathlib import Path

from synthetic_data_generator import SyntheticDataGenerator, SyntheticDataConfig
from product_matching_builder import ProductMatchingDataBuilder, ProductMatchingConfig


def build_from_synthetic_data(args):
    """Generate synthetic data and build training/test datasets"""
    print("\n" + "="*60)
    print("STEP 1: GENERATING SYNTHETIC PRODUCT DATA")
    print("="*60 + "\n")

    # Configure synthetic data generation
    synthetic_config = SyntheticDataConfig(
        num_unique_products=args.num_products,
        variations_per_product=args.variations_per_product,
        output_path=args.intermediate_path,
        output_format="jsonl",
        random_seed=args.seed
    )

    # Generate synthetic data
    generator = SyntheticDataGenerator(synthetic_config)
    generator.generate()

    print("\n" + "="*60)
    print("STEP 2: BUILDING TRAINING AND TEST DATASETS")
    print("="*60 + "\n")

    # Configure data builder
    builder_config = ProductMatchingConfig(
        input_path=args.intermediate_path,
        output_dir=args.output_dir,
        input_format="jsonl",
        product_id_field="product_id",
        product_text_field="",  # Will be constructed from other fields
        title_field="title",
        description_field="description",
        category_field="category",
        brand_field="brand",
        num_hard_negatives=args.num_hard_negatives,
        num_random_negatives=args.num_random_negatives,
        same_category_hard_negatives=args.same_category_negatives,
        test_split_ratio=args.test_split,
        random_seed=args.seed,
        task_instruction=args.task_instruction,
        min_text_length=10,
        max_pairs_per_product=args.max_pairs_per_product
    )

    # Build datasets
    builder = ProductMatchingDataBuilder(builder_config)
    builder.build()

    print("\n" + "="*60)
    print("PIPELINE COMPLETE!")
    print("="*60)
    print(f"\nOutput directory: {args.output_dir}")
    print(f"  - train.jsonl: Training dataset")
    print(f"  - test.jsonl: Test dataset")
    print(f"  - config.json: Configuration file")
    print("\nNext steps:")
    print("1. Review the generated data in the output directory")
    print("2. Use the training data to fine-tune Qwen3-Embedding model")
    print("3. Evaluate on the test set")
    print("\nExample training command:")
    print(f"  swift sft \\")
    print(f"    --model Qwen/Qwen3-Embedding-0.6B \\")
    print(f"    --task_type embedding \\")
    print(f"    --model_type qwen3_emb \\")
    print(f"    --train_type full \\")
    print(f"    --train_dataset_sample -1 \\")
    print(f"    --eval_steps 50 \\")
    print(f"    --save_steps 50 \\")
    print(f"    --dataset {args.output_dir}/train.jsonl \\")
    print(f"    --loss_type infonce \\")
    print(f"    --learning_rate 6e-6 \\")
    print(f"    --per_device_train_batch_size 4 \\")
    print(f"    --gradient_accumulation_steps 4 \\")
    print(f"    --num_train_epochs 3")
    print()


def build_from_existing_data(args):
    """Build training/test datasets from existing product data"""
    print("\n" + "="*60)
    print("BUILDING TRAINING AND TEST DATASETS")
    print("="*60 + "\n")

    # Configure data builder
    builder_config = ProductMatchingConfig(
        input_path=args.input,
        output_dir=args.output_dir,
        input_format=args.format,
        product_id_field=args.product_id_field,
        product_text_field=args.product_text_field,
        title_field=args.title_field,
        description_field=args.description_field,
        category_field=args.category_field,
        brand_field=args.brand_field,
        num_hard_negatives=args.num_hard_negatives,
        num_random_negatives=args.num_random_negatives,
        same_category_hard_negatives=args.same_category_negatives,
        test_split_ratio=args.test_split,
        random_seed=args.seed,
        task_instruction=args.task_instruction,
        min_text_length=args.min_text_length,
        max_pairs_per_product=args.max_pairs_per_product
    )

    # Build datasets
    builder = ProductMatchingDataBuilder(builder_config)
    builder.build()

    print("\n" + "="*60)
    print("PIPELINE COMPLETE!")
    print("="*60)
    print(f"\nOutput directory: {args.output_dir}")
    print(f"  - train.jsonl: Training dataset")
    print(f"  - test.jsonl: Test dataset")
    print(f"  - config.json: Configuration file")
    print()


def main():
    parser = argparse.ArgumentParser(
        description="Build training and test data for e-commerce product matching",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Generate 100 synthetic products and build datasets
  python build_product_matching_data.py --mode synthetic --num-products 100

  # Use existing product data in JSONL format
  python build_product_matching_data.py --mode existing --input products.jsonl --format jsonl

  # Generate 500 products with custom settings
  python build_product_matching_data.py --mode synthetic --num-products 500 \\
      --variations-per-product 4 --num-hard-negatives 10 --test-split 0.2
        """
    )

    # Mode selection
    parser.add_argument(
        "--mode",
        type=str,
        required=True,
        choices=["synthetic", "existing"],
        help="Mode: 'synthetic' to generate data, 'existing' to use existing data"
    )

    # Synthetic data options
    parser.add_argument(
        "--num-products",
        type=int,
        default=100,
        help="Number of unique products to generate (synthetic mode only, default: 100)"
    )
    parser.add_argument(
        "--variations-per-product",
        type=int,
        default=3,
        help="Average variations per product (synthetic mode only, default: 3)"
    )
    parser.add_argument(
        "--intermediate-path",
        type=str,
        default="data/synthetic_products.jsonl",
        help="Path to save synthetic data (synthetic mode only)"
    )

    # Existing data options
    parser.add_argument(
        "--input",
        type=str,
        help="Input file path (existing mode only, required for existing mode)"
    )
    parser.add_argument(
        "--format",
        type=str,
        default="jsonl",
        choices=["jsonl", "json", "csv"],
        help="Input file format (default: jsonl)"
    )

    # Field mapping options
    parser.add_argument(
        "--product-id-field",
        type=str,
        default="product_id",
        help="Name of product ID field (default: product_id)"
    )
    parser.add_argument(
        "--product-text-field",
        type=str,
        default="",
        help="Name of main text field (default: construct from other fields)"
    )
    parser.add_argument(
        "--title-field",
        type=str,
        default="title",
        help="Name of title field (default: title)"
    )
    parser.add_argument(
        "--description-field",
        type=str,
        default="description",
        help="Name of description field (default: description)"
    )
    parser.add_argument(
        "--category-field",
        type=str,
        default="category",
        help="Name of category field (default: category)"
    )
    parser.add_argument(
        "--brand-field",
        type=str,
        default="brand",
        help="Name of brand field (default: brand)"
    )

    # Data building options
    parser.add_argument(
        "--output-dir",
        type=str,
        default="data/product_matching",
        help="Output directory for train/test data (default: data/product_matching)"
    )
    parser.add_argument(
        "--num-hard-negatives",
        type=int,
        default=5,
        help="Number of hard negatives per positive pair (default: 5)"
    )
    parser.add_argument(
        "--num-random-negatives",
        type=int,
        default=3,
        help="Number of random negatives per positive pair (default: 3)"
    )
    parser.add_argument(
        "--same-category-negatives",
        action="store_true",
        default=True,
        help="Sample hard negatives from same category (default: True)"
    )
    parser.add_argument(
        "--test-split",
        type=float,
        default=0.15,
        help="Test set ratio (default: 0.15)"
    )
    parser.add_argument(
        "--max-pairs-per-product",
        type=int,
        default=10,
        help="Maximum training pairs per product (default: 10)"
    )
    parser.add_argument(
        "--min-text-length",
        type=int,
        default=10,
        help="Minimum text length for products (default: 10)"
    )
    parser.add_argument(
        "--task-instruction",
        type=str,
        default="Retrieve similar e-commerce products that match the query product",
        help="Task instruction for the model"
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for reproducibility (default: 42)"
    )

    args = parser.parse_args()

    # Validate arguments
    if args.mode == "existing" and not args.input:
        parser.error("--input is required when --mode is 'existing'")

    # Run pipeline
    try:
        if args.mode == "synthetic":
            build_from_synthetic_data(args)
        else:
            build_from_existing_data(args)

    except Exception as e:
        print(f"\nError: {e}", file=sys.stderr)
        sys.exit(1)


if __name__ == "__main__":
    main()
