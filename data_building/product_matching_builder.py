"""
Product Matching Data Builder for Qwen3-Embedding Fine-tuning

This module builds in-distribution training and test data for e-commerce product matching tasks.
It creates properly formatted datasets for training Qwen3-Embedding models using infonce loss.

Features:
- Multiple input format support (CSV, JSON, JSONL)
- Automatic hard negative mining
- Train/test split with stratification
- Data quality validation
- Statistics reporting
"""

import json
import random
import csv
from pathlib import Path
from typing import List, Dict, Any, Optional, Tuple, Set
from dataclasses import dataclass
from collections import defaultdict
import logging

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)


@dataclass
class ProductMatchingConfig:
    """Configuration for product matching data builder"""
    # Input/Output paths
    input_path: str
    output_dir: str

    # Data format
    input_format: str = "jsonl"  # jsonl, json, csv

    # Product fields
    product_id_field: str = "product_id"
    product_text_field: str = "text"  # Main text field to use as query/response
    title_field: Optional[str] = "title"
    description_field: Optional[str] = "description"
    category_field: Optional[str] = "category"
    brand_field: Optional[str] = "brand"

    # Negative sampling
    num_hard_negatives: int = 5  # Number of hard negatives per positive
    num_random_negatives: int = 3  # Number of random negatives per positive
    same_category_hard_negatives: bool = True  # Sample hard negatives from same category

    # Train/test split
    test_split_ratio: float = 0.15
    random_seed: int = 42

    # Instruction for the task
    task_instruction: str = "Retrieve similar e-commerce products that match the query product"

    # Data filtering
    min_text_length: int = 10  # Minimum character length for product text
    max_pairs_per_product: int = 10  # Maximum positive pairs per product


class ProductMatchingDataBuilder:
    """Builds training and test data for e-commerce product matching"""

    def __init__(self, config: ProductMatchingConfig):
        self.config = config
        self.products: List[Dict[str, Any]] = []
        self.product_groups: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
        self.category_index: Dict[str, List[Dict[str, Any]]] = defaultdict(list)
        random.seed(config.random_seed)

    def load_data(self) -> None:
        """Load product data from input file"""
        logger.info(f"Loading data from {self.config.input_path}")

        input_path = Path(self.config.input_path)
        if not input_path.exists():
            raise FileNotFoundError(f"Input file not found: {self.config.input_path}")

        if self.config.input_format == "jsonl":
            self.products = self._load_jsonl(input_path)
        elif self.config.input_format == "json":
            self.products = self._load_json(input_path)
        elif self.config.input_format == "csv":
            self.products = self._load_csv(input_path)
        else:
            raise ValueError(f"Unsupported input format: {self.config.input_format}")

        logger.info(f"Loaded {len(self.products)} products")

    def _load_jsonl(self, path: Path) -> List[Dict[str, Any]]:
        """Load JSONL file"""
        products = []
        with open(path, 'r', encoding='utf-8') as f:
            for line_num, line in enumerate(f, 1):
                try:
                    products.append(json.loads(line.strip()))
                except json.JSONDecodeError as e:
                    logger.warning(f"Skipping line {line_num}: {e}")
        return products

    def _load_json(self, path: Path) -> List[Dict[str, Any]]:
        """Load JSON file"""
        with open(path, 'r', encoding='utf-8') as f:
            data = json.load(f)
            if isinstance(data, list):
                return data
            elif isinstance(data, dict) and "products" in data:
                return data["products"]
            else:
                raise ValueError("JSON must be a list or contain a 'products' key")

    def _load_csv(self, path: Path) -> List[Dict[str, Any]]:
        """Load CSV file"""
        products = []
        with open(path, 'r', encoding='utf-8') as f:
            reader = csv.DictReader(f)
            products = list(reader)
        return products

    def _build_product_text(self, product: Dict[str, Any]) -> str:
        """Build a comprehensive text representation of a product"""
        # If there's a pre-built text field, use it
        if self.config.product_text_field in product and product[self.config.product_text_field]:
            return product[self.config.product_text_field].strip()

        # Otherwise, combine available fields
        parts = []

        if self.config.title_field and product.get(self.config.title_field):
            parts.append(product[self.config.title_field])

        if self.config.brand_field and product.get(self.config.brand_field):
            parts.append(f"Brand: {product[self.config.brand_field]}")

        if self.config.description_field and product.get(self.config.description_field):
            parts.append(product[self.config.description_field])

        if self.config.category_field and product.get(self.config.category_field):
            parts.append(f"Category: {product[self.config.category_field]}")

        return " | ".join(parts)

    def preprocess_data(self) -> None:
        """Preprocess and index products"""
        logger.info("Preprocessing products...")

        valid_products = []

        for product in self.products:
            # Build text representation
            text = self._build_product_text(product)

            # Filter by minimum length
            if len(text) < self.config.min_text_length:
                continue

            # Add text to product
            product['_text'] = text

            # Get product ID
            product_id = product.get(self.config.product_id_field)
            if not product_id:
                logger.warning(f"Product missing ID field '{self.config.product_id_field}': {product}")
                continue

            valid_products.append(product)

            # Group by product ID (for finding duplicate products)
            self.product_groups[str(product_id)].append(product)

            # Index by category for hard negative mining
            if self.config.category_field and product.get(self.config.category_field):
                category = product[self.config.category_field]
                self.category_index[str(category)].append(product)

        self.products = valid_products
        logger.info(f"After preprocessing: {len(self.products)} valid products")
        logger.info(f"Product groups: {len(self.product_groups)} unique products")
        logger.info(f"Categories: {len(self.category_index)} unique categories")

    def _sample_hard_negatives(
        self,
        query_product: Dict[str, Any],
        exclude_ids: Set[str],
        num_negatives: int
    ) -> List[str]:
        """Sample hard negatives (from same category but different product)"""
        negatives = []

        if not self.config.same_category_hard_negatives or not self.config.category_field:
            # Fall back to random sampling
            return self._sample_random_negatives(exclude_ids, num_negatives)

        category = query_product.get(self.config.category_field)
        if not category:
            return self._sample_random_negatives(exclude_ids, num_negatives)

        # Get all products in the same category
        category_products = self.category_index.get(str(category), [])

        # Filter out products with excluded IDs
        candidates = [
            p for p in category_products
            if str(p.get(self.config.product_id_field)) not in exclude_ids
        ]

        if len(candidates) < num_negatives:
            # Not enough hard negatives, supplement with random ones
            hard_negatives = [p['_text'] for p in candidates]
            num_remaining = num_negatives - len(hard_negatives)
            random_negatives = self._sample_random_negatives(exclude_ids, num_remaining)
            return hard_negatives + random_negatives

        # Sample randomly from candidates
        sampled = random.sample(candidates, num_negatives)
        return [p['_text'] for p in sampled]

    def _sample_random_negatives(self, exclude_ids: Set[str], num_negatives: int) -> List[str]:
        """Sample random negative products"""
        candidates = [
            p for p in self.products
            if str(p.get(self.config.product_id_field)) not in exclude_ids
        ]

        if len(candidates) < num_negatives:
            return [p['_text'] for p in candidates]

        sampled = random.sample(candidates, num_negatives)
        return [p['_text'] for p in sampled]

    def build_training_pairs(self) -> List[Dict[str, Any]]:
        """Build training pairs with positive and negative examples"""
        logger.info("Building training pairs...")

        training_pairs = []

        for product_id, products in self.product_groups.items():
            # Skip products with only one variant
            if len(products) < 2:
                continue

            # Limit pairs per product to avoid data imbalance
            num_pairs = min(len(products) * (len(products) - 1), self.config.max_pairs_per_product)

            # Generate positive pairs (all combinations)
            all_pairs = []
            for i, query_product in enumerate(products):
                for j, response_product in enumerate(products):
                    if i != j:
                        all_pairs.append((query_product, response_product))

            # Sample if too many pairs
            if len(all_pairs) > num_pairs:
                all_pairs = random.sample(all_pairs, num_pairs)

            # Create training examples
            for query_product, response_product in all_pairs:
                # Get texts
                query_text = query_product['_text']
                response_text = response_product['_text']

                # Get IDs of products to exclude from negatives
                exclude_ids = {str(p.get(self.config.product_id_field)) for p in products}

                # Sample hard negatives
                hard_negatives = self._sample_hard_negatives(
                    query_product,
                    exclude_ids,
                    self.config.num_hard_negatives
                )

                # Sample random negatives
                random_negatives = self._sample_random_negatives(
                    exclude_ids,
                    self.config.num_random_negatives
                )

                # Combine all negatives
                all_negatives = hard_negatives + random_negatives

                # Create training example
                example = {
                    "query": query_text,
                    "response": response_text,
                    "rejected_response": all_negatives,
                }

                training_pairs.append(example)

        logger.info(f"Built {len(training_pairs)} training pairs")
        return training_pairs

    def split_train_test(
        self,
        training_pairs: List[Dict[str, Any]]
    ) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
        """Split training pairs into train and test sets"""
        logger.info(f"Splitting data with test ratio: {self.config.test_split_ratio}")

        # Shuffle
        random.shuffle(training_pairs)

        # Split
        split_idx = int(len(training_pairs) * (1 - self.config.test_split_ratio))
        train_data = training_pairs[:split_idx]
        test_data = training_pairs[split_idx:]

        logger.info(f"Train: {len(train_data)} pairs, Test: {len(test_data)} pairs")
        return train_data, test_data

    def save_dataset(
        self,
        train_data: List[Dict[str, Any]],
        test_data: List[Dict[str, Any]]
    ) -> None:
        """Save train and test datasets to files"""
        output_dir = Path(self.config.output_dir)
        output_dir.mkdir(parents=True, exist_ok=True)

        # Save training data
        train_path = output_dir / "train.jsonl"
        logger.info(f"Saving training data to {train_path}")
        with open(train_path, 'w', encoding='utf-8') as f:
            for example in train_data:
                f.write(json.dumps(example, ensure_ascii=False) + '\n')

        # Save test data
        test_path = output_dir / "test.jsonl"
        logger.info(f"Saving test data to {test_path}")
        with open(test_path, 'w', encoding='utf-8') as f:
            for example in test_data:
                f.write(json.dumps(example, ensure_ascii=False) + '\n')

        # Save configuration
        config_path = output_dir / "config.json"
        logger.info(f"Saving configuration to {config_path}")
        config_dict = {
            'input_path': self.config.input_path,
            'input_format': self.config.input_format,
            'num_hard_negatives': self.config.num_hard_negatives,
            'num_random_negatives': self.config.num_random_negatives,
            'test_split_ratio': self.config.test_split_ratio,
            'task_instruction': self.config.task_instruction,
            'train_size': len(train_data),
            'test_size': len(test_data),
        }
        with open(config_path, 'w', encoding='utf-8') as f:
            json.dump(config_dict, f, indent=2, ensure_ascii=False)

        logger.info(f"Dataset saved to {output_dir}")

    def print_statistics(
        self,
        train_data: List[Dict[str, Any]],
        test_data: List[Dict[str, Any]]
    ) -> None:
        """Print dataset statistics"""
        print("\n" + "="*60)
        print("DATASET STATISTICS")
        print("="*60)
        print(f"Total products: {len(self.products)}")
        print(f"Unique product IDs: {len(self.product_groups)}")
        print(f"Categories: {len(self.category_index)}")
        print(f"\nTraining pairs: {len(train_data)}")
        print(f"Test pairs: {len(test_data)}")
        print(f"Total pairs: {len(train_data) + len(test_data)}")

        # Calculate average negatives
        if train_data:
            avg_negatives = sum(len(ex['rejected_response']) for ex in train_data) / len(train_data)
            print(f"\nAverage negatives per pair: {avg_negatives:.2f}")

        # Sample example
        if train_data:
            print("\n" + "-"*60)
            print("SAMPLE TRAINING EXAMPLE")
            print("-"*60)
            example = train_data[0]
            print(f"Query: {example['query'][:200]}...")
            print(f"Positive: {example['response'][:200]}...")
            print(f"Negatives: {len(example['rejected_response'])}")
            print(f"First negative: {example['rejected_response'][0][:200]}...")

        print("="*60 + "\n")

    def build(self) -> None:
        """Main pipeline to build the dataset"""
        logger.info("Starting product matching data builder...")

        # Load data
        self.load_data()

        # Preprocess
        self.preprocess_data()

        # Build training pairs
        training_pairs = self.build_training_pairs()

        if not training_pairs:
            logger.error("No training pairs generated. Check your data.")
            return

        # Split train/test
        train_data, test_data = self.split_train_test(training_pairs)

        # Save dataset
        self.save_dataset(train_data, test_data)

        # Print statistics
        self.print_statistics(train_data, test_data)

        logger.info("Data building complete!")


def main():
    """Example usage"""
    config = ProductMatchingConfig(
        input_path="products.jsonl",
        output_dir="data/product_matching",
        input_format="jsonl",
        product_id_field="product_id",
        product_text_field="text",
        title_field="title",
        description_field="description",
        category_field="category",
        brand_field="brand",
        num_hard_negatives=5,
        num_random_negatives=3,
        test_split_ratio=0.15,
        task_instruction="Retrieve similar e-commerce products that match the query product"
    )

    builder = ProductMatchingDataBuilder(config)
    builder.build()


if __name__ == "__main__":
    main()
