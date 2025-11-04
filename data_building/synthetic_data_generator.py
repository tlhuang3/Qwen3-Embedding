"""
Synthetic E-commerce Product Data Generator

This module generates synthetic e-commerce product data for testing the product matching
data builder. It creates realistic product variations, categories, and attributes.
"""

import json
import random
from pathlib import Path
from typing import List, Dict, Any, Optional
from dataclasses import dataclass
import logging

logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
logger = logging.getLogger(__name__)


# Product templates for different categories
PRODUCT_TEMPLATES = {
    "Electronics": {
        "Laptop": {
            "brands": ["Dell", "HP", "Lenovo", "Apple", "Asus", "Acer"],
            "attributes": {
                "processor": ["Intel Core i5", "Intel Core i7", "AMD Ryzen 5", "AMD Ryzen 7", "M1", "M2"],
                "ram": ["8GB", "16GB", "32GB"],
                "storage": ["256GB SSD", "512GB SSD", "1TB SSD", "1TB HDD"],
                "screen": ["13.3 inch", "14 inch", "15.6 inch", "17 inch"],
                "color": ["Silver", "Black", "Gray", "Space Gray"]
            }
        },
        "Smartphone": {
            "brands": ["Apple", "Samsung", "Google", "OnePlus", "Xiaomi"],
            "attributes": {
                "storage": ["64GB", "128GB", "256GB", "512GB"],
                "color": ["Black", "White", "Blue", "Red", "Purple", "Gold"],
                "screen": ["6.1 inch", "6.4 inch", "6.7 inch"],
                "camera": ["12MP", "48MP", "64MP", "108MP"]
            }
        },
        "Headphones": {
            "brands": ["Sony", "Bose", "Sennheiser", "Apple", "JBL"],
            "attributes": {
                "type": ["Over-ear", "In-ear", "On-ear"],
                "feature": ["Noise Cancelling", "Wireless", "Wired", "True Wireless"],
                "color": ["Black", "White", "Silver", "Blue"]
            }
        }
    },
    "Clothing": {
        "T-Shirt": {
            "brands": ["Nike", "Adidas", "Puma", "Under Armour", "H&M", "Zara"],
            "attributes": {
                "size": ["XS", "S", "M", "L", "XL", "XXL"],
                "color": ["Black", "White", "Blue", "Red", "Green", "Gray"],
                "material": ["Cotton", "Polyester", "Cotton Blend"],
                "style": ["Crew Neck", "V-Neck", "Polo"]
            }
        },
        "Jeans": {
            "brands": ["Levi's", "Wrangler", "Lee", "Diesel", "True Religion"],
            "attributes": {
                "size": ["28", "30", "32", "34", "36", "38"],
                "fit": ["Slim", "Regular", "Relaxed", "Skinny"],
                "color": ["Blue", "Black", "Gray", "Light Blue", "Dark Blue"],
                "wash": ["Stone Washed", "Dark Wash", "Light Wash", "Distressed"]
            }
        },
        "Sneakers": {
            "brands": ["Nike", "Adidas", "Puma", "Reebok", "New Balance"],
            "attributes": {
                "size": ["7", "8", "9", "10", "11", "12"],
                "color": ["White", "Black", "Red", "Blue", "Gray"],
                "type": ["Running", "Casual", "Training", "Basketball"]
            }
        }
    },
    "Home & Kitchen": {
        "Blender": {
            "brands": ["Vitamix", "Ninja", "Cuisinart", "KitchenAid", "Oster"],
            "attributes": {
                "power": ["500W", "1000W", "1500W"],
                "capacity": ["32oz", "48oz", "64oz"],
                "color": ["Black", "Silver", "Red", "White"]
            }
        },
        "Coffee Maker": {
            "brands": ["Keurig", "Nespresso", "Breville", "Mr. Coffee", "Cuisinart"],
            "attributes": {
                "type": ["Drip", "Espresso", "Single Serve", "French Press"],
                "capacity": ["10 cup", "12 cup", "14 cup"],
                "color": ["Black", "Silver", "Stainless Steel"]
            }
        }
    },
    "Sports & Outdoors": {
        "Yoga Mat": {
            "brands": ["Manduka", "Gaiam", "Liforme", "Jade", "Lululemon"],
            "attributes": {
                "thickness": ["3mm", "5mm", "6mm", "8mm"],
                "color": ["Purple", "Blue", "Pink", "Black", "Green"],
                "material": ["PVC", "TPE", "Natural Rubber", "Cork"]
            }
        },
        "Tent": {
            "brands": ["Coleman", "REI", "The North Face", "MSR", "Big Agnes"],
            "attributes": {
                "capacity": ["2-person", "4-person", "6-person"],
                "season": ["3-season", "4-season"],
                "color": ["Green", "Blue", "Orange", "Gray"]
            }
        }
    }
}


@dataclass
class SyntheticDataConfig:
    """Configuration for synthetic data generation"""
    num_unique_products: int = 100
    variations_per_product: int = 3  # Average number of variations per product
    output_path: str = "synthetic_products.jsonl"
    output_format: str = "jsonl"  # jsonl or json
    random_seed: int = 42


class SyntheticDataGenerator:
    """Generates synthetic e-commerce product data"""

    def __init__(self, config: SyntheticDataConfig):
        self.config = config
        random.seed(config.random_seed)
        self.product_id_counter = 1
        self.global_sku_counter = 1

    def generate_product_description(
        self,
        category: str,
        product_type: str,
        brand: str,
        attributes: Dict[str, str]
    ) -> str:
        """Generate a product description"""
        parts = []

        # Add brand and product type
        parts.append(f"{brand} {product_type}")

        # Add key attributes
        for attr_name, attr_value in attributes.items():
            parts.append(attr_value)

        # Create natural-sounding description
        description = " ".join(parts)

        # Add category context
        description = f"{description} in {category}"

        return description

    def generate_product_title(
        self,
        product_type: str,
        brand: str,
        attributes: Dict[str, str]
    ) -> str:
        """Generate a product title"""
        # Select most important attributes for title
        key_attrs = list(attributes.values())[:2]  # Take first 2 attributes
        attrs_str = " ".join(key_attrs)

        return f"{brand} {product_type} {attrs_str}"

    def generate_product_variations(
        self,
        category: str,
        product_type: str,
        template: Dict[str, Any]
    ) -> List[Dict[str, Any]]:
        """Generate variations of a product"""
        product_id = f"PROD{self.product_id_counter:05d}"
        self.product_id_counter += 1

        # Choose a brand for this product
        brand = random.choice(template["brands"])

        # Determine number of variations
        num_variations = max(1, int(random.gauss(self.config.variations_per_product, 1)))
        num_variations = min(num_variations, 8)  # Cap at 8 variations

        variations = []

        for _ in range(num_variations):
            # Sample attributes
            attributes = {}
            for attr_name, attr_values in template["attributes"].items():
                attributes[attr_name] = random.choice(attr_values)

            # Generate title and description
            title = self.generate_product_title(product_type, brand, attributes)
            description = self.generate_product_description(category, product_type, brand, attributes)

            # Add some variation in description
            variation_styles = [
                f"{description}. High quality and durable.",
                f"{description}. Perfect for everyday use.",
                f"Premium {description.lower()}. Latest model.",
                f"{description}. Best seller in our store.",
                description,  # Keep some simple
            ]
            description = random.choice(variation_styles)

            # Create product record
            sku = f"SKU{self.global_sku_counter:08d}"
            self.global_sku_counter += 1

            product = {
                "product_id": product_id,
                "sku": sku,
                "title": title,
                "description": description,
                "brand": brand,
                "category": category,
                "product_type": product_type,
                **attributes  # Include all attributes as separate fields
            }

            variations.append(product)

        return variations

    def generate_dataset(self) -> List[Dict[str, Any]]:
        """Generate complete synthetic dataset"""
        logger.info(f"Generating {self.config.num_unique_products} unique products...")

        all_products = []
        products_generated = 0

        # Calculate how many products per category
        total_weight = sum(
            len(products) for products in PRODUCT_TEMPLATES.values()
        )

        while products_generated < self.config.num_unique_products:
            # Select category
            category = random.choice(list(PRODUCT_TEMPLATES.keys()))
            category_data = PRODUCT_TEMPLATES[category]

            # Select product type
            product_type = random.choice(list(category_data.keys()))
            template = category_data[product_type]

            # Generate variations
            variations = self.generate_product_variations(category, product_type, template)
            all_products.extend(variations)

            products_generated += 1

        logger.info(f"Generated {len(all_products)} total product records (including variations)")
        return all_products

    def save_dataset(self, products: List[Dict[str, Any]]) -> None:
        """Save dataset to file"""
        output_path = Path(self.config.output_path)
        output_path.parent.mkdir(parents=True, exist_ok=True)

        logger.info(f"Saving dataset to {output_path}")

        if self.config.output_format == "jsonl":
            with open(output_path, 'w', encoding='utf-8') as f:
                for product in products:
                    f.write(json.dumps(product, ensure_ascii=False) + '\n')

        elif self.config.output_format == "json":
            with open(output_path, 'w', encoding='utf-8') as f:
                json.dump({"products": products}, f, indent=2, ensure_ascii=False)

        logger.info(f"Dataset saved: {len(products)} products")

    def print_statistics(self, products: List[Dict[str, Any]]) -> None:
        """Print dataset statistics"""
        print("\n" + "="*60)
        print("SYNTHETIC DATASET STATISTICS")
        print("="*60)

        # Count unique products
        unique_products = len(set(p["product_id"] for p in products))
        print(f"Total records: {len(products)}")
        print(f"Unique products: {unique_products}")
        print(f"Average variations per product: {len(products) / unique_products:.2f}")

        # Count by category
        category_counts = {}
        for product in products:
            cat = product["category"]
            category_counts[cat] = category_counts.get(cat, 0) + 1

        print(f"\nRecords by category:")
        for cat, count in sorted(category_counts.items()):
            print(f"  {cat}: {count}")

        # Show sample
        print("\n" + "-"*60)
        print("SAMPLE PRODUCTS")
        print("-"*60)
        for i, product in enumerate(products[:3], 1):
            print(f"\nProduct {i}:")
            print(f"  ID: {product['product_id']}")
            print(f"  Title: {product['title']}")
            print(f"  Description: {product['description'][:100]}...")

        print("="*60 + "\n")

    def generate(self) -> None:
        """Main pipeline to generate synthetic data"""
        logger.info("Starting synthetic data generation...")

        # Generate dataset
        products = self.generate_dataset()

        # Save dataset
        self.save_dataset(products)

        # Print statistics
        self.print_statistics(products)

        logger.info("Synthetic data generation complete!")


def main():
    """Example usage"""
    config = SyntheticDataConfig(
        num_unique_products=100,
        variations_per_product=3,
        output_path="data/synthetic_products.jsonl",
        output_format="jsonl",
        random_seed=42
    )

    generator = SyntheticDataGenerator(config)
    generator.generate()


if __name__ == "__main__":
    main()
