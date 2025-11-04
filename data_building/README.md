# Product Matching Data Builder for Qwen3-Embedding

This module provides tools to build in-distribution training and test data for fine-tuning Qwen3-Embedding models on e-commerce product matching tasks.

## Features

- **Synthetic Data Generation**: Generate realistic e-commerce product data for testing
- **Flexible Input Formats**: Support for JSONL, JSON, and CSV input files
- **Smart Negative Sampling**: Both hard negatives (same category) and random negatives
- **Train/Test Splitting**: Automatic stratified data splitting
- **Data Quality Validation**: Built-in filtering and validation
- **Statistics Reporting**: Comprehensive dataset statistics

## Quick Start

### 1. Generate Synthetic Data and Build Datasets

The fastest way to get started is to generate synthetic product data:

```bash
python build_product_matching_data.py --mode synthetic --num-products 200
```

This will:
1. Generate 200 unique products with variations (resulting in ~600 total records)
2. Build training and test datasets with positive and negative pairs
3. Save the data to `data/product_matching/`

### 2. Use Your Own Product Data

If you have existing product data:

```bash
python build_product_matching_data.py \
    --mode existing \
    --input your_products.jsonl \
    --format jsonl \
    --output-dir data/product_matching
```

## Data Formats

### Input Data Format

Your product data should include the following fields (field names are configurable):

**JSONL format (recommended):**
```jsonl
{"product_id": "P001", "title": "Nike Air Max", "description": "Running shoes", "category": "Footwear", "brand": "Nike"}
{"product_id": "P001", "title": "Nike Air Max Shoes", "description": "Comfortable running shoes", "category": "Footwear", "brand": "Nike"}
{"product_id": "P002", "title": "Adidas Ultraboost", "description": "Performance running shoes", "category": "Footwear", "brand": "Adidas"}
```

**JSON format:**
```json
{
  "products": [
    {"product_id": "P001", "title": "Nike Air Max", "description": "Running shoes", ...},
    {"product_id": "P001", "title": "Nike Air Max Shoes", "description": "...", ...},
    {"product_id": "P002", "title": "Adidas Ultraboost", ...}
  ]
}
```

**CSV format:**
```csv
product_id,title,description,category,brand
P001,Nike Air Max,Running shoes,Footwear,Nike
P001,Nike Air Max Shoes,Comfortable running shoes,Footwear,Nike
P002,Adidas Ultraboost,Performance running shoes,Footwear,Adidas
```

### Output Data Format

The builder generates training data in the format required by Qwen3-Embedding's infonce loss:

```jsonl
{
  "query": "Nike Air Max | Brand: Nike | Running shoes | Category: Footwear",
  "response": "Nike Air Max Shoes | Brand: Nike | Comfortable running shoes | Category: Footwear",
  "rejected_response": [
    "Adidas Ultraboost | Brand: Adidas | Performance running shoes | Category: Footwear",
    "Puma RS-X | Brand: Puma | Casual sneakers | Category: Footwear",
    "New Balance 990 | Brand: New Balance | Classic running shoes | Category: Footwear"
  ]
}
```

- **query**: Source product description
- **response**: Matching product (same product_id)
- **rejected_response**: List of non-matching products (hard negatives + random negatives)

## Usage Examples

### Basic Usage

```bash
# Generate 100 synthetic products
python build_product_matching_data.py --mode synthetic --num-products 100

# Use existing data with custom field names
python build_product_matching_data.py \
    --mode existing \
    --input products.csv \
    --format csv \
    --product-id-field id \
    --title-field name \
    --description-field desc
```

### Advanced Configuration

```bash
# Generate large dataset with more negatives
python build_product_matching_data.py \
    --mode synthetic \
    --num-products 500 \
    --variations-per-product 4 \
    --num-hard-negatives 10 \
    --num-random-negatives 5 \
    --test-split 0.2 \
    --output-dir data/large_product_matching

# Custom task instruction
python build_product_matching_data.py \
    --mode existing \
    --input products.jsonl \
    --task-instruction "Find products that are the same as the query product" \
    --max-pairs-per-product 20
```

## Command-Line Options

### Mode Options
- `--mode`: Mode selection (`synthetic` or `existing`)

### Synthetic Data Options
- `--num-products`: Number of unique products to generate (default: 100)
- `--variations-per-product`: Average variations per product (default: 3)
- `--intermediate-path`: Path to save synthetic data (default: data/synthetic_products.jsonl)

### Input Options
- `--input`: Input file path (required for existing mode)
- `--format`: Input format (`jsonl`, `json`, or `csv`, default: jsonl)

### Field Mapping Options
- `--product-id-field`: Product ID field name (default: product_id)
- `--product-text-field`: Main text field (default: constructed from other fields)
- `--title-field`: Title field name (default: title)
- `--description-field`: Description field name (default: description)
- `--category-field`: Category field name (default: category)
- `--brand-field`: Brand field name (default: brand)

### Data Building Options
- `--output-dir`: Output directory (default: data/product_matching)
- `--num-hard-negatives`: Hard negatives per pair (default: 5)
- `--num-random-negatives`: Random negatives per pair (default: 3)
- `--same-category-negatives`: Sample hard negatives from same category (default: True)
- `--test-split`: Test set ratio (default: 0.15)
- `--max-pairs-per-product`: Max training pairs per product (default: 10)
- `--min-text-length`: Minimum text length (default: 10)
- `--task-instruction`: Task instruction for the model
- `--seed`: Random seed (default: 42)

## Module Structure

```
data_building/
├── README.md                          # This file
├── requirements.txt                   # Dependencies
├── config_example.json                # Example configuration
├── product_matching_builder.py       # Main data builder
├── synthetic_data_generator.py       # Synthetic data generator
└── build_product_matching_data.py    # End-to-end pipeline script
```

## Python API Usage

### Using Synthetic Data Generator

```python
from synthetic_data_generator import SyntheticDataGenerator, SyntheticDataConfig

config = SyntheticDataConfig(
    num_unique_products=100,
    variations_per_product=3,
    output_path="data/products.jsonl",
    random_seed=42
)

generator = SyntheticDataGenerator(config)
generator.generate()
```

### Using Product Matching Builder

```python
from product_matching_builder import ProductMatchingDataBuilder, ProductMatchingConfig

config = ProductMatchingConfig(
    input_path="data/products.jsonl",
    output_dir="data/product_matching",
    input_format="jsonl",
    product_id_field="product_id",
    num_hard_negatives=5,
    num_random_negatives=3,
    test_split_ratio=0.15,
    task_instruction="Retrieve similar e-commerce products that match the query product"
)

builder = ProductMatchingDataBuilder(config)
builder.build()
```

## Training with Generated Data

Once you have generated the training data, use the SWIFT framework to fine-tune Qwen3-Embedding:

```bash
swift sft \
    --model Qwen/Qwen3-Embedding-0.6B \
    --task_type embedding \
    --model_type qwen3_emb \
    --train_type full \
    --train_dataset_sample -1 \
    --eval_steps 50 \
    --save_steps 50 \
    --dataset data/product_matching/train.jsonl \
    --loss_type infonce \
    --learning_rate 6e-6 \
    --per_device_train_batch_size 4 \
    --gradient_accumulation_steps 4 \
    --num_train_epochs 3 \
    --deepspeed zero3
```

### Important Training Parameters

**InfoNCE Loss Environment Variables:**
```bash
export INFONCE_TEMPERATURE=0.01        # Temperature for contrastive loss
export INFONCE_USE_BATCH=true          # Use cross-batch negatives
export INFONCE_HARD_NEGATIVES=false    # Pad/truncate negatives
export INFONCE_MASK_FAKE_NEGATIVE=false # Mask high-similarity negatives
```

**Model Selection:**
- `Qwen/Qwen3-Embedding-0.6B`: Fast training, good for testing
- `Qwen/Qwen3-Embedding-4B`: Balanced performance
- `Qwen/Qwen3-Embedding-8B`: Best performance (requires more resources)

## Data Quality Best Practices

1. **Product ID Consistency**: Ensure products with the same ID are truly the same product
2. **Sufficient Variations**: At least 2-3 variations per product for meaningful training
3. **Category Accuracy**: Accurate categories improve hard negative mining
4. **Text Quality**: Clean, descriptive product texts work best
5. **Balanced Categories**: Aim for balanced representation across categories

## Output Files

After running the pipeline, you'll find these files in the output directory:

- `train.jsonl`: Training dataset with positive and negative pairs
- `test.jsonl`: Test dataset for evaluation
- `config.json`: Configuration used to generate the data

## Performance Tips

1. **Hard Negatives**: Use `--same-category-negatives` for better hard negative sampling
2. **Negative Count**: More negatives (10-15) generally improve performance
3. **Data Size**: Start with 500-1000 unique products for meaningful results
4. **Test Split**: Use 15-20% for test set to ensure good evaluation

## Troubleshooting

### No Training Pairs Generated

**Problem**: "No training pairs generated. Check your data."

**Solutions**:
- Ensure products have the same `product_id` for matching
- Check that products have sufficient text (>10 characters)
- Verify at least 2 records share the same product_id

### Too Few Hard Negatives

**Problem**: Not enough products in the same category for hard negatives

**Solutions**:
- Increase `--num-random-negatives` to compensate
- Ensure category field is populated
- Use `--same-category-negatives false` to disable category-based sampling

### Memory Issues

**Problem**: Out of memory when processing large datasets

**Solutions**:
- Process data in smaller batches
- Reduce `--max-pairs-per-product`
- Use a machine with more RAM

## Contributing

To add new product templates to the synthetic data generator:

1. Edit `synthetic_data_generator.py`
2. Add new categories and product types to `PRODUCT_TEMPLATES`
3. Define brands and attributes for each product type

## License

This code is part of the Qwen3-Embedding project. Please refer to the main repository for license information.

## Citation

If you use this data builder in your research, please cite:

```bibtex
@misc{qwen3embedding2024,
  title={Qwen3-Embedding: Technical Report},
  author={Qwen Team},
  year={2024}
}
```

## Support

For issues and questions:
- GitHub Issues: [Qwen3-Embedding Repository](https://github.com/QwenLM/Qwen3-Embedding)
- Documentation: See main README.md in the repository root
