# Downloaded Datasets

This directory contains datasets for the research project. Data files are **not** committed to git due to size. Use the instructions below to reproduce downloads.

## Dataset: openai/gsm8k (main)

- **Source**: https://huggingface.co/datasets/openai/gsm8k
- **Size**: 8792 records, ~2.8M on disk
- **Format**: HuggingFace Dataset (Arrow on disk)
- **Task**: Evaluation benchmark for reasoning / AI-scientist workflows
- **Splits**: train (7473), test (1319)
- **License**: Refer to dataset card on HuggingFace

### Download Instructions

**Using HuggingFace (recommended):**
```python
from datasets import load_dataset
dataset = load_dataset("openai/gsm8k", "main")
dataset.save_to_disk("datasets/gsm8k_main")
```

### Loading the Dataset
```python
from datasets import load_from_disk
dataset = load_from_disk("datasets/gsm8k_main")
```

### Sample Data
- Saved at: `datasets/gsm8k_main/samples/samples.json` (first 10 examples)

### Notes
- Data schema verified by loading and saving to local Arrow format.
- Suitable for fast smoke tests and benchmark-style evaluation loops.

## Dataset: allenai/ai2_arc (ARC-Challenge)

- **Source**: https://huggingface.co/datasets/allenai/ai2_arc
- **Size**: 2590 records, ~600K on disk
- **Format**: HuggingFace Dataset (Arrow on disk)
- **Task**: Evaluation benchmark for reasoning / AI-scientist workflows
- **Splits**: train (1119), test (1172), validation (299)
- **License**: Refer to dataset card on HuggingFace

### Download Instructions

**Using HuggingFace (recommended):**
```python
from datasets import load_dataset
dataset = load_dataset("allenai/ai2_arc", "ARC-Challenge")
dataset.save_to_disk("datasets/ai2_arc_challenge")
```

### Loading the Dataset
```python
from datasets import load_from_disk
dataset = load_from_disk("datasets/ai2_arc_challenge")
```

### Sample Data
- Saved at: `datasets/ai2_arc_challenge/samples/samples.json` (first 10 examples)

### Notes
- Data schema verified by loading and saving to local Arrow format.
- Suitable for fast smoke tests and benchmark-style evaluation loops.

## Dataset: EperLuo/BaisBench (BAIS-DPTA)

- **Source**: https://huggingface.co/datasets/EperLuo/BaisBench
- **Size**: 15 records, ~28K on disk
- **Format**: HuggingFace Dataset (Arrow on disk)
- **Task**: Evaluation benchmark for reasoning / AI-scientist workflows
- **Splits**: train (15)
- **License**: Refer to dataset card on HuggingFace

### Download Instructions

**Using HuggingFace (recommended):**
```python
from datasets import load_dataset
dataset = load_dataset("EperLuo/BaisBench", "BAIS-DPTA")
dataset.save_to_disk("datasets/baisbench_dpta")
```

### Loading the Dataset
```python
from datasets import load_from_disk
dataset = load_from_disk("datasets/baisbench_dpta")
```

### Sample Data
- Saved at: `datasets/baisbench_dpta/samples/samples.json` (first 10 examples)

### Notes
- Data schema verified by loading and saving to local Arrow format.
- Suitable for fast smoke tests and benchmark-style evaluation loops.

## Dataset: EperLuo/BaisBench (BAIS-SD)

- **Source**: https://huggingface.co/datasets/EperLuo/BaisBench
- **Size**: 41 records, ~80K on disk
- **Format**: HuggingFace Dataset (Arrow on disk)
- **Task**: Evaluation benchmark for reasoning / AI-scientist workflows
- **Splits**: train (41)
- **License**: Refer to dataset card on HuggingFace

### Download Instructions

**Using HuggingFace (recommended):**
```python
from datasets import load_dataset
dataset = load_dataset("EperLuo/BaisBench", "BAIS-SD")
dataset.save_to_disk("datasets/baisbench_sd")
```

### Loading the Dataset
```python
from datasets import load_from_disk
dataset = load_from_disk("datasets/baisbench_sd")
```

### Sample Data
- Saved at: `datasets/baisbench_sd/samples/samples.json` (first 10 examples)

### Notes
- Data schema verified by loading and saving to local Arrow format.
- Suitable for fast smoke tests and benchmark-style evaluation loops.
