# PCBGuard
### PCB Defect Detection and Classification

PCBGuard is a Computer Vision and Machine Learning project designed to detect and classify defects in Printed Circuit Boards (PCBs).

The project uses the DeepPCB dataset and focuses on traditional image processing, computer vision, and classical machine learning techniques.

## Project Objectives

- Load and validate PCB image datasets.
- Preprocess and compare Template and Test images.
- Localize PCB defect regions.
- Extract shape and texture features.
- Classify PCB defects using traditional Machine Learning.
- Provide a user interface for the complete system.

## Dataset

The project uses the DeepPCB dataset.

Dataset statistics:

| Property | Value |
|---|---:|
| Total Records | 1500 |
| Trainval Records | 1000 |
| Test Records | 500 |
| Image Resolution | 640 × 640 |
| Defect Classes | 6 |
| Total Annotations | 10013 |

### Defect Classes

1. Open Circuit
2. Short Circuit
3. Mouse Bite
4. Spur
5. Spurious Copper
6. Pin Hole

The original dataset is not included in this repository.

## Project Structure

```text
app.py                  Streamlit interface
src/preprocessing/      dataset loader, grayscale and difference
src/registration/       ECC alignment and experiments
src/segmentation/       mask cleaning, localization, evaluation
src/features/           shape and texture features
src/classification/     Random Forest training
src/pipeline/           end-to-end inspection and evaluation
docs/  results/  models/
```

## Run

Put the `PCBData` folder of [DeepPCB](https://github.com/tangsanli5201/DeepPCB) in `Dataset/raw/`, then:

```bash
pip install -r requirements.txt
python -m src.features.feature_extraction --data Dataset/raw/PCBData --out results
python -m src.classification.train_models      # SVM, RF, XGBoost + ablation (slow)
python -m src.pipeline.compare_enhancement     # none / Gaussian / CLAHE
python -m src.pipeline.evaluate --model models/pcb_svm_model.joblib
streamlit run app.py
```

Run all commands from the project root.

## Current Implementation

### Dataset & Preprocessing

- Dataset loading and validation.
- Template and Test image loading.
- Grayscale conversion.
- Absolute Difference calculation.
- Difference evaluation using annotated bounding boxes.

### Image Registration

- ECC registration experiments.
- Registration evaluation on 100 images.
- Visual validation of selected samples.
- ECC alignment of the template is applied in the integrated pipeline (it improved end-to-end localization).

## Technologies

- Python
- OpenCV
- NumPy
- Pandas
- Scikit-image
- Scikit-learn
- Matplotlib
- Streamlit

## Installation

Clone the repository:

```bash
git clone https://github.com/mohamedhelal215/PCBGuard.git
cd PCBGuard
```

Create a virtual environment:

```bash
python -m venv .venv
```

Activate it on Windows:

```powershell
.venv\Scripts\Activate.ps1
```

Install dependencies:

```bash
pip install -r requirements.txt
```

## Documentation

Detailed documentation is available in the `docs/` directory.

- `preprocessing_documentation.md`
- `registration_documentation.md`

## Project Status

Preprocessing, registration, segmentation, features, Random Forest and the interface are integrated. SVM, XGBoost, the ablation, edge features and enhancement options are implemented; run the commands above to produce their results.

## Team

PCBGuard is a collaborative academic project developed by a team of five members.