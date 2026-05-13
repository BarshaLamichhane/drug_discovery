# Molecular Toxicity Prediction with GNN + LLM Reporting

This project implements a complete molecular toxicity prediction pipeline using:

- Graph Neural Networks (GNN)
- PyTorch Geometric
- RDKit
- Gemini LLM (Google Generative AI)
- Automated HTML scientific report generation

The system predicts toxicity probabilities for molecules across 12 biological pathways from the Tox21 dataset and automatically generates scientific interpretation reports using an LLM.

---

# Features

## Molecular Toxicity Prediction
- Multi-task toxicity prediction using Graph Neural Networks
- Supports 12 toxicity-related biological pathways from Tox21
- Molecules represented as molecular graphs

## Molecule Visualization
- Converts SMILES strings into molecular structures using RDKit
- Generates SVG molecular diagrams

## Scientific Evaluation
- Computes:
  - True Positives (TP)
  - True Negatives (TN)
  - False Positives (FP)
  - False Negatives (FN)
  - Precision
  - Recall

## Visualization
- Task-level prediction tables
- Probability distribution bar charts
- Molecule-level toxicity analysis

## LLM-Powered Scientific Reporting
- Uses Gemini 2.5 Flash to generate scientific interpretations
- Batch processing for multiple molecules
- Structured JSON response generation
- YAML-based prompt management

## Automated HTML Report
The final report includes:
- Molecule SVG structures
- Toxicity probability charts
- Task-level predictions
- Evaluation metrics
- AI-generated scientific interpretation

---

# Project Architecture

```text
SMILES Molecule
       ↓
RDKit Graph Construction
       ↓
Graph Neural Network (PyTorch Geometric)
       ↓
Multi-task Toxicity Prediction
       ↓
Evaluation Metrics Calculation
       ↓
Bar Chart + Molecule Visualization
       ↓
Gemini LLM Interpretation
       ↓
Automated HTML Scientific Report
```

---

# Dataset

Dataset used:
- Tox21

The dataset contains:
- Molecular SMILES strings
- 12 toxicity pathway labels

Tasks include:
- NR-AR
- NR-ER
- SR-HSE
- SR-p53
- and other biological toxicity pathways

---

# Installation

## Create Conda Environment

```bash
conda create --prefix ./molenv python=3.10 -y 
##conda create --prefix ./molenv
```
because conda install -c conda-forge pyg -y will support pthon 3.10 to 3.11 only.
```bash
conda activate ./molenv
```
if you do 
```bash
conda create --prefix ./molenv python=3.10 -y 
```
It will do with python version 3.10

if you do 
```bash
conda create -n molenv
```
it will create virtual environment globally inside default conda envs folder. something like this. ~/miniconda3/envs/ so be careful. if you install globally and you want it to work inside ypour working directory then dalete it first by 

```bash
conda deactivate
conda remove -n molvenv --all 
```
and follow from step 1 again

## Install PyTorch

Mac (Apple Silicon):

```bash
conda install pytorch torchvision torchaudio -c pytorch -y
```

## Install Dependencies

```bash
pip install -r requirements.txt
```

---

# Google Gemini API Setup

Create a `.env` file:

```env
GEMINI_API_KEY=YOUR_API_KEY
```

### If this does not work then for macos:

1. Open your terminal and type nano ~/.zshrc (or nano ~/.bashrc if you use an older shell).
In my case I typed 'open ~/.zshrc`

2. Add this line at the very bottom: export GEMINI_API_KEY="your_actual_key_here"

3. Save and exit (Ctrl+O, Enter, then Ctrl+X).

4. Apply the change immediately by typing: source ~/.zshrc.

---

# Running the Project

## Train Model

```bash
python molecular_pred_backend_llm.py --train train
```

## Test Model

```bash
python molecular_pred_backend_llm.py --test test
```

---

# Output

The pipeline generates:

- Trained model checkpoints
- Prediction metrics
- Molecule SVG images
- Probability bar charts
- HTML scientific report

Example output:

```text
internship_report_with_llm.html
```

---

# Technologies Used

- Python
- PyTorch
- PyTorch Geometric
- RDKit
- Matplotlib
- Scikit-learn
- Gemini 2.5 Flash
- YAML Prompt Engineering

---

# Example Pipeline

1. Load molecular dataset
2. Convert molecules into graphs
3. Train Graph Neural Network
4. Predict toxicity probabilities
5. Compute evaluation metrics
6. Generate molecule visualizations
7. Send structured metrics to Gemini
8. Generate scientific interpretation
9. Export complete HTML report

---

# Example Scientific Interpretation

> For this molecule, the model correctly identified all non-toxic pathways with no false positives or false negatives. Predicted toxicity probabilities remained below the classification threshold across all evaluated biological pathways, suggesting low toxicological activity.

---

# Future Improvements

- Attention-based Graph Neural Networks
- Explainable AI for molecular reasoning
- Interactive web dashboard
- Real-time toxicity analysis
- Multi-agent scientific reporting system

---

## References
1. https://www.kaggle.com/code/arcmonoid/drug-discovery
2.  https://pubs.acs.org/doi/10.1021/acsomega.5c07178
3. https://pytorch-geometric.readthedocs.io/en/latest/
######here is figure of molecules also.
4. https://www.kaggle.com/code/gyanendrachaubey/molecular-toxicity-prediction-using-ml#Exploratory-Data-Analysis
5. https://www.kaggle.com/code/gyanendrachaubey/molecular-toxicity-prediction-using-ml#Feature-Extraction
6. https://www.kaggle.com/datasets/epicskills/tox21-dataset/code
7. https://www.kaggle.com/datasets/epicskills/tox21-dataset
8. https://www.kaggle.com/code/gyanendrachaubey/molecular-toxicity-prediction-using-ml
9. https://arxiv.org/abs/1703.00564
10. https://github.com/deepchem/deepchem
11. https://github.com/masashitsubaki/molecularGNN_smiles/blob/master/main/preprocess.py
12. https://github.com/masashitsubaki/molecularGNN_smiles/tree/master/main
13. https://pubs.acs.org/doi/10.1021/acsomega.5c07178
######here is figure of molecules also.
14. https://www.kaggle.com/code/widhiwinata/mpnn-a-type-of-graph-neural-network-gnn
######here is figure of molecules also. It shows how to extract features and which features are used
15. https://www.kaggle.com/code/gyanendrachaubey/molecular-toxicity-prediction-using-ml#Model-Training-and-Evaluation
16. https://www.kaggle.com/code/dingfengwu/qsar-tox21

Let’s interpret these numbers carefully in the context of multi-task toxicity prediction:

You have 12 tasks (NR-AR, NR-AR-LBD, …, SR-p53), and for one molecule you got:

TP = 0 → The model did not correctly predict any toxic signals that were actually present.

TN = 11 → The model correctly predicted 11 tasks as inactive (non-toxic), where the ground truth was also inactive.

FP = 0 → The model did not falsely predict toxicity for any inactive tasks.

FN = 0 → There are no missed toxic signals, meaning there were no tasks where the ground truth was toxic but the model predicted inactive.

✅ What this tells us:

Out of 12 tasks, the molecule has only one task with a missing value or actual toxicity (since TN = 11 and TP = 0).

The model is very conservative for this molecule:

It correctly identified all non-toxic tasks.

It did not incorrectly flag any toxicity.

If there are no actual toxic signals in the ground truth, this is essentially perfect prediction for the molecule.

✅ How to explain in a report:

For this molecule, the model correctly identified all non-toxic pathways (TN=11), and did not generate any false positives (FP=0) or false negatives (FN=0). No true toxic signals were present in the ground truth (TP=0), indicating that the molecule is predicted to be non-toxic across all evaluable pathways.

# Author

Barsha Lamichhane

AI Engineer | Graph ML | LLM Systems | Molecular Toxicity Prediction