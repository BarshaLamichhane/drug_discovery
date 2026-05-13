"""
pip install torch torchvision torchaudio
pip install torch-geometric
pip install rdkit-pypi
pip install pandas numpy matplotlib scikit-learn

pip install rdkit-pypi → doesn’t work on macOS with Python ≥3.12

Use Conda with  Python 3.10–3.11

Install RDKit via conda install -c conda-forge rdkit by going to terminal of mac system.

Then PyG + Tox21 works perfectly

"""

print("Heloo from molecular_pred_backend.py")

import os
import pandas as pd
from torch_geometric.data import Data
import torch
import sys
import numpy as np

import csv
import torch.nn.functional as F
from torch_geometric.datasets import MoleculeNet
from torch_geometric.loader import DataLoader
from torch_geometric.nn import GCNConv, global_mean_pool
from sklearn.metrics import roc_auc_score
import matplotlib.pyplot as plt

from torch_geometric.datasets import MoleculeNet

from rdkit import Chem
from rdkit.Chem.Draw import rdMolDraw2D
from rdkit.Chem import Draw, Descriptors


MODEL_DIRECTORY = "molecular_trained_model"
MODEL_PATH = os.path.join(MODEL_DIRECTORY, "model.pth")

def download():
    dataset = None
    if( not os.path.exists("data/MoleculeNet")): 
        dataset = MoleculeNet(root="data/MoleculeNet", name="Tox21")
        print("✅ Dataset downloaded and extracted to:", "data/MoleculeNet")
    else:
        dataset = MoleculeNet(root="data/MoleculeNet", name="Tox21")
        print("✅ Dataset loaded from:", "data/MoleculeNet")
    return dataset

class MolecularGNN(torch.nn.Module):
    def __init__(self, num_node_features, hidden_dim=64, num_classes=12):
        super().__init__()
        self.conv1 = GCNConv(num_node_features, hidden_dim)
        self.conv2 = GCNConv(hidden_dim, hidden_dim)
        self.lin = torch.nn.Linear(hidden_dim, num_classes)
        
    def forward(self, x, edge_index, batch):
        x = self.conv1(x, edge_index) ## x is atom features, edge_index is connectivity of atoms in molecule, batch is which molecule each atom belongs to
        x = F.relu(x)
        x = self.conv2(x, edge_index)
        x = F.relu(x) 
        x = global_mean_pool(x, batch) # it's molecule-level
        x = self.lin(x) # final prediction for molecule
        return x

class CSVLogger:
    def __init__(self, filepath):
        self.filepath = filepath
        os.makedirs(os.path.dirname(filepath), exist_ok=True)

        # Create file with header if it doesn't exist
        if not os.path.exists(filepath):
            with open(filepath, mode="w", newline="") as f:
                writer = csv.writer(f)
                writer.writerow(["epoch", "train_loss", "val_auc"])

    def log(self, epoch, train_loss, val_auc):
        with open(self.filepath, mode="a", newline="") as f:
            writer = csv.writer(f)
            writer.writerow([epoch, train_loss, val_auc])

def train(model, train_loader, val_loader, optimizer, device, epochs, start_epoch, logger=None):
    train_losses = []
    val_aucs  = []

    for epoch in range(start_epoch, epochs+1):
        total_loss_per_epoch = 0
        model.train()
        for data in train_loader:
            data = data.to(device)
            optimizer.zero_grad()
            out = model(data.x.float(), data.edge_index, data.batch)
            mask = data.y == data.y  # Mask to ignore NaN labels
            out = out[mask]
            data.y = data.y[mask]
            loss = F.binary_cross_entropy_with_logits(out, data.y)
            loss.backward()
            optimizer.step()
            total_loss_per_epoch += loss.item() * data.num_graphs
        val_auc = evaluate(model, val_loader, device)
        val_aucs.append(val_auc)
        train_losses.append(total_loss_per_epoch / len(train_loader.dataset))
        logger.log(epoch, total_loss_per_epoch / len(train_loader.dataset), val_auc)
        print(f'Epoch {epoch}, Training Loss: {total_loss_per_epoch / len(train_loader.dataset):.4f}, Validation ROC-AUC: {val_auc:.4f}')
    
    print("Training complete.")
    os.makedirs(MODEL_DIRECTORY, exist_ok=True)
    save_trained_model(model, optimizer, epochs, MODEL_PATH)
    print(f"✅ Trained model saved to {MODEL_PATH}")
    return train_losses, val_aucs

def draw_single_molecule_graph(dataset):
    from rdkit import Chem
    from rdkit.Chem import Draw
    import matplotlib.pyplot as plt

    # Get SMILES from dataset
    data = dataset[0]
    smiles = data.smiles

    print("SMILES:", smiles)

    # Convert SMILES to molecule
    mol = Chem.MolFromSmiles(smiles)

    # Draw molecule
    img = Draw.MolToImage(mol, size=(300, 300))

    plt.imshow(img)
    plt.axis("off")
    plt.title("Molecule Structure")
    plt.show()


def draw_multiple_molecule_graph(results, num_mols=8, task_id=0):
    """
    results: list of dicts from evaluate()
    task_id: which toxicity task to display
    """

    mols = []
    legends = []

    for sample in results[:num_mols]:
        smiles = sample["smiles"]
        y_true = sample["y_true"].numpy()
        y_pred = sample["y_pred"].numpy()

        mol = Chem.MolFromSmiles(smiles)
        mols.append(mol)

        # Extract one task
        true_label = y_true[task_id]
        pred_prob = y_pred[task_id]

        legend = f"T:{int(true_label)}  P:{pred_prob:.2f}"
        legends.append(legend)

    img = Draw.MolsToGridImage(
        mols,
        molsPerRow=3,
        subImgSize=(250, 250),
        legends=legends
    )

    plt.figure(figsize=(8, 8))
    plt.imshow(img)
    plt.axis("off")
    plt.show()


def molecular_bond_information(smiles):
    mol = Chem.MolFromSmiles(smiles)
    bond_features = []
    bond_begin_end_indexes = []
    for bond in mol.GetBonds():
        #print(bond.GetBeginAtomIdx(), bond.GetEndAtomIdx())
        bond_feature = {
            "bond_type": int(bond.GetBondType()), # 1=SINGLE, 2=DOUBLE, 3=TRIPLE, 4=AROMATIC
            "is_conjugated": int(bond.GetIsConjugated()),
            "is_in_ring": int(bond.IsInRing())
        }
        bond_begin_end_index = {"begin_atom_idx": bond.GetBeginAtomIdx(), "end_atom_idx": bond.GetEndAtomIdx()}
        bond_features.append(bond_feature)
        bond_begin_end_indexes.append(bond_begin_end_index)

    return bond_features, bond_begin_end_indexes

def evaluate(model, loader, device):
    model.eval()
    y_true, y_pred= [], []
    #print("loader smiles:",loader.dataset[0].smiles, [data.smiles for data in loader.dataset])
    with torch.no_grad():
        for data_batch in loader:
            data_batch = data_batch.to(device)
            out = model(data_batch.x.float(), data_batch.edge_index, data_batch.batch)
            y_true.append(data_batch.y.cpu())
            y_pred.append(torch.sigmoid(out).cpu())
    y_true = torch.cat(y_true, dim=0).numpy()
    y_pred = torch.cat(y_pred, dim=0).numpy()
    print("y_true:", y_true)
    print("y_pred:", y_pred)
    draw_multiple_molecule_graph_for_all_task(loader.dataset, y_true, y_pred, num_mols=8)
    roc_auc_score = compute_roc_auc(y_true, y_pred)
    return roc_auc_score

def compute_roc_auc(y_true, y_pred):
    roc_list = []
    for i in range(y_true.shape[1]):
        mask = y_true[:, i] == y_true[:, i]
        if mask.sum() > 0:
            roc = roc_auc_score(y_true[mask, i], y_pred[mask, i])
            roc_list.append(roc)
    return sum(roc_list) / len(roc_list)

def save_trained_model(model, optimizer,epoch, path):
    torch.save({
    "epoch": epoch,
    "model_state_dict": model.state_dict(),
    "optimizer_state_dict": optimizer.state_dict()
}, path)
    torch.save(model.state_dict(), path)
    print(f"Model saved to {path}")

def load_saved_metrics(path):
    if not os.path.exists(path):
        print(f"No saved metrics found at {path}")
        return None
    df = pd.read_csv(path)
    return df["epoch"].tolist(), df["train_loss"].tolist(), df["val_auc"].tolist()

def plot_metrics(train_losses, val_aucs):
    epochs = range(1, len(train_losses) + 1)
    
    plt.figure(figsize=(12, 5))
    
    plt.subplot(1, 2, 1)
    plt.plot(epochs, train_losses, label='Training Loss')
    plt.xlabel('Epochs')
    plt.ylabel('Loss')
    plt.title('Training Loss over Epochs')
    plt.legend()
    
    plt.subplot(1, 2, 2)
    plt.plot(epochs, val_aucs, label='Validation ROC-AUC', color='orange')
    plt.xlabel('Epochs')
    plt.ylabel('ROC-AUC')
    plt.title('Validation ROC-AUC over Epochs')
    plt.legend()
    
    plt.tight_layout()
    plt.show()

def arg_param():
    import argparse 

    parser = argparse.ArgumentParser(description="Script description here") 
    parser.add_argument("--train", help="Trains the model", type=str) 
    parser.add_argument("--test", help="Tests the model", type=str)
    parser.add_argument("--predict", help="Makes predictions", type=str)
    parser.add_argument("--resume", help="Resumes training the model", type=str)
    #parser.add_argument("--serve", help="Serves the model", type=str)
    args = parser.parse_args() 
    return args

import torch

def decode_features(x_tensor):
    """
    Convert the model input tensor back to readable atom features.
    Assumes 9 features per atom in order:
    ['atomic_number', 'chirality', 'degree', 'formal_charge', 
     'num_hydrogens', 'num_radical_electrons', 'hybridization', 
     'aromaticity', 'is_in_ring']
    """
    feature_names = ['atomic_number', 'chirality', 'degree', 'formal_charge',
                     'num_hydrogens', 'num_radical_electrons', 'hybridization',
                     'aromaticity', 'is_in_ring']
    
    x_tensor = x_tensor.cpu()  # just in case it's on GPU
    x_list = x_tensor.tolist()
    
    readable = []
    for i, atom_features in enumerate(x_list):
        atom_dict = {name: atom_features[idx] for idx, name in enumerate(feature_names)}
        readable.append(atom_dict)
    return readable

# Example usage:

def draw_multiple_molecule_graph_for_all_task(results, y_true, y_pred, num_mols=8, task_id=0):
    """
     results: list of dicts from evaluate()
     task_id: which toxicity task to display
    """
    task_names = [
    "NR-AR",
    "NR-AR-LBD",
    "NR-AhR",
    "NR-Aromatase",
    "NR-ER",
    "NR-ER-LBD",
    "NR-PPAR-gamma",
    "SR-ARE",
    "SR-ATAD5",
    "SR-HSE",
    "SR-MMP",
    "SR-p53"
    ]

    html_content = """
    <html>
    <head>
    <title>Report - Toxicity Prediction</title>
    <style>
    body { font-family: Arial; margin: 40px; }
    h2 { border-bottom: 2px solid #444; padding-bottom: 5px; }
    table { border-collapse: collapse; width: 75%; margin-top: 15px; }
    th, td { border: 1px solid #aaa; padding: 6px; text-align: center; }
    th { background-color: #f2f2f2; }
    .correct { background-color: #d4edda; }
    .wrong { background-color: #f8d7da; }
    .missing { background-color: #e2e3e5; }
    </style>
    </head>
    <body>
    <h1>Multii-Task Toxicity Prediction Analysis</h1>
    """


    for i in range(num_mols):
        
        print("Sample idx:", i)
        
        print("SMILES:", results[i].smiles)

        mol = Chem.MolFromSmiles(results[i].smiles)

        drawer = rdMolDraw2D.MolDraw2DSVG(400, 400)
        drawer.DrawMolecule(mol)
        drawer.FinishDrawing()
        svg = drawer.GetDrawingText()

        with open(f"molecule_{i}.svg", "w") as f:
            f.write(svg)
        TP = TN = FP = FN = 0
        print(f"Saved molecule_{i}.svg")
        html_content += f"<h2>Molecule {i+1}</h2>"
        html_content += f"<p><b>SMILES:</b> {results[i].smiles}</p>"
        html_content += svg

        html_content += """
        <table>
        <tr>
            <th>Task</th>
            <th>True</th>
            <th>Pred (Prob)</th>
            <th>Binary Pred</th>
        </tr>
        """

        for t in range(12):
            if np.isnan(y_true[i][t]):
                row_class = "missing"
                binary_pred = "-"
            else:
                binary_pred = int(y_pred[i][t] >= 0.5)

                if binary_pred == 1 and y_true[i][t] == 1:
                    TP += 1
                    row_class = "correct"
                elif binary_pred == 0 and y_true[i][t] == 0:
                    TN += 1
                    row_class = "correct"
                elif binary_pred == 1 and y_true[i][t] == 0:
                    FP += 1
                    row_class = "wrong"
                elif binary_pred == 0 and y_true[i][t] == 1:
                    FN += 1
                    row_class = "wrong"

            html_content += f"""
            <tr class="{row_class}">
                <td>{task_names[t]}</td>
                <td>{y_true[i][t]}</td>
                <td>{y_pred[i][t]:.2f}</td>
                <td>{binary_pred}</td>
            </tr>2
            """

        precision = TP / (TP + FP + 1e-8)  # avoid div by zero
        recall = TP / (TP + FN + 1e-8)

        html_content += "</table>"
        # Confusion Summary
        # ------------------------
        html_content += f"""
        <h3>Confusion Summary (Per Molecule)</h3>
        <ul>
            <li>True Positives (TP): {TP}</li>
            <li>True Negatives (TN): {TN}</li>
            <li>False Positives (FP): {FP}</li>
            <li>False Negatives (FN): {FN}</li>
        </ul>"""

        # ------------------------
        # Explanation paragraph
        # ------------------------
        html_content += f"""
        <p><b>Interpretation:</b> 
        For this molecule, the model produced {TP} true positives and {TN} true negatives,
        indicating correctly identified toxic and non-toxic endpoints.
        {FP} false positives indicate over-predicted toxicity, while {FN} false negatives 
        represent missed toxic activities. The bar chart above visualizes the confidence 
        of the model across all 12 biological pathways, with the horizontal line 
        representing the decision threshold (0.5).
        </p>
        <hr>
        """
    html_content += "</body></html>"
    with open("molecules_predictions.html", "w") as f:
        f.write(html_content)



    import os   
    import google.generativeai as genai
    from dotenv import load_dotenv
    import json
    import yaml
    # 1. Setup (It will look for GOOGLE_API_KEY in your env variables)
    load_dotenv()  # This reads the .env file
    api_key = os.getenv("GOOGLE_API_KEY")

    if not api_key:
        raise ValueError(f"GOOGLE_API_KEY not found in environment variables. {os.getcwd()}")  
    
    # 2. Configure the Google GenAI library

    genai.configure(api_key=api_key)
    print("✅ API Key loaded successfully from system!")

    """
     results: list of dicts from evaluate()
     task_id: which toxicity task to display
    """
    task_names = [
    "NR-AR",
    "NR-AR-LBD",
    "NR-AhR",
    "NR-Aromatase",
    "NR-ER",
    "NR-ER-LBD",
    "NR-PPAR-gamma",
    "SR-ARE",
    "SR-ATAD5",
    "SR-HSE",
    "SR-MMP",
    "SR-p53"
    ]

    all_molecules = []

    html_content = """
    <html>
    <head>
    <title>Report - Toxicity Prediction</title>
    <style>
    body { font-family: Arial; margin: 40px; }
    h2 { border-bottom: 2px solid #444; padding-bottom: 5px; }
    table { border-collapse: collapse; width: 75%; margin-top: 15px; }
    th, td { border: 1px solid #aaa; padding: 6px; text-align: center; }
    th { background-color: #f2f2f2; }
    .correct { background-color: #d4edda; }
    .wrong { background-color: #f8d7da; }
    .missing { background-color: #e2e3e5; }
    </style>
    </head>
    <body>
    <h1>Multii-Task Toxicity Prediction Analysis</h1>
    """


    for i in range(num_mols):
        
        print("Sample idx:", i)
        
        print("SMILES:", results[i].smiles)

        mol = Chem.MolFromSmiles(results[i].smiles)

        drawer = rdMolDraw2D.MolDraw2DSVG(400, 400)
        drawer.DrawMolecule(mol)
        drawer.FinishDrawing()
        svg = drawer.GetDrawingText()

        with open(f"molecule_{i}.svg", "w") as f:
            f.write(svg)
        TP = TN = FP = FN = 0
        print(f"Saved molecule_{i}.svg")
        html_content += f"<h2>Molecule {i+1}</h2>"
        html_content += f"<p><b>SMILES:</b> {results[i].smiles}</p>"
        html_content += svg

        

        html_content += """
        <table>
        <tr>
            <th>Task</th>
            <th>True</th>
            <th>Pred (Prob)</th>
            <th>Binary Pred</th>
        </tr>
        """

        for t in range(12):
            if np.isnan(y_true[i][t]):
                row_class = "missing"
                binary_pred = "-"
            else:
                binary_pred = int(y_pred[i][t] >= 0.5)

                if binary_pred == 1 and y_true[i][t] == 1:
                    TP += 1
                    row_class = "correct"
                elif binary_pred == 0 and y_true[i][t] == 0:
                    TN += 1
                    row_class = "correct"
                elif binary_pred == 1 and y_true[i][t] == 0:
                    FP += 1
                    row_class = "wrong"
                elif binary_pred == 0 and y_true[i][t] == 1:
                    FN += 1
                    row_class = "wrong"

            html_content += f"""
            <tr class="{row_class}">
                <td>{task_names[t]}</td>
                <td>{y_true[i][t]}</td>
                <td>{y_pred[i][t]:.2f}</td>
                <td>{binary_pred}</td>
            </tr>2
            """

        precision = TP / (TP + FP + 1e-8)  # avoid div by zero
        recall = TP / (TP + FN + 1e-8)
        metrics = {
            "smiles": results[i].smiles,
            "TP": TP,
            "TN": TN,
            "FP": FP,
            "FN": FN,
            "precision": precision,
            "recall": recall 
        }

        all_molecules.append(metrics)

        html_content += "</table>"
        # Confusion Summary
        # ------------------------
        html_content += f"""
        <h3>Confusion Summary (Per Molecule)</h3>
        <ul>
            <li>True Positives (TP): {TP}</li>
            <li>True Negatives (TN): {TN}</li>
            <li>False Positives (FP): {FP}</li>
            <li>False Negatives (FN): {FN}</li>
        </ul>"""

        # ------------------------
        # Explanation paragraph
        # ------------------------
    model = genai.GenerativeModel("gemini-2.5-flash")
    with open("prompts/prompts_molecular_report.yml", "r") as f:
        
        load_prompts = yaml.safe_load(f)
    raw_prompt = load_prompts['prompt3']
    formatted_prompt = raw_prompt.format(
        molecule_data=json.dumps(all_molecules, indent=2)
    )

    response = model.generate_content(
        formatted_prompt,
        generation_config={
            "response_mime_type": "application/json"
        }
    )
    llm_response = json.loads(response.text)
    map_response = {
        r["molecule_index"]: r["report"] for r in llm_response.get("reports")
    }
    response_text = map_response.get(i+1, "No interpretation provided.")
    html_content += f"""
    <p><b>LLM Interpretation:</b> 
    {response_text}
    </p>
    <hr>
    """
    html_content += "</body></html>"
    with open("molecules_predictions_llm_report.html", "w") as f:
        f.write(html_content)


def main():
    dataset = download()
    print(f"Dataset has {len(dataset)} molecules.")
    print(f"Number of features per molecule: {dataset.num_node_features}")
    print(f"Number of tasks (labels) per molecule: {dataset.num_classes}")
    train_dataset = dataset[:7000]
    no_of_features = dataset.num_node_features
    print("Number of features per molecule:", no_of_features)
    val_dataset   = dataset[7000:7500]
    test_dataset  = dataset[7500:]

    train_loader = DataLoader(train_dataset, batch_size=32, shuffle=True)
    val_loader   = DataLoader(val_dataset, batch_size=32)
    test_loader  = DataLoader(test_dataset, batch_size=32)
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    logger = CSVLogger("logs/training_log.csv")

    print("Training dataset size:", len(train_dataset))
    print("Validation dataset size:", len(val_dataset))
    print("Test dataset size:", len(test_dataset))
    print("test dataset:", test_dataset[0])
    #print("test dataset loader:", test_loader.batch_size, test_loader[0].edge_index, test_loader[0].y, test_loader[0].smiles)

    #cmd + shift + 3
    model = MolecularGNN(num_node_features=9).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    epochs = 20
    start_epoch = 1

    if(len(sys.argv)>1):
        args = arg_param()
        if args.train:
            if(not os.path.exists(MODEL_PATH)):
                print("Training the model...")
                train(model, train_loader, val_loader, optimizer, device, epochs, start_epoch, logger)
                train_losses, val_aucs = load_saved_metrics("logs/training_log.csv") [1:]  
                print("Train_losses:", train_losses)
                print("Val_aucs:", val_aucs)
                plot_metrics(train_losses, val_aucs)
            else:
                print("Model already trained! To retrain, please delete the existing model at:", MODEL_PATH)
                train_losses, val_aucs = load_saved_metrics("logs/training_log.csv") [1:] 
                print("Train_losses:", train_losses)
                print("Val_aucs:", val_aucs)
                plot_metrics(train_losses, val_aucs)
        elif args.resume:
            if( not os.path.exists(MODEL_PATH)):
                print("Model not trained yet! Please train the model first using --train argument.")
                return
            print("Resuming training of the model...")
            checkpoint = torch.load(MODEL_PATH, map_location=device)
            print("Checkpoint keys:", checkpoint.keys())
            model.load_state_dict(checkpoint["model_state_dict"])
            optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
            start_epoch = checkpoint["epoch"] + 1
            train_losses, val_aucs = train(model, train_loader, val_loader, optimizer, device, epochs, start_epoch, logger)

            train_losses, val_aucs = load_saved_metrics("logs/training_log.csv") [1:]  
            print("Train_losses:", train_losses)
            print("Val_aucs:", val_aucs)
            plot_metrics(train_losses, val_aucs)
        elif args.test:
            if( not os.path.exists(MODEL_PATH)):
                print("Model not trained yet! Please train the model first using --train argument.")
                return
            print("Testing the model...")
            model = MolecularGNN(num_node_features=9).to(device)
            model.load_state_dict(torch.load(MODEL_PATH, map_location=device, weights_only=True))
            model = model.to(device)
            test_auc = evaluate(model, test_loader, device)
            #draw_multiple_molecule_graph(test_dataset, num_mols=9, task_id=0)
            print(f"Test ROC-AUC: {test_auc:.4f}")
            
           
            # Get SMILES from dataset
            

            smiles = test_dataset[0].smiles
            mol = Chem.MolFromSmiles(smiles)

            drawer = rdMolDraw2D.MolDraw2DSVG(400, 400)
            drawer.DrawMolecule(mol)
            drawer.FinishDrawing()

            svg = drawer.GetDrawingText()

            with open("molecule.svg", "w") as f:
                f.write(svg)

            print("Saved molecule.svg")
            print(f"Feature of each atom in the molecule {test_dataset[0].smiles}:", test_dataset[0].x)
            print(f"Decoded features from tensor of each atom in the molecule {smiles}:", decode_features(test_dataset[0].x))
            print("BONDS features", molecular_bond_information(smiles)[0])
            print("BONDS edges", molecular_bond_information(smiles)[1])
            
        elif args.predict:
            print("Making predictions...")
        #if args.serve: 
        else:
            print("Invalid argument! Use --train, --test, or --predict.")
        return
    else:
        print("No arguments provided! Use --train, --test, or --predict or --resume.")
        return
    
    

if __name__ == "__main__":
    main()
