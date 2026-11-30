from .model import triAMPh_MLP
from .utils import calculate_macro_f1
from .dataset import MLPDataset
import numpy as np
from torch.utils.data import DataLoader
import torch.nn as nn
import torch 
import matplotlib.pyplot as plt
from sklearn.metrics import accuracy_score, precision_score, f1_score, recall_score, confusion_matrix, ConfusionMatrixDisplay, matthews_corrcoef, roc_auc_score, average_precision_score
from loguru import logger

def test_MLP(weight_path, test_label_file, p_emb_dir, g_emb_dir, p_emb_dim, g_emb_dim, divisor):
    logger.info('Testing is starting.')
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    logger.info(f'Using device: {device}')

    data = MLPDataset( test_label_file, p_emb_dir, g_emb_dir)
    logger.info(f'Test dataset is ready with {len(data)} peptide-pathogen pairs.')
    data
    
    dataloader = DataLoader(data, 
                            batch_size=32, 
                            shuffle=False,      
                            num_workers=4,    
                            pin_memory=True)  
    
    activation=nn.ReLU()
    model = triAMPh_MLP(embed_dim=p_emb_dim+g_emb_dim, activation_function=activation, divisor=divisor)
    model.load_state_dict(torch.load(weight_path, map_location=device, weights_only=True))
    model.to(device)
    logger.info(f"Weights have been loaded from: {weight_path}")
    outs = []
    labs = []
    pathogens_loaded = []

    model.eval()
    with torch.no_grad():
            for ps, gs, labels, pathogen_loaded in dataloader:
                ps, gs = ps.to(device), gs.to(device)
                outputs = model(ps, gs) 
    
                outs.append(outputs.cpu())
                labs.append(labels) 
                pathogens_loaded.extend(pathogen_loaded)

    all_outs_logits = torch.cat(outs)
    all_labs = torch.cat(labs)
    all_pathogens = np.array(pathogens_loaded)

    all_outs_probs = torch.sigmoid(all_outs_logits)
    all_preds = (all_outs_probs >= 0.5).int().numpy()
    
    all_labs_np = all_labs.numpy()

    logger.info( f"Accuracy: {accuracy_score(all_labs_np, all_preds)} Precision: {precision_score(all_labs_np, all_preds)} Recall: { recall_score(all_labs_np, all_preds)} Micro F1-Score: { f1_score(all_labs_np, all_preds)}\
            Macro F1-Score: {calculate_macro_f1(all_labs_np, all_preds, all_pathogens)} MCC: {matthews_corrcoef(all_labs_np, all_preds)} AUROC: { roc_auc_score(all_labs_np, all_outs_probs.numpy())} Average Precision: { average_precision_score(all_labs_np, all_outs_probs.numpy())}")

def get_args():
        parser = argparse.ArgumentParser()
       
        # Path arguments
        parser.add_argument(
            "-w"
            "--weights",
            help="Path to the file of saved weights from the training.",
            type=str,
            required=True
        )

        parser.add_argument(
            "-t",
            "--test_label_file",
            help="Path to the file that contains the test bioactivity pairs.\nExpects a .csv file.",
            type=str,
            required=True,
        )

        parser.add_argument(
            "-e",
            "--protein_emb_dir",
            help="Path to the folder that contains the individual embeddings of peptides.\n Note: Files should be saved in .npy format.",
            type=str,
            required=True,
        )
        parser.add_argument(
            "-g",
            "--genomic_emb_dir",
            help="Path to the folder that contains the individual embeddings of pathogens.\n Note: Files should be saved in .npy format.",
            type=str,
            required=True,
        )

        parser.add_argument(
                "--gen_emb_size",
                help="Length of the genomic embedding vector.",
                type=int,
                required=True
        )
        parser.add_argument(
                "--prot_emb_size",
                help="Length of the protein embedding vector.",
                type=int,
                required=True
        )
        parser.add_argument(
                "-d",
                "--divisor",
                help="The division factor to succesively decrease the layer dimensions.",
                type=int,
                required=True
        )

        return parser.parse_args()

def main():
    args = get_args()
    test_MLP(args.weights, args.test_label_file, args.protein_emb_dir, args.genomic_emb_dir, args.prot_emb_size, args.gen_emb_size, args.divisor)

if __name__ == "__main__":
        main()