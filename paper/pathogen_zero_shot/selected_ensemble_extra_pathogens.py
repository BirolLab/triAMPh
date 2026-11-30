import torch
import pandas as pd
import sklearn.metrics
import numpy as np
import os
import pickle 
from xgboost import XGBClassifier
import sys
from pathlib import Path

project_root = Path(__file__).resolve().parents[3]
sys.path[:0] = [
    str(project_root / "src"),
    str(project_root / "triAMPh" / "classicalML"),
    str(project_root / "thesis_extended" / "src"),
]

from triAMPh_ablation import predict_based_on_best_validation_transductive
from MLP_src.model import triAMPh_MLP
from dataset import triAMPTestData

#====================== functions
def calculate_macro_f1(labs, preds, pathogens):
    mf1 = []
    for pathogen in set(pathogens):
        indeces = np.where(pathogens == pathogen)
        mf1.append(sklearn.metrics.f1_score(labs[indeces], preds[indeces]))
    return np.mean(mf1)

def get_metrics(labs, scores, pathogens):
    preds = (scores>=0.5).astype(int)
    return pd.DataFrame({"Acc": [100*round(sklearn.metrics.accuracy_score(labs, preds),4)],
                        "Prec": [100*round(sklearn.metrics.precision_score(labs, preds),4)],
                        "Rec": [100*round(sklearn.metrics.recall_score(labs, preds),4)],
                        "F1": [100*round(sklearn.metrics.f1_score(labs, preds),4)],
                        "MF1": [100*round(calculate_macro_f1(labs, preds, pathogens),4)],
                        "MCC": [100*round(sklearn.metrics.matthews_corrcoef(labs, preds),4)],
                        "AUROC": [100*round(sklearn.metrics.roc_auc_score(labs, scores),4)],
                        "AVP": [100*round(sklearn.metrics.average_precision_score(labs, scores),4)]})

#==================== prepare data
prefix = "inductive"
p_emb_dir = "/projects/amp/triAMPh/triAMPh/data/peptide_embeddings"    
g_emb_dir = "/projects/amp/triAMPh/triAMPh/data/genome_embeddings"

test_path = "/projects/amp/triAMPh/triAMPh/data/csvs/positive_extra_pathogens.csv"
test_neg_path = "/projects/amp/triAMPh/triAMPh/data/csvs/negative_extra_pathogens.csv"
test = pd.read_csv(test_path)
test["Link"] = "Positive"
tmp = pd.read_csv(test_neg_path)
tmp["Link"] = "Negative"
test = pd.concat([test, tmp])

cnt = 0
for filename in os.listdir(p_emb_dir):
    f = os.path.join(p_emb_dir, filename)
    pep_id = filename.split(".n")[0]
    if os.path.isfile(f) and len(test[test["ID"]==pep_id])!=0:
        cnt+=1

esm = np.ndarray(shape=(cnt,1280))
names = []
last=0
for filename in os.listdir(p_emb_dir):
    f = os.path.join(p_emb_dir, filename)
    pep_id = filename.split(".n")[0]
    if os.path.isfile(f) and len(test[test["ID"]==pep_id])!=0 :
        tmp = np.load(f)
        esm[last]=np.mean(tmp, axis=0)
        names.append(pep_id)
        last=last+1

p_embs = pd.DataFrame(esm)
p_embs = p_embs.assign(ID=names)

g_emb_files = [filename for filename in os.listdir(g_emb_dir)
               if os.path.isfile(os.path.join(g_emb_dir, filename))]
ntv2 = np.ndarray(shape=(len(g_emb_files),512))
names = []
last=0
for filename in g_emb_files:
    f = os.path.join(g_emb_dir, filename)
    pat_id = filename.split(".n")[0]
    if os.path.isfile(f):
        tmp = np.load(f)
        ntv2[last]=np.mean(tmp, axis=0)
        names.append(pat_id)
        last=last+1

g_embs = pd.DataFrame(ntv2)
g_embs = g_embs.assign(Pathogens=names)


test = test.merge(p_embs, how="inner").merge(g_embs, how="inner", on="Pathogens")

test["Label"]=0
test.loc[test["Link"]=="Positive", "Label"]=1

t_labels = test["Label"].to_numpy()
t_data = test.iloc[:, 7:-1].to_numpy()
t_pathogens = test["Pathogens"].to_numpy()
print(len(t_labels))
# ===========================================TRAINING==================================
# MLP 
mlp_results = pd.read_excel(f"/projects/amp/triAMPh/thesis_extended/baselines/results/{prefix}_mlp.xlsx")
mlp_results = mlp_results.loc[mlp_results.Dataset=="Validation"].sort_values(by='MF1', ascending=False)
divisor = mlp_results.iloc[0]["Divisor"]
epoch = mlp_results.iloc[0]["Epoch"]
print(divisor)
print(epoch)
weight_path = f"/projects/amp/triAMPh/thesis_extended/baselines/weights/{prefix}_{divisor}_lr_0.0001_{epoch}.pth"
p_emb_dim = 1280
g_emb_dim = 512
activation = torch.nn.ReLU()
MLP = triAMPh_MLP(embed_dim=p_emb_dim+g_emb_dim, activation_function=activation, divisor=divisor)
MLP.load_state_dict(torch.load(weight_path, weights_only=True))
MLP.eval()
print("MLP is ready.")
mlp_test_preds = MLP(torch.from_numpy(t_data[:,:p_emb_dim]).float(), torch.from_numpy(t_data[:,p_emb_dim:]).float())
mlp_test_preds=torch.sigmoid(mlp_test_preds).detach().numpy()


# XGBoost
xgboost_results = pd.read_excel(f"/projects/amp/triAMPh/thesis_extended/baselines/results/{prefix}_xgboost.xlsx", sheet_name="sheet1")
xgboost_results = xgboost_results.loc[xgboost_results.Dataset=="Validation"].sort_values(by='MF1', ascending=False)
n_est = xgboost_results.iloc[0]["N_est"]
max_depth = xgboost_results.iloc[0]["Max_depth"]
print(n_est)
print(max_depth)
XGBoost = XGBClassifier()
XGBoost.load_model(f"/projects/amp/triAMPh/thesis_extended/baselines/weights/{prefix}_n_est_{n_est}_max_depth_{max_depth}.json")
print("XGBoost is ready.")
xgboost_test_preds = XGBoost.predict_proba(t_data)[:,1]

# triAMPh
data = triAMPTestData("/projects/amp/triAMPh/thesis_extended/data/saved_from_graph/inductive_mp_test.csv",
                        "/projects/amp/triAMPh/thesis_extended/data/saved_from_graph/inductive_mp_test.csv",
                        test_path,
                        test_neg_path,
                        p_emb_dir,
                        g_emb_dir,
                        vanilla=True)
triAMPh_results = predict_based_on_best_validation_transductive(path=f"/projects/amp/triAMPh/thesis_extended/outputs/{prefix}", 
                                                    batch_size_p=2, batch_size_g=2, 
                                                    data=data,
                                                    graph_idx=0)
triAMPh_results = pd.merge(test, triAMPh_results, how='left')
triAMPh_test_preds = triAMPh_results['Prediction Score'].to_numpy()

# ---------------------------meta-learner ------------------------------------------
name="xgboost+mlp+han"
with open(f'/projects/amp/triAMPh/thesis_extended/baselines/plots/{prefix}_metalearner_{name}_log_res.pickle', 'rb') as f:
    meta_learner = pickle.load(f)

test_meta_features = np.column_stack([xgboost_test_preds, mlp_test_preds, triAMPh_test_preds])
test_preds = meta_learner.predict_proba(test_meta_features)[:,1]
pathogens = test.Pathogens.to_numpy()

np.save(f"/projects/amp/triAMPh/triAMPh/data/predictions/{prefix}_extra_pathogens_{name}.npy", test_preds)
np.save(f"/projects/amp/triAMPh/triAMPh/data/predictions/{prefix}_extra_pathogens_labels.npy", t_labels)
np.save(f"/projects/amp/triAMPh/triAMPh/data/predictions/{prefix}_extra_pathogens_pathogens.npy", pathogens)
