from sklearn import svm
import sklearn
import pandas as pd
import numpy as np
import torch
import os
from xgboost import XGBClassifier
import matplotlib.pyplot as plt
from MLP_src.train import train_validate, test_MLP
from MLP_src.utils import set_seed
import pickle
set_seed(42)

prefix="inductive"
plot_path = "/projects/amp/triAMPh/thesis_extended/baselines/plots"
p_emb_dir = "/projects/amp/triAMPh/thesis_extended/data/peptide_embeddings"    
g_emb_dir = "/projects/amp/triAMPh/thesis_extended/data/genome_embeddings"

train_path = f"/projects/amp/triAMPh/thesis_extended/data/saved_from_graph/{prefix}_train.csv"
val_path = f"/projects/amp/triAMPh/thesis_extended/data/saved_from_graph/{prefix}_validation.csv"
test_path = f"/projects/amp/triAMPh/thesis_extended/data/saved_from_graph/{prefix}_test.csv"
peptaid_pos_path = "/projects/amp/triAMPh/thesis_extended/data/positive_peptaid_filtered.csv"
peptaid_neg_path = "/projects/amp/triAMPh/thesis_extended/data/negative_peptaid_filtered.csv"

# =======================================================================================================================================================

# prepare data
training = pd.read_csv(train_path)
val = pd.read_csv(val_path)
test = pd.read_csv(test_path)
peptaid = pd.read_csv(peptaid_pos_path)
peptaid["Link"] = "Positive"
tmp = pd.read_csv(peptaid_neg_path)
tmp["Link"] = "Negative"
peptaid = pd.concat([peptaid, tmp])
peptaid.to_csv("/projects/amp/triAMPh/thesis_extended/data/saved_from_graph/peptaid.csv")

cnt = 0
for filename in os.listdir(p_emb_dir):
    f = os.path.join(p_emb_dir, filename)
    pep_id = filename.split(".n")[0]
    if os.path.isfile(f) and (len(training[training["ID"]==pep_id])!=0 or len(test[test["ID"]==pep_id])!=0 or len(val[val["ID"]==pep_id])!=0 or len(peptaid[peptaid["ID"]==pep_id])!=0):
        cnt+=1

esm = np.ndarray(shape=(cnt,1280))
names = []
last=0
for filename in os.listdir(p_emb_dir):
    f = os.path.join(p_emb_dir, filename)
    pep_id = filename.split(".n")[0]
    if os.path.isfile(f) and (len(training[training["ID"]==pep_id])!=0 or len(test[test["ID"]==pep_id])!=0 or len(val[val["ID"]==pep_id])!=0 or len(peptaid[peptaid["ID"]==pep_id])!=0) :
        tmp = np.load(f)
        esm[last]=np.mean(tmp, axis=0)
        names.append(pep_id)
        last=last+1

p_embs = pd.DataFrame(esm)
p_embs = p_embs.assign(ID=names)

ntv2 = np.ndarray(shape=(18,512))
names = []
last=0
for filename in os.listdir(g_emb_dir):
    f = os.path.join(g_emb_dir, filename)
    pat_id = filename.split(".n")[0]
    if os.path.isfile(f):
        tmp = np.load(f)
        ntv2[last]=np.mean(tmp, axis=0)
        names.append(pat_id)
        last=last+1

g_embs = pd.DataFrame(ntv2)
g_embs = g_embs.assign(Pathogens=names)

training = training.merge(p_embs, how="inner").merge(g_embs, how="inner", on="Pathogens")
val = val.merge(p_embs, how="inner").merge(g_embs, how="inner", on="Pathogens")
test = test.merge(p_embs, how="inner").merge(g_embs, how="inner", on="Pathogens")
peptaid = peptaid.merge(p_embs, how="inner").merge(g_embs, how="inner", on="Pathogens")

training["Label"]=0
training.loc[training["Link"]=="Positive", "Label"]=1

val["Label"]=0
val.loc[val["Link"]=="Positive", "Label"]=1

test["Label"]=0
test.loc[test["Link"]=="Positive", "Label"]=1

peptaid["Label"]=0
peptaid.loc[peptaid["Link"]=="Positive", "Label"]=1

labels = training["Label"].to_numpy()
data = training.iloc[:,4:-1].to_numpy()
pathogens = training['Pathogens'].to_numpy()

v_labels = val["Label"].to_numpy()
v_data = val.iloc[:,4:-1].to_numpy()
v_pathogens = val['Pathogens'].to_numpy()

t_labels = test["Label"].to_numpy()
t_data = test.iloc[:, 4:-1].to_numpy()
t_pathogens = test['Pathogens'].to_numpy()

p_labels = peptaid["Label"].to_numpy()
p_data = peptaid.iloc[:, 5:-1].to_numpy()
p_pathogens = peptaid['Pathogens'].to_numpy()

print(data.shape)
print(v_data.shape)
print(t_data.shape)
print(p_data.shape)

# ======================================== XGBoost ==================================================
eval_set = [(v_data, v_labels)]
print("======================================== XGBoost ==================================================")
test_df = pd.DataFrame({"Dataset": [], "N_est":[], "Max_depth": [], "Acc": [], "Prec": [], "Rec": [], "F1": [], "MF1":[], "MCC":[], "AUROC":[], "AVP":[]})
for n_est in [200, 400, 600, 800, 1000, 1200, 1400, 1600, 1800, 2000]:
    for max_depth in [20, 18, 16, 14, 12, 10, 8, 6, 4, 2]:
        print(f"Max Depth: {max_depth}, N Est: {n_est}")
        #model = XGBClassifier(n_estimators=n_est, max_depth=max_depth, learning_rate=.01, objective='binary:logistic',eval_metric=["auc", "logloss"], random_state=42)
        #model.fit(data, labels, eval_set=eval_set,verbose=False)
        #model.save_model(f'/projects/amp/triAMPh/thesis_extended/baselines/weights/{prefix}_n_est_{n_est}_max_depth_{max_depth}.json')
        model = XGBClassifier()
        model.load_model(f"/projects/amp/triAMPh/thesis_extended/baselines/weights/{prefix}_n_est_{n_est}_max_depth_{max_depth}.json")

        print('Validation')
        preds = model.predict_proba(v_data)[:,1]
        #preds = np.array([round(value) for value in preds])
        acc, prec, rec, f1, mf1, mcc, auroc, avp = calculate_metrics(v_labels, preds, v_pathogens)
        test_df = pd.concat([test_df, pd.DataFrame({"Dataset":["Validation"], "N_est": [n_est], "Max_depth":[max_depth], "Acc": [acc], "Prec": [prec], "Rec": [rec], "F1": [f1], "MF1":[mf1],"MCC": [mcc], "AUROC":[auroc], "AVP":[avp]})])

        print('Public')
        preds = model.predict_proba(t_data)[:,1]
        #preds = np.array([round(value) for value in preds])
        acc, prec, rec, f1, mf1, mcc, auroc, avp  = calculate_metrics(t_labels, preds, t_pathogens)
        test_df = pd.concat([test_df, pd.DataFrame({"Dataset":["Public"], "N_est": [n_est], "Max_depth":[max_depth], "Acc": [acc], "Prec": [prec], "Rec": [rec], "F1": [f1], "MF1":[mf1],"MCC": [mcc], "AUROC":[auroc], "AVP":[avp]})])

        print('Peptaid')
        preds = model.predict_proba(p_data)[:,1]
        #preds = np.array([round(value) for value in preds])
        acc, prec, rec, f1, mf1, mcc, auroc, avp  = calculate_metrics(p_labels, preds, p_pathogens)
        test_df = pd.concat([test_df, pd.DataFrame({"Dataset":["Peptaid"], "N_est": [n_est], "Max_depth":[max_depth], "Acc": [acc], "Prec": [prec], "Rec": [rec], "F1": [f1], "MF1":[mf1],"MCC": [mcc], "AUROC":[auroc], "AVP":[avp]})])
        test_df.to_excel(f"/projects/amp/triAMPh/thesis_extended/baselines/results/{prefix}_xgboost.xlsx", sheet_name="sheet1")

        #results = model.evals_result()
        #epochs = len(results['validation_0']['auc'])
        #x_axis = range(0, epochs)
        #plt.plot(x_axis, results['validation_0']['auc'], label="Val AUC")
        #plt.plot(x_axis, results['validation_0']['logloss'], label="Val Logloss")
        #plt.legend(loc="upper left")
        #plt.title("Validation", fontsize=5)
        #plt.savefig(f"/projects/amp/triAMPh/thesis_extended/baselines/plots/{prefix}_max_{max_depth}_n_est_{n_est}.png")
        #plt.clf()
        
sort_hierarchy = ['Dataset', "N_est", "Max_depth"]
test_df = test_df.sort_values(by=sort_hierarchy)
test_df = test_df.sort_values(by=sort_hierarchy)
test_df["Acc"] = test_df["Acc"].apply(lambda x: round(x*100,2))
test_df["Prec"] = test_df["Prec"].apply(lambda x: round(x*100,2))
test_df["Rec"] = test_df["Rec"].apply(lambda x: round(x*100,2))
test_df["F1"] = test_df["F1"].apply(lambda x: round(x*100,2))
test_df["MF1"] = test_df["MF1"].apply(lambda x: round(x*100,2))
test_df["MCC"] = test_df["MCC"].apply(lambda x: round(x*100,2))
test_df["AUROC"] = test_df["AUROC"].apply(lambda x: round(x*100,2))
test_df["AVP"] = test_df["AVP"].apply(lambda x: round(x*100,2))
test_df.to_excel(f"/projects/amp/triAMPh/thesis_extended/baselines/results/{prefix}_xgboost.xlsx", sheet_name="sheet1")

# ======================================== SVM ==================================================
print("======================================== SVM ==================================================")
test_df = pd.DataFrame({"Dataset": [], "Kernel": [], "Acc": [], "Prec": [], "Rec": [], "F1": [], "MF1":[], "MCC":[], "AUROC":[], "AVP":[]})
for kernel in ["rbf", "linear", "poly", "sigmoid"]:
    #SVM = svm.SVC(kernel=kernel, probability=True, random_state=42)
    #SVM.fit(data, labels)
    #filename = f'/projects/amp/triAMPh/thesis_extended/baselines/weights/{prefix}_{kernel}_probabilities_enabled.pkl'
    #pickle.dump(SVM, open(filename, 'wb'))

    with open(f'/projects/amp/triAMPh/thesis_extended/baselines/weights/{prefix}_{kernel}_probabilities_enabled.pkl', 'rb') as f:
        SVM = pickle.load(f)
    pred = SVM.predict_proba(v_data)[:,1]
    acc, prec, rec, f1, mf1, mcc, auroc, avp = calculate_metrics(v_labels, pred, v_pathogens)
    test_df = pd.concat([test_df, pd.DataFrame({"Dataset":["Validation"], "Kernel": [kernel], "Acc": [acc], "Prec": [prec], "Rec": [rec], "F1": [f1], "MF1":[mf1], "MCC": [mcc], "AUROC":[auroc], "AVP":[avp]})])
    
    pred = SVM.predict_proba(t_data)[:,1]
    acc, prec, rec, f1, mf1, mcc, auroc, avp = calculate_metrics(t_labels, pred, t_pathogens)
    test_df = pd.concat([test_df, pd.DataFrame({"Dataset":["Public"], "Kernel": [kernel], "Acc": [acc], "Prec": [prec], "Rec": [rec], "F1": [f1], "MF1":[mf1],"MCC": [mcc], "AUROC":[auroc], "AVP":[avp]})])
    
    #pred = SVM.predict(p_data)
    pred = SVM.predict_proba(p_data)[:,1]
    acc, prec, rec, f1, mf1, mcc, auroc, avp = calculate_metrics(p_labels, pred, p_pathogens)
    test_df = pd.concat([test_df, pd.DataFrame({"Dataset":["Peptaid"], "Kernel": [kernel], "Acc": [acc], "Prec": [prec], "Rec": [rec], "F1": [f1], "MF1":[mf1],"MCC": [mcc], "AUROC":[auroc], "AVP":[avp]})])
    test_df.to_excel(f"/projects/amp/triAMPh/thesis_extended/baselines/results/{prefix}_svm.xlsx", sheet_name="sheet1")
    
    
sort_hierarchy = ['Dataset']
test_df = test_df.sort_values(by=sort_hierarchy)
test_df["Acc"] = test_df["Acc"].apply(lambda x: round(x*100,2))
test_df["Prec"] = test_df["Prec"].apply(lambda x: round(x*100,2))
test_df["Rec"] = test_df["Rec"].apply(lambda x: round(x*100,2))
test_df["F1"] = test_df["F1"].apply(lambda x: round(x*100,2))
test_df["MF1"] = test_df["MF1"].apply(lambda x: round(x*100,2))
test_df["MCC"] = test_df["MCC"].apply(lambda x: round(x*100,2))
test_df["AUROC"] = test_df["AUROC"].apply(lambda x: round(x*100,2))
test_df["AVP"] = test_df["AVP"].apply(lambda x: round(x*100,2))

test_df.to_excel(f"/projects/amp/triAMPh/thesis_extended/baselines/results/{prefix}_svm.xlsx", sheet_name="sheet1")
# ========================================= MLP ===============================================
print("MLP")
test_df = pd.DataFrame({"Dataset": [], "Divisor": [], "Epoch":[] , "Acc": [], "Prec": [], "Rec": [], "F1": [], "MF1":[], "MCC":[], "AUROC":[], "AVP":[]})
for divisor in [2, 4, 8, 16, 32, 64]:
    print(f"Divisor: {divisor}")
    """best_val_epoch, acc, prec, rec, f1, mf1, mcc, auroc, avp = train_validate(prefix = f"{prefix}_{divisor}",
                path="/projects/amp/triAMPh/thesis_extended/baselines/plots", 
                weight_path="/projects/amp/triAMPh/thesis_extended/baselines/weights", 
                label_file=train_path, 
                val_label_file=val_path, 
                p_emb_dir=p_emb_dir,
                g_emb_dir=g_emb_dir,
                lr=0.0001, epochs=50, 
                p_emb_dim=1280, g_emb_dim=512, divisor=divisor)"""
    # to fix the AUROC and AVP
    mlp_results = pd.read_excel(f"/projects/amp/triAMPh/thesis_extended/baselines/results/{prefix}_mlp.xlsx")
    mlp_results = mlp_results.loc[(mlp_results.Dataset=="Validation")&(mlp_results.Divisor==divisor)]
    best_val_epoch=int(mlp_results.iloc[0]["Epoch"])
    acc, prec, rec, f1, mf1, mcc, auroc, avp  = test_MLP(path="/projects/amp/triAMPh/thesis_extended/baselines/plots",
                weight_path=f"/projects/amp/triAMPh/thesis_extended/baselines/weights/{prefix}_{divisor}_lr_0.0001_{best_val_epoch}.pth", 
                test_label_file=val_path,
                p_emb_dir=p_emb_dir,
                g_emb_dir=g_emb_dir, 
                p_emb_dim=1280, g_emb_dim=512, divisor=divisor)

    test_df = pd.concat([test_df, pd.DataFrame({"Dataset":["Validation"], "Divisor": [divisor], "Epoch":[best_val_epoch], "Acc": [acc], "Prec": [prec], "Rec": [rec], "F1": [f1], "MF1":[mf1], "MCC": [mcc], "AUROC":[auroc], "AVP":[avp]})])
    print(best_val_epoch)
    acc, prec, rec, f1, mf1, mcc, auroc, avp  = test_MLP(path="/projects/amp/triAMPh/thesis_extended/baselines/plots",
                weight_path=f"/projects/amp/triAMPh/thesis_extended/baselines/weights/{prefix}_{divisor}_lr_0.0001_{best_val_epoch}.pth", 
                test_label_file= test_path,
                p_emb_dir=p_emb_dir,
                g_emb_dir=g_emb_dir, 
                p_emb_dim=1280, g_emb_dim=512, divisor=divisor)
    test_df = pd.concat([test_df, pd.DataFrame({"Dataset":["Public"], "Divisor": [divisor], "Epoch":[best_val_epoch], "Acc": [acc], "Prec": [prec], "Rec": [rec], "F1": [f1], "MF1":[mf1], "MCC": [mcc], "AUROC":[auroc], "AVP":[avp]})])
    
    acc, prec, rec, f1, mf1, mcc, auroc, avp = test_MLP(path="/projects/amp/triAMPh/thesis_extended/baselines/plots",
                weight_path=f"/projects/amp/triAMPh/thesis_extended/baselines/weights/{prefix}_{divisor}_lr_0.0001_{best_val_epoch}.pth", 
                test_label_file= "/projects/amp/triAMPh/thesis_extended/data/saved_from_graph/peptaid.csv",
                p_emb_dir=p_emb_dir,
                g_emb_dir=g_emb_dir,
                p_emb_dim=1280, g_emb_dim=512, divisor=divisor)
    test_df = pd.concat([test_df, pd.DataFrame({"Dataset":["Peptaid"], "Divisor": [divisor], "Epoch":[best_val_epoch], "Acc": [acc], "Prec": [prec], "Rec": [rec], "F1": [f1], "MF1":[mf1], "MCC": [mcc], "AUROC":[auroc], "AVP":[avp]})])
    #test_df.to_excel(f"/projects/amp/triAMPh/thesis_extended/baselines/results/{prefix}_mlp.xlsx", sheet_name="sheet1")

sort_hierarchy = ['Dataset', "Divisor"]
test_df = test_df.sort_values(by=sort_hierarchy)
test_df = test_df.sort_values(by=sort_hierarchy)
test_df["Acc"] = test_df["Acc"].apply(lambda x: round(x*100,2))
test_df["Prec"] = test_df["Prec"].apply(lambda x: round(x*100,2))
test_df["Rec"] = test_df["Rec"].apply(lambda x: round(x*100,2))
test_df["F1"] = test_df["F1"].apply(lambda x: round(x*100,2))
test_df["MF1"] = test_df["MF1"].apply(lambda x: round(x*100,2))
test_df["MCC"] = test_df["MCC"].apply(lambda x: round(x*100,2))
test_df["AUROC"] = test_df["AUROC"].apply(lambda x: round(x*100,2))
test_df["AVP"] = test_df["AVP"].apply(lambda x: round(x*100,2))
test_df.to_excel(f"/projects/amp/triAMPh/thesis_extended/baselines/results/{prefix}_mlp.xlsx", sheet_name="sheet1")
