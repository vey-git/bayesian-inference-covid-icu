import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, recall_score, precision_score
from pgmpy.models import DiscreteBayesianNetwork
from pgmpy.estimators import HillClimbSearch, MaximumLikelihoodEstimator, BIC
from pgmpy.inference import VariableElimination, ApproxInference
from pgmpy.factors.discrete import State
import networkx as nx
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import os
import warnings
from itertools import product
warnings.filterwarnings('ignore')
import logging
logging.disable(logging.CRITICAL)

# -- data cleaning -----------------------------------------------------
covid_data = pd.read_csv('dataset.csv')
print(f"Shape: {covid_data.shape}, missing: {covid_data.isnull().sum().sum()}")

critical_columns = [
    'Patient age quantile',
    'Patient addmited to intensive care unit (1=yes, 0=no)',
    'Neutrophils', 'Lymphocytes', 'Leukocytes', 'Platelets',
    'Hemoglobin', 'Hematocrit', 'Proteina C reativa mg/dL', 'Monocytes'
]

threshold = 0.15
missing_pct = covid_data.isnull().sum() / len(covid_data)
cols_to_drop = [col for col in missing_pct[missing_pct > threshold].index
                if col not in critical_columns]
covid_data = covid_data.drop(columns=cols_to_drop)
print(f"Dropped {len(cols_to_drop)} columns >15% missing")

# median for numerics (skewed distributions), mode for categoricals
for col in covid_data.select_dtypes(include=[np.number]).columns:
    covid_data[col] = covid_data[col].fillna(covid_data[col].median())
for col in covid_data.select_dtypes(include=['object']).columns:
    if covid_data[col].isnull().sum() > 0:
        covid_data[col] = covid_data[col].fillna(covid_data[col].mode()[0])
covid_data = covid_data.dropna()
print(f"After cleaning: {covid_data.shape}, missing: {covid_data.isnull().sum().sum()}")

# -- feature engineering -----------------------------------------------
covid_data['NLR'] = covid_data['Neutrophils'] / (covid_data['Lymphocytes'] + 1e-10)

covid_data['Age_Cat'] = pd.cut(covid_data['Patient age quantile'],
                                bins=[0, 5, 10, 15, 20],
                                labels=['Young', 'Middle', 'Older', 'Elderly'])


def create_categories(data, column, labels_3=['Low', 'Normal', 'High'], labels_2=['Low', 'High']):
    # fall back to 2 bins if median imputation caused too many duplicate edges
    try:
        return pd.qcut(data[column], q=3, labels=labels_3, duplicates='drop')
    except ValueError:
        try:
            return pd.qcut(data[column], q=2, labels=labels_2, duplicates='drop')
        except ValueError:
            median = data[column].median()
            return pd.cut(data[column], bins=[-np.inf, median, np.inf],
                          labels=labels_2, include_lowest=True)


covid_data['NLR_Cat']         = create_categories(covid_data, 'NLR', ['Low', 'Moderate', 'High'], ['Low', 'High'])
covid_data['Lymphocytes_Cat'] = create_categories(covid_data, 'Lymphocytes')
covid_data['Neutrophils_Cat'] = create_categories(covid_data, 'Neutrophils')
covid_data['Leukocytes_Cat']  = create_categories(covid_data, 'Leukocytes')
covid_data['Platelets_Cat']   = create_categories(covid_data, 'Platelets')
covid_data['Hemoglobin_Cat']  = create_categories(covid_data, 'Hemoglobin')
covid_data['Hematocrit_Cat']  = create_categories(covid_data, 'Hematocrit')
covid_data['CRP_Cat']         = create_categories(covid_data, 'Proteina C reativa mg/dL', ['Normal', 'Elevated', 'High'], ['Normal', 'High'])
covid_data['Monocytes_Cat']   = create_categories(covid_data, 'Monocytes')

selected_variables = [
    'Age_Cat', 'NLR_Cat', 'Lymphocytes_Cat', 'Neutrophils_Cat',
    'Leukocytes_Cat', 'Platelets_Cat', 'Hemoglobin_Cat',
    'Hematocrit_Cat', 'CRP_Cat', 'Monocytes_Cat'
]
target = 'Patient addmited to intensive care unit (1=yes, 0=no)'

bayesian_data = covid_data[selected_variables + [target]].copy().dropna()
print(f"\nBayesian dataset: {bayesian_data.shape}")
print(f"Target distribution:\n{bayesian_data[target].value_counts()}")
print(f"ICU rate: {bayesian_data[target].mean() * 100:.2f}%")

# stratify to preserve the ~0.4% ICU ratio in both splits
train_data, test_data = train_test_split(bayesian_data, test_size=0.4,
                                          random_state=20, stratify=bayesian_data[target])
print(f"Train: {train_data.shape}, ICU cases: {train_data[target].sum()}")
print(f"Test:  {test_data.shape},  ICU cases: {test_data[target].sum()}")

# -- expert structure --------------------------------------------------
# edges reflect COVID-19 pathophysiology: leukocytes upstream of neutrophils/lymphocytes,
# NLR/CRP/age as direct ICU risk factors
expert_edges = [
    ('Age_Cat',         target),
    ('NLR_Cat',         target),
    ('CRP_Cat',         target),
    ('Platelets_Cat',   target),
    ('Lymphocytes_Cat', target),
    ('Monocytes_Cat',   target),
    ('Neutrophils_Cat', 'NLR_Cat'),
    ('Lymphocytes_Cat', 'NLR_Cat'),
    ('Leukocytes_Cat',  'Neutrophils_Cat'),
    ('Leukocytes_Cat',  'Lymphocytes_Cat'),
    ('Hemoglobin_Cat',  'Hematocrit_Cat'),
]

expert_model = DiscreteBayesianNetwork(expert_edges)
expert_model.fit(train_data, estimator=MaximumLikelihoodEstimator)
print(f"\nExpert model valid: {expert_model.check_model()}")

# -- hill climb structure ----------------------------------------------
hc = HillClimbSearch(train_data)
learned_structure = hc.estimate(scoring_method=BIC(train_data), max_indegree=3, max_iter=100)
print(f"Learned edges ({len(learned_structure.edges())}): {list(learned_structure.edges())}")

learned_model = DiscreteBayesianNetwork(learned_structure.edges())
learned_model.fit(train_data, estimator=MaximumLikelihoodEstimator)
print(f"Learned model valid: {learned_model.check_model()}")

# -- variable elimination ----------------------------------------------
# threshold at 0.2 rather than 0.5 - at 0.5 the model never predicts ICU
THRESHOLD = 0.2

expert_inference  = VariableElimination(expert_model)
learned_inference = VariableElimination(learned_model)

expert_predictions, learned_predictions, expert_probs = [], [], []

for _, row in test_data.iterrows():
    evidence = {col: row[col] for col in test_data.columns if col != target}
    try:
        result = expert_inference.query(variables=[target], evidence=evidence)
        prob   = result.values[1]
        expert_probs.append(prob)
        expert_predictions.append(1 if prob > THRESHOLD else 0)
    except Exception:
        expert_probs.append(0.0)
        expert_predictions.append(0)

    learned_evidence = {col: row[col] for col in test_data.columns
                        if col != target and col in learned_model.nodes()}
    try:
        result = learned_inference.query(variables=[target], evidence=learned_evidence)
        learned_predictions.append(1 if result.values[1] > THRESHOLD else 0)
    except Exception:
        learned_predictions.append(0)

print("\n--- Expert Model (VE) ---")
print(f"Accuracy: {accuracy_score(test_data[target].values, expert_predictions):.4f}")
print(classification_report(test_data[target].values, expert_predictions,
                             target_names=['No ICU', 'ICU'], zero_division=0))
expert_cm = confusion_matrix(test_data[target].values, expert_predictions)
print(f"Confusion matrix:\n{expert_cm}")
print(f"TN={expert_cm[0,0]}  FP={expert_cm[0,1]}  FN={expert_cm[1,0]}  TP={expert_cm[1,1]}")

print("\n--- Learned Model (VE) ---")
print(f"Accuracy: {accuracy_score(test_data[target].values, learned_predictions):.4f}")
print(classification_report(test_data[target].values, learned_predictions,
                             target_names=['No ICU', 'ICU'], zero_division=0))
learned_cm = confusion_matrix(test_data[target].values, learned_predictions)
print(f"Confusion matrix:\n{learned_cm}")
print(f"TN={learned_cm[0,0]}  FP={learned_cm[0,1]}  FN={learned_cm[1,0]}  TP={learned_cm[1,1]}")

# -- example predictions -----------------------------------------------
def predict_patient(label, patient_row, inference_engine):
    evidence_dict = {col: patient_row[col] for col in selected_variables}
    print(f"\n{label}: {evidence_dict}")
    try:
        result = inference_engine.query(variables=[target], evidence=evidence_dict)
        print(f"  P(No ICU)={result.values[0]:.4f}  P(ICU)={result.values[1]:.4f}")
    except Exception as e:
        print(f"  Failed: {e}")

icu_patients     = test_data[test_data[target] == 1]
non_icu_patients = test_data[test_data[target] == 0]
if len(icu_patients) > 0:
    predict_patient("ICU patient", icu_patients.iloc[0], expert_inference)
if len(non_icu_patients) > 0:
    predict_patient("Non-ICU patient", non_icu_patients.iloc[0], expert_inference)

# -- approximate inference ---------------------------------------------
# all ICU patients + 50 non-ICU to keep runtime manageable
sample_test = pd.concat([
    test_data[test_data[target] == 1],
    test_data[test_data[target] == 0].sample(50, random_state=42)
]).reset_index(drop=True)
print(f"\nApprox subset: {len(sample_test)} patients")

N_SAMPLES = 500


def likelihood_weighting(model, evidence, target_var, n_samples=500):
    """
    Traverses nodes in topological order. Evidence nodes are clamped to their
    observed values and the sample weight is multiplied by P(node=observed|parents).
    Non-evidence nodes are sampled normally. P(target=1) is estimated as the
    weighted fraction across all samples.
    """
    G = nx.DiGraph(model.edges())
    for node in model.nodes():
        G.add_node(node)
    topo_order = list(nx.topological_sort(G))

    total_weight = icu_weight = 0.0

    for _ in range(n_samples):
        sample = {}
        weight = 1.0
        for node in topo_order:
            cpd         = model.get_cpds(node)
            state_names = [str(s) for s in cpd.state_names[node]]
            parents     = cpd.variables[1:]

            if len(parents) == 0:
                probs = cpd.values.flatten().astype(float)
            else:
                col    = 0
                stride = 1
                for p in reversed(parents):
                    p_states = [str(s) for s in cpd.state_names[p]]
                    p_val    = str(sample.get(p, p_states[0]))
                    idx      = p_states.index(p_val) if p_val in p_states else 0
                    col     += idx * stride
                    stride  *= len(p_states)
                probs = cpd.values.reshape(cpd.values.shape[0], -1)[:, col].flatten().astype(float)

            if probs.sum() > 0:
                probs /= probs.sum()

            if node in evidence:
                obs          = str(evidence[node])
                obs_idx      = state_names.index(obs) if obs in state_names else 0
                weight      *= probs[obs_idx]
                sample[node] = obs
            else:
                sample[node] = state_names[np.random.choice(len(state_names), p=probs)]

        total_weight += weight
        if str(sample.get(target_var, '0')) == '1':
            icu_weight += weight

    return (icu_weight / total_weight) if total_weight > 0 else 0.0


def rejection_sampling(model, evidence, target_var, n_samples=500):
    """
    Samples from the joint prior and rejects anything inconsistent with the
    observed evidence. P(target=1) comes from the accepted samples only.
    Inefficient when evidence is rare, which is the case here.
    """
    prior_samples = model.simulate(n_samples=n_samples * 100, show_progress=False)
    mask = pd.Series([True] * len(prior_samples), index=prior_samples.index)
    for var, val in evidence.items():
        mask &= (prior_samples[var].astype(str) == str(val))
    accepted = prior_samples[mask]
    if len(accepted) == 0:
        return 0.0, 0
    return float((accepted[target_var] == 1).mean()), len(accepted)


def prior_sampling(model, target_var, n_samples=500):
    """Marginal P(target=1) with no evidence - same value for every patient."""
    samples = model.simulate(n_samples=n_samples, show_progress=False)
    return float((samples[target_var] == 1).mean())


def gibbs_sampling(model, evidence, target_var, n_samples=500, burn_in=50):
    """
    Iteratively resamples each non-evidence node from P(node | markov_blanket)
    with evidence variables kept fixed. First burn_in iterations are discarded.
    Samples are not thinned so some autocorrelation remains.
    """
    G = nx.DiGraph(model.edges())
    for node in model.nodes():
        G.add_node(node)

    state_names  = {node: [str(s) for s in model.get_cpds(node).state_names[node]]
                    for node in model.nodes()}
    non_evidence = [n for n in model.nodes() if n not in evidence]

    current = {var: str(evidence[var]) for var in evidence}
    for var in non_evidence:
        current[var] = np.random.choice(state_names[var])

    icu_count = total = 0

    for i in range(n_samples + burn_in):
        for var in non_evidence:
            cpd     = model.get_cpds(var)
            parents = cpd.variables[1:]

            if len(parents) == 0:
                probs = cpd.values.flatten().astype(float)
            else:
                col    = 0
                stride = 1
                for p in reversed(parents):
                    p_states = [str(s) for s in cpd.state_names[p]]
                    p_val    = str(current.get(p, p_states[0]))
                    idx      = p_states.index(p_val) if p_val in p_states else 0
                    col     += idx * stride
                    stride  *= len(p_states)
                probs = cpd.values.reshape(cpd.values.shape[0], -1)[:, col].flatten().astype(float)

            if probs.sum() > 0:
                probs /= probs.sum()
            current[var] = np.random.choice(state_names[var], p=probs)

        if i >= burn_in:
            total += 1
            if str(current.get(target_var, '0')) == '1':
                icu_count += 1

    return icu_count / total if total > 0 else 0.0


# likelihood weighting
lw_predictions, lw_probs = [], []
for _, row in sample_test.iterrows():
    evidence = {col: row[col] for col in selected_variables}
    try:
        prob = likelihood_weighting(expert_model, evidence, target, n_samples=N_SAMPLES)
        lw_probs.append(prob)
        lw_predictions.append(1 if prob > THRESHOLD else 0)
    except Exception:
        lw_probs.append(0.0); lw_predictions.append(0)

print("\n--- Likelihood Weighting ---")
print(f"Accuracy: {accuracy_score(sample_test[target].values, lw_predictions):.4f}")
print(classification_report(sample_test[target].values, lw_predictions,
                             target_names=['No ICU', 'ICU'], zero_division=0))
print(f"Confusion matrix:\n{confusion_matrix(sample_test[target].values, lw_predictions)}")

# rejection sampling
rs_predictions, rs_probs = [], []
for _, row in sample_test.iterrows():
    evidence = {col: row[col] for col in selected_variables}
    try:
        prob, _ = rejection_sampling(expert_model, evidence, target, n_samples=N_SAMPLES)
        rs_probs.append(prob)
        rs_predictions.append(1 if prob > THRESHOLD else 0)
    except Exception:
        rs_probs.append(0.0); rs_predictions.append(0)

print("\n--- Rejection Sampling ---")
print(f"Accuracy: {accuracy_score(sample_test[target].values, rs_predictions):.4f}")
print(classification_report(sample_test[target].values, rs_predictions,
                             target_names=['No ICU', 'ICU'], zero_division=0))
print(f"Confusion matrix:\n{confusion_matrix(sample_test[target].values, rs_predictions)}")

# prior sampling - no patient-specific evidence, baseline reference only
prior_prob = prior_sampling(expert_model, target, n_samples=5000)
print(f"\n--- Prior Sampling ---")
print(f"P(ICU=1): {prior_prob:.6f}  |  dataset rate: {bayesian_data[target].mean():.6f}")

# gibbs sampling
gibbs_predictions, gibbs_probs = [], []
for _, row in sample_test.iterrows():
    evidence = {col: row[col] for col in selected_variables}
    try:
        prob = gibbs_sampling(expert_model, evidence, target, n_samples=N_SAMPLES, burn_in=50)
        gibbs_probs.append(prob)
        gibbs_predictions.append(1 if prob > THRESHOLD else 0)
    except Exception:
        gibbs_probs.append(0.0); gibbs_predictions.append(0)

print("\n--- Gibbs Sampling ---")
print(f"Accuracy: {accuracy_score(sample_test[target].values, gibbs_predictions):.4f}")
print(classification_report(sample_test[target].values, gibbs_predictions,
                             target_names=['No ICU', 'ICU'], zero_division=0))
print(f"Confusion matrix:\n{confusion_matrix(sample_test[target].values, gibbs_predictions)}")

approx_inference = ApproxInference(expert_model)

# -- sample size experiment --------------------------------------------
sample_patient = test_data[test_data[target] == 1].iloc[0]
evidence_dict  = {col: sample_patient[col] for col in selected_variables}

sample_sizes = [50, 100, 250, 500, 1000, 2000]
lw_results, rs_results = [], []

print(f"\nFixed patient: {evidence_dict}")
print(f"\n{'N Samples':<12} {'LW P(ICU)':>12} {'RS P(ICU)':>12}")
print("-" * 38)

for n in sample_sizes:
    try:
        result = approx_inference.query(variables=[target], evidence=evidence_dict,
                                         n_samples=n, show_progress=False)
        lw_p = result.values[1]
    except Exception:
        lw_p = 0.0
    rs_p, _ = rejection_sampling(expert_model, evidence_dict, target, n_samples=n)
    lw_results.append(lw_p)
    rs_results.append(rs_p)
    print(f"{n:<12} {lw_p:>12.4f} {rs_p:>12.4f}")

try:
    ve_exact = expert_inference.query(variables=[target], evidence=evidence_dict).values[1]
    print(f"\nExact VE: {ve_exact:.4f}")
except Exception:
    ve_exact = None

plt.figure(figsize=(10, 5))
plt.plot(sample_sizes, lw_results, marker='o', label='Likelihood Weighting')
plt.plot(sample_sizes, rs_results, marker='s', label='Rejection Sampling')
if ve_exact:
    plt.axhline(y=ve_exact, color='red', linestyle='--', label=f'Exact VE = {ve_exact:.4f}')
plt.xlabel('Number of Samples')
plt.ylabel('P(ICU = 1)')
plt.title('Approximate Inference Convergence')
plt.legend(); plt.grid(True, alpha=0.3); plt.tight_layout()
plt.savefig('sample_size_experiment.png', dpi=150, bbox_inches='tight')
plt.show()

# -- method comparison -------------------------------------------------
print(f"\n--- Exact inference (full test set, n={len(test_data)}) ---")
print(f"{'Method':<35} {'Accuracy':>10} {'ICU Recall':>12} {'ICU Precision':>15}")
print("-" * 75)
for label, preds in [("Expert (VE)", expert_predictions), ("Learned (VE)", learned_predictions)]:
    acc = accuracy_score(test_data[target].values, preds)
    rec = recall_score(test_data[target].values, preds, zero_division=0)
    pre = precision_score(test_data[target].values, preds, zero_division=0)
    print(f"{label:<35} {acc:>10.4f} {rec:>12.4f} {pre:>15.4f}")

print(f"\n--- Approximate inference (subset, n={len(sample_test)}) ---")
print(f"{'Method':<35} {'Accuracy':>10} {'ICU Recall':>12} {'ICU Precision':>15}")
print("-" * 75)
for label, preds in [
    ("Likelihood Weighting", lw_predictions),
    ("Rejection Sampling",   rs_predictions),
    ("Gibbs Sampling",       gibbs_predictions),
]:
    acc = accuracy_score(sample_test[target].values, preds)
    rec = recall_score(sample_test[target].values, preds, zero_division=0)
    pre = precision_score(sample_test[target].values, preds, zero_division=0)
    print(f"{label:<35} {acc:>10.4f} {rec:>12.4f} {pre:>15.4f}")

# -- CPTs --------------------------------------------------------------
for node in [target, 'NLR_Cat', 'CRP_Cat', 'Lymphocytes_Cat']:
    print(f"\nCPT: {node}")
    print(expert_model.get_cpds(node))

# -- network diagrams --------------------------------------------------
fig, axes = plt.subplots(1, 2, figsize=(18, 8))

def draw_network(model, ax, title):
    G   = nx.DiGraph(model.edges())
    pos = nx.spring_layout(G, seed=42, k=2)
    colours = ['#E74C3C' if node == target else '#3498DB' for node in G.nodes()]
    nx.draw_networkx_nodes(G, pos, ax=ax, node_color=colours, node_size=1500, alpha=0.9)
    nx.draw_networkx_edges(G, pos, ax=ax, edge_color='#2C3E50',
                           arrows=True, arrowsize=20, connectionstyle='arc3,rad=0.1')
    labels = {n: n.replace('_Cat', '').replace(
        'Patient addmited to intensive care unit (1=yes, 0=no)', 'ICU')
              for n in G.nodes()}
    nx.draw_networkx_labels(G, pos, labels, ax=ax, font_size=8,
                            font_color='white', font_weight='bold')
    ax.set_title(title, fontsize=13, fontweight='bold', pad=15)
    ax.axis('off')
    ax.legend(handles=[
        mpatches.Patch(color='#E74C3C', label='Target (ICU)'),
        mpatches.Patch(color='#3498DB', label='Feature node'),
    ], loc='lower left', fontsize=9)

draw_network(expert_model,  axes[0], 'Expert-Guided Structure')
draw_network(learned_model, axes[1], 'Hill Climb (BIC, max_indegree=3)')
plt.suptitle('Bayesian Network Structures - COVID-19 ICU Prediction',
             fontsize=15, fontweight='bold', y=1.02)
plt.tight_layout()
plt.savefig('bayesian_network_comparison.png', dpi=150, bbox_inches='tight')
plt.show()

# -- test queries Q1-Q3 ------------------------------------------------
Q1_evidence = {"Age_Cat": "Elderly", "CRP_Cat": "High"}
Q2_evidence = {"NLR_Cat": "High", "Lymphocytes_Cat": "Low", "Neutrophils_Cat": "High"}
Q3_evidence = {"Age_Cat": "Elderly", "NLR_Cat": "High", "CRP_Cat": "High",
               "Platelets_Cat": "Low", "Monocytes_Cat": "Low"}
QUERIES = {"Q1": Q1_evidence, "Q2": Q2_evidence, "Q3": Q3_evidence}

SAMPLE_SIZES = [50, 100, 250, 500, 1000, 2000]
N_RUNS = 10
rows = []

for qname, ev in QUERIES.items():
    ve = float(expert_inference.query(variables=[target], evidence=ev).values[1])
    for n in SAMPLE_SIZES:
        lw_vals = [likelihood_weighting(expert_model, ev, target, n_samples=n) for _ in range(N_RUNS)]
        rs_outs = [rejection_sampling(expert_model, ev, target, n_samples=n) for _ in range(N_RUNS)]
        gb_vals = [gibbs_sampling(expert_model, ev, target, n_samples=n, burn_in=50) for _ in range(N_RUNS)]
        rows.append({
            "Query": qname, "N": n, "VE": ve,
            "LW_mean": float(np.mean(lw_vals)),       "LW_std": float(np.std(lw_vals)),
            "RS_mean": float(np.mean([p for p,_ in rs_outs])),
            "RS_std":  float(np.std([p for p,_ in rs_outs])),
            "RS_accepted_mean": float(np.mean([a for _,a in rs_outs])),
            "Gibbs_mean": float(np.mean(gb_vals)),    "Gibbs_std": float(np.std(gb_vals)),
        })

results_df = pd.DataFrame(rows)
results_df.to_csv("q1_q2_q3_sampling_results.csv", index=False)
print("Saved q1_q2_q3_sampling_results.csv")

N_SAMPLES = 500
print("\n--- Q1-Q3 at N=500 ---")
for qname, ev in QUERIES.items():
    ve  = float(expert_inference.query(variables=[target], evidence=ev).values[1])
    lw  = likelihood_weighting(expert_model, ev, target, n_samples=N_SAMPLES)
    rs, accepted = rejection_sampling(expert_model, ev, target, n_samples=N_SAMPLES)
    gb  = gibbs_sampling(expert_model, ev, target, n_samples=N_SAMPLES, burn_in=50)
    print(f"\n{qname}: {ev}")
    print(f"  VE={ve:.4f}  LW={lw:.4f}  RS={rs:.4f} (accepted={accepted})  Gibbs={gb:.4f}")

for qname in QUERIES:
    sub = results_df[results_df["Query"] == qname].sort_values("N")
    plt.figure(figsize=(8, 4))
    plt.plot(sub["N"], sub["LW_mean"],    marker="o", label="LW mean")
    plt.plot(sub["N"], sub["RS_mean"],    marker="s", label="RS mean")
    plt.plot(sub["N"], sub["Gibbs_mean"], marker="^", label="Gibbs mean")
    plt.axhline(y=float(sub["VE"].iloc[0]), color="red", linestyle="--", label="VE exact")
    plt.xscale("log")
    plt.xlabel("Number of samples (log scale)")
    plt.ylabel("P(ICU=1)")
    plt.title(f"{qname}: convergence vs sample size")
    plt.grid(True, alpha=0.3); plt.legend(); plt.tight_layout()
    plt.savefig(f"{qname}_convergence.png", dpi=150, bbox_inches="tight")
    plt.show()

# -- CPT export --------------------------------------------------------
def _states_for(var, card, state_names):
    states = state_names.get(var) if isinstance(state_names, dict) else None
    return list(states) if states and len(states) == int(card) else list(range(int(card)))

def cpd_to_long_df(cpd):
    variables      = list(cpd.variables)
    cards          = list(map(int, list(cpd.cardinality)))
    child          = variables[0]
    evidence       = variables[1:]
    evidence_cards = cards[1:]

    state_names  = getattr(cpd, "state_names", {}) or {}
    child_states = _states_for(child, cards[0], state_names)
    ev_states    = [_states_for(ev, c, state_names) for ev, c in zip(evidence, evidence_cards)]

    values_2d = np.asarray(cpd.get_values())
    if values_2d.ndim == 1:
        values_2d = values_2d.reshape(cards[0], 1)

    parent_configs = list(product(*ev_states)) if evidence else [()]
    if len(parent_configs) != values_2d.shape[1]:
        parent_configs = [(f"col_{i}",) for i in range(values_2d.shape[1])]
        evidence = ["parent_config"]

    rows_out = []
    for col_idx, cfg in enumerate(parent_configs):
        base = {ev: cfg[i] for i, ev in enumerate(evidence)}
        for row_idx, cs in enumerate(child_states):
            rec = dict(base)
            rec[child] = cs
            rec["probability"] = float(values_2d[row_idx, col_idx])
            rows_out.append(rec)
    return pd.DataFrame(rows_out)

def cpd_to_pivot_df(cpd):
    long_df       = cpd_to_long_df(cpd)
    child         = list(cpd.variables)[0]
    evidence_cols = [c for c in long_df.columns if c not in [child, "probability"]]
    if not evidence_cols:
        return long_df.set_index(child)[["probability"]]
    return long_df.pivot(index=child, columns=evidence_cols, values="probability")

def export_cpds(model, out_dir, model_tag):
    os.makedirs(out_dir, exist_ok=True)
    all_long = []
    for cpd in model.get_cpds():
        child   = list(cpd.variables)[0]
        long_df = cpd_to_long_df(cpd)
        long_df.insert(0, "variable", child)
        all_long.append(long_df)
        long_df.to_csv(os.path.join(out_dir, f"{model_tag}__{child}__CPD_LONG.csv"), index=False)
        cpd_to_pivot_df(cpd).to_csv(os.path.join(out_dir, f"{model_tag}__{child}__CPD_PIVOT.csv"))
    pd.concat(all_long, ignore_index=True).to_csv(
        os.path.join(out_dir, f"{model_tag}__ALL_CPDS_LONG.csv"), index=False)

export_cpds(expert_model,  "cpt_tables_expert",  "expert")
export_cpds(learned_model, "cpt_tables_learned", "learned")

for node in ["CRP_Cat", "NLR_Cat"]:
    print(f"\nCPT pivot (expert) - {node}:")
    print(cpd_to_pivot_df(expert_model.get_cpds(node)))

print("\nCPT pivot (learned) - Lymphocytes_Cat:")
print(cpd_to_pivot_df(learned_model.get_cpds("Lymphocytes_Cat")))
