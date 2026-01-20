"""
Thorough ML pipeline for the synthetic e-commerce dataset
- Loads /mnt/data/synthetic_dataset.csv (generated earlier)
- Performs EDA prints and simple plots (matplotlib)
- Preprocesses data: imputes, encodes, scales
- Feature engineering: size ratios, text->scores already present
- Trains baseline models:
    * RandomForestClassifier (for Purchase_History multiclass)
    * XGBoostClassifier (for Purchase_History)
    * RandomForestRegressor (for Purchase_Probability regression)
- Performs GridSearchCV for small hyperparameter search
- Evaluates: classification report, confusion matrix, ROC AUC (when applicable), feature importances
- Saves models and artifacts to /mnt/data/

Run: python thorough_ml_pipeline.py

Requirements:
- pandas, numpy, scikit-learn, xgboost, matplotlib, joblib

"""

import os
from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split, GridSearchCV, cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler, OneHotEncoder, OrdinalEncoder, LabelEncoder
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score, f1_score, precision_score, recall_score
from sklearn.metrics import roc_auc_score, roc_curve, auc
from sklearn.inspection import permutation_importance
import joblib

try:
    from xgboost import XGBClassifier
except Exception:
    XGBClassifier = None

# Import visualization module
import visualization as viz

# --- Config ---
DATA_PATH = Path('synthetic_dataset.csv')
OUT_DIR = Path('ml_pipeline_outputs')
OUT_DIR.mkdir(parents=True, exist_ok=True)
VIZ_DIR = OUT_DIR / 'visualizations'
VIZ_DIR.mkdir(parents=True, exist_ok=True)
RANDOM_STATE = 42
TARGET_CLASS = 'Purchase_History'   # multiclass: Above Average, Average, Low
TARGET_BINARY = 'Purchase_Flag'     # binary target for purchase event
TARGET_PROB = 'Purchase_Probability' # regression target

# --- Load ---
print('Loading dataset from', DATA_PATH)
df = pd.read_csv(DATA_PATH)
print('Rows, cols:', df.shape)

# --- Quick EDA ---
print('\n--- Target distribution (Purchase_History) ---')
print(df[TARGET_CLASS].value_counts(normalize=True))
print('\n--- Nulls per column ---')
print(df.isna().sum())

# Visualize target distribution
print('\nCreating target distribution visualization...')
viz.plot_target_distribution(df[TARGET_CLASS], 
                            title='Purchase History Distribution',
                            save_path=VIZ_DIR / 'target_distribution.png')
plt.close()

# Drop columns we won't use or that leak future info
# We will NOT use Product_Name (high cardinality, product id-like) or User_ID (for modeling, unless building per-user models)
# But we'll keep User features to provide personalization signals
DROP_COLS = ['Product_Name']
df = df.drop(columns=[c for c in DROP_COLS if c in df.columns])

# --- Feature selection ---
# Numeric features
numeric_features = [
    'Price', 'Rating', 'Review_Count', 'Description_Score', 'Total_Sizes',
    'Available_Sizes_Count', 'Size_Availability_Ratio', 'User_Age',
    'User_Past_Purchases', 'User_Clicks', 'User_Session_Time_s', 'Impressions'
]
numeric_features = [c for c in numeric_features if c in df.columns]

# Categorical features (low to medium cardinality)
categorical_features = [
    'Brand', 'Category', 'Style_Attributes', 'Color', 'Season',
    'Time_Period_Highest_Purchase', 'Customer_Reviews', 'Social_Media_Comments',
    'feedback', 'Fashion_Magazines', 'Fashion_Influencers', 'User_Gender'
]
categorical_features = [c for c in categorical_features if c in df.columns]

print('\nNumeric features:', numeric_features)
print('Categorical features:', categorical_features)

# Visualize numeric feature distributions
print('\nCreating numeric feature distribution visualizations...')
viz.plot_numeric_distributions(df, numeric_features,
                              title='Numeric Feature Distributions',
                              save_path=VIZ_DIR / 'numeric_distributions.png')
plt.close()

# Visualize correlation heatmap
print('\nCreating correlation heatmap...')
viz.plot_correlation_heatmap(df, numeric_features,
                            title='Numeric Feature Correlations',
                            save_path=VIZ_DIR / 'correlation_heatmap.png')
plt.close()

# Target for classification
y = df[TARGET_CLASS]
X = df[numeric_features + categorical_features]

# --- Encode target labels for XGBoost compatibility ---
label_encoder = LabelEncoder()
y_encoded = label_encoder.fit_transform(y)
print('\nLabel mapping:', dict(zip(label_encoder.classes_, label_encoder.transform(label_encoder.classes_))))

# --- Train/test split ---
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=RANDOM_STATE
)

# Also create encoded versions for XGBoost
y_train_encoded = label_encoder.transform(y_train)
y_test_encoded = label_encoder.transform(y_test)

# --- Preprocessing pipelines ---
numeric_transformer = Pipeline(steps=[
    ('imputer', SimpleImputer(strategy='median')),
    ('scaler', StandardScaler())
])

# For categorical: use OneHot for low-cardinal, Ordinal for others. Here we use OneHot with handle_unknown.
# Fixed: Changed sparse=False to sparse_output=False for scikit-learn >= 1.2
categorical_transformer = Pipeline(steps=[
    ('imputer', SimpleImputer(strategy='constant', fill_value='Missing')),
    ('onehot', OneHotEncoder(handle_unknown='ignore', sparse_output=False))
])

preprocessor = ColumnTransformer(transformers=[
    ('num', numeric_transformer, numeric_features),
    ('cat', categorical_transformer, categorical_features)
])

# --- Helper: evaluation function ---
def evaluate_classification_model(model, X_test, y_test, label='model'):
    y_pred = model.predict(X_test)
    print(f"\n--- Evaluation: {label} ---")
    print('Accuracy:', accuracy_score(y_test, y_pred))
    print('F1 macro:', f1_score(y_test, y_pred, average='macro'))
    print('Precision macro:', precision_score(y_test, y_pred, average='macro'))
    print('Recall macro:', recall_score(y_test, y_pred, average='macro'))
    print('\nClassification report:\n', classification_report(y_test, y_pred))
    cm = confusion_matrix(y_test, y_pred)
    print('Confusion matrix:\n', cm)
    return y_pred, cm

# --- Baseline: Random Forest Classifier pipeline ---
rf_clf = Pipeline(steps=[
    ('preprocessor', preprocessor),
    ('clf', RandomForestClassifier(n_estimators=15, random_state=RANDOM_STATE, n_jobs=-1, class_weight='balanced'))
])

print('\nTraining Random Forest baseline...')
rf_clf.fit(X_train, y_train)

y_pred_rf, cm_rf = evaluate_classification_model(rf_clf, X_test, y_test, label='RandomForest')

# Visualize Random Forest confusion matrix
print('\nCreating Random Forest confusion matrix...')
viz.plot_confusion_matrix(y_test, y_pred_rf, 
                         labels=label_encoder.classes_,
                         title='Random Forest Confusion Matrix',
                         save_path=VIZ_DIR / 'rf_confusion_matrix.png')
plt.close()

# Plot ROC curves for Random Forest
print('\nCreating Random Forest ROC curves...')
y_pred_proba_rf = rf_clf.predict_proba(X_test)
viz.plot_roc_curves(y_test_encoded, y_pred_proba_rf,
                   class_labels=label_encoder.classes_.tolist(),
                   title='Random Forest ROC Curves',
                   save_path=VIZ_DIR / 'rf_roc_curves.png')
plt.close()

# Feature importances from Random Forest
print('\nComputing feature importances from Random Forest...')

try:
    # Get the trained classifier from the pipeline
    rf_model = rf_clf.named_steps['clf']
    
    # Get feature names after transformation
    # First fit the preprocessor to get the correct feature names
    rf_clf.named_steps['preprocessor'].fit(X_train)
    
    # Get numeric feature names (unchanged)
    num_feature_names = numeric_features
    
    # Get categorical feature names after one-hot encoding
    cat_transformer = rf_clf.named_steps['preprocessor'].named_transformers_['cat']
    onehot_encoder = cat_transformer.named_steps['onehot']
    cat_feature_names = onehot_encoder.get_feature_names_out(categorical_features).tolist()
    
    # Combine all feature names
    all_feature_names = num_feature_names + cat_feature_names
    
    print(f'\nTotal features after transformation: {len(all_feature_names)}')
    print(f'Feature importances shape: {len(rf_model.feature_importances_)}')
    
    # Verify lengths match
    if len(all_feature_names) == len(rf_model.feature_importances_):
        # Get feature importances from the model
        feat_imp = pd.Series(rf_model.feature_importances_, index=all_feature_names).sort_values(ascending=False)
        print('\nTop 20 feature importances:')
        print(feat_imp.head(20))
        feat_imp.to_csv(OUT_DIR / 'rf_feature_importances.csv')
        
        # Visualize feature importances
        print('\nCreating feature importance visualization...')
        viz.plot_feature_importance(all_feature_names, rf_model.feature_importances_,
                                   title='Random Forest Feature Importance',
                                   top_n=20,
                                   save_path=VIZ_DIR / 'rf_feature_importance.png')
        plt.close()
        
        # Compute permutation importances
        print('\nComputing permutation importances (may take time)...')
        res = permutation_importance(rf_clf, X_test, y_test, n_repeats=10, random_state=RANDOM_STATE, n_jobs=-1)
        perm_imp = pd.Series(res.importances_mean, index=all_feature_names).sort_values(ascending=False)
        print('\nTop 20 permutation importances:')
        print(perm_imp.head(20))
        perm_imp.to_csv(OUT_DIR / 'rf_permutation_importances.csv')
        
        # Visualize permutation importances
        print('\nCreating permutation importance visualization...')
        viz.plot_feature_importance(all_feature_names, res.importances_mean,
                                   title='Random Forest Permutation Importance',
                                   top_n=20,
                                   save_path=VIZ_DIR / 'rf_permutation_importance.png')
        plt.close()
    else:
        print(f'Warning: Feature name count ({len(all_feature_names)}) does not match importance count ({len(rf_model.feature_importances_)})')
        # Save without names
        feat_imp = pd.Series(rf_model.feature_importances_).sort_values(ascending=False)
        print('\nTop 20 feature importances (by index):')
        print(feat_imp.head(20))
        feat_imp.to_csv(OUT_DIR / 'rf_feature_importances_no_names.csv')
    
except Exception as e:
    print(f'\nError computing feature importances: {e}')
    import traceback
    traceback.print_exc()
    print('Skipping feature importance calculation...')

# Save model
joblib.dump(rf_clf, OUT_DIR / 'rf_clf_pipeline.joblib')
print('\nSaved RF pipeline to', OUT_DIR / 'rf_clf_pipeline.joblib')

# Save label encoder for future use
joblib.dump(label_encoder, OUT_DIR / 'label_encoder.joblib')
print('Saved label encoder to', OUT_DIR / 'label_encoder.joblib')

# --- Try XGBoost (if available) ---
if XGBClassifier is not None:
    # XGBoost requires numeric labels
    xgb_clf = Pipeline(steps=[
        ('preprocessor', preprocessor),
        ('clf', XGBClassifier(use_label_encoder=False, eval_metric='mlogloss', random_state=RANDOM_STATE, tree_method='auto'))
    ])
    print('\nTraining XGBoost baseline...')
    # Fit with encoded labels
    xgb_clf.fit(X_train, y_train_encoded)
    
    # Predict and decode back to original labels for evaluation
    y_pred_xgb_encoded = xgb_clf.predict(X_test)
    y_pred_xgb = label_encoder.inverse_transform(y_pred_xgb_encoded)
    
    print(f"\n--- Evaluation: XGBoost ---")
    print('Accuracy:', accuracy_score(y_test, y_pred_xgb))
    print('F1 macro:', f1_score(y_test, y_pred_xgb, average='macro'))
    print('Precision macro:', precision_score(y_test, y_pred_xgb, average='macro'))
    print('Recall macro:', recall_score(y_test, y_pred_xgb, average='macro'))
    print('\nClassification report:\n', classification_report(y_test, y_pred_xgb))
    cm = confusion_matrix(y_test, y_pred_xgb)
    print('Confusion matrix:\n', cm)
    
    # Visualize XGBoost confusion matrix
    print('\nCreating XGBoost confusion matrix...')
    viz.plot_confusion_matrix(y_test, y_pred_xgb,
                             labels=label_encoder.classes_,
                             title='XGBoost Confusion Matrix',
                             save_path=VIZ_DIR / 'xgb_confusion_matrix.png')
    plt.close()
    
    # Plot ROC curves for XGBoost
    print('\nCreating XGBoost ROC curves...')
    y_pred_proba_xgb = xgb_clf.predict_proba(X_test)
    viz.plot_roc_curves(y_test_encoded, y_pred_proba_xgb,
                       class_labels=label_encoder.classes_.tolist(),
                       title='XGBoost ROC Curves',
                       save_path=VIZ_DIR / 'xgb_roc_curves.png')
    plt.close()
    
    joblib.dump(xgb_clf, OUT_DIR / 'xgb_clf_pipeline.joblib')
    print('Saved XGB pipeline to', OUT_DIR / 'xgb_clf_pipeline.joblib')
else:
    print('\nXGBoost not available in this environment. Skipping XGB training.')

# --- Regression example: predict Purchase_Probability ---
if TARGET_PROB in df.columns:
    print('\nTraining regression model for Purchase_Probability...')
    y_reg = df[TARGET_PROB]
    Xr = df[numeric_features + categorical_features]
    Xr_train, Xr_test, yr_train, yr_test = train_test_split(Xr, y_reg, test_size=0.2, random_state=RANDOM_STATE)
    rf_reg = Pipeline(steps=[
        ('preprocessor', preprocessor),
        ('reg', RandomForestRegressor(n_estimators=200, random_state=RANDOM_STATE, n_jobs=-1))
    ])
    rf_reg.fit(Xr_train, yr_train)
    y_pred_reg = rf_reg.predict(Xr_test)
    from sklearn.metrics import mean_squared_error, r2_score
    mse = mean_squared_error(yr_test, y_pred_reg)
    r2 = r2_score(yr_test, y_pred_reg)
    print('MSE:', mse)
    print('R2:', r2)
    
    # Visualize regression results
    print('\nCreating regression visualization...')
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    
    # Actual vs Predicted
    axes[0].scatter(yr_test, y_pred_reg, alpha=0.5, color=viz.BRAND_COLORS['primary'])
    axes[0].plot([yr_test.min(), yr_test.max()], [yr_test.min(), yr_test.max()], 
                'r--', linewidth=2, label='Perfect Prediction')
    axes[0].set_xlabel('Actual Purchase Probability', fontsize=11)
    axes[0].set_ylabel('Predicted Purchase Probability', fontsize=11)
    axes[0].set_title(f'Actual vs Predicted (R²={r2:.3f})', fontsize=12, fontweight='bold')
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)
    
    # Residuals
    residuals = yr_test - y_pred_reg
    axes[1].hist(residuals, bins=30, color=viz.BRAND_COLORS['secondary'], 
                edgecolor='black', alpha=0.7)
    axes[1].set_xlabel('Residual', fontsize=11)
    axes[1].set_ylabel('Frequency', fontsize=11)
    axes[1].set_title('Residual Distribution', fontsize=12, fontweight='bold')
    axes[1].grid(True, alpha=0.3)
    
    plt.tight_layout()
    plt.savefig(VIZ_DIR / 'regression_results.png', dpi=300, bbox_inches='tight')
    plt.close()
    
    joblib.dump(rf_reg, OUT_DIR / 'rf_reg_pipeline.joblib')
    print('Saved regression pipeline to', OUT_DIR / 'rf_reg_pipeline.joblib')

# --- Hyperparameter tuning example (small grid) for RandomForest ---
print('\nGridSearchCV on RandomForest (small grid) to improve baseline...')
param_grid = {
    'clf__n_estimators': [100, 300],
    'clf__max_depth': [None, 10, 30]
}

grid = GridSearchCV(rf_clf, param_grid, cv=3, scoring='f1_macro', n_jobs=-1, verbose=1)
grid.fit(X_train, y_train)
print('Best params:', grid.best_params_)
print('Best CV score:', grid.best_score_)

best_model = grid.best_estimator_
joblib.dump(best_model, OUT_DIR / 'rf_best_pipeline.joblib')
print('Saved best RF pipeline to', OUT_DIR / 'rf_best_pipeline.joblib')

# --- Final evaluation of best model ---
y_pred_best, cm_best = evaluate_classification_model(best_model, X_test, y_test, label='RF_GridSearch_Best')

# Visualize best model confusion matrix
print('\nCreating Best RF confusion matrix...')
viz.plot_confusion_matrix(y_test, y_pred_best,
                         labels=label_encoder.classes_,
                         title='Best Random Forest Confusion Matrix',
                         save_path=VIZ_DIR / 'best_rf_confusion_matrix.png')
plt.close()

# Plot ROC curves for best model
print('\nCreating Best RF ROC curves...')
y_pred_proba_best = best_model.predict_proba(X_test)
viz.plot_roc_curves(y_test_encoded, y_pred_proba_best,
                   class_labels=label_encoder.classes_.tolist(),
                   title='Best Random Forest ROC Curves',
                   save_path=VIZ_DIR / 'best_rf_roc_curves.png')
plt.close()

# Create model comparison visualization
print('\nCreating model comparison visualization...')
models_to_compare = {
    'Random Forest': {
        'Accuracy': accuracy_score(y_test, y_pred_rf),
        'F1 (macro)': f1_score(y_test, y_pred_rf, average='macro'),
        'Precision': precision_score(y_test, y_pred_rf, average='macro'),
        'Recall': recall_score(y_test, y_pred_rf, average='macro')
    },
    'Best RF': {
        'Accuracy': accuracy_score(y_test, y_pred_best),
        'F1 (macro)': f1_score(y_test, y_pred_best, average='macro'),
        'Precision': precision_score(y_test, y_pred_best, average='macro'),
        'Recall': recall_score(y_test, y_pred_best, average='macro')
    }
}

if XGBClassifier is not None:
    try:
        models_to_compare['XGBoost'] = {
            'Accuracy': accuracy_score(y_test, y_pred_xgb),
            'F1 (macro)': f1_score(y_test, y_pred_xgb, average='macro'),
            'Precision': precision_score(y_test, y_pred_xgb, average='macro'),
            'Recall': recall_score(y_test, y_pred_xgb, average='macro')
        }
    except NameError:
        pass  # XGBoost model wasn't trained successfully

viz.plot_model_comparison(models_to_compare,
                         title='Model Performance Comparison',
                         save_path=VIZ_DIR / 'model_comparison.png')
plt.close()

# Save a small model-card style summary
summary = {
    'n_rows': int(df.shape[0]),
    'features_used': numeric_features + categorical_features,
    'target': TARGET_CLASS,
    'label_mapping': dict(zip(label_encoder.classes_.tolist(), label_encoder.transform(label_encoder.classes_).tolist())),
    'rf_baseline': {
        'n_estimators': 200,
        'class_weight': 'balanced'
    },
    'grid_search_params': param_grid,
    'best_params': grid.best_params_,
    'best_cv_score': float(grid.best_score_)
}
import json
with open(OUT_DIR / 'model_card.json', 'w') as f:
    json.dump(summary, f, indent=2)
print('\nSaved model card to', OUT_DIR / 'model_card.json')

print('\n' + '='*80)
print('PIPELINE FINISHED')
print('='*80)
print(f'\nModel outputs saved to: {OUT_DIR}')
print('Key outputs:')
print('  - rf_clf_pipeline.joblib, rf_best_pipeline.joblib, xgb_clf_pipeline.joblib')
print('  - label_encoder.joblib')
print('  - rf_feature_importances.csv, rf_permutation_importances.csv')
print('  - model_card.json')
print(f'\nVisualization outputs saved to: {VIZ_DIR}')
print('Visualizations created:')
print('  - target_distribution.png')
print('  - numeric_distributions.png')
print('  - correlation_heatmap.png')
print('  - rf_confusion_matrix.png, rf_roc_curves.png')
print('  - rf_feature_importance.png, rf_permutation_importance.png')
if XGBClassifier is not None:
    print('  - xgb_confusion_matrix.png, xgb_roc_curves.png')
print('  - best_rf_confusion_matrix.png, best_rf_roc_curves.png')
print('  - model_comparison.png')
print('  - regression_results.png (if applicable)')
print('\nAll visualizations ready for dashboard integration!')
print('='*80)