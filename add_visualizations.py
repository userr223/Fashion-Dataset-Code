"""
Script to add comprehensive visualizations to ml_pipeline.py

This script adds visualization calls at strategic points in the ML pipeline.
"""

import re

# Read the original file
with open('ml_pipeline.py', 'r', encoding='utf-8') as f:
    content = f.read()

# 1. Add import statement after joblib import
import_section = """import joblib

try:
    from xgboost import XGBClassifier
except Exception:
    XGBClassifier = None"""

new_import_section = """import joblib

try:
    from xgboost import XGBClassifier
except Exception:
    XGBClassifier = None

# Import visualization module
import visualization as viz"""

content = content.replace(import_section, new_import_section)

# 2. Add VIZ_DIR after OUT_DIR
config_old = """OUT_DIR = Path('ml_pipeline_outputs')
OUT_DIR.mkdir(parents=True, exist_ok=True)
RANDOM_STATE = 42"""

config_new = """OUT_DIR = Path('ml_pipeline_outputs')
OUT_DIR.mkdir(parents=True, exist_ok=True)
VIZ_DIR = OUT_DIR / 'visualizations'
VIZ_DIR.mkdir(parents=True, exist_ok=True)
RANDOM_STATE = 42"""

content = content.replace(config_old, config_new)

# 3. Add target distribution visualization after EDA
eda_old = """print('\\n--- Nulls per column ---')
print(df.isna().sum())"""

eda_new = """print('\\n--- Nulls per column ---')
print(df.isna().sum())

# Visualize target distribution
print('\\nCreating target distribution visualization...')
viz.plot_target_distribution(df[TARGET_CLASS], 
                            title='Purchase History Distribution',
                            save_path=VIZ_DIR / 'target_distribution.png')
plt.close()"""

content = content.replace(eda_old, eda_new)

# 4. Add numeric distributions and correlation after feature selection
feat_sel_old = """print('\\nNumeric features:', numeric_features)
print('Categorical features:', categorical_features)"""

feat_sel_new = """print('\\nNumeric features:', numeric_features)
print('Categorical features:', categorical_features)

# Visualize numeric feature distributions
print('\\nCreating numeric feature distribution visualizations...')
viz.plot_numeric_distributions(df, numeric_features,
                              title='Numeric Feature Distributions',
                              save_path=VIZ_DIR / 'numeric_distributions.png')
plt.close()

# Visualize correlation heatmap
print('\\nCreating correlation heatmap...')
viz.plot_correlation_heatmap(df, numeric_features,
                            title='Numeric Feature Correlations',
                            save_path=VIZ_DIR / 'correlation_heatmap.png')
plt.close()"""

content = content.replace(feat_sel_old, feat_sel_new)

# 5. Add feature importance visualization
feat_imp_old = """        print('\\nTop 20 feature importances:')
        print(feat_imp.head(20))
        feat_imp.to_csv(OUT_DIR / 'rf_feature_importances.csv')"""

feat_imp_new = """        print('\\nTop 20 feature importances:')
        print(feat_imp.head(20))
        feat_imp.to_csv(OUT_DIR / 'rf_feature_importances.csv')
        
        # Visualize feature importances
        print('\\nCreating feature importance visualization...')
        viz.plot_feature_importance(all_feature_names, rf_model.feature_importances_,
                                   title='Random Forest Feature Importance',
                                   top_n=20,
                                   save_path=VIZ_DIR / 'rf_feature_importance.png')
        plt.close()"""

content = content.replace(feat_imp_old, feat_imp_new)

# 6. Add permutation importance visualization
perm_imp_old = """        print('\\nTop 20 permutation importances:')
        print(perm_imp.head(20))
        perm_imp.to_csv(OUT_DIR / 'rf_permutation_importances.csv')"""

perm_imp_new = """        print('\\nTop 20 permutation importances:')
        print(perm_imp.head(20))
        perm_imp.to_csv(OUT_DIR / 'rf_permutation_importances.csv')
        
        # Visualize permutation importances
        print('\\nCreating permutation importance visualization...')
        viz.plot_feature_importance(all_feature_names, res.importances_mean,
                                   title='Random Forest Permutation Importance',
                                   top_n=20,
                                   save_path=VIZ_DIR / 'rf_permutation_importance.png')
        plt.close()"""

content = content.replace(perm_imp_old, perm_imp_new)

# 7. Add XGBoost visualization
xgb_conf_old = """    cm = confusion_matrix(y_test, y_pred_xgb)
    print('Confusion matrix:\\n', cm)
    
    joblib.dump(xgb_clf, OUT_DIR / 'xgb_clf_pipeline.joblib')"""

xgb_conf_new = """    cm = confusion_matrix(y_test, y_pred_xgb)
    print('Confusion matrix:\\n', cm)
    
    # Visualize XGBoost confusion matrix
    print('\\nCreating XGBoost confusion matrix...')
    viz.plot_confusion_matrix(y_test, y_pred_xgb,
                             labels=label_encoder.classes_,
                             title='XGBoost Confusion Matrix',
                             save_path=VIZ_DIR / 'xgb_confusion_matrix.png')
    plt.close()
    
    # Plot ROC curves for XGBoost
    print('\\nCreating XGBoost ROC curves...')
    y_pred_proba_xgb = xgb_clf.predict_proba(X_test)
    viz.plot_roc_curves(y_test_encoded, y_pred_proba_xgb,
                       class_labels=label_encoder.classes_.tolist(),
                       title='XGBoost ROC Curves',
                       save_path=VIZ_DIR / 'xgb_roc_curves.png')
    plt.close()
    
    joblib.dump(xgb_clf, OUT_DIR / 'xgb_clf_pipeline.joblib')"""

content = content.replace(xgb_conf_old, xgb_conf_new)

# 8. Add regression visualization
reg_old = """    from sklearn.metrics import mean_squared_error, r2_score
    print('MSE:', mean_squared_error(yr_test, y_pred_reg))
    print('R2:', r2_score(yr_test, y_pred_reg))
    joblib.dump(rf_reg, OUT_DIR / 'rf_reg_pipeline.joblib')"""

reg_new = """    from sklearn.metrics import mean_squared_error, r2_score
    mse = mean_squared_error(yr_test, y_pred_reg)
    r2 = r2_score(yr_test, y_pred_reg)
    print('MSE:', mse)
    print('R2:', r2)
    
    # Visualize regression results
    print('\\nCreating regression visualization...')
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
    
    joblib.dump(rf_reg, OUT_DIR / 'rf_reg_pipeline.joblib')"""

content = content.replace(reg_old, reg_new)

# 9. Update final evaluation section  
final_old = """# --- Final evaluation of best model ---
evaluate_classification_model(best_model, X_test, y_test, label='RF_GridSearch_Best')"""

final_new = """# --- Final evaluation of best model ---
y_pred_best, cm_best = evaluate_classification_model(best_model, X_test, y_test, label='RF_GridSearch_Best')

# Visualize best model confusion matrix
print('\\nCreating Best RF confusion matrix...')
viz.plot_confusion_matrix(y_test, y_pred_best,
                         labels=label_encoder.classes_,
                         title='Best Random Forest Confusion Matrix',
                         save_path=VIZ_DIR / 'best_rf_confusion_matrix.png')
plt.close()

# Plot ROC curves for best model
print('\\nCreating Best RF ROC curves...')
y_pred_proba_best = best_model.predict_proba(X_test)
viz.plot_roc_curves(y_test_encoded, y_pred_proba_best,
                   class_labels=label_encoder.classes_.tolist(),
                   title='Best Random Forest ROC Curves',
                   save_path=VIZ_DIR / 'best_rf_roc_curves.png')
plt.close()

# Create model comparison visualization
print('\\nCreating model comparison visualization...')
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
plt.close()"""

content = content.replace(final_old, final_new)

# 10. Update final print statement
print_old = """print('\\nPipeline finished. Outputs in', OUT_DIR)
print('Key outputs: rf_clf_pipeline.joblib, rf_best_pipeline.joblib, xgb_clf_pipeline.joblib, label_encoder.joblib')
print('             rf_feature_importances.csv, rf_permutation_importances.csv, model_card.json')"""

print_new = """print('\\n' + '='*80)
print('PIPELINE FINISHED')
print('='*80)
print(f'\\nModel outputs saved to: {OUT_DIR}')
print('Key outputs:')
print('  - rf_clf_pipeline.joblib, rf_best_pipeline.joblib, xgb_clf_pipeline.joblib')
print('  - label_encoder.joblib')
print('  - rf_feature_importances.csv, rf_permutation_importances.csv')
print('  - model_card.json')
print(f'\\nVisualization outputs saved to: {VIZ_DIR}')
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
print('\\nAll visualizations ready for dashboard integration!')
print('='*80)"""

content = content.replace(print_old, print_new)

# Write the modified content
with open('ml_pipeline.py.new', 'w', encoding='utf-8') as f:
    f.write(content)

print("Successfully created ml_pipeline.py.new with visualization enhancements!")
print("Review the file and rename it to ml_pipeline.py when ready.")
