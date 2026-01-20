"""
Centralized Visualization Module for Fashion Marketing AI Dashboard

This module provides reusable, modular plotting functions for:
- Model performance visualizations (confusion matrices, ROC curves, feature importance)
- Data distribution visualizations (histograms, correlations, KDE)
- Customer analytics (demographics, engagement, ad effectiveness)

All functions support both static (matplotlib/seaborn) and interactive (plotly) plots.

Design Principles:
- Consistent API across all functions
- Accept DataFrame/arrays as input
- Configurable styling via parameters
- Comprehensive docstrings
- Colorblind-friendly palettes
"""

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
import plotly.graph_objects as go
import plotly.express as px
from plotly.subplots import make_subplots
from typing import Optional, List, Dict, Tuple, Union
from pathlib import Path

# ============================================================================
# COLOR PALETTES & STYLING
# ============================================================================

BRAND_COLORS = {
    'primary': '#6366f1',      # Indigo
    'secondary': '#8b5cf6',    # Purple
    'accent': '#ec4899',       # Pink
    'success': '#10b981',      # Green
    'warning': '#f59e0b',      # Amber
    'danger': '#ef4444',       # Red
    'info': '#3b82f6',         # Blue
    'neutral': '#6b7280'       # Gray
}

# Colorblind-friendly palette (Wong 2011)
COLORBLIND_PALETTE = ['#E69F00', '#56B4E9', '#009E73', '#F0E442', 
                      '#0072B2', '#D55E00', '#CC79A7', '#999999']

# Fashion-themed palette
FASHION_PALETTE = ['#FF6B9D', '#C44569', '#FFC048', '#16A085', 
                   '#4834DF', '#30336B', '#95AFC0', '#E17B77']

def set_plot_style(style: str = 'seaborn-v0_8-darkgrid'):
    """Set consistent plot styling."""
    plt.style.use('default')
    sns.set_palette(COLORBLIND_PALETTE)
    plt.rcParams['figure.facecolor'] = 'white'
    plt.rcParams['axes.facecolor'] = '#f8f9fa'
    plt.rcParams['font.size'] = 10
    plt.rcParams['axes.labelsize'] = 11
    plt.rcParams['axes.titlesize'] = 12
    plt.rcParams['xtick.labelsize'] = 9
    plt.rcParams['ytick.labelsize'] = 9
    plt.rcParams['legend.fontsize'] = 9

# ============================================================================
# MODEL PERFORMANCE VISUALIZATIONS
# ============================================================================

def plot_confusion_matrix(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    labels: Optional[List[str]] = None,
    title: str = 'Confusion Matrix',
    figsize: Tuple[int, int] = (8, 6),
    save_path: Optional[Path] = None,
    interactive: bool = False
) -> Union[plt.Figure, go.Figure]:
    """
    Plot confusion matrix as a heatmap.
    
    Args:
        y_true: True labels
        y_pred: Predicted labels
        labels: Class labels
        title: Plot title
        figsize: Figure size (width, height)
        save_path: Path to save the plot
        interactive: If True, return plotly figure; else matplotlib
        
    Returns:
        Matplotlib or Plotly figure
        
    Example:
        >>> fig = plot_confusion_matrix(y_test, y_pred, labels=['Low', 'Average', 'High'])
    """
    from sklearn.metrics import confusion_matrix
    
    cm = confusion_matrix(y_true, y_pred, labels=labels)
    
    if interactive:
        # Plotly version
        fig = go.Figure(data=go.Heatmap(
            z=cm,
            x=labels if labels else list(range(cm.shape[1])),
            y=labels if labels else list(range(cm.shape[0])),
            colorscale='Blues',
            text=cm,
            texttemplate='%{text}',
            textfont={"size": 14},
            colorbar=dict(title="Count")
        ))
        
        fig.update_layout(
            title=title,
            xaxis_title='Predicted Label',
            yaxis_title='True Label',
            width=figsize[0] * 100,
            height=figsize[1] * 100
        )
        
        if save_path:
            fig.write_html(str(save_path))
        
        return fig
    else:
        # Matplotlib version
        set_plot_style()
        fig, ax = plt.subplots(figsize=figsize)
        
        sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', 
                   xticklabels=labels, yticklabels=labels,
                   cbar_kws={'label': 'Count'}, ax=ax)
        
        ax.set_title(title, fontsize=14, fontweight='bold', pad=20)
        ax.set_xlabel('Predicted Label', fontsize=12)
        ax.set_ylabel('True Label', fontsize=12)
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        
        return fig


def plot_roc_curves(
    y_true: np.ndarray,
    y_pred_proba: np.ndarray,
    class_labels: List[str],
    title: str = 'ROC Curves (One-vs-Rest)',
    figsize: Tuple[int, int] = (10, 8),
    save_path: Optional[Path] = None,
    interactive: bool = False
) -> Union[plt.Figure, go.Figure]:
    """
    Plot ROC curves for multiclass classification (One-vs-Rest).
    
    Args:
        y_true: True labels (integer encoded)
        y_pred_proba: Predicted probabilities for each class (shape: n_samples x n_classes)
        class_labels: List of class names
        title: Plot title
        figsize: Figure size
        save_path: Path to save the plot
        interactive: If True, use plotly
        
    Returns:
        Figure object
    """
    from sklearn.preprocessing import label_binarize
    from sklearn.metrics import roc_curve, auc
    
    # Binarize the labels for One-vs-Rest
    n_classes = len(class_labels)
    y_true_bin = label_binarize(y_true, classes=list(range(n_classes)))
    
    if interactive:
        fig = go.Figure()
        
        for i in range(n_classes):
            fpr, tpr, _ = roc_curve(y_true_bin[:, i], y_pred_proba[:, i])
            roc_auc = auc(fpr, tpr)
            
            fig.add_trace(go.Scatter(
                x=fpr, y=tpr,
                mode='lines',
                name=f'{class_labels[i]} (AUC = {roc_auc:.3f})',
                line=dict(width=2)
            ))
        
        # Add diagonal line
        fig.add_trace(go.Scatter(
            x=[0, 1], y=[0, 1],
            mode='lines',
            name='Random Classifier',
            line=dict(dash='dash', color='gray', width=2)
        ))
        
        fig.update_layout(
            title=title,
            xaxis_title='False Positive Rate',
            yaxis_title='True Positive Rate',
            width=figsize[0] * 100,
            height=figsize[1] * 100,
            hovermode='closest'
        )
        
        if save_path:
            fig.write_html(str(save_path))
        
        return fig
    else:
        set_plot_style()
        fig, ax = plt.subplots(figsize=figsize)
        
        for i in range(n_classes):
            fpr, tpr, _ = roc_curve(y_true_bin[:, i], y_pred_proba[:, i])
            roc_auc = auc(fpr, tpr)
            
            ax.plot(fpr, tpr, linewidth=2, 
                   label=f'{class_labels[i]} (AUC = {roc_auc:.3f})')
        
        # Diagonal line
        ax.plot([0, 1], [0, 1], 'k--', linewidth=2, label='Random Classifier')
        
        ax.set_xlabel('False Positive Rate', fontsize=12)
        ax.set_ylabel('True Positive Rate', fontsize=12)
        ax.set_title(title, fontsize=14, fontweight='bold', pad=20)
        ax.legend(loc='lower right', fontsize=10)
        ax.grid(True, alpha=0.3)
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        
        return fig


def plot_feature_importance(
    feature_names: List[str],
    importances: np.ndarray,
    title: str = 'Feature Importance',
    top_n: int = 20,
    figsize: Tuple[int, int] = (10, 8),
    save_path: Optional[Path] = None,
    interactive: bool = False
) -> Union[plt.Figure, go.Figure]:
    """
    Plot feature importance as horizontal bar chart.
    
    Args:
        feature_names: List of feature names
        importances: Feature importance values
        title: Plot title
        top_n: Number of top features to display
        figsize: Figure size
        save_path: Path to save the plot
        interactive: If True, use plotly
        
    Returns:
        Figure object
    """
    # Create DataFrame and sort
    feat_imp_df = pd.DataFrame({
        'feature': feature_names,
        'importance': importances
    }).sort_values('importance', ascending=False).head(top_n)
    
    if interactive:
        fig = go.Figure(go.Bar(
            x=feat_imp_df['importance'],
            y=feat_imp_df['feature'],
            orientation='h',
            marker=dict(
                color=feat_imp_df['importance'],
                colorscale='Viridis',
                showscale=True
            )
        ))
        
        fig.update_layout(
            title=title,
            xaxis_title='Importance',
            yaxis_title='Feature',
            yaxis={'categoryorder': 'total ascending'},
            width=figsize[0] * 100,
            height=figsize[1] * 100
        )
        
        if save_path:
            fig.write_html(str(save_path))
        
        return fig
    else:
        set_plot_style()
        fig, ax = plt.subplots(figsize=figsize)
        
        colors = plt.cm.viridis(np.linspace(0.3, 0.9, len(feat_imp_df)))
        bars = ax.barh(range(len(feat_imp_df)), feat_imp_df['importance'], color=colors)
        
        ax.set_yticks(range(len(feat_imp_df)))
        ax.set_yticklabels(feat_imp_df['feature'])
        ax.set_xlabel('Importance', fontsize=12)
        ax.set_ylabel('Feature', fontsize=12)
        ax.set_title(title, fontsize=14, fontweight='bold', pad=20)
        ax.invert_yaxis()
        ax.grid(True, axis='x', alpha=0.3)
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        
        return fig


def plot_model_comparison(
    models_metrics: Dict[str, Dict[str, float]],
    title: str = 'Model Performance Comparison',
    figsize: Tuple[int, int] = (12, 6),
    save_path: Optional[Path] = None,
    interactive: bool = False
) -> Union[plt.Figure, go.Figure]:
    """
    Compare multiple models across different metrics.
    
    Args:
        models_metrics: Dict of {model_name: {metric_name: value}}
        title: Plot title
        figsize: Figure size
        save_path: Path to save the plot
        interactive: If True, use plotly
        
    Returns:
        Figure object
        
    Example:
        >>> metrics = {
        ...     'Random Forest': {'Accuracy': 0.85, 'F1': 0.83, 'Precision': 0.84},
        ...     'XGBoost': {'Accuracy': 0.87, 'F1': 0.85, 'Precision': 0.86}
        ... }
        >>> plot_model_comparison(metrics)
    """
    # Convert to DataFrame
    df = pd.DataFrame(models_metrics).T
    
    if interactive:
        fig = go.Figure()
        
        for metric in df.columns:
            fig.add_trace(go.Bar(
                name=metric,
                x=df.index,
                y=df[metric],
                text=df[metric].round(3),
                textposition='auto'
            ))
        
        fig.update_layout(
            title=title,
            xaxis_title='Model',
            yaxis_title='Score',
            barmode='group',
            width=figsize[0] * 100,
            height=figsize[1] * 100
        )
        
        if save_path:
            fig.write_html(str(save_path))
        
        return fig
    else:
        set_plot_style()
        fig, ax = plt.subplots(figsize=figsize)
        
        x = np.arange(len(df.index))
        width = 0.8 / len(df.columns)
        
        for i, metric in enumerate(df.columns):
            offset = width * i - (width * len(df.columns) / 2) + width / 2
            bars = ax.bar(x + offset, df[metric], width, label=metric)
            
            # Add value labels
            for bar in bars:
                height = bar.get_height()
                ax.text(bar.get_x() + bar.get_width() / 2, height,
                       f'{height:.3f}', ha='center', va='bottom', fontsize=8)
        
        ax.set_xlabel('Model', fontsize=12)
        ax.set_ylabel('Score', fontsize=12)
        ax.set_title(title, fontsize=14, fontweight='bold', pad=20)
        ax.set_xticks(x)
        ax.set_xticklabels(df.index, rotation=15, ha='right')
        ax.legend(loc='upper left', fontsize=10)
        ax.grid(True, axis='y', alpha=0.3)
        ax.set_ylim(0, 1.0)
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        
        return fig


# ============================================================================
# DATA DISTRIBUTION VISUALIZATIONS
# ============================================================================

def plot_target_distribution(
    y: pd.Series,
    title: str = 'Target Distribution',
    figsize: Tuple[int, int] = (10, 6),
    save_path: Optional[Path] = None,
    interactive: bool = False
) -> Union[plt.Figure, go.Figure]:
    """
    Plot target variable distribution with counts and percentages.
    
    Args:
        y: Target variable
        title: Plot title
        figsize: Figure size
        save_path: Path to save the plot
        interactive: If True, use plotly
        
    Returns:
        Figure object
    """
    value_counts = y.value_counts()
    percentages = y.value_counts(normalize=True) * 100
    
    if interactive:
        fig = go.Figure(data=[
            go.Bar(
                x=value_counts.index,
                y=value_counts.values,
                text=[f'{v} ({p:.1f}%)' for v, p in zip(value_counts.values, percentages.values)],
                textposition='auto',
                marker=dict(color=COLORBLIND_PALETTE[:len(value_counts)])
            )
        ])
        
        fig.update_layout(
            title=title,
            xaxis_title='Class',
            yaxis_title='Count',
            width=figsize[0] * 100,
            height=figsize[1] * 100
        )
        
        if save_path:
            fig.write_html(str(save_path))
        
        return fig
    else:
        set_plot_style()
        fig, ax = plt.subplots(figsize=figsize)
        
        bars = ax.bar(range(len(value_counts)), value_counts.values, 
                     color=COLORBLIND_PALETTE[:len(value_counts)])
        
        ax.set_xticks(range(len(value_counts)))
        ax.set_xticklabels(value_counts.index, rotation=15, ha='right')
        ax.set_ylabel('Count', fontsize=12)
        ax.set_xlabel('Class', fontsize=12)
        ax.set_title(title, fontsize=14, fontweight='bold', pad=20)
        
        # Add count and percentage labels
        for i, (bar, count, pct) in enumerate(zip(bars, value_counts.values, percentages.values)):
            ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height(),
                   f'{count}\n({pct:.1f}%)', ha='center', va='bottom', fontsize=10)
        
        ax.grid(True, axis='y', alpha=0.3)
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        
        return fig


def plot_numeric_distributions(
    df: pd.DataFrame,
    columns: List[str],
    title: str = 'Numeric Feature Distributions',
    ncols: int = 3,
    figsize: Tuple[int, int] = (15, 10),
    save_path: Optional[Path] = None
) -> plt.Figure:
    """
    Plot distributions for multiple numeric features in a grid.
    
    Args:
        df: DataFrame containing features
        columns: List of numeric columns to plot
        title: Overall plot title
        ncols: Number of columns in grid
        figsize: Figure size
        save_path: Path to save the plot
        
    Returns:
        Matplotlib figure
    """
    set_plot_style()
    nrows = (len(columns) + ncols - 1) // ncols
    fig, axes = plt.subplots(nrows, ncols, figsize=figsize)
    axes = axes.flatten() if nrows > 1 or ncols > 1 else [axes]
    
    for i, col in enumerate(columns):
        ax = axes[i]
        df[col].hist(bins=30, alpha=0.7, color=COLORBLIND_PALETTE[i % len(COLORBLIND_PALETTE)], 
                    edgecolor='black', ax=ax)
        df[col].plot(kind='kde', secondary_y=False, ax=ax, color='darkblue', linewidth=2)
        ax.set_title(col, fontsize=11, fontweight='bold')
        ax.set_xlabel('Value', fontsize=9)
        ax.set_ylabel('Frequency', fontsize=9)
        ax.grid(True, alpha=0.3)
    
    # Hide unused subplots
    for i in range(len(columns), len(axes)):
        axes[i].axis('off')
    
    fig.suptitle(title, fontsize=16, fontweight='bold', y=1.00)
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
    
    return fig


def plot_correlation_heatmap(
    df: pd.DataFrame,
    columns: Optional[List[str]] = None,
    title: str = 'Feature Correlation Heatmap',
    figsize: Tuple[int, int] = (12, 10),
    save_path: Optional[Path] = None,
    interactive: bool = False
) -> Union[plt.Figure, go.Figure]:
    """
    Plot correlation heatmap for numeric features.
    
    Args:
        df: DataFrame containing features
        columns: List of columns to include (if None, use all numeric)
        title: Plot title
        figsize: Figure size
        save_path: Path to save the plot
        interactive: If True, use plotly
        
    Returns:
        Figure object
    """
    if columns is None:
        columns = df.select_dtypes(include=[np.number]).columns.tolist()
    
    corr = df[columns].corr()
    
    if interactive:
        fig = go.Figure(data=go.Heatmap(
            z=corr.values,
            x=corr.columns,
            y=corr.columns,
            colorscale='RdBu_r',
            zmid=0,
            text=corr.values.round(2),
            texttemplate='%{text}',
            textfont={"size": 9},
            colorbar=dict(title="Correlation")
        ))
        
        fig.update_layout(
            title=title,
            width=figsize[0] * 100,
            height=figsize[1] * 100
        )
        
        if save_path:
            fig.write_html(str(save_path))
        
        return fig
    else:
        set_plot_style()
        fig, ax = plt.subplots(figsize=figsize)
        
        mask = np.triu(np.ones_like(corr, dtype=bool))
        sns.heatmap(corr, mask=mask, annot=True, fmt='.2f', cmap='RdBu_r',
                   center=0, square=True, linewidths=1, cbar_kws={"label": "Correlation"},
                   ax=ax, vmin=-1, vmax=1)
        
        ax.set_title(title, fontsize=14, fontweight='bold', pad=20)
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        
        return fig


# ============================================================================
# CUSTOMER ANALYTICS VISUALIZATIONS
# ============================================================================

def plot_demographics_breakdown(
    df: pd.DataFrame,
    age_col: str = 'User_Age',
    gender_col: str = 'User_Gender',
    segment_col: str = 'Purchase_History',
    figsize: Tuple[int, int] = (15, 5),
    save_path: Optional[Path] = None
) -> plt.Figure:
    """
    Plot customer demographics breakdown (age, gender, segments).
    
    Args:
        df: DataFrame with customer data
        age_col: Age column name
        gender_col: Gender column name
        segment_col: Segment column name
        figsize: Figure size
        save_path: Path to save the plot
        
    Returns:
        Matplotlib figure
    """
    set_plot_style()
    fig, axes = plt.subplots(1, 3, figsize=figsize)
    
    # Age distribution by segment
    for segment in df[segment_col].unique():
        segment_data = df[df[segment_col] == segment][age_col]
        axes[0].hist(segment_data, bins=20, alpha=0.6, label=segment, edgecolor='black')
    axes[0].set_xlabel('Age', fontsize=11)
    axes[0].set_ylabel('Count', fontsize=11)
    axes[0].set_title('Age Distribution by Segment', fontsize=12, fontweight='bold')
    axes[0].legend()
    axes[0].grid(True, alpha=0.3)
    
    # Gender breakdown
    gender_counts = df[gender_col].value_counts()
    axes[1].pie(gender_counts.values, labels=gender_counts.index, autopct='%1.1f%%',
               colors=COLORBLIND_PALETTE[:len(gender_counts)], startangle=90)
    axes[1].set_title('Gender Distribution', fontsize=12, fontweight='bold')
    
    # Segment distribution
    segment_counts = df[segment_col].value_counts()
    bars = axes[2].bar(range(len(segment_counts)), segment_counts.values,
                      color=FASHION_PALETTE[:len(segment_counts)])
    axes[2].set_xticks(range(len(segment_counts)))
    axes[2].set_xticklabels(segment_counts.index, rotation=15, ha='right')
    axes[2].set_ylabel('Count', fontsize=11)
    axes[2].set_title('Customer Segments', fontsize=12, fontweight='bold')
    axes[2].grid(True, axis='y', alpha=0.3)
    
    # Add value labels on segment bars
    for bar in bars:
        height = bar.get_height()
        axes[2].text(bar.get_x() + bar.get_width() / 2, height,
                    f'{int(height)}', ha='center', va='bottom', fontsize=10)
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
    
    return fig


def plot_engagement_metrics(
    df: pd.DataFrame,
    segment_col: str = 'Purchase_History',
    metrics: List[str] = ['User_Clicks', 'User_Session_Time_s', 'Impressions'],
    figsize: Tuple[int, int] = (15, 5),
    save_path: Optional[Path] = None
) -> plt.Figure:
    """
    Plot engagement metrics by customer segment.
    
    Args:
        df: DataFrame with engagement data
        segment_col: Segment column name
        metrics: List of metric columns to plot
        figsize: Figure size
        save_path: Path to save the plot
        
    Returns:
        Matplotlib figure
    """
    set_plot_style()
    fig, axes = plt.subplots(1, len(metrics), figsize=figsize)
    
    if len(metrics) == 1:
        axes = [axes]
    
    for i, metric in enumerate(metrics):
        segment_data = df.groupby(segment_col)[metric].mean().sort_values(ascending=False)
        
        bars = axes[i].bar(range(len(segment_data)), segment_data.values,
                          color=COLORBLIND_PALETTE[:len(segment_data)])
        axes[i].set_xticks(range(len(segment_data)))
        axes[i].set_xticklabels(segment_data.index, rotation=15, ha='right')
        axes[i].set_ylabel('Average Value', fontsize=11)
        axes[i].set_title(f'Avg {metric} by Segment', fontsize=12, fontweight='bold')
        axes[i].grid(True, axis='y', alpha=0.3)
        
        # Add value labels
        for bar in bars:
            height = bar.get_height()
            axes[i].text(bar.get_x() + bar.get_width() / 2, height,
                        f'{height:.1f}', ha='center', va='bottom', fontsize=9)
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
    
    return fig


def plot_ad_effectiveness(
    df: pd.DataFrame,
    segment_col: str = 'Purchase_History',
    content_cols: List[str] = ['Style_Attributes', 'Color', 'Season'],
    target_col: str = 'Purchase_Flag',
    figsize: Tuple[int, int] = (15, 5),
    save_path: Optional[Path] = None
) -> plt.Figure:
    """
    Plot ad content effectiveness by customer segment.
    
    Args:
        df: DataFrame with ad data
        segment_col: Segment column name
        content_cols: List of content attribute columns
        target_col: Target variable (purchase flag)
        figsize: Figure size
        save_path: Path to save the plot
        
    Returns:
        Matplotlib figure
    """
    set_plot_style()
    fig, axes = plt.subplots(1, len(content_cols), figsize=figsize)
    
    if len(content_cols) == 1:
        axes = [axes]
    
    for i, col in enumerate(content_cols):
        # Calculate conversion rate by content type and segment
        pivot_data = df.groupby([col, segment_col])[target_col].mean().unstack(fill_value=0)
        
        pivot_data.plot(kind='bar', ax=axes[i], color=FASHION_PALETTE[:len(pivot_data.columns)])
        axes[i].set_xlabel(col, fontsize=11)
        axes[i].set_ylabel('Conversion Rate', fontsize=11)
        axes[i].set_title(f'{col} Effectiveness by Segment', fontsize=12, fontweight='bold')
        axes[i].legend(title=segment_col, fontsize=9)
        axes[i].grid(True, axis='y', alpha=0.3)
        axes[i].tick_params(axis='x', rotation=45)
    
    plt.tight_layout()
    
    if save_path:
        plt.savefig(save_path, dpi=300, bbox_inches='tight')
    
    return fig


def plot_purchase_journey(
    df: pd.DataFrame,
    stages: List[str] = ['Impressions', 'User_Clicks', 'Purchase_Flag'],
    title: str = 'Customer Purchase Journey Funnel',
    figsize: Tuple[int, int] = (10, 6),
    save_path: Optional[Path] = None,
    interactive: bool = True
) -> Union[plt.Figure, go.Figure]:
    """
    Plot customer journey as a funnel visualization.
    
    Args:
        df: DataFrame with journey data
        stages: List of columns representing journey stages
        title: Plot title
        figsize: Figure size
        save_path: Path to save the plot
        interactive: If True, use plotly funnel chart
        
    Returns:
        Figure object
    """
    # Calculate stage values
    stage_values = []
    stage_labels = []
    
    for stage in stages:
        if stage == 'Purchase_Flag':
            value = df[stage].sum()
            stage_labels.append('Purchases')
        else:
            value = df[stage].sum()
            stage_labels.append(stage.replace('_', ' '))
        stage_values.append(value)
    
    if interactive:
        fig = go.Figure(go.Funnel(
            y=stage_labels,
            x=stage_values,
            textposition="inside",
            textinfo="value+percent previous",
            marker=dict(color=FASHION_PALETTE[:len(stage_values)])
        ))
        
        fig.update_layout(
            title=title,
            width=figsize[0] * 100,
            height=figsize[1] * 100
        )
        
        if save_path:
            fig.write_html(str(save_path))
        
        return fig
    else:
        set_plot_style()
        fig, ax = plt.subplots(figsize=figsize)
        
        # Simple bar chart as funnel alternative for matplotlib
        bars = ax.barh(range(len(stage_values)), stage_values,
                      color=FASHION_PALETTE[:len(stage_values)])
        ax.set_yticks(range(len(stage_values)))
        ax.set_yticklabels(stage_labels)
        ax.set_xlabel('Count', fontsize=12)
        ax.set_title(title, fontsize=14, fontweight='bold', pad=20)
        ax.invert_yaxis()
        ax.grid(True, axis='x', alpha=0.3)
        
        # Add conversion rates
        for i in range(1, len(stage_values)):
            conv_rate = (stage_values[i] / stage_values[i-1]) * 100
            ax.text(stage_values[i], i, f'  {conv_rate:.1f}%',
                   va='center', fontsize=10, fontweight='bold')
        
        plt.tight_layout()
        
        if save_path:
            plt.savefig(save_path, dpi=300, bbox_inches='tight')
        
        return fig


# ============================================================================
# UTILITY FUNCTIONS
# ============================================================================

def save_figure(fig: Union[plt.Figure, go.Figure], path: Path, formats: List[str] = ['png', 'html']):
    """
    Save figure in multiple formats.
    
    Args:
        fig: Figure object (matplotlib or plotly)
        path: Base path for saving (without extension)
        formats: List of formats to save ('png', 'svg', 'html', 'pdf')
    """
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    
    if isinstance(fig, go.Figure):
        # Plotly figure
        for fmt in formats:
            if fmt == 'html':
                fig.write_html(str(path.with_suffix('.html')))
            elif fmt == 'png':
                fig.write_image(str(path.with_suffix('.png')), width=1200, height=800)
            elif fmt == 'svg':
                fig.write_image(str(path.with_suffix('.svg')))
    else:
        # Matplotlib figure
        for fmt in formats:
            if fmt in ['png', 'svg', 'pdf']:
                fig.savefig(path.with_suffix(f'.{fmt}'), dpi=300, bbox_inches='tight')


def create_metric_card_data(
    value: Union[int, float],
    label: str,
    delta: Optional[float] = None,
    delta_label: Optional[str] = None
) -> Dict:
    """
    Create data structure for metric card display in dashboard.
    
    Args:
        value: Main metric value
        label: Metric label
        delta: Change in metric (optional)
        delta_label: Label for delta (optional)
        
    Returns:
        Dictionary with metric card data
    """
    return {
        'value': value,
        'label': label,
        'delta': delta,
        'delta_label': delta_label or 'vs previous',
        'color': BRAND_COLORS['success'] if delta and delta > 0 else BRAND_COLORS['danger']
    }


if __name__ == '__main__':
    # Example usage
    print("Visualization module loaded successfully!")
    print(f"Available color palettes: Brand, Colorblind-friendly, Fashion")
    print(f"Total functions: 15+")
