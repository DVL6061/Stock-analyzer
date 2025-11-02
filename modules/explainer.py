"""
SHAP-based model explainability module
"""

import numpy as np
import pandas as pd
import streamlit as st
import shap
import traceback
from utils.helpers import sanitize_numeric_array


def generate_shap_explanations(model, X_input: np.ndarray, feature_names: list, X_train: np.ndarray = None) -> dict:
    """
    Generate SHAP explanations for model predictions
    
    Args:
        model: Trained XGBoost model
        X_input: Input features for explanation
        feature_names: Names of features
        X_train: Training data for explainer
    
    Returns:
        Dictionary with SHAP values and explanations
    """
    try:
        # Sanitize input features to ensure numeric numpy array
        X_input = sanitize_numeric_array(X_input)
        # Ensure shape is (1, n_features) for a single example
        if X_input.ndim == 1:
            X_input = X_input.reshape(1, -1)

        # Final defensive conversion: ensure dtype is float
        try:
            X_input = X_input.astype(float)
        except Exception:
            # Try per-element coercion
            X_input = sanitize_numeric_array(X_input).astype(float)

        # Create explainer and compute SHAP values
        # Prefer TreeExplainer for tree models, but fall back to the generic Explainer
        try:
            explainer = shap.TreeExplainer(model)
            shap_values = explainer.shap_values(X_input)
        except Exception:
            # Fall back to the model-agnostic Explainer which uses a callable
            try:
                background = X_train if (X_train is not None) else X_input
                explainer = shap.Explainer(model.predict if hasattr(model, 'predict') else model, background)
                shap_exp = explainer(X_input)
                # shap_exp is an Explanation object; extract values
                shap_values = getattr(shap_exp, 'values', None)
                if shap_values is None:
                    # older shap versions may use .values or return numpy arrays
                    shap_values = np.array(shap_exp)
            except Exception:
                # If both approaches fail, re-raise original exception to be caught below
                raise
        
        # Get base value (expected value)
        base_value = explainer.expected_value if hasattr(explainer, 'expected_value') else 0
        
        # Ensure shap_values is 1D (for regression). Convert to numpy array if possible.
        if isinstance(shap_values, list):
            shap_values = shap_values[0] if len(shap_values) > 0 else shap_values

        if isinstance(shap_values, np.ndarray):
            try:
                shap_values = shap_values.astype(float).flatten()
            except Exception:
                # sanitize element-wise
                shap_values = sanitize_numeric_array(np.asarray(shap_values)).flatten()
        else:
            # Try to sanitize if elements are numeric-like strings
            shap_values = sanitize_numeric_array(np.asarray(shap_values)).flatten()
        
        # Get per-feature importance (mean absolute SHAP values across samples)
        # Handle both 1D and 2D shap_values correctly. If shap_values is 1D
        # (single sample), use the absolute values per feature. If it's 2D,
        # take the mean absolute value across samples to get per-feature importances.
        if isinstance(shap_values, np.ndarray):
            if shap_values.ndim == 1:
                per_feature_importance = np.abs(shap_values)
            elif shap_values.ndim == 2:
                per_feature_importance = np.abs(shap_values).mean(axis=0)
            else:
                # Unexpected shape: try to reduce to (n_samples, n_features)
                per_feature_importance = np.abs(np.asarray(shap_values)).mean(axis=0)
        else:
            per_feature_importance = np.abs(np.asarray(shap_values)).mean(axis=0)
        
        # Create feature importance ranking
        importance_df = pd.DataFrame({
            'Feature': feature_names,
            'Importance': per_feature_importance
        }).sort_values('Importance', ascending=False)
        
        return {
            'shap_values': shap_values,
            'base_value': base_value,
            'feature_importance': importance_df,
            'top_features': importance_df.head(10)
            ,
            # Also include grouped importance (percent + raw) and a short explanation
            'grouped_importance': get_grouped_feature_importance(per_feature_importance, feature_names),
            'grouped_explanation': (
                "Percentages are computed as the share of the sum of absolute SHAP values "
                "for each feature category relative to the total sum of absolute SHAP values. "
                "A higher percentage means that category contributed more (in absolute terms) "
                "to the model's output for this sample."
            )
        }
        
    except Exception as e:
        tb = traceback.format_exc()
        # Print full traceback to server logs for debugging
        print("Error generating SHAP explanations:", tb)
        st.warning(f"Error generating SHAP explanations: {str(e)}")
        return None


def categorize_features(feature_names: list) -> dict:
    """
    Categorize features into groups
    
    Args:
        feature_names: List of feature names
    
    Returns:
        Dictionary with feature categories
    """
    categories = {
        'Technical_Indicators': [],
        'Price_Action': [],
        'Fundamentals': [],
        'Volume': [],
        'Volatility': [],
        'Momentum': []
    }
    
    technical_keywords = ['SMA', 'EMA', 'RSI', 'MACD', 'BB', 'ATR', 'ADX', 'Stoch', 'ROC']
    price_keywords = ['Close', 'Open', 'High', 'Low', 'Price', 'Ratio', 'Lag']
    fundamental_keywords = ['PE', 'Market', 'ROE', 'Profit', 'Debt', 'Beta', 'Dividend']
    volume_keywords = ['Volume', 'OBV', 'VWAP']
    volatility_keywords = ['Volatility', 'ATR']
    momentum_keywords = ['RSI', 'MACD', 'ROC', 'Stoch']
    
    for feature in feature_names:
        categorized = False
        
        for keyword in momentum_keywords:
            if keyword in feature:
                categories['Momentum'].append(feature)
                categorized = True
                break
        
        if not categorized:
            for keyword in technical_keywords:
                if keyword in feature:
                    categories['Technical_Indicators'].append(feature)
                    categorized = True
                    break
        
        if not categorized:
            for keyword in volume_keywords:
                if keyword in feature:
                    categories['Volume'].append(feature)
                    categorized = True
                    break
        
        if not categorized:
            for keyword in volatility_keywords:
                if keyword in feature:
                    categories['Volatility'].append(feature)
                    categorized = True
                    break
        
        if not categorized:
            for keyword in fundamental_keywords:
                if keyword in feature:
                    categories['Fundamentals'].append(feature)
                    categorized = True
                    break
        
        if not categorized:
            for keyword in price_keywords:
                if keyword in feature:
                    categories['Price_Action'].append(feature)
                    categorized = True
                    break
        
        if not categorized:
            categories['Price_Action'].append(feature)
    
    return categories


def get_grouped_feature_importance(shap_values: np.ndarray, feature_names: list) -> dict:
    """
    Get feature importance grouped by category
    
    Args:
        shap_values: Array of SHAP values
        feature_names: List of feature names
    
    Returns:
        Dictionary with grouped importance scores
    """
    categories = categorize_features(feature_names)

    grouped_importance = {}

    # Accept either a per-feature importance array (1D) or full shap_values (2D/1D)
    per_feature = None
    arr = np.asarray(shap_values)
    if arr.ndim == 1:
        # Already per-feature absolute importances
        per_feature = np.abs(arr)
    elif arr.ndim == 2:
        # shap_values for multiple samples: compute mean absolute per feature
        per_feature = np.abs(arr).mean(axis=0)
    else:
        # Fallback: try reducing to per-feature means
        try:
            per_feature = np.abs(arr).mean(axis=0)
        except Exception:
            per_feature = np.abs(np.ravel(arr))

    # Compute grouped raw importance sums
    for category, features in categories.items():
        if not features:
            continue

        indices = [i for i, fname in enumerate(feature_names) if fname in features]
        if not indices:
            continue

        raw_sum = float(np.sum(per_feature[indices]))
        # list of actual feature names (preserve order as in feature_names)
        features_in_category = [feature_names[i] for i in indices]
        grouped_importance[category] = {
            'raw': raw_sum,
            'n_features': len(indices),
            'features': features_in_category
        }

    # Compute percentages
    total_raw = sum(v['raw'] for v in grouped_importance.values())
    for k, v in grouped_importance.items():
        percent = (v['raw'] / total_raw * 100) if total_raw > 0 else 0.0
        grouped_importance[k]['percent'] = percent
        # If raw importance is zero but there are features, add a short note to help users
        if v['raw'] == 0.0 and v['n_features'] > 0:
            grouped_importance[k]['note'] = (
                'All features in this category had zero contribution for the current sample. '
                'This may happen if those features are constant, missing or the model did not use them for this prediction.'
            )

    return grouped_importance


def generate_prediction_explanation(prediction: float, current_price: float, 
                                   shap_values: np.ndarray, feature_names: list) -> str:
    """
    Generate human-readable explanation for prediction
    
    Args:
        prediction: Predicted price
        current_price: Current price
        shap_values: SHAP values
        feature_names: Feature names
    
    Returns:
        Explanation string
    """
    price_change = ((prediction - current_price) / current_price) * 100
    
    # Get top contributing features
    top_indices = np.argsort(np.abs(shap_values))[-5:][::-1]
    top_features = [(feature_names[i], shap_values[i]) for i in top_indices]
    
    # Build explanation
    if price_change > 2:
        base_text = f"The model predicts a significant **UPWARD** movement of **{price_change:.2f}%**"
    elif price_change < -2:
        base_text = f"The model predicts a significant **DOWNWARD** movement of **{price_change:.2f}%**"
    elif price_change > 0.5:
        base_text = f"The model predicts a slight **UPWARD** movement of **{price_change:.2f}%**"
    elif price_change < -0.5:
        base_text = f"The model predicts a slight **DOWNWARD** movement of **{price_change:.2f}%**"
    else:
        base_text = f"The model predicts a **STABLE** trend with **{price_change:.2f}%** change"
    
    explanation = base_text + "\n\n**Key Factors:**\n"
    
    for i, (feature, value) in enumerate(top_features, 1):
        direction = "↑" if value > 0 else "↓"
        explanation += f"{i}. {feature} {direction}\n"
    
    return explanation
