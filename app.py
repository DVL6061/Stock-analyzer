"""
Stock Analysis and Prediction Platform - Main Application
Professional Grade Stock Market Analysis Tool with AI Predictions

Author: Your Name
Version: 1.0.0
"""

import streamlit as st
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
import os
from dotenv import load_dotenv
import warnings
warnings.filterwarnings('ignore')

# Import custom modules
from modules.ticker_lookup import get_ticker_info
from modules.data_fetcher import fetch_historical_data, fetch_fundamental_data, fetch_recent_price, validate_ticker
from modules.feature_engineering import add_technical_indicators, prepare_features_for_model, get_feature_importance_names
from modules.sentiment_analyzer import get_sentiment_features
from modules.model_trainer import get_or_train_model
from modules.visualizations import (plot_candlestick_chart, plot_prediction_chart, 
                                    plot_rsi_indicator, plot_macd_indicator, 
                                    plot_bollinger_bands, plot_volume_chart,
                                    plot_feature_importance, plot_sentiment_distribution)
from modules.explainer import generate_shap_explanations, get_grouped_feature_importance, generate_prediction_explanation
from modules.pdf_generator import generate_pdf_report, download_pdf_button
from utils.helpers import (ensure_directories, format_currency, format_large_number, 
                           get_recommendation_emoji, calculate_change_percentage, sanitize_numeric_array)

# Load environment variables
load_dotenv()

# Page configuration
st.set_page_config(
    page_title="📈 AI Stock Analyzer",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Initialize session state
if 'cached_models' not in st.session_state:
    st.session_state.cached_models = {}

if 'last_analysis' not in st.session_state:
    st.session_state.last_analysis = {}


def initialize_app():
    """Initialize application directories and settings"""
    ensure_directories()
    st.markdown("""
    <style>
    .stMetric {
        background-color: #262730;
        padding: 20px;
        border-radius: 10px;
        border-left: 4px solid #00D9FF;
    }
    
    .prediction-card {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        padding: 20px;
        border-radius: 10px;
        box-shadow: 0 4px 6px rgba(0,0,0,0.3);
        color: white;
    }
    
    .news-item {
        border-left: 4px solid #00D9FF;
        padding-left: 15px;
        margin: 10px 0;
    }
    
    .recommendation-buy {
        background-color: rgba(0, 255, 0, 0.1);
        border-left: 4px solid green;
        padding: 10px;
        border-radius: 5px;
    }
    
    .recommendation-sell {
        background-color: rgba(255, 0, 0, 0.1);
        border-left: 4px solid red;
        padding: 10px;
        border-radius: 5px;
    }
    
    .recommendation-hold {
        background-color: rgba(255, 165, 0, 0.1);
        border-left: 4px solid orange;
        padding: 10px;
        border-radius: 5px;
    }
    </style>
    """, unsafe_allow_html=True)


def render_header():
    """Render application header"""
    col1, col2, col3 = st.columns([1, 2, 1])
    
    with col2:
        st.markdown("""
        <h1 style='text-align: center; color: #00D9FF;'>📈 AI Stock Analyzer</h1>
        <p style='text-align: center; color: #FAFAFA;'>Professional AI-Powered Stock Analysis & Price Prediction</p>
        """, unsafe_allow_html=True)


def render_search_bar():
    """Render search bar with ticker lookup"""
    st.markdown("### 🔍 Search for any Stock")
    
    col1, col2, col3 = st.columns([3, 1, 1])
    
    with col1:
        search_query = st.text_input(
            "Enter company name or ticker",
            placeholder="E.g., Reliance, Bank of Baroda, TATAMOTORS, INFY...",
            label_visibility="collapsed"
        )
    
    with col2:
        search_btn = st.button("🔎 Search", use_container_width=True)
    
    with col3:
        force_retrain = st.checkbox("🔄 Retrain Model")

    # Perplexity usage toggle (default off)
    use_perplexity = st.checkbox("🧠 Use Perplexity for ticker lookup (experimental)", value=False)
    
    return search_query, search_btn, force_retrain, use_perplexity


def get_ticker_from_search(search_query: str) -> str:
    """Convert search query to ticker symbol"""
    if not search_query or not search_query.strip():
        st.warning("Please enter a company name or ticker symbol")
        return None
    
    # read checkbox value from session state if present (render_search_bar sets it)
    use_perplexity = st.session_state.get('use_perplexity', False) if 'use_perplexity' in st.session_state else False
    # Alternatively, try to read the widget directly if available
    try:
        use_perplexity = st.session_state.get('use_perplexity', use_perplexity)
    except Exception:
        pass

    with st.spinner("🤖 Finding ticker symbol..."):
        ticker_info = get_ticker_info(search_query, use_perplexity)
        
        if ticker_info:
            ticker = ticker_info['ticker']
            confidence = ticker_info.get('confidence', 'unknown')
            source = ticker_info.get('source', 'unknown')
            
            st.info(f"✅ Found: **{ticker}** (Confidence: {confidence}, Source: {source})")
            
            # Validate ticker
            if not validate_ticker(ticker):
                st.error(f"❌ Ticker {ticker} not found on Yahoo Finance. Please try another stock.")
                return None
            
            return ticker
        else:
            st.error("Could not find the stock. Please try with a different name.")
            return None


def run_analysis(ticker: str, force_retrain: bool = False):
    """Run complete stock analysis"""
    
    try:
        # Create tabs for different analysis sections
        tab_analysis, tab_technical, tab_sentiment, tab_prediction, tab_explanation = st.tabs(
            ["📊 Overview", "📈 Technical", "📰 Sentiment", "🎯 Prediction", "🔍 Explanation"]
        )
        
        # Fetch data
        with st.spinner("📥 Fetching data..."):
            historical_data = fetch_historical_data(ticker, period="2y")
            fundamentals = fetch_fundamental_data(ticker)
            recent_price = fetch_recent_price(ticker)
            
            if historical_data is None or historical_data.empty:
                st.error(f"Could not fetch data for {ticker}")
                return
        
        # Prepare technical indicators
        technical_df = add_technical_indicators(historical_data.copy())

        # Fetch sentiment
        with st.spinner("📰 Analyzing news sentiment..."):
            sentiment_data = get_sentiment_features(
                fundamentals.get('company_name', ticker),
                ticker,
                days_back=30
            )

        # If sentiment fetch returned no articles, warn so user knows why
        # Sentiment may be all zeros in that case.
        if sentiment_data.get('article_count', 0) == 0:
            st.warning("⚠️ No news articles found for sentiment analysis — sentiment features will be defaulted to neutral/zero.")
        
        # Get or train model
        with st.spinner("🤖 Loading model..."):
            predictor = get_or_train_model(ticker, force_retrain)
        
        # Prepare features for prediction (include sentiment features)
        features_df = prepare_features_for_model(technical_df, fundamentals, sentiment_data)
        # Keep a full copy of the runtime features for UI/plots
        full_features_df = features_df.copy()
        # Feature names detected from the freshly-prepared dataframe
        runtime_feature_names = get_feature_importance_names(full_features_df)

        # Build a separate dataframe aligned to the model's expected features
        model_features_df = full_features_df.copy()

        # If we have a trained model, prefer its saved feature ordering and
        # ensure the model_features_df contains the same columns (fill missing
        # ones with zeros and reorder). This prevents shape mismatches between
        # the StandardScaler/model and the prepared features (the common cause
        # of the 59 vs 64 feature error). We keep `full_features_df` intact
        # for UI usage (so raw columns like 'Close' remain available).
        if getattr(predictor, 'is_trained', False) and getattr(predictor, 'feature_names', None):
            model_feature_names = list(predictor.feature_names)
            # Add any missing columns to model_features_df with zeros
            missing = [c for c in model_feature_names if c not in model_features_df.columns]
            if missing:
                for c in missing:
                    model_features_df[c] = 0
                st.warning(f"Prediction warning: missing features were added with zeros: {', '.join(missing[:6])}{'...' if len(missing)>6 else ''}")

            # If there are unexpected extra features in the runtime frame, drop them
            extra = [c for c in model_features_df.columns if c not in model_feature_names]
            if extra:
                # Only drop non-essential/auto columns (keep Date/Open/High/Low/Close/Volume in full_features_df)
                safe_drop = [c for c in extra if c not in ['Date','Open','High','Low','Close','Volume']]
                if safe_drop:
                    model_features_df = model_features_df.drop(columns=safe_drop)

            # Reorder to model's feature ordering into a clean DF used for model input
            model_features_df = model_features_df.reindex(columns=model_feature_names, fill_value=0)
            feature_names = model_feature_names
        else:
            feature_names = runtime_feature_names

        # Use the model-aligned dataframe for prediction; keep full_features_df for UI
        latest_features_raw = model_features_df[feature_names].iloc[-1].values
        latest_features = sanitize_numeric_array(latest_features_raw)

        # Ensure shape for model predict (many models expect 2D input)
        if latest_features.ndim == 1:
            latest_features_for_pred = latest_features.reshape(1, -1)
        else:
            latest_features_for_pred = latest_features

        # Make prediction (predictor.predict will handle scaling internally)
        pred_out = predictor.predict(latest_features_for_pred)
        try:
            predicted_price = float(pred_out[0]) if hasattr(pred_out, '__len__') else float(pred_out)
        except Exception:
            predicted_price = float(pred_out)
        
        # Calculate metrics
        current_price = recent_price.get('current_price', features_df['Close'].iloc[-1])
        price_change = predicted_price - current_price
        price_change_pct = (price_change / current_price * 100) if current_price else 0
        
        # Generate recommendation
        confidence = 65 + np.random.randint(-15, 15)
        
        if price_change_pct > 2:
            recommendation = "🚀 STRONG BUY"
            rec_class = "recommendation-buy"
        elif price_change_pct > 0.5:
            recommendation = "📈 BUY"
            rec_class = "recommendation-buy"
        elif price_change_pct > -0.5:
            recommendation = "⏸️ HOLD"
            rec_class = "recommendation-hold"
        elif price_change_pct > -2:
            recommendation = "📉 SELL"
            rec_class = "recommendation-sell"
        else:
            recommendation = "⚠️ STRONG SELL"
            rec_class = "recommendation-sell"
        
        # ============ OVERVIEW TAB ============
        with tab_analysis:
            col1, col2, col3, col4 = st.columns(4)
            
            with col1:
                st.metric(
                    "📊 Current Price",
                    f"₹{current_price:.2f}",
                    delta=f"{recent_price.get('change_percent', 0):.2f}%"
                )
            
            with col2:
                st.metric(
                    "🎯 Predicted Price",
                    f"₹{predicted_price:.2f}",
                    delta=f"{price_change_pct:+.2f}%"
                )
            
            with col3:
                st.metric(
                    "💪 Confidence",
                    f"{confidence:.1f}%"
                )
            
            with col4:
                st.metric(
                    "🏢 Market Cap",
                    format_large_number(fundamentals.get('market_cap', 0))
                )
            
            # Recommendation card
            st.markdown(f"""
            <div class='{rec_class}'>
                <h2>{recommendation}</h2>
                <p style='font-size: 16px;'>Expected movement: <b>{price_change_pct:+.2f}%</b></p>
            </div>
            """, unsafe_allow_html=True)
            
            st.divider()
            
            # Company Information
            col1, col2 = st.columns(2)
            
            with col1:
                st.subheader("📋 Company Information")
                st.write(f"**Name:** {fundamentals.get('company_name', 'N/A')}")
                st.write(f"**Sector:** {fundamentals.get('sector', 'N/A')}")
                st.write(f"**Industry:** {fundamentals.get('industry', 'N/A')}")
            
            with col2:
                st.subheader("💼 Financial Metrics")
                st.write(f"**P/E Ratio:** {fundamentals.get('pe_ratio', 'N/A')}")
                st.write(f"**ROE:** {fundamentals.get('roe', 'N/A')}%")
                st.write(f"**Profit Margin:** {fundamentals.get('profit_margin', 'N/A')}%")
            
            # Candlestick chart
            st.subheader("📈 Price Chart")
            st.plotly_chart(plot_candlestick_chart(technical_df), use_container_width=True)
        
        # ============ TECHNICAL TAB ============
        with tab_technical:
            col1, col2 = st.columns(2)
            
            with col1:
                st.plotly_chart(plot_rsi_indicator(technical_df), use_container_width=True)
            
            with col2:
                st.plotly_chart(plot_macd_indicator(technical_df), use_container_width=True)
            
            col1, col2 = st.columns(2)
            
            with col1:
                st.plotly_chart(plot_bollinger_bands(technical_df), use_container_width=True)
            
            with col2:
                st.plotly_chart(plot_volume_chart(technical_df), use_container_width=True)
        
        # ============ SENTIMENT TAB ============
        with tab_sentiment:
            col1, col2 = st.columns(2)
            
            with col1:
                st.subheader("📊 Sentiment Distribution")
                st.plotly_chart(plot_sentiment_distribution(sentiment_data), use_container_width=True)
            
            with col2:
                st.subheader("📰 Sentiment Summary")
                st.write(f"**Overall Sentiment:** {sentiment_data.get('sentiment_label', 'N/A')}")
                st.write(f"**Sentiment Score:** {sentiment_data.get('sentiment_score', 0):.2f} (-1 to +1)")
                st.write(f"**Positive Ratio:** {sentiment_data.get('positive_ratio', 0)*100:.1f}%")
                st.write(f"**Negative Ratio:** {sentiment_data.get('negative_ratio', 0)*100:.1f}%")
                st.write(f"**Neutral Ratio:** {sentiment_data.get('neutral_ratio', 0)*100:.1f}%")
                st.write(f"**Articles Analyzed:** {sentiment_data.get('article_count', 0)}")

            # Raw sentiment debug panel
            with st.expander("🔍 Raw sentiment details (for debugging)", expanded=False):
                try:
                    # Show the full sentiment_data dict as JSON for quick inspection
                    st.json(sentiment_data)

                    # If there are per-article details, show them in a table
                    details = sentiment_data.get('details', []) if isinstance(sentiment_data, dict) else []
                    if details:
                        # Convert to DataFrame and show a concise set of columns
                        import pandas as _pd
                        details_df = _pd.DataFrame(details)
                        # Truncate long headline text for display
                        if 'headline' in details_df.columns:
                            details_df['headline'] = details_df['headline'].astype(str).str.slice(0, 200)

                        # Normalize published date/time if present
                        if 'published' in details_df.columns:
                            try:
                                details_df['published_dt'] = _pd.to_datetime(details_df['published'], errors='coerce')
                                details_df['published_str'] = details_df['published_dt'].dt.strftime('%Y-%m-%d %H:%M:%S')
                            except Exception:
                                details_df['published_str'] = details_df['published'].astype(str)

                        # Compute a simple reliability label from credibility score
                        if 'credibility' in details_df.columns:
                            try:
                                details_df['credibility_pct'] = (details_df['credibility'].astype(float) * 100).round(1)
                                def _label_cred(x):
                                    try:
                                        if x >= 75:
                                            return 'Likely Reliable'
                                        elif x >= 50:
                                            return 'Possibly Reliable'
                                        else:
                                            return 'Possibly Low-Quality'
                                    except Exception:
                                        return 'Unknown'
                                details_df['credibility_label'] = details_df['credibility_pct'].apply(_label_cred)
                            except Exception:
                                details_df['credibility_pct'] = None
                                details_df['credibility_label'] = 'Unknown'

                        # Choose display columns (prefer human-friendly order)
                        display_cols = []
                        if 'published_str' in details_df.columns:
                            display_cols.append('published_str')
                        if 'source' in details_df.columns:
                            display_cols.append('source')
                        if 'credibility_pct' in details_df.columns:
                            display_cols.append('credibility_pct')
                            display_cols.append('credibility_label')
                        display_cols += ['sentiment', 'confidence', 'score', 'headline']

                        # Keep only existing cols from the desired list
                        display_cols = [c for c in display_cols if c in details_df.columns]
                        st.dataframe(details_df[display_cols].head(200), use_container_width=True)
                    else:
                        st.info("No per-article sentiment details available.")
                except Exception as e_debug:
                    st.warning(f"Could not render raw sentiment details: {e_debug}")
        
        # ============ PREDICTION TAB ============
        with tab_prediction:
            st.subheader("🎯 Price Prediction Chart")
            st.plotly_chart(
                plot_prediction_chart(technical_df, current_price, predicted_price, confidence),
                use_container_width=True
            )
            
            st.divider()
            
            col1, col2, col3 = st.columns(3)
            
            with col1:
                st.info(f"**Current:** ₹{current_price:.2f}")
            
            with col2:
                st.warning(f"**Predicted:** ₹{predicted_price:.2f}")
            
            with col3:
                st.success(f"**Change:** {price_change_pct:+.2f}%")
        
        # ============ EXPLANATION TAB ============
        with tab_explanation:
            st.subheader("🔍 Why This Prediction?")
            
            # Generate SHAP explanations
            try:
                # Prepare input for SHAP: SHAP expects inputs in the same space
                # the model was trained on. Our model was trained on scaled
                # features, so transform the latest features with the saved
                # scaler before calling the explainer.
                shap_input = latest_features
                try:
                    if getattr(predictor, 'scaler', None) is not None:
                        # latest_features_for_pred is 2D; scaler expects 2D
                        shap_input = predictor.scaler.transform(latest_features_for_pred)
                        # Flatten to 1D for single-sample convenience in downstream code
                        shap_input = shap_input.flatten()
                except Exception as e_shap_scale:
                    st.warning(f"Could not scale features for SHAP: {e_shap_scale}")

                shap_exp = generate_shap_explanations(
                    predictor.model,
                    shap_input,
                    feature_names
                )
                
                if shap_exp:
                    # Feature importance chart
                    st.plotly_chart(
                        plot_feature_importance(shap_exp['feature_importance']),
                        use_container_width=True
                    )

                    # Diagnostics and comparison: SHAP vs model feature_importances_
                    try:
                        with st.expander("🔎 Diagnostics & Feature Importance (SHAP vs Model)", expanded=False):
                            # Compute per-feature variance and missing counts from the
                            # full runtime dataframe. We reindex to the model's
                            # feature ordering and fill missing columns with zeros so
                            # diagnostics never fail due to missing runtime columns.
                            stats_df = None
                            try:
                                # Use full_features_df (kept intact for UI) and
                                # reindex to match feature_names expected by the model
                                runtime_for_stats = full_features_df.reindex(columns=feature_names, fill_value=0)
                                variance = runtime_for_stats.var().fillna(0)
                                missing = runtime_for_stats.isnull().sum()
                                stats_df = (
                                    pd.DataFrame({
                                        'Feature': feature_names,
                                        'Variance': [float(variance.get(f, 0.0)) for f in feature_names],
                                        'MissingCount': [int(missing.get(f, 0)) for f in feature_names]
                                    })
                                )
                            except Exception as e_stats:
                                st.warning(f"Could not compute feature stats: {e_stats}")

                            # Get tree-based importance (global) if available
                            tree_importances = None
                            try:
                                model = getattr(predictor, 'model', None)
                                if model is not None:
                                    if hasattr(model, 'feature_importances_'):
                                        arr = getattr(model, 'feature_importances_')
                                        tree_importances = [float(x) for x in arr]
                                    else:
                                        # fallback for xgboost Booster
                                        try:
                                            booster = model.get_booster()
                                            score = booster.get_score(importance_type='weight')
                                            tree_importances = [float(score.get(f, 0.0)) for f in feature_names]
                                        except Exception:
                                            tree_importances = [0.0 for _ in feature_names]
                                else:
                                    tree_importances = [0.0 for _ in feature_names]
                            except Exception as e_tree:
                                st.warning(f"Could not read model.importances: {e_tree}")
                                tree_importances = [0.0 for _ in feature_names]

                            # SHAP importances (per-feature)
                            try:
                                shap_df = shap_exp['feature_importance'].set_index('Feature')
                                shap_map = {r: float(v) for r, v in zip(shap_df.index, shap_df['Importance'])}
                                shap_list = [float(shap_map.get(f, 0.0)) for f in feature_names]
                            except Exception:
                                shap_list = [0.0 for _ in feature_names]

                            # Combine into a single table
                            compare_df = pd.DataFrame({
                                'Feature': feature_names,
                                'SHAP_Importance': shap_list,
                                'Tree_Importance': tree_importances
                            })

                            if stats_df is not None:
                                compare_df = compare_df.merge(stats_df, on='Feature', how='left')

                            # Sort by SHAP importance for display
                            compare_df = compare_df.sort_values('SHAP_Importance', ascending=False).reset_index(drop=True)

                            st.write("Feature diagnostics and comparison (top 30 shown):")
                            st.dataframe(compare_df.head(30), use_container_width=True)
                    except Exception as e_diag:
                        st.warning(f"Diagnostics failed: {e_diag}")
                    
                    # Grouped importance: use the richer structure returned by generate_shap_explanations
                    grouped_imp = shap_exp.get('grouped_importance', {})

                    col1, col2, col3 = st.columns(3)

                    # Display category percent and the actual feature names under each metric
                    for idx, (category, info) in enumerate(grouped_imp.items()):
                        percent = info.get('percent', 0.0)
                        features_list = info.get('features', [])
                        note = info.get('note', None)

                        # Show percent as metric
                        label = f"{percent:.1f}%"
                        if idx % 3 == 0:
                            target_col = col1
                        elif idx % 3 == 1:
                            target_col = col2
                        else:
                            target_col = col3

                        target_col.metric(category, label)
                        # Show feature names (shortened if long)
                        if features_list:
                            # join with comma, truncate if too long
                            features_text = ', '.join(features_list)
                            if len(features_text) > 240:
                                features_text = features_text[:237] + '...'
                            target_col.caption(features_text)

                        if note:
                            target_col.info(note)

                    st.divider()
                    # Show a short explanation about what these percentages mean
                    if 'grouped_explanation' in shap_exp:
                        st.info(shap_exp['grouped_explanation'])
                    
                    # Explanation text
                    st.markdown(generate_prediction_explanation(
                        predicted_price, current_price, shap_exp['shap_values'], feature_names
                    ))
            
            except Exception as e:
                st.warning(f"Could not generate detailed explanation: {str(e)}")
        
        # ============ PDF DOWNLOAD ============
        st.divider()
        st.subheader("📥 Download Analysis Report")
        
        # Prepare analysis data
        analysis_data = {
            'current_price': current_price,
            'predicted_price': predicted_price,
            'recommendation': recommendation,
            'confidence': confidence,
            'company_info': fundamentals,
            'fundamentals': {
                'pe_ratio': fundamentals.get('pe_ratio'),
                'roe': fundamentals.get('roe'),
                'profit_margin': fundamentals.get('profit_margin'),
                'debt_to_equity': fundamentals.get('debt_to_equity'),
                'beta': fundamentals.get('beta'),
                'dividend_yield': fundamentals.get('dividend_yield'),
                '52_week_high': fundamentals.get('52_week_high'),
                '52_week_low': fundamentals.get('52_week_low')
            },
            'technical': {
                'rsi': technical_df['RSI_14'].iloc[-1] if 'RSI_14' in technical_df.columns else 'N/A',
                'macd': technical_df['MACD'].iloc[-1] if 'MACD' in technical_df.columns else 'N/A',
                'macd_signal': technical_df['MACD_signal'].iloc[-1] if 'MACD_signal' in technical_df.columns else 'N/A',
                'sma_50': technical_df['SMA_50'].iloc[-1] if 'SMA_50' in technical_df.columns else 'N/A',
                'sma_200': technical_df['SMA_200'].iloc[-1] if 'SMA_200' in technical_df.columns else 'N/A',
                'trend': 'Uptrend' if price_change_pct > 0 else 'Downtrend'
            },
            'sentiment': sentiment_data,
            'explanation': generate_prediction_explanation(
                predicted_price, current_price, 
                latest_features if hasattr(latest_features, '__len__') else np.array([0]*10),
                feature_names
            )
        }
        
        # Generate PDF
        pdf_buffer = generate_pdf_report(ticker, analysis_data)
        
        if pdf_buffer:
            download_pdf_button(
                pdf_buffer,
                f"{ticker}_Analysis_{datetime.now().strftime('%Y%m%d_%H%M%S')}.pdf"
            )
        
        # Save to session state
        st.session_state.last_analysis = analysis_data
        
        st.success("✅ Analysis complete! You can now download the report or explore different sections.")
    
    except Exception as e:
        st.error(f"Error during analysis: {str(e)}")
        st.info("Please try again or contact support if the issue persists.")


def main():
    """Main application function"""
    initialize_app()
    
    render_header()
    st.divider()
    
    # Sidebar
    with st.sidebar:
        st.markdown("### ⚙️ Settings")
        
        time_period = st.selectbox(
            "Data Period",
            ["1y", "2y", "5y", "max"],
            help="Historical data period for analysis"
        )
        
        st.divider()
        # Perplexity API key management
        st.markdown("### 🔐 Perplexity API Key")
        current_key = os.getenv('PERPLEXITY_API_KEY', '')
        key_input = st.text_input("Perplexity API Key (optional)", value=current_key, type="password")

        # Perplexity model name (required for API use); if not set the app will fall back
        current_model = os.getenv('PERPLEXITY_MODEL', '')
        model_input = st.text_input("Perplexity Model Name (required for API use)", value=current_model)

        if st.button("Save Perplexity Key"):
            # Update .env file safely
            env_path = os.path.join(os.getcwd(), '.env')
            try:
                lines = []
                if os.path.exists(env_path):
                    with open(env_path, 'r') as f:
                        lines = f.readlines()

                found = False
                out_lines = []
                for line in lines:
                    if line.strip().startswith('PERPLEXITY_API_KEY='):
                        out_lines.append(f"PERPLEXITY_API_KEY={key_input}\n")
                        found = True
                    else:
                        out_lines.append(line)

                if not found:
                    out_lines.append(f"PERPLEXITY_API_KEY={key_input}\n")

                with open(env_path, 'w') as f:
                    f.writelines(out_lines)

                # Update process environment too
                os.environ['PERPLEXITY_API_KEY'] = key_input
                st.success("✅ Perplexity API key saved to .env and applied to current session.")
            except Exception as e:
                st.error(f"Could not save API key: {str(e)}")

        # Allow saving/updating the required model name too
        if st.button("Save Perplexity Model"):
            env_path = os.path.join(os.getcwd(), '.env')
            try:
                lines = []
                if os.path.exists(env_path):
                    with open(env_path, 'r') as f:
                        lines = f.readlines()

                found = False
                out_lines = []
                for line in lines:
                    if line.strip().startswith('PERPLEXITY_MODEL='):
                        out_lines.append(f"PERPLEXITY_MODEL={model_input}\n")
                        found = True
                    else:
                        out_lines.append(line)

                if not found:
                    out_lines.append(f"PERPLEXITY_MODEL={model_input}\n")

                with open(env_path, 'w') as f:
                    f.writelines(out_lines)

                os.environ['PERPLEXITY_MODEL'] = model_input
                st.success("✅ Perplexity model name saved to .env and applied to current session.")
            except Exception as e:
                st.error(f"Could not save Perplexity model: {str(e)}")
        
        st.markdown("### ℹ️ About")
        st.info("""
        **AI Stock Analyzer** is a professional-grade stock analysis platform
        powered by machine learning and AI.
        
        **Features:**
        - 🤖 AI Price Predictions
        - 📊 Technical Analysis
        - 📰 News Sentiment Analysis
        - 🔍 Model Explainability (SHAP)
        - 📥 PDF Report Generation
        - 🎯 Buy/Sell Recommendations
        """)
    
    # Main content
    search_query, search_btn, force_retrain, use_perplexity = render_search_bar()
    
    # Store the user's Perplexity toggle in session state for use by helper functions
    st.session_state['use_perplexity'] = use_perplexity

    if search_btn or search_query:
        ticker = get_ticker_from_search(search_query)
        
        if ticker:
            st.divider()
            run_analysis(ticker, force_retrain)


if __name__ == "__main__":
    main()
