"""
Ticker symbol lookup using Perplexity API
Fallback to direct search if API not configured
"""

import os
import re
from dotenv import load_dotenv
import requests
import streamlit as st

# Load environment variables
load_dotenv()

# Default Perplexity API key (user-provided). This will be used if
# `PERPLEXITY_API_KEY` is not set in the environment. The user explicitly
# asked to use their key directly; it's safe to keep it here as an explicit
# fallback. To override, set PERPLEXITY_API_KEY in the environment.
PERPLEXITY_DEFAULT_API_KEY = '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'


def search_ticker_perplexity(company_name: str) -> dict:
    """
    Search for ticker symbol using Perplexity API
    
    Args:
        company_name: Company name (e.g., "Reliance", "Bank of Baroda")
    
    Returns:
        Dictionary with ticker, company name, and confidence
    """
    # Prefer explicit environment variable but fall back to the user-provided key
    api_key = os.getenv('PERPLEXITY_API_KEY', PERPLEXITY_DEFAULT_API_KEY)

    # Treat a small set of obvious placeholder/example keys as not configured
    placeholder_values = {'your_perplexity_api_key_here', 'your_api_key_here', 'example', ''}
    if (not api_key) or (isinstance(api_key, str) and api_key.strip().lower() in placeholder_values):
        st.warning("⚠️ Perplexity API key not configured or set to a placeholder. Using fallback method.")
        return search_ticker_fallback(company_name)
    
    try:
        url = "https://api.perplexity.ai/chat/completions"
        
        headers = {
            "Authorization": f"Bearer {api_key}",
            "Content-Type": "application/json"
        }
        
        prompt = f"""Find the exact Yahoo Finance ticker symbol for "{company_name}" 
        on the Indian stock market (NSE or BSE). Return ONLY the ticker symbol with 
        .NS or .BO suffix in this exact format: TICKER.NS or TICKER.BO
        
        Example responses:
        - RELIANCE.NS
        - BANKBARODA.NS
        - TATAMOTORS.NS
        
        Return only the ticker, nothing else."""

        # Build payload. Perplexity's API currently requires a model field in the
        # request body for many accounts. Because model names vary by account and
        # Perplexity may reject unknown model names, we require the user to set
        # `PERPLEXITY_MODEL` in their environment if they want to use the API.
        configured_model = os.getenv('PERPLEXITY_MODEL')

        if not configured_model or not configured_model.strip():
            # Avoid making a request that will deterministically fail with 400
            # telling the user to configure a model name. Fall back to local mapping.
            st.warning(
                "Perplexity requires a model name to be set (PERPLEXITY_MODEL). "
                "Please set PERPLEXITY_MODEL in .env or disable the Perplexity toggle. Using fallback method."
            )
            return search_ticker_fallback(company_name)

        payload = {
            "messages": [
                {
                    "role": "system",
                    "content": "You are a financial data assistant. Return only ticker symbols."
                },
                {
                    "role": "user",
                    "content": prompt
                }
            ],
            "max_tokens": 50,
            "temperature": 0.1
        }

        # include the configured model explicitly
        payload["model"] = configured_model.strip()
        
        # Try the initial payload
        response = requests.post(url, json=payload, headers=headers, timeout=10)
        # If the key is invalid the API will return 401; handle gracefully
        if response.status_code == 401:
            st.warning("Perplexity API returned 401 Unauthorized. Please check your PERPLEXITY_API_KEY. Using fallback method.")
            return search_ticker_fallback(company_name)

        # If bad request (400) the API may require an explicit model field. Attempt retries
        # with a small set of candidate model names (user can still set PERPLEXITY_MODEL).
        if response.status_code == 400:
            try:
                resp_text = response.text.lower() if isinstance(response.text, str) else ''
                # If the error message indicates 'model' is required, try some defaults
                if 'model' in resp_text and ('required' in resp_text or 'field required' in resp_text):
                    candidate_models = []
                    # prefer explicit configured model if any
                    if configured_model and configured_model.strip():
                        candidate_models.append(configured_model.strip())
                    # Common Perplexity model names to try (best-effort). These are fallbacks
                    candidate_models.extend(['perplexity', 'perplexity-v1', 'perplexity-xl'])

                    success = False
                    for m in candidate_models:
                        try:
                            attempt_payload = dict(payload)
                            attempt_payload['model'] = m
                            response2 = requests.post(url, json=attempt_payload, headers=headers, timeout=10)
                            if response2.status_code == 200:
                                result = response2.json()
                                success = True
                                break
                            else:
                                print(f"Perplexity retry with model={m} failed:", response2.status_code, response2.text)
                        except Exception as e_try:
                            print("Perplexity retry exception:", str(e_try))

                    if not success:
                        st.warning(f"Perplexity API error: {response.status_code} {response.text}. Using fallback method.")
                        return search_ticker_fallback(company_name)
                else:
                    # Fallback: try a simpler payload without explicit model field
                    simpler_payload = {k: v for k, v in payload.items() if k != 'model'}
                    response2 = requests.post(url, json=simpler_payload, headers=headers, timeout=10)
                    if response2.status_code == 200:
                        result = response2.json()
                    else:
                        st.warning(f"Perplexity API error: {response.status_code} {response.text}. Using fallback method.")
                        print("Perplexity 1 response:", response.status_code, response.text)
                        print("Perplexity 2 response:", response2.status_code, response2.text)
                        return search_ticker_fallback(company_name)
            except Exception as e_inner:
                st.warning(f"Perplexity API error: {str(e_inner)}. Using fallback method.")
                print("Perplexity exception when trying retries:", str(e_inner))
                return search_ticker_fallback(company_name)
        else:
            response.raise_for_status()
            result = response.json()
        ticker_raw = result['choices'][0]['message']['content'].strip()
        
        # Extract ticker using regex
        ticker_match = re.search(r'([A-Z0-9]+\.(NS|BO))', ticker_raw)
        
        if ticker_match:
            ticker = ticker_match.group(1)
            return {
                'ticker': ticker,
                'company': company_name,
                'confidence': 'high',
                'source': 'Perplexity API'
            }
        else:
            st.warning("Could not parse ticker from API response. Using fallback.")
            return search_ticker_fallback(company_name)
            
    except Exception as e:
        st.warning(f"Perplexity API error: {str(e)}. Using fallback method.")
        return search_ticker_fallback(company_name)


def search_ticker_fallback(company_name: str) -> dict:
    """
    Fallback method: Direct ticker mapping for common Indian stocks
    
    Args:
        company_name: Company name
    
    Returns:
        Dictionary with ticker information
    """
    # Common Indian stock mappings
    ticker_map = {
        'reliance': 'RELIANCE.NS',
        'tcs': 'TCS.NS',
        'infosys': 'INFY.NS',
        'hdfc bank': 'HDFCBANK.NS',
        'hdfcbank': 'HDFCBANK.NS',
        'icici bank': 'ICICIBANK.NS',
        'icicibank': 'ICICIBANK.NS',
        'state bank': 'SBIN.NS',
        'sbi': 'SBIN.NS',
        'bajaj finance': 'BAJFINANCE.NS',
        'bharti airtel': 'BHARTIARTL.NS',
        'airtel': 'BHARTIARTL.NS',
        'itc': 'ITC.NS',
        'larsen': 'LT.NS',
        'lt': 'LT.NS',
        'asian paints': 'ASIANPAINT.NS',
        'maruti': 'MARUTI.NS',
        'tata motors': 'TATAMOTORS.NS',
        'tatamotors': 'TATAMOTORS.NS',
        'mahindra': 'M&M.NS',
        'wipro': 'WIPRO.NS',
        'hcl': 'HCLTECH.NS',
        'axis bank': 'AXISBANK.NS',
        'axisbank': 'AXISBANK.NS',
        'kotak': 'KOTAKBANK.NS',
        'sun pharma': 'SUNPHARMA.NS',
        'dr reddy': 'DRREDDY.NS',
        'titan': 'TITAN.NS',
        'ultratech': 'ULTRACEMCO.NS',
        'nestle': 'NESTLEIND.NS',
        'hindustan unilever': 'HINDUNILVR.NS',
        'hul': 'HINDUNILVR.NS',
        'adani': 'ADANIENT.NS',
        'power grid': 'POWERGRID.NS',
        'ntpc': 'NTPC.NS',
        'ongc': 'ONGC.NS',
        'coal india': 'COALINDIA.NS',
        'ioc': 'IOC.NS',
        'bpcl': 'BPCL.NS',
        'gail': 'GAIL.NS',
        'bank of baroda': 'BANKBARODA.NS',
        'bankbaroda': 'BANKBARODA.NS',
        'punjab national': 'PNB.NS',
        'pnb': 'PNB.NS',
        'canara bank': 'CANBK.NS',
        'bank of india': 'BANKINDIA.NS',
        'union bank': 'UNIONBANK.NS',
        'jindal steel': 'JINDALSTEL.NS',
        'tata steel': 'TATASTEEL.NS',
        'vedanta': 'VEDL.NS',
        'hindalco': 'HINDALCO.NS',
        'grasim': 'GRASIM.NS',
        'upl': 'UPL.NS',
        'shree cement': 'SHREECEM.NS',
        'ambuja': 'AMBUJACEM.NS',
        'acc': 'ACC.NS',
        'britannia': 'BRITANNIA.NS',
        'dabur': 'DABUR.NS',
        'godrej': 'GODREJCP.NS',
        'bajaj auto': 'BAJAJ-AUTO.NS',
        'hero motocorp': 'HEROMOTOCO.NS',
        'eicher': 'EICHERMOT.NS',
        'tvsmotor': 'TVSMOTOR.NS',
        'havells': 'HAVELLS.NS',
        'siemens': 'SIEMENS.NS',
        'abb': 'ABB.NS',
        'bhel': 'BHEL.NS',
        'divi': 'DIVISLAB.NS',
        'cipla': 'CIPLA.NS',
        'lupin': 'LUPIN.NS',
        'biocon': 'BIOCON.NS',
        'apollo hospitals': 'APOLLOHOSP.NS',
        'fortis': 'FORTIS.NS',
        'indigo': 'INDIGO.NS',
        'spicejet': 'SPICEJET.NS',
        'irctc': 'IRCTC.NS',
        'dlf': 'DLF.NS',
        'oberoi': 'OBEROIRLTY.NS',
        'godrej properties': 'GODREJPROP.NS',
        'brigade': 'BRIGADE.NS',
        'tech mahindra': 'TECHM.NS',
        'mindtree': 'LTIM.NS',
        'mphasis': 'MPHASIS.NS',
        'persistent': 'PERSISTENT.NS',
        'zee': 'ZEEL.NS',
        'pvr': 'PVR.NS',
        'dish tv': 'DISHTV.NS'
    }
    
    # Normalize company name
    company_lower = company_name.lower().strip()
    
    # Direct lookup
    if company_lower in ticker_map:
        return {
            'ticker': ticker_map[company_lower],
            'company': company_name,
            'confidence': 'high',
            'source': 'Direct Mapping'
        }
    
    # Partial matching
    for key, ticker in ticker_map.items():
        if key in company_lower or company_lower in key:
            return {
                'ticker': ticker,
                'company': company_name,
                'confidence': 'medium',
                'source': 'Partial Match'
            }
    
    # If no match, assume user entered ticker directly
    ticker = company_name.strip().upper()
    if not ticker.endswith(('.NS', '.BO')):
        ticker = f"{ticker}.NS"
    
    return {
        'ticker': ticker,
        'company': company_name,
        'confidence': 'assumed',
        'source': 'Direct Input'
    }


def get_ticker_info(search_query: str, use_perplexity: bool = False) -> dict:
    """
    Main function to get ticker information
    
    Args:
        search_query: Company name or ticker
    
    Returns:
        Dictionary with ticker information
    """
    if not search_query or not search_query.strip():
        return None
    
    # Use Perplexity only if explicitly requested and key present
    if use_perplexity:
        return search_ticker_perplexity(search_query)

    # Default to fallback/direct mapping
    return search_ticker_fallback(search_query)
