import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import json
import os
import io
import joblib
import numpy as np
from dotenv import load_dotenv
from sklearn.metrics import confusion_matrix
from groq import Groq

# ==========================================
# 🎨 UI CONFIGURATION & CSS
# ==========================================
st.set_page_config(
    page_title="AutoML Pro | Deep Vision", 
    layout="wide", 
    page_icon="⚡"
)

st.markdown("""
    <style>
    .main { background-color: #f8f9fa; }
    .stApp { background-color: #0e1117; color: #ffffff; }
    div.stButton > button:first-child {
        background-color: #FF4B4B; color: white; border-radius: 8px; 
        border: none; padding: 10px 20px; font-weight: bold; width: 100%;
    }
    div.stButton > button:hover { background-color: #FF2B2B; border: none; }
    </style>
    """, unsafe_allow_html=True)

# Load environment variables
load_dotenv()
GROQ_API_KEY = os.getenv("GROQ_API_KEY")

# ==========================================
# 🧠 OPTIMIZED HELPER FUNCTIONS
# ==========================================

@st.cache_resource
def get_groq_client():
    if not GROQ_API_KEY: return None
    return Groq(api_key=GROQ_API_KEY)

@st.cache_data
def load_data(file):
    return pd.read_csv(file)

@st.cache_data
def analyze_with_groq(df_head, columns, dtypes):
    """Cached AI Analysis"""
    client = get_groq_client()
    if not client: return {"error": "No API Key"}
    
    system_prompt = """
    You are a Senior Data Scientist. Analyze the dataset sample provided.
    You MUST return ONLY a valid JSON object.
    {
        "summary": "Short 1-sentence description.",
        "target_column": "Exact name of the target column.",
        "problem_type": "Classification" or "Regression",
        "is_time_series": true or false,
        "reasoning": "Why you chose this target."
    }
    """
    try:
        completion = client.chat.completions.create(
            model="llama-3.3-70b-versatile",
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": f"Data: {df_head}\nCols: {columns}\nTypes: {dtypes}"}
            ],
            temperature=0,
            response_format={"type": "json_object"}
        )
        return json.loads(completion.choices[0].message.content)
    except Exception as e:
        return {"error": str(e)}

@st.cache_data
def smart_data_preprocessing(df):
    """Cached Data Cleaning"""
    df = df.copy()
    
    # 1. Date Handling
    for col in df.columns:
        if df[col].dtype == 'object':
            try:
                df[col] = pd.to_datetime(df[col])
            except:
                pass
    
    # Extract features from Date columns
    date_cols = df.select_dtypes(include=['datetime64']).columns
    for col in date_cols:
        df[f'{col}_year'] = df[col].dt.year
        df[f'{col}_month'] = df[col].dt.month
        df[f'{col}_day'] = df[col].dt.day
        df = df.drop(columns=[col])
    
    # 2. Drop Duplicates
    df = df.drop_duplicates()
    
    # 3. Numeric Imputation
    num_cols = df.select_dtypes(include=['number']).columns
    df[num_cols] = df[num_cols].fillna(df[num_cols].mean())
    
    # 4. Categorical Imputation
    cat_cols = df.select_dtypes(include=['object']).columns
    for col in cat_cols:
        if not df[col].mode().empty:
            df[col] = df[col].fillna(df[col].mode()[0])
            
    return df

# ==========================================
# 🚀 MAIN APP LAYOUT
# ==========================================

with st.sidebar:
    st.image("https://cdn-icons-png.flaticon.com/512/2103/2103633.png", width=80)
    st.title("AutoML Pro")
    st.markdown("---")
    menu = st.radio("Workflow", ["📂 Upload & Analyze", "⚙️ Train & Visualize", "🔮 Predict"])
    st.markdown("---")
    if st.button("🔄 Reset App"):
        st.session_state.clear()
        st.rerun()

# Initialize Session State
if "df" not in st.session_state: st.session_state.df = None
if "clean_df" not in st.session_state: st.session_state.clean_df = None
if "ai_analysis" not in st.session_state: st.session_state.ai_analysis = None
if "best_model" not in st.session_state: st.session_state.best_model = None
if "compare_df" not in st.session_state: st.session_state.compare_df = None
if "test_data_predictions" not in st.session_state: st.session_state.test_data_predictions = None

# --- PAGE 1: UPLOAD & ANALYSIS ---
if menu == "📂 Upload & Analyze":
    st.markdown("# 📂 Intelligent Data Hub")
    
    file = st.file_uploader("Drop your dataset (CSV)", type=["csv"])
    
    if file:
        try:
            df = load_data(file)
            st.session_state.df = df
            
            tab1, tab2 = st.tabs(["📄 Raw Data", "📊 Deep Visual Analysis"])
            
            with tab1:
                st.dataframe(df.head(), use_container_width=True)
                st.caption(f"Shape: {df.shape[0]} rows, {df.shape[1]} columns")

                if st.button("🔍 Run AI Analysis", type="primary"):
                    with st.spinner("Analyzing data patterns..."):
                        sample = df.head(5).to_markdown()
                        analysis = analyze_with_groq(sample, list(df.columns), str(df.dtypes))
                        if "error" in analysis:
                            st.error(f"AI Error: {analysis['error']}")
                        else:
                            st.session_state.ai_analysis = analysis
                            st.toast("Analysis Complete!", icon="✅")

                if st.session_state.ai_analysis:
                    st.markdown("---")
                    res = st.session_state.ai_analysis
                    c1, c2, c3 = st.columns(3)
                    c1.metric("🎯 Target", res.get('target_column', 'Unknown'))
                    c2.metric("🏗️ Type", res.get('problem_type', 'Unknown'))
                    c3.metric("📈 Time Series", "Yes" if res.get('is_time_series') else "No")

            # --- DEEP VISUAL ANALYSIS TAB (FIXED) ---
            with tab2:
                st.subheader("📊 Deep Visual Analysis")

                # --- DESCRIPTIVE STATISTICS ---
                with st.expander("🔢 Descriptive Statistics (Mean, Std, Min/Max)", expanded=True):
                    # Numeric Statistics
                    st.markdown("### Numeric Summary")
                    num_df = df.describe().T
                    st.dataframe(num_df.style.background_gradient(cmap='Greys', axis=0), use_container_width=True)
                    
                    # Categorical Statistics
                    cat_cols = df.select_dtypes(include=['object', 'category']).columns
                    if len(cat_cols) > 0:
                        st.markdown("### Categorical Summary")
                        st.dataframe(df[cat_cols].describe().T, use_container_width=True)
                    else:
                        st.info("No categorical columns found.")
                
                # --- PERFORMANCE OPTIMIZATION ---
                if len(df) > 2500:
                    st.info(f"⚡ Dataset is large ({len(df)} rows). Plots below are downsampled to 2,500 points for speed.")
                    plot_df = df.sample(2500, random_state=42)
                else:
                    plot_df = df

                # 1. UNIVARIATE ANALYSIS
                with st.expander("① Univariate Analysis (Single Variable)", expanded=False):
                    col_u1, col_u2 = st.columns([1, 3])
                    with col_u1:
                        uni_var = st.selectbox("Select Variable", df.columns)
                        color_code = st.selectbox("Color By (Optional)", [None] + list(df.columns), index=0)
                    
                    with col_u2:
                        if pd.api.types.is_numeric_dtype(df[uni_var]):
                            fig = px.histogram(plot_df, x=uni_var, color=color_code, marginal="box", 
                                             template="plotly_dark", title=f"Distribution of {uni_var}")
                        else:
                            # FIX 1: Explicit column renaming for Categorical Data
                            val_counts = plot_df[uni_var].value_counts().reset_index()
                            val_counts.columns = ['Category', 'Count']
                            fig = px.bar(val_counts, x='Category', y='Count', 
                                       template="plotly_dark", title=f"Count of {uni_var}")
                        st.plotly_chart(fig, use_container_width=True)

                # 2. BIVARIATE ANALYSIS
                with st.expander("② Bivariate Analysis (Relationship Explorer)", expanded=False):
                    c1, c2, c3 = st.columns(3)
                    x_axis = c1.selectbox("X Axis", df.columns, index=0)
                    y_axis = c2.selectbox("Y Axis", df.columns, index=1 if len(df.columns) > 1 else 0)
                    z_axis = c3.selectbox("Color / Group", [None] + list(df.columns), index=0)
                    
                    chart_type = st.radio("Chart Type", ["Scatter Plot", "Box Plot", "Line Plot"], horizontal=True)

                    if chart_type == "Scatter Plot":
                        fig_bi = px.scatter(plot_df, x=x_axis, y=y_axis, color=z_axis, template="plotly_dark", title=f"{x_axis} vs {y_axis}")
                    elif chart_type == "Box Plot":
                        fig_bi = px.box(plot_df, x=x_axis, y=y_axis, color=z_axis, template="plotly_dark", title=f"Distribution of {y_axis} by {x_axis}")
                    else:
                        # Sort for line plot
                        line_data = plot_df.sort_values(by=x_axis)
                        fig_bi = px.line(line_data, x=x_axis, y=y_axis, color=z_axis, template="plotly_dark", title=f"Trend of {y_axis} over {x_axis}")
                    
                    st.plotly_chart(fig_bi, use_container_width=True)

                # 3. 3D MULTIVARIATE ANALYSIS
                with st.expander("③ 3D Multivariate Analysis", expanded=False):
                    c1, c2, c3 = st.columns(3)
                    x_3d = c1.selectbox("3D X Axis", df.columns, index=0)
                    y_3d = c2.selectbox("3D Y Axis", df.columns, index=1)
                    z_3d = c3.selectbox("3D Z Axis", df.columns, index=2 if len(df.columns) > 2 else 0)
                    
                    color_3d = st.selectbox("3D Color Dimension", [None] + list(df.columns))
                    
                    fig_3d = px.scatter_3d(plot_df, x=x_3d, y=y_3d, z=z_3d, color=color_3d, 
                                         template="plotly_dark", title="3D Interaction Plot")
                    st.plotly_chart(fig_3d, use_container_width=True)

                # 4. CORRELATION MATRIX
                with st.expander("④ Feature Correlation Heatmap", expanded=False):
                    num_data = df.select_dtypes(include=np.number)
                    if not num_data.empty:
                        corr = num_data.corr()
                        fig_corr = px.imshow(corr, text_auto=True, color_continuous_scale='RdBu_r', 
                                           template="plotly_dark", title="Correlation Matrix")
                        st.plotly_chart(fig_corr, use_container_width=True)
                    else:
                        st.warning("No numeric columns found for correlation.")

        except Exception as e:
            st.error(f"Error: {e}")

# --- PAGE 2: TRAINING ---
elif menu == "⚙️ Train & Visualize":
    st.markdown("# ⚙️ Model Training Studio")
    
    if st.session_state.df is None:
        st.warning("⚠️ Please upload data first.")
    else:
        # Cache the cleaning step
        if st.session_state.clean_df is None:
            st.session_state.clean_df = smart_data_preprocessing(st.session_state.df)
            
        clean_df = st.session_state.clean_df
        ai_config = st.session_state.ai_analysis
        
        c1, c2 = st.columns(2)
        default_target = 0
        if ai_config and ai_config.get('target_column') in clean_df.columns:
            default_target = list(clean_df.columns).index(ai_config['target_column'])
        
        target = c1.selectbox("Select Target", clean_df.columns, index=default_target)
        task_type = c2.selectbox("Select Task", ["Regression", "Classification"], 
                                 index=0 if ai_config and ai_config.get('problem_type') == "Regression" else 1)
        
        if st.button("🚀 Train Models (May take 30s)"):
            with st.spinner("Initializing AutoML Engine... (This happens only once)"):
                try:
                    if task_type == "Regression":
                        from pycaret.regression import setup, compare_models, pull, predict_model
                    else:
                        from pycaret.classification import setup, compare_models, pull, predict_model
                        
                    setup(data=clean_df, target=target, verbose=False, session_id=123, train_size=0.8)
                    best_model = compare_models()
                    results = pull()
                    holdout_pred = predict_model(best_model)
                    
                    st.session_state.best_model = best_model
                    st.session_state.compare_df = results
                    st.session_state.target_col = target
                    st.session_state.task_type = task_type
                    st.session_state.test_data_predictions = holdout_pred
                    
                    st.success("Training Complete!")
                    st.balloons()
                except Exception as e:
                    st.error(f"Training Failed: {e}")

        # VISUALIZATION
        if st.session_state.best_model:
            st.markdown("---")
            tabs = st.tabs(["🏆 Leaderboard", "📈 Graphs", "🔍 Features", "📉 Errors", "📥 Save"])
            
            with tabs[0]:
                st.dataframe(st.session_state.compare_df.style.highlight_max(axis=0))

            with tabs[1]:
                pred_df = st.session_state.test_data_predictions
                target_col = st.session_state.target_col
                # Identify label column safely
                label_cols = [c for c in pred_df.columns if 'prediction_label' in c or 'Label' in c]
                if not label_cols:
                    st.warning("Could not find prediction labels.")
                else:
                    label_col = label_cols[0]
                    
                    if len(pred_df) > 1000:
                        pred_df = pred_df.sample(1000).sort_index()

                    if st.session_state.task_type == "Regression":
                        fig = go.Figure()
                        fig.add_trace(go.Scatter(y=pred_df[target_col], mode='lines', name='Actual', line=dict(color='cyan')))
                        fig.add_trace(go.Scatter(y=pred_df[label_col], mode='lines', name='Predicted', line=dict(color='orange', dash='dash')))
                        fig.update_layout(title="Actual vs Predicted", template="plotly_dark")
                        st.plotly_chart(fig, use_container_width=True)
                    else:
                        df_melt = pred_df[[target_col, label_col]].melt(var_name='Type', value_name='Class')
                        fig = px.histogram(df_melt, x='Class', color='Type', barmode='group', template="plotly_dark")
                        st.plotly_chart(fig, use_container_width=True)

            with tabs[2]:
                model = st.session_state.best_model
                try:
                    if hasattr(model, 'feature_names_in_'):
                        cols = model.feature_names_in_
                    else:
                        cols = [c for c in clean_df.columns if c != target]
                    
                    if hasattr(model, 'feature_importances_'):
                        imps = model.feature_importances_
                    elif hasattr(model, 'coef_'):
                        imps = np.abs(model.coef_[0]) if len(model.coef_.shape) > 1 else np.abs(model.coef_)
                    else:
                        imps = []

                    if len(cols) == len(imps):
                        feat_df = pd.DataFrame({'Feature': cols, 'Importance': imps}).sort_values(by='Importance', ascending=False).head(10)
                        fig = px.bar(feat_df, x='Importance', y='Feature', orientation='h', template="plotly_dark", title="Top 10 Features")
                        st.plotly_chart(fig, use_container_width=True)
                except:
                    st.warning("Could not extract feature importance.")

            with tabs[3]:
                pred_df = st.session_state.test_data_predictions
                label_cols = [c for c in pred_df.columns if 'prediction_label' in c or 'Label' in c]
                if label_cols:
                    label_col = label_cols[0]
                    if st.session_state.task_type == "Regression":
                        pred_df['Res'] = pred_df[target_col] - pred_df[label_col]
                        fig = px.scatter(pred_df, x=label_col, y='Res', title="Residuals", template="plotly_dark")
                        fig.add_hline(y=0, line_dash="dash", line_color="red")
                        st.plotly_chart(fig, use_container_width=True)
                    else:
                        try:
                            cm = confusion_matrix(pred_df[target_col], pred_df[label_col])
                            fig = px.imshow(cm, text_auto=True, title="Confusion Matrix", template="plotly_dark")
                            st.plotly_chart(fig, use_container_width=True)
                        except: pass

            with tabs[4]:
                buffer = io.BytesIO()
                joblib.dump(st.session_state.best_model, buffer)
                buffer.seek(0)
                st.download_button("📥 Download .pkl", data=buffer, file_name="model.pkl")

# --- PAGE 3: PREDICTION ---
elif menu == "🔮 Predict":
    st.markdown("# 🔮 Interactive Prediction Lab")
    
    if not st.session_state.best_model:
        st.warning("Train a model first!")
    else:
        model = st.session_state.best_model
        df_ref = st.session_state.clean_df 
        target_col = st.session_state.target_col
        
        with st.form("pred_form"):
            st.write("Enter values:")
            input_data = {}
            cols = st.columns(3)
            features = [c for c in df_ref.columns if c != target_col]
            
            for i, col in enumerate(features):
                with cols[i % 3]:
                    if pd.api.types.is_numeric_dtype(df_ref[col]):
                        input_data[col] = st.number_input(col, value=float(df_ref[col].mean()))
                    else:
                        input_data[col] = st.selectbox(col, df_ref[col].unique())
            
            if st.form_submit_button("⚡ Predict"):
                try:
                    if st.session_state.task_type == "Regression":
                        from pycaret.regression import predict_model
                    else:
                        from pycaret.classification import predict_model
                        
                    input_df = pd.DataFrame([input_data])
                    pred_df = predict_model(model, data=input_df)
                    label_col = [c for c in pred_df.columns if 'prediction_label' in c or 'Label' in c][0]
                    st.markdown(f"### Predicted Result: **{pred_df[label_col].iloc[0]}**")
                except Exception as e:
                    st.error(f"Prediction Error: {e}")