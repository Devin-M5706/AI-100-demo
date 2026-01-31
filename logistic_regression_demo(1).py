"""
Embedded Systems Project Predictor
Logistic Regression Demo - Complete Standalone Version
Author: Computer Engineering Student
Date: January 30, 2026
"""

import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix
import warnings
warnings.filterwarnings('ignore')

# Set page configuration
st.set_page_config(
    page_title="Project Predictor",
    page_icon="🔬",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for better styling
st.markdown("""
    <style>
    .main {
        background-color: #f5f7fa;
    }
    .stMetric {
        background-color: white;
        padding: 15px;
        border-radius: 10px;
        box-shadow: 0 2px 4px rgba(0,0,0,0.1);
    }
    h1 {
        color: #1f4788;
    }
    h2 {
        color: #2c5aa0;
    }
    </style>
""", unsafe_allow_html=True)

@st.cache_data
def load_data():
    """Load the dataset from CSV file"""
    try:
        df = pd.read_csv('project_dataset.csv')
        return df
    except FileNotFoundError:
        st.error("❌ Error: 'project_dataset.csv' not found!")
        st.info("Make sure the CSV file is in the same directory as this script.")
        st.stop()

@st.cache_resource
def train_model(df):
    """Train the logistic regression model"""
    feature_names = ['hours_week', 'open_bugs', 'hw_complexity', 'prior_exp']
    
    # Separate features and target
    X = df[feature_names].values
    y = df['on_time'].values
    
    # Standardize features
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    
    # Train logistic regression model
    model = LogisticRegression(random_state=42, max_iter=1000, solver='lbfgs')
    model.fit(X_scaled, y)
    
    # Make predictions
    y_pred = model.predict(X_scaled)
    
    # Calculate metrics
    accuracy = accuracy_score(y, y_pred)
    conf_matrix = confusion_matrix(y, y_pred)
    
    return model, scaler, feature_names, accuracy, y_pred, conf_matrix

def make_prediction(model, scaler, hours, bugs, complexity, experience):
    """Make a prediction for given input features"""
    input_features = np.array([[hours, bugs, complexity, experience]])
    input_scaled = scaler.transform(input_features)
    
    prediction = model.predict(input_scaled)[0]
    probability = model.predict_proba(input_scaled)[0]
    
    return prediction, probability

def plot_scatter(df, hours, bugs):
    """Create scatter plot of hours vs bugs"""
    fig, ax = plt.subplots(figsize=(10, 6))
    
    # Separate data by outcome
    on_time = df[df['on_time'] == 1]
    late = df[df['on_time'] == 0]
    
    # Plot training data
    ax.scatter(late['hours_week'], late['open_bugs'], 
              c='#e74c3c', label='Late', alpha=0.6, s=120, edgecolors='black', linewidth=0.5)
    ax.scatter(on_time['hours_week'], on_time['open_bugs'], 
              c='#2ecc71', label='On Time', alpha=0.6, s=120, edgecolors='black', linewidth=0.5)
    
    # Plot current input
    ax.scatter(hours, bugs, c='#3498db', marker='*', s=600, 
              label='Your Input', edgecolors='black', linewidth=2, zorder=5)
    
    ax.set_xlabel('Work Hours per Week', fontsize=13, fontweight='bold')
    ax.set_ylabel('Number of Open Bugs', fontsize=13, fontweight='bold')
    ax.set_title('Project Outcomes: Work Hours vs Bugs', fontsize=15, fontweight='bold', pad=20)
    ax.legend(loc='upper right', fontsize=11, framealpha=0.9)
    ax.grid(True, alpha=0.3, linestyle='--')
    ax.set_xlim(-1, 21)
    ax.set_ylim(-1, 16)
    
    return fig

def plot_coefficients(model, feature_names):
    """Plot model coefficients"""
    coefficients = model.coef_[0]
    feature_labels = ['Work Hours', 'Blocking Bugs', 'HW Complexity', 'Prior Experience']
    
    fig, ax = plt.subplots(figsize=(10, 6))
    
    colors = ['#2ecc71' if c > 0 else '#e74c3c' for c in coefficients]
    bars = ax.barh(feature_labels, coefficients, color=colors, alpha=0.7, edgecolor='black', linewidth=1.5)
    
    ax.set_xlabel('Coefficient Value', fontsize=13, fontweight='bold')
    ax.set_title('Feature Impact on Project Success', fontsize=15, fontweight='bold', pad=20)
    ax.axvline(x=0, color='black', linestyle='-', linewidth=2)
    ax.grid(True, alpha=0.3, axis='x', linestyle='--')
    
    # Add value labels
    for i, (bar, coef) in enumerate(zip(bars, coefficients)):
        label_x = coef + (0.05 if coef > 0 else -0.05)
        ha = 'left' if coef > 0 else 'right'
        ax.text(label_x, i, f'{coef:.3f}', 
               va='center', ha=ha, fontsize=11, fontweight='bold')
    
    return fig

def plot_confusion_matrix(conf_matrix):
    """Plot confusion matrix"""
    fig, ax = plt.subplots(figsize=(8, 6))
    
    sns.heatmap(conf_matrix, annot=True, fmt='d', cmap='Blues', 
               xticklabels=['Late (0)', 'On Time (1)'],
               yticklabels=['Late (0)', 'On Time (1)'],
               ax=ax, cbar_kws={'label': 'Count'}, 
               annot_kws={'size': 14, 'weight': 'bold'},
               linewidths=2, linecolor='black')
    
    ax.set_xlabel('Predicted Label', fontsize=13, fontweight='bold')
    ax.set_ylabel('Actual Label', fontsize=13, fontweight='bold')
    ax.set_title('Confusion Matrix', fontsize=15, fontweight='bold', pad=20)
    
    return fig

def main():
    # Header
    st.title("🔬 Embedded Systems Project Predictor")
    st.markdown("### Predict whether your project will finish on time using Machine Learning")
    st.markdown("---")
    
    # Load data and train model
    with st.spinner("Loading data and training model..."):
        df = load_data()
        model, scaler, feature_names, accuracy, y_pred, conf_matrix = train_model(df)
    
    # Display metrics in columns
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        st.metric("🎯 Model Accuracy", f"{accuracy*100:.1f}%")
    with col2:
        st.metric("✅ On Time Projects", f"{df['on_time'].sum()}")
    with col3:
        st.metric("⚠️ Late Projects", f"{len(df) - df['on_time'].sum()}")
    with col4:
        st.metric("📊 Total Samples", f"{len(df)}")
    
    st.markdown("---")
    
    # Main content
    left_col, right_col = st.columns([1, 1.2])
    
    with left_col:
        st.header("📝 Input Project Parameters")
        st.markdown("Use the sliders below to describe your project:")
        
        # Input sliders
        hours_week = st.slider(
            "⏰ **Work Hours This Week**",
            min_value=0.0,
            max_value=20.0,
            value=10.0,
            step=0.5,
            help="Number of focused work hours in the past week"
        )
        
        open_bugs = st.slider(
            "🐛 **Open Blocking Bugs**",
            min_value=0,
            max_value=15,
            value=3,
            step=1,
            help="Number of currently open critical bugs"
        )
        
        hw_complexity = st.slider(
            "⚙️ **Hardware Complexity**",
            min_value=0,
            max_value=10,
            value=5,
            step=1,
            help="Complexity score based on number of peripherals/components"
        )
        
        prior_exp = st.slider(
            "🎓 **Prior Experience Level**",
            min_value=0,
            max_value=3,
            value=1,
            step=1,
            format="%d",
            help="Experience with similar platforms (0=Beginner, 3=Expert)"
        )
        
        # Experience level labels
        exp_labels = ["🔰 Beginner", "📚 Intermediate", "💪 Advanced", "🏆 Expert"]
        st.caption(f"Experience: {exp_labels[prior_exp]}")
        
        # Make prediction
        prediction, probability = make_prediction(
            model, scaler, hours_week, open_bugs, hw_complexity, prior_exp
        )
        
        # Display prediction
        st.markdown("---")
        st.header("🎯 Prediction Result")
        
        # Create prediction box
        if prediction == 1:
            st.success("### ✅ **Project will finish ON TIME!**")
            confidence = probability[1] * 100
            st.metric("Confidence Level", f"{confidence:.1f}%")
            st.progress(probability[1])
        else:
            st.error("### ⚠️ **Project likely to be LATE!**")
            confidence = probability[0] * 100
            st.metric("Confidence Level", f"{confidence:.1f}%")
            st.progress(probability[1])
        
        # Recommendations
        st.markdown("---")
        st.subheader("💡 Recommendations")
        
        if prediction == 0:
            recommendations = []
            if hours_week < 10:
                recommendations.append("⏰ Increase work hours (currently {:.1f}, aim for 10+)".format(hours_week))
            if open_bugs > 5:
                recommendations.append("🐛 Reduce blocking bugs (currently {}, aim for <5)".format(open_bugs))
            if hw_complexity > 6:
                recommendations.append("⚙️ Simplify hardware design if possible")
            if prior_exp < 2:
                recommendations.append("🎓 Seek mentorship or review documentation")
            
            if recommendations:
                for rec in recommendations:
                    st.warning(rec)
            else:
                st.info("Consider reviewing project scope and timeline.")
        else:
            st.success("🎉 Keep up the good work! Your project is on track.")
    
    with right_col:
        st.header("📊 Visualizations & Analysis")
        
        # Tabs for different visualizations
        tab1, tab2, tab3, tab4 = st.tabs([
            "📈 Scatter Plot", 
            "📊 Coefficients", 
            "🎯 Confusion Matrix",
            "📋 Data"
        ])
        
        with tab1:
            st.subheader("Work Hours vs Bugs Distribution")
            fig = plot_scatter(df, hours_week, open_bugs)
            st.pyplot(fig)
            plt.close()
            
            st.caption("The ⭐ star shows your current project parameters compared to training data.")
        
        with tab2:
            st.subheader("Feature Importance")
            fig = plot_coefficients(model, feature_names)
            st.pyplot(fig)
            plt.close()
            
            st.info(f"**Model Bias (Intercept):** {model.intercept_[0]:.3f}")
            st.caption("✅ Green bars increase success probability | 🔴 Red bars decrease it")
        
        with tab3:
            st.subheader("Model Performance Matrix")
            fig = plot_confusion_matrix(conf_matrix)
            st.pyplot(fig)
            plt.close()
            
            # Detailed metrics
            st.markdown("---")
            st.subheader("📈 Detailed Classification Metrics")
            
            report = classification_report(
                df['on_time'], y_pred,
                target_names=['Late', 'On Time'],
                output_dict=True
            )
            
            report_df = pd.DataFrame(report).transpose()
            st.dataframe(
                report_df.style.format("{:.2f}").background_gradient(cmap='RdYlGn'),
                use_container_width=True
            )
        
        with tab4:
            st.subheader("Training Dataset")
            
            # Show dataset with formatting
            display_df = df.copy()
            display_df['on_time'] = display_df['on_time'].map({0: '⚠️ Late', 1: '✅ On Time'})
            display_df.columns = ['Work Hours', 'Open Bugs', 'HW Complexity', 'Prior Exp', 'Status']
            
            st.dataframe(
                display_df.style.format({
                    'Work Hours': '{:.2f}',
                    'Open Bugs': '{:.0f}',
                    'HW Complexity': '{:.0f}',
                    'Prior Exp': '{:.0f}'
                }),
                use_container_width=True,
                height=400
            )
            
            # Download button
            csv = df.to_csv(index=False)
            st.download_button(
                label="⬇️ Download Dataset (CSV)",
                data=csv,
                file_name="project_dataset.csv",
                mime="text/csv"
            )
    
    # Footer with information
    st.markdown("---")
    st.header("ℹ️ About This Model")
    
    col1, col2 = st.columns(2)
    
    with col1:
        st.subheader("🔍 Input Features")
        st.markdown("""
        1. **Work Hours**: Weekly focused work time (0-20 hours)
        2. **Blocking Bugs**: Critical bugs preventing progress (0-15)
        3. **Hardware Complexity**: Number of peripherals/components (0-10)
        4. **Prior Experience**: Familiarity with platform (0-3 scale)
        """)
    
    with col2:
        st.subheader("🤖 Model Information")
        st.markdown(f"""
        - **Algorithm**: Logistic Regression
        - **Features**: 4 input variables
        - **Samples**: {len(df)} training examples
        - **Preprocessing**: StandardScaler normalization
        - **Accuracy**: {accuracy*100:.2f}%
        - **Threshold**: 0.5 probability cutoff
        """)
    
    # Sidebar with additional info
    with st.sidebar:
        st.header("📚 Quick Guide")
        st.markdown("""
        ### How to Use:
        1. Adjust the sliders to match your project
        2. View the prediction and confidence
        3. Check recommendations if needed
        4. Explore visualizations for insights
        
        ### Tips:
        - More work hours → Better outcome
        - Fewer bugs → Better outcome
        - Lower complexity → Better outcome
        - More experience → Better outcome
        
        ### Model Interpretation:
        The model predicts based on historical data from similar embedded systems projects.
        """)
        
        st.markdown("---")
        st.markdown("**📧 Questions?**")
        st.markdown("This is an educational ML demonstration for Computer Engineering coursework.")

if __name__ == "__main__":
    main()
