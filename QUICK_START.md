# 🚀 Quick Start Guide - Logistic Regression Demo

## What You Get
1. **project_dataset.csv** - Training data with 50 embedded systems projects
2. **logistic_regression_demo.py** - Complete interactive demo application

## Installation (One-Time Setup)

### Step 1: Install Required Packages
Open your terminal/command prompt and run:

```bash
pip install streamlit pandas numpy matplotlib seaborn scikit-learn
```

**Or install one by one if you get errors:**
```bash
pip install streamlit
pip install pandas
pip install numpy
pip install matplotlib
pip install seaborn
pip install scikit-learn
```

## Running the Demo

### Step 2: Place Files Together
Make sure both files are in the same folder:
```
your_folder/
├── project_dataset.csv
└── logistic_regression_demo.py
```

### Step 3: Run the Application
In your terminal, navigate to the folder and run:

```bash
streamlit run logistic_regression_demo.py
```

The app will automatically open in your web browser at `http://localhost:8501`

## Features

✅ **Interactive Prediction** - Adjust sliders to test different scenarios
✅ **Real-time Visualization** - See your input compared to training data
✅ **Model Insights** - Understand which features matter most
✅ **Performance Metrics** - View accuracy and confusion matrix
✅ **Smart Recommendations** - Get suggestions to improve project success
✅ **Data Explorer** - Browse and download the training dataset

## Troubleshooting

**Problem: "streamlit is not recognized"**
- Solution: Make sure you installed streamlit with `pip install streamlit`
- Try: `python -m streamlit run logistic_regression_demo.py`

**Problem: "No module named 'pandas'"**
- Solution: Install pandas with `pip install pandas`

**Problem: "project_dataset.csv not found"**
- Solution: Make sure the CSV file is in the same folder as the .py file

**Problem: Port already in use**
- Solution: Try a different port: `streamlit run logistic_regression_demo.py --server.port 8502`

## What the Model Does

The logistic regression model predicts whether an embedded systems project will:
- ✅ Finish **ON TIME** (label = 1)
- ⚠️ Be **LATE** (label = 0)

Based on 4 input features:
1. **Work Hours** - Hours worked this week
2. **Blocking Bugs** - Number of critical bugs
3. **Hardware Complexity** - Complexity score (0-10)
4. **Prior Experience** - Experience level (0-3)

## Understanding the Results

- **Accuracy**: ~80%+ on training data
- **Positive Coefficients** (green) → Increase success chance
- **Negative Coefficients** (red) → Decrease success chance
- **Confidence Level** → How certain the model is about its prediction

## Tips for Best Results

1. Start with default values (Work Hours: 10, Bugs: 3, etc.)
2. Adjust one slider at a time to see its impact
3. Check the scatter plot to see how your input compares
4. Follow the recommendations if predicted late

## Dataset Information

- **50 synthetic samples** representing typical embedded systems projects
- **Features** range from beginner to expert scenarios
- **Labels** assigned probabilistically based on feature values
- **Realistic noise** added to simulate real-world uncertainty

## For VS Code Users

1. Open the folder in VS Code
2. Open integrated terminal (Ctrl + ` or Cmd + `)
3. Run the streamlit command from the terminal
4. The browser will open automatically

## Need Help?

If you encounter any issues:
1. Make sure all packages are installed
2. Verify both files are in the same directory
3. Check that you're in the correct folder in your terminal
4. Try restarting your terminal/command prompt

---

**Enjoy exploring your Machine Learning demo! 🎉**
