# Fashion Marketing AI Dashboard 

An AI-powered dashboard for fashion marketing analytics, providing actionable insights through machine learning to optimize advertising campaigns and improve business process management.

##  Features

- ** Interactive Visualizations**: Customer demographics, engagement metrics, conversion funnels
- ** ML-Powered Predictions**: Customer segmentation and purchase behavior prediction
- ** Ad Effectiveness Analysis**: Content performance by customer segment
- ** BPM Impact**: Demonstrates how AI improves business processes
- ** ROI Analytics**: Campaign performance and return on investment metrics

##  Project Structure

```
.
├── dashboard.py              # Main Streamlit dashboard application
├── visualization.py          # Modular visualization functions (15+ plots)
├── ml_pipeline.py           # ML training pipeline with comprehensive visualizations
├── utils/
│   ├── data_loader.py       # Data and model loading utilities
│   └── ml_insights.py       # ML insights extraction functions
├── components/              # Dashboard page components (planned)
├── tests/                   # Test suite (planned)
├── ml_pipeline_outputs/     # Trained models and artifacts
│   ├── visualizations/      # All ML pipeline visualizations
│   ├── *.joblib            # Trained model files
│   └── model_card.json     # Model metadata
├── insights_report.md       # Detailed insights analysis
├── bpm_impact_analysis.md   # BPM impact documentation
└── requirements.txt         # Python dependencies
```

##  Quick Start

### Installation

```bash
# Install dependencies
pip install -r requirements.txt
```

### Running the Dashboard

```bash
# Launch the interactive dashboard
streamlit run dashboard.py
```

The dashboard will open in your browser at `http://localhost:8501`

### Running the ML Pipeline

```bash
# Train models and generate visualizations
python ml_pipeline.py
```

This will:
- Train multiple ML models (Random Forest, XGBoost)
- Generate comprehensive visualizations
- Save models to `ml_pipeline_outputs/`
- Create visualizations in `ml_pipeline_outputs/visualizations/`

##  Dashboard Pages

### 1.  Overview
- Key performance metrics (conversion rate, revenue, ROI)
- Customer segment insights
- Model performance summary

### 2.  Customer Demographics
- Age and gender distributions
- Segment-wise demographic breakdown
- Detailed statistics tables

### 3.  Engagement Metrics
- Customer journey funnel visualization
- Engagement by customer segment
- Feature correlation analysis

### 4.  Model Predictions
- Feature importance analysis
- Customer segment distributions
- Interactive prediction interface

### 5.  Ad Effectiveness
- Content performance by segment
- Style, color, and seasonal preferences
- High-value segment identification

### 6.  BPM Impact
- Business process improvements
- Testing methodology
- Measurable business impact metrics

##  ML Models

The project includes three main models:

1. **Random Forest Classifier** (Baseline)
   - Multi-class classification (Above Average, Average, Low)
   - 15 estimators, balanced class weights

2. **Best Random Forest** (Grid Search Optimized)
   - Hyperparameter tuned via GridSearchCV
   - 300 estimators, max depth 10

3. **XGBoost Classifier**
   - Gradient boosting implementation
   - Multi-class logarithmic loss optimization

4. **Random Forest Regressor**
   - Predicts purchase probability (0-1)
   - 200 estimators

##  Key Insights

The ML models identify:

- **Customer Segments**: Automatic categorization into purchase behavior groups
- **Key Drivers**: Top features influencing purchase decisions (Rating, Price, Past Purchases)
- **Content Preferences**: Which ad content resonates with each segment
- **Engagement Patterns**: How different segments interact with marketing content

See `insights_report.md` for detailed analysis.

##  BPM Impact

This dashboard demonstrates significant business process improvements:

- ** 95% reduction** in manual analysis time
- ** Data-driven** decision making vs. intuition-based
- ** Predictive** campaign planning vs. reactive adjustments
- ** Improved ROI** through targeted advertising

See `bpm_impact_analysis.md` for detailed analysis.

##  Testing

```bash
# Run all tests
pytest tests/ -v

# Run with coverage
pytest tests/ --cov=utils --cov=components --cov-report=html
```

Testing validates:
- Data loading functions
- ML insight extraction
- Visualization generation
- Dashboard component functionality

##  Data

The dashboard uses `synthetic_dataset.csv` containing:
- **1000 fashion products** with attributes (Brand, Category, Style, Color, Season)
- **Customer data** (Age, Gender, Past Purchases, Clicks, Session Time)
- **Engagement metrics** (Impressions, Purchase Probability, Purchase Flag)
- **Content attributes** (Reviews, Social Media, Influencers, Magazines)

##  Tech Stack

- **Framework**: Streamlit
- **ML**: scikit-learn, XGBoost
- **Visualization**: Plotly, Matplotlib, Seaborn
- **Data**: Pandas, NumPy
- **Testing**: Pytest

##  Key Files

- `visualization.py`: 15+ reusable plotting functions
- `ml_pipeline.py`: Complete ML training pipeline
- `dashboard.py`: Main interactive dashboard
- `utils/data_loader.py`: Model and data loading with caching
- `utils/ml_insights.py`: Insight extraction and analysis

##  Academic Context

This dashboard was developed as part of a BPM (Business Process Management) research project demonstrating how AI/ML can transform fashion marketing processes through:

1. **Automated Analysis**: Replacing manual segmentation with ML
2. **Predictive Insights**: Proactive campaign optimization
3. **Data-Driven Decisions**: Evidence-based marketing strategies
4. **Process Efficiency**: Significant time and cost savings

##  License

This project is for academic/educational purposes.

##  Contributing

This is a research project. For questions or suggestions, please open an issue.

##  Contact

For more information about this project, please refer to the accompanying research documentation.

---

**Built with ❤️ for Fashion Marketing Analytics**
