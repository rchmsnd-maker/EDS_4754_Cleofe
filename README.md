# AEROSCAN for SCADA Analytics and Power Curve Anomaly Detection in Wind Turbines

## Project Description

AEROSCAN (Automated Energy Resource Observation) is a Python-based engineering analytics system developed for automated SCADA (Supervisory Control and Data Acquisition) data analysis and wind turbine power curve anomaly detection. The project focuses on monitoring wind turbine operational behavior using statistical analytics, visualization techniques, anomaly detection, and predictive modeling.

Abstract— Wind energy systems play an important role in sustainable power generation, increasing the need for intelligent monitoring and predictive maintenance solutions for modern wind turbines in today’s time. With that mentioned feasibility, this study presents AEROSCAN (Automated Energy Resource Observation) for SCADA Analytics and Power Curve Anomaly Detection in Wind Turbines, a Python-based study designed to automate the analysis of wind turbine Supervisory Control and Data Acquisition (SCADA) data. The system integrates data ingestion, preprocessing, statistical analysis, anomaly detection, visualization, and predictive modeling into a unified engineering pipeline. A dataset containing 50,530 SCADA records was analyzed, including wind speed, LV ActivePower, wind direction, and theoretical power curve measurements. Preprocessing techniques such as duplicate removal, datatype correction, missing-value handling, Interquartile Range (IQR)-based filtering, and a custom Power Curve Consistency Filter (PCCF) were implemented to improve data reliability and identify abnormal turbine behavior. Statistical analysis revealed a strong positive correlation (r = 0.9128) between wind speed and generated power output, confirming expected wind turbine power curve characteristics. Advanced visualizations were utilized to interpret operational patterns and detect anomalies such as power dropouts during favorable wind conditions. A regression-based predictive model demonstrated reliable forecasting capability for wind turbine performance monitoring and renewable energy optimization. The findings express the effectiveness of intelligent SCADA analytics for renewable energy optimization, predictive maintenance, operational diagnostics, and anomaly-aware monitoring in modern wind energy systems.

The system processes real-world wind turbine SCADA datasets containing operational parameters such as:

- Wind Speed
- LV ActivePower
- Wind Direction
- Theoretical Power Curve
- Environmental Measurements

The framework integrates automated data cleaning, statistical analysis, correlation analysis, outlier detection, visualization generation, and machine learning prediction into a unified engineering pipeline.

AEROSCAN implements:
- Modular Python architecture
- NumPy-based statistical computation
- Data preprocessing and filtering
- IQR-based anomaly detection
- Power Curve Consistency Filtering (PCCF)
- Static and animated visualizations
- Regression-based predictive modeling

The project supports renewable energy optimization, predictive maintenance, operational diagnostics, and intelligent monitoring of wind turbine systems.

---

# Features

- Automated SCADA Data Cleaning
- Statistical Analysis using NumPy
- Correlation Analysis
- Comparative Analysis
- IQR-Based Outlier Detection
- Power Curve Consistency Filter (PCCF)
- Static Engineering Visualizations
- Animated Graphical Analysis
- Predictive Modeling for Power Output
- Modular and Scalable Architecture

---

# Technologies Used

- Python 3
- NumPy
- Pandas
- SciPy
- Matplotlib
- Plotly
- Scikit-learn