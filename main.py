# =========================================================
# FUNCTION 1: LOAD DATASET
# =========================================================

def load_dataset(file_path):

    """
    Loads the CSV dataset safely.
    """

    try:

        df = pd.read_csv(file_path)

        print("Dataset loaded successfully.")

        return df

    except FileNotFoundError:

        print("ERROR: File not found.")

        return None

    except Exception as e:

        print("Unexpected Error:", e)

        return None
# =========================================================
# FUNCTION 2: CLEAN DATASET
# =========================================================

def clean_dataset(df):

    """
    Cleans the dataset.
    """

    try:

        # Remove duplicates
        df = df.drop_duplicates()

        # Convert columns to numeric
        numeric_columns = [

            'Wind Speed',

            'LV ActivePower (kW)',

            'Theoretical_Power_Curve (KWh)',

            'Wind Direction (°)'
        ]

        for col in numeric_columns:

            df[col] = pd.to_numeric(
                df[col],
                errors='coerce'
            )

        # Remove missing values
        df = df.dropna()

        print("Dataset cleaned successfully.")

        return df

    except Exception as e:

        print("Cleaning Error:", e)

        return None
# =========================================================
# FUNCTION 3: UNIQUE FILTER
# =========================================================

def apply_unique_filter(df):

    """
    Filters:
    - January data only
    - Wind speed greater than 3 m/s
    """

    try:

        df['Timestamp'] = pd.to_datetime(
            df['Timestamp']
        )

        filtered_df = df[
            (df['Timestamp'].dt.month == 1) &
            (df['Wind Speed (m/s)'] > 3)
        ]

        print("Unique filter applied.")

        return filtered_df

    except Exception as e:

        print("Filtering Error:", e)

        return None
import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from scipy.stats import skew, kurtosis
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn import metrics

# =========================================================
# TITLE: DIRECTORY INITIALIZATION
# =========================================================
BASE_OUTPUT = "output"
SUBFOLDERS = {
    "descriptive": os.path.join(BASE_OUTPUT, "descriptive"),
    "distribution": os.path.join(BASE_OUTPUT, "distribution"),
    "correlation": os.path.join(BASE_OUTPUT, "correlation"),
    "comparative": os.path.join(BASE_OUTPUT, "comparative"),
    "predictive": os.path.join(BASE_OUTPUT, "predictive"),
    "trends": os.path.join(BASE_OUTPUT, "trends")
}

for folder in SUBFOLDERS.values():
    os.makedirs(folder, exist_ok=True)

print("Output folders created successfully.")

# =========================================================
# TITLE: DATA LOADING AND PREPROCESSING
# =========================================================
file_path = r"C:\Users\activity\EDS_4754_Cleofe\data\wind_turbine_scada_cleaned.csv"
df = pd.read_csv(file_path)

# Prepare Time Features
df['Date/Time'] = pd.to_datetime(df['Date/Time'], dayfirst=True)
df['Hour'] = df['Date/Time'].dt.hour
df['Month'] = df['Date/Time'].dt.month

print("Dataset loaded and time features engineered.")

# =========================================================
# DESCRIPTIVE STATISTICS GENERATION
# =========================================================
target_power = "LV ActivePower (kW)"
wind_speed = "Wind Speed (m/s)"

stats = df[[wind_speed, target_power]].describe()
stats.to_csv(os.path.join(SUBFOLDERS["descriptive"], "descriptive_stats.csv"))

metrics_summary = pd.DataFrame({
    "Metric": ["Skewness", "Correlation"],
    "Value": [round(skew(df[target_power]), 4), round(df[[wind_speed, target_power]].corr().iloc[0, 1], 4)]
})
metrics_summary.to_csv(os.path.join(SUBFOLDERS["descriptive"], "metrics_summary.csv"), index=False)

print(f"Descriptive tables saved to: {SUBFOLDERS['descriptive']}")

# =========================================================
# DISTRIBUTION VISUALIZATION (HISTOGRAM & BOXPLOT)
# =========================================================
col = 'LV ActivePower (kW)'
plt.figure(figsize=(10, 6))
sns.histplot(df[col], kde=True, color='royalblue')
plt.title(f'Distribution of {col}')
plt.savefig(os.path.join(SUBFOLDERS["distribution"], "power_distribution.png"))
plt.close()

plt.figure(figsize=(10, 5))
sns.boxplot(x=df[col], color='lightcoral')
plt.title(f'Outlier Detection: {col}')
plt.savefig(os.path.join(SUBFOLDERS["distribution"], "power_outliers.png"))
plt.close()

print(f"Distribution plots saved to: {SUBFOLDERS['distribution']}")

# =========================================================
# CORRELATION MATRIX AND REGRESSION ANALYSIS
# =========================================================
plt.figure(figsize=(10, 8))
sns.heatmap(df.select_dtypes(include=[np.number]).corr(), annot=True, cmap='RdBu_r')
plt.title('System Correlation Matrix')
plt.savefig(os.path.join(SUBFOLDERS["correlation"], "heatmap.png"))
plt.close()

sns.regplot(data=df, x='Wind Speed (m/s)', y='LV ActivePower (kW)', scatter_kws={'alpha':0.1})
plt.title('Wind Speed vs Active Power')
plt.savefig(os.path.join(SUBFOLDERS["correlation"], "regression_plot.png"))
plt.close()

print(f"Correlation analysis saved to: {SUBFOLDERS['correlation']}")

# =========================================================
# TITLE: COMPARATIVE PERFORMANCE ANALYSIS
# =========================================================
df['Time_Period'] = df['Hour'].apply(lambda x: 'Day' if 6 <= x <= 18 else 'Night')

plt.figure(figsize=(10, 6))
sns.violinplot(data=df, x='Time_Period', y='LV ActivePower (kW)', palette='Pastel1')
plt.title('Active Power Output: Day vs Night')
plt.savefig(os.path.join(SUBFOLDERS["comparative"], "day_night_comparison.png"))
plt.close()

print(f"Comparative analysis saved to: {SUBFOLDERS['comparative']}")

# =========================================================
# TITLE: PREDICTIVE MODELING AND ACCURACY EVALUATION
# =========================================================
X = df[['Wind Speed (m/s)', 'Wind Direction (°)']]
y = df['LV ActivePower (kW)']

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
model = LinearRegression().fit(X_train, y_train)
y_pred = model.predict(X_test)

plt.figure(figsize=(10, 6))
plt.scatter(y_test, y_pred, alpha=0.3, color='royalblue')
plt.plot([y_test.min(), y_test.max()], [y_test.min(), y_test.max()], color='red', lw=2)
plt.title('Actual vs Predicted Power Output')
plt.savefig(os.path.join(SUBFOLDERS["predictive"], "actual_vs_predicted.png"))
plt.close()

print(f"Model results saved to: {SUBFOLDERS['predictive']}")
# =========================================================
# TITLE: VIBRANT TIME-SERIES FEATURE TRENDS
# =========================================================
df_trend = df.iloc[::500, :].reset_index()
features = ['LV ActivePower (kW)', 'Wind Speed (m/s)', 'Theoretical_Power_Curve (KWh)']
colors = ['#00E676', '#2979FF', '#FF1744']

plt.figure(figsize=(14, 8))
for i, feature in enumerate(features):
    plt.plot(df_trend.index, df_trend[feature], label=feature, color=colors[i], linewidth=2)

plt.title('Vibrant Feature Trends Over Time')
plt.legend(loc='upper center', bbox_to_anchor=(0.5, -0.12), ncol=3)
plt.savefig(os.path.join(SUBFOLDERS["trends"], "feature_trends.png"), bbox_inches='tight')
plt.close()

print(f"Trend analysis saved to: {SUBFOLDERS['trends']}")

# =========================================================
# MODULE: POWER DISTRIBUTION & WIND SPEED TRENDS
# =========================================================

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import os

def run_performance_deep_dive(df, output_folder='output'):
    """
    1. Power Output Distribution: Analyzes the spread of electricity produced.
    2. Wind Speed Trend: Tracks how wind resources change over the year.
    """
    
    # --- 1. SETUP ---
    try:
        if not os.path.exists(output_folder):
            os.makedirs(output_folder, exist_ok=True)
    except PermissionError:
        output_folder = "."

    # Pre-process time
    df['Date/Time'] = pd.to_datetime(df['Date/Time'], format='%d %m %Y %H:%M')
    df = df.sort_values('Date/Time')

    # ---------------------------------------------------------
    # ANALYSIS 1: POWER OUTPUT DISTRIBUTION
    # ---------------------------------------------------------
    plt.figure(figsize=(10, 6))
    
    # Use a combined Histogram and KDE (Kernel Density Estimate)
    sns.histplot(df['LV ActivePower (kW)'], kde=True, color='#2ecc71', bins=40)
    
    # Statistical markers
    mean_p = df['LV ActivePower (kW)'].mean()
    plt.axvline(mean_p, color='red', linestyle='--', label=f'Average Power: {mean_p:.1f} kW')
    
    plt.title('POWER OUTPUT DISTRIBUTION ANALYSIS', fontsize=14, fontweight='bold')
    plt.xlabel('Active Power (kW)', fontsize=12)
    plt.ylabel('Frequency (Count)', fontsize=12)
    plt.legend()
    plt.grid(axis='y', alpha=0.3)
    
    power_dist_path = os.path.join(output_folder, 'power_distribution.png')
    plt.savefig(power_dist_path, bbox_inches='tight', dpi=300)
    plt.close()

    # ---------------------------------------------------------
    # ANALYSIS 2: WIND SPEED TRENDS (MONTHLY AVG)
    # ---------------------------------------------------------
    plt.figure(figsize=(12, 6))
    
    # Aggregate wind speed by month for a clear trend
    monthly_wind = df.groupby(df['Date/Time'].dt.month)['Wind Speed (m/s)'].mean()
    months = ['Jan', 'Feb', 'Mar', 'Apr', 'May', 'Jun', 'Jul', 'Aug', 'Sep', 'Oct', 'Nov', 'Dec']
    
    # Plotting the trend line with an area fill
    plt.plot(months, monthly_wind.values, marker='o', color='#3498db', linewidth=3, label='Avg Wind Speed')
    plt.fill_between(months, monthly_wind.values, color='#3498db', alpha=0.1)
    
    # Add data labels for clarity
    for i, v in enumerate(monthly_wind.values):
        plt.text(i, v + 0.1, f"{v:.2f}", ha='center', fontsize=10)

    plt.title('ANNUAL WIND SPEED TREND (MONTHLY AVERAGES)', fontsize=14, fontweight='bold')
    plt.xlabel('Month', fontsize=12)
    plt.ylabel('Average Wind Speed (m/s)', fontsize=12)
    plt.ylim(0, max(monthly_wind.values) + 2)
    plt.grid(True, linestyle=':', alpha=0.6)
    
    wind_trend_path = os.path.join(output_folder, 'wind_speed_trend.png')
    plt.savefig(wind_trend_path, bbox_inches='tight', dpi=300)
    plt.close()

    print(f"SUCCESS: Distribution and Trend images saved to '{output_folder}'")

# =========================================================
# MAIN EXECUTION
# =========================================================
if __name__ == "__main__":
    dataset_path = r'C:\Users\activity\EDS_4754_Cleofe\data\wind_turbine_scada_cleaned.csv'
    
    if os.path.exists(dataset_path):
        scada_df = pd.read_csv(dataset_path)
        run_performance_deep_dive(scada_df)
    else:
        print(f"Error: Dataset not found at {dataset_path}")

# =========================================================
# MODULE: ANIMATED RESULTS (SAVED TO OUTPUTS/ANIMATED)
# =========================================================

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import matplotlib.animation as animation
import seaborn as sns
import os

def run_animated_analysis_targeted(df, base_folder='outputs'):
    """
    Generates animations and saves them specifically into 'outputs/animated'.
    """
    
    # --- 1. SETUP TARGET DIRECTORY ---
    # Creates the subfolder structure: outputs/animated
    target_dir = os.path.join(base_folder, 'animated')
    
    try:
        if not os.path.exists(target_dir):
            os.makedirs(target_dir, exist_ok=True)
            print(f"Created directory: {target_dir}")
    except PermissionError:
        print("Permission Denied. Attempting to save in current working directory.")
        target_dir = "animated"
        if not os.path.exists(target_dir):
            os.makedirs(target_dir, exist_ok=True)

    # Prepare Data
    df['Date/Time'] = pd.to_datetime(df['Date/Time'], format='%d %m %Y %H:%M')
    df['Month'] = df['Date/Time'].dt.month
    df = df.sort_values('Date/Time')

    # ---------------------------------------------------------
    # ANIMATION 1: POWER OUTPUT DISTRIBUTION
    # ---------------------------------------------------------
    fig1, ax1 = plt.subplots(figsize=(10, 6))
    
    def update_dist(frame):
        ax1.clear()
        current_month = frame + 1
        subset = df[df['Month'] <= current_month]
        
        sns.histplot(subset['LV ActivePower (kW)'], kde=True, color='#2ecc71', ax=ax1, bins=30)
        
        ax1.set_title(f'POWER DISTRIBUTION GROWTH\n(Cumulative: Jan to Month {current_month})', fontweight='bold')
        ax1.set_xlabel('Active Power (kW)')
        ax1.set_xlim(0, df['LV ActivePower (kW)'].max())
        ax1.set_ylim(0, 10000) 

    print("Rendering Power Distribution Animation...")
    ani1 = animation.FuncAnimation(fig1, update_dist, frames=range(12), interval=500)
    ani1.save(os.path.join(target_dir, 'power_distribution_evolution.gif'), writer='pillow', dpi=85)
    plt.close()

    # ---------------------------------------------------------
    # ANIMATION 2: WIND SPEED TREND
    # ---------------------------------------------------------
    fig2, ax2 = plt.subplots(figsize=(10, 6))
    monthly_wind = df.groupby('Month')['Wind Speed (m/s)'].mean()
    months_labels = ['Jan', 'Feb', 'Mar', 'Apr', 'May', 'Jun', 'Jul', 'Aug', 'Sep', 'Oct', 'Nov', 'Dec']
    
    def update_trend(frame):
        ax2.clear()
        x_slice = months_labels[:frame+1]
        y_slice = monthly_wind.values[:frame+1]
        
        ax2.plot(x_slice, y_slice, marker='o', color='#3498db', linewidth=3)
        ax2.fill_between(x_slice, y_slice, color='#3498db', alpha=0.1)
        
        ax2.set_title('ANNUAL WIND SPEED TREND DEVELOPMENT', fontweight='bold')
        ax2.set_ylabel('Avg Wind Speed (m/s)')
        ax2.set_xlim(-0.5, 11.5)
        ax2.set_ylim(0, df['Wind Speed (m/s)'].mean() + 5)
        ax2.grid(True, linestyle=':', alpha=0.6)

    print("Rendering Wind Speed Trend Animation...")
    ani2 = animation.FuncAnimation(fig2, update_trend, frames=range(12), interval=400)
    ani2.save(os.path.join(target_dir, 'wind_trend_development.gif'), writer='pillow', dpi=85)
    plt.close()

    print(f"\nSUCCESS: Animations are saved in: {target_dir}")

# =========================================================
# MAIN EXECUTION
# =========================================================
if __name__ == "__main__":
    # Your specific data path
    dataset_path = r'C:\Users\activity\EDS_4754_Cleofe\data\wind_turbine_scada_cleaned.csv'
    # Your desired base output path
    output_base = r'C:\Users\activity\EDS_4754_Cleofe\output'
    
    if os.path.exists(dataset_path):
        scada_df = pd.read_csv(dataset_path)
        run_animated_analysis_targeted(scada_df, output_base)
    else:
        print(f"Error: Dataset not found at {dataset_path}")

