# ---------------------------------------------
# CS 767 – Assignment 1: Decision Trees
# King County Housing Data
# ---------------------------------------------

# Import standard libraries
import pandas as pd
import sys

import seaborn as sns
import matplotlib.pyplot as plt

from sklearn.preprocessing import LabelEncoder
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeRegressor, plot_tree
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import numpy as np

if __name__ == "__main__":

    # Load dataset into a Pandas DataFrame
    df = pd.read_csv(sys.argv[1])

    # Display basic info about the dataset
    print("✅ Data successfully loaded!")
    print("Shape of dataset:", df.shape)
    print("\nPreview of first 5 rows:")
    print(df.head())

    # Check for missing values
    print("\nMissing values per column:")
    print(df.isnull().sum())

    # Quick look at data types
    print("\nColumn data types:")
    print(df.dtypes)

    # ---------------------------------------------
    # Data Cleaning 
    # ---------------------------------------------

    # Drop unnecessary or identifier columns
    disregard_features = ['lat','long','sqft_living15','sqft_lot15','id'] 
    for col_name in disregard_features:
        df = df.drop(col_name, axis=1)

    # ---------------------------------------------
    # Try #1: Primitive Decision Tree with 
    # No Feature Engineering or Hyperparameter 
    # Optimization
    # ---------------------------------------------
    selected_features = [
        'sqft_living',
        'grade',
        'bathrooms',
        'sqft_lot',
        'bedrooms',
        'floors',
        'waterfront',
        'condition',
        'yr_built',
        'sqft_basement',
        'yr_renovated'
    ]

    df_try1 = df[selected_features + ['price']]

    # Check correlations to identify strongest features
    correlations = df_try1.corr(numeric_only=True)['price'].sort_values(ascending=False)
    print("\nTry 1 correlated features with 'price':")
    print(correlations.head(10))

    plt.figure(figsize=(12, 8))
    sns.heatmap(df_try1.corr(numeric_only=True), cmap="coolwarm", annot=True)
    plt.title("Try 1 Correlation Heatmap of Housing Features")
    plt.show()

    plt.figure(figsize=(15, 10))

    # Define input (X) and target (y)
    X = df[selected_features]
    y = df['price']

    print("\nSelected features for modeling:")
    print(selected_features)

    # Split data into training and test sets
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    # ---------------------------------------------
    # Train Primitive Model 
    # ---------------------------------------------
    model_try1 = DecisionTreeRegressor(max_depth=5, random_state=42)
    model_try1.fit(X_train, y_train)
    y_pred_try1 = model_try1.predict(X_test)

    mae = mean_absolute_error(y_test, y_pred_try1)
    rmse = np.sqrt(mean_squared_error(y_test, y_pred_try1))
    r2 = r2_score(y_test, y_pred_try1)

    print("\n🌟 Primitive Decision Tree Model Performance:")
    print(f"Max Depth: 5")
    print(f"Mean Absolute Error (MAE): ${mae:,.0f}")
    print(f"Root Mean Squared Error (RMSE): ${rmse:,.0f}")
    print(f"R² Score: {r2:.3f}")

    # ---------------------------------------------
    # Feature Importance (Final Model)
    # ---------------------------------------------
    feature_importance = pd.DataFrame({
        'Feature': X.columns,
        'Importance': model_try1.feature_importances_
    }).sort_values(by='Importance', ascending=False)

    print("\nTop 5 Most Important Features:")
    print(feature_importance.head(5).to_string(index=False))

    sns.barplot(x='Importance', y='Feature', data=feature_importance, palette='viridis')
    plt.title(f"Feature Importances (Try 1 Decision Tree, Depth=5)")
    plt.xlabel("Importance Score")
    plt.ylabel("Feature")
    plt.show()

    # ---------------------------------------------
    # Visualize Optimal Tree Structure (Truncated)
    # ---------------------------------------------
    plt.figure(figsize=(20, 10))
    plot_tree(
        model_try1,
        feature_names=X.columns,
        filled=True,
        rounded=True,
        fontsize=8,
        max_depth=5 
    )
    plt.title(f"Primitive Decision Tree Structure (max_depth=5)")
    plt.show()

    # ---------------------------------------------
    # Try #2 Removing Price Outliers
    # Feauture Engineering on the Age of the Listing
    # Hyperparameter Optimization
    # ---------------------------------------------

    # Create a modified Data Feature based on year built, year listed, year renovated
    if 'date' in df.columns:
        # Convert 'date' to datetime
        df['date'] = pd.to_datetime(df['date'])

        # Extract useful time-based features
        df['year_sold'] = df['date'].dt.year
        df['month_sold'] = df['date'].dt.month

        # Create a new feature: 'age_at_sale' = house age at time of sale
        df['age_at_sale'] = df['year_sold'] - df['yr_built']

        # For houses that were renovated, adjust age to reflect renovation year
        df.loc[df['yr_renovated'] > 0, 'age_at_sale'] = df['year_sold'] - df['yr_renovated']

        # Drop the original 'date' column (we’ve extracted its value)
        df = df.drop('date', axis=1)

    # ---------------------------------------------
    # Boxplot for Target Variable: Price
    # ---------------------------------------------

    plt.figure(figsize=(10, 6))
    sns.boxplot(y=df['price'], color='skyblue')
    plt.title("Distribution of Home Sale Prices (Pre Outlier Filter)")
    plt.ylabel("Sale Price (USD)")
    plt.xlabel("")
    plt.grid(axis='y', linestyle='--', alpha=0.7)
    plt.show()

    # Summary statistics on Price
    print("\nSummary statistics for Sale Price:")
    print(df['price'].describe().apply(lambda x: f"{x:,.0f}"))

    # ---------------------------------------------
    # Identify Outliers in the Target Variable (Price)
    # ---------------------------------------------

    Q1 = df['price'].quantile(0.25)
    Q3 = df['price'].quantile(0.75)
    IQR = Q3 - Q1

    lower_bound = Q1 - 1.5 * IQR
    upper_bound = Q3 + 1.5 * IQR

    # Boolean mask for outliers
    outliers = (df['price'] < lower_bound) | (df['price'] > upper_bound)

    num_outliers = outliers.sum()
    total_points = df.shape[0]
    percent_outliers = (num_outliers / total_points) * 100

    print(f"Q1 (25th percentile): ${Q1:,.0f}")
    print(f"Q3 (75th percentile): ${Q3:,.0f}")
    print(f"IQR: ${IQR:,.0f}")
    print(f"Lower bound: ${lower_bound:,.0f}")
    print(f"Upper bound: ${upper_bound:,.0f}")
    print(f"\nNumber of outliers: {num_outliers:,} ({percent_outliers:.2f}% of total data)")

    # Keep only rows within bounds
    df = df[(df['price'] >= lower_bound) & (df['price'] <= upper_bound)]

    plt.figure(figsize=(10, 6))
    sns.boxplot(y=df['price'], color='skyblue')
    plt.title("Distribution of Home Sale Prices (Post Outlier Filter)")
    plt.ylabel("Sale Price (USD)")
    plt.xlabel("")
    plt.grid(axis='y', linestyle='--', alpha=0.7)
    plt.show()

    # Choose top predictive features based on correlation + domain knowledge
    selected_features = [
        'sqft_living',
        'grade',
        'bathrooms',
        'sqft_lot',
        'bedrooms',
        'floors',
        'waterfront',
        'condition',
        'sqft_basement',
        'age_at_sale'
    ]

    df_try2 = df[selected_features + ['price']]

    # Check correlations to identify strongest features
    correlations = df_try2.corr(numeric_only=True)['price'].sort_values(ascending=False)
    print("\nTry 2 correlated features with 'price':")
    print(correlations.head(10))

    plt.figure(figsize=(12, 8))
    sns.heatmap(df_try2.corr(numeric_only=True), cmap="coolwarm", annot=True)
    plt.title("Try 2 Correlation Heatmap of Housing Features")
    plt.show()

    # plt.figure(figsize=(15, 10))

    # for i, feature in enumerate(selected_features, 1):
    #     plt.subplot(2, 3, i)
    #     sns.scatterplot(data=df, x=feature, y='price', alpha=0.5)
    #     plt.title(f"{feature} vs. Price")

    # plt.tight_layout()
    # plt.show()

    # Define input (X) and target (y)
    X = df[selected_features]
    y = df['price']

    print("\nTry 2 Selected features for modeling:")
    print(selected_features)

    # Split data into training and test sets
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

# ---------------------------------------------
# Evaluate Decision Tree Performance for Multiple Depths
# ---------------------------------------------
max_depth_values = range(1, 21)  # you can adjust the range
mae_scores, rmse_scores, r2_scores = [], [], []

for depth in max_depth_values:
    dt_model = DecisionTreeRegressor(max_depth=depth, random_state=42)
    dt_model.fit(X_train, y_train)
    y_pred = dt_model.predict(X_test)
    
    mae = mean_absolute_error(y_test, y_pred)
    rmse = np.sqrt(mean_squared_error(y_test, y_pred))
    r2 = r2_score(y_test, y_pred)
    
    mae_scores.append(mae)
    rmse_scores.append(rmse)
    r2_scores.append(r2)

# Create performance summary DataFrame
results_df = pd.DataFrame({
    'Max Depth': max_depth_values,
    'MAE': mae_scores,
    'RMSE': rmse_scores,
    'R²': r2_scores
})

print("\n📊 Try 2 Model Performance Across Tree Depths:")
print(results_df)

# Plot R² vs. Depth
plt.figure(figsize=(8,5))
plt.plot(max_depth_values, r2_scores, marker='o', label='R² (Test)')
plt.plot(max_depth_values, [dt_model.fit(X_train, y_train).score(X_train, y_train) for depth in max_depth_values], 
         linestyle='--', color='gray', label='R² (Train)')
plt.title("Try 2 Performance vs. Max Depth")
plt.xlabel("Tree Depth")
plt.ylabel("R² Score")
plt.legend()
plt.grid(True)
plt.show()

# Find best depth
best_depth_index = np.argmax(r2_scores)
best_depth = max_depth_values[best_depth_index]
print(f"\n✅ Optimal max_depth: {best_depth} (R² = {r2_scores[best_depth_index]:.3f})")

# ---------------------------------------------
# Train Final Model with Optimal Depth
# ---------------------------------------------
final_model = DecisionTreeRegressor(max_depth=best_depth, random_state=42)
final_model.fit(X_train, y_train)
y_pred_final = final_model.predict(X_test)

mae = mean_absolute_error(y_test, y_pred_final)
rmse = np.sqrt(mean_squared_error(y_test, y_pred_final))
r2 = r2_score(y_test, y_pred_final)

print("\n🌟 Try 2 Decision Tree Model Performance:")
print(f"Max Depth: {best_depth}")
print(f"Mean Absolute Error (MAE): ${mae:,.0f}")
print(f"Root Mean Squared Error (RMSE): ${rmse:,.0f}")
print(f"R² Score: {r2:.3f}")

# ---------------------------------------------
# Feature Importance (Final Model)
# ---------------------------------------------
feature_importance = pd.DataFrame({
    'Feature': X.columns,
    'Importance': final_model.feature_importances_
}).sort_values(by='Importance', ascending=False)

print("\nTop 5 Most Important Features (Try 2):")
print(feature_importance.head(5).to_string(index=False))

plt.figure(figsize=(10, 6))
sns.barplot(x='Importance', y='Feature', data=feature_importance, palette='viridis')
plt.title(f"Feature Importances (Try 2, Depth={best_depth})")
plt.xlabel("Importance Score")
plt.ylabel("Feature")
plt.show()

# ---------------------------------------------
# Visualize Optimal Tree Structure (Truncated)
# ---------------------------------------------
plt.figure(figsize=(20, 10))
plot_tree(
    final_model,
    feature_names=X.columns,
    filled=True,
    rounded=True,
    fontsize=8,
    max_depth=best_depth if best_depth < 6 else 5  # limit display for readability
)
plt.title(f"Try 2 Tree Structure (max_depth={best_depth})")
plt.show()

# ---------------------------------------------
# Try #3 – Add Geographic Information (Zipcode)
# ---------------------------------------------

print("\n🚀 Try #3: Including Geographic Information (Zipcode)\n")

mean_price_by_zip = df.groupby('zipcode')['price'].mean().to_dict()
df['zipcode_mean_price'] = df['zipcode'].map(mean_price_by_zip)

 # Choose top predictive features based on correlation + domain knowledge
selected_features = [
    'sqft_living',
    'grade',
    'bathrooms',
    'sqft_lot',
    'bedrooms',
    'floors',
    'waterfront',
    'condition',
    'sqft_basement',
    'age_at_sale',
    'zipcode_mean_price'
]

df_try3 = df[selected_features + ['price']]

# Check correlations to identify strongest features
correlations = df_try3.corr(numeric_only=True)['price'].sort_values(ascending=False)
print("\nTry 3 correlated features with 'price':")
print(correlations.head(10))

plt.figure(figsize=(12, 8))
sns.heatmap(df_try3.corr(numeric_only=True), cmap="coolwarm", annot=True)
plt.title("Try 3 Correlation Heatmap of Housing Features")
plt.show()

# Define input (X) and target (y)
X = df[selected_features]
y = df['price']

print("\nTry 3 Selected features for modeling:")
print(selected_features)

# Split data into training and test sets
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# ---------------------------------------------
# Evaluate Decision Tree Performance for Multiple Depths
# ---------------------------------------------
max_depth_values = range(1, 21)  # you can adjust the range
mae_scores, rmse_scores, r2_scores = [], [], []

for depth in max_depth_values:
    dt_model = DecisionTreeRegressor(max_depth=depth, random_state=42)
    dt_model.fit(X_train, y_train)
    y_pred = dt_model.predict(X_test)
    
    mae = mean_absolute_error(y_test, y_pred)
    rmse = np.sqrt(mean_squared_error(y_test, y_pred))
    r2 = r2_score(y_test, y_pred)
    
    mae_scores.append(mae)
    rmse_scores.append(rmse)
    r2_scores.append(r2)

# Create performance summary DataFrame
results_df = pd.DataFrame({
    'Max Depth': max_depth_values,
    'MAE': mae_scores,
    'RMSE': rmse_scores,
    'R²': r2_scores
})

print("\n📊 Try 3 Model Performance Across Tree Depths:")
print(results_df)

# Plot R² vs. Depth
plt.figure(figsize=(8,5))
plt.plot(max_depth_values, r2_scores, marker='o', label='R² (Test)')
plt.plot(max_depth_values, [dt_model.fit(X_train, y_train).score(X_train, y_train) for depth in max_depth_values], 
         linestyle='--', color='gray', label='R² (Train)')
plt.title("Try 3 Decision Tree Performance vs. Max Depth")
plt.xlabel("Tree Depth")
plt.ylabel("R² Score")
plt.legend()
plt.grid(True)
plt.show()

# Find best depth
best_depth_index = np.argmax(r2_scores)
best_depth = max_depth_values[best_depth_index]
print(f"\n✅ Optimal max_depth: {best_depth} (R² = {r2_scores[best_depth_index]:.3f})")

# ---------------------------------------------
# Train Final Model with Optimal Depth
# ---------------------------------------------
final_model = DecisionTreeRegressor(max_depth=best_depth, random_state=42)
final_model.fit(X_train, y_train)
y_pred_final = final_model.predict(X_test)

mae = mean_absolute_error(y_test, y_pred_final)
rmse = np.sqrt(mean_squared_error(y_test, y_pred_final))
r2 = r2_score(y_test, y_pred_final)

print("\n🌟 Try 3 Decision Tree Model Performance:")
print(f"Max Depth: {best_depth}")
print(f"Mean Absolute Error (MAE): ${mae:,.0f}")
print(f"Root Mean Squared Error (RMSE): ${rmse:,.0f}")
print(f"R² Score: {r2:.3f}")

# ---------------------------------------------
# Feature Importance (Final Model)
# ---------------------------------------------
feature_importance = pd.DataFrame({
    'Feature': X.columns,
    'Importance': final_model.feature_importances_
}).sort_values(by='Importance', ascending=False)

print("\nTop 5 Most Important Features (Try 3):")
print(feature_importance.head(5).to_string(index=False))

plt.figure(figsize=(10, 6))
sns.barplot(x='Importance', y='Feature', data=feature_importance, palette='viridis')
plt.title(f"Feature Importances (Try 3, Depth={best_depth})")
plt.xlabel("Importance Score")
plt.ylabel("Feature")
plt.show()

# ---------------------------------------------
# Visualize Optimal Tree Structure (Truncated)
# ---------------------------------------------
plt.figure(figsize=(20, 10))
plot_tree(
    final_model,
    feature_names=X.columns,
    filled=True,
    rounded=True,
    fontsize=8,
    max_depth=best_depth if best_depth < 6 else 5  # limit display for readability
)
plt.title(f"Try 3 Tree Structure (max_depth={best_depth})")
plt.show()

# ---------------------------------------------
#  INCONSISTENT DATA
# ---------------------------------------------

df_inconsistent = df.copy()

# Determine number of rows to corrupt (~5%)
num_rows = int(0.05 * len(df_inconsistent))

# Randomly choose indices to alter
np.random.seed(42)  # for reproducibility
indices_to_alter = np.random.choice(df_inconsistent.index, size=num_rows, replace=False)

# Introduce inconsistencies
for idx in indices_to_alter:
    # Contradictory features: very large sqft but few bedrooms
    df_inconsistent.at[idx, 'sqft_living'] = np.random.randint(3000, 10000)
    df_inconsistent.at[idx, 'bedrooms'] = np.random.randint(1, 3)

    # Impossible or negative values
    df_inconsistent.at[idx, 'bathrooms'] = np.random.choice([-1, 0, 10])
    df_inconsistent.at[idx, 'floors'] = np.random.choice([-1, 0, 5])

    # Target variable conflict: small home with very high price, large home with very low price
    if df_inconsistent.at[idx, 'sqft_living'] < 1000:
        df_inconsistent.at[idx, 'price'] = np.random.randint(800000, 2000000)
    else:
        df_inconsistent.at[idx, 'price'] = np.random.randint(50000, 150000)

df_incon = df[selected_features + ['price']]

# Check correlations to identify strongest features
correlations = df_incon.corr(numeric_only=True)['price'].sort_values(ascending=False)
print("\nInconsistent Data correlated features with 'price':")
print(correlations.head(10))

plt.figure(figsize=(12, 8))
sns.heatmap(df_incon.corr(numeric_only=True), cmap="coolwarm", annot=True)
plt.title("Inconsistent Data Correlation Heatmap of Housing Features")
plt.show()

# Define input (X) and target (y)
X = df_inconsistent[selected_features]
y = df_inconsistent['price']

print("\nInconsistent Data Selected features for modeling:")
print(selected_features)

# Split data into training and test sets
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# ---------------------------------------------
# Evaluate Decision Tree Performance for Multiple Depths
# ---------------------------------------------
max_depth_values = range(1, 21)  # you can adjust the range
mae_scores, rmse_scores, r2_scores = [], [], []

for depth in max_depth_values:
    dt_model = DecisionTreeRegressor(max_depth=depth, random_state=42)
    dt_model.fit(X_train, y_train)
    y_pred = dt_model.predict(X_test)
    
    mae = mean_absolute_error(y_test, y_pred)
    rmse = np.sqrt(mean_squared_error(y_test, y_pred))
    r2 = r2_score(y_test, y_pred)
    
    mae_scores.append(mae)
    rmse_scores.append(rmse)
    r2_scores.append(r2)

# Create performance summary DataFrame
results_df = pd.DataFrame({
    'Max Depth': max_depth_values,
    'MAE': mae_scores,
    'RMSE': rmse_scores,
    'R²': r2_scores
})

print("\n📊 Inconsistent Data Model Performance Across Tree Depths:")
print(results_df)

# Plot R² vs. Depth
plt.figure(figsize=(8,5))
plt.plot(max_depth_values, r2_scores, marker='o', label='R² (Test)')
plt.plot(max_depth_values, [dt_model.fit(X_train, y_train).score(X_train, y_train) for depth in max_depth_values], 
         linestyle='--', color='gray', label='R² (Train)')
plt.title("Inconsistent Data Decision Tree Performance vs. Max Depth")
plt.xlabel("Tree Depth")
plt.ylabel("R² Score")
plt.legend()
plt.grid(True)
plt.show()

# Find best depth
best_depth_index = np.argmax(r2_scores)
best_depth = max_depth_values[best_depth_index]
print(f"\n✅ Optimal max_depth: {best_depth} (R² = {r2_scores[best_depth_index]:.3f})")

# ---------------------------------------------
# Train Final Model with Optimal Depth
# ---------------------------------------------
final_model = DecisionTreeRegressor(max_depth=best_depth, random_state=42)
final_model.fit(X_train, y_train)
y_pred_final = final_model.predict(X_test)

mae = mean_absolute_error(y_test, y_pred_final)
rmse = np.sqrt(mean_squared_error(y_test, y_pred_final))
r2 = r2_score(y_test, y_pred_final)

print("\n🌟 Inconsistent Data Decision Tree Model Performance:")
print(f"Max Depth: {best_depth}")
print(f"Mean Absolute Error (MAE): ${mae:,.0f}")
print(f"Root Mean Squared Error (RMSE): ${rmse:,.0f}")
print(f"R² Score: {r2:.3f}")

# ---------------------------------------------
# Feature Importance (Final Model)
# ---------------------------------------------
feature_importance = pd.DataFrame({
    'Feature': X.columns,
    'Importance': final_model.feature_importances_
}).sort_values(by='Importance', ascending=False)

print("\nTop 5 Most Important Features (Inconsistent Data):")
print(feature_importance.head(5).to_string(index=False))

plt.figure(figsize=(10, 6))
sns.barplot(x='Importance', y='Feature', data=feature_importance, palette='viridis')
plt.title(f"Feature Importances (Inconsistent Data, Depth={best_depth})")
plt.xlabel("Importance Score")
plt.ylabel("Feature")
plt.show()

# ---------------------------------------------
# Visualize Optimal Tree Structure (Truncated)
# ---------------------------------------------
plt.figure(figsize=(20, 10))
plot_tree(
    final_model,
    feature_names=X.columns,
    filled=True,
    rounded=True,
    fontsize=8,
    max_depth=best_depth if best_depth < 6 else 5  # limit display for readability
)
plt.title(f"Inconsistent Data Tree Structure (max_depth={best_depth})")
plt.show()