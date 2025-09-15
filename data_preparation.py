import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
import joblib
import os

class DataPreparator:
    def __init__(self):
        self.scaler = StandardScaler()
        self.feature_names = None
        
    def load_data(self, train_path='boston_train.csv', test_path='boston_test.csv'):
        """Load training and test datasets"""
        try:
            self.train_data = pd.read_csv(train_path)
            self.test_data = pd.read_csv(test_path)
            print(f"Training data shape: {self.train_data.shape}")
            print(f"Test data shape: {self.test_data.shape}")
            return True
        except FileNotFoundError as e:
            print(f"Error loading files: {e}")
            return False
    
    def explore_data(self):
        """Perform basic data exploration"""
        print("\n=== DATA EXPLORATION ===")
        print("\nTraining Data Info:")
        print(self.train_data.info())
        
        print("\nFirst 5 rows of training data:")
        print(self.train_data.head())
        
        print("\nStatistical summary:")
        print(self.train_data.describe())
        
        print("\nMissing values in training data:")
        print(self.train_data.isnull().sum())
        
        print("\nMissing values in test data:")
        print(self.test_data.isnull().sum())
        
        # Feature descriptions
        feature_descriptions = {
            'crim': 'Per capita crime rate by town',
            'zn': 'Proportion of residential land zoned for lots over 25,000 sq.ft',
            'indus': 'Proportion of non-retail business acres per town',
            'chas': 'Charles River dummy variable (1 if tract bounds river; 0 otherwise)',
            'nox': 'Nitric oxides concentration (parts per 10 million)',
            'rm': 'Average number of rooms per dwelling',
            'age': 'Proportion of owner-occupied units built prior to 1940',
            'dis': 'Weighted distances to employment centres',
            'rad': 'Index of accessibility to radial highways',
            'tax': 'Full-value property-tax rate per $10,000',
            'ptratio': 'Pupil-teacher ratio by town',
            'black': 'Proportion of blacks by town',
            'lstat': 'Lower status of population (percent)',
            'medv': 'Median value of homes in $1000s (TARGET)'
        }
        
        print("\n=== FEATURE DESCRIPTIONS ===")
        for feature, description in feature_descriptions.items():
            print(f"{feature}: {description}")
    
    def prepare_features(self):
        """Prepare features for training and testing"""
        # Remove ID column and target variable for features
        feature_cols = [col for col in self.train_data.columns if col not in ['ID', 'medv']]
        self.feature_names = feature_cols
        
        # Prepare training features and target
        X_train = self.train_data[feature_cols].copy()
        y_train = self.train_data['medv'].copy()
        
        # Prepare test features
        X_test = self.test_data[feature_cols].copy()
        
        print(f"\nFeatures used: {feature_cols}")
        print(f"Number of features: {len(feature_cols)}")
        
        return X_train, y_train, X_test
    
    def scale_features(self, X_train, X_test):
        """Scale features using StandardScaler"""
        print("\n=== SCALING FEATURES ===")
        
        # Fit scaler on training data and transform both train and test
        X_train_scaled = self.scaler.fit_transform(X_train)
        X_test_scaled = self.scaler.transform(X_test)
        
        # Convert back to DataFrames
        X_train_scaled = pd.DataFrame(X_train_scaled, columns=X_train.columns, index=X_train.index)
        X_test_scaled = pd.DataFrame(X_test_scaled, columns=X_test.columns, index=X_test.index)
        
        print("Features scaled successfully!")
        return X_train_scaled, X_test_scaled
    
    def split_training_data(self, X_train, y_train, test_size=0.2, random_state=42):
        """Split training data into train and validation sets"""
        X_train_split, X_val, y_train_split, y_val = train_test_split(
            X_train, y_train, test_size=test_size, random_state=random_state
        )
        
        print(f"\nTraining set size: {X_train_split.shape[0]}")
        print(f"Validation set size: {X_val.shape[0]}")
        
        return X_train_split, X_val, y_train_split, y_val
    
    def save_preprocessor(self, filepath='models/scaler.pkl'):
        """Save the fitted scaler"""
        os.makedirs(os.path.dirname(filepath), exist_ok=True)
        joblib.dump(self.scaler, filepath)
        print(f"Scaler saved to {filepath}")
    
    def load_preprocessor(self, filepath='models/scaler.pkl'):
        """Load a fitted scaler"""
        self.scaler = joblib.load(filepath)
        print(f"Scaler loaded from {filepath}")
    
    def get_feature_info(self):
        """Return feature information for the API"""
        feature_info = {
            'features': self.feature_names,
            'feature_descriptions': {
                'crim': 'Per capita crime rate',
                'zn': 'Residential land zoned for lots over 25,000 sq.ft (%)',
                'indus': 'Non-retail business acres (%)',
                'chas': 'Charles River (1=bounds river, 0=otherwise)',
                'nox': 'Nitric oxides concentration',
                'rm': 'Average rooms per dwelling',
                'age': 'Owner-occupied units built before 1940 (%)',
                'dis': 'Distance to employment centers',
                'rad': 'Highway accessibility index',
                'tax': 'Property tax rate per $10,000',
                'ptratio': 'Pupil-teacher ratio',
                'black': 'Proportion of blacks',
                'lstat': 'Lower status population (%)'
            }
        }
        return feature_info

def main():
    """Main function to prepare data"""
    # Initialize data preparator
    prep = DataPreparator()
    
    # Load data
    if not prep.load_data():
        return
    
    # Explore data
    prep.explore_data()
    
    # Prepare features
    X_train, y_train, X_test = prep.prepare_features()
    
    # Scale features
    X_train_scaled, X_test_scaled = prep.scale_features(X_train, X_test)
    
    # Split training data
    X_train_split, X_val, y_train_split, y_val = prep.split_training_data(X_train_scaled, y_train)
    
    # Save processed data
    os.makedirs('processed_data', exist_ok=True)
    X_train_split.to_csv('processed_data/X_train.csv', index=False)
    X_val.to_csv('processed_data/X_val.csv', index=False)
    y_train_split.to_csv('processed_data/y_train.csv', index=False)
    y_val.to_csv('processed_data/y_val.csv', index=False)
    X_test_scaled.to_csv('processed_data/X_test.csv', index=False)
    
    # Save original test IDs for submission
    test_ids = prep.test_data['ID'].copy()
    test_ids.to_csv('processed_data/test_ids.csv', index=False)
    
    # Save scaler
    prep.save_preprocessor()
    
    # Save feature info
    feature_info = prep.get_feature_info()
    import json
    os.makedirs('models', exist_ok=True)
    with open('models/feature_info.json', 'w') as f:
        json.dump(feature_info, f, indent=2)
    
    print("\n=== DATA PREPARATION COMPLETE ===")
    print("Files saved:")
    print("- processed_data/X_train.csv")
    print("- processed_data/X_val.csv") 
    print("- processed_data/y_train.csv")
    print("- processed_data/y_val.csv")
    print("- processed_data/X_test.csv")
    print("- processed_data/test_ids.csv")
    print("- models/scaler.pkl")
    print("- models/feature_info.json")

if __name__ == "__main__":
    main()