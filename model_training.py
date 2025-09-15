import pandas as pd
import numpy as np
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.linear_model import LinearRegression, Ridge, Lasso
from sklearn.svm import SVR
from sklearn.metrics import mean_squared_error, r2_score, mean_absolute_error
from sklearn.model_selection import GridSearchCV, cross_val_score
import joblib
import os
import matplotlib.pyplot as plt
import seaborn as sns
from datetime import datetime

class HousePricePredictor:
    def __init__(self):
        self.models = {}
        self.best_model = None
        self.best_model_name = None
        self.training_results = {}
        
    def load_processed_data(self):
        """Load processed data"""
        try:
            self.X_train = pd.read_csv('processed_data/X_train.csv')
            self.X_val = pd.read_csv('processed_data/X_val.csv')
            self.y_train = pd.read_csv('processed_data/y_train.csv').squeeze()
            self.y_val = pd.read_csv('processed_data/y_val.csv').squeeze()
            self.X_test = pd.read_csv('processed_data/X_test.csv')
            
            print("Data loaded successfully!")
            print(f"Training set: {self.X_train.shape}")
            print(f"Validation set: {self.X_val.shape}")
            print(f"Test set: {self.X_test.shape}")
            return True
        except FileNotFoundError as e:
            print(f"Error loading processed data: {e}")
            print("Please run data_preparation.py first!")
            return False
    
    def initialize_models(self):
        """Initialize different regression models"""
        self.models = {
            'Linear Regression': LinearRegression(),
            'Ridge Regression': Ridge(random_state=42),
            'Lasso Regression': Lasso(random_state=42),
            'Random Forest': RandomForestRegressor(random_state=42, n_estimators=100),
            'Gradient Boosting': GradientBoostingRegressor(random_state=42, n_estimators=100),
            'SVR': SVR(kernel='rbf')
        }
        print("Models initialized!")
    
    def train_models(self):
        """Train all models and evaluate performance"""
        print("\n=== TRAINING MODELS ===")
        
        for name, model in self.models.items():
            print(f"\nTraining {name}...")
            
            # Train model
            model.fit(self.X_train, self.y_train)
            
            # Make predictions
            train_pred = model.predict(self.X_train)
            val_pred = model.predict(self.X_val)
            
            # Calculate metrics
            train_rmse = np.sqrt(mean_squared_error(self.y_train, train_pred))
            val_rmse = np.sqrt(mean_squared_error(self.y_val, val_pred))
            train_r2 = r2_score(self.y_train, train_pred)
            val_r2 = r2_score(self.y_val, val_pred)
            val_mae = mean_absolute_error(self.y_val, val_pred)
            
            # Cross-validation score
            cv_scores = cross_val_score(model, self.X_train, self.y_train, 
                                      cv=5, scoring='neg_mean_squared_error')
            cv_rmse = np.sqrt(-cv_scores.mean())
            
            # Store results
            self.training_results[name] = {
                'model': model,
                'train_rmse': train_rmse,
                'val_rmse': val_rmse,
                'train_r2': train_r2,
                'val_r2': val_r2,
                'val_mae': val_mae,
                'cv_rmse': cv_rmse,
                'val_predictions': val_pred
            }
            
            print(f"  Train RMSE: {train_rmse:.3f}")
            print(f"  Validation RMSE: {val_rmse:.3f}")
            print(f"  Validation R²: {val_r2:.3f}")
            print(f"  Validation MAE: {val_mae:.3f}")
            print(f"  CV RMSE: {cv_rmse:.3f}")
    
    def hyperparameter_tuning(self):
        """Perform hyperparameter tuning for the best models"""
        print("\n=== HYPERPARAMETER TUNING ===")
        
        # Define parameter grids
        param_grids = {
            'Random Forest': {
                'n_estimators': [50, 100, 200],
                'max_depth': [10, 20, None],
                'min_samples_split': [2, 5, 10],
                'min_samples_leaf': [1, 2, 4]
            },
            'Gradient Boosting': {
                'n_estimators': [50, 100, 200],
                'learning_rate': [0.01, 0.1, 0.2],
                'max_depth': [3, 5, 7],
                'subsample': [0.8, 0.9, 1.0]
            },
            'Ridge Regression': {
                'alpha': [0.1, 1.0, 10.0, 100.0]
            }
        }
        
        tuned_models = {}
        
        for model_name in ['Random Forest', 'Gradient Boosting', 'Ridge Regression']:
            if model_name in self.models:
                print(f"\nTuning {model_name}...")
                
                grid_search = GridSearchCV(
                    self.models[model_name],
                    param_grids[model_name],
                    cv=5,
                    scoring='neg_mean_squared_error',
                    n_jobs=-1
                )
                
                grid_search.fit(self.X_train, self.y_train)
                
                # Evaluate tuned model
                tuned_model = grid_search.best_estimator_
                val_pred = tuned_model.predict(self.X_val)
                val_rmse = np.sqrt(mean_squared_error(self.y_val, val_pred))
                val_r2 = r2_score(self.y_val, val_pred)
                
                tuned_models[f"{model_name} (Tuned)"] = {
                    'model': tuned_model,
                    'val_rmse': val_rmse,
                    'val_r2': val_r2,
                    'best_params': grid_search.best_params_,
                    'val_predictions': val_pred
                }
                
                print(f"  Best params: {grid_search.best_params_}")
                print(f"  Validation RMSE: {val_rmse:.3f}")
                print(f"  Validation R²: {val_r2:.3f}")
        
        # Add tuned models to training results
        self.training_results.update(tuned_models)
    
    def select_best_model(self):
        """Select the best model based on validation performance"""
        print("\n=== MODEL COMPARISON ===")
        
        # Create comparison dataframe
        comparison_data = []
        for name, results in self.training_results.items():
            comparison_data.append({
                'Model': name,
                'Validation RMSE': results['val_rmse'],
                'Validation R²': results['val_r2'],
                'Validation MAE': results.get('val_mae', 'N/A')
            })
        
        comparison_df = pd.DataFrame(comparison_data)
        comparison_df = comparison_df.sort_values('Validation RMSE')
        
        print(comparison_df.to_string(index=False))
        
        # Select best model (lowest validation RMSE)
        self.best_model_name = comparison_df.iloc[0]['Model']
        self.best_model = self.training_results[self.best_model_name]['model']
        
        print(f"\nBest model: {self.best_model_name}")
        print(f"Validation RMSE: {self.training_results[self.best_model_name]['val_rmse']:.3f}")
        print(f"Validation R²: {self.training_results[self.best_model_name]['val_r2']:.3f}")
    
    def analyze_feature_importance(self):
        """Analyze feature importance for tree-based models"""
        if hasattr(self.best_model, 'feature_importances_'):
            print(f"\n=== FEATURE IMPORTANCE ({self.best_model_name}) ===")
            
            importances = self.best_model.feature_importances_
            feature_names = self.X_train.columns
            
            feature_importance_df = pd.DataFrame({
                'Feature': feature_names,
                'Importance': importances
            }).sort_values('Importance', ascending=False)
            
            print(feature_importance_df.to_string(index=False))
            
            # Plot feature importance
            plt.figure(figsize=(10, 6))
            sns.barplot(data=feature_importance_df.head(10), x='Importance', y='Feature')
            plt.title(f'Top 10 Feature Importances - {self.best_model_name}')
            plt.tight_layout()
            
            os.makedirs('plots', exist_ok=True)
            plt.savefig('plots/feature_importance.png', dpi=300, bbox_inches='tight')
            plt.close()
            
            return feature_importance_df
        else:
            print(f"\nFeature importance not available for {self.best_model_name}")
            return None
    
    def create_visualizations(self):
        """Create model performance visualizations"""
        print("\n=== CREATING VISUALIZATIONS ===")
        
        os.makedirs('plots', exist_ok=True)
        
        # 1. Model comparison plot
        models = list(self.training_results.keys())
        val_rmse = [self.training_results[model]['val_rmse'] for model in models]
        val_r2 = [self.training_results[model]['val_r2'] for model in models]
        
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 6))
        
        # RMSE comparison
        bars1 = ax1.bar(models, val_rmse, color='skyblue', alpha=0.7)
        ax1.set_title('Model Comparison - Validation RMSE')
        ax1.set_ylabel('RMSE')
        ax1.tick_params(axis='x', rotation=45)
        
        # Add value labels on bars
        for bar in bars1:
            height = bar.get_height()
            ax1.text(bar.get_x() + bar.get_width()/2., height + 0.01,
                    f'{height:.3f}', ha='center', va='bottom')
        
        # R² comparison
        bars2 = ax2.bar(models, val_r2, color='lightcoral', alpha=0.7)
        ax2.set_title('Model Comparison - Validation R²')
        ax2.set_ylabel('R²')
        ax2.tick_params(axis='x', rotation=45)
        
        # Add value labels on bars
        for bar in bars2:
            height = bar.get_height()
            ax2.text(bar.get_x() + bar.get_width()/2., height + 0.001,
                    f'{height:.3f}', ha='center', va='bottom')
        
        plt.tight_layout()
        plt.savefig('plots/model_comparison.png', dpi=300, bbox_inches='tight')
        plt.close()
        
        # 2. Prediction vs Actual plot for best model
        best_predictions = self.training_results[self.best_model_name]['val_predictions']
        
        plt.figure(figsize=(8, 8))
        plt.scatter(self.y_val, best_predictions, alpha=0.6)
        plt.plot([self.y_val.min(), self.y_val.max()], [self.y_val.min(), self.y_val.max()], 
                'r--', lw=2)
        plt.xlabel('Actual Values')
        plt.ylabel('Predicted Values')
        plt.title(f'Predicted vs Actual - {self.best_model_name}')
        plt.tight_layout()
        plt.savefig('plots/predictions_vs_actual.png', dpi=300, bbox_inches='tight')
        plt.close()
        
        print("Visualizations saved to 'plots' directory!")
    
    def make_test_predictions(self):
        """Make predictions on test data"""
        print("\n=== MAKING TEST PREDICTIONS ===")
        
        test_predictions = self.best_model.predict(self.X_test)
        
        # Load test IDs
        test_ids = pd.read_csv('processed_data/test_ids.csv')
        
        # Create submission dataframe
        submission_df = pd.DataFrame({
            'ID': test_ids['ID'],
            'Predicted_Price': test_predictions
        })
        
        # Save predictions
        os.makedirs('predictions', exist_ok=True)
        submission_df.to_csv('predictions/test_predictions.csv', index=False)
        
        print(f"Test predictions saved to 'predictions/test_predictions.csv'")
        print(f"Prediction statistics:")
        print(f"  Mean: ${test_predictions.mean():.2f}k")
        print(f"  Median: ${np.median(test_predictions):.2f}k") 
        print(f"  Min: ${test_predictions.min():.2f}k")
        print(f"  Max: ${test_predictions.max():.2f}k")
        
        return submission_df
    
    def save_model(self):
        """Save the best model and metadata"""
        print(f"\n=== SAVING BEST MODEL ===")
        
        os.makedirs('models', exist_ok=True)
        
        # Save the model
        joblib.dump(self.best_model, 'models/best_model.pkl')
        
        # Save model metadata
        metadata = {
            'model_name': self.best_model_name,
            'validation_rmse': float(self.training_results[self.best_model_name]['val_rmse']),
            'validation_r2': float(self.training_results[self.best_model_name]['val_r2']),
            'training_date': datetime.now().strftime('%Y-%m-%d %H:%M:%S'),
            'features': list(self.X_train.columns)
        }
        
        import json
        with open('models/model_metadata.json', 'w') as f:
            json.dump(metadata, f, indent=2)
        
        print(f"Best model saved: {self.best_model_name}")
        print(f"Files saved:")
        print("- models/best_model.pkl")
        print("- models/model_metadata.json")

def main():
    """Main function to train models"""
    # Initialize predictor
    predictor = HousePricePredictor()
    
    # Load data
    if not predictor.load_processed_data():
        return
    
    # Initialize and train models
    predictor.initialize_models()
    predictor.train_models()
    
    # Hyperparameter tuning
    predictor.hyperparameter_tuning()
    
    # Select best model
    predictor.select_best_model()
    
    # Analyze feature importance
    predictor.analyze_feature_importance()
    
    # Create visualizations
    predictor.create_visualizations()
    
    # Make test predictions
    predictor.make_test_predictions()
    
    # Save best model
    predictor.save_model()
    
    print("\n=== MODEL TRAINING COMPLETE ===")

if __name__ == "__main__":
    main()
    