#!/usr/bin/env python3
"""
PHRR: Predictive Hospital Readmission Risk - Simplified Version

A streamlined machine learning pipeline for predicting hospital readmission 
that works with basic Python packages and handles missing dependencies gracefully.

Usage:
    python phrr_simple.py

Requirements (minimal):
    pip install pandas numpy scikit-learn matplotlib
"""

import pandas as pd
import numpy as np
from pathlib import Path
import warnings
from datetime import datetime, timedelta
from typing import Dict, List, Tuple, Optional, Any

# Core ML imports
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import (
    roc_auc_score, roc_curve, precision_recall_curve, auc,
    precision_score, recall_score, f1_score, brier_score_loss
)

# Optional imports with fallbacks
try:
    import matplotlib.pyplot as plt
    HAS_MATPLOTLIB = True
except ImportError:
    print("⚠ Matplotlib not available - visualizations will be skipped")
    HAS_MATPLOTLIB = False

try:
    import xgboost as xgb
    HAS_XGB = True
except ImportError:
    print("⚠ XGBoost not available - will use Random Forest instead")
    HAS_XGB = False

try:
    from sklearn.calibration import calibration_curve
    HAS_CALIBRATION = True
except ImportError:
    HAS_CALIBRATION = False

try:
    from sklearn.linear_model import TweedieRegressor, GammaRegressor, PoissonRegressor
    import statsmodels.api as sm
    from statsmodels.genmod.families import Binomial
    HAS_GLM = True
except ImportError:
    print("⚠ Advanced GLM models not available - will use standard logistic regression")
    HAS_GLM = False

# Configure
warnings.filterwarnings('ignore')
RANDOM_SEED = 42
np.random.seed(RANDOM_SEED)

# Configuration
CONFIG = {
    'data_path': 'mimic-iii-clinical-database-demo-1.4',
    'readmission_window_days': 30,
    'minimum_age': 18,
    'random_seed': 42,
    'test_size': 0.2,
}

class SimplePHRRPipeline:
    """Simplified PHRR Pipeline with minimal dependencies"""
    
    def __init__(self, config: Dict[str, Any]):
        self.config = config
        self.data_path = Path(config['data_path'])
        self.tables = {}
        self.features = None
        self.target = None
        self.models = {}
        self.results = {}
        
        print("🏥 PHRR: Predictive Hospital Readmission Risk")
        print("=" * 60)
        
    def load_data(self):
        """Load core MIMIC-III tables"""
        print("📊 Step 1: Loading Data")
        print("-" * 40)
        
        # Find and load core tables
        csv_files = list(self.data_path.glob("*.csv"))
        print(f"Found {len(csv_files)} CSV files")
        
        # Load core tables
        core_tables = ['ADMISSIONS', 'PATIENTS', 'DIAGNOSES_ICD']
        
        for table_name in core_tables:
            file_path = None
            for csv_file in csv_files:
                if table_name.lower() in csv_file.name.lower():
                    file_path = csv_file
                    break
            
            if file_path:
                print(f"Loading {table_name}...", end=" ")
                try:
                    df = pd.read_csv(file_path, low_memory=False)
                    df.columns = df.columns.str.upper()
                    self.tables[table_name] = df
                    print(f"✓ {len(df)} rows")
                except Exception as e:
                    print(f"✗ Error: {e}")
            else:
                print(f"⚠ {table_name} not found")
        
        # Load optional tables
        optional_tables = ['PROCEDURES_ICD', 'PRESCRIPTIONS', 'ICUSTAYS']
        for table_name in optional_tables:
            file_path = None
            for csv_file in csv_files:
                if table_name.lower() in csv_file.name.lower():
                    file_path = csv_file
                    break
            
            if file_path:
                print(f"Loading {table_name}...", end=" ")
                try:
                    df = pd.read_csv(file_path, low_memory=False)
                    df.columns = df.columns.str.upper()
                    self.tables[table_name] = df
                    print(f"✓ {len(df)} rows")
                except Exception as e:
                    print(f"✗ Error: {e}")
        
        print(f"\n✓ Loaded {len(self.tables)} tables successfully")
        return self.tables
    
    def create_target_variable(self):
        """Create 30-day readmission target"""
        print("\n🎯 Step 2: Target Variable Creation")
        print("-" * 40)
        
        admissions = self.tables['ADMISSIONS'].copy()
        patients = self.tables['PATIENTS'].copy()
        
        print(f"Initial data: {len(admissions)} admissions, {len(patients)} patients")
        
        # Parse datetime columns safely
        datetime_cols = ['ADMITTIME', 'DISCHTIME', 'DEATHTIME']
        for col in datetime_cols:
            if col in admissions.columns:
                admissions[col] = pd.to_datetime(admissions[col], errors='coerce')
        
        if 'DOB' in patients.columns:
            patients['DOB'] = pd.to_datetime(patients['DOB'], errors='coerce')
        
        # Merge with patients
        df = admissions.merge(patients[['SUBJECT_ID', 'GENDER', 'DOB']], on='SUBJECT_ID', how='left')
        
        # Calculate age safely
        print("Calculating patient ages...")
        try:
            # Simple year-based age calculation to avoid overflow
            df['AGE'] = df['ADMITTIME'].dt.year - df['DOB'].dt.year
            
            # Adjust for cases where birthday hasn't occurred yet
            birthday_not_passed = (
                (df['ADMITTIME'].dt.month < df['DOB'].dt.month) |
                ((df['ADMITTIME'].dt.month == df['DOB'].dt.month) & 
                 (df['ADMITTIME'].dt.day < df['DOB'].dt.day))
            )
            df.loc[birthday_not_passed, 'AGE'] -= 1
            
            # Clean up unrealistic ages
            df.loc[(df['AGE'] < 0) | (df['AGE'] > 120), 'AGE'] = np.nan
            
        except Exception as e:
            print(f"⚠ Age calculation error: {e}")
            df['AGE'] = 65  # Default age
        
        print(f"Total admissions: {len(df)}")
        
        # Apply exclusion criteria
        initial_count = len(df)
        
        # 1. Exclude in-hospital deaths
        if 'HOSPITAL_EXPIRE_FLAG' in df.columns:
            df = df[df['HOSPITAL_EXPIRE_FLAG'] != 1]
            print(f"After excluding in-hospital deaths: {len(df)} ({initial_count - len(df)} excluded)")
        
        # 2. Exclude patients under 18
        df = df[df['AGE'] >= self.config['minimum_age']]
        print(f"After excluding age < {self.config['minimum_age']}: {len(df)}")
        
        # 3. Exclude newborns
        if 'ADMISSION_TYPE' in df.columns:
            df = df[df['ADMISSION_TYPE'] != 'NEWBORN']
            print(f"After excluding newborns: {len(df)}")
        
        # 4. Exclude records without discharge time
        df = df[df['DISCHTIME'].notna()]
        print(f"After excluding missing discharge times: {len(df)}")
        
        # Sort by patient and admission time
        df = df.sort_values(['SUBJECT_ID', 'ADMITTIME'])
        
        # Calculate readmissions safely
        print("Calculating readmissions...")
        df['NEXT_ADMITTIME'] = df.groupby('SUBJECT_ID')['ADMITTIME'].shift(-1)
        
        # Calculate days to next admission safely
        try:
            df['DAYS_TO_NEXT_ADMISSION'] = (df['NEXT_ADMITTIME'] - df['DISCHTIME']).dt.days
        except:
            # Fallback calculation
            df['DAYS_TO_NEXT_ADMISSION'] = (
                (df['NEXT_ADMITTIME'] - df['DISCHTIME']).dt.total_seconds() / (24 * 3600)
            ).round()
        
        # Create target variable
        df['READMISSION_30D'] = (
            (df['DAYS_TO_NEXT_ADMISSION'] > 0) & 
            (df['DAYS_TO_NEXT_ADMISSION'] <= self.config['readmission_window_days'])
        ).astype(int)
        
        # Exclude same-day transfers
        df = df[~((df['DAYS_TO_NEXT_ADMISSION'] == 0) & (df['READMISSION_30D'] == 1))]
        
        readmission_count = df['READMISSION_30D'].sum()
        readmission_rate = readmission_count / len(df)
        
        print(f"\nFinal cohort: {len(df)} admissions")
        print(f"30-day readmissions: {readmission_count} ({readmission_rate:.1%})")
        
        self.target_df = df
        return df

    def engineer_features(self):
        """Create features for modeling"""
        print("\n🔧 Step 3: Feature Engineering")
        print("-" * 40)

        df = self.target_df.copy()
        features = pd.DataFrame(index=df.index)

        # Demographics
        print("Creating demographic features...")
        features['age'] = df['AGE'].fillna(df['AGE'].median())
        features['gender_M'] = (df['GENDER'] == 'M').astype(int)

        # Administrative features
        print("Creating administrative features...")
        try:
            features['los_days'] = (df['DISCHTIME'] - df['ADMITTIME']).dt.days
            features['los_days'] = features['los_days'].fillna(0).clip(0, 365)  # Cap at 1 year
        except:
            features['los_days'] = 1  # Default LOS

        # Admission type features
        if 'ADMISSION_TYPE' in df.columns:
            for adm_type in ['EMERGENCY', 'ELECTIVE', 'URGENT']:
                features[f'admission_type_{adm_type.lower()}'] = (df['ADMISSION_TYPE'] == adm_type).astype(int)

        # Insurance features
        if 'INSURANCE' in df.columns:
            top_insurance = df['INSURANCE'].value_counts().head(3).index
            for insurance in top_insurance:
                safe_name = insurance.lower().replace(' ', '_').replace('/', '_')
                features[f'insurance_{safe_name}'] = (df['INSURANCE'] == insurance).astype(int)

        # Temporal features
        print("Creating temporal features...")
        features['admission_month'] = df['ADMITTIME'].dt.month
        features['admission_dow'] = df['ADMITTIME'].dt.dayofweek
        features['weekend_admission'] = (df['ADMITTIME'].dt.dayofweek >= 5).astype(int)

        # Historical features
        print("Creating historical features...")
        df_sorted = df.sort_values(['SUBJECT_ID', 'ADMITTIME'])
        features['prior_admissions'] = df_sorted.groupby('SUBJECT_ID').cumcount()

        # Clinical complexity features
        if 'DIAGNOSES_ICD' in self.tables:
            print("Creating diagnosis features...")
            diagnoses = self.tables['DIAGNOSES_ICD']

            # Count of diagnoses per admission
            diag_counts = diagnoses.groupby('HADM_ID').size().reindex(df['HADM_ID'], fill_value=0)
            features['diagnosis_count'] = diag_counts.values

            # Common conditions (simplified)
            common_conditions = {
                'diabetes': ['250'],
                'hypertension': ['401', '402', '403'],
                'heart_failure': ['428'],
                'copd': ['490', '491', '492', '493', '494', '495', '496']
            }

            for condition, codes in common_conditions.items():
                condition_mask = diagnoses['ICD9_CODE'].astype(str).str[:3].isin(codes)
                condition_admissions = diagnoses[condition_mask]['HADM_ID'].unique()
                features[f'has_{condition}'] = df['HADM_ID'].isin(condition_admissions).astype(int)

        # Procedure features
        if 'PROCEDURES_ICD' in self.tables:
            print("Creating procedure features...")
            procedures = self.tables['PROCEDURES_ICD']
            proc_counts = procedures.groupby('HADM_ID').size().reindex(df['HADM_ID'], fill_value=0)
            features['procedure_count'] = proc_counts.values

        # ICU features
        if 'ICUSTAYS' in self.tables:
            print("Creating ICU features...")
            icu_stays = self.tables['ICUSTAYS']
            icu_admissions = icu_stays['HADM_ID'].unique()
            features['had_icu_stay'] = df['HADM_ID'].isin(icu_admissions).astype(int)

        # Fill missing values
        features = features.fillna(0)

        print(f"\n✓ Created {len(features.columns)} features")
        print(f"Feature matrix shape: {features.shape}")

        self.features = features
        self.target = df['READMISSION_30D']

        return features, self.target

    def train_models(self):
        """Train machine learning models"""
        print("\n🤖 Step 4: Model Training")
        print("-" * 40)

        # Split data
        X_train, X_test, y_train, y_test = train_test_split(
            self.features, self.target,
            test_size=self.config['test_size'],
            random_state=self.config['random_seed'],
            stratify=self.target
        )

        print(f"Training set: {len(X_train)} samples ({y_train.mean():.1%} positive)")
        print(f"Test set: {len(X_test)} samples ({y_test.mean():.1%} positive)")

        self.X_train, self.X_test = X_train, X_test
        self.y_train, self.y_test = y_train, y_test

        models = {}

        # Logistic Regression
        print("Training Logistic Regression...")
        scaler = StandardScaler()
        X_train_scaled = scaler.fit_transform(X_train)

        lr = LogisticRegression(random_state=self.config['random_seed'], max_iter=1000)
        lr.fit(X_train_scaled, y_train)
        models['logistic_regression'] = {'model': lr, 'scaler': scaler}

        # Random Forest
        print("Training Random Forest...")
        rf = RandomForestClassifier(
            n_estimators=100,
            random_state=self.config['random_seed'],
            max_depth=10
        )
        rf.fit(X_train, y_train)
        models['random_forest'] = {'model': rf}

        # XGBoost (if available)
        if HAS_XGB:
            print("Training XGBoost...")
            xgb_model = xgb.XGBClassifier(
                random_state=self.config['random_seed'],
                n_estimators=100,
                max_depth=6,
                learning_rate=0.1,
                eval_metric='logloss'
            )
            xgb_model.fit(X_train, y_train)
            models['xgboost'] = {'model': xgb_model}

        # GLM (Generalized Linear Model) using statsmodels
        if HAS_GLM:
            print("Training GLM (Binomial family)...")
            try:
                # Use the same scaled features as logistic regression
                X_train_scaled_df = pd.DataFrame(X_train_scaled, columns=X_train.columns)
                X_train_with_intercept = sm.add_constant(X_train_scaled_df)

                # Fit GLM with binomial family (equivalent to logistic regression but with more detailed output)
                glm_model = sm.GLM(y_train, X_train_with_intercept, family=Binomial())
                glm_fitted = glm_model.fit()

                models['glm_binomial'] = {
                    'model': glm_fitted,
                    'scaler': scaler,
                    'feature_names': X_train.columns.tolist()
                }

                print(f"  GLM converged: {glm_fitted.converged}")
                print(f"  GLM AIC: {glm_fitted.aic:.2f}")

            except Exception as e:
                print(f"  GLM training failed: {e}")

        # Alternative GLM using sklearn (Tweedie with power=0 for normal distribution)
        try:
            from sklearn.linear_model import TweedieRegressor
            print("Training Tweedie GLM...")

            # Tweedie with power=0 is equivalent to normal distribution
            tweedie_model = TweedieRegressor(power=0, alpha=0.1, max_iter=1000)
            tweedie_model.fit(X_train_scaled, y_train)
            models['glm_tweedie'] = {'model': tweedie_model, 'scaler': scaler}

        except Exception as e:
            print(f"  Tweedie GLM training failed: {e}")

        print(f"✓ Trained {len(models)} models")
        self.models = models
        return models

    def evaluate_models(self):
        """Evaluate all models"""
        print("\n📈 Step 5: Model Evaluation")
        print("-" * 40)

        results = {}

        for model_name, model_info in self.models.items():
            print(f"\nEvaluating {model_name}...")

            model = model_info['model']

            # Get predictions - handle different model types
            if 'scaler' in model_info:
                X_test_processed = model_info['scaler'].transform(self.X_test)
            else:
                X_test_processed = self.X_test

            # Handle GLM models differently
            if model_name == 'glm_binomial':
                # For statsmodels GLM
                X_test_scaled_df = pd.DataFrame(X_test_processed, columns=self.X_test.columns)
                X_test_with_intercept = sm.add_constant(X_test_scaled_df)
                y_pred_proba = model.predict(X_test_with_intercept)
                y_pred = (y_pred_proba > 0.5).astype(int)
            elif model_name == 'glm_tweedie':
                # For sklearn Tweedie GLM (regression output, need to convert to probabilities)
                y_pred_raw = model.predict(X_test_processed)
                # Convert to probabilities using sigmoid
                y_pred_proba = 1 / (1 + np.exp(-y_pred_raw))
                y_pred = (y_pred_proba > 0.5).astype(int)
            else:
                # Standard sklearn models
                y_pred_proba = model.predict_proba(X_test_processed)[:, 1]
                y_pred = model.predict(X_test_processed)

            # Calculate metrics
            metrics = {}
            metrics['auroc'] = roc_auc_score(self.y_test, y_pred_proba)

            # Precision-Recall AUC
            precision, recall, _ = precision_recall_curve(self.y_test, y_pred_proba)
            metrics['auprc'] = auc(recall, precision)

            # Basic metrics
            metrics['precision'] = precision_score(self.y_test, y_pred)
            metrics['recall'] = recall_score(self.y_test, y_pred)
            metrics['f1'] = f1_score(self.y_test, y_pred)
            metrics['brier_score'] = brier_score_loss(self.y_test, y_pred_proba)

            # Clinical utility
            sorted_indices = np.argsort(y_pred_proba)[::-1]
            top_10_pct = int(0.1 * len(self.y_test))
            top_20_pct = int(0.2 * len(self.y_test))

            metrics['precision_at_10pct'] = self.y_test.iloc[sorted_indices[:top_10_pct]].mean()
            metrics['precision_at_20pct'] = self.y_test.iloc[sorted_indices[:top_20_pct]].mean()

            results[model_name] = {
                'metrics': metrics,
                'predictions': y_pred_proba
            }

            print(f"  AUROC: {metrics['auroc']:.3f}")
            print(f"  AUPRC: {metrics['auprc']:.3f}")
            print(f"  Precision@10%: {metrics['precision_at_10pct']:.3f}")

        self.results = results
        return results

    def show_glm_summary(self):
        """Show detailed GLM summary if available"""
        if 'glm_binomial' in self.models:
            print("\n📊 GLM (Binomial) Model Summary")
            print("=" * 50)
            glm_model = self.models['glm_binomial']['model']
            print(glm_model.summary())

            # Show significant coefficients
            print("\nSignificant Coefficients (p < 0.05):")
            print("-" * 40)
            pvalues = glm_model.pvalues
            coeffs = glm_model.params
            feature_names = ['intercept'] + self.models['glm_binomial']['feature_names']

            significant = pvalues < 0.05
            for i, (name, coeff, pval) in enumerate(zip(feature_names, coeffs, pvalues)):
                if significant[i]:
                    odds_ratio = np.exp(coeff)
                    print(f"{name:<25} Coeff: {coeff:>8.4f}  OR: {odds_ratio:>8.4f}  p: {pval:>8.4f}")
        else:
            print("GLM model not available for summary")

    def create_simple_plots(self):
        """Create basic evaluation plots"""
        if not HAS_MATPLOTLIB:
            print("⚠ Matplotlib not available - skipping plots")
            return

        print("\n📊 Step 6: Creating Visualizations")
        print("-" * 40)

        fig, axes = plt.subplots(1, 2, figsize=(12, 5))

        # ROC Curve
        ax1 = axes[0]
        for model_name, result in self.results.items():
            y_pred_proba = result['predictions']
            fpr, tpr, _ = roc_curve(self.y_test, y_pred_proba)
            auroc = result['metrics']['auroc']
            ax1.plot(fpr, tpr, label=f'{model_name} (AUROC: {auroc:.3f})')

        ax1.plot([0, 1], [0, 1], 'k--', alpha=0.5)
        ax1.set_xlabel('False Positive Rate')
        ax1.set_ylabel('True Positive Rate')
        ax1.set_title('ROC Curves')
        ax1.legend()
        ax1.grid(True, alpha=0.3)

        # Model Comparison
        ax2 = axes[1]
        model_names = list(self.results.keys())
        auroc_scores = [self.results[name]['metrics']['auroc'] for name in model_names]
        auprc_scores = [self.results[name]['metrics']['auprc'] for name in model_names]

        x = np.arange(len(model_names))
        width = 0.35

        ax2.bar(x - width/2, auroc_scores, width, label='AUROC', alpha=0.8)
        ax2.bar(x + width/2, auprc_scores, width, label='AUPRC', alpha=0.8)

        ax2.set_xlabel('Models')
        ax2.set_ylabel('Score')
        ax2.set_title('Model Performance')
        ax2.set_xticks(x)
        ax2.set_xticklabels(model_names, rotation=45)
        ax2.legend()
        ax2.grid(True, alpha=0.3)

        plt.tight_layout()
        plt.show()

    def print_summary(self):
        """Print results summary"""
        print("\n📋 Results Summary")
        print("=" * 60)

        # Create results table
        print(f"{'Model':<20} {'AUROC':<8} {'AUPRC':<8} {'Prec@10%':<10}")
        print("-" * 60)

        for model_name, result in self.results.items():
            metrics = result['metrics']
            print(f"{model_name:<20} {metrics['auroc']:<8.3f} {metrics['auprc']:<8.3f} {metrics['precision_at_10pct']:<10.3f}")

        # Best model
        best_model = max(self.results.keys(), key=lambda x: self.results[x]['metrics']['auroc'])
        best_auroc = self.results[best_model]['metrics']['auroc']
        print(f"\n🏆 Best Model: {best_model} (AUROC: {best_auroc:.3f})")

    def run_pipeline(self):
        """Run the complete pipeline"""
        print("🚀 Starting PHRR Pipeline")
        print("=" * 60)

        try:
            self.load_data()
            self.create_target_variable()
            self.engineer_features()
            self.train_models()
            self.evaluate_models()
            self.create_simple_plots()
            self.print_summary()

            # Show GLM summary if available
            if HAS_GLM and 'glm_binomial' in self.models:
                self.show_glm_summary()

            print("\n🎉 Pipeline completed successfully!")
            return self.results

        except Exception as e:
            print(f"\n❌ Pipeline failed: {e}")
            import traceback
            traceback.print_exc()
            return None


def main():
    """Main function"""
    pipeline = SimplePHRRPipeline(CONFIG)
    results = pipeline.run_pipeline()

    if results:
        print("\n✅ Analysis completed!")
        print("Key findings:")
        for model_name, result in results.items():
            auroc = result['metrics']['auroc']
            precision_10 = result['metrics']['precision_at_10pct']
            print(f"  {model_name}: AUROC={auroc:.3f}, Precision@10%={precision_10:.3f}")


if __name__ == "__main__":
    main()
