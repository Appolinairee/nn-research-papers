"""Shallow Machine Learning models (SVM, Decision Tree, Naive Bayes, etc.).

This module provides wrappers around scikit-learn models for easy comparison
with deep learning approaches.

IMPORTANT: This module does NOT depend on src.nn - it only uses:
- src.data for loading datasets
- src.evaluation for metrics

Example usage:
    from src.shallow import SVMClassifier, DecisionTreeClassifier
    from src.data import load_nsl_kdd
    from src.evaluation import classification_report
    
    data = load_nsl_kdd(...)
    model = SVMClassifier(kernel='rbf')
    model.fit(data.X_train, data.y_train)
    report = classification_report(model, data.X_test, data.y_test)
"""

# TODO: Implement shallow ML wrappers
# - SVMClassifier
# - DecisionTreeClassifier  
# - RandomForestClassifier
# - NaiveBayesClassifier

__all__ = []
